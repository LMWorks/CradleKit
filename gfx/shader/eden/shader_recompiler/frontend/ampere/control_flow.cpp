// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) The control flow analysis of native Ampere programs. Its structure is Eden's Maxwell analysis
// (frontend/maxwell/control_flow.cpp: labels per function, blocks split where a label lands inside one, a guarded
// instruction in a conditional block behind a virtual one); what each instruction does to the flow is Ampere's, after
// nxnative's Ryujinx (Decoders/DecoderAmpere.cs, Instructions/InstEmitAmpere.cs; MIT):
//   BRA (0x947) target = next + offset (34-81, words), taken where the guard and the condition predicate (87-90, a
//     uniform one with bit 91) both hold; bit 32 is .U, not part of the offset (DKB Recomp's capture fix)
//   BRX / BRXU (0x949 / 0x958) to next + Ra (a uniform register for BRXU) + offset; the targets are a jump table in
//     c1 that an LDC / ULDC c[0x1][R + base] loaded; a table ends at the first entry outside the program, at the next
//     table another BRX reads, or at c1's end, and an entry for the program's start is no target (Ryujinx's reading)
//   EXIT (0x94d) and KILL (0x95b), with the same condition predicate as BRA
//   CALL (0x944) into a function, which returns to the next instruction; RET (0x950)
#include "shader_recompiler/frontend/ampere/control_flow.h"

#include <algorithm>
#include <map>
#include <set>
#include <vector>

#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/translate.h"

namespace Shader::Ampere {
namespace {

using Maxwell::Location;
using Maxwell::Flow::Block;
using Maxwell::Flow::CFG;
using Maxwell::Flow::EndClass;
using Maxwell::Flow::Function;
using Maxwell::Flow::FunctionId;
using Maxwell::Flow::Label;
using Maxwell::Flow::Stack;

Location At(u32 offset) {
    return Location::Raw(offset);
}

Location Next(Location pc) {
    return Location::Raw(pc.Offset() + INST_SIZE);
}

Instruction Read(Environment& env, u32 pc) {
    if (pc == entry_nop_pc) {   // (the entry NOP: Builder::Run)
        return Instruction{0x0000000000007918ull, 0x000fc00000000000ull};
    }
    return Instruction{env.ReadInstruction(pc), env.ReadInstruction(pc + 8)};
}

struct Compare {
    bool operator()(const Block& lhs, Location rhs) const noexcept {
        return lhs.begin < rhs;
    }
    bool operator()(Location lhs, const Block& rhs) const noexcept {
        return lhs < rhs.begin;
    }
    bool operator()(const Block& lhs, const Block& rhs) const noexcept {
        return lhs.begin < rhs.begin;
    }
};

// A predicate test: index (7 the true one), negated, uniform
IR::Condition Test(u32 index, bool negated, bool uniform) {
    const IR::Pred pred{static_cast<IR::Pred>(index)};
    return uniform ? IR::Condition::Uniform(pred, negated) : IR::Condition{pred, negated};
}

IR::Condition GuardOf(const Instruction& insn) {
    return Test(insn.Guard(), insn.GuardNegated(), IsUniformDatapath(insn.Opcode()));
}

// The flow condition predicate at 87-90 (BRA's is uniform with bit 91)
IR::Condition FlowConditionOf(const Instruction& insn) {
    return Test(insn.Bits(87, 3), insn.Bit(90), insn.Opcode() == Op::BRA && insn.Bit(91));
}

bool IsFalse(IR::Condition cond) {
    const auto [pred, negated]{cond.GetPred()};
    return pred == IR::Pred::PT && negated && !cond.HasSecond();
}

IR::Condition ControlConditionOf(const Instruction& insn) {
    const IR::Condition condition{FlowConditionOf(insn)};
    return IsFalse(condition) ? condition : GuardOf(insn).And(condition);
}

bool IsIndirectBranch(u32 opcode) {
    return opcode == Op::BRX || opcode == Op::BRXU;
}

void Split(Block* old_block, Block* new_block, Location pc) {
    if (pc <= old_block->begin || pc >= old_block->end) {
        throw InvalidArgument("Invalid address to split={}", pc);
    }
    *new_block = Block{};
    new_block->begin = pc;
    new_block->end = old_block->end;
    new_block->end_class = old_block->end_class;
    new_block->cond = old_block->cond;
    new_block->stack = old_block->stack;
    new_block->branch_true = old_block->branch_true;
    new_block->branch_false = old_block->branch_false;
    new_block->function_call = old_block->function_call;
    new_block->return_block = old_block->return_block;
    new_block->branch_reg = old_block->branch_reg;
    new_block->branch_offset = old_block->branch_offset;
    new_block->indirect_branches = std::move(old_block->indirect_branches);
    new_block->indirect_by_code = old_block->indirect_by_code;

    const Location old_begin{old_block->begin};
    Stack old_stack{std::move(old_block->stack)};
    *old_block = Block{};
    old_block->begin = old_begin;
    old_block->end = pc;
    old_block->end_class = EndClass::Branch;
    old_block->cond = IR::Condition(true);
    old_block->stack = old_stack;
    old_block->branch_true = new_block;
    old_block->branch_false = nullptr;
}

// Whether the instruction writes the register its bits 16-23 name (the flow, the stores, the predicate results and
// the barriers do not)
bool WritesRd(u32 op) {
    switch (op) {
    case Op::BRA: case Op::BRX: case Op::BRXU: case Op::EXIT: case Op::KILL: case Op::CALL: case Op::RET:
    case Op::BSSY: case Op::BSYNC: case Op::BREAK: case Op::YIELD: case Op::WARPSYNC: case Op::NOP: case Op::DEPBAR:
    case Op::ERRBAR: case Op::BMOV_R: case Op::BMOV_B:
    case 0x386: case 0x986: case 0x387: case 0x987: case 0x388: case 0x988: case 0x98e: case 0x322: case 0x522: case 0x927:
    case 0xb9b: case 0xb9d: case 0x99c: case 0x99e: case 0x59f: case 0x3a0: case 0xb1d: case 0x992:
    case 0xf9b: case 0xf9d: case 0xf9f:
    case 0x204: case 0x804: case 0xa04: case 0xc04: case 0x884: case 0xc84: case 0x81c: case 0x89c: case 0x80d:
        return false;
    default:
        break;
    }
    switch (op & 0x1ff) {
    case 0x00b: case 0x00c: case 0x08c: case 0x034:   // (FSETP, ISETP, UISETP, HSETP2)
    case 0x01d: case 0x01e: case 0x01f: case 0x09d: case 0x09e: case 0x09f:   // (PLOP3 / UPLOP3 of signs)
        return false;
    default:
        return true;
    }
}

class Builder {
    enum class State { Branch, Continue };

public:
    Builder(CFG& cfg_, Environment& env_, ObjectPool<Block>& block_pool_, u32 start_)
        : cfg{cfg_}, env{env_}, block_pool{block_pool_}, functions{cfg_.MutableFunctions()}, start{start_} {}

    void Run() {
        FindTables();
        // A program whose very first instruction is guarded (a predicate nothing set) or a KILL would have the
        // guard's virtual block as its entry, which the structured control flow cannot start from (the SPIR-V back
        // end asserted on a missing label and aborted the process). The program is entered through a NOP in the word
        // before it instead (entry_nop_pc: a graphics program's header ends there); a compute program, which starts
        // at the code area's first word, is refused
        entry_nop_pc = ~0u;
        u32 entry{start};
        const Instruction first{Read(env, start)};
        const u32 first_op{first.Opcode()};
        const IR::Condition first_guard{first_op == Op::CALL || IsIndirectBranch(first_op)
                                            ? ControlConditionOf(first) : GuardOf(first)};
        if (!first.Never() && !IsPerThreadNop(first) && !first.HasLdgPredicate() &&
            ((!IsFalse(first_guard) && first_guard != IR::Condition{true}) || first_op == Op::KILL)) {
            if (start < INST_SIZE) {
                throw NotImplementedException("the program starts with a guarded instruction or a KILL ({:03x})",
                                              first.Opcode());
            }
            entry = start - INST_SIZE;
            entry_nop_pc = entry;
        }
        functions.emplace_back(block_pool, At(entry));
        for (FunctionId function_id = 0; function_id < functions.size(); ++function_id) {
            while (!functions[function_id].labels.empty()) {
                Function& function{functions[function_id]};
                Label label{function.labels.back()};
                function.labels.pop_back();
                AnalyzeLabel(function_id, label);
            }
        }
        // A call is inlined where it is made (the structured control flow pass): a function that reaches itself
        // through its calls would be inlined without end
        std::vector<int> state(functions.size(), 0);
        const auto visit = [&](auto&& self, FunctionId id) -> void {
            state[id] = 1;
            for (const Block& block : functions[id].blocks) {
                if (block.end_class != EndClass::Call) continue;
                if (state[block.function_call] == 1) {
                    throw NotImplementedException("recursive call into the function at {:#x}",
                                                  functions[block.function_call].entrypoint.Offset());
                }
                if (state[block.function_call] == 0) self(self, block.function_call);
            }
            state[id] = 2;
        };
        visit(visit, 0);
        if (Block* const dispatch{cfg.DispatchBlock()}) {
            const auto last_block{functions[0].blocks.rbegin()};
            dispatch->begin = Next(last_block->end);
            dispatch->end = dispatch->begin;
            functions[0].blocks.insert(*dispatch);
        }
    }

private:
    void AnalyzeLabel(FunctionId function_id, Label& label) {
        if (InspectVisitedBlocks(function_id, label)) {
            return;
        }
        Function* const function{&functions[function_id]};
        Location pc{label.address};
        const auto next_it{function->blocks.upper_bound(pc, Compare{})};
        Block* const next{next_it == function->blocks.end() ? nullptr : &*next_it};
        Block* const block{label.block};
        bool is_branch{false};
        while (!next || pc < next->begin) {
            is_branch = AnalyzeInst(block, function_id, pc) == State::Branch;
            if (is_branch) {
                break;
            }
            pc = Next(pc);
        }
        if (!is_branch) {
            block->end = pc;
            block->cond = IR::Condition{true};
            block->branch_true = next;
            block->branch_false = nullptr;
        }
        functions[function_id].blocks.insert(*block);
    }

    bool InspectVisitedBlocks(FunctionId function_id, const Label& label) {
        const Location pc{label.address};
        Function& function{functions[function_id]};
        const auto it{std::ranges::find_if(function.blocks, [pc](auto& block) { return block.Contains(pc); })};
        if (it == function.blocks.end()) {
            return false;
        }
        Block* const visited_block{&*it};
        if (visited_block->begin == pc) {
            throw LogicError("Dangling block");
        }
        Block* const new_block{label.block};
        Split(visited_block, new_block, pc);
        function.blocks.insert(it, *new_block);
        return true;
    }

    Block* AddLabel(Block* block, Stack stack, Location pc, FunctionId function_id) {
        Function& function{functions[function_id]};
        if (block->begin == pc) {
            return block;
        }
        if (const auto it{function.blocks.find(pc, Compare{})}; it != function.blocks.end()) {
            if (function.blocks.begin() != it) {
                const auto prev{std::prev(it)};
                if (it->begin.Virtual() == prev->begin) {
                    return &*prev;
                }
            }
            return &*it;
        }
        const auto label_it{std::ranges::find(function.labels, pc, &Label::address)};
        if (label_it != function.labels.end()) {
            return label_it->block;
        }
        Block* const new_block{block_pool.Create()};
        new_block->begin = pc;
        new_block->end = pc;
        new_block->end_class = EndClass::Branch;
        new_block->cond = IR::Condition(true);
        new_block->stack = stack;
        new_block->branch_true = nullptr;
        new_block->branch_false = nullptr;
        function.labels.push_back(Label{.address{pc}, .block = new_block, .stack{std::move(stack)}});
        return new_block;
    }

    // The instruction at pc runs where cond holds: a virtual block tests it, a conditional block of the one
    // instruction follows, then the next instruction. Returns the conditional block, or nullptr when the block did not
    // start at pc (it ends before the instruction, which a later label analyzes). As Eden's AnalyzeCondInst; the
    // conditional block's end is the caller's for anything but a Branch or Kill class.
    Block* CondInst(Block* block, FunctionId function_id, Location pc, EndClass insn_end_class, IR::Condition cond,
                    bool run = false) {
        if (block->begin != pc) {
            block->end = pc;
            block->cond = IR::Condition{true};
            block->branch_true = AddLabel(block, block->stack, pc, function_id);
            block->branch_false = nullptr;
            return nullptr;
        }
        Block* const conditional_block{block_pool.Create()};
        Block virtual_block{};
        virtual_block.begin = block->begin.Virtual();
        virtual_block.end = block->begin.Virtual();
        virtual_block.end_class = EndClass::Branch;
        virtual_block.stack = block->stack;
        virtual_block.cond = cond;
        virtual_block.branch_true = conditional_block;
        virtual_block.branch_false = nullptr;
        *conditional_block = std::move(*block);
        *block = std::move(virtual_block);
        conditional_block->end = run ? RunEnd(function_id, pc) : Next(pc);
        conditional_block->end_class = insn_end_class;
        Block* const endif_block{AddLabel(conditional_block, block->stack, conditional_block->end, function_id)};
        block->branch_false = endif_block;
        if (insn_end_class == EndClass::Branch || insn_end_class == EndClass::Kill) {
            conditional_block->cond = IR::Condition{true};
            conditional_block->branch_true = endif_block;
            conditional_block->branch_false = nullptr;
        }
        functions[function_id].blocks.insert(*conditional_block);
        return conditional_block;
    }

    State AnalyzeLdg(Block* block, FunctionId function_id, Location pc, const Instruction& insn, IR::Condition guard) {
        block->end = pc;
        block->end_class = EndClass::Branch;
        if (block->begin != pc) {
            block->cond = IR::Condition{true};
            block->branch_true = AddLabel(block, block->stack, pc, function_id);
            return State::Branch;
        }

        Block* const after{AddLabel(block, block->stack, Next(pc), function_id)};
        const auto make_block = [&](u32 offset, bool has_code) {
            Block* const part{block_pool.Create()};
            part->begin = At(pc.Offset() + offset);
            part->end = At(part->begin.Offset() + has_code);
            part->end_class = EndClass::Branch;
            part->stack = block->stack;
            part->cond = IR::Condition{true};
            part->branch_true = after;
            functions[function_id].blocks.insert(*part);
            return part;
        };
        // A false instruction guard leaves Rd alone. A false load predicate writes zero without reading memory.
        Block* test{block};
        if (guard != IR::Condition{true}) {
            test = make_block(LDG_PREDICATE_BLOCK, false);
            block->cond = guard;
            block->branch_true = test;
            block->branch_false = after;
        }
        test->cond = Test(7 - insn.Bits(64, 3), insn.Bit(67), false);
        test->branch_true = make_block(LDG_READ_BLOCK, true);
        test->branch_false = make_block(LDG_ZERO_BLOCK, true);
        return State::Branch;
    }

    State AnalyzeInst(Block* block, FunctionId function_id, Location pc) {
        const Instruction insn{Read(env, pc.Offset())};
        const u32 op{insn.Opcode()};
        if (insn.Never() || IsPerThreadNop(insn)) {
            return State::Continue;
        }
        const IR::Condition guard{GuardOf(insn)};
        const bool guarded{guard != IR::Condition{true}};
        if (insn.HasLdgPredicate()) {
            return AnalyzeLdg(block, function_id, pc, insn, guard);
        }
        switch (op) {
        case Op::BRA:
            return AnalyzeBranch(block, function_id, pc, guard.And(FlowConditionOf(insn)), Target(pc, insn));
        case Op::EXIT:
            return AnalyzeExit(block, function_id, pc, guard.And(FlowConditionOf(insn)));
        case Op::KILL: {
            const IR::Condition cond{guard.And(FlowConditionOf(insn))};
            if (IsFalse(cond)) {
                return State::Continue;
            }
            CondInst(block, function_id, pc, EndClass::Kill, cond);
            return State::Branch;
        }
        case Op::BRX:
        case Op::BRXU: {
            const IR::Condition cond{ControlConditionOf(insn)};
            if (IsFalse(cond)) {
                return State::Continue;
            }
            return AnalyzeBrx(block, function_id, pc, cond);
        }
        case Op::CALL: {
            const IR::Condition cond{ControlConditionOf(insn)};
            if (IsFalse(cond)) {
                return State::Continue;
            }
            const bool conditional{cond != IR::Condition{true}};
            const u32 target{Target(pc, insn)};
            if (!Returns(target)) {   // (a jump into code that never returns: a branch)
                return AnalyzeBranch(block, function_id, pc, cond, target);
            }
            Block* call_block{block};
            if (conditional) {
                call_block = CondInst(block, function_id, pc, EndClass::Call, cond);
                if (!call_block) {
                    return State::Branch;
                }
            }
            const auto it{std::ranges::find(functions, At(target), &Function::entrypoint)};
            const bool exists{it != functions.end()};
            const FunctionId call_id{exists ? static_cast<size_t>(std::distance(functions.begin(), it))
                                            : functions.size()};
            if (!exists) {
                functions.emplace_back(block_pool, At(target));
            }
            Block* const after{AddLabel(call_block, call_block->stack, Next(pc), function_id)};
            call_block->end_class = EndClass::Call;
            call_block->function_call = call_id;
            call_block->return_block = after;
            call_block->end = conditional ? Next(pc) : pc;
            return State::Branch;
        }
        case Op::RET: {
            const IR::Condition cond{guard.And(FlowConditionOf(insn))};
            if (IsFalse(cond)) {
                return State::Continue;
            }
            if (function_id == 0) {   // (a RET in the main program ends it)
                return AnalyzeExit(block, function_id, pc, cond);
            }
            block->end = pc;
            block->end_class = EndClass::Return;
            block->cond = cond;
            if (cond != IR::Condition{true}) {
                block->branch_false = AddLabel(block, block->stack, Next(pc), function_id);
            }
            return State::Branch;
        }
        default:
            break;
        }
        if (!guarded) {
            return State::Continue;
        }
        CondInst(block, function_id, pc, EndClass::Branch, guard, true);
        return State::Branch;
    }

    // The end of the run of instructions from pc under the same guard: one conditional block for them all (fewer
    // blocks, less structured control flow), up to one that is flow or a no-op, has another guard, may write the guard
    // predicate (any predicate field naming it, R2P), is a branch target, or starts a block already made
    Location RunEnd(FunctionId function_id, Location pc) {
        const Instruction first{Read(env, pc.Offset())};
        const u32 guard_bits{first.Bits(12, 4)}, index{first.Guard()};
        const bool uniform{IsUniformDatapath(first.Opcode())};
        const auto writes_guard = [&](const Instruction& w) {
            const u32 op{w.Opcode()};
            return (w.PredicateTransferMask() & (1u << index)) != 0 || w.Bits(81, 3) == index ||
                   w.Bits(84, 3) == index || (w.Bits(16, 3) == index && (op == 0x81c || op == 0x89c));
        };
        Function& function{functions[function_id]};
        u32 end{pc.Offset() + INST_SIZE};
        Instruction cur{first};
        for (u32 n = 0; n < 64 && !writes_guard(cur); ++n) {
            Instruction next;
            try {
                next = Read(env, end);
            } catch (...) {
                break;
            }
            const u32 op{next.Opcode()};
            if (next.Bits(12, 4) != guard_bits || IsUniformDatapath(op) != uniform || IsPerThreadNop(next) ||
                next.HasLdgPredicate() ||
                op == Op::BRA || op == Op::BRX || op == Op::BRXU || op == Op::EXIT || op == Op::KILL ||
                op == Op::CALL || op == Op::RET || targets.contains(end) ||
                function.blocks.find(At(end), Compare{}) != function.blocks.end() ||
                std::ranges::find(function.labels, At(end), &Label::address) != function.labels.end()) {
                break;
            }
            end += INST_SIZE;
            cur = next;
        }
        return At(end);
    }

    static u32 Target(Location pc, const Instruction& insn) {
        return static_cast<u32>(static_cast<s64>(pc.Offset()) + INST_SIZE + insn.BranchOffset());
    }

    State AnalyzeBranch(Block* block, FunctionId function_id, Location pc, IR::Condition cond, u32 target) {
        if (IsFalse(cond) || target == pc.Offset() + INST_SIZE) {
            return State::Continue;   // (never taken, or to the next instruction)
        }
        if (cond != IR::Condition{true}) {
            block->cond = cond;
            block->branch_false = AddLabel(block, block->stack, Next(pc), function_id);
        } else {
            block->cond = IR::Condition{true};
        }
        block->branch_true = AddLabel(block, block->stack, At(target), function_id);
        block->end = pc;
        block->end_class = EndClass::Branch;
        return State::Branch;
    }

    State AnalyzeExit(Block* block, FunctionId function_id, Location pc, IR::Condition cond) {
        if (IsFalse(cond)) {
            return State::Continue;
        }
        Block* const dispatch{cfg.DispatchBlock()};
        if (dispatch && function_id != 0) {
            throw NotImplementedException("Dispatch EXIT on external function");
        }
        if (cond != IR::Condition{true}) {
            if (dispatch) {
                block->end = pc;
                block->end_class = EndClass::Branch;
                block->cond = cond;
                block->branch_true = dispatch;
                block->branch_false = AddLabel(block, block->stack, Next(pc), function_id);
                return State::Branch;
            }
            CondInst(block, function_id, pc, EndClass::Exit, cond);
            return State::Branch;
        }
        if (dispatch) {
            block->cond = IR::Condition{true};
            block->end = pc;
            block->end_class = EndClass::Branch;
            block->branch_true = dispatch;
            block->branch_false = nullptr;
            return State::Branch;
        }
        block->end = Next(pc);
        block->end_class = EndClass::Exit;
        return State::Branch;
    }

    State AnalyzeBrx(Block* block, FunctionId function_id, Location pc, IR::Condition cond) {
        const auto table{tables.find(pc.Offset())};
        if (table == tables.end() || table->second.targets.empty()) {
            throw NotImplementedException("BRX at {:#x}: no jump table found for its register", pc.Offset());
        }
        Block* brx_block{block};
        if (cond != IR::Condition{true}) {
            brx_block = CondInst(block, function_id, pc, EndClass::IndirectBranch, cond);
            if (!brx_block) {
                return State::Branch;
            }
        }
        brx_block->indirect_branches.clear();
        for (const u32 target : table->second.targets) {
            brx_block->indirect_branches.push_back({
                .block = AddLabel(brx_block, brx_block->stack, At(target), function_id),
                .address = target,
            });
        }
        brx_block->cond = IR::Condition{true};
        brx_block->end = Next(pc);
        brx_block->end_class = EndClass::IndirectBranch;
        brx_block->indirect_by_code = true;   // (the translator sets the variable: Ra + next + offset)
        return State::Branch;
    }

    // Whether a RET is reachable from target by the program's branches and jump tables (nxnative's Ryujinx: a callee
    // with none is a jump)
    bool Returns(u32 target) {
        if (const auto it{returns.find(target)}; it != returns.end()) {
            return it->second;
        }
        std::vector<u32> pending{target};
        std::set<u32> seen;
        bool found{false};
        while (!pending.empty() && !found && seen.size() < 65536) {
            u32 pc{pending.back()};
            pending.pop_back();
            while (seen.insert(pc).second) {
                const Instruction insn{Read(env, pc)};
                const u32 op{insn.Opcode()};
                if (insn.Never()) {
                    pc += INST_SIZE;
                    continue;
                }
                const u32 condition{insn.Bits(87, 4)};
                const bool always{insn.Always() && condition == PT};
                const bool never{condition == (PT | 8)};
                if (op == Op::RET && !never) {
                    found = true;
                    break;
                }
                if (IsIndirectBranch(op) && !never) {   // (its jump table's targets)
                    if (const auto it{tables.find(pc)}; it != tables.end()) {
                        pending.insert(pending.end(), it->second.targets.begin(), it->second.targets.end());
                    }
                    if (always) {
                        break;
                    }
                    // A conditional indirect jump can reach a RET through fallthrough.
                }
                if (!never && (op == Op::BRA || (op == Op::CALL && !always))) {
                    pending.push_back(Target(At(pc), insn));
                    if (always && op == Op::BRA) {
                        break;
                    }
                } else if (op == Op::EXIT && always) {
                    break;
                }
                pc += INST_SIZE;
            }
        }
        returns.emplace(target, found);
        return found;
    }

    struct Table {
        std::vector<u32> targets;
    };

    // The jump tables of every BRX / BRXU in the code: a linear walk, so that each table ends where the next one
    // starts (the compiler lays a program's tables out back to back in c1, and nothing in a table says where it ends)
    void FindTables() {
        struct Found {
            u32 pc;
            u32 base;
        };
        std::vector<Found> found;
        std::vector<Instruction> code;
        for (u32 pc = start;; pc += INST_SIZE) {
            Instruction insn;
            try {
                insn = Read(env, pc);
            } catch (...) {
                break;
            }
            code.push_back(insn);
            const u32 op{insn.Opcode()};
            if (op == Op::BRA || op == Op::CALL) {
                targets.insert(Target(At(pc), insn));
            }
            if (op != Op::BRX && op != Op::BRXU) {
                continue;
            }
            // The LDC (BRXU: ULDC) of c[0x1][index + base] that last wrote the register, in the instructions before
            const bool uniform{op == Op::BRXU};
            const u32 reg{uniform ? insn.Bits(24, 6) : insn.Ra()};
            for (size_t k = code.size() - 1; k-- > 0 && code.size() - k < 1024;) {
                const Instruction& w{code[k]};
                const u32 wop{w.Opcode()};
                const u32 wd{uniform ? w.Bits(16, 6) : w.Rd()};
                if (wop == (uniform ? Op::ULDC_INDEXED : Op::LDC) && wd == reg) {
                    // (bit 91 is a bindless bank in LDC, part of ULDC's uniform encoding)
                    if (w.Bits(54, 5) == 1 && w.Bits(78, 2) == 0 && (uniform || !w.Bit(91))) {
                        found.push_back({pc, static_cast<u32>(w.SBits(38, 16))});
                    }
                    break;
                }
                if (wd == reg && !w.Never() && IsUniformDatapath(wop) == uniform && WritesRd(wop)) {
                    break;   // (something else wrote it)
                }
            }
        }
        std::set<u32> bases;
        for (const Found& f : found) {
            bases.insert(f.base);
        }
        const u32 c1_size{env.ConstantBuffer1Size()};
        const u32 code_end{start + static_cast<u32>(code.size()) * INST_SIZE};
        for (const Found& f : found) {
            u32 end{c1_size};
            if (const auto it{bases.upper_bound(f.base)}; it != bases.end()) {
                end = std::min(end, *it);
            }
            const Instruction& brx{code[(f.pc - start) / INST_SIZE]};
            const s64 next{static_cast<s64>(f.pc) + INST_SIZE + brx.BranchOffset()};
            Table& table{tables[f.pc]};
            for (u32 at = f.base; at + 4 <= end; at += 4) {
                const s64 target{next + static_cast<s32>(env.ReadCbufValue(1, at))};
                if (target == static_cast<s64>(start)) {
                    continue;   // (fills a table's unused cases)
                }
                if (target < static_cast<s64>(start) || target >= static_cast<s64>(code_end) ||
                    (target - start) % INST_SIZE != 0) {
                    break;
                }
                if (std::ranges::find(table.targets, static_cast<u32>(target)) == table.targets.end()) {
                    table.targets.push_back(static_cast<u32>(target));
                }
                targets.insert(static_cast<u32>(target));
            }
        }
    }

    CFG& cfg;
    Environment& env;
    ObjectPool<Block>& block_pool;
    boost::container::small_vector<Function, 1>& functions;
    u32 start;
    std::map<u32, Table> tables;
    std::set<u32> targets;   // (every branch, call and jump table target in the code)
    std::map<u32, bool> returns;
};

} // Anonymous namespace

void BuildCFG(Maxwell::Flow::CFG& cfg, Environment& env, ObjectPool<Maxwell::Flow::Block>& block_pool, u32 start) {
    Builder{cfg, env, block_pool, start}.Run();
}

} // namespace Shader::Ampere
