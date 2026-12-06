# SPDX-License-Identifier: GPL-3.0-or-later
"""The lifter's emit options: every choice of emitted behaviour on which DKB Recomp and Orbitals differed, and what
Grapnel's lifter does that theirs did not.

Why one place: the three games share one lifter, so a per-game difference must be a value in the game's profile
(cradlelift/profile.py), never a branch on the game in code. Each option says what each choice means and why it exists;
README.md has the table of which game needs which value.

Three kinds of option:
- real choices (stlr, cntfrq, setjmp, reg_locals, lazy_fcmp, ...): both values are correct for some runtime;
- fixes and coverage one lifter had and the other did not (loop_barrier, adrp_clobber_check, padded_prologues, pacga,
  fp16_sign, pac_branches): the default is the fix, for every game; the old value exists only so that the
  original output can be reproduced (tools/equiv.py) and a hunk of a diff can be traced to the fix that made it;
- Grapnel's (loop_poll, mem_base, dirty_marks, fpsr, fast_fp and their variants; shared-platform-plan.md 3.4, 3.5,
  3.10): off by default, which is the output without them byte for byte; a game or build that needs one turns it on.
"""
from dataclasses import dataclass, field, fields


class OptionError(ValueError):
    pass


@dataclass(frozen=True)
class Options:
    # ---- real choices -------------------------------------------------------------------------------------------
    # Guest registers per function kept in C locals (regs.py). DKB measured 10 against 6 on Bananza (59.2 against
    # 58.8 fps, six alternating 60 s runs); 6 came from 300 hot TotK functions (fewest instructions at 4-6). Orbitals
    # still uses 6, unmeasured at 10.
    reg_locals: int = 10
    # Reload X19-X29 and SP after a call too (False), instead of trusting AAPCS64 (True). False is slower and only for
    # telling a broken callee from a generator bug.
    callee_saved_trust: bool = True
    # STLR as 'seq_cst' or 'release'. ARM orders STLR before a later LDAR (RCsc), which C++ seq_cst atomics compiled
    # for AArch64 rely on; a release store on x86-64 is a plain mov that a later load may pass. Orbitals made it
    # seq_cst (XCHG) after a rare corruption of Unreal's render graph; DKB still emits release (stlN in cpu.h). The
    # default is the fix: seq_cst. 'release' keeps DKB's exact output.
    stlr: str = 'seq_cst'
    # CNTFRQ_EL0, as a C expression. The counter runs at 19.2 MHz on Switch and 31.25 MHz on Switch 2. DKB emits the
    # constant 19200000ull for both of its games (its runtime's rt_tick_hz() says 31.25 MHz for Bananza, so a
    # Bananza read of CNTFRQ_EL0 disagrees with GetSystemTickFrequency); Orbitals emits RT_TICK_HZ. The default asks
    # the runtime, which knows its guest.
    cntfrq: str = 'rt_tick_hz()'
    # How a call to setjmp is lifted, so that a guest longjmp can come back:
    # 'owner'    (Orbitals) every function that calls setjmp (imported through a PLT stub, or exported, and sigsetjmp)
    #            is built with every instruction a label and entered through rt_sj_owner(c, fb, lo, hi), which keeps a
    #            host setjmp point per live call; rt_dispatch's slow path calls rt_sj_resume for a pc it cannot find.
    # 'callsite' (DKB) each `bl setjmp` through an imported PLT stub gets a host jmp_buf in the calling frame, armed by
    #            rt_setjmp_arm; a setjmp call in a function with an unresolved computed br is refused.
    # 'none'     setjmp is an ordinary call (a guest longjmp then cannot come back into lifted code).
    # Default 'owner': it covers exported setjmp and sigsetjmp too, and has no restriction on the calling function.
    setjmp: str = 'owner'
    # FCMP flags kept as the operands in F (fa/fb, da/db) and compared at the reader, instead of packed at once (DKB).
    # Functions that execute MSR FPCR keep packed flags anyway (MXCSR.DAZ may change between). Off reproduces
    # Orbitals' output.
    lazy_fcmp: bool = True
    # ---- fixes and coverage (default: on; off only reproduces an old output) ---------------------------------------
    # A compiler barrier on every back-edge of a loop without calls: without it clang hoists a load another thread
    # changes out of the loop and leaves a jmp to itself (Orbitals main+0x27ebb20). Orbitals has it, DKB does not.
    loop_barrier: bool = True
    # Which call-free loops get the barrier (gen.py loop_reads_exit): 'all' (Orbitals' rule); 'exit_load': a loop whose
    # way out depends on a load at an address it does not move (the compiler may hoist that load); 'wait': of those,
    # the waits only: the exit depends on nothing else that changes from pass to pass (hoisting could make it endless),
    # or the loop stores nothing (a spin with a pass limit, which would otherwise always run out). A loop that ends on
    # a count while it works keeps the optimisations the barrier forbids. Anything not followed gets the barrier.
    # 'exit_load' and 'wait' look at the loop's call-free cycles through the back-edge (gen.py call_free_loop),
    # wherever the loop is entered (a spin wait entered at its load after a yield head: Orbitals main+0x377aa0).
    loop_barrier_scope: str = 'wait'
    # ADRP+ADD pairing in discovery stops at an instruction that writes the ADRP's register in between (Orbitals issue
    # #40: a false function start split a switch). DKB lacks it.
    adrp_clobber_check: bool = True
    # A PACIBSP, PACIASP or BTI c right after a zero word (the linker's padding) is a function start (Orbitals: a
    # function reached only through a C++ member-function pointer). DKB lacks it.
    padded_prologues: bool = True
    # PAC branches: 'all' lifts BRA{A,B}[Z], BLRA{A,B}[Z] and RETA{A,B} as BR, BLR and RET (DKB); 'ret' only RETAA and
    # RETAB (Orbitals), the others becoming traps.
    pac_branches: str = 'all'
    # PACGA as a fixed mix of its operands (cpu.h rt_pacga; Orbitals). Off: a trap, as DKB.
    pacga: bool = True
    # FP16 FABS and FNEG (vector), the sign bit of each lane (Orbitals). Off: a trap, as DKB.
    fp16_sign: bool = True
    # ---- output naming --------------------------------------------------------------------------------------------
    # Written into every generated file: a commit check can refuse anything carrying it (game-derived code).
    marker: str = 'CRADLELIFT_' + 'GENERATED_FROM_GAME_CODE'
    # The folder the header line of every generated file names the generator in: "<tool_name>/gen.py",
    # "<tool_name>/layout.py" ("recomp" in both originals).
    tool_name: str = 'cradlelift'
    # Prefix every run-time switch of a code mod must carry (patches.load_mods).
    env_prefix: str = 'CRADLE_'
    # Code mods (Orbitals): <mod>/mod.json "patches" merged into the table, --image bytes lifted in place, and the
    # RT_IMAGE_PATCHES macros in patches.h. Orbitals removed the mods page on 27/11/2026 but kept these until its next
    # generator change.
    code_mods: bool = False
    # ---- Grapnel's (off by default) ---------------------------------------------------------------------------------
    # A poll at loop back-edges (Grapnel nx2/poll.py, A64_POLL): one relaxed load of the thread's flag (rt/cpu.h
    # RT_POLL_PENDING, c->poll) and a predicted branch per pass; only when the flag is set, the registers the function
    # keeps in locals are stored into the Cpu, rt_poll(c) is called, and they are reloaded. So the poll is a safepoint
    # with exact guest registers: Boehm's stop of a thread (Raging Loop's GetThreadContext3), preemption where
    # asynchronous interrupts are not available or not stable (shared-platform-plan.md 3.4), and the Eden-hosted build,
    # whose guest threads are fibers on emulated cores (Grapnel: MKW spins on GPU fences in memory). Placed before the
    # backward goto, after the body's stores, as Grapnel found best for keeping registers in host registers.
    loop_poll: bool = False
    # Which back-edges get the poll:
    # 'all'       every branch to an earlier instruction of the function (and a jump table with such a case), as
    #             Grapnel: no loop can run for ever without polling, save one that only leaves through rt_dispatch
    #             (an unresolved computed branch) or a call (the callee's own loops and the runtime poll there);
    # 'call_free' loops with a cycle that passes no call (gen.py call_free_loop, as loop_barrier_scope's): cheaper, and
    #             enough when the runtime also polls on SVCs and dispatch; a loop that calls only loop-free functions
    #             is then never polled;
    # 'barrier'   only the loops loop_barrier marks (its scope's): the waits on memory, the ones that may spin on
    #             another thread; needs loop_barrier.
    loop_poll_scope: str = 'all'
    # The poll's slow path stores the registers kept in locals into the Cpu before rt_poll and reloads them after
    # (true: a safepoint, what a GC's stop needs). False is Grapnel's form for preemption alone: the call only, the Cpu
    # not current at it (smaller code: Bananza main's sample +16.3% -> see README.md "Measurements").
    loop_poll_sync: bool = True
    # Host address = guest address + mem_base on every data access (rt/cpu.h RT_HOST; Grapnel's A64_PTR with
    # A64_HOST_BASE). 0, the default, is guest addresses as host addresses and the originals' text. Grapnel's
    # Eden-hosted DLL (shared-platform-plan.md 3.5) runs inside the emulator, whose fast-memory arena holds guest memory
    # at a constant host address: that address is mem_base, and the image is placed as Eden loads it (profile [layout]
    # packing = "eden", module_offset = 0x8000_0000). A constant, so it folds into each access's displacement; the
    # generator writes it into layout.h and every chunk (RT_MEM_BASE), which a runtime built with another value stops on.
    # Code addresses (the dispatch table, return addresses, ADR/ADRP) stay guest addresses.
    mem_base: int = 0
    # Software dirty marks (shared-platform-plan.md 3.3: the PS5's write-tracking source, PLAT_WIN_SRC_MARKS; Grapnel's
    # A64_MARK): every guest store also marks its first and last byte's 4 KiB page in CradleKit's dirty table
    # (rt/cpu.h RT_MARK = platform.h plat_win_mark: two release byte stores into plat_win_dirty_table, PC-relative),
    # after the data, so a query that clears a mark has seen the data. Plain, pair, FP/SIMD and structure stores, STLR,
    # store exclusives (when they succeed), CAS/CASP and LSE atomics (always: a failed compare marks a page it did not
    # change, which is only more work for the renderer), DC ZVA, and the patch table's guard stores. The lifted code
    # then needs CradleKit's include/ (platform.h).
    dirty_marks: bool = False
    # Stores left unmarked (Grapnel's choices, each measured there): 'none'; 'sp': stores through SP, the guest stack,
    # which the GPU never reads (a quarter of TotK's store sites; A64_MARK_STACK); 'frame' (default): also stores
    # through X29 in a function whose every write of X29 is the frame set-up from SP or its restore by a load
    # (A64_MARK_FRAME; Grapnel: 88k TotK sites, 66.9 -> 67.4 fps, within noise, 2 MB less code).
    dirty_marks_skip: str = 'frame'
    # Marks shared by a group (Grapnel's mark_groups): in a straight run of a function (no label, call, branch or
    # synchronising access between), two or more marked stores through one base register plus constants, spanning at
    # most 4 KiB, keep their data stores and share one mark of the span after the last of them. The pages marked are
    # the same. Off: a mark per store (A64_MARK_EACH).
    dirty_marks_group: bool = True
    # With a played-functions profile, outline MIRROR tracking for unobserved functions outside hot chunks.
    outline_unplayed_stores: bool = True
    # Calls in the coverage file required to keep a function's MIRROR checks inline.
    outline_min_calls: int = 1
    # FPSR's cumulative exception bits (IOC, DZC, OFC, UFC, IXC, IDC) and QC accumulated in c->fpsr as the ARM
    # pseudocode raises them (Grapnel's lifter keeps them always): MRS FPSR then reads what the guest's FP code raised.
    # rt/simd.h does it under RT_FPSR, which the chunks define: each helper checks from its result that nothing but IXC,
    # already set, can have been raised, and otherwise a cold function decides the bits (the host's flags around the
    # operation without flushing, tininess before rounding, FZ's flush raising UFC alone). The lifted text changes
    # only for FCMPE/FCCMPE (cmpe_*: packed flags instead of lazy ones) and vector FRECPE/FRSQRTE (the Q lanes).
    fpsr: bool = False
    # Grapnel's fast float regions (nx2/fastfp.py; rt/simd.h "fast float regions"): a straight run of at least
    # fast_fp_min single-precision adds, subtracts, multiplies, divides, square roots and multiply-adds, with no
    # store, call, branch, flag or other FP helper in it, is lifted twice: a fast copy of single host instructions whose
    # exception flags are read once at its end, and the exact copy, which runs instead when the flags show the fast
    # result may not be ARM's (x86-64: invalid, denormal, underflow; AArch64 hosts run the guest's FPCR, so a fast copy
    # is always exact). Needs fpsr: it saves the per-operation FPSR work that options.fpsr adds.
    fast_fp: bool = False
    fast_fp_min: int = 8
    # Memory barriers. 'seq_cst' (default, the originals' output): every DMB, DSB and ISB is a sequentially consistent
    # fence (MFENCE on x86-64, DMB ISH on AArch64). 'typed': as the barrier orders: DMB/DSB LD (CRm 1, 5, 9, 13) an
    # acquire fence and DMB/DSB ST (CRm 2, 6, 10, 14) a release fence, which are compiler barriers only on x86-64 (TSO
    # keeps those orders) and DMB ISHLD / DMB ISH on AArch64; the full ones stay seq_cst; ISB, which orders no memory
    # access, a compiler barrier. Bananza 458752 has 296 DMB ISHLD and 23 DMB ISHST (main and sdk), each an MFENCE on
    # x86-64 under 'seq_cst'. Unlike STLR (options.stlr), no ARM ordering is lost: an acquire fence orders earlier
    # loads before later loads and stores, a release fence earlier loads and stores before later stores.
    barriers: str = 'seq_cst'
    # ---- calling convention of the lifted functions (shared-platform-plan.md 3.10, stage 1 of the move to LLVM) ------
    # 'c' (default): every lifted function is `void f(Cpu *c)`, the guest registers travel through the Cpu at every
    # call and return (regs.py: spilled before, reloaded after). 'pinned': the first abi_regs registers of
    # regs.PIN_ORDER are also arguments, `uint64_t f(Cpu *c, <pinned>)`, with X0 the return value, so they stay in host
    # registers across direct calls, tail calls and rt_dispatch's fast path; the Cpu holds them only where the runtime
    # reads it (regs.py "Pinned ABI": SVCs, polls, traps, setjmp, a dispatch that leaves lifted code). The generator
    # writes rt_abi.h beside layout.h; rt/cpu.h includes it, so the runtime's dispatch.c follows the mode, and a
    # runtime built for the other mode fails to link (rt_dispatch_p's name and an ABI tag carry the configuration).
    abi: str = 'c'
    # Pinned registers (abi = 'pinned'): a prefix of regs.PIN_ORDER, X0 first. The host's argument registers bound it:
    # with preserve_none 10 on x86-64 (12 argument registers, one is the Cpu, and rt_dispatch_p's indirect tail call
    # needs one more: at 11 clang runs out of registers there), 23 on AArch64; with the C convention 5 (System V), 3
    # (Win64), 7 (AArch64) before arguments go to the stack. The lifted C is the same for every host, so a game built
    # for x86-64 keeps to 10.
    abi_regs: int = 3
    # The host calling convention of the lifted functions under abi = 'pinned': 'c' (the platform's) or
    # 'preserve_none' (clang 19+, x86-64 including Win64, and AArch64: more argument registers, but every register
    # caller-saved, so a caller keeps whatever lives across a call on the host stack: the Cpu pointer, the guest's
    # callee-saved registers). Measured on 16 chunks of DKB's main (README.md "Calling convention"): preserve_none with
    # 10 registers had more memory instructions than the C convention without pinning; 'c' with 3 (X0, X30, SP, all in
    # argument registers on every host, Win64 included) about 10% fewer.
    abi_cc: str = 'c'

    def __post_init__(self):
        if self.stlr not in ('seq_cst', 'release'):
            raise OptionError(f'stlr = {self.stlr!r}: seq_cst or release')
        if self.setjmp not in ('owner', 'callsite', 'none'):
            raise OptionError(f'setjmp = {self.setjmp!r}: owner, callsite or none')
        if self.pac_branches not in ('all', 'ret'):
            raise OptionError(f'pac_branches = {self.pac_branches!r}: all or ret')
        if not 0 <= self.reg_locals <= 32:
            raise OptionError(f'reg_locals = {self.reg_locals}: 0 to 32')
        if not 0 <= self.mem_base < 1 << 64 or self.mem_base % 0x1000:
            raise OptionError(f'mem_base = {self.mem_base:#x}: a 4 KiB-aligned 64-bit address')
        if self.fast_fp and not self.fpsr:
            raise OptionError('fast_fp needs fpsr (it replaces the per-operation FPSR work)')
        if self.fast_fp_min < 1:
            raise OptionError(f'fast_fp_min = {self.fast_fp_min}: 1 or more')
        if self.dirty_marks_skip not in ('none', 'sp', 'frame'):
            raise OptionError(f"dirty_marks_skip = {self.dirty_marks_skip!r}: 'none', 'sp' or 'frame'")
        if type(self.outline_min_calls) is not int or not 1 <= self.outline_min_calls < 1 << 64:
            raise OptionError(f'outline_min_calls = {self.outline_min_calls!r}: positive 64-bit call count required')
        if self.loop_poll_scope not in ('all', 'call_free', 'barrier'):
            raise OptionError(f"loop_poll_scope = {self.loop_poll_scope!r}: 'all', 'call_free' or 'barrier'")
        if self.loop_poll and self.loop_poll_scope == 'barrier' and not self.loop_barrier:
            raise OptionError("loop_poll_scope = 'barrier' needs loop_barrier")
        if not self.cntfrq.strip():
            raise OptionError('cntfrq is empty')
        if self.barriers not in ('seq_cst', 'typed'):
            raise OptionError(f"barriers = {self.barriers!r}: 'seq_cst' or 'typed'")
        if self.abi not in ('c', 'pinned'):
            raise OptionError(f"abi = {self.abi!r}: 'c' or 'pinned'")
        if self.abi_cc not in ('preserve_none', 'c'):
            raise OptionError(f"abi_cc = {self.abi_cc!r}: 'preserve_none' or 'c'")
        if not 1 <= self.abi_regs <= 23:
            raise OptionError(f'abi_regs = {self.abi_regs}: 1 to 23 (X0 is always the first)')
        if self.abi == 'pinned' and not self.callee_saved_trust:
            raise OptionError("abi = 'pinned' needs callee_saved_trust (pinned X19-X29 and SP are not stored at returns)")

    @classmethod
    def from_dict(cls, d, where='options'):
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise OptionError(f'{where}: unknown option(s) {", ".join(sorted(unknown))}')
        types = {f.name: type(DEFAULTS[f.name]) for f in fields(cls)}
        for k, v in d.items():
            if types[k] is bool and not isinstance(v, bool) or types[k] is not bool and not isinstance(v, types[k]):
                raise OptionError(f'{where}: {k} = {v!r} is not a {types[k].__name__}')
        o = cls(**d)
        if o.loop_barrier_scope not in ('all', 'exit_load', 'wait'):
            raise OptionError(f"{where}: loop_barrier_scope = {o.loop_barrier_scope!r}: 'all', 'exit_load' or 'wait'")
        return o

    def changed(self):
        """{name: value} of the options that differ from the defaults (for the manifest)."""
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) != DEFAULTS[f.name]}


DEFAULTS = {f.name: f.default for f in fields(Options)}
