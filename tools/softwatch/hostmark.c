// SPDX-License-Identifier: GPL-3.0-or-later
// Instrument a native host translation unit after optimization. Track writes through unknown pointers;
// a local allocation or static object cannot be a guest destination.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <llvm-c/Analysis.h>
#include <llvm-c/Core.h>
#include <llvm-c/BitReader.h>
#include <llvm-c/BitWriter.h>
#include <llvm-c/Target.h>

static int local(LLVMValueRef p) {
    while (LLVMIsAGetElementPtrInst(p) || LLVMIsABitCastInst(p) || LLVMIsAAddrSpaceCastInst(p))
        p = LLVMGetOperand(p, 0);
    return LLVMIsAAllocaInst(p) || LLVMIsAGlobalValue(p);
}

// Split before an original instruction and repair PHIs in the old terminator's successors.
static LLVMBasicBlockRef split(LLVMBuilderRef b, LLVMValueRef at, const char *name) {
    LLVMBasicBlockRef head = LLVMGetInstructionParent(at);
    LLVMValueRef fn = LLVMGetBasicBlockParent(head);
    LLVMContextRef ctx = LLVMGetModuleContext(LLVMGetGlobalParent(fn));
    LLVMBasicBlockRef tail = LLVMAppendBasicBlockInContext(ctx, fn, name);
    LLVMMoveBasicBlockAfter(tail, head);
    LLVMPositionBuilderAtEnd(b, tail);
    LLVMSetCurrentDebugLocation2(b, NULL);
    for (LLVMValueRef ins = at, next; ins; ins = next) {
        next = LLVMGetNextInstruction(ins);
        LLVMInstructionRemoveFromParent(ins);
        LLVMInsertIntoBuilder(b, ins);
    }
    LLVMValueRef term = LLVMGetBasicBlockTerminator(tail);
    for (unsigned i = 0; i < LLVMGetNumSuccessors(term); ++i) {
        LLVMBasicBlockRef succ = LLVMGetSuccessor(term, i);
        for (LLVMValueRef phi = LLVMGetFirstInstruction(succ), next; LLVMIsAPHINode(phi); phi = next) {
            next = LLVMGetNextInstruction(phi);
            const unsigned count = LLVMCountIncoming(phi);
            int changed = 0;
            for (unsigned k = 0; k < count; ++k) changed |= LLVMGetIncomingBlock(phi, k) == head;
            if (!changed) continue;
            LLVMPositionBuilderBefore(b, phi);
            LLVMSetCurrentDebugLocation2(b, NULL);
            LLVMValueRef replacement = LLVMBuildPhi(b, LLVMTypeOf(phi), "");
            for (unsigned k = 0; k < count; ++k) {
                LLVMValueRef value = LLVMGetIncomingValue(phi, k);
                LLVMBasicBlockRef block = LLVMGetIncomingBlock(phi, k);
                if (block == head) block = tail;
                LLVMAddIncoming(replacement, &value, &block, 1);
            }
            LLVMReplaceAllUsesWith(phi, replacement);
            LLVMInstructionEraseFromParent(phi);
        }
    }
    return tail;
}

typedef struct {
    LLVMContextRef ctx;
    LLVMBuilderRef b;
    LLVMTypeRef u64, ptr, i32, u8, span, begin_type, end_type;
    LLVMValueRef bitmap, limit, dirty, fence_required;
    LLVMValueRef begin, end, begin_many, end_many, save, restore;
} Marks;

typedef struct {
    LLVMValueRef ptr, len, valid, first, last, in_window;
    int bulk;
} Span;

static LLVMValueRef number(LLVMTypeRef type, uint64_t n) { return LLVMConstInt(type, n, 0); }

static LLVMValueRef atomic_load(Marks *m, LLVMTypeRef type, LLVMValueRef ptr, int ordered) {
    LLVMValueRef value = LLVMBuildLoad2(m->b, type, ptr, "");
    LLVMSetOrdering(value, LLVMAtomicOrderingAcquire);
    if (ordered) LLVMSetVolatile(value, 1);
    return value;
}

static LLVMValueRef global(LLVMModuleRef mod, LLVMTypeRef type, const char *name) {
    LLVMValueRef v = LLVMGetNamedGlobal(mod, name);
    return v ? v : LLVMAddGlobal(mod, type, name);
}

static LLVMValueRef page(Marks *m, LLVMValueRef addr) {
    return LLVMBuildLShr(m->b, addr, number(m->u64, 12), "");
}

static Span access_span(Marks *m, LLVMValueRef dst, LLVMValueRef len, LLVMValueRef limit, int one_page, int bulk) {
    LLVMBuilderRef b = m->b;
    LLVMValueRef addr = LLVMBuildPtrToInt(b, dst, m->u64, "");
    LLVMValueRef first = page(m, addr), last = first;
    if (!one_page) {
        LLVMValueRef end = LLVMBuildAdd(b, addr, LLVMBuildSub(b, len, number(m->u64, 1), ""), "");
        last = page(m, end);
    }
    LLVMValueRef within = LLVMBuildICmp(b, LLVMIntULT, addr, limit, "");
    LLVMValueRef positive = LLVMBuildIsNotNull(b, len, "");
    LLVMValueRef fits = LLVMBuildICmp(b, LLVMIntULE, len, LLVMBuildSub(b, limit, addr, ""), "");
    return (Span){dst, len, LLVMBuildAnd(b, within, LLVMBuildAnd(b, positive, fits, ""), ""),
                  first, last, LLVMBuildICmp(b, LLVMIntULT, last, number(m->u64, 1ull << 27), ""), bulk};
}

static LLVMValueRef owned(Marks *m, LLVMValueRef map, LLVMValueRef p) {
    LLVMBuilderRef b = m->b;
    LLVMValueRef index = LLVMBuildLShr(b, p, number(m->u64, 3), "");
    LLVMValueRef bits = atomic_load(m, m->u8, LLVMBuildGEP2(b, m->u8, map, &index, 1, ""), 1);
    LLVMValueRef bit = LLVMBuildTrunc(b, LLVMBuildAnd(b, p, number(m->u64, 7), ""), m->u8, "");
    return LLVMBuildIsNotNull(b, LLVMBuildAnd(b, bits, LLVMBuildShl(b, number(m->u8, 1), bit, ""), ""), "");
}

static LLVMBasicBlockRef at_block(Marks *m, LLVMBasicBlockRef before, const char *name) {
    return LLVMInsertBasicBlockInContext(m->ctx, before, name);
}

// For a bulk span the intermediate pages matter too. Scalar and fixed short writes use
// the first and last page directly.
static LLVMValueRef bulk_page(Marks *m, const Span *span, LLVMBasicBlockRef before, LLVMBasicBlockRef *loop) {
    LLVMBasicBlockRef entry = LLVMGetInsertBlock(m->b);
    *loop = at_block(m, before, "store.pages");
    LLVMBuildBr(m->b, *loop);
    LLVMPositionBuilderAtEnd(m->b, *loop);
    LLVMValueRef p = LLVMBuildPhi(m->b, m->u64, "");
    LLVMValueRef first = span->first;
    LLVMAddIncoming(p, &first, &entry, 1);
    return p;
}

static void bulk_next(Marks *m, LLVMValueRef p, LLVMValueRef last, LLVMBasicBlockRef loop, LLVMBasicBlockRef done) {
    LLVMValueRef following = LLVMBuildAdd(m->b, p, number(m->u64, 1), "");
    LLVMBasicBlockRef from = LLVMGetInsertBlock(m->b);
    LLVMAddIncoming(p, &following, &from, 1);
    LLVMBuildCondBr(m->b, LLVMBuildICmp(m->b, LLVMIntEQ, p, last, ""), done, loop);
}

// Entered with a non-null bitmap. The volatile probes and marks stay ordered with each other.
static void probe(Marks *m, LLVMValueRef map, const Span *span, unsigned count,
                  LLVMBasicBlockRef hit, LLVMBasicBlockRef miss) {
    LLVMBuilderRef b = m->b;
    for (unsigned i = 0; i < count; ++i) {
        LLVMBasicBlockRef test = at_block(m, miss, "store.owned");
        LLVMBasicBlockRef next = i + 1 == count ? miss : at_block(m, miss, "store.next");
        // The ownership bitmap covers the zero-based 39-bit guest window.
        LLVMBuildCondBr(b, LLVMBuildAnd(b, span[i].valid, span[i].in_window, ""), test, next);
        LLVMPositionBuilderAtEnd(b, test);
        if (span[i].bulk) {
            LLVMBasicBlockRef loop;
            LLVMValueRef p = bulk_page(m, &span[i], next, &loop);
            LLVMBasicBlockRef advance = at_block(m, next, "store.page.next");
            LLVMBuildCondBr(b, owned(m, map, p), hit, advance);
            LLVMPositionBuilderAtEnd(b, advance);
            bulk_next(m, p, span[i].last, loop, next);
        } else {
            LLVMValueRef first = owned(m, map, span[i].first);
            if (span[i].first == span[i].last) LLVMBuildCondBr(b, first, hit, next);
            else {
                LLVMBasicBlockRef last = at_block(m, miss, "store.last");
                LLVMBuildCondBr(b, first, hit, last);
                LLVMPositionBuilderAtEnd(b, last);
                LLVMBuildCondBr(b, owned(m, map, span[i].last), hit, next);
            }
        }
        if (next != miss) LLVMPositionBuilderAtEnd(b, next);
    }
}

static void mark_page(Marks *m, LLVMValueRef p, LLVMValueRef tag) {
    LLVMValueRef addr = LLVMBuildGEP2(m->b, m->u8, m->dirty, &p, 1, "");
    LLVMValueRef store = LLVMBuildStore(m->b, tag, addr);
    LLVMSetOrdering(store, LLVMAtomicOrderingRelease);
    LLVMSetVolatile(store, 1);
}

static LLVMValueRef make_spans(Marks *m, const Span *span, unsigned count) {
    LLVMBuilderRef b = m->b;
    LLVMValueRef array = LLVMBuildArrayAlloca(b, m->span, number(m->u64, count), "");
    for (unsigned i = 0; i < count; ++i) {
        LLVMValueRef index = number(m->u64, i);
        LLVMValueRef row = LLVMBuildGEP2(b, m->span, array, &index, 1, "");
        LLVMBuildStore(b, span[i].ptr, LLVMBuildStructGEP2(b, m->span, row, 0, ""));
        LLVMBuildStore(b, span[i].len, LLVMBuildStructGEP2(b, m->span, row, 1, ""));
    }
    return array;
}

// The original store stays in one block. Reserve before an owned store, or finish it after a late first publication.
// Only the owned or late paths allocate a masked span array or call the runtime.
static void instrument(Marks *m, LLVMValueRef ins, LLVMValueRef next, unsigned dst_operand,
                       uint64_t width, unsigned lanes, int scatter, int cmpxchg) {
    LLVMBuilderRef b = m->b;
    LLVMBasicBlockRef head = LLVMGetInstructionParent(ins);
    LLVMBasicBlockRef write = split(b, ins, "store");
    LLVMBasicBlockRef after = split(b, next, "store.done");
    LLVMBasicBlockRef mapped = at_block(m, write, "store.map");
    LLVMBasicBlockRef pre_probe = at_block(m, write, "store.pre");
    LLVMBasicBlockRef reserve = at_block(m, write, "store.reserve");
    LLVMBasicBlockRef plain = at_block(m, write, "store.plain");
    LLVMBasicBlockRef post = at_block(m, after, "store.post");
    LLVMBasicBlockRef finish = at_block(m, after, "store.finish");
    LLVMBasicBlockRef late = at_block(m, after, "store.late");
    LLVMValueRef dst = LLVMGetOperand(ins, dst_operand);
    Span *span = malloc((lanes ? lanes : 1) * sizeof *span);
    if (!span) exit(1);
    LLVMPositionBuilderAtEnd(b, head);
    LLVMValueRef limit = atomic_load(m, m->u64, m->limit, 0);
    LLVMValueRef valid = LLVMConstInt(LLVMInt1TypeInContext(m->ctx), 0, 0);
    LLVMValueRef len = width ? number(m->u64, width)
                             : LLVMBuildIntCast2(b, LLVMGetOperand(ins, 2), m->u64, 0, "");
    const unsigned count = lanes ? lanes : 1;
    const int one_page = width == 1 || (!lanes && width && width <= 4096 && !(width & (width - 1)) &&
                                      LLVMGetAlignment(ins) >= width);
    LLVMValueRef mask = lanes ? LLVMGetOperand(ins, LLVMGetNumArgOperands(ins) - 1) : NULL;
    for (unsigned i = 0; i < count; ++i) {
        LLVMValueRef address = dst, bytes = len;
        if (lanes) {
            LLVMValueRef index = number(m->i32, i), offset = number(m->u64, i * width);
            LLVMValueRef active = LLVMBuildExtractElement(b, mask, index, "");
            LLVMValueRef lane = scatter ? LLVMBuildExtractElement(b, dst, index, "")
                                        : LLVMBuildGEP2(b, m->u8, dst, &offset, 1, "");
            address = LLVMBuildSelect(b, active, lane, LLVMConstNull(m->ptr), "");
            bytes = LLVMBuildSelect(b, active, len, number(m->u64, 0), "");
        }
        span[i] = access_span(m, address, bytes, limit, one_page, !width || width > 4096);
        valid = LLVMBuildOr(b, valid, span[i].valid, "");
    }
    LLVMBuildCondBr(b, valid, mapped, write);

    LLVMPositionBuilderAtEnd(b, mapped);
    LLVMValueRef map = atomic_load(m, m->ptr, m->bitmap, 0);
    LLVMBuildCondBr(b, LLVMBuildIsNotNull(b, map, ""), pre_probe, plain);
    LLVMPositionBuilderAtEnd(b, pre_probe);
    probe(m, map, span, count, reserve, plain);
    LLVMPositionBuilderAtEnd(b, plain);
    LLVMBuildBr(b, write);

    LLVMPositionBuilderAtEnd(b, reserve);
    LLVMValueRef stack = NULL, spans = NULL;
    if (lanes) {
        stack = LLVMBuildCall2(b, LLVMGlobalGetValueType(m->save), m->save, NULL, 0, "");
        spans = make_spans(m, span, count);
    }
    LLVMValueRef pre_args[] = {lanes ? spans : dst, lanes ? number(m->u64, count) : len};
    LLVMValueRef token = LLVMBuildCall2(b, m->begin_type, lanes ? m->begin_many : m->begin, pre_args, 2, "");
    LLVMBuildBr(b, write);
    LLVMPositionBuilderBefore(b, ins);
    LLVMValueRef through[4] = {map, token, stack, spans};
    LLVMBasicBlockRef from[] = {head, plain, reserve};
    for (unsigned i = 0; i < (lanes ? 4u : 2u); ++i) {
        LLVMTypeRef t = LLVMTypeOf(through[i]);
        LLVMValueRef inputs[] = {LLVMConstNull(t), i == 0 ? map : LLVMConstNull(t), through[i]};
        through[i] = LLVMBuildPhi(b, t, "");
        LLVMAddIncoming(through[i], inputs, from, 3);
    }
    LLVMPositionBuilderAtEnd(b, write);
    LLVMValueRef tracked = LLVMBuildIsNotNull(b, through[0], "");
    LLVMValueRef reserved = LLVMBuildIsNotNull(b, through[1], "");
    if (cmpxchg) {
        LLVMValueRef wrote = LLVMBuildExtractValue(b, ins, 1, "");
        len = LLVMBuildSelect(b, wrote, len, number(m->u64, 0), "");
        valid = LLVMBuildAnd(b, valid, wrote, "");
        span[0].valid = valid;
    }
    // Finish a masked reservation even when the runtime declined it, to unwind the span allocation.
    LLVMValueRef slow = lanes ? LLVMBuildIsNotNull(b, through[2], "") : reserved;
    LLVMBuildCondBr(b, slow, finish, post);
    LLVMPositionBuilderAtEnd(b, finish);
    LLVMValueRef end_args[] = {through[1], lanes ? through[3] : dst, lanes ? number(m->u64, count) : len};
    LLVMBuildCall2(b, m->end_type, lanes ? m->end_many : m->end, end_args, 3, "");
    if (lanes) LLVMBuildCall2(b, LLVMGlobalGetValueType(m->restore), m->restore, &through[2], 1, "");
    LLVMBuildBr(b, after);

    LLVMPositionBuilderAtEnd(b, post);
    LLVMBasicBlockRef marks = at_block(m, after, "store.mark");
    LLVMBuildCondBr(b, valid, marks, after);
    LLVMPositionBuilderAtEnd(b, marks);
    LLVMValueRef tag = LLVMBuildSelect(b, tracked, number(m->u8, 2), number(m->u8, 1), "");
    for (unsigned i = 0; i < count; ++i) {
        LLVMBasicBlockRef mark = at_block(m, after, "store.mark.page");
        LLVMBasicBlockRef next_mark = at_block(m, after, "store.mark.next");
        if (count == 1) LLVMBuildBr(b, mark);  // the common valid check already covered this span
        else LLVMBuildCondBr(b, span[i].valid, mark, next_mark);
        LLVMPositionBuilderAtEnd(b, mark);
        if (span[i].bulk) {
            LLVMBasicBlockRef loop;
            LLVMValueRef p = bulk_page(m, &span[i], next_mark, &loop);
            mark_page(m, p, tag);
            bulk_next(m, p, span[i].last, loop, next_mark);
        } else {
            mark_page(m, span[i].first, tag);
            if (span[i].last != span[i].first) mark_page(m, span[i].last, tag);
            LLVMBuildBr(b, next_mark);
        }
        LLVMPositionBuilderAtEnd(b, next_mark);
    }
    LLVMBasicBlockRef fence_check = at_block(m, late, "store.fence.check");
    LLVMBasicBlockRef fence = at_block(m, late, "store.fence");
    LLVMBasicBlockRef post_probe = at_block(m, late, "store.recheck");
    LLVMBuildCondBr(b, tracked, fence_check, after);
    LLVMPositionBuilderAtEnd(b, fence_check);
    LLVMValueRef need_fence = LLVMBuildLoad2(b, m->u8, m->fence_required, "");
    LLVMBuildCondBr(b, LLVMBuildIsNotNull(b, need_fence, ""), fence, post_probe);
    LLVMPositionBuilderAtEnd(b, fence);
    LLVMBuildFence(b, LLVMAtomicOrderingSequentiallyConsistent, 0, "");
    LLVMBuildBr(b, post_probe);
    LLVMPositionBuilderAtEnd(b, post_probe);
    probe(m, through[0], span, count, late, after);
    LLVMPositionBuilderAtEnd(b, late);
    if (lanes) {
        stack = LLVMBuildCall2(b, LLVMGlobalGetValueType(m->save), m->save, NULL, 0, "");
        spans = make_spans(m, span, count);
    }
    LLVMValueRef late_args[] = {number(m->i32, 0), lanes ? spans : dst, lanes ? number(m->u64, count) : len};
    LLVMBuildCall2(b, m->end_type, lanes ? m->end_many : m->end, late_args, 3, "");
    if (lanes) LLVMBuildCall2(b, LLVMGlobalGetValueType(m->restore), m->restore, &stack, 1, "");
    LLVMBuildBr(b, after);
    free(span);
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    LLVMContextRef ctx = LLVMContextCreate();
    LLVMMemoryBufferRef buf;
    LLVMModuleRef mod;
    char *error = NULL;
    if (LLVMCreateMemoryBufferWithContentsOfFile(argv[1], &buf, &error) || LLVMParseBitcodeInContext2(ctx, buf, &mod)) {
        fprintf(stderr, "hostmark: cannot read %s: %s\n", argv[1], error ? error : "invalid bitcode");
        return 1;
    }
    LLVMTypeRef u64 = LLVMInt64TypeInContext(ctx), ptr = LLVMPointerTypeInContext(ctx, 0), i32 = LLVMInt32TypeInContext(ctx);
    LLVMTypeRef args[] = {ptr, u64};
    LLVMTypeRef end_args[] = {i32, ptr, u64};
    LLVMTypeRef begin_type = LLVMFunctionType(i32, args, 2, 0);
    LLVMTypeRef end_type = LLVMFunctionType(LLVMVoidTypeInContext(ctx), end_args, 3, 0);
    LLVMTypeRef mark_type = LLVMFunctionType(LLVMVoidTypeInContext(ctx), args, 2, 0);
    LLVMTypeRef span_type = LLVMStructTypeInContext(ctx, args, 2, 0);
    LLVMValueRef begin = LLVMGetNamedFunction(mod, "plat_mirror_native_begin");
    LLVMValueRef end = LLVMGetNamedFunction(mod, "plat_mirror_native_end");
    LLVMValueRef begin_many = LLVMGetNamedFunction(mod, "plat_mirror_native_begin_many");
    LLVMValueRef end_many = LLVMGetNamedFunction(mod, "plat_mirror_native_end_many");
    LLVMValueRef mark = LLVMGetNamedFunction(mod, "plat_mark_host_write");
    LLVMValueRef bitmap = LLVMGetNamedGlobal(mod, "plat_mirror_write_bitmap");
    if (!begin) begin = LLVMAddFunction(mod, "plat_mirror_native_begin", begin_type);
    if (!end) end = LLVMAddFunction(mod, "plat_mirror_native_end", end_type);
    if (!begin_many) begin_many = LLVMAddFunction(mod, "plat_mirror_native_begin_many", begin_type);
    if (!end_many) end_many = LLVMAddFunction(mod, "plat_mirror_native_end_many", end_type);
    if (!mark) mark = LLVMAddFunction(mod, "plat_mark_host_write", mark_type);
    if (!bitmap) bitmap = LLVMAddGlobal(mod, ptr, "plat_mirror_write_bitmap");
    LLVMTargetDataRef layout = LLVMGetModuleDataLayout(mod);
    LLVMBuilderRef b = LLVMCreateBuilderInContext(ctx);
    LLVMTypeRef u8 = LLVMInt8TypeInContext(ctx);
    const char *save_name = "llvm.stacksave", *restore_name = "llvm.stackrestore";
    Marks m = {ctx, b, u64, ptr, i32, u8, span_type, begin_type, end_type,
               bitmap, global(mod, u64, "plat_mark_host_limit"),
               global(mod, LLVMArrayType(u8, 0), "plat_win_dirty_table"), global(mod, u8, "plat_mirror_store_fence_required"),
               begin, end, begin_many, end_many,
               LLVMGetIntrinsicDeclaration(mod, LLVMLookupIntrinsicID(save_name, strlen(save_name)), &ptr, 1),
               LLVMGetIntrinsicDeclaration(mod, LLVMLookupIntrinsicID(restore_name, strlen(restore_name)), &ptr, 1)};
    for (LLVMValueRef fn = LLVMGetFirstFunction(mod); fn; fn = LLVMGetNextFunction(fn)) {
        if (fn == begin || fn == end || fn == begin_many || fn == end_many || fn == mark || !LLVMCountBasicBlocks(fn)) continue;
        LLVMSetCurrentDebugLocation2(b, NULL);
        unsigned nb = LLVMCountBasicBlocks(fn);
        LLVMBasicBlockRef *blocks = malloc(nb * sizeof *blocks);
        if (!blocks) return 1;
        LLVMGetBasicBlocks(fn, blocks);
        for (unsigned n = 0; n < nb; ++n) {
            LLVMBasicBlockRef block = blocks[n];
            for (LLVMValueRef ins = LLVMGetFirstInstruction(block), next; ins; ins = next) {
                next = LLVMGetNextInstruction(ins);
                LLVMOpcode op = LLVMGetInstructionOpcode(ins);
                LLVMValueRef dst = NULL;
                unsigned dst_operand = 0;
                LLVMTypeRef type = NULL;
                if (op == LLVMStore) {
                    dst_operand = 1;
                    dst = LLVMGetOperand(ins, dst_operand);
                    type = LLVMTypeOf(LLVMGetOperand(ins, 0));
                } else if (op == LLVMAtomicRMW || op == LLVMAtomicCmpXchg) {
                    dst = LLVMGetOperand(ins, 0);
                    type = LLVMTypeOf(LLVMGetOperand(ins, 1));
                } else if (op == LLVMCall) {
                    const char *name = LLVMGetValueName(LLVMGetCalledValue(ins));
                    if (!name) continue;
                    int scatter = !strncmp(name, "llvm.masked.scatter.", 20);
                    if (scatter || !strncmp(name, "llvm.masked.store.", 18)) {
                        LLVMValueRef base = LLVMGetOperand(ins, 1);
                        if (!scatter && local(base)) continue;
                        LLVMTypeRef vec = LLVMTypeOf(LLVMGetOperand(ins, 0)), elem = LLVMGetElementType(vec);
                        unsigned long long width = LLVMSizeOfTypeInBits(layout, elem);
                        if (LLVMGetTypeKind(vec) != LLVMVectorTypeKind || !width || width % 8 || width / 8 > 4096) {
                            fprintf(stderr, "hostmark: unsupported masked element in %s\n", argv[1]);
                            return 1;
                        }
                        const unsigned lanes = LLVMGetVectorSize(vec);
                        instrument(&m, ins, next, 1, width / 8, lanes, scatter, 0);
                        continue;
                    }
                    if (!strncmp(name, "llvm.vp.store.", 14) || !strncmp(name, "llvm.vp.scatter.", 16)) {
                        fprintf(stderr, "hostmark: unhandled write %s in %s\n", name, argv[1]);
                        return 1;
                    }
                    if (!strncmp(name, "llvm.memcpy.", 12) || !strncmp(name, "llvm.memmove.", 13) ||
                        !strncmp(name, "llvm.memset.", 12) || !strcmp(name, "memcpy") || !strcmp(name, "memset") ||
                        !strcmp(name, "memmove"))
                        dst = LLVMGetOperand(ins, 0);
                }
                if (!dst || local(dst)) continue;
                const uint64_t width = type ? LLVMStoreSizeOfType(layout, type) : 0;
                if (type && !width) continue;
                instrument(&m, ins, next, dst_operand, width, 0, 0, op == LLVMAtomicCmpXchg);
            }
        }
        free(blocks);
    }
    if (LLVMVerifyModule(mod, LLVMReturnStatusAction, &error)) {
        fprintf(stderr, "hostmark: invalid IR after instrumenting %s:\n%s", argv[1], error);
        LLVMDisposeMessage(error);
        return 1;
    }
    LLVMDisposeMessage(error);
    return LLVMWriteBitcodeToFile(mod, argv[2]) != 0;
}
