// SPDX-License-Identifier: GPL-3.0-or-later
// Instrument a native host translation unit after optimization. Track writes through unknown pointers;
// a local allocation or static object cannot be a guest destination.
#include <stdio.h>
#include <string.h>
#include <llvm-c/Core.h>
#include <llvm-c/BitReader.h>
#include <llvm-c/BitWriter.h>
#include <llvm-c/Target.h>

static int local(LLVMValueRef p) {
    while (LLVMIsAGetElementPtrInst(p) || LLVMIsABitCastInst(p) || LLVMIsAAddrSpaceCastInst(p))
        p = LLVMGetOperand(p, 0);
    return LLVMIsAAllocaInst(p) || LLVMIsAGlobalValue(p);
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
    LLVMTypeRef u64 = LLVMInt64TypeInContext(ctx), ptr = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef args[] = {ptr, u64};
    LLVMTypeRef ft = LLVMFunctionType(LLVMVoidTypeInContext(ctx), args, 2, 0);
    LLVMValueRef mark = LLVMGetNamedFunction(mod, "plat_mark_host_write");
    if (!mark) mark = LLVMAddFunction(mod, "plat_mark_host_write", ft);
    LLVMTargetDataRef layout = LLVMGetModuleDataLayout(mod);
    LLVMBuilderRef b = LLVMCreateBuilderInContext(ctx);
    for (LLVMValueRef fn = LLVMGetFirstFunction(mod); fn; fn = LLVMGetNextFunction(fn)) {
        if (fn == mark) continue;
        for (LLVMBasicBlockRef block = LLVMGetFirstBasicBlock(fn); block; block = LLVMGetNextBasicBlock(block)) {
            for (LLVMValueRef ins = LLVMGetFirstInstruction(block), next; ins; ins = next) {
                next = LLVMGetNextInstruction(ins);
                LLVMOpcode op = LLVMGetInstructionOpcode(ins);
                LLVMValueRef dst = NULL, len = NULL;
                LLVMTypeRef type = NULL;
                if (op == LLVMStore) {
                    dst = LLVMGetOperand(ins, 1);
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
                        if (LLVMGetTypeKind(vec) != LLVMVectorTypeKind || width % 8) {
                            fprintf(stderr, "hostmark: unsupported masked element in %s\n", argv[1]);
                            return 1;
                        }
                        LLVMValueRef mask = LLVMGetOperand(ins, LLVMGetNumArgOperands(ins) - 1);
                        LLVMPositionBuilderBefore(b, next);
                        for (unsigned i = 0; i < LLVMGetVectorSize(vec); i++) {
                            LLVMValueRef idx = LLVMConstInt(LLVMInt32TypeInContext(ctx), i, 0);
                            LLVMValueRef active = LLVMBuildExtractElement(b, mask, idx, "");
                            LLVMValueRef offset = LLVMConstInt(u64, i * (width / 8), 0);
                            LLVMValueRef lane = scatter ? LLVMBuildExtractElement(b, base, idx, "") :
                                LLVMBuildGEP2(b, LLVMInt8TypeInContext(ctx), base, &offset, 1, "");
                            LLVMValueRef v[] = {LLVMBuildSelect(b, active, lane, LLVMConstNull(ptr), ""),
                                                LLVMBuildSelect(b, active, LLVMConstInt(u64, width / 8, 0), LLVMConstNull(u64), "")};
                            LLVMBuildCall2(b, ft, mark, v, 2, "");
                        }
                        continue;
                    }
                    if (!strncmp(name, "llvm.vp.store.", 14) || !strncmp(name, "llvm.vp.scatter.", 16)) {
                        fprintf(stderr, "hostmark: unhandled write %s in %s\n", name, argv[1]);
                        return 1;
                    }
                    if (!strncmp(name, "llvm.memcpy.", 12) || !strncmp(name, "llvm.memmove.", 13) ||
                        !strncmp(name, "llvm.memset.", 12) || !strcmp(name, "memcpy") || !strcmp(name, "memset") ||
                        !strcmp(name, "memmove")) {
                        dst = LLVMGetOperand(ins, 0);
                        len = LLVMGetOperand(ins, 2);
                    }
                }
                if (!dst || local(dst)) continue;
                LLVMPositionBuilderBefore(b, next);
                if (type) len = LLVMConstInt(u64, LLVMStoreSizeOfType(layout, type), 0);
                else len = LLVMBuildIntCast2(b, len, u64, 0, "");
                if (op == LLVMAtomicCmpXchg)
                    len = LLVMBuildSelect(b, LLVMBuildExtractValue(b, ins, 1, ""), len, LLVMConstNull(u64), "");
                LLVMValueRef v[] = {dst, len};
                LLVMBuildCall2(b, ft, mark, v, 2, "");
            }
        }
    }
    return LLVMWriteBitcodeToFile(mod, argv[2]) != 0;
}
