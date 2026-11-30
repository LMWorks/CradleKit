# SPDX-License-Identifier: GPL-3.0-or-later
"""options.abi: a sample with calls, an indirect call through rt_dispatch, a tail call, callee-saved registers, an SVC
and a loop poll, run natively under the C convention and the pinned one (cradlelift/regs.py "Pinned ABI"), with
preserve_none and the platform convention and several register counts. Every run must end in the same guest state, and
the Cpu must hold every guest register where the runtime reads it (the SVC, the poll)."""
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import runner  # noqa: E402
import sample  # noqa: E402

SRC = r"""
    .text
    .p2align 2
    .globl fn_main
fn_main:                        // x0 = count, x1 = array of longs
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x19, x0
    mov x20, x1
    mov x21, #0
1:  ldr x0, [x20], #8
    mov x1, x21
    bl fn_add                   // a direct call: x0 = x0 + x1 + 1, x9 clobbered
    mov x21, x0
    subs x19, x19, #1
    b.ne 1b                     // a loop with a call (a poll under loop_poll)
    adr x9, fn_add
    mov x0, x21
    mov x1, #100
    blr x9                      // an indirect call: rt_dispatch
    mov x22, x0
    mov x8, #77
    mov x3, #3
    svc #0x1                    // the hook checks the registers and sets x0, x1
    add x0, x0, x22
    add x0, x0, x1
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    b fn_tail                   // a tail call
    .globl fn_add
fn_add:
    add x0, x0, x1
    add x0, x0, #1
    mov x9, #5
    ret
    .globl fn_tail
fn_tail:
    add x0, x0, #3
    mov x2, #2
    ret
"""

HOOKS = r"""
LIFTED(f_@ADD@);
static int svcs, bad;
static uint64_t stack_top;
void rt_svc(Cpu *c, uint32_t imm, uint64_t pc) {
    (void)pc;
    svcs++;
    // the Cpu holds the guest registers here: x19 counted down to 0, x20 past the array, x21 the sum, x22 the
    // indirect call's value, the frame on the stack
    if (imm != 1 || c->x[8] != 77 || c->x[3] != 3 || c->x[19] != 0 || c->x[21] != 14 || c->x[22] != 115 ||
        c->sp != stack_top - 48 || c->x[29] != c->sp || c->x[30] != @RET@) {
        printf("svc: x8 %llu x19 %llu x21 %llu x22 %llu sp %llx x29 %llx x30 %llx\n", (unsigned long long)c->x[8],
               (unsigned long long)c->x[19], (unsigned long long)c->x[21], (unsigned long long)c->x[22],
               (unsigned long long)c->sp, (unsigned long long)c->x[29], (unsigned long long)c->x[30]);
        bad = 1;
    }
    c->x[0] = c->x[0] * 2 + c->x[8];
    c->x[1] = 1000;
}
#if RT_ABI_PINNED
RT_PIN_FN(rt_dispatch_p) {
    if (c->pc == @ADDQ@) __attribute__((musttail)) return f_@ADD@(c, RT_PIN_PASS);
    exit(3);
}
#else
void rt_dispatch(Cpu *c) {
    if (c->pc == @ADDQ@) __attribute__((musttail)) return f_@ADD@(c);
    exit(3);
}
#endif
static int polls;
void rt_poll(Cpu *c) {
    // a safepoint: x20 walks the array, x21 the running sum
    polls++;
    if (c->x[20] != (uint64_t)(uintptr_t)arr + 8 * (uint64_t)polls) bad = 1;
    __atomic_store_n(&c->poll, 1, __ATOMIC_RELAXED);
}
"""

BODY = r"""
    stack_top = c->sp;
    c->x[0] = 4; c->x[1] = (uint64_t)(uintptr_t)arr;
    c->x[19] = 0x1919; c->x[20] = 0x2020; c->x[21] = 0x2121; c->x[22] = 0x2222; c->x[29] = 0x2929;
    c->x[30] = 0x3030; c->poll = 1;
    CALL(f_@MAIN@);
    printf("x0 %llu svcs %d polls %d bad %d\n", (unsigned long long)c->x[0], svcs, polls, bad);
    for (int i = 0; i < 31; i++) printf("x%d %llx\n", i, (unsigned long long)c->x[i]);
    printf("sp %llx\n", (unsigned long long)(c->sp - stack_top));
    return bad;
"""

import platform  # noqa: E402
WIDE = 23 if platform.machine().lower() in ("arm64", "aarch64") else 10   # (x86-64 preserve_none: 10 at most)
CONFIGS = ['', 'abi = "pinned"\n', 'abi = "pinned"\nabi_regs = 12\n', 'abi = "pinned"\nabi_regs = 1\n',
           f'abi = "pinned"\nabi_cc = "preserve_none"\nabi_regs = {WIDE}\n',
           'abi = "pinned"\nabi_cc = "preserve_none"\nabi_regs = 10\nreg_locals = 0\n']


@unittest.skipUnless(sample.available() and shutil.which('clang') and sys.platform != 'win32',
                     'needs clang, ld.lld and llvm-objcopy, and a POSIX host')
class Abi(unittest.TestCase):
    def run_all(self, extra):
        _, syms = sample.build(SRC)
        hooks = HOOKS.replace('@ADD@', f"{syms['fn_add']:x}").replace('@ADDQ@', f"{syms['fn_add']:#x}ull")
        # the guest return address of the indirect call (blr x9) is in x30 at the SVC
        hooks = 'static uint64_t arr[4] = {1, 2, 3, 4};\n' + hooks.replace('@RET@', '0x%xull' % (
            syms['fn_main'] + 4 * 17))
        body = BODY.replace('@MAIN@', f"{syms['fn_main']:x}")
        outs = []
        for k, opts in enumerate(CONFIGS):
            code, out, _ = runner.run(f'abi{k}', SRC, opts + extra, body, hooks, defines=['RUNNER_DISPATCH'])
            self.assertEqual(code, 0, f'{opts!r}: {out}')
            outs.append(out)
        # every configuration agrees
        for opts, out in zip(CONFIGS[1:], outs[1:]):
            self.assertEqual(out, outs[0], opts)
        return outs[0]

    def test_abi(self):
        out = self.run_all('')
        self.assertIn('svcs 1 polls 0', out)

    def test_abi_poll(self):
        out = self.run_all('loop_poll = true\n')
        self.assertIn('svcs 1 polls 3', out)


if __name__ == '__main__':
    unittest.main()
