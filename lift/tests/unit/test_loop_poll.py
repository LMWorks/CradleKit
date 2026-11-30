# SPDX-License-Identifier: GPL-3.0-or-later
"""options.loop_poll: the polls' placement per scope in the C, and, run natively, that a poll is a safepoint: when the
flag is set the guest registers the function keeps in locals are in the Cpu at rt_poll, and the loop goes on with them."""
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import runner  # noqa: E402
import sample  # noqa: E402

SRC = r"""
    .text
    .p2align 2
    .globl fn_sum
fn_sum:                         // x0 = array of x1 longs: their sum in x0
    mov x2, #0
    mov x3, #0
1:  ldr x4, [x0, x3, lsl #3]
    add x2, x2, x4
    add x3, x3, #1
    cmp x3, x1
    b.lt 1b                     // a call-free loop that waits on nothing: no barrier under scope "wait"
    mov x0, x2
    ret
    .globl fn_wait
fn_wait:
2:  ldr w1, [x0]
    cbz w1, 2b                  // a wait on memory: the barrier's loop
    ret
    .globl fn_calls
fn_calls:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    mov x19, x0
3:  bl fn_leaf
    subs x19, x19, #1
    b.ne 3b                     // a loop with a call
    ldp x29, x30, [sp], #16
    ret
    .globl fn_leaf
fn_leaf:
    ret
"""

HOOKS = r"""
static int polls, keep;
static uint64_t seen[64][2];
void rt_poll(Cpu *c) {
    if (polls < 64) { seen[polls][0] = c->x[3]; seen[polls][1] = c->x[2]; }
    polls++;
    __atomic_store_n(&c->poll, (uint32_t)keep, __ATOMIC_RELAXED);
}
"""

BODY = r"""
    static uint64_t a[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    c->x[0] = (uint64_t)(uintptr_t)a; c->x[1] = 10;
    keep = 1; c->poll = 1;
    CALL(f_@SUM@);
    if (c->x[0] != 55) { printf("sum %llu\n", (unsigned long long)c->x[0]); return 1; }
    // a poll at each of the 9 back-edges taken; at the k-th, x3 = k + 1 and x2 = 1 + ... + (k + 1)
    if (polls != 9) { printf("polls %d\n", polls); return 1; }
    for (int k = 0; k < 9; k++)
        if (seen[k][0] != (uint64_t)k + 1 || seen[k][1] != (uint64_t)(k + 1) * (k + 2) / 2) {
            printf("poll %d: x3 %llu x2 %llu\n", k, (unsigned long long)seen[k][0], (unsigned long long)seen[k][1]);
            return 1;
        }
    polls = 0; keep = 0; c->poll = 1;   // rt_poll clears it: one poll, then none
    c->x[0] = (uint64_t)(uintptr_t)a; c->x[1] = 10;
    CALL(f_@SUM@);
    if (c->x[0] != 55 || polls != 1) { printf("once: %d polls\n", polls); return 1; }
    printf("ok\n");
    return 0;
"""


@unittest.skipUnless(sample.available() and shutil.which('clang') and sys.platform != 'win32',
                     'needs clang, ld.lld and llvm-objcopy, and a POSIX host')
class LoopPoll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.syms = sample.build(SRC)

    def lifted(self, name, options):
        code, out, gen_out = runner.run(name, SRC, options, 'return 0;', 'void rt_poll(Cpu *c) { (void)c; }')
        self.assertEqual(code, 0, out)
        text = ''.join(p.read_text() for p in sorted((gen_out / 'main').glob('main_0*.c')))
        fns = {}
        for part in text.split('\nvoid f_')[1:]:
            fns[int(part[:part.index('(')], 16)] = part
        return {k: fns[v].count('RT_POLL_PENDING(c)') for k, v in self.syms.items() if k.startswith('fn_')}

    def test_scopes(self):
        self.assertEqual(self.lifted('none', ''), {'fn_sum': 0, 'fn_wait': 0, 'fn_calls': 0, 'fn_leaf': 0})
        self.assertEqual(self.lifted('all', 'loop_poll = true\n'),
                         {'fn_sum': 1, 'fn_wait': 1, 'fn_calls': 1, 'fn_leaf': 0})
        self.assertEqual(self.lifted('cf', 'loop_poll = true\nloop_poll_scope = "call_free"\n'),
                         {'fn_sum': 1, 'fn_wait': 1, 'fn_calls': 0, 'fn_leaf': 0})
        self.assertEqual(self.lifted('bar', 'loop_poll = true\nloop_poll_scope = "barrier"\n'),
                         {'fn_sum': 0, 'fn_wait': 1, 'fn_calls': 0, 'fn_leaf': 0})

    def test_nosync(self):
        # loop_poll_sync = false: the call alone, no register stores around it
        code, out, gen_out = runner.run('nosync', SRC, 'loop_poll = true\nloop_poll_sync = false\n', 'return 0;',
                                        'void rt_poll(Cpu *c) { (void)c; }')
        self.assertEqual(code, 0, out)
        text = ''.join(p.read_text() for p in sorted((gen_out / 'main').glob('main_0*.c')))
        self.assertEqual(text.count('if (__builtin_expect(RT_POLL_PENDING(c), 0)) rt_poll(c);'), 3)

    def test_safepoint(self):
        for locals_ in (10, 0):   # registers in locals, and in the Cpu throughout
            code, out, _ = runner.run(f'poll{locals_}', SRC, f'loop_poll = true\nreg_locals = {locals_}\n',
                                      BODY.replace('@SUM@', f"{self.syms['fn_sum']:x}"), HOOKS)
            self.assertEqual((code, out.strip()), (0, 'ok'), out)


if __name__ == '__main__':
    unittest.main()
