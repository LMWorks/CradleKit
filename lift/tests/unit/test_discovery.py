# SPDX-License-Identifier: GPL-3.0-or-later
"""Function discovery (gen.discover) and jump-table recovery (jumptables.resolve) on small hand-assembled samples."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import sample  # noqa: E402
from cradlelift import gen, jumptables  # noqa: E402
from cradlelift.module import Module  # noqa: E402
from cradlelift.options import Options  # noqa: E402

DISCOVERY = r"""
    .text
    .p2align 2
    .globl main_fn
main_fn:                        // a seed (RELATIVE relocation)
    bl callee                   // BL target: a start
    adrp x1, by_adrp
    add x1, x1, :lo12:by_adrp   // materialised by ADRP + ADD: a start
    adrp x12, clobbered
    add x12, x10, x11           // writes x12: the next add is not page(clobbered) + lo12
    add x12, x12, :lo12:clobbered
    cbz x3, far                 // a branch into the middle of callee2: a start by the fixpoint
    adr x2, anchor              // a jump-table anchor (ADD register form right after): not a start
    ldrb w3, [x4, x5]
    add x2, x2, w3, sxtb #2
    br x2
anchor:
    ret
callee:
    nop
clobbered:                      // only a broken ADRP pairing makes this a start
    nop
    ret
by_adr:
    ret
by_adrp:
    adr x0, by_adr              // materialised by ADR (no br in the next 16 instructions): a start
    ret
callee2:
    nop
far:
    ret
    .word 0                     // the linker's padding (udf #0) ...
padded:                         // ... then PACIBSP: a start only with options.padded_starts
    .inst 0xd503237f
    ret
    .word 0
thunk:                          // no prologue after padding (Orbitals main+0x4101cb0, a thunk): a start too
    ldr x0, [x0]                // (a tail call by B: a BR here would make by_adr's ADR a jump-table anchor)
    b far
"""

JUMPTABLE = r"""
    .text
    .p2align 2
    .globl sw
sw:                             // clang's dense switch: bounds check, byte table, ADR anchor, add, br
    cmp w0, #3
    b.hi def
    adrp x8, tbl
    add x8, x8, :lo12:tbl
    adr x9, case0
    ldrb w10, [x8, w0, uxtw]
    add x9, x9, x10, lsl #2
    br x9
case0:
    mov w0, #10
    ret
case1:
    mov w0, #11
    ret
case2:
    mov w0, #12
    ret
case3:
    mov w0, #13
    ret
def:
    mov w0, #0
    ret
    .globl unbounded
unbounded:                      // no bounds check: the table's extent is unknown, so nothing is resolved
    adrp x8, tbl
    add x8, x8, :lo12:tbl
    adr x9, u0
    ldrb w10, [x8, w0, uxtw]
    add x9, x9, x10, lsl #2
    br x9
u0:
    ret
    .section .rodata
tbl:
    .byte (case0 - case0) >> 2, (case1 - case0) >> 2, (case2 - case0) >> 2, (case3 - case0) >> 2
"""

SWITCH_C = r"""
// 16 cases: recent LLVM wants at least 13 for an AArch64 jump table
int a(int); int b(int); int c(int); int d(int);
int dispatch(unsigned k, int x) {
    int r;
    switch (k) {
    case 0: r = a(x) + 3; break;
    case 1: r = b(x) - 10; break;
    case 2: r = c(x) ^ 17; break;
    case 3: r = d(x) | 24; break;
    case 4: r = a(x) & 31; break;
    case 5: r = b(x) * 38; break;
    case 6: r = c(x) + 45; break;
    case 7: r = d(x) - 52; break;
    case 8: r = a(x) ^ 59; break;
    case 9: r = b(x) | 66; break;
    case 10: r = c(x) & 73; break;
    case 11: r = d(x) * 80; break;
    case 12: r = a(x) + 87; break;
    case 13: r = b(x) - 94; break;
    case 14: r = c(x) ^ 101; break;
    case 15: r = d(x) | 108; break;
    default: r = 0;
    }
    return r * x;
}
int a(int x) { __asm__ volatile("" : "+r"(x)); return x; } int b(int x) { __asm__ volatile("" : "+r"(x)); return x; }
int c(int x) { __asm__ volatile("" : "+r"(x)); return x; } int d(int x) { __asm__ volatile("" : "+r"(x)); return x; }
"""


def module(src, seeds, kind='s', cflags=()):
    text, syms = sample.build(src, kind, cflags)
    path = sample.nso(text, [syms[s] - sample.BASE for s in seeds])
    return Module('main', path, sample.BASE, 'c'), syms


@unittest.skipUnless(sample.available(), 'needs clang with the AArch64 target, ld.lld and llvm-objcopy')
class Discovery(unittest.TestCase):
    def starts(self, opt):
        mod, syms = module(DISCOVERY, ['main_fn'])
        idx, stats = gen.discover(mod, opt)
        names = {a: n for n, a in syms.items()}
        return {names.get(int(mod.lo + 4 * i), hex(int(mod.lo + 4 * i))) for i in idx}, stats

    def test_default(self):
        got, stats = self.starts(Options())
        self.assertEqual(got, {'main_fn', 'callee', 'by_adr', 'by_adrp', 'far', 'padded', 'thunk'})
        self.assertEqual(stats['padded_starts_new'], 2)

    def test_legacy_dkb(self):
        # DKB's discovery: no ADRP clobber check, no padded prologues
        got, stats = self.starts(Options(adrp_clobber_check=False, padded_starts=False))
        self.assertEqual(got, {'main_fn', 'callee', 'clobbered', 'by_adr', 'by_adrp', 'far'})
        self.assertNotIn('padded_starts', stats)


@unittest.skipUnless(sample.available(), 'needs clang with the AArch64 target, ld.lld and llvm-objcopy')
class JumpTables(unittest.TestCase):
    def test_byte_table(self):
        mod, syms = module(JUMPTABLE, ['sw', 'unbounded'])
        br = next(a for a in range(syms['sw'], syms['case0'], 4) if (mod.word(a) & 0xFFFFFC1F) == 0xD61F0000)
        got = jumptables.resolve(mod, br, syms['sw'], syms['unbounded'])
        self.assertEqual(got, sorted(syms[f'case{i}'] for i in range(4)))

    def test_unbounded_is_not_resolved(self):
        mod, syms = module(JUMPTABLE, ['sw', 'unbounded'])
        br = next(a for a in range(syms['unbounded'], syms['u0'], 4) if (mod.word(a) & 0xFFFFFC1F) == 0xD61F0000)
        self.assertFalse(jumptables.resolve(mod, br, syms['unbounded'], mod.hi))
        self.assertTrue(jumptables.is_computed(mod, br, syms['unbounded']))

    def test_clang_switch(self):
        # Whatever form this clang gives a 16-case switch, its table resolves to 16 distinct in-function targets.
        mod, syms = module(SWITCH_C, ['dispatch'], kind='c', cflags=('-fno-inline',))
        entry = syms['dispatch']
        end = min(a for n, a in syms.items() if a > entry and not n.startswith('$'))
        brs = [a for a in range(entry, end, 4) if (mod.word(a) & 0xFFFFFC1F) == 0xD61F0000]
        self.assertEqual(len(brs), 1, 'clang made no jump table of the switch')
        got = jumptables.resolve(mod, brs[0], entry, end)
        self.assertTrue(got)
        self.assertEqual(len(got), 16)
        self.assertTrue(all(entry <= t < end for t in got))


if __name__ == '__main__':
    unittest.main()
