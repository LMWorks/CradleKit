# SPDX-License-Identifier: GPL-3.0-or-later
"""options.dirty_marks run natively: the pages a lifted function writes are marked in the dirty table, for each
dirty_marks_skip and with and without dirty_marks_group, and what the variants leave unmarked is the guest stack only.
(tests/diff/*.py --option dirty_marks=true checks every store form's marks against the memory it changed.)"""
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import runner  # noqa: E402
import sample  # noqa: E402

from cradlelift.gen import Emitter  # noqa: E402
from cradlelift.lifter import Insn, Lifter  # noqa: E402
from cradlelift.options import Options  # noqa: E402


class GroupBoundaries(unittest.TestCase):
    def test_group_stops_at_unclassified_calls(self):
        opt = Options(dirty_marks=True, dirty_marks_skip='none', dirty_marks_group=True, setjmp='none')
        emit = Emitter(type('Module', (), {'name': 'main'})(), set(), opt=opt)
        lift = Lifter(0, options=opt)
        first = lift.ldst_reg(0xf9000001)  # str x1, [x0]
        last = lift.ldst_reg(0xf9000401)   # str x1, [x0, #8]
        # L[DS,DU]{MAX,MIN}L x2, x3, [x4].
        atomics = [lift.atomic(0xf8620083 | (opc << 12)) for opc in range(4, 8)]
        pure = Insn('op', 'c->x[5] = LD64(c->x[6]);')
        self.assertTrue(emit.dirty_marks_plan([first, pure, last], 0, 12, set(), {}))
        for barrier in [*atomics, Insn('op', 'unknown_helper (c);')]:
            with self.subTest(code=barrier.code):
                self.assertFalse(emit.dirty_marks_plan([first, barrier, last], 0, 12, set(), {}))


class FrameMarks(unittest.TestCase):
    def test_constant_offsets_and_guard_edge(self):
        opt = Options(dirty_marks=True, dirty_marks_skip='frame', dirty_marks_group=False, setjmp='none')
        emit = Emitter(type('Module', (), {'name': 'main'})(), set(), opt=opt)
        lift = Lifter(0, simd='c', options=opt)
        setup = lift.lift(0x910003fd, 0)  # mov x29, sp
        stores = [lift.lift(w, i * 4) for i, w in enumerate((
            0xf90007e0,  # str x0, [sp, #8]
            0xf8216be0,  # str x0, [sp, x1]
            0x3ca16be0,  # str q0, [sp, x1]
            0xf90007a0,  # str x0, [x29, #8]
            0xf8216ba0,  # str x0, [x29, x1]
            0xf90007a0,  # str x0, [x29, #8], also reached via the guard
        ), 1)]
        self.assertNotIn('RT_PRESTORE', stores[0].code)
        for store in stores[1:]:
            self.assertIn('RT_PRESTORE', store.code)
        plan = emit.dirty_marks_plan([setup, *stores], 0, 28, set(),
                                     {0: (None, 24, 'positive32', 0, None)},
                                     [[1, 6], [2], [3], [4], [5], [6], []])
        self.assertEqual(set(plan), {4})
        self.assertIn('ST64(ea,', plan[4])
        self.assertNotIn('RT_PRESTORE', plan[4])
        self.assertNotIn('RT_MARK', plan[4])


SRC = r"""
    .text
    .p2align 2
    .globl fn_store
fn_store:                       // x0: a buffer; stores across a page boundary, a frame, a stack slot
    stp x29, x30, [sp, #-32]!
    mov x29, sp
    str x1, [x29, #16]          // the frame: stack
    str x1, [sp, #24]           // the stack
    str x1, [x0, #0xff8]        // the last 8 bytes of page 0 of the buffer
    str w1, [x0, #0x1000]       // page 1: grouped with the one above (one base, a span of 12 bytes)
    strh w1, [x0, #0x1004]
    add x2, x0, #0x3000
    stp x1, x1, [x2]            // page 3
    add x0, x0, #0x5000         // the base changes: the group above ends here
    str x1, [x0]                // page 5
    ldp x29, x30, [sp], #32
    ret
"""

BODY = r"""
    static uint8_t buf[0x8000] __attribute__((aligned(4096)));
    c->x[0] = (uint64_t)(uintptr_t)buf; c->x[1] = 0x1122334455667788ull;
    CALL(f_@F@);
    uint64_t n = 0;
    for (uint64_t p = 0; p < 8; p++) {
        int marked = !!plat_win_dirty_table[(((uint64_t)(uintptr_t)buf >> 12) + p) & plat_win_dirty_mask];
        int expect = p == 0 || p == 1 || p == 3 || p == 5;
        if (marked != expect) { printf("buffer page %llu: marked %d\n", (unsigned long long)p, marked); return 1; }
        n += marked;
    }
    uint64_t sp = (uint64_t)(uintptr_t)(stack + (1 << 16)) - 32;
    printf("stack %d\n", !!plat_win_dirty_table[(sp >> 12) & plat_win_dirty_mask]);
    return n == 4 ? 0 : 1;
"""


@unittest.skipUnless(sample.available() and shutil.which('clang') and sys.platform != 'win32',
                     'needs clang, ld.lld and llvm-objcopy, and a POSIX host')
class DirtyMarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, syms = sample.build(SRC)
        cls.body = BODY.replace('@F@', f"{syms['fn_store']:x}")

    def run_with(self, name, options):
        code, out, gen_out = runner.run(name, SRC, 'dirty_marks = true\n' + options, self.body)
        self.assertEqual(code, 0, out)
        text = ''.join(p.read_text() for p in sorted((gen_out / 'main').glob('main_0*.c')))
        return out.strip(), text.count('RT_MARK(')

    def test_variants(self):
        # (stack page marked, marks in the C): the frame and SP stores, then the grouped pair of buffer stores
        self.assertEqual(self.run_with('none', 'dirty_marks_skip = "none"\ndirty_marks_group = false\n'),
                         ('stack 1', 6))
        self.assertEqual(self.run_with('sp', 'dirty_marks_skip = "sp"\ndirty_marks_group = false\n'), ('stack 1', 6))
        self.assertEqual(self.run_with('frame', 'dirty_marks_group = false\n'), ('stack 0', 3))
        self.assertEqual(self.run_with('group', ''), ('stack 0', 3))   # the defaults: frame, grouped

    def test_off(self):
        code, out, gen_out = runner.run('off', SRC, '', 'return 0;')
        self.assertEqual(code, 0, out)
        self.assertNotIn('RT_MARK', ''.join(p.read_text() for p in (gen_out / 'main').glob('main_0*.c')))

    def test_prestore_pair(self):
        src = """
            .text
            .globl fn_pair
        fn_pair:
            stp x1, x2, [x0]
            ret
        """
        _, syms = sample.build(src)
        hooks = """
            static unsigned phase;
            static uint64_t data[2];
            static uint8_t bitmap[(PLAT_WIN_DEFAULT_SPAN >> 15) + 1];
            static int before(uint64_t addr, uint64_t n) {
                if (phase != 0 || addr != (uintptr_t)data || n != 16 || data[0] || data[1]) abort();
                phase = 1;
                return 7;
            }
            static void after(int token, uint64_t addr, uint64_t n) {
                if (phase != 1 || addr != (uintptr_t)data || n != 16 || token != 7 || data[0] != 2 || data[1] != 3)
                    abort();
                phase = 2;
            }
        """
        body = f"""
            uint64_t page = (uintptr_t)data >> 12;
            bitmap[page >> 3] = 1u << (page & 7);
            plat_mirror_write_bitmap = bitmap;
            test_prestore = before;
            test_poststore = after;
            c->x[0] = (uintptr_t)data; c->x[1] = 2; c->x[2] = 3;
            CALL(f_{syms['fn_pair']:x});
            return phase != 2;
        """
        code, out, gen_out = runner.run('prestore-pair', src, 'dirty_marks = true\ndirty_marks_skip = "none"\ndirty_marks_group = false\n',
                                        body, hooks=hooks)
        self.assertEqual(code, 0, out)
        text = ''.join(p.read_text() for p in (gen_out / 'main').glob('main_0*.c'))
        self.assertIn('RT_PRESTORE(ea, 16, ST64', text)

    def test_prestore_run(self):
        src = """
            .text
            .globl fn_run
        fn_run:
            mov x29, sp
            str x1, [x29, #-8]
            str x1, [sp, #-16]
            str x1, [x0]
            str x2, [x0, #8]
            add x3, x3, #1
            str x3, [x0, #16]
            str x4, [x0, #32]
            ret
        """
        hooks = """
            static uint64_t data[1024] __attribute__((aligned(4096)));
            static unsigned calls;
            static uint8_t bitmap[PLAT_WIN_DEFAULT_SPAN >> 15];
            static int before(uint64_t addr, uint64_t n) {
                if ((!calls && (addr != (uintptr_t)(data + 510) || n != 24)) ||
                    (calls && (addr != (uintptr_t)(data + 514) || n != 8))) abort();
                return ++calls;
            }
            static void after(int token, uint64_t addr, uint64_t n) {
                if (token == 1 && (data[510] != 1 || data[511] != 2 || data[512] != 4 || data[514])) abort();
                if (token == 2 && data[514] != 4) abort();
            }
        """
        body = """
            uint64_t second = ((uintptr_t)data >> 12) + 1;
            test_prestore = before;
            test_poststore = after;
            c->x[0] = (uintptr_t)(data + 510);
            c->x[1] = 1; c->x[2] = 2; c->x[3] = 3; c->x[4] = 4;
            CALL(f_@F@);
            if (calls || data[512] != 4) return 1;
            memset(data, 0, sizeof data);
            c->x[3] = 3;
            plat_mirror_write_bitmap = bitmap;
            CALL(f_@F@);
            if (calls || data[512] != 4) return 1;
            memset(data, 0, sizeof data);
            c->x[3] = 3;
            bitmap[second >> 3] = 1u << (second & 7);
            CALL(f_@F@);
            return calls != 2 || data[513];
        """
        _, syms = sample.build(src)
        code, out, gen_out = runner.run('prestore-run', src,
            'dirty_marks = true\ndirty_marks_skip = "frame"\ndirty_marks_group = false\n',
            body.replace('@F@', f'{syms["fn_run"]:x}'), hooks=hooks)
        self.assertEqual(code, 0, out)
        text = ''.join(p.read_text() for p in (gen_out / 'main').glob('main_0*.c'))
        self.assertEqual(text.count('RT_PRESTORE('), 2)
        self.assertEqual(text.count('RT_MARK('), 2)


# A function whose last instruction is a call falls through, in the CFG, past its own end: the frame-pointer
# dataflow must not index that successor (it raised IndexError on every real game with dirty_marks on).
SRC_TAIL = r"""
    .text
    .p2align 2
    .globl fn_tail
fn_tail:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    str x1, [x29, #8]
    bl fn_leaf
    .globl fn_leaf
fn_leaf:
    ret
"""


@unittest.skipUnless(sample.available() and shutil.which('clang') and sys.platform != 'win32',
                     'needs clang, ld.lld and llvm-objcopy, and a POSIX host')
class DirtyMarksTailCall(unittest.TestCase):
    def test_frame_skip_with_a_trailing_call(self):
        code, out, gen_out = runner.run('tail', SRC_TAIL, 'dirty_marks = true\n', 'return 0;')
        self.assertEqual(code, 0, out)


if __name__ == '__main__':
    unittest.main()
