# SPDX-License-Identifier: GPL-3.0-or-later
"""Options, profiles, the parameterised layout, the LZ4 fallback, and what each option changes in the lifted C."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cradlelift import layout, lz4block  # noqa: E402
from cradlelift.lifter import Lifter  # noqa: E402
from cradlelift.options import Options, OptionError  # noqa: E402

PC = 0x7000001000


def lift(w, **opt):
    return Lifter(0x7000000000, 'c', Options(**opt)).lift(w, PC)


class Layout(unittest.TestCase):
    SIZES = {'main': 0x2810000, 'subsdk0': 0x6b000, 'sdk': 0xff0000}

    def test_current(self):
        # DKB's and Orbitals' layout: 448 GiB, 2 MiB alignment, load order main, subsdk*, sdk
        got = layout.place(self.SIZES)
        self.assertEqual(got, [('main', 0x7000000000, 0x2810000), ('subsdk0', 0x7002a00000, 0x6b000),
                               ('sdk', 0x7002c00000, 0xff0000)])

    def test_shared_window(self):
        got = layout.place(self.SIZES, layout.SHARED)
        self.assertEqual(got[0][1], 0x8000000000 + 0x8000000)
        self.assertTrue(all(b % 0x200000 == 0 for _, b, _ in got))
        self.assertLessEqual(got[-1][1] + got[-1][2], 0xFC00000000)   # CradleKit's default win_limit

    def test_eden_window(self):
        got = layout.place(self.SIZES, layout.Window(base=0, module_offset=0x80000000))
        self.assertEqual(got[0][1], 0x80000000)

    def test_eden_packing(self):
        # Grapnel's Eden-hosted image (nx2/image.py): rtld first, back to back by page, rtld's argument block after it
        sizes = dict(self.SIZES, rtld=0x5000)
        got = layout.place(sizes, layout.Window(module_offset=0x80000000 + 0x3000, packing='eden', rtld_args=0x9000))
        self.assertEqual(got, [('rtld', 0x80003000, 0x5000), ('main', 0x80011000, 0x2810000),
                               ('subsdk0', 0x82821000, 0x6b000), ('sdk', 0x8288c000, 0xff0000)])
        self.assertEqual(layout.place(sizes, layout.EDEN)[1][1], 0x80005000)
        with self.assertRaises(ValueError):
            layout.Window(rtld_args=0x9000)                 # only with packing "eden"
        with self.assertRaises(ValueError):
            layout.Window(module_offset=0x80000800, packing='eden')

    def test_limit_and_alignment(self):
        with self.assertRaises(ValueError):
            layout.place(self.SIZES, layout.Window(module_offset=0x7000000000, limit=0x7002000000))
        with self.assertRaises(ValueError):
            layout.Window(module_offset=0x7000001000)


class OptionChecks(unittest.TestCase):
    def test_grapnel_options(self):
        # Grapnel's options are accepted (no longer "not implemented yet") and off by default
        o = Options(loop_poll=True, mem_base=0x1000, dirty_marks=True, fpsr=True, fast_fp=True)
        self.assertEqual(set(o.changed()), {'loop_poll', 'mem_base', 'dirty_marks', 'fpsr', 'fast_fp'})
        self.assertEqual(Options().changed(), {})

    def test_bad_values(self):
        for kw in ({'stlr': 'relaxed'}, {'setjmp': 'x'}, {'pac_branches': 'some'}, {'reg_locals': 40}):
            with self.assertRaises(OptionError):
                Options(**kw)
        with self.assertRaises(OptionError):
            Options.from_dict({'no_such_option': 1})
        with self.assertRaises(OptionError):
            Options.from_dict({'loop_barrier': 'yes'})


class Emitted(unittest.TestCase):
    STLR = 0xC89FFC41    # stlr x1, [x2]
    CNTFRQ = 0xD53BE003  # mrs x3, cntfrq_el0
    BRAA = 0xD71F0820    # braa x1, x0
    RETAA = 0xD65F0BFF
    PACGA = 0x9AC23020   # pacga x0, x1, x2
    FNEG8H = 0x6EF8F820  # fneg v0.8h, v1.8h

    def test_stlr(self):
        self.assertIn('__ATOMIC_SEQ_CST', lift(self.STLR).code)
        self.assertEqual(lift(self.STLR, stlr='release').code, 'stl64(c->x[2], c->x[1]);')

    def test_barriers(self):
        # options.barriers: DMB ISH, ISHLD, ISHST, DSB SY, ISB, CLREX
        words = {0xD5033BBF: 'SEQ_CST', 0xD50339BF: 'ACQUIRE', 0xD5033ABF: 'RELEASE', 0xD5033F9F: 'SEQ_CST',
                 0xD5033FDF: 'signal'}
        for w in words:
            self.assertEqual(lift(w).code, '__atomic_thread_fence(__ATOMIC_SEQ_CST);')
        for w, want in words.items():
            code = lift(w, barriers='typed').code
            self.assertIn('__atomic_signal_fence' if want == 'signal' else f'__atomic_thread_fence(__ATOMIC_{want})',
                          code, hex(w))
        self.assertEqual(lift(0xD503305F, barriers='typed').code, 'c->excl_addr = ~0ull;')
        with self.assertRaises(OptionError):
            Options(barriers='acquire')

    def test_abi(self):
        self.assertEqual((Options().abi, Options().abi_cc, Options().abi_regs), ('c', 'c', 3))
        for bad in ({'abi': 'fast'}, {'abi_cc': 'swift'}, {'abi_regs': 0}, {'abi_regs': 24},
                    {'abi': 'pinned', 'callee_saved_trust': False}):
            with self.assertRaises(OptionError):
                Options(**bad)

    def test_cntfrq(self):
        self.assertEqual(lift(self.CNTFRQ).code, 'c->x[3] = (uint64_t)(rt_tick_hz());')
        self.assertEqual(lift(self.CNTFRQ, cntfrq='RT_TICK_HZ').code, 'c->x[3] = (uint64_t)(RT_TICK_HZ);')

    def test_pac_branches(self):
        self.assertEqual(lift(self.BRAA).kind, 'br')
        self.assertEqual(lift(self.RETAA, pac_branches='ret').kind, 'ret')
        with self.assertRaises(Exception):
            Lifter(0, 'c', Options(pac_branches='ret')).lift(self.BRAA, PC)

    def test_stgp(self):
        # stgp x0, x1, [sp, #32] and [sp, #-32]!: two X registers, the offset in 16-byte granules
        self.assertEqual(lift(0x690107E0).code,
                         '{ uint64_t ea = c->sp + 32; ST64(ea, c->x[0]); ST64(ea + 8, c->x[1]); }')
        self.assertIn('ea = c->sp - 32;', lift(0x69BF07E0).code)

    def test_mem_base(self):
        # options.mem_base: the accesses the lifter spells itself go through RT_HOST; LD/ST macros add it in rt/cpu.h
        CAS, LDADD, DCZVA = 0xC8A07C41, 0xF8200041, 0xD50B7420   # casal x0, x1, [x2]; ldadd x0, x1, [x2]; dc zva, x0
        for w in (self.STLR, CAS, LDADD, DCZVA):
            self.assertNotIn('RT_HOST', lift(w).code)
            self.assertIn('RT_HOST(', lift(w, mem_base=0x100000000000).code)
        self.assertEqual(lift(0xF9400041, mem_base=0x100000000000).code, lift(0xF9400041).code)   # ldr: LD64 macro
        for bad in (-1, 0x1001, 1 << 64):
            with self.assertRaises(OptionError):
                Options(mem_base=bad)

    def test_fpsr(self):
        FCMPE, FCMP = 0x1E212010, 0x1E212000   # fcmpe s0, s1; fcmp s0, s1
        self.assertIn('cmpe_s(c, ', lift(FCMPE, fpsr=True).code)
        self.assertNotIn('cmpe', lift(FCMPE).code)
        self.assertNotIn('cmpe', lift(FCMP, fpsr=True).code)
        self.assertIn('vrecpeq_s(c, ', lift(0x0EA1D820, fpsr=True).code)   # frecpe v0.2s, v1.2s: the Q lanes
        self.assertIn('sl_gen(c, ', lift(0x4E210C00, fpsr=True).code)      # sqadd v0.16b: lane by lane for QC
        with self.assertRaisesRegex(OptionError, 'fast_fp needs fpsr'):
            Options(fast_fp=True)

    def test_fast_fp_regions(self):
        from cradlelift.gen import Emitter

        class Mod:
            name = 'main'
            words = [0x1E202800, 0x1E200800, 0x1E203800, 0x1E201800,   # fadd, fmul, fsub, fdiv s0, s0, s0
                     0x1E204800,                                        # fmax: not made fast, so it ends the run
                     0x1E202800, 0x1E202800, 0x1E202800, 0x1E202800, 0xF9400000, 0x1E202800]   # ... ldr x0, [x0]

            def word(self, a):
                return self.words[(a - PC) // 4]

        opt = Options(fpsr=True, fast_fp=True, fast_fp_min=4, setjmp='none')
        lf = Lifter(0x7000000000, 'c', opt)
        insns = [lf.lift(w, PC + 4 * i) for i, w in enumerate(Mod.words)]
        e = Emitter(Mod(), set(), opt=opt)
        self.assertEqual(e.fast_fp_regions(insns, PC, set(), {}), {0: (3, 4), 5: (10, 5)})
        self.assertEqual(e.fast_fp_regions(insns, PC, {PC + 4 * 7}, {}), {0: (3, 4)})   # a label inside: too short
        head, tail = e.fast_fp_text(insns, PC, 0, 3)
        self.assertIn('ff_fp_op_s(c, FOP_DIV, 0, 0, 0);', head)
        self.assertIn('c->v[0] = ffv0;', head)
        self.assertEqual(tail, f'    L_ff_{PC:x}:; }}')

    def test_pacga_fp16(self):
        self.assertIn('rt_pacga', lift(self.PACGA).code)
        with self.assertRaises(Exception):
            Lifter(0, 'c', Options(pacga=False)).lift(self.PACGA, PC)
        self.assertIn('0x8000', lift(self.FNEG8H).code)
        with self.assertRaises(Exception):
            Lifter(0, 'c', Options(fp16_sign=False)).lift(self.FNEG8H, PC)


class Zbic(unittest.TestCase):
    """NSO flags bit 7: compressed segments are ZBIC (OoT's main), decoded by the optional zbic package."""

    def test_zbic_segment(self):
        import hashlib
        import struct
        import types
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import sample
        from cradlelift import nso
        plain = sample.nso(bytes(4) + bytes(0x1000 - 4))   # a text segment of zeros
        raw = bytearray(plain.read_bytes())
        fo, mo, size = struct.unpack_from('<III', raw, 0x10)
        packed = b'ZBIC-TEST'
        text = bytes(raw[fo:fo + size])
        raw = raw[:fo] + packed + raw[fo + size:]
        for i in (1, 2):   # the segments after .text move up
            o = struct.unpack_from('<I', raw, 0x10 + 0x10 * i)[0]
            struct.pack_into('<I', raw, 0x10 + 0x10 * i, o - size + len(packed))
        struct.pack_into('<I', raw, 0x60, len(packed))
        struct.pack_into('<I', raw, 0xC, 0x80 | 1 | 8)   # ZBIC, .text compressed, .text hash checked
        raw[0xA0:0xC0] = hashlib.sha256(text).digest()
        path = sample.WORK / 'zbic.nso'
        path.write_bytes(bytes(raw))
        fake = types.ModuleType('zbic')
        fake.decompress = lambda data: text if data == packed else b''
        saved = sys.modules.get('zbic')
        sys.modules['zbic'] = fake
        try:
            self.assertEqual(bytes(nso.Nso(str(path)).image[:size]), text)
            raw[0xA0] ^= 1   # a wrong hash stops the load
            path.write_bytes(bytes(raw))
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                nso.Nso(str(path))
            sys.modules['zbic'] = None   # not installed: a clear message
            with self.assertRaisesRegex(SystemExit, 'pip install zbic'):
                nso.Nso(str(path))
        finally:
            if saved is None:
                sys.modules.pop('zbic', None)
            else:
                sys.modules['zbic'] = saved


class Lz4(unittest.TestCase):
    def test_fallback(self):
        # literals "abc", then a match of 9 at offset 3 (overlapping), then the last literals "xyz"
        block = bytes([0x35]) + b'abc' + bytes([3, 0]) + bytes([0x30]) + b'xyz'
        self.assertEqual(lz4block._decompress(block, 15), b'abcabcabcabcxyz')
        with self.assertRaises(ValueError):
            lz4block._decompress(block, 16)


if __name__ == '__main__':
    unittest.main()
