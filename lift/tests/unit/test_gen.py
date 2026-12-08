# SPDX-License-Identifier: GPL-3.0-or-later
"""The generator end to end on a hand-assembled module: every kind of patch-table row (site, span, guard, spin), the
option-dependent constructs, and the emitted C compiled for arm64 and x86-64 against rt/."""
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import sample  # noqa: E402
from cradlelift import gen, profile, stamp  # noqa: E402
from cradlelift.__main__ import main  # noqa: E402
from cradlelift.lifter import hx  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

SRC = r"""
    .text
    .p2align 2
    .globl main_fn
main_fn:
    mov x0, #1
spin:
    ldr w1, [x2]
    cbz w1, spin                // a spin wait: `spin` row
    cmp x0, #5
    b.eq skip
span:                           // two words a `span` row skips
    add x0, x0, #1
    add x0, x0, #2
skip:
    ldr x3, [x4]                // a `guard` row: rt_guard_ptr(x4) before it
site:
    add x5, x5, #3              // a `site` row: add x5, x5, #4 when the set is on
    bl callee
out:
    ret
    .globl callee
callee:
    add x6, x6, #1
    cmp x6, x7
    b.ne callee                 // a register-only loop: a barrier only under loop_barrier_scope = "all"
poll:
    ldr w10, [x11]
    cbnz w10, poll              // exits on a load the loop does not change: a barrier under every scope
    stlr x6, [x8]               // options.stlr
    mrs x9, cntfrq_el0          // options.cntfrq
    ret
"""


# Orbitals main+0x377aa0's shape: a spin wait whose head is a yield, entered at the load after it from a lock loop
# that calls on its other path.
MID = r"""
    .arch armv8.1-a
    .text
    .p2align 2
    .globl mid
mid:
    stp x29, x30, [sp, #-16]!
again:
    swpab w25, w8, [x24]
    tbnz w8, #0, load           // enters the wait at its load
    bl leaf
    b again
    .globl spin
spin:
    yield
load:
    ldrb w8, [x26, #0x500]
    tbnz w8, #0, spin           // the back-edge: to the yield
    b again
    .globl leaf
leaf:
    ret
"""


def word(img, addr):
    o = addr - sample.BASE
    return int.from_bytes(img[o:o + 4], 'little')


@unittest.skipUnless(sample.available(), 'needs clang with the AArch64 target, ld.lld and llvm-objcopy')
class Gen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        img, syms = sample.build(SRC)
        cls.syms = syms
        cls.exefs = sample.exefs(img, [syms['main_fn'] - sample.BASE, syms['callee'] - sample.BASE])
        off = {k: v - sample.BASE for k, v in syms.items()}
        cls.table = sample.WORK / 'gen.patches'
        cls.table.write_text('\n'.join([
            'set fix TEST_FIX 1',
            'set more TEST_MORE 0',
            f'site fix main {off["site"]:x} {word(img, syms["site"]):08x} 910010a5',   # add x5, x5, #4
            f'span more main {off["span"]:x} {word(img, syms["span"]):08x} {word(img, syms["span"] + 4):08x}',
            f'guard fix main {off["skip"]:x} {off["out"]:x} ptr x4 {word(img, syms["skip"]):08x}',
            f'guard - main {off["span"] + 4:x} {off["out"]:x} positive32 x1 {word(img, syms["span"] + 4):08x}',
            f'spin main {off["spin"]:x} {off["spin"] + 4:x}',
        ]) + '\n')

    def lift(self, name, options):
        prof = sample.WORK / f'{name}.toml'
        prof.write_text(f'name = "{name}"\npatches = "gen.patches"\n[options]\n' + options)
        out = sample.WORK / f'out-{name}'
        shutil.rmtree(out, ignore_errors=True)
        self.assertEqual(gen.run(profile.load(prof), self.exefs, out, jobs=1), 0)
        return out

    def compile(self, out, defines=()):
        for target, flags in (('arm64-apple-macos11', []), ('x86_64-apple-macos11', ['-march=x86-64-v3'])):
            if sys.platform == 'win32':   # (llvm-mingw has the headers of its own targets, not Linux's)
                target = target.replace('apple-macos11', 'w64-mingw32').replace('arm64', 'aarch64')
            elif sys.platform != 'darwin':
                target = target.replace('apple-macos11', 'linux-gnu').replace('arm64', 'aarch64')
            for c in sorted(out.glob('main/*.c')):
                subprocess.check_call(['clang', '-target', target, *flags, '-O1', '-fno-strict-aliasing', '-Wall',
                                       '-Wno-unused-label', '-Werror', *[f'-D{d}' for d in defines],
                                       '-I', str(ROOT / 'rt'), '-I', str(ROOT.parent / 'include'), '-I', str(out),
                                       '-c', str(c), '-o', os.devnull])

    def text(self, out):
        return ''.join(p.read_text() for p in sorted(out.glob('main/main_0*.c')))

    def test_failed_regeneration_invalidates_stamp(self):
        out = self.lift('stamp', '')
        lift_profile = profile.load(sample.WORK / 'stamp.toml')
        stamp_path = out / stamp.STAMP
        data = json.loads(stamp_path.read_text(encoding='utf-8'))
        self.assertEqual(data['files']['patches'], stamp.file_hash(self.table))
        self.assertEqual(data['options']['reg_locals'], lift_profile.options.reg_locals)
        with patch.object(gen, '_run', return_value=1):
            self.assertEqual(gen.run(lift_profile, self.exefs, out, jobs=1), 1)
        self.assertFalse(stamp_path.exists())
        self.assertFalse((out / '.lift-lock').exists())

    def test_defaults(self):
        out = self.lift('defaults', '')
        t = self.text(out)
        self.assertIn('rt_spin_gate(c, ', t)
        self.assertIn('if (!rt_patch_on[1]) {', t)
        self.assertIn('if (rt_patch_on[0] && !rt_guard_ptr(', t)
        self.assertIn(f'if ((int32_t)(uint32_t)x1 <= 0) {{ goto L_{self.syms["out"]:x}; }}', t)
        self.assertIn('if (rt_patch_on[0]) {', t)
        self.assertEqual(t.count('__asm__ volatile("" ::: "memory");'), 1)   # the poll loop only
        self.assertIn('__ATOMIC_SEQ_CST);', t)
        self.assertIn('rt_tick_hz()', t)
        self.assertIn('CRADLELIFT_GENERATED_FROM_GAME_CODE', t)
        manifest = json.loads((out / 'main' / 'manifest.json').read_text())
        self.assertEqual(manifest['stats']['patched_sites'], 1)
        self.compile(out)
        self.compile(out, ['RT_EXCL_CAS', 'RT_GLOBALS_HIDDEN'])

    def test_entered_mid_body(self):
        # the spin wait of MID (below), entered at its load: its back-edge gets the barrier under every scope, and the
        # C compiles for both hosts (self.compile: arm64 and x86-64)
        img, syms = sample.build(MID)
        exefs = sample.exefs(img, [syms['mid'] - sample.BASE, syms['leaf'] - sample.BASE])
        for scope in ('wait', 'exit_load', 'all'):
            prof = sample.WORK / f'mid-{scope}.toml'
            prof.write_text(f'name = "mid"\n[options]\nloop_barrier_scope = "{scope}"\n')
            out = sample.WORK / f'out-mid-{scope}'
            shutil.rmtree(out, ignore_errors=True)
            self.assertEqual(gen.run(profile.load(prof), exefs, out, jobs=1), 0)
            t = self.text(out)
            self.assertIn(f'{{ __asm__ volatile("" ::: "memory"); goto L_{syms["spin"]:x}; }}', t, scope)
            self.compile(out)

    def test_scope_all(self):
        t = self.text(self.lift('all', 'loop_barrier_scope = "all"\n'))
        self.assertEqual(t.count('__asm__ volatile("" ::: "memory");'), 2)   # callee and poll; spin has its gate

    def test_hot_chunks(self):
        out = self.lift('hot', '')
        prof = profile.load(sample.WORK / 'hot.toml')
        prof.hot_functions = sample.WORK / 'hot-functions.txt'
        prof.hot_functions.write_text(f'main+{self.syms["callee"] - sample.BASE:#x}\n')
        self.assertEqual(gen.run(prof, self.exefs, out, jobs=1), 0)
        mod = out / 'main'
        manifest = json.loads((mod / 'manifest.json').read_text())
        hot, = manifest['hot_chunks']
        callee = f'void f_{self.syms["callee"]:x}(Cpu *c) {{'
        self.assertIn(callee, (mod / hot).read_text())
        self.assertNotIn(callee, (mod / 'main_0000.c').read_text())
        self.assertEqual(manifest['function_count'], 2)
        self.compile(out)
        prof.hot_functions = None
        self.assertEqual(gen.run(prof, self.exefs, out, jobs=1), 0)
        self.assertFalse((mod / hot).exists())
        self.assertIn(callee, (mod / 'main_0000.c').read_text())

    def test_played_regs(self):
        out = self.lift('played', '')
        prof = profile.load(sample.WORK / 'played.toml')
        before = self.text(out)
        prof.played_functions = sample.WORK / 'played-functions.txt'
        prof.played_functions.write_text(f'main+{self.syms["callee"] - sample.BASE:#x}\n')
        self.assertEqual(gen.run(prof, self.exefs, out, jobs=1), 0)
        after = self.text(out)
        callee = f'void f_{self.syms["callee"]:x}(Cpu *c) {{'
        self.assertEqual(before.split(callee)[1], after.split(callee)[1])
        self.assertIn('uint64_t x6 = c->x[6]', after)
        self.assertNotIn('uint64_t x0 = c->x[0]', after)
        mod = out / 'main'
        self.assertEqual(json.loads((mod / 'manifest.json').read_text())['stats']['local_flag_functions'],
                         2)
        self.compile(out)

    def test_outline_unplayed_stores(self):
        names = ('hot_store', 'played_store', 'covered_store', 'unplayed_store')
        src = '.text\n' + ''.join(f'.globl {name}\n{name}:\n    str x1, [x0]\n    ret\n' for name in names)
        img, syms = sample.build(src)
        exefs = sample.exefs(img, [syms[name] - sample.BASE for name in names])
        work = sample.WORK / 'outline-unplayed-stores'
        work.mkdir(exist_ok=True)
        for list_name, name in zip(('hot', 'played'), names):
            (work / f'{list_name}.txt').write_text(f'main+{syms[name] - sample.BASE:#x}\n')
        prof = work / 'profile.toml'
        out = work / 'out'
        coverage = work / 'coverage.txt'
        build_id = (exefs / 'main').read_bytes()[0x40:0x60].hex()
        coverage.write_text(f'# CradleKit MIRROR coverage v2\n# build-id main {build_id}\n'
                            f'main+{syms["covered_store"] - sample.BASE:#x} 10\n'
                            f'main+{syms["unplayed_store"] - sample.BASE:#x} 9\n')
        original = None
        for group, skip, cli, use_coverage, outlined in (
            (False, 'none', [], False, {'covered_store', 'unplayed_store'}),
            (False, 'none', [], True, {'unplayed_store'}),
            (False, 'frame', [], True, {'unplayed_store'}),
            (True, 'none', [], True, set()),
            (False, 'sp', [], True, set()),
            (False, 'none', ['--no-played-list'], False, set()),
            (False, 'none', ['--no-played-list'], True, set()),
        ):
            with self.subTest(group=group, skip=skip, cli=cli, coverage=use_coverage):
                prof.write_text('name = "outline"\nhot_functions = "hot.txt"\nplayed_functions = "played.txt"\n'
                                + ('outline_coverage = "coverage.txt"\n' if use_coverage else '') +
                                f'[options]\ndirty_marks = true\ndirty_marks_group = {str(group).lower()}\n'
                                f'dirty_marks_skip = "{skip}"\noutline_min_calls = 10\n')
                args = ['gen', '--profile', str(prof), '--exefs', str(exefs), '--out', str(out), '--jobs', '1']
                self.assertEqual(main(args + cli), 0)
                if use_coverage:
                    recorded = json.loads((out / stamp.STAMP).read_text())
                    self.assertEqual(recorded['files']['outline_coverage'], None if cli else stamp.file_hash(coverage))
                mod = out / 'main'
                hot, = json.loads((mod / 'manifest.json').read_text())['hot_chunks']
                regular = ''.join(p.read_text() for p in mod.glob('main_0*.c') if p.name != hot)
                for name in names:
                    text = (mod / hot).read_text() if name == 'hot_store' else regular
                    body = text.split(f'void f_{syms[name]:x}(Cpu *c) {{', 1)[1].split('\n}', 1)[0]
                    suffix = '_OUTLINED' if name in outlined else ''
                    tagged = f'RT_PRESTORE_OUTLINED_AT({hx(syms[name])}, '
                    self.assertIn(tagged if name in outlined else 'RT_PRESTORE(', body)
                    self.assertIn(f'RT_MARK{suffix}(', body)
                    if name == 'covered_store' and not group and skip == 'none' and not cli:
                        if not use_coverage:
                            original = body.replace(tagged, 'RT_PRESTORE(').replace('RT_MARK_OUTLINED(', 'RT_MARK(')
                        else:
                            self.assertEqual(body, original)

    def test_legacy_dkb_forms(self):
        out = self.lift('dkb', 'stlr = "release"\ncntfrq = "19200000ull"\nloop_barrier = false\nsetjmp = "callsite"\n'
                               'tool_name = "recomp"\n')
        t = self.text(out)
        self.assertNotIn('__asm__ volatile', t)
        self.assertIn('stl64(', t)
        self.assertIn('19200000ull', t)
        self.assertIn('generated by recomp/gen.py', t)
        self.compile(out, ['RT_ARM_FPCR_GUEST'])

    def test_mem_base(self):
        out = self.lift('membase', 'mem_base = 0x100000000000\n')
        t = self.text(out)
        self.assertIn('#define RT_MEM_BASE 0x100000000000ull', t)
        self.assertIn('__atomic_store_n((uint64_t *)RT_HOST(', t)   # stlr, seq_cst
        self.assertIn('#define RT_MEM_BASE 0x100000000000ull', (out / 'layout.h').read_text())
        self.compile(out)
        self.compile(out, ['RT_MEM_BASE=0x100000000000ull'])
        with self.assertRaises(subprocess.CalledProcessError):   # a runtime built with another base stops
            self.compile(out, ['RT_MEM_BASE=0'])
        self.assertNotIn('RT_MEM_BASE', (self.lift('nobase', '') / 'layout.h').read_text())

    def test_grapnel_options(self):
        # every Grapnel option at once: the C compiles for both hosts (rt/ with CradleKit's include/ for the marks)
        out = self.lift('grapnel', 'loop_poll = true\nmem_base = 0x100000000000\ndirty_marks = true\nfpsr = true\n'
                                   'fast_fp = true\n')
        t = self.text(out)
        for s in ('RT_POLL_PENDING(c)', 'RT_MARK(', '#define RT_FPSR 1', '#define RT_DIRTY_MARKS 1', 'RT_HOST('):
            self.assertIn(s, t)
        self.compile(out)

    def test_pinned(self):
        # options.abi = 'pinned': the lifted functions take the pinned registers and return X0 (rt_abi.h); the C
        # compiles for both hosts with either host convention, and the C convention's text is unchanged
        for cc in ('preserve_none', 'c'):
            out = self.lift(f'pinned-{cc}', f'abi = "pinned"\nabi_cc = "{cc}"\nabi_regs = 10\n')
            t = self.text(out)
            abi = (out / 'rt_abi.h').read_text()
            self.assertIn('#define RT_ABI_PINNED 1', abi)
            self.assertEqual('__attribute__((preserve_none))' in abi, cc == 'preserve_none')
            self.assertIn('#include "rt_abi.h"', t)
            self.assertIn('RT_PIN_FN(f_', t)
            self.assertRegex(t, r'x0 = f_[0-9a-f]+\(c, x0, x30, sp_, x29, x19, x1, x20, x21, x2, x22\);')
            self.assertIn('return x0;', t)
            self.assertNotIn('rt_dispatch(c)', t)
            self.assertIn('(GuestFn)f_', (out / 'main' / 'main_table.c').read_text())
            self.compile(out)
        self.assertIn('#define RT_ABI_PINNED 0', (self.lift('cabi', '') / 'rt_abi.h').read_text())


if __name__ == '__main__':
    unittest.main()
