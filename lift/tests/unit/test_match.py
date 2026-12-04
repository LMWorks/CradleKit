# SPDX-License-Identifier: GPL-3.0-or-later
"""`match` rows (cradlelift/engines.py, patches.py): fingerprints that ignore what moves between builds, a rule found
by them and turned into sites, a rule that does not apply, one that applies only in part, `require`, `check` and
patches.h; and the Unity 2018 rule file parses."""
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import sample  # noqa: E402
from cradlelift import engines, gen, patches, profile  # noqa: E402
from cradlelift.module import Module  # noqa: E402

# The same function twice at different places (its adrp page, bl target and the ldr's page offset differ), and a
# third that differs in one word.
BODY = """
    stp x29, x30, [sp, #-16]!
    adrp x8, {data}
    ldr w9, [x8, :lo12:{data}]
    stlr w9, [x0]
    ldr w8, [x1]                // the cut: ldr -> ldar
    cbz w8, 1f
    bl {callee}
1:  ldp x29, x30, [sp], #16
    ret
"""
SRC = """
    .text
    .p2align 2
    .globl fn_a
fn_a:""" + BODY.format(data='da', callee='fn_c1') + """
    .globl fn_c1
fn_c1:
    ret
    .globl fn_b
fn_b:""" + BODY.format(data='db', callee='fn_c2') + """
    .globl fn_c2
fn_c2:
    ret
    .globl fn_x
fn_x:""" + BODY.format(data='da', callee='fn_c1').replace('stlr w9', 'str w9') + """
    .globl fn_end
fn_end:
    ret
    .section .rodata
    .p2align 12
da: .word 1
    .p2align 4
db: .word 2
"""


@unittest.skipUnless(sample.available(), 'needs clang with the AArch64 target, ld.lld and llvm-objcopy')
class Match(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        img, syms = sample.build(SRC)
        cls.syms = syms
        cls.off = {k: v - sample.BASE for k, v in syms.items()}
        cls.exefs = sample.exefs(img, [cls.off[k] for k in ('fn_a', 'fn_b', 'fn_x', 'fn_c1', 'fn_c2', 'fn_end')])
        cls.mod = Module('main', cls.exefs / 'main', sample.BASE, 'c')
        starts, _ = gen.discover(cls.mod)
        cls.starts = cls.mod.lo + starts * 4
        cls.root = sample.WORK / 'engines'
        cls.root.mkdir(parents=True, exist_ok=True)
        engines.ENGINES = cls.root

    def fp(self, name, size=36):
        a = self.syms[name]
        i = (a - self.mod.lo) >> 2
        return engines.fingerprint(self.mod.words[i:i + size // 4], a)

    def rule(self, fps, versions='', extra=''):
        (self.root / 'eng.toml').write_text(
            'engine = "Test"\n[rules.r]\n' + versions + '[[rules.r.functions]]\nrole = "one"\nsize = 36\n'
            f'fingerprints = {fps!r}\n'.replace("'", '"') +
            'cuts = [{ offset = 16, original = "b9400028", replacement = "88dffc28", why = "acquire" }]\n' + extra)

    def table(self, row):
        p = sample.WORK / 'match.patches'
        p.write_text('set acq TEST_ACQ 1\n' + row + '\n')
        return patches.load(p, [('main', sample.BASE, 0x10000)])

    def test_fingerprint(self):
        self.assertEqual(self.fp('fn_a'), self.fp('fn_b'))      # moved: same
        self.assertNotEqual(self.fp('fn_a'), self.fp('fn_x'))   # one word differs

    def test_resolve(self):
        self.rule([self.fp('fn_a')])
        t = self.table('match acq main eng:r')
        # fn_a and fn_b both match: a rule's function must be found exactly once, so this one applies nowhere
        self.assertEqual(patches.resolve_matches(t, self.mod, 'main', self.starts), [('eng:r', None)])
        # two functions, two places: every one found once, at distinct starts, both cut
        self.rule([self.fp('fn_a')], extra='[[rules.r.functions]]\nrole = "two"\nsize = 36\n'
                  f'fingerprints = ["{self.fp("fn_x")}"]\n'
                  'cuts = [{ offset = 16, original = "b9400028", replacement = "88dffc28" }]\n')
        t = self.table('match acq main eng:r')
        with self.assertRaisesRegex(patches.PatchError, 'only in part'):   # function one: 2 candidates
            patches.resolve_matches(t, self.mod, 'main', self.starts)

    def test_one_function(self):
        self.rule([self.fp('fn_x')])
        t = self.table('match acq main eng:r')
        self.assertEqual(patches.resolve_matches(t, self.mod, 'main', self.starts), [('eng:r', 1)])
        site = self.off['fn_x'] + 16
        self.assertEqual(t.sites['main'], {site: (0, [0x88DFFC28], 0xB9400028)})
        patches.check(t, self.mod, 'main')
        self.assertIn(f'eng:r: main+{site:#x} b9400028 -> 88dffc28  one: acquire', patches.header_text(t, 'M'))

    def test_not_applying(self):
        self.rule(['0' * 64])
        t = self.table('match acq main eng:r')
        self.assertEqual(patches.resolve_matches(t, self.mod, 'main', self.starts), [('eng:r', None)])
        self.assertEqual(t.sites, {})
        t = self.table('match acq main eng:r require')
        with self.assertRaisesRegex(patches.PatchError, 'required'):
            patches.resolve_matches(t, self.mod, 'main', self.starts)
        self.rule([self.fp('fn_x')], versions='versions = ["Unity 9999."]\n')   # the version string is absent
        t = self.table('match acq main eng:r')
        self.assertEqual(patches.resolve_matches(t, self.mod, 'main', self.starts), [('eng:r', None)])

    def test_rows(self):
        self.rule([self.fp('fn_x')])
        for row, err in (('match acq main eng:nope', 'no \\[rules.nope\\]'), ('match acq main none:r', 'no '),
                         ('match zz main eng:r', 'unknown set'), ('match acq main eng:r maybe', 'only flag')):
            with self.assertRaisesRegex(patches.PatchError, err):
                self.table(row)

    def test_entry_fingerprint(self):
        rule = self.root / 'eng.toml'
        def locate(fn):
            rule.write_text(f'[rules.r]\n[[rules.r.functions]]\nsize = 36\nfingerprints = ["{self.fp(fn)}"]\n')
            t = self.table('hook acq main eng:r sync')
            patches.resolve_hooks(t, self.mod, 'main', self.starts)
            return t.hooks['main']
        self.assertEqual(locate('fn_x'), {self.syms['fn_x']: (0, 'sync')})
        with self.assertRaisesRegex(patches.PatchError, '2 matching'):
            locate('fn_a')

    def test_gen_and_check(self):
        self.rule([self.fp('fn_x')])
        (sample.WORK / 'match.patches').write_text('set acq TEST_ACQ 1\nmatch acq main eng:r require\n')
        prof = sample.WORK / 'match.toml'
        prof.write_text('name = "match"\npatches = "match.patches"\n')
        out = sample.WORK / 'out-match'
        shutil.rmtree(out, ignore_errors=True)
        self.assertEqual(gen.run(profile.load(prof), self.exefs, out, jobs=1), 0)
        text = ''.join(p.read_text() for p in (out / 'main').glob('main_0*.c'))
        self.assertEqual(text.count('if (rt_patch_on[0])'), 1)
        self.assertIn('lda32(', text)
        self.assertIn('eng:r', (out / 'patches.h').read_text())

    def test_unity2018_rule(self):
        r = engines.load('unity2018:threaded_stream_buffer', Path(__file__).resolve().parents[2] / 'engines')
        self.assertEqual([len(f.cuts) for f in r.functions], [1, 3, 3, 1])
        self.assertTrue(all(c.replacement[0] & 0xFFFFFC00 == 0x88DFFC00 for f in r.functions for c in f.cuts))


if __name__ == '__main__':
    unittest.main()
