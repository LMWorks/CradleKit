# SPDX-License-Identifier: GPL-3.0-or-later
"""Malformed inputs stop the lift: an NSO or .nup whose sizes or directories lie, and mod or table names that would
write C into patches.h."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cradlelift import patches  # noqa: E402
from cradlelift.nso import Nso  # noqa: E402
from cradlelift.nup import NONE, Nup, _unzstd  # noqa: E402

try:
    from compression import zstd   # Python 3.14
except ImportError:
    zstd = None

BASE = 0x7000000000


class Inputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def nso(self, segments, flags=0, bss=0):
        head = bytearray(0x100)
        head[:4] = b'NSO0'
        struct.pack_into('<I', head, 0xC, flags)
        struct.pack_into('<I', head, 0x3C, bss)
        for i, (mem, size) in enumerate(segments):
            struct.pack_into('<III', head, 0x10 + 0x10 * i, 0x100, mem, size)
        path = self.root / 'main'
        path.write_bytes(head)
        return path

    def test_nso_sizes(self):
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            Nso(self.nso([(0x1000, 0), (0, 0), (0x2000, 0)]))
        with self.assertRaisesRegex(ValueError, 'largest module image'):
            Nso(self.nso([(0, 0), (0x1000, 0), (0xFFFFF000, 0)], bss=0x2000))
        with self.assertRaisesRegex(ValueError, 'cannot hold'):
            Nso(self.nso([(0, 0xF0000000), (0xF0000000, 0), (0xF0000000, 0)], flags=1))

    def test_nup_directory_cycle(self):
        # directory 0 holds directory 1, which holds directory 0; the name pool is empty
        toc = bytearray(0x30 + 0x40 + 2 * 24 + 2 * 4)
        toc[:4] = b'TOC\x01'
        struct.pack_into('<I', toc, 4, 1)
        struct.pack_into('<QQQQ', toc, 8, 2, 0, len(toc), 0)
        struct.pack_into('<QIIII', toc, 0x30, 1, 0, 0, NONE, 0)
        for d in (0, 1):
            struct.pack_into('<4I', toc, 0x70 + d * 24, 0, 0, d, 1)
            struct.pack_into('<I', toc, 0x70 + 2 * 24 + d * 4, 1 - d)
        path = self.root / 'game.nup'
        path.write_bytes(struct.pack('<4sII', b'NUP\x01', 0, 12) + toc)
        with self.assertRaisesRegex(ValueError, 'listed twice'):
            Nup(path).files('exefs')

    @unittest.skipUnless(zstd, 'needs Python 3.14')
    def test_zstd_limit(self):
        data = zstd.compress(bytes(1000)) + zstd.compress(b'end')
        self.assertEqual(_unzstd(zstd, data, 1003), bytes(1000) + b'end')
        self.assertEqual(len(_unzstd(zstd, zstd.compress(bytes(1 << 20)), 10)), 11)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            _unzstd(zstd, data[:-6], 1003)

    def test_patch_names(self):
        mods = [('main', BASE, 0x10000)]
        table = self.root / 'table.txt'
        for bad in ('set a A"B 0\n', 'set a(b A 0\n', 'set a A 0\nsite a main 0 d503201f @page:x31\n'):
            table.write_text(bad)
            with self.assertRaises(patches.PatchError):
                patches.load(table, mods)
        table.write_text('set rec-null-guard A 0\nsite rec-null-guard main 0 d503201f @page:x30\n')
        self.assertEqual(patches.load(table, mods).sites['main'][0][1], [('page', 30)])

        (self.root / 'mods' / 'm').mkdir(parents=True)

        def load(**changes):
            site = dict(set='a', env='ORBITALS_A', module='main', off='0', orig='d503201f', repl=['@page:x8'])
            (self.root / 'mods' / 'm' / 'mod.json').write_text(json.dumps({'patches': {'sites': [site | changes]}}))
            t = patches.Table()
            patches.load_mods(t, self.root / 'mods', {'main': BASE})
            return t

        self.assertEqual(load().sites['main'][0][1], [('page', 8)])
        for bad in (dict(set='a, "A", 0)\nint x;\n#define Y('), dict(env='ORBITALS_A"'), dict(repl=['@page:x40'])):
            with self.assertRaises(patches.PatchError):
                load(**bad)


if __name__ == '__main__':
    unittest.main()
