# SPDX-License-Identifier: GPL-3.0-or-later
"""A game's profile kept in its own repository: the patch table beside it, the marker read from a file of the game's,
and `check` without an ExeFS."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from cradlelift.__main__ import main
from cradlelift.options import OptionError
from cradlelift.profile import load

TABLE = """# a game's table
set fps GAME_FPS 0
site fps main 1000 d503201f d503201f
spin main 2000 2004
"""


class ProfileInGameRepo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'recomp').mkdir()
        (self.root / 'tools').mkdir()
        (self.root / 'lift').mkdir()
        (self.root / 'recomp' / 'patches.txt').write_text(TABLE)
        # written split, as a repository that refuses files carrying its marker has it
        (self.root / 'tools' / 'check.py').write_text('X = 1\nMARK = "GAME_" + "GENERATED"\n')

    def tearDown(self):
        self.tmp.cleanup()

    def profile(self, marker):
        p = self.root / 'lift' / 'game.toml'
        p.write_text(f'name = "game"\npatches = "../recomp/patches.txt"\n[options]\nmarker = "{marker}"\n')
        return p

    def test_marker_from_file(self):
        prof = load(self.profile('@../tools/check.py:MARK'))
        self.assertEqual(prof.options.marker, 'GAME_GENERATED')
        self.assertEqual(prof.patches, self.root / 'lift' / '../recomp/patches.txt')

    def test_marker_missing_name(self):
        with self.assertRaises(OptionError):
            load(self.profile('@../tools/check.py:NOPE'))
        with self.assertRaises(OptionError):
            load(self.profile('@../tools/none.py:MARK'))

    def test_literal_marker_kept(self):
        self.assertEqual(load(self.profile('PLAIN')).options.marker, 'PLAIN')

    def test_check_without_exefs(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main(['check', '--profile', str(self.profile('@../tools/check.py:MARK'))])
        self.assertEqual(rc, 0)
        self.assertIn('1 sets, 1 sites, 0 spans, 0 guards, 1 spin back-edges', out.getvalue())

    def test_check_refuses_bad_table(self):
        (self.root / 'recomp' / 'patches.txt').write_text(TABLE + 'site nosuchset main 3000 d503201f d503201f\n')
        with self.assertRaises(SystemExit):
            with redirect_stdout(io.StringIO()):
                main(['check', '--profile', str(self.profile('X'))])


if __name__ == '__main__':
    unittest.main()
