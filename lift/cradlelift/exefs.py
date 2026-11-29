# SPDX-License-Identifier: GPL-3.0-or-later
# From Orbitals recomp/exefs.py @ c7036a4.
"""An ExeFS (main, subsdk*, sdk, main.npdm): a folder of loose files, or the exefs/ part of a .nup package read in place.

Why: a Switch 2 dump comes as one .nup file; the generator and the build take the code straight from it instead of an
unpacked copy (Orbitals' runtime does the same). A file of a package is named by a spec string, "GAME.nup::exefs/main", that every
reader of an ExeFS file opens through read(): Nso and the generator's workers.

Usage: from cradlelift.exefs import ExeFS; fs = ExeFS(path); fs.names(); fs.read("main"); fs.spec("sdk") -> str for Nso.
"""

from functools import lru_cache
from pathlib import Path

from .nup import Nup, is_nup

SEP = "::exefs/"


@lru_cache(maxsize=8)
def _nup(path: str):
    """The package's table, read once per process (cradlelift/nup.py; zstd needs Python 3.14)."""
    return Nup(Path(path))


def read(spec: str | Path) -> bytes:
    """The bytes of a loose file, or of "PACKAGE::exefs/NAME"."""
    spec = str(spec)
    if SEP in spec:
        pkg, name = spec.split(SEP, 1)
        files = _nup(pkg).files("exefs")
        if name not in files:
            raise FileNotFoundError(f"{pkg} has no exefs/{name}")
        return _nup(pkg).read(files[name])
    return Path(spec).read_bytes()


class ExeFS:
    def __init__(self, src: str | Path):
        self.src = Path(src)
        self.packed = self.src.is_file() and is_nup(self.src)
        if not self.packed and not self.src.is_dir():
            raise FileNotFoundError(f"{self.src}: neither an ExeFS folder nor a .nup package")

    def names(self) -> list[str]:
        """Its files, sorted (hidden ones of a folder left out)."""
        if self.packed:
            return sorted(_nup(str(self.src)).files("exefs"))
        return sorted(p.name for p in self.src.iterdir() if p.is_file() and not p.name.startswith("."))

    def has(self, name: str) -> bool:
        return name in _nup(str(self.src)).files("exefs") if self.packed else (self.src / name).is_file()

    def spec(self, name: str) -> str:
        """What read() and Nso open for that file."""
        return f"{self.src}{SEP}{name}" if self.packed else str(self.src / name)

    def read(self, name: str) -> bytes:
        return read(self.spec(name))

    @property
    def beside(self) -> Path:
        """The folder next to the ExeFS (its mods/ for options.code_mods): the package's own folder, or the ExeFS
        folder's parent."""
        return self.src.parent

    def __str__(self) -> str:
        return str(self.src)
