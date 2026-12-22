# SPDX-License-Identifier: GPL-3.0-or-later
# From Orbitals tools/prepare/nup.py @ c7036a4 (GPL-3.0-or-later): the reading part only (Nup, Entry, is_nup).
"""Read a Switch 2 .nup package: the dump format that packs a title's exefs/ and romfs/ into one file.

Why: players' dumps come out as .nup, and the lifter reads the ExeFS in place (cradlelift/exefs.py). zstd-compressed
entries need Python 3.14's compression.zstd; DKB's package stores its ExeFS compressed, Orbitals' stores it raw.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"NUP\x01"
NONE = 0xFFFFFFFF  # a package record's exefs or romfs dir when it has none


@dataclass(frozen=True)
class Entry:
    offset: int  # of the stored bytes, in the package
    size: int
    stored: int
    zstd: bool


def is_nup(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == MAGIC
    except OSError:
        return False


def _unzstd(zstd, data, size):
    """The frames of data decompressed, stopping one byte past size: the caller refuses any other length."""
    out = bytearray()
    while data and len(out) <= size:
        d = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 31})
        out += d.decompress(data, max_length=size + 1 - len(out))
        if not d.eof and len(out) <= size:
            raise ValueError("a zstd-compressed entry is truncated")
        data = d.unused_data
    return bytes(out)


class Nup:
    """The package's newest program: the last base or update record with an exefs (an update's comes after the base
    game's). Add-on packages (DLC, kind 2: a Deluxe Edition's) come after both and have no exefs (0xFFFFFFFF), so the
    last record alone is not the game (a55uka/nup SPEC.md 3.1)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            head = f.read(12)
            if head[:4] != MAGIC:
                raise ValueError(f"{path}: not a NUP package")
            toc = struct.unpack_from("<I", head, 8)[0]
            f.seek(toc)
            th = f.read(0x30)
            if th[:4] != b"TOC\x01":
                raise ValueError(f"{path}: no table of contents")
            nt = struct.unpack_from("<I", th, 4)[0]
            self._nd, nf, pool, pool_size = struct.unpack_from("<QQQQ", th, 8)
            if pool + pool_size > self.path.stat().st_size - toc:
                raise ValueError(f"{path}: the table of contents ends past the file")
            f.seek(toc)
            self._t = f.read(pool + pool_size)
        self._pool = pool
        self._dirs = 0x30 + nt * 0x40
        self._files = self._dirs + self._nd * 24
        self._children = self._files + nf * 80
        self.packages = []  # (title id, kind, exefs dir, romfs dir, version) of every record
        for i in range(nt):
            tid, _, ex, ro, ver = struct.unpack_from("<QIIII", self._t, 0x30 + i * 0x40)
            self.packages.append((tid, self._t[0x30 + i * 0x40 + 0x18], ex, ro, ver))
        game = [r for r in self.packages if r[1] <= 1 and r[2] != NONE] or self.packages
        tid, _, self._exefs, self._romfs, self.version = game[-1]
        self.title_id = f"{tid:016X}"
        self._parts = {}

    def _name(self, rec):
        off, n = struct.unpack_from("<II", self._t, rec)
        return self._t[self._pool + off : self._pool + off + n].decode("utf-8")

    def files(self, part):
        """{path under the part: Entry} of "exefs" or "romfs", sorted by path."""
        if part not in self._parts:
            out = {}
            if part == "exefs":
                roots = [self._exefs]
            else:  # every base and update record in table order: an update's files over the base's
                roots = [r[3] for r in self.packages if r[1] <= 1]
            for root in roots:
                if root != NONE:  # a package without that part
                    out.update(self._walk(root))
            self._parts[part] = dict(sorted(out.items()))
        return self._parts[part]

    def _walk(self, top):
        """{path: Entry} of the files under directory top."""
        out = {}
        stack = [(top, "")]
        seen = {top}
        while stack:
            d, prefix = stack.pop()
            _, _, first, count = struct.unpack_from("<4I", self._t, self._dirs + d * 24)
            for k in range(first, first + count):
                c = struct.unpack_from("<I", self._t, self._children + k * 4)[0]
                if c < self._nd:
                    if c in seen:
                        raise ValueError(f"{self.path}: directory {c} is listed twice (a cycle in the tree)")
                    seen.add(c)
                    stack.append((c, prefix + self._name(self._dirs + c * 24) + "/"))
                    continue
                rec = self._files + (c - self._nd) * 80
                size, off, stored = struct.unpack_from("<QQQ", self._t, rec + 8)
                codec = self._t[rec + 0x40]
                if codec > 1:
                    raise ValueError(f"{self.path}: unknown codec {codec} for {prefix + self._name(rec)}")
                out[prefix + self._name(rec)] = Entry(off, size, stored, codec == 1)
        return out

    def read(self, e: Entry) -> bytes:
        if e.stored > self.path.stat().st_size:
            raise ValueError(f"{self.path}: a file at {e.offset:#x} is larger than the package")
        with open(self.path, "rb") as f:
            f.seek(e.offset)
            data = f.read(e.stored)
        if len(data) != e.stored:
            raise ValueError(f"{self.path}: short read at {e.offset:#x}")
        if e.zstd:
            try:
                from compression import zstd
            except ImportError:
                raise ValueError(f"{self.path}: a zstd-compressed entry needs Python 3.14 (compression.zstd); "
                                 "extract the ExeFS to a folder instead") from None
            data = _unzstd(zstd, data, e.size)
        if len(data) != e.size:
            raise ValueError(f"{self.path}: a file at {e.offset:#x} has {len(data)} bytes, its table says {e.size}")
        return data
