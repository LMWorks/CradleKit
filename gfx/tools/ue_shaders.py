#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Extract NVN 2 shader stages from Unreal Engine IoStore containers (.utoc/.ucas) or Switch 2 .nup packages.

Writes each unique stage as <key>.ctl and <key>.code into the output directory so `x_core_prebuild translate-stages`
can populate CradleKit's `translations-v2/` bank and a compute manifest offline. Standard library only (plus
`cradlelift.nup` from this repository when reading .nup packages directly).

  python3 gfx/tools/ue_shaders.py info    <input>...
  python3 gfx/tools/ue_shaders.py extract <input>... --out <stages-dir> [--oodle-batch <exe>]

Each <input> may be a Switch 2 .nup package, an extracted RomFS directory (searched recursively for .utoc), or a
.utoc file paired with its sibling .ucas. Oodle-compressed shader groups or IoStore blocks are decoded in batches via
`x_oodle_batch` (auto-located under build/<host-os>/gfx/tests/ when --oodle-batch is omitted).

Extracted files hold game shader bytecode and must never be committed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

KIT_ROOT = Path(__file__).resolve().parents[2]
MAGIC = b"-==--==--==--==-"
HEADER_SIZE = 144
FLAG_ENCRYPTED = 2
CHUNK_TYPES = {
    0: "Invalid",
    1: "ExportBundleData",
    2: "BulkData",
    3: "OptionalBulkData",
    4: "MemoryMappedBulkData",
    5: "ScriptObjects",
    6: "ContainerHeader",
    7: "ExternalFile",
    8: "ShaderCodeLibrary",
    9: "ShaderCode",
    10: "PackageStoreEntry",
    11: "DerivedData",
    12: "EditorDerivedData",
}
SHADER_TYPES = (8, 9)

CONTROL_MAGIC = b"\x34\x12\x76\x98"
CONTROL_VERSION_NVN2 = b"\xc9\x00\x00\x00"
CONTROL_MIN_SIZE = 0xC0
CONTROL_SIZE = 0xD8
CONTROL_SIZE_AT = 0x30
CODE_SIZE_AT = 0x44
FREQUENCIES = {0: "vs", 3: "ps", 4: "gs", 5: "cs"}


class IoStoreError(ValueError):
    pass


class SliceReader:
    """Read-only file-like view over [offset, offset + size) of an open binary stream."""

    def __init__(self, stream: BinaryIO, offset: int, size: int):
        self._stream = stream
        self._offset = offset
        self._size = size
        self._pos = 0

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = self._size + offset
        else:
            raise ValueError(f"unsupported whence {whence}")
        if pos < 0:
            raise ValueError("negative seek position")
        self._pos = min(pos, self._size)
        return self._pos

    def read(self, n: int = -1) -> bytes:
        left = self._size - self._pos
        if left <= 0:
            return b""
        want = left if n < 0 else min(n, left)
        self._stream.seek(self._offset + self._pos)
        data = self._stream.read(want)
        self._pos += len(data)
        return data


@dataclass
class Chunk:
    index: int
    chunk_id: int
    chunk_index: int
    type: int
    offset: int
    length: int


@dataclass
class Block:
    offset: int
    compressed: int
    uncompressed: int
    method: int


class Toc:
    def __init__(self, data: bytes, name: str):
        self.name = name
        if data[:16] != MAGIC:
            raise IoStoreError(f"{name}: not an IoStore .utoc (magic {data[:16]!r})")
        (
            self.version,
            _,
            _,
            header_size,
            n_entries,
            n_blocks,
            block_entry_size,
            n_methods,
            method_len,
            self.block_size,
            self.dir_index_size,
            self.partitions,
        ) = struct.unpack_from("<BBHIIIIIIIII", data, 16)
        (self.flags,) = struct.unpack_from("<B", data, 16 + 64)
        (n_seeds,) = struct.unpack_from("<I", data, 16 + 68)
        (self.partition_size,) = struct.unpack_from("<Q", data, 16 + 72)
        (n_no_hash,) = struct.unpack_from("<I", data, 16 + 80)
        if header_size != HEADER_SIZE or block_entry_size != 12:
            raise IoStoreError(f"{name}: unexpected header size {header_size} or block entry size {block_entry_size}")
        if self.block_size == 0:
            raise IoStoreError(f"{name}: invalid block size 0")
        o = header_size
        raw_ids = [struct.unpack_from("<QHBB", data, o + i * 12) for i in range(n_entries)]
        o += n_entries * 12
        self.chunks: list[Chunk] = []
        for i, (chunk_id, chunk_index, _, ctype) in enumerate(raw_ids):
            r = data[o + i * 10 : o + i * 10 + 10]
            self.chunks.append(
                Chunk(i, chunk_id, chunk_index, ctype, int.from_bytes(r[:5], "big"), int.from_bytes(r[5:], "big"))
            )
        o += n_entries * 10 + n_seeds * 4 + n_no_hash * 4
        self.blocks: list[Block] = []
        for i in range(n_blocks):
            r = data[o + i * 12 : o + i * 12 + 12]
            self.blocks.append(
                Block(
                    int.from_bytes(r[0:5], "little"),
                    int.from_bytes(r[5:8], "little"),
                    int.from_bytes(r[8:11], "little"),
                    r[11],
                )
            )
        o += n_blocks * 12
        self.methods = [
            data[o + i * method_len : o + (i + 1) * method_len].rstrip(b"\0").decode("utf-8", "replace")
            for i in range(n_methods)
        ]
        if self.flags & FLAG_ENCRYPTED:
            raise IoStoreError(f"{name}: encrypted container (not supported)")

    def method_name(self, block: Block) -> str:
        if block.method == 0:
            return "None"
        if block.method <= len(self.methods):
            return self.methods[block.method - 1]
        return "?"

    def read_chunks(
        self, chunks: list[Chunk], ucas: BinaryIO | SliceReader, oodle_exe: Path | None, work: Path
    ) -> dict[int, bytes]:
        needed_blocks: dict[int, bytes] = {}
        oodle_ids: list[int] = []
        oodle_streams: list[tuple[int, bytes]] = []
        for chunk in chunks:
            if chunk.length == 0:
                continue
            first = chunk.offset // self.block_size
            last = (chunk.offset + chunk.length - 1) // self.block_size
            for k in range(first, last + 1):
                if k in needed_blocks or k in oodle_ids:
                    continue
                if k >= len(self.blocks):
                    raise IoStoreError(f"{self.name}: chunk {chunk.index} references block {k} out of range")
                b = self.blocks[k]
                ucas.seek(b.offset)
                raw = ucas.read(b.compressed)
                if len(raw) != b.compressed:
                    raise IoStoreError(f"{self.name}: chunk {chunk.index} block {k} truncated")
                name = self.method_name(b).lower()
                if b.method == 0 or name == "none":
                    needed_blocks[k] = raw
                elif name == "zlib":
                    decoded = zlib.decompress(raw)
                    if len(decoded) != b.uncompressed:
                        raise IoStoreError(f"{self.name}: block {k} zlib size mismatch")
                    needed_blocks[k] = decoded
                elif "oodle" in name:
                    oodle_ids.append(k)
                    oodle_streams.append((b.uncompressed, raw))
                else:
                    raise IoStoreError(f"{self.name}: unsupported block compression {self.method_name(b)!r}")
        if oodle_streams:
            exe = require_oodle_batch(oodle_exe)
            decoded_list = oodle_batch(exe, oodle_streams, work)
            for k, data in zip(oodle_ids, decoded_list):
                if data is None:
                    raise IoStoreError(f"{self.name}: Oodle decompression failed for block {k}")
                needed_blocks[k] = data
        out: dict[int, bytes] = {}
        for chunk in chunks:
            if chunk.length == 0:
                out[chunk.index] = b""
                continue
            first = chunk.offset // self.block_size
            last = (chunk.offset + chunk.length - 1) // self.block_size
            buf = bytearray()
            for k in range(first, last + 1):
                buf += needed_blocks[k]
            start = chunk.offset - first * self.block_size
            out[chunk.index] = bytes(buf[start : start + chunk.length])
        return out


@dataclass
class Library:
    version: int
    group_ids: list[tuple[int, int, int]]
    shader_entries: list[int]
    group_entries: list[tuple[int, int, int, int]]
    indices: list[int]

    def shaders_of(self, group: int) -> list[tuple[int, int]]:
        first, count, _, _ = self.group_entries[group]
        return sorted((self.shader_entries[i] >> 34, i) for i in self.indices[first : first + count])


def parse_library(d: bytes) -> Library:
    if len(d) < 4:
        raise IoStoreError("shader library truncated")
    o = 0

    def array(size: int) -> bytes:
        nonlocal o
        if o + 4 > len(d):
            raise IoStoreError("shader library truncated before array count")
        (n,) = struct.unpack_from("<I", d, o)
        o += 4
        if o + n * size > len(d):
            raise IoStoreError(f"shader library: array of {n} x {size} bytes past the end")
        a = d[o : o + n * size]
        o += n * size
        return a

    (version,) = struct.unpack_from("<I", d, 0)
    o = 4
    if version != 1:
        raise IoStoreError(f"shader library version {version}, only 1 is supported")
    array(20)  # shader map hashes
    array(20)  # shader hashes
    gid = array(12)
    array(8)  # shader map entries
    sent = array(8)
    gent = array(16)
    idx = array(4)
    if o != len(d):
        raise IoStoreError(f"shader library: {len(d) - o} trailing bytes")
    return Library(
        version,
        [(a, b, t) for a, b, _, t in struct.iter_unpack("<QHBB", gid)],
        [x for (x,) in struct.iter_unpack("<Q", sent)],
        list(struct.iter_unpack("<IIII", gent)),
        [x for (x,) in struct.iter_unpack("<I", idx)],
    )


def nvn2_control_size(ctl: bytes) -> int:
    (size,) = struct.unpack_from("<I", ctl, CONTROL_SIZE_AT)
    return size if CONTROL_MIN_SIZE <= size < CONTROL_SIZE else CONTROL_SIZE


def split_record(rec: bytes) -> tuple[bytes, bytes] | None:
    """Return (control, code) for an NVN 2 shader record, or None if no valid control section is present."""
    at = rec.find(CONTROL_MAGIC)
    while at >= 0:
        if at + CONTROL_SIZE <= len(rec) and rec[at + 4 : at + 8] == CONTROL_VERSION_NVN2:
            ctl = rec[at : at + CONTROL_SIZE]
            (code_size,) = struct.unpack_from("<I", ctl, CODE_SIZE_AT)
            if 0 < code_size <= at - 4:
                return ctl, rec[at - 4 - code_size : at - 4]
        at = rec.find(CONTROL_MAGIC, at + 1)
    return None


def stage_key(ctl: bytes, code: bytes) -> str:
    """Match cg_shader_key (SHA-256 of normalized NVN 2 control section + code bytes up to control+0x44)."""
    return hashlib.sha256(ctl[: nvn2_control_size(ctl)] + code).hexdigest()


def default_oodle_batch() -> Path | None:
    host = "win32" if os.name == "nt" else ("darwin" if sys.platform == "darwin" else "linux")
    exe = "x_oodle_batch.exe" if os.name == "nt" else "x_oodle_batch"
    candidates = [
        KIT_ROOT / "build" / host / "gfx" / "tests" / exe,
        Path.cwd() / "build" / host / "gfx" / "tests" / exe,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def require_oodle_batch(explicit: Path | None) -> Path:
    exe = explicit or default_oodle_batch()
    if exe is None or not exe.is_file():
        raise IoStoreError(
            "Oodle-compressed shader data requires x_oodle_batch; build CradleKit gfx tests or pass --oodle-batch"
        )
    return exe


def oodle_batch(exe: Path, streams: list[tuple[int, bytes]], work: Path) -> list[bytes | None]:
    src, dst = work / "oodle-in.bin", work / "oodle-out.bin"
    with open(src, "wb") as f:
        for raw, data in streams:
            f.write(struct.pack("<II", raw, len(data)))
            f.write(data)
    res = subprocess.run([str(exe.resolve()), str(src), str(dst)], capture_output=True, text=True)
    if res.returncode != 0:
        raise IoStoreError(f"{exe.name} failed ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
    out: list[bytes | None] = []
    with open(dst, "rb") as f:
        for raw, _ in streams:
            hdr = f.read(4)
            if len(hdr) != 4:
                raise IoStoreError(f"{exe.name}: truncated output")
            (status,) = struct.unpack("<i", hdr)
            if status >= 0:
                if status != raw:
                    raise IoStoreError(f"{exe.name}: decoded size {status} != expected {raw}")
                data = f.read(raw)
                if len(data) != raw:
                    raise IoStoreError(f"{exe.name}: truncated decoded stream")
                out.append(data)
            else:
                out.append(None)
    src.unlink(missing_ok=True)
    dst.unlink(missing_ok=True)
    return out


def load_nup_module():
    lift_dir = str(KIT_ROOT / "lift")
    if lift_dir not in sys.path:
        sys.path.insert(0, lift_dir)
    from cradlelift import nup  # type: ignore

    return nup


@dataclass
class ContainerSource:
    name: str
    utoc_bytes: bytes
    open_ucas: object  # callable returning a context manager yielding BinaryIO | SliceReader


def iter_containers(inputs: list[Path]) -> list[ContainerSource]:
    sources: list[ContainerSource] = []
    nup_mod = None
    for inp in inputs:
        if inp.is_dir():
            for utoc in sorted(inp.rglob("*.utoc")):
                ucas = utoc.with_suffix(".ucas")
                if not ucas.is_file():
                    raise IoStoreError(f"{utoc}: missing sibling {ucas.name}")
                sources.append(ContainerSource(utoc.name, utoc.read_bytes(), lambda p=ucas: open(p, "rb")))
            continue
        if not inp.is_file():
            raise IoStoreError(f"{inp}: does not exist")
        if inp.suffix.lower() == ".utoc":
            ucas = inp.with_suffix(".ucas")
            if not ucas.is_file():
                raise IoStoreError(f"{inp}: missing sibling {ucas.name}")
            sources.append(ContainerSource(inp.name, inp.read_bytes(), lambda p=ucas: open(p, "rb")))
            continue
        if nup_mod is None:
            nup_mod = load_nup_module()
        if not nup_mod.is_nup(inp):
            raise IoStoreError(f"{inp}: expected a .nup package, .utoc file, or RomFS directory")
        pkg = nup_mod.Nup(inp)
        romfs = pkg.files("romfs")
        for rel, entry in romfs.items():
            if not rel.lower().endswith(".utoc"):
                continue
            ucas_rel = rel[:-5] + ".ucas"
            ucas_entry = romfs.get(ucas_rel)
            if ucas_entry is None:
                # Match case-insensitively across package paths.
                lower_target = ucas_rel.lower()
                for k, v in romfs.items():
                    if k.lower() == lower_target:
                        ucas_entry = v
                        break
            if ucas_entry is None:
                raise IoStoreError(f"{inp}:{rel}: missing sibling .ucas in RomFS")
            utoc_bytes = pkg.read(entry)

            def _open(pkg=pkg, ucas_entry=ucas_entry):
                if ucas_entry.zstd:
                    return nullcontext(io.BytesIO(pkg.read(ucas_entry)))

                class _Ctx:
                    def __enter__(self):
                        self._f = open(pkg.path, "rb")
                        return SliceReader(self._f, ucas_entry.offset, ucas_entry.size)

                    def __exit__(self, *exc):
                        self._f.close()

                return _Ctx()

            sources.append(ContainerSource(f"{inp.name}:{rel}", utoc_bytes, _open))
    return sources


def cmd_info(sources: list[ContainerSource]) -> int:
    found = 0
    for src in sources:
        toc = Toc(src.utoc_bytes, src.name)
        shader = [c for c in toc.chunks if c.type in SHADER_TYPES]
        if not shader and len(sources) > 1:
            continue
        found += 1
        print(
            f"{toc.name}: version {toc.version}, flags {toc.flags:#x}, block size {toc.block_size}, "
            f"{len(toc.chunks)} chunks, {len(toc.blocks)} blocks, methods {toc.methods}"
        )
        print("  chunks by type:", {CHUNK_TYPES.get(t, t): n for t, n in sorted(Counter(c.type for c in toc.chunks).items())})
        print("  blocks by method:", dict(Counter(toc.method_name(b) for b in toc.blocks)))
        print(f"  shader chunks: {len(shader)}, {sum(c.length for c in shader)} bytes")
    if found == 0:
        print("ue_shaders: no shader containers found", file=sys.stderr)
        return 1
    return 0


def cmd_extract(sources: list[ContainerSource], out: Path, oodle_exe: Path | None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    for src in sources:
        toc = Toc(src.utoc_bytes, src.name)
        lib_chunks = [c for c in toc.chunks if c.type == 8]
        if not lib_chunks:
            continue
        by_id = {(c.chunk_id, c.chunk_index, c.type): c for c in toc.chunks}
        with src.open_ucas() as ucas, tempfile.TemporaryDirectory(dir=out) as tmp:
            work = Path(tmp)
            lib_bytes = toc.read_chunks(lib_chunks, ucas, oodle_exe, work)
            libs = [parse_library(lib_bytes[c.index]) for c in lib_chunks]
            group_chunks_needed: dict[int, Chunk] = {}
            for lib in libs:
                for gid in lib.group_ids:
                    chunk = by_id.get(gid)
                    if chunk is not None:
                        group_chunks_needed[chunk.index] = chunk
            group_bytes = toc.read_chunks(list(group_chunks_needed.values()), ucas, oodle_exe, work)
            for lib in libs:
                streams: list[tuple[int, int, bytes]] = []
                stored: dict[int, bytes] = {}
                for g, (gid, (_, _, raw, comp)) in enumerate(zip(lib.group_ids, lib.group_entries)):
                    chunk = by_id.get(gid)
                    if chunk is None or chunk.length != comp:
                        counts["groups_missing"] += 1
                        continue
                    data = group_bytes[chunk.index]
                    if raw == comp:
                        stored[g] = data
                    else:
                        streams.append((g, raw, data))
                groups = dict(stored)
                if streams:
                    exe = require_oodle_batch(oodle_exe)
                    decoded = oodle_batch(exe, [(raw, data) for _, raw, data in streams], work)
                    for (g, _, _), data in zip(streams, decoded):
                        if data is None:
                            counts["groups_failed"] += 1
                        else:
                            groups[g] = data
                for g, data in groups.items():
                    counts["groups"] += 1
                    shaders = lib.shaders_of(g)
                    ends = [off for off, _ in shaders[1:]] + [len(data)]
                    for (off, s), end in zip(shaders, ends):
                        parts = split_record(data[off:end])
                        if parts is None:
                            counts["records_without_control"] += 1
                            continue
                        ctl, code = parts
                        key = stage_key(ctl, code)
                        counts[FREQUENCIES.get(lib.shader_entries[s] & 0xF, "other")] += 1
                        ctl_path = out / f"{key}.ctl"
                        code_path = out / f"{key}.code"
                        if (
                            ctl_path.is_file()
                            and code_path.is_file()
                            and ctl_path.stat().st_size == len(ctl)
                            and code_path.stat().st_size == len(code)
                        ):
                            counts["already_there"] += 1
                            continue
                        ctl_path.write_bytes(ctl)
                        code_path.write_bytes(code)
                        counts["written"] += 1
    if counts["groups"] == 0:
        print("ue_shaders: no shader groups extracted", file=sys.stderr)
        return 1
    summary = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    print(f"ue_shaders: {summary}")
    return 1 if counts["groups_failed"] or counts["groups_missing"] else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract NVN 2 shader stages from UE5 IoStore (.utoc/.ucas) or .nup packages.")
    sub = ap.add_subparsers(dest="command", required=True)
    p_info = sub.add_parser("info", help="List IoStore containers and shader chunks")
    p_info.add_argument("inputs", type=Path, nargs="+")
    p_ext = sub.add_parser("extract", help="Write <key>.ctl and <key>.code files for all shader library entries")
    p_ext.add_argument("inputs", type=Path, nargs="+")
    p_ext.add_argument("--out", type=Path, required=True)
    p_ext.add_argument("--oodle-batch", type=Path, default=None)
    args = ap.parse_args()
    try:
        sources = iter_containers(args.inputs)
        if args.command == "info":
            return cmd_info(sources)
        return cmd_extract(sources, args.out, args.oodle_batch)
    except (IoStoreError, OSError, ValueError) as exc:
        print(f"ue_shaders: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
