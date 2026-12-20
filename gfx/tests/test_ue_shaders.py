#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end test for gfx/tools/ue_shaders.py, x_oodle_batch, and x_core_prebuild translate-stages.

Synthesizes a minimal Switch 2 .nup package containing an unencrypted UE5 IoStore container (.utoc/.ucas) with one
ShaderCodeLibrary chunk and one stored ShaderCode group carrying NVN 2 VS, FS, and CS records. Uses no game data.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[2]
UE_SHADERS = KIT_ROOT / "gfx" / "tools" / "ue_shaders.py"
INST = struct.pack("<8I", 0x794D, 0, 0x03800000, 0, 0x7947, 0xFFFFFFF0, 0x0383FFFF, 0x000FC000)


def host_tools_dir() -> Path:
    host = "win32" if os.name == "nt" else ("darwin" if sys.platform == "darwin" else "linux")
    return KIT_ROOT / "build" / host / "gfx" / "tests"


def exe_path(tools_dir: Path, name: str) -> Path:
    return tools_dir / (name + (".exe" if os.name == "nt" else ""))


def make_nvn2_stage(stage_id: int, sph0: int = 0, sph_out: int = 0) -> tuple[bytes, bytes]:
    code = bytearray()
    if stage_id != 5:
        sph = bytearray(0x80)
        struct.pack_into("<I", sph, 0, sph0)
        if sph_out:
            struct.pack_into("<I", sph, 0x48, sph_out)
        code += sph
    code += INST
    ctl = bytearray(0xD8)
    struct.pack_into("<II", ctl, 0, 0x98761234, 0xC9)
    struct.pack_into("<I", ctl, 0x30, 0xD8)
    struct.pack_into("<I", ctl, 0x38, len(code))
    struct.pack_into("<I", ctl, 0x40, len(code))
    struct.pack_into("<I", ctl, 0x44, len(code))
    struct.pack_into("<H", ctl, 0x56, stage_id)
    if stage_id == 5:
        struct.pack_into("<III", ctl, 0x58, 32, 1, 1)
    return bytes(ctl), bytes(code)


def build_iostore() -> tuple[bytes, bytes]:
    stages = [
        (0, *make_nvn2_stage(0, 0x0481)),  # VS
        (3, *make_nvn2_stage(1, 0x1482, 0xF)),  # FS
        (5, *make_nvn2_stage(5)),  # CS
    ]
    group = bytearray()
    shader_entries = []
    for freq, ctl, code in stages:
        off = len(group)
        group += b"test_shader\0" + code + struct.pack("<I", 0) + ctl
        shader_entries.append((off << 34) | freq)

    group_chunk_id = (0x1122334455667788, 0, 9)
    lib = bytearray()
    lib += struct.pack("<I", 1)  # version
    lib += struct.pack("<I", 0)  # shader map hashes
    lib += struct.pack("<I", len(stages)) + b"\0" * (20 * len(stages))  # shader hashes
    lib += struct.pack("<I", 1) + struct.pack("<QHBB", group_chunk_id[0], group_chunk_id[1], 0, group_chunk_id[2])
    lib += struct.pack("<I", 0)  # shader map entries
    lib += struct.pack("<I", len(shader_entries)) + b"".join(struct.pack("<Q", x) for x in shader_entries)
    lib += struct.pack("<I", 1) + struct.pack("<IIII", 0, len(stages), len(group), len(group))
    lib += struct.pack("<I", len(stages)) + b"".join(struct.pack("<I", i) for i in range(len(stages)))

    block_size = 0x10000
    chunks = [
        ((0x8877665544332211, 0, 8), bytes(lib)),
        (group_chunk_id, bytes(group)),
    ]
    ucas = bytearray()
    offsets = []
    blocks = []
    logical = 0
    for _, payload in chunks:
        offsets.append((logical, len(payload)))
        blocks.append((len(ucas), len(payload), len(payload), 0))
        ucas += payload
        logical += block_size

    utoc = bytearray(144)
    utoc[0:16] = b"-==--==--==--==-"
    struct.pack_into(
        "<BBHIIIIIIIII",
        utoc,
        16,
        8,  # version
        0,
        0,
        144,  # header size
        len(chunks),
        len(blocks),
        12,  # block entry size
        0,  # compression methods
        0,  # method name length
        block_size,
        0,  # dir index size
        1,  # partitions
    )
    struct.pack_into("<B", utoc, 16 + 64, 0)  # flags (unencrypted)
    for (cid, cidx, ctype), _ in chunks:
        utoc += struct.pack("<QHBB", cid, cidx, 0, ctype)
    for off, length in offsets:
        utoc += off.to_bytes(5, "big") + length.to_bytes(5, "big")
    for boff, comp, uncomp, method in blocks:
        utoc += boff.to_bytes(5, "little") + comp.to_bytes(3, "little") + uncomp.to_bytes(3, "little") + bytes([method])
    return bytes(utoc), bytes(ucas)


def build_nup(files: dict[str, bytes]) -> bytes:
    """Build a minimal NUPv1 archive matching cradlelift/nup.py."""
    pool = bytearray()

    def add_name(name: str) -> tuple[int, int]:
        raw = name.encode("utf-8")
        off = len(pool)
        pool.extend(raw)
        return off, len(raw)

    # Single directory tree: 0="" (root), 1="Test", 2="Content", 3="Paks"
    dir_names = ["", "Test", "Content", "Paks"]
    dir_offsets = [add_name(n) for n in dir_names]
    file_entries = []
    file_data = bytearray()
    data_base = 0x100
    for name, payload in sorted(files.items()):
        noff, nlen = add_name(name)
        file_entries.append((noff, nlen, len(payload), data_base + len(file_data), len(payload)))
        file_data += payload

    nd = len(dir_names)
    nf = len(file_entries)
    # Children array: dir0->[1], dir1->[2], dir2->[3], dir3->[nd + i...]
    children = [1, 2, 3] + [nd + i for i in range(nf)]
    dirs_bytes = bytearray()
    dirs_bytes += struct.pack("<4I8x", dir_offsets[0][0], dir_offsets[0][1], 0, 1)
    dirs_bytes += struct.pack("<4I8x", dir_offsets[1][0], dir_offsets[1][1], 1, 1)
    dirs_bytes += struct.pack("<4I8x", dir_offsets[2][0], dir_offsets[2][1], 2, 1)
    dirs_bytes += struct.pack("<4I8x", dir_offsets[3][0], dir_offsets[3][1], 3, nf)

    files_bytes = bytearray()
    for noff, nlen, size, offset, stored in file_entries:
        rec = bytearray(80)
        struct.pack_into("<IIQQQ", rec, 0, noff, nlen, size, offset, stored)
        rec[0x40] = 0  # raw
        files_bytes += rec

    children_bytes = b"".join(struct.pack("<I", c) for c in children)
    pkg = bytearray(0x40)
    struct.pack_into("<QIIII", pkg, 0, 0x0400000000001000, 0, 0xFFFFFFFF, 0, 1)
    pkg[0x18] = 0  # base game

    toc_body_before_pool = 0x30 + len(pkg) + len(dirs_bytes) + len(files_bytes) + len(children_bytes)
    toc_header = struct.pack("<4sIQQQQ8x", b"TOC\x01", 1, nd, nf, toc_body_before_pool, len(pool))
    toc = toc_header + pkg + dirs_bytes + files_bytes + children_bytes + pool

    toc_off = data_base + len(file_data)
    head = bytearray(data_base)
    head[0:4] = b"NUP\x01"
    struct.pack_into("<I", head, 8, toc_off)
    return bytes(head) + bytes(file_data) + bytes(toc)


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise AssertionError(f"command failed ({proc.returncode}): {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return proc


def test_oodle_batch(oodle_exe: Path, tmp: Path) -> None:
    empty_in, empty_out = tmp / "empty.in", tmp / "empty.out"
    empty_in.write_bytes(b"")
    run([str(oodle_exe), str(empty_in), str(empty_out)])
    assert empty_out.read_bytes() == b""

    zero_in, zero_out = tmp / "zero.in", tmp / "zero.out"
    zero_in.write_bytes(struct.pack("<II", 0, 0))
    run([str(oodle_exe), str(zero_in), str(zero_out)])
    assert zero_out.read_bytes() == struct.pack("<i", 0)

    bad_in, bad_out = tmp / "bad.in", tmp / "bad.out"
    bad_in.write_bytes(struct.pack("<II", 64, 4) + b"\xde\xad\xbe\xef")
    run([str(oodle_exe), str(bad_in), str(bad_out)])
    assert bad_out.read_bytes() == struct.pack("<i", -1)


def main() -> int:
    tools = host_tools_dir()
    oodle_exe = exe_path(tools, "x_oodle_batch")
    prebuild_exe = exe_path(tools, "x_core_prebuild")
    if not oodle_exe.is_file() or not prebuild_exe.is_file():
        print(f"test_ue_shaders: missing tools under {tools}; build gfx tests first", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="cg-ue-shaders-") as td:
        tmp = Path(td)
        test_oodle_batch(oodle_exe, tmp)

        utoc, ucas = build_iostore()
        paks = tmp / "romfs" / "Test" / "Content" / "Paks"
        paks.mkdir(parents=True)
        (paks / "Test-Switch2.utoc").write_bytes(utoc)
        (paks / "Test-Switch2.ucas").write_bytes(ucas)
        nup_path = tmp / "game.nup"
        nup_path.write_bytes(build_nup({"Test-Switch2.utoc": utoc, "Test-Switch2.ucas": ucas}))

        info_nup = run([sys.executable, str(UE_SHADERS), "info", str(nup_path)])
        assert "shader chunks: 2" in info_nup.stdout
        info_dir = run([sys.executable, str(UE_SHADERS), "info", str(tmp / "romfs")])
        assert "shader chunks: 2" in info_dir.stdout

        out_nup = tmp / "stages-nup"
        ext1 = run([sys.executable, str(UE_SHADERS), "extract", str(nup_path), "--out", str(out_nup)])
        assert "written 3" in ext1.stdout and "cs 1" in ext1.stdout and "ps 1" in ext1.stdout and "vs 1" in ext1.stdout
        ext2 = run([sys.executable, str(UE_SHADERS), "extract", str(nup_path), "--out", str(out_nup)])
        assert "already_there 3" in ext2.stdout

        out_dir = tmp / "stages-dir"
        ext3 = run([sys.executable, str(UE_SHADERS), "extract", str(paks / "Test-Switch2.utoc"), "--out", str(out_dir)])
        assert "written 3" in ext3.stdout
        assert sorted(p.name for p in out_nup.iterdir()) == sorted(p.name for p in out_dir.iterdir())

        bank = tmp / "bank"
        cs_dir = tmp / "cs"
        run([
            str(prebuild_exe), "translate-stages", str(out_nup), str(bank),
            "--host", "ps5-radv", "--shader-bounds", "--depth-mode", "zero",
            "--jobs", "2", "--compute-manifest", str(cs_dir),
        ])
        bins = list((bank / "translations-v2").glob("*.bin"))
        assert len(bins) == 3, f"expected 3 bank entries, got {len(bins)}"
        manifest_lines = [
            line for line in (cs_dir / "manifest.txt").read_text().splitlines()
            if line and not line.startswith("#")
        ]
        assert manifest_lines[0] == "cradlegfx-manifest 1"
        p_lines = [line for line in manifest_lines[1:] if line.startswith("P ")]
        assert len(p_lines) == 1 and " 5:" in p_lines[0], p_lines

    print("test_ue_shaders: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
