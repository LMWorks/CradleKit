#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the standalone PS5 probe package and the native ELF used to sign it."""

import argparse
import json
import struct
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(app, elf):
    require(app.name == "ORBP00001", "unexpected title folder")
    param = json.loads((app / "sce_sys/param.json").read_text())
    require(param["titleId"] == app.name and param["contentId"] == "UP9000-ORBP00001_00-CKHOSTIMPORT0001",
            "unexpected title or content ID")
    require("kernel" not in param, "expected default memory configuration")
    paths = ("env.txt", "sce_module/libc.prx", "sce_sys/icon0.png", "sce_sys/pic0.dds", "sce_sys/pic1.dds")
    for name in paths:
        require((app / name).stat().st_size, f"{name} is empty")
    with (app / "eboot.bin").open("rb") as signed:
        require(signed.read(4) == struct.pack("<I", 0x1D3D154F), "invalid SELF magic")

    with elf.open("rb") as image:
        header = image.read(64)
        require(header[:6] == b"\x7fELF\x02\x01", "expected a little-endian ELF64 image")
        phoff, = struct.unpack_from("<Q", header, 32)
        entsize, count = struct.unpack_from("<HH", header, 54)
        total = 0
        require(entsize >= 56, "invalid program header entry size")
        for index in range(count):
            image.seek(phoff + index * entsize)
            kind, _, offset, addr, _, filesz, memsz, _ = struct.unpack("<IIQQQQQQ", image.read(56))
            if kind == 1 and memsz:
                require(filesz <= memsz and offset + filesz <= elf.stat().st_size, "invalid load segment")
                total += (addr % 0x4000 + memsz + 0x3fff) & ~0x3fff
        require(0 < total <= 256 << 20, "load segments exceed the title's flexible-memory budget")
    print(f"preflight: {app.name}, {total / (1 << 20):.2f} MiB loaded, default kernel memory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("title", type=Path)
    parser.add_argument("elf", type=Path)
    args = parser.parse_args()
    try:
        verify(args.title, args.elf)
    except (KeyError, OSError, ValueError, struct.error) as error:
        parser.exit(1, f"preflight: {error}\n")


if __name__ == "__main__":
    main()
