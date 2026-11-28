# SPDX-License-Identifier: GPL-3.0-or-later
"""Game-free AArch64 samples for the unit tests: assembly or C built with the system's clang for aarch64, linked by
ld.lld at the module base, and wrapped in a minimal NSO (MOD0, a dynamic section, RELATIVE relocations as seeds) that
cradlelift/nso.py loads like a game's.

Tools: clang (any, with the AArch64 target), ld.lld and llvm-objcopy (PATH, else Homebrew's lld@21 / llvm@21).
"""
import hashlib
import os
import shutil
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'build' / 'test' / 'unit'
BASE = 0x7000000000
R_AARCH64_RELATIVE = 1027


def tool(name, *homebrew):
    p = shutil.which(name)
    if p:
        return p
    for d in homebrew:
        q = Path('/opt/homebrew/opt') / d / 'bin' / name
        if q.exists():
            return str(q)
    return None


CLANG = tool('clang')
LLD = tool('ld.lld', 'lld@21', 'lld', 'llvm@21', 'llvm')
OBJCOPY = tool('llvm-objcopy', 'llvm@21', 'llvm')


def available():
    return bool(CLANG and LLD and OBJCOPY)


# An NSO's first two words: a branch over the second, which holds the MOD0 offset (nso() fills it in).
HEADER = """
    .section .text.0hdr, "ax"
    .globl __nso_start
__nso_start:
    b __nso_body
    .word 0
__nso_body:
    ret
"""


def build(src, kind='s', cflags=()):
    """(image bytes, {symbol: address}) of an assembly ('s') or C ('c') source linked at BASE after the NSO header,
    .text then .rodata."""
    WORK.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1((kind + src + ' '.join(cflags)).encode()).hexdigest()[:12]
    s, o, elf, binf = (WORK / f'{tag}.{kind}', WORK / f'{tag}.o', WORK / f'{tag}.elf', WORK / f'{tag}.bin')
    s.write_text(src)
    h, ho = WORK / 'hdr.s', WORK / 'hdr.o'
    h.write_text(HEADER)
    cc = [CLANG, '-target', 'aarch64-linux-gnu', '-c']
    copt = ['-O2', '-fno-pic', '-ffreestanding', '-fno-asynchronous-unwind-tables'] if kind == 'c' else []
    subprocess.check_call(cc + [str(h), '-o', str(ho)])
    subprocess.check_call(cc + copt + list(cflags) + [str(s), '-o', str(o)])
    # .rodata right after .text in one segment, so the binary is the image from BASE on
    lds = WORK / f'{tag}.ld'
    lds.write_text(f'SECTIONS {{ . = {BASE:#x}; .text : {{ *(.text.0hdr) *(.text*) }} .rodata : {{ *(.rodata*) }} }}\n')
    subprocess.check_call([LLD, '-T', str(lds), '-e', '__nso_start', str(ho), str(o), '-o', str(elf)])
    subprocess.check_call([OBJCOPY, '-O', 'binary', '--only-section=.text', '--only-section=.rodata', str(elf),
                           str(binf)])
    syms = {}
    out = subprocess.run([tool('llvm-nm', 'llvm@21', 'llvm') or 'nm', str(elf)], capture_output=True, text=True).stdout
    for line in out.splitlines():
        f = line.split()
        if len(f) == 3:
            syms[f[2]] = int(f[0], 16)
    return binf.read_bytes(), syms


def nso(text, seeds=(), path=None):
    """A minimal uncompressed NSO whose .text is text (at offset 0) and whose RELATIVE relocations name seeds
    (addresses relative to the module), followed by MOD0, the dynamic section and the relocations in .data."""
    text = text + bytes(-len(text) % 0x1000)
    data = bytearray()
    mod0 = len(text)          # MOD0 at the start of .data
    dyn_off = mod0 + 0x40
    rela_off = dyn_off + 0x40
    rela = b''.join(struct.pack('<QQq', 0, R_AARCH64_RELATIVE, s) for s in seeds)
    dyn = struct.pack('<QQQQQQ', 7, rela_off, 8, len(rela), 0, 0)   # DT_RELA, DT_RELASZ, DT_NULL
    end = rela_off + len(rela)
    rel = lambda a: a - mod0
    # MOD0: dynamic, bss start, bss end, eh_frame_hdr start (0: none), eh end, module object
    data += b'MOD0' + struct.pack('<6i', rel(dyn_off), rel(end), rel(end), rel(0), rel(0), rel(end))
    data += bytes(0x40 - len(data)) + dyn + bytes(0x40 - len(dyn)) + rela
    data += bytes(-len(data) % 0x1000)
    image_text = bytearray(text)
    struct.pack_into('<I', image_text, 4, mod0)   # the first word's neighbour holds the MOD0 offset, as an NSO's
    head = bytearray(0x100)
    head[0:4] = b'NSO0'
    segs = [(0x100, 0, len(text)), (0x100 + len(text), len(text), 0), (0x100 + len(text), len(text), len(data))]
    for i, (fo, mo, sz) in enumerate(segs):
        struct.pack_into('<III', head, 0x10 + 0x10 * i, fo, mo, sz)
        struct.pack_into('<I', head, 0x60 + 4 * i, sz)
    head[0x40:0x48] = b'\x5a' * 8   # build id
    blob = bytes(head) + bytes(image_text) + bytes(data)
    path = Path(path or WORK / f'{hashlib.sha1(blob).hexdigest()[:12]}.nso')
    path.write_bytes(blob)
    return path


def exefs(text, seeds=(), name='main'):
    """A folder holding one module, the NSO of text: an ExeFS for gen."""
    d = WORK / ('exefs-' + hashlib.sha1(text + bytes(str(seeds), 'ascii')).hexdigest()[:12])
    d.mkdir(parents=True, exist_ok=True)
    nso(text, seeds, d / name)
    return d


def env_clean():
    """No compiler caches or temporaries on the system disk (TMPDIR is set by the caller)."""
    return dict(os.environ)
