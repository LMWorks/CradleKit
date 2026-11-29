# SPDX-License-Identifier: GPL-3.0-or-later
"""Guest address layout of the loaded modules, computed from their sizes.

Guest addresses equal host addresses, and the lifter writes absolute addresses into the generated C, so the
generator and the runtime must agree on every module base. This is the single place that decides them: the generator
calls layout() and writes the result into <out>/layout.h and layout.json, which the runtime and the build read.

Modules are placed in Horizon's load order (rtld is dropped; the host links the modules): main, subsdk0..9, sdk.
Where they go is a Window (the game's profile, [layout]): the first base is window base + module offset, each base is
aligned to `align`, and the end must stay at or below `limit`. DKB's and Orbitals' current layout is the window at 0
with the modules at 0x70_0000_0000 (448 GiB), 2 MiB alignment, everything below 2^39 (the limit of the addresses IPC
buffers can encode). The shared memory model (shared-platform-plan.md 3.1) moves the window to [512 GiB, 1008 GiB) with
a Horizon-like layout inside it; that is another Window, not yet any game's default. The Eden-hosted build of Grapnel
is the window at 0 with the modules at 0x8000_0000, packed as Eden loads them (`packing = "eden"`): rtld first, then
main, subsdk0..9, sdk back to back, each taking its page-aligned image (.data end plus .bss), with rtld's argument block
(`rtld_args`, 0x9000 when the emulator passes program arguments) after rtld, from 0x8000_0000 plus the emulator's ASLR
offset (module_offset = 0x8000_0000 + (rng_seed << 12)) (Grapnel nx2/image.py, from Eden's loader/nso.cpp LoadModule).
rtld then has an address but is not lifted unless named: in the emulator it runs as the emulator's own code.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .exefs import ExeFS
from .nso import Nso

ORDER = ['main'] + [f'subsdk{i}' for i in range(10)] + ['sdk']
EDEN_ORDER = ['rtld'] + ORDER
PAGE = 0x1000


@dataclass(frozen=True)
class Window:
    base: int = 0                  # where the guest window starts (0: guest addresses as they are)
    module_offset: int = 0x7000000000   # first module base, from the window base
    align: int = 0x200000          # each module base is a multiple of this
    limit: int = 1 << 39           # absolute address the modules must end at or below
    packing: str = 'aligned'       # 'aligned': main, subsdk*, sdk at `align`; 'eden': rtld first, back to back by page
    rtld_args: int = 0             # 'eden': bytes after rtld for its argument block (Eden: 0x9000 with program arguments)

    def __post_init__(self):
        if self.packing not in ('aligned', 'eden'):
            raise ValueError(f'layout packing {self.packing!r}: aligned or eden')
        if self.rtld_args % PAGE or self.rtld_args < 0 or self.rtld_args and self.packing != 'eden':
            raise ValueError(f'layout rtld_args {self.rtld_args:#x}: a multiple of 4 KiB, with packing "eden" only')
        if self.align <= 0 or self.align & (self.align - 1):
            raise ValueError(f'layout align {self.align:#x} is not a power of two')
        if (self.base + self.module_offset) % (PAGE if self.packing == 'eden' else self.align):
            raise ValueError(f'first module base {self.base + self.module_offset:#x} is not {self.align:#x}-aligned')

    @property
    def first(self):
        return self.base + self.module_offset


# DKB's and Orbitals' layout: FIRST_BASE 0x7000000000, ALIGN 0x200000, ADDRESS_LIMIT 1 << 39 (recomp/layout.py).
CURRENT = Window()
# The shared window: CradleKit's default plat_config (base 512 GiB, span 512 GiB, limit 0xFC_0000_0000, the end of a
# PS5 title's map, on every OS), read from include/platform.h so the two cannot drift; the modules at Horizon's usual
# code base 0x800_0000 inside it. The layout must end at or below the limit, not the span's end. (The dirty table is an
# array in the program's image, plat_win_dirty_table, reached PC-relative: nothing here places it.) Exercised by the
# tests; no game uses it yet.
def _platform_define(name):
    text = (Path(__file__).resolve().parents[2] / 'include' / 'platform.h').read_text()
    m = re.search(r'^#define ' + name + r'\s+(0x[0-9A-Fa-f]+|\d+)u?l*l*', text, re.M)
    if not m:
        raise RuntimeError(f'include/platform.h has no {name}')
    return int(m.group(1), 0)


SHARED = Window(base=_platform_define('PLAT_WIN_DEFAULT_BASE'), module_offset=0x8000000, align=0x200000,
                limit=_platform_define('PLAT_WIN_DEFAULT_LIMIT'))


# Grapnel's Eden-hosted build: Eden's process code address for a 39-bit process with no ASLR offset (add the offset,
# (rng_seed << 12) & 0xfff000, to module_offset when the emulator runs with one).
EDEN = Window(module_offset=0x80000000, packing='eden')


def align_up(v, a):
    return (v + a - 1) & ~(a - 1)


def place(sizes, window=CURRENT):
    """[(name, base, size)] for {name: image size}, in load order."""
    out, base = [], window.first
    eden = window.packing == 'eden'
    for name in EDEN_ORDER if eden else ORDER:
        if name not in sizes:
            continue
        out.append((name, base, sizes[name]))
        if eden:   # Eden's LoadModule: the next module right after this one's page-aligned image
            base = align_up(base + sizes[name], PAGE) + (window.rtld_args if name == 'rtld' else 0)
        else:
            base = align_up(base + sizes[name], window.align)
    if base > window.limit:
        raise ValueError(f'modules end at {base:#x}, above the layout limit {window.limit:#x}')
    return out


def layout(exefs, window=CURRENT):
    """[(name, base, size)] for the modules present in the ExeFS (a folder or a .nup package), in load order."""
    fs = ExeFS(exefs)
    order = EDEN_ORDER if window.packing == 'eden' else ORDER
    return place({name: Nso(fs.spec(name)).size for name in order if fs.has(name)}, window)


def write(mods, outdir, tool='cradlelift', mem_base=0):
    """layout.json for Python tools and layout.h for the runtime. tool: options.tool_name; mem_base: options.mem_base,
    written into layout.h as RT_MEM_BASE when it is not 0 (the runtime's accesses must add the same base)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'layout.json').write_text(json.dumps(
        [{'name': n, 'base': f'{b:#x}', 'size': f'{s:#x}'} for n, b, s in mods], indent=1) + '\n')
    lines = [f'// Module layout chosen by {tool}/layout.py. Generated; do not edit.', '#pragma once', '']
    for n, b, s in mods:
        lines.append(f'#define MOD_{n.upper()}_BASE {b:#x}ull')
        lines.append(f'#define MOD_{n.upper()}_SIZE {s:#x}ull')
    lines += ['', f'#define MOD_COUNT {len(mods)}',
              '#define MOD_LIST(X) ' + ' '.join(f'X({n}, {n.upper()})' for n, _, _ in mods), '']
    if mem_base:
        lines += [f'#define RT_MEM_BASE {mem_base:#x}ull   // options.mem_base: host address = guest address + this', '']
    (outdir / 'layout.h').write_text('\n'.join(lines))


def read(outdir):
    """[(name, base, size)] from a layout.json written by write()."""
    data = json.loads((Path(outdir) / 'layout.json').read_text())
    return [(m['name'], int(m['base'], 16), int(m['size'], 16)) for m in data]
