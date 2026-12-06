# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line of the lifter.

  python3 -m cradlelift gen --exefs <dir|file.nup> --out <dir> [--profile <file>] [--jobs N] [--modules a,b]
                            [--limit N] [--chunk-fns N] [--chunk-bytes B] [--big-fn B] [--mods DIR] [--image FILE]
  python3 -m cradlelift layout --exefs <dir|file.nup> [--profile <file>]     the module bases, one per line
  python3 -m cradlelift options                                              every option with its default
  python3 -m cradlelift check --profile <file> [--exefs <dir|file.nup>]      a game's profile and patch table
  python3 -m cradlelift fingerprint --exefs <dir|file.nup> --module main <offset> [...]
                                                                             engine-rule blocks for the functions
                                                                             holding these offsets (cradlelift/engines.py)

A game keeps its profile and its patch table in its own repository (README.md, "Profiles"); the lifter defines their
formats (cradlelift/profile.py, cradlelift/patches.py) and applies them. `check` is what a game's CI runs: it parses
both, and with --exefs also checks the build ids and every patched word against the game's code, without lifting.
"""
import argparse
import sys
from dataclasses import fields
from pathlib import Path

from . import gen
from .layout import layout
from .options import Options
from .profile import Profile, load
from .stamp import Generation


def main(argv=None):
    ap = argparse.ArgumentParser(prog='cradlelift', description='AArch64 to C lifter for Switch games')
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gen', help='lift an ExeFS into C')
    g.add_argument('--exefs', type=Path, required=True, help='the ExeFS folder, or a .nup package')
    g.add_argument('--out', type=Path, required=True)
    g.add_argument('--profile', type=Path, help='the game\'s profile (TOML; cradlelift/profile.py)')
    g.add_argument('--modules', default='', help='comma-separated; default: the profile\'s, else every module')
    g.add_argument('--jobs', type=int, default=0, help='emit workers (default: by free memory and CPU count)')
    g.add_argument('--limit', type=int, default=Generation.limit, help='emit only the first N functions of each module')
    g.add_argument('--chunk-fns', type=int, default=Generation.chunk_fns, help='functions per chunk at most')
    g.add_argument('--chunk-bytes', type=int, default=Generation.chunk_bytes, help='estimated bytes of C per chunk')
    g.add_argument('--big-fn', type=int, default=Generation.big_fn,
                   help='estimated bytes of C from which a function gets its own chunk')
    g.add_argument('--mods', type=Path, help='code mods folder (options.code_mods; default: mods/ beside --exefs)')
    g.add_argument('--image', type=Path, help='the enabled code mods\' bytes, JSON (options.code_mods)')
    g.add_argument('--no-hot-list', action='store_true', help='ignore the profile\'s hot_functions list')
    g.add_argument('--no-played-list', action='store_true', help='apply reg_locals without the played_functions filter')
    g.add_argument('--no-manifest-options', action='store_true',
                   help='leave the profile name and changed options out of manifest.json (as the originals)')
    lo = sub.add_parser('layout', help='print the module bases')
    lo.add_argument('--exefs', type=Path, required=True)
    lo.add_argument('--profile', type=Path)
    sub.add_parser('options', help='list the options and their defaults')
    ck = sub.add_parser('check', help="check a game's profile and patch table (and, with --exefs, its patched words)")
    ck.add_argument('--profile', type=Path, required=True)
    ck.add_argument('--exefs', type=Path, help='the ExeFS folder or .nup: also check build ids and original words')
    fp = sub.add_parser('fingerprint', help='engine-rule function blocks (size, fingerprint, cuts) for module offsets')
    fp.add_argument('--exefs', type=Path, required=True)
    fp.add_argument('--module', default='main')
    fp.add_argument('--profile', type=Path, help='for its layout and discovery options')
    fp.add_argument('offsets', nargs='+', help='module offsets (hex) of the words to cut')
    a = ap.parse_args(argv)
    if a.cmd == 'options':
        for f in fields(Options):
            print(f'{f.name} = {f.default!r}')
        return 0
    try:
        prof = load(a.profile) if a.profile else Profile()
        if a.cmd == 'check':
            return check(prof, a.exefs)
    except (ValueError, OSError) as error:
        ap.error(str(error))
    if a.cmd == 'fingerprint':
        from . import engines
        from .exefs import ExeFS
        from .module import Module
        bases = {n: b for n, b, _ in layout(a.exefs, prof.window)}
        mod = Module(a.module, ExeFS(a.exefs).spec(a.module), bases[a.module], 'c', (), prof.options)
        starts, _ = gen.discover(mod, prof.options)
        print(engines.describe(mod, mod.lo + starts * 4, [int(o, 16) for o in a.offsets]))
        return 0
    if a.cmd == 'layout':
        for n, b, s in layout(a.exefs, prof.window):
            print(f'{n:8} {b:#x} {s:#x}')
        return 0
    try:
        return gen.run(prof, a.exefs, a.out, jobs=a.jobs, limit=a.limit, chunk_fns=a.chunk_fns,
                       chunk_bytes=a.chunk_bytes, big_fn=a.big_fn,
                       modules=a.modules.split(',') if a.modules else None, mods_dir=a.mods, image_path=a.image,
                       manifest_options=not a.no_manifest_options,
                       no_hot_list=a.no_hot_list, no_played_list=a.no_played_list)
    except (ValueError, OSError) as error:
        g.error(str(error))


def check(prof, exefs):
    """Parses the profile's patch table (with the module bases of exefs, or the layout's nominal ones when there is no
    ExeFS: then only the syntax and the set references are checked), then with exefs the build ids and each module's
    patched words. Prints a summary; returns 0, or exits with the first error."""
    from . import patches
    from . import function_list
    from .gen import ExeFS, Module
    print(f'profile {prof.name}: patches {prof.patches or "(none)"}, modules {", ".join(prof.modules) or "(all)"}, '
          f'{len(prof.build_ids)} build ids')
    for label, path in (('hot', prof.hot_functions), ('played', prof.played_functions)):
        if path is not None:
            entries = function_list.load(path)
            print(f'  {label} functions: {sum(map(len, entries.values()))} entries')
    coverage = (function_list.load_coverage(prof.outline_coverage, prof.options.outline_min_calls)
                if prof.outline_coverage is not None else None)
    if coverage is not None:
        entries = coverage.entries
        print(f'  MIRROR coverage: {sum(map(len, entries.values()))} entries kept inline across {len(entries)} modules')
    if exefs is None:
        names = prof.modules or ['main', 'subsdk0', 'sdk']
        mods = [(n, prof.window.base + prof.window.module_offset + i * 0x2000_0000, 0x1000_0000)
                for i, n in enumerate(names)]
    else:
        fs = ExeFS(exefs)
        prof.check_build_ids(fs)
        if coverage is not None:
            coverage.check_build_ids(fs)
        mods = layout(exefs, prof.window)
    try:
        table = patches.load(prof.patches, mods) if prof.patches else patches.Table()
        n_sites = sum(len(v) for v in table.sites.values())
        n_spans = sum(len(v) for v in table.spans.values())
        n_guards = sum(len(v) for v in table.guards.values())
        n_spins = sum(len(v) for v in table.spins.values())
        print(f'  table: {len(table.sets)} sets, {n_sites} sites, {n_spans} spans, {n_guards} guards, '
              f'{n_spins} spin back-edges, {len(table.matches)} match rows, '
              f'{sum(map(len, table.hook_rows.values()))} hooks')
        if exefs is not None:
            fs = ExeFS(exefs)
            for name, base, _ in mods:
                if not any(name in d for d in (table.sites, table.spans, table.guards, table.spins, table.hook_rows)) and \
                        not any(m[1] == name for m in table.matches):
                    continue
                mod = Module(name, fs.spec(name), base, 'c', (), prof.options)
                if name in table.hook_rows or any(m[1] == name for m in table.matches):
                    starts, _ = gen.discover(mod, prof.options)
                    patches.resolve_hooks(table, mod, name, mod.lo + starts * 4)
                    for spec, n in patches.resolve_matches(table, mod, name, mod.lo + starts * 4):
                        print(f'  {name}: match {spec}: ' + (f'{n} sites' if n is not None else 'does not apply'))
                patches.check(table, mod, name)
                print(f'  {name}: every patched word matches')
    except patches.PatchError as e:
        raise SystemExit(f'check: {e}')
    print('check: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
