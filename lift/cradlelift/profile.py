# SPDX-License-Identifier: GPL-3.0-or-later
"""A game's profile: everything the lifter knows about one game build, kept out of the code (README.md, "Profiles").

A profile is a TOML file:

    name = "orbitals-v1"                  # free text, written into each manifest.json
    patches = "orbitals-v1.patches"      # the patch table (cradlelift/patches.py), relative to this file; optional
    modules = ["main", "subsdk0", "sdk"] # what to lift; optional (default: every module the ExeFS has)

    [build_ids]                          # optional: hex prefix of each module's NSO build id; the lift refuses others
    main = "0123456789abcdef"

    [layout]                             # cradlelift/layout.py Window; optional (default: the current layout)
    base = 0
    module_offset = 0x70_0000_0000
    align = 0x20_0000
    limit = 0x80_0000_0000
    packing = "aligned"                  # or "eden": rtld first, modules back to back by page (Eden-hosted build)
    rtld_args = 0                        # "eden": rtld's argument block (0x9000 when the emulator passes arguments)

    [options]                            # cradlelift/options.py; optional (default: the defaults)
    stlr = "seq_cst"

Profiles hold game knowledge (addresses, instruction words, build ids), so they live under profiles/, which git
ignores.
"""
import ast
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .layout import CURRENT, Window
from .nso import Nso
from .options import Options, OptionError

KEYS = {'name', 'patches', 'modules', 'build_ids', 'layout', 'options', 'hot_functions', 'played_functions',
        'outline_coverage'}
LAYOUT_KEYS = {'base', 'module_offset', 'align', 'limit', 'packing', 'rtld_args'}


@dataclass
class Profile:
    name: str = 'default'
    patches: Path | None = None
    modules: list = field(default_factory=list)
    build_ids: dict = field(default_factory=dict)
    window: Window = CURRENT
    options: Options = field(default_factory=Options)
    hot_functions: Path | None = None
    played_functions: Path | None = None
    outline_coverage: Path | None = None
    source: Path | None = None

    def check_build_ids(self, fs):
        """Stop when a module named in [build_ids] is missing from the ExeFS or is another build."""
        for name, want in self.build_ids.items():
            if not fs.has(name):
                raise SystemExit(f'profile {self.name}: {fs} has no {name}')
            have = Nso(fs.spec(name)).build_id
            if not have.startswith(want.lower()):
                raise SystemExit(f'profile {self.name}: {name} has build id {have[:16]}, the profile is for '
                                 f'{want[:16]}')


def _str_assignment(src, sym):
    """The value of the top-level `sym = <string literals joined by +>` in the Python file src (parsed, never run),
    or None. The marker is written split in two there so the file does not carry it."""
    def value(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            a, b = value(n.left), value(n.right)
            return a + b if a is not None and b is not None else None
        return None
    for n in ast.parse(Path(src).read_text()).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == sym for t in n.targets):
            return value(n.value)
    return None


def load(path):
    path = Path(path)
    with open(path, 'rb') as f:
        d = tomllib.load(f)
    unknown = set(d) - KEYS
    if unknown:
        raise OptionError(f'{path}: unknown key(s) {", ".join(sorted(unknown))}')
    lay = d.get('layout', {})
    if set(lay) - LAYOUT_KEYS:
        raise OptionError(f'{path}: unknown [layout] key(s) {", ".join(sorted(set(lay) - LAYOUT_KEYS))}')
    opts = dict(d.get('options', {}))
    # A game whose repository refuses files carrying its generated-code marker cannot write the marker into its
    # profile: `marker = "@<file>:<NAME>"` reads it from the assignment NAME = "..." in <file> (relative to the
    # profile), e.g. DKB's tools/check_content.py GENERATED_MARKER.
    m = opts.get('marker')
    if isinstance(m, str) and m.startswith('@'):
        ref, _, sym = m[1:].rpartition(':')
        src = path.parent / ref
        val = _str_assignment(src, sym) if ref and src.is_file() else None
        if not val:
            raise OptionError(f'{path}: marker {m}: no {sym} = "..." in {src}')
        opts['marker'] = val
    p = Profile(name=d.get('name', path.stem), source=path,
                patches=(path.parent / d['patches']) if d.get('patches') else None,
                modules=list(d.get('modules', [])),
                build_ids=dict(d.get('build_ids', {})),
                window=Window(**lay) if lay else CURRENT,
                options=Options.from_dict(opts, f'{path} [options]'),
                hot_functions=(path.parent / d['hot_functions']) if 'hot_functions' in d else None,
                played_functions=(path.parent / d['played_functions']) if 'played_functions' in d else None,
                outline_coverage=(path.parent / d['outline_coverage']) if 'outline_coverage' in d else None)
    if p.patches is not None and not p.patches.is_file():
        raise OptionError(f'{path}: patch table {p.patches} not found')
    if p.outline_coverage is not None and not p.outline_coverage.is_file():
        raise OptionError(f'{path}: outline_coverage file {p.outline_coverage} not found')
    return p
