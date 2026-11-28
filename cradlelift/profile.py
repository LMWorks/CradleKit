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

    [options]                            # cradlelift/options.py; optional (default: the defaults)
    stlr = "seq_cst"

Profiles hold game knowledge (addresses, instruction words, build ids), so they live under profiles/, which git
ignores.
"""
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .layout import CURRENT, Window
from .nso import Nso
from .options import Options, OptionError

KEYS = {'name', 'patches', 'modules', 'build_ids', 'layout', 'options'}
LAYOUT_KEYS = {'base', 'module_offset', 'align', 'limit'}


@dataclass
class Profile:
    name: str = 'default'
    patches: Path | None = None
    modules: list = field(default_factory=list)
    build_ids: dict = field(default_factory=dict)
    window: Window = CURRENT
    options: Options = field(default_factory=Options)

    def check_build_ids(self, fs):
        """Stop when a module named in [build_ids] is missing from the ExeFS or is another build."""
        for name, want in self.build_ids.items():
            if not fs.has(name):
                raise SystemExit(f'profile {self.name}: {fs} has no {name}')
            have = Nso(fs.spec(name)).build_id
            if not have.startswith(want.lower()):
                raise SystemExit(f'profile {self.name}: {name} has build id {have[:16]}, the profile is for '
                                 f'{want[:16]}')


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
    p = Profile(name=d.get('name', path.stem),
                patches=(path.parent / d['patches']) if d.get('patches') else None,
                modules=list(d.get('modules', [])),
                build_ids=dict(d.get('build_ids', {})),
                window=Window(**lay) if lay else CURRENT,
                options=Options.from_dict(d.get('options', {}), f'{path} [options]'))
    if p.patches is not None and not p.patches.is_file():
        raise OptionError(f'{path}: patch table {p.patches} not found')
    return p
