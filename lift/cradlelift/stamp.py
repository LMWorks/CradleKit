# SPDX-License-Identifier: GPL-3.0-or-later
"""Inputs that identify a completed lift, shared by the generator and game builds."""
import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from .exefs import ExeFS
from .layout import EDEN_ORDER, ORDER

STAMP = 'lift-stamp.json'
LIFT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Generation:
    limit: int = 0
    chunk_fns: int = 3000
    chunk_bytes: int = 3000000
    big_fn: int = 300000
    manifest_options: bool = True
    no_hot_list: bool = False
    no_played_list: bool = False


def file_hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs(profile, fs, settings=Generation(), *, modules=None, mods_dir=None, image_path=None):
    """Describe the effective lift inputs without machine-specific paths or worker counts."""
    sources = [*LIFT.joinpath('cradlelift').glob('*.py'), *LIFT.joinpath('engines').glob('*.toml'),
               LIFT.parent / 'include' / 'platform.h']
    source_hashes = {p.relative_to(LIFT.parent).as_posix(): file_hash(p) for p in sources}
    names = [n for n in (EDEN_ORDER if profile.window.packing == 'eden' else ORDER) if fs.has(n)]
    wanted = modules or profile.modules or [n for n in names if n != 'rtld']
    # Loose and packaged copies of the same ExeFS produce the same stamp.
    exefs = {n: hashlib.sha256(fs.read(n)).hexdigest() if fs.packed else file_hash(fs.src / n) for n in names}
    paths = {'profile': profile.source, 'patches': profile.patches,
             'hot_functions': None if settings.no_hot_list else profile.hot_functions,
             'played_functions': None if settings.no_played_list else profile.played_functions,
             'outline_coverage': None if settings.no_played_list else profile.outline_coverage,
             'image': image_path}
    mod_hashes = {}
    if profile.options.code_mods:
        mod_root = Path(mods_dir) if mods_dir is not None else fs.beside / 'mods'
        mod_hashes = {p.parent.name: file_hash(p) for p in mod_root.glob('*/mod.json') if p.is_file()}
    return {
        'version': 1,
        'marker': profile.options.marker,
        'lifter_sha256': hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest(),
        'files': {name: file_hash(Path(p)) if p is not None else None for name, p in paths.items()},
        'exefs': exefs,
        'mods': mod_hashes,
        'profile_name': profile.name,
        'options': asdict(profile.options),
        'layout': asdict(profile.window),
        'modules': sorted(set(wanted)),
        'generation': asdict(settings),
    }


@contextmanager
def lock_output(out):
    """Keep a lift and a build from using the same output directory at once."""
    lock = Path(out) / '.lift-lock'
    try:
        lock.mkdir()
    except FileExistsError:
        raise ValueError(f'{lock}: lift or build in progress. If it was interrupted, remove the lock '
                         'after confirming both have stopped.') from None
    try:
        yield
    finally:
        lock.rmdir()


def write(out, data):
    path = out / STAMP
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    pending.replace(path)
