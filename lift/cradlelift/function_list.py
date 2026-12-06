# SPDX-License-Identifier: GPL-3.0-or-later
"""Module-relative lifted function entries shared by game profiles."""
import re
from dataclasses import dataclass
from pathlib import Path

from .options import OptionError

ENTRY = re.compile(r'([\w.-]+)\+0x([0-9a-fA-F]+)')
COVERAGE = re.compile(ENTRY.pattern + r'\s+([0-9]{1,20})')
COVERAGE_VERSION = '# CradleKit MIRROR coverage v2'
BUILD_ID = re.compile(r'# build-id ([\w.-]+) ([0-9a-fA-F]{64})')


@dataclass
class Coverage:
    path: Path
    entries: dict
    build_ids: dict

    def check_build_ids(self, fs):
        for module, expected in self.build_ids.items():
            if not fs.has(module):
                raise OptionError(f'{self.path}: coverage module {module} is absent from {fs}')
            raw = fs.read(module)
            if raw[:4] != b'NSO0' or len(raw) < 0x60:
                raise OptionError(f'{self.path}: {module} in {fs} has no NSO build ID')
            actual = raw[0x40:0x60].hex()
            if actual != expected:
                raise OptionError(f'{self.path}: coverage build ID for {module} is {expected}, ExeFS has {actual}')


def load(path):
    entries = {}
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = line.partition('#')[0].strip()
        if not line:
            continue
        match = ENTRY.fullmatch(line)
        if not match:
            raise OptionError(f'{path}:{number}: expected module+0xoffset')
        module, offset = match.groups()
        entries.setdefault(module, set()).add(int(offset, 16))
    return entries


def load_coverage(path, minimum):
    """Selected offsets by module. A module can have observations below the threshold only."""
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    if not lines or lines[0].strip() != COVERAGE_VERSION:
        raise OptionError(f'{path}: expected a MIRROR coverage v2 header with guest build IDs; recapture the coverage')
    entries, build_ids, seen = {}, {}, set()
    for number, line in enumerate(lines[1:], 2):
        line = line.strip()
        if line.startswith('# build-id'):
            binding = BUILD_ID.fullmatch(line)
            if not binding or binding[1] in build_ids:
                raise OptionError(f'{path}:{number}: expected a unique module and its 64-digit NSO build ID')
            build_ids[binding[1]] = binding[2].lower()
            continue
        line = line.partition('#')[0].strip()
        if not line:
            continue
        match = COVERAGE.fullmatch(line)
        if not match or not 1 <= int(match[3]) < 1 << 64:
            raise OptionError(f'{path}:{number}: expected module+0xoffset and a positive 64-bit call count')
        module, offset, calls = match.groups()
        offset = int(offset, 16)
        key = (module, offset)
        if key in seen:
            raise OptionError(f'{path}:{number}: duplicate coverage entry {module}+{offset:#x}')
        seen.add(key)
        selected = entries.setdefault(module, set())
        if int(calls) >= minimum:
            selected.add(offset)
    if not build_ids:
        raise OptionError(f'{path}: no NSO build IDs in the coverage header')
    missing = entries.keys() - build_ids.keys()
    if missing:
        raise OptionError(f'{path}: missing NSO build IDs for {", ".join(sorted(missing))}')
    return Coverage(path, entries, build_ids)
