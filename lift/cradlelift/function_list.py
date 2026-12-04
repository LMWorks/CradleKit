# SPDX-License-Identifier: GPL-3.0-or-later
"""Module-relative lifted function entries shared by game profiles."""
import re

from .options import OptionError

ENTRY = re.compile(r'([\w.-]+)\+0x([0-9a-fA-F]+)')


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
