#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lists the plat_* / PLAT_* / Plat* names the runtimes use that include/platform.h (with the headers it includes)
does not declare or define. Reads the runtimes only; their own platform/ folders are skipped, since those are the code
this library replaces.

  python3 tools/check_api.py [RUNTIME_DIR ...]

Exit status 1 when any name is missing.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIMES = [Path('/Volumes/Working/Git/nx/dkb-ps5/runtime'), Path('/Volumes/Working/Git/nx/pmocer-latibro/runtime')]
NAME = re.compile(r'\b(plat_[a-z0-9_]+|PLAT_[A-Z0-9_]+|Plat[A-Z][A-Za-z0-9]+)\b')
STATIC_DEF = re.compile(r'\bstatic\b[^;={}()]*?\b(plat_[a-z0-9_]+)\s*\(')
SUFFIXES = {'.c', '.h', '.cpp', '.cc', '.hpp', '.inc', '.m', '.mm'}


def code(text):
    """text with its comments blanked (line breaks kept, so line numbers stay right): a name only mentioned in prose
    ("plat_fs_*") is no use of the interface. Good enough for C without comment markers inside string literals."""
    text = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group(0).count('\n'), text, flags=re.S)
    return re.sub(r'//[^\n]*', '', text)


def header_names():
    """Every name the public headers spell outside comments."""
    names = set()
    for h in (ROOT / 'include').glob('*.h'):
        names |= set(NAME.findall(code(h.read_text(encoding='utf-8', errors='replace'))))
    return names


def main():
    roots = [Path(a) for a in sys.argv[1:]] or RUNTIMES
    known = header_names()
    missing = {}   # name -> [file:line, ...]
    local = set()  # static helpers of the runtimes named plat_*, skipped
    files = 0
    for root in roots:
        if not root.is_dir():
            sys.exit(f'check_api: no {root}')
        for f in sorted(root.rglob('*')):
            if f.suffix not in SUFFIXES or not f.is_file() or 'platform' in f.relative_to(root).parts[:-1]:
                continue
            files += 1
            text = code(f.read_text(encoding='utf-8', errors='replace'))
            # A runtime's own static helper that happens to start with plat_ is not the library's.
            own = set(STATIC_DEF.findall(text))
            for n, line in enumerate(text.splitlines(), 1):
                for name in NAME.findall(line):
                    if name in own:
                        local.add(name)
                    elif name not in known:
                        missing.setdefault(name, []).append(f'{f}:{n}')
    for name in sorted(missing):
        where = missing[name]
        print(f'{name}: {len(where)} use(s), first {where[0]}')
    if local:
        print(f'skipped, static functions of the runtimes themselves: {", ".join(sorted(local))}')
    print(f'check_api: {files} files in {len(roots)} runtime(s), {len(known)} names in include/, {len(missing)} missing')
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
