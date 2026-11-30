#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks that build/<target>/libcradlekit.a defines every function include/platform.h declares for that target.

  python3 tools/check_impl.py --target {darwin,linux,win32,ps5}

The header is preprocessed with the target's compiler, so declarations under another OS's #ifdef are not asked for.
A name counts as declared when the preprocessed header calls or declares it and never defines it `static`; variables
are not checked. Run tools/build.py for the target first.
"""
import argparse
import re
import subprocess
import sys

import build


def declared(target):
    t = build.TARGETS[target]
    header = build.ROOT / 'include' / 'platform.h'
    cmd = t['cc'] + t['flags'] + ['-std=gnu17', '-E', '-x', 'c', '-I', str(header.parent), '-']
    text = subprocess.run(cmd, input='#include "platform.h"\n', stdout=subprocess.PIPE, text=True, check=True).stdout
    # Only platform.h's own lines: the preprocessor's line markers say which file the following lines come from
    own, keep = [], False
    for line in text.splitlines():
        if line.startswith('#'):
            keep = 'platform.h' in line
        elif keep:
            own.append(line)
    text = '\n'.join(own)
    names = set(re.findall(r'\b(plat_[a-z0-9_]+)\s*\(', text))
    statics = set(re.findall(r'\bstatic\b[^;{()]*?\b(plat_[a-z0-9_]+)\s*\(', text))
    # A hook setter's parameter may be a function pointer named like a function; only real declarators remain
    pointers = set(re.findall(r'\(\s*\*\s*(plat_[a-z0-9_]+)\s*\)', text))
    return names - statics - pointers


def defined(target):
    lib = build.ROOT / 'build' / target / 'libcradlekit.a'
    nm = str(build.LLVM_BIN / 'llvm-nm')
    out = subprocess.run([nm, '--defined-only', '-g', str(lib)], stdout=subprocess.PIPE, text=True, check=True).stdout
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3:
            names.add(parts[2][1:] if target == 'darwin' and parts[2].startswith('_') else parts[2])
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True, choices=sorted(build.TARGETS))
    args = ap.parse_args()
    want, have = declared(args.target), defined(args.target)
    missing = sorted(want - have)
    for name in missing:
        print(name)
    print(f'check_impl: {args.target}: {len(want)} declared, {len(missing)} missing')
    sys.exit(1 if missing else 0)


if __name__ == '__main__':
    main()
