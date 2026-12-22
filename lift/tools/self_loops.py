# SPDX-License-Identifier: GPL-3.0-or-later
# From Orbitals tools/cpu/self_loops.py @ c7036a4; arm64 and the baseline check added here.
"""Count the branches to themselves in a linked game against the guest's own self-loops in the generated C, per function.

Why: a host branch to itself hangs the thread that reaches it. Most come straight from guest code that loops on
itself (`b .` after a call that never returns, or on a path that must not happen); the ones a function has beyond its
guest loops are clang's (a spin wait whose load it hoisted, undefined behaviour) and need a look.

Host branches counted: x86-64 `jmp`/`jcc`, arm64 `b`, `b.cond`, `cbz`/`cbnz`, `tbz`/`tbnz`, each to its own address.

Usage:
  python3 tools/self_loops.py --bin <game executable> --gen <gen --out folder>
      prints both totals and every function with more host self-branches than guest self-loops
  ... --baseline <file>          exits 1 when a function has more extra self-branches than the file allows
  ... --baseline <file> --write  records the current extras as the allowed ones (review them first)
The baseline holds one `function count` per line; `#` starts a comment. Takes about two minutes on a game (objdump).
"""

import argparse
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

FUNC = re.compile(r"^[0-9a-f]+ <(.+)>:$")
# address, mnemonic, operands; the target is the operands' last address, with or without 0x and a <symbol> after it
INSN = re.compile(r"^\s*([0-9a-f]+):\s+([a-z][a-z0-9.]*)\s+(.*)$")
TARGET = re.compile(r"(?:0x)?([0-9a-f]+)(?:\s+<[^>]*>)?\s*$")
BRANCH = re.compile(r"^(?:jmp|j[a-z]{1,3}|b|b\.[a-z]{2}|cbn?z|tbn?z)$")
# A function's definition under either convention (options.abi); its body may be in the static fb_ after it
C_FUNC = re.compile(r"^(?:void (f_[0-9a-f]+)\(Cpu \*c\)|RT_PIN_FN\((f_[0-9a-f]+)\)) \{")
C_LABEL = re.compile(r"^L_([0-9a-f]+):;")


def host_name(sym: str) -> str:
    """The generated function a host symbol belongs to: no Mach-O underscore, no clang suffix (.cold, +0x10), and
    f_ for its fb_ and fbc_ parts."""
    return re.sub(r"^fbc?_(?=[0-9a-f]+$)", "f_", re.sub(r"[+.].*", "", sym).lstrip("_"))


def host_counts(binary: Path) -> Counter:
    out, fn = Counter(), None
    # (llvm-objdump first: a GNU objdump on PATH, as MinGW's on Windows, has no arm64; macOS's objdump is LLVM's)
    tool = shutil.which("llvm-objdump") or "objdump"
    dis = subprocess.Popen([tool, "-d", "--no-show-raw-insn", str(binary)], stdout=subprocess.PIPE, text=True)
    for line in dis.stdout:
        if m := FUNC.match(line):
            fn = host_name(m.group(1))
        elif (m := INSN.match(line)) and BRANCH.match(m.group(2)):
            t = TARGET.search(m.group(3))
            if t and int(t.group(1), 16) == int(m.group(1), 16):
                out[fn] += 1
    if dis.wait():
        sys.exit(f"objdump failed on {binary}")
    return out


def guest_counts(gen: Path) -> Counter:
    """A label followed by an unconditional goto to itself: the lifted `b .`, or a body-less loop of the guest."""
    out, fn = Counter(), None
    for src in sorted(gen.glob("*/*.c")):
        prev = None
        for line in src.read_text().splitlines():
            if m := C_FUNC.match(line):
                fn = m.group(1) or m.group(2)
            if prev and "if (" not in line and re.search(rf"goto L_{prev};\s*$", line):
                out[fn] += 1
            m = C_LABEL.match(line)
            prev = m.group(1) if m else None
    return out


def extras(host: Counter, guest: Counter) -> dict:
    return {f: host[f] - guest[f] for f in host if host[f] > guest[f]}


def read_baseline(path: Path) -> dict:
    allowed = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].split()
        if line:
            allowed[line[0]] = int(line[1])
    return allowed


def over(extra: dict, allowed: dict) -> dict:
    return {f: n for f, n in extra.items() if n > allowed.get(f, 0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin", type=Path, required=True, help="the linked game executable")
    ap.add_argument("--gen", type=Path, required=True, help="the gen --out folder")
    ap.add_argument("--baseline", type=Path, help="extras allowed per function; exit 1 beyond them")
    ap.add_argument("--write", action="store_true", help="write the current extras to --baseline")
    args = ap.parse_args()
    host, guest = host_counts(args.bin), guest_counts(args.gen)
    extra = extras(host, guest)
    print(f"host branches to themselves {sum(host.values())}, guest self-loops in the C {sum(guest.values())}")
    print(f"functions with more host self-branches than guest self-loops: {len(extra)} ({sum(extra.values())} branches)")
    for f, n in sorted(extra.items()):
        print(f"  {f} +{n}")
    if not args.baseline:
        return
    if args.write:
        args.baseline.write_text(f"# extra host self-branches allowed per function ({args.bin.name})\n"
                                 + "".join(f"{f} {n}\n" for f, n in sorted(extra.items())))
        print(f"wrote {args.baseline}")
        return
    bad = over(extra, read_baseline(args.baseline))
    for f, n in sorted(bad.items()):
        print(f"NEW  {f} +{n}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
