# SPDX-License-Identifier: GPL-3.0-or-later
"""Engine rules: code fixes found by the engine's code itself, not by one build's offsets (CradleKit
hos/engines/README.md, "Code rewrites in the lifter"). A patch table's `match` row (cradlelift/patches.py) names a rule; when the lift has the
module and its function starts (gen.py discovery), the rule's functions are located and its cuts become ordinary
`site` rows of the row's set, so the generator, `check` and patches.h treat them like any other site.

Rule files are lift/engines/<engine>.toml:

    engine = "Unity 2018"
    [rules.<name>]
    description = "..."                 # what the fix is and why (free text)
    versions = ["2018.3.", "2018.4."]  # optional: the module must contain one of these byte strings (the engine's
                                        # version string), else the rule does not apply there
    checked = ["Raging Loop 1.0.0 (Unity 2018.3.10f1)"]   # where the rule was seen to match (free text)
    [[rules.<name>.functions]]
    role = "reader going to sleep"      # free text
    size = 528                          # bytes the fingerprint covers, from the function's start
    fingerprints = ["<sha256>", ...]    # one per known build of the function (fingerprint() below)
    symbol = "..."                      # optional instead of size+fingerprints: an exported function of that name
    cuts = [{ offset = 0x120, original = "b9400108", replacement = "88dffd08", why = "..." }]

A function is located at a function start of the lifter's discovery whose `size` bytes hash to one of its
fingerprints (or at its symbol); every function of a rule must be found exactly once, at distinct starts, with every
cut's original word in place, or the rule does not apply at all: never in part. A rule that applies nowhere is not an
error (most games ship another engine), but the match row's `require` flag makes it one (patches.py).

The fingerprint is the SHA-256 of the function's `size // 4` words, little-endian, with the bits that change between
builds of the same code masked out: the immediate of a direct branch (B, BL, B.cond, CBZ/CBNZ, TBZ/TBNZ) whose target
lies outside [start, start + size), of an ADRP always and of an ADR or a literal load outside the span, and the 12-bit
low part of an ADRP address (the ADD or the unsigned-offset load/store through the ADRP's register in the next eight
instructions, before the register is written again). The idea is nxnative's dm/tools/nso_match.py (MIT, Copyright (c)
2026 seedds); the code and the hash are this lifter's own (nxnative also hashes each callee's body), so its fingerprints
are not interchangeable with nxnative's.
"""
import hashlib
import struct
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ENGINES = Path(__file__).resolve().parents[1] / 'engines'


class RuleError(ValueError):
    pass


@dataclass
class Cut:
    offset: int
    original: int
    replacement: list
    why: str = ''


@dataclass
class Function:
    role: str
    size: int = 0
    fingerprints: list = field(default_factory=list)
    symbol: str = ''
    cuts: list = field(default_factory=list)


@dataclass
class Rule:
    engine: str
    name: str
    description: str = ''
    versions: list = field(default_factory=list)
    checked: list = field(default_factory=list)
    functions: list = field(default_factory=list)


def _word(s, where):
    try:
        v = int(s, 16)
    except (TypeError, ValueError):
        raise RuleError(f'{where}: {s!r} is not a hex instruction word')
    if not 0 <= v < 1 << 32 or len(s) != 8:
        raise RuleError(f'{where}: {s!r} is not 8 hex digits')
    return v


def load(spec, root=None, *, entry=False):
    """The Rule named by spec "<engine file stem>:<rule name>" (e.g. unity2018:threaded_stream_buffer), from root
    (default: ENGINES, lift/engines)."""
    root = ENGINES if root is None else root
    stem, _, name = spec.partition(':')
    if not stem or not name or '/' in stem or '\\' in stem:
        raise RuleError(f'rule {spec!r}: <engine>:<rule>, the engine a file of {root}')
    path = Path(root) / f'{stem}.toml'
    if not path.is_file():
        raise RuleError(f'rule {spec!r}: no {path}')
    with open(path, 'rb') as f:
        d = tomllib.load(f)
    r = d.get('rules', {}).get(name)
    if r is None:
        raise RuleError(f'rule {spec!r}: {path} has no [rules.{name}]')
    where = f'{path} [rules.{name}]'
    unknown = set(r) - {'description', 'versions', 'checked', 'functions'}
    if unknown:
        raise RuleError(f'{where}: unknown key(s) {", ".join(sorted(unknown))}')
    rule = Rule(d.get('engine', stem), name, r.get('description', ''), list(r.get('versions', [])),
                list(r.get('checked', [])))
    if not r.get('functions'):
        raise RuleError(f'{where}: no functions')
    for k, fn in enumerate(r['functions']):
        w = f'{where} function {k + 1}'
        unknown = set(fn) - {'role', 'size', 'fingerprints', 'symbol', 'cuts'}
        if unknown:
            raise RuleError(f'{w}: unknown key(s) {", ".join(sorted(unknown))}')
        f = Function(fn.get('role', ''), fn.get('size', 0), list(fn.get('fingerprints', [])), fn.get('symbol', ''))
        if not f.symbol:
            if not isinstance(f.size, int) or f.size <= 0 or f.size % 4:
                raise RuleError(f'{w}: size {f.size!r} is not a positive multiple of 4')
            if not f.fingerprints or any(len(h) != 64 or set(h) - set('0123456789abcdef') for h in f.fingerprints):
                raise RuleError(f'{w}: fingerprints must be SHA-256 hex digests')
        if not entry and not fn.get('cuts'):
            raise RuleError(f'{w}: no cuts')
        for c in fn.get('cuts', []):
            if set(c) - {'offset', 'original', 'replacement', 'why'} or 'offset' not in c:
                raise RuleError(f'{w}: a cut is {{offset, original, replacement, why}}: {c}')
            off = c['offset']
            if not isinstance(off, int) or off < 0 or off % 4 or (f.size and off >= f.size):
                raise RuleError(f'{w}: cut offset {off!r} outside the function')
            repl = c['replacement'] if isinstance(c['replacement'], list) else [c['replacement']]
            f.cuts.append(Cut(off, _word(c['original'], w), [_word(x, w) for x in repl], c.get('why', '')))
        rule.functions.append(f)
    if entry and len(rule.functions) != 1:
        raise RuleError(f'{where}: an entry hook rule must describe exactly one function')
    return rule


def _s(v, n):
    return v - (1 << n) if v & (1 << (n - 1)) else v


def fingerprint(words, start=0):
    """SHA-256 of the instruction words of a function at byte address start (module-relative or absolute: only the
    differences matter), with build-dependent immediates masked (the module docstring)."""
    w = [int(x) for x in words]
    n = len(w)
    end = start + 4 * n
    out = list(w)
    for i, x in enumerate(w):
        pc = start + 4 * i
        t = None
        if x & 0x7C000000 == 0x14000000:                                       # B, BL
            t, m = pc + 4 * _s(x & 0x3FFFFFF, 26), 0x03FFFFFF
        elif x & 0xFF000010 == 0x54000000 or x & 0x7E000000 == 0x34000000:    # B.cond, CBZ/CBNZ
            t, m = pc + 4 * _s((x >> 5) & 0x7FFFF, 19), 0x00FFFFE0
        elif x & 0x7E000000 == 0x36000000:                                     # TBZ/TBNZ
            t, m = pc + 4 * _s((x >> 5) & 0x3FFF, 14), 0x0007FFE0
        elif x & 0x3B000000 == 0x18000000:                                     # literal load
            t, m = pc + 4 * _s((x >> 5) & 0x7FFFF, 19), 0x00FFFFE0
        elif x & 0x9F000000 == 0x10000000:                                     # ADR
            t, m = pc + _s(((x >> 29) & 3) | ((x >> 5) & 0x7FFFF) << 2, 21), 0x60FFFFE0
        if t is not None:
            if not start <= t < end:
                out[i] &= ~m
            continue
        if x & 0x9F000000 != 0x90000000:                                       # ADRP: its page, and its low part
            continue
        out[i] &= 0x9F00001F
        rd = x & 31
        for j in range(i + 1, min(i + 9, n)):
            u = w[j]
            add = u & 0xFF800000 in (0x91000000, 0x11000000)                   # ADD (immediate)
            ldst = u & 0x3B000000 == 0x39000000                                # load/store, unsigned offset
            if (add or ldst) and (u >> 5) & 31 == rd:
                out[j] &= ~0x003FFC00
                break
            if u & 31 == rd and not (ldst and not (u >> 22) & 1):              # written (a store's Rt is read)
                break
    return hashlib.sha256(struct.pack(f'<{n}I', *out)).hexdigest()


def resolve(rule, mod, starts, *, entry=False):
    """[(module offset, original word, [replacement words], why)] of the rule in mod (cradlelift/module.py) whose
    function starts are starts (absolute addresses), or None when the rule does not apply there; RuleError when it
    applies only in part (a function found but not all of them, or one found twice). With entry=True, return the
    unique absolute entry of a single-function rule. Its fingerprint must cover the entire discovered function."""
    if rule.versions and not any(v.encode() in mod.image for v in rule.versions):
        return None
    words = mod.words
    starts = np.asarray(sorted(starts), dtype=np.int64)
    idx = (starts - mod.lo) >> 2
    syms = {name: mod.base + value for name, info, shndx, value, _ in mod.nso.syms if shndx and (info & 0xF) == 2}
    found, misses = [], []
    for k, fn in enumerate(rule.functions):
        label = f'function {k + 1} ({fn.role or fn.size})'
        if fn.symbol:
            cand = [syms[fn.symbol]] if fn.symbol in syms else []
        else:
            nw = fn.size // 4
            ok = idx + nw <= len(words)
            if entry:
                ok &= np.diff(idx, append=len(words)) == nw
            for c in fn.cuts:   # every cut's original word in place: a cheap filter before the hashes
                j = np.minimum(idx + c.offset // 4, len(words) - 1)
                ok &= words[j] == c.original
            cand = [int(s) for s, i in zip(starts[ok], idx[ok])
                    if fingerprint(words[i:i + nw], int(s)) in fn.fingerprints]
        for a in cand:
            for c in fn.cuts:
                if not mod.in_text(a + c.offset) or mod.word(a + c.offset) != c.original:
                    raise RuleError(f'{rule.engine} {rule.name}: {label} at {a - mod.base:#x}: the word at '
                                    f'+{c.offset:#x} is not {c.original:08x}')
        if entry and len(cand) > 1:
            raise RuleError(f'{rule.engine} {rule.name}: {len(cand)} matching hook entries')
        if len(cand) != 1:
            misses.append(f'{label}: {len(cand)} matching functions (need exactly one)')
            continue
        if cand[0] in [a for a, _ in found]:
            misses.append(f'{label}: matched the function another one did')
            continue
        found.append((cand[0], fn))
    if misses and not found:
        return None
    if misses:
        raise RuleError(f'{rule.engine} {rule.name} applies only in part in {mod.name}: ' + '; '.join(misses))
    if entry:
        return found[0][0]
    return [(a + c.offset - mod.base, c.original, c.replacement, f'{fn.role}: {c.why}'.strip(': '))
            for a, fn in found for c in fn.cuts]


def describe(mod, starts, offsets):
    """TOML [[rules.X.functions]] blocks for the functions holding the module offsets (an authoring aid: the cuts'
    replacements are left for the author to fill in)."""
    starts = sorted(int(s) for s in starts)
    import bisect
    out, by = [], {}
    for off in offsets:
        a = mod.base + off
        i = bisect.bisect_right(starts, a) - 1
        if i < 0:
            raise RuleError(f'{off:#x}: before every function')
        s = starts[i]
        e = starts[i + 1] if i + 1 < len(starts) else mod.hi
        by.setdefault((s, e), []).append(a)
    for (s, e), sites in sorted(by.items()):
        w = mod.words[(s - mod.lo) >> 2:(e - mod.lo) >> 2]
        out.append(f'[[rules.RULE.functions]]   # {mod.name}+{s - mod.base:#x}\nrole = ""\nsize = {e - s}\n'
                   f'fingerprints = ["{fingerprint(w, s)}"]\ncuts = [\n' +
                   ''.join(f'    {{ offset = {a - s:#x}, original = "{mod.word(a):08x}", replacement = "", '
                           f'why = "" }},\n' for a in sites) + ']\n')
    return '\n'.join(out)
