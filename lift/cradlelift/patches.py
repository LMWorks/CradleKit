# SPDX-License-Identifier: GPL-3.0-or-later
# Merged from DKB Recomp recomp/patches.py @ 465a0f1 (`guard` rows) and Orbitals recomp/patches.py @ c7036a4 (`span`
# rows, code mods), both descending from TotK Recomp's.
"""Code patch table for the generator: guest instructions replaced in the lifted C, switchable at run time.

Lifted code cannot be byte-patched when the game runs, so a patch is applied when the C is generated. A patch file
(the profile's `patches`) has these kinds of lines; `#` starts a comment, fields are separated by whitespace:

  set  <name> <env> <default>               a patch set: a run-time switch <env>=0/1, <default> when it is unset
  site <set> <module> <address> <original> <replacement> [<replacement> ...]

  span <set> <module> <address> <word> [<word> ...]
                                            the original words from <address> on, skipped whole when the set is on

  hook <set> <module> <offset | engine:rule | import:name> <host name>
                                            a direct RT_ENTRY_HOOK(name) at a discovered entry (lift/rt/entry_hook.h).
                                            An engine rule selects one function. An import selects its module's PLT stubs.

  spin <module> <head> <back-edge> [<back-edge> ...]

  match <set> <module> <engine>:<rule> [require]
                                            the sites of an engine rule (cradlelift/engines.py, lift/engines/<engine>.toml),
                                            found by function fingerprint when the module is lifted, become `site` rows
                                            of <set>; `require` stops the lift when the rule does not apply

  guard <set> <module> <address> <target> <kind> x<n> <original> [st32 x<b> <offset> <value>]
                                            before the instruction at <address> (whose word <original> is checked),
                                            when the set is on and the runtime's check rt_guard_<kind>(x<n>) fails,
                                            go to <target> in the same function, after storing the 32-bit <value>
                                            at x<b> + <offset> (signed hex) when the st32 action is given;
                                            kind `load` guards an `ldr x<t>, [x<n>, x<m>{, lsl #3}]` at <address>
                                            and checks the 8 bytes it reads, rt_guard_load(x<n> + (x<m> << shift))
                                            use `-` as the set for an unconditional check; kind `positive32`
                                            checks the signed low 32 bits inline

<address> is a module offset (hex), <original> the instruction word the module has there (checked; a mismatch stops
the generator), each <replacement> an instruction word (hex) or `@page:x<n>`, which is `adrp x<n>, <patch page>`
encoded for the site's address. The patch page is the first 4 KiB page after main's image (layout.py leaves the rest
of the module slot free); the runtime commits it and owns its contents. Which words of the page a game uses is the
game's business: its patch table's comments say (DKB's lists every slot of its frame-rate, resolution, wide-screen and
camera patches).

The replacement words are lifted at the site's address in place of the original instruction, and the generated C reads
`if (rt_patch_on[<set>]) { replacement } else { original }`: one byte load and a branch per executed site. Replacement
words must not branch except a final `bl` (lifted with the site's return address); the original must not be a branch
other than `bl`. So the function's control flow, labels and jump tables are the original's. The generator writes
patches.h (set names, switches, the page address) next to layout.h for the runtime.

A `span` line (Orbitals) skips code a site cannot replace, a mod's branch over a block: its words lift as usual inside
`if (!rt_patch_on[<set>]) { ... }`, so the function's control flow stays the original's and no replacement code is
needed. Entries into the span must be impossible with the switch on (gen.py checks: no branch to its head from outside,
and a branch into its interior only from code that is itself unreachable without the span).

A `guard` line (DKB) adds a check before an instruction and a branch to an instruction of the same function, for game
code that would follow a bad pointer: the check is a runtime function of one register (DKB's runtime/patches.c
rt_guard_<kind>), and the branch is an edge of the function's flow like any other, so the register and flag plans see
it. The guarded instruction must be an unpatched op that writes no flags and does not escape (no rt_svc/rt_brk/rt_udf
call), or an unpatched bl, whose target then must not read flags set before the call (the flag plan sends the call's
state): the guard branches away before it, so its register and flag state at the target is the one of the instruction
before it. The generator refuses a guarded instruction that is not. The optional st32 action writes guest memory on
the failing path only, for game state the target would otherwise read stale (a cached key, say).

A `spin` line names a spin wait found by tools/spin_waits.py: a loop with head <head> that only another thread can end,
and the direct branches back to it (module offsets). Each back-edge (checked: a b, b.cond, cbz / cbnz or tbz / tbnz to
<head>) is lifted as `rt_spin_gate(c, <head>); goto <head>`, which keeps every register and only adds time
(the runtime's kern_spin_gate).

A `match` line (CradleKit hos/engines/README.md) fixes engine code the same way in every game that ships it: the rule
names the engine's functions by size and fingerprint (the instruction words with the build-dependent immediates masked)
and, per function, the cuts (offset in the function, original word, replacement words). gen.py and `check --exefs`
resolve it after discovery (resolve_matches): every function of the rule found exactly once among the module's
function starts, with every original word in place, or none of them (the rule then does not apply: a plain line, as
most games ship another engine; `require` makes that an error); found in part stops the lift. The resolved sites are
listed in patches.h and the manifest.

Code mods (options.code_mods, Orbitals): load_mods merges each <mod>/mod.json "patches" (spans and sites, the same
rows as JSON), load_image the enabled mods' bytes, which the generator lifts in place.
"""
import re
from pathlib import Path

PAGE = 0x1000
# DKB's runtime/patches.c rt_guard_ptr, rt_guard_vcall, rt_guard_edge, rt_guard_load
GUARD_KINDS = ('ptr', 'vcall', 'edge', 'load', 'positive32')
REG = re.compile(r'x([0-9]|[12][0-9]|30)')
# What header_text writes into patches.h as C text
SET_NAME = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*')
ENV_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
MODULE_NAME = re.compile(r'[A-Za-z0-9_]+')


class PatchError(ValueError):
    pass


def _check_set(where, name, env):
    if not isinstance(name, str) or not SET_NAME.fullmatch(name):
        raise PatchError(f'{where}: invalid set name {name!r}')
    if not isinstance(env, str) or not ENV_NAME.fullmatch(env):
        raise PatchError(f'{where}: invalid env switch {env!r}')


def _replacement(where, w):
    """A replacement word of a site: an instruction word, or ('page', register) for @page:x<n>."""
    if isinstance(w, str) and w.startswith('@page:'):
        if not REG.fullmatch(w[6:]):
            raise PatchError(f'{where}: {w!r}: the page register must be x0 to x30')
        return 'page', int(w[7:])
    return int(w, 16)


def adrp(pc, target, rd):
    imm = (target >> 12) - (pc >> 12)
    if not -(1 << 20) <= imm < (1 << 20):
        raise PatchError(f'{pc:#x}: patch page {target:#x} out of ADRP range')
    imm &= 0x1FFFFF
    return 0x90000000 | (imm & 3) << 29 | (imm >> 2) << 5 | rd


class Table:
    """sets: [(name, env, default)]; sites: {module: {offset: (set index, [word | ('page', reg)], original)}};
    spans: {module: {offset: (set index, [words])}} (a span's words are the originals); page."""

    def __init__(self, sets=(), sites=None, page=0, spins=None, spans=None, guards=None):
        self.sets = list(sets)
        self.sites = sites or {}
        self.page = page
        self.spins = spins or {}   # {module: {back-edge offset: head offset}}
        self.spans = spans or {}   # {module: {offset: (set index, [words])}}
        self.guards = guards or {}   # {module: {offset: (set index, target offset, kind, register, original, action)}}
        self.sources = {}          # {(module, offset): mod name or "table"}: who patched the site
        self.image = []            # [(module, offset, bytes)]: enabled code mods' bytes, lifted in place (load_image)
        self.hook_rows = {}        # module -> [(set, selector, host name, where)]
        self.hooks = {}            # module -> {absolute function entry: (set, host name)}
        self.matches = []          # [(set index, module, rule spec, required, where)]: `match` rows (resolve_matches)
        self.resolved = []         # [(rule spec, module, offset, original, [replacement words], why)]

    def guards_for(self, name, base):
        """{absolute address: (set index, absolute target, kind, register, action)}; action is None or
        ('st32', base register, signed offset, value)."""
        return {base + o: (k, base + t, kind, r, act) for o, (k, t, kind, r, _, act) in self.guards.get(name, {}).items()}

    def spins_for(self, name, base):
        """{absolute back-edge address: absolute head address}."""
        return {base + b: base + h for b, h in self.spins.get(name, {}).items()}

    def spans_for(self, name, base):
        """{absolute span start: (set index, absolute span end)}."""
        return {base + off: (k, base + off + 4 * len(words))
                for off, (k, words) in self.spans.get(name, {}).items()}

    def for_module(self, name, base):
        """{absolute address: (set index, [words])} with @page resolved."""
        out = {}
        for off, (k, repl, _) in self.sites.get(name, {}).items():
            a = base + off
            out[a] = (k, [adrp(a, self.page, w[1]) if isinstance(w, tuple) else w for w in repl])
        return out


def load(path, mods):
    """Table from a patch file; mods is layout() output [(name, base, size)]."""
    from . import engines
    sets, index, sites, spins, spans, guards, sources, matches = [], {}, {}, {}, {}, {}, {}, []
    hook_rows = {}
    bases = {n: (b, s) for n, b, s in mods}
    for no, raw in enumerate(Path(path).read_text().splitlines(), 1):
        f = raw.split('#', 1)[0].split()
        if not f:
            continue
        where = f'{path}:{no}'
        if f[0] == 'set' and len(f) == 4:
            if f[1] in index:
                raise PatchError(f'{where}: set {f[1]} defined twice')
            _check_set(where, f[1], f[2])
            index[f[1]] = len(sets)
            sets.append((f[1], f[2], int(f[3])))
        elif f[0] == 'site' and len(f) >= 6:
            if f[1] not in index:
                raise PatchError(f'{where}: unknown set {f[1]}')
            if f[2] not in bases:
                raise PatchError(f'{where}: module {f[2]} not in the layout')
            off, orig = int(f[3], 16), int(f[4], 16)
            repl = [_replacement(where, w) for w in f[5:]]
            mod = sites.setdefault(f[2], {})
            if off in mod:
                raise PatchError(f'{where}: {f[2]}+{off:#x} patched twice')
            for o, (k, ws) in spans.get(f[2], {}).items():
                if o <= off < o + 4 * len(ws):
                    raise PatchError(f'{where}: {f[2]}+{off:#x} is both a site and in a span')
            mod[off] = (index[f[1]], repl, orig)
            sources[(f[2], off)] = 'table'
        elif f[0] == 'span' and len(f) >= 6:
            # a span the switch skips whole (a mod's branch over code, which a site cannot replace): lists every
            # original word; the generator lifts them as usual inside if (!switch), so the function's control flow
            # stays the original's and no replacement code is needed
            if f[1] not in index:
                raise PatchError(f'{where}: unknown set {f[1]}')
            if f[2] not in bases:
                raise PatchError(f'{where}: module {f[2]} not in the layout')
            off, words = int(f[3], 16), [int(w, 16) for w in f[4:]]
            if not words:
                raise PatchError(f'{where}: span {f[1]} is empty')
            mod = spans.setdefault(f[2], {})
            if off in mod:
                raise PatchError(f'{where}: {f[2]}+{off:#x} spanned twice')
            for o, (k, ws) in mod.items():
                if off < o + 4 * len(ws) and o < off + 4 * len(words):
                    raise PatchError(f'{where}: {f[2]}+{off:#x} overlaps the span at {o:#x}')
            for o in sites.get(f[2], {}):
                if off <= o < off + 4 * len(words):
                    raise PatchError(f'{where}: {f[2]}+{o:#x} is both a site and in a span')
            mod[off] = (index[f[1]], words)
            sources[(f[2], off)] = 'table'
        elif f[0] == 'guard' and len(f) in (8, 12):
            if f[1] != '-' and f[1] not in index:
                raise PatchError(f'{where}: unknown set {f[1]}')
            if f[2] not in bases:
                raise PatchError(f'{where}: module {f[2]} not in the layout')
            if f[5] not in GUARD_KINDS or not REG.fullmatch(f[6]):
                raise PatchError(f'{where}: guard kind {f[5]} or register {f[6]} is not known')
            off, target, orig = int(f[3], 16), int(f[4], 16), int(f[7], 16)
            if off % 4 or target % 4:
                raise PatchError(f'{where}: guard address {off:#x} or target {target:#x} is not 4-aligned')
            act = None
            if len(f) == 12:
                if f[8] != 'st32' or not REG.fullmatch(f[9]):
                    raise PatchError(f'{where}: guard action {f[8]} {f[9]} is not st32 x<n>')
                act = ('st32', int(f[9][1:]), int(f[10], 16), int(f[11], 16) & 0xffffffff)
            reg = int(f[6][1:])
            if f[5] == 'load':
                # LDR (register), 64-bit: 11111000 011 Rm option S 10 Rn Rt, option 011 (lsl/uxtx); the register named
                # is the base, the index and shift come from the word, so the check covers the element it loads
                n, m = (orig >> 5) & 31, (orig >> 16) & 31
                if (orig & 0xffe0ec00) != 0xf8606800 or n != reg or m == 31:
                    raise PatchError(f'{where}: guard load needs ldr x<t>, [x{reg}, x<m>, lsl #0/#3] at the address, '
                                     f'not {orig:08x}')
                reg = (n, m, 3 if orig & 0x1000 else 0)
            mod = guards.setdefault(f[2], {})
            if off in mod:
                raise PatchError(f'{where}: {f[2]}+{off:#x} guarded twice')
            mod[off] = (index.get(f[1]), target, f[5], reg, orig, act)
        elif f[0] == 'hook' and len(f) == 5:
            _, group, module, target, host = f
            if group not in index or module not in bases:
                raise PatchError(f'{where}: unknown hook set {group} or module {module}')
            if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', host):
                raise PatchError(f'{where}: invalid hook name {host!r}')
            if target.startswith('import:'):
                if not target[7:]:
                    raise PatchError(f'{where}: empty import name')
            elif ':' in target:
                try:
                    engines.load(target, entry=True)
                except engines.RuleError as e:
                    raise PatchError(f'{where}: {e}')
            else:
                try:
                    target = int(target, 16)
                except ValueError:
                    raise PatchError(f'{where}: invalid hook offset {target!r}')
                if target % 4 or not 0 <= target < bases[module][1]:
                    raise PatchError(f'{where}: hook offset {target:#x} outside module or unaligned')
            hook_rows.setdefault(module, []).append((index[group], target, host, where))
        elif f[0] == 'match' and len(f) in (4, 5):
            if f[1] not in index:
                raise PatchError(f'{where}: unknown set {f[1]}')
            if f[2] not in bases:
                raise PatchError(f'{where}: module {f[2]} not in the layout')
            if len(f) == 5 and f[4] != 'require':
                raise PatchError(f'{where}: {f[4]!r}: the only flag of a match row is `require`')
            try:
                engines.load(f[3])   # the rule must exist and parse, with or without an ExeFS
            except engines.RuleError as e:
                raise PatchError(f'{where}: {e}')
            if any(m[1] == f[2] and m[2] == f[3] for m in matches):
                raise PatchError(f'{where}: {f[3]} matched twice in {f[2]}')
            matches.append((index[f[1]], f[2], f[3], len(f) == 5, where))
        elif f[0] == 'spin' and len(f) >= 4:
            if f[1] not in bases:
                raise PatchError(f'{where}: module {f[1]} not in the layout')
            mod, head = spins.setdefault(f[1], {}), int(f[2], 16)
            for b in f[3:]:
                b = int(b, 16)
                if b in mod:
                    raise PatchError(f'{where}: {f[1]}+{b:#x} is a back-edge twice')
                mod[b] = head
        else:
            raise PatchError(f'{where}: cannot parse {raw!r}')
    base, size = bases['main'][0], bases['main'][1]
    page = (base + size + PAGE - 1) & ~(PAGE - 1)
    nxt = min((b for _, b, _ in mods if b > base), default=None)
    if nxt is not None and page + PAGE > nxt:
        raise PatchError(f'no room for the patch page after main ({page:#x})')
    table = Table(sets, sites, page, spins, spans, guards)
    table.sources = sources
    table.hook_rows = hook_rows
    table.matches = matches
    return table


def resolve_hooks(table, mod, name, starts):
    """Bind each hook row to discovered entries, after enabled code mods have been applied."""
    from . import engines
    if name not in table.hook_rows:
        return
    entries = set(starts)
    hooks = {}
    for group, target, host, where in table.hook_rows[name]:
        if isinstance(target, int):
            addresses = [mod.base + target]
        elif target.startswith('import:'):
            addresses = mod.import_stubs({target[7:]}, undefined_only=True)
        else:
            try:
                a = engines.resolve(engines.load(target, entry=True), mod, starts, entry=True)
            except engines.RuleError as e:
                raise PatchError(f'{where}: {e}')
            addresses = [] if a is None else [a]
        if not addresses:
            raise PatchError(f'{where}: hook target {target} did not match in {name}')
        for a in addresses:
            if a not in entries or a in hooks:
                raise PatchError(f'{where}: {name}+{a - mod.base:#x} is not a unique discovered hook entry')
            hooks[a] = (group, host)
    table.hooks[name] = hooks


def resolve_matches(table, mod, name, starts):
    """The `match` rows of module name: each rule located in mod among the function starts (absolute addresses) and
    its cuts added as `site` rows (cradlelift/engines.py). Returns [(rule spec, number of sites or None)] (None: the
    rule does not apply here). Run after discovery and before check()."""
    from . import engines
    out = []
    for k, m, spec, required, where in table.matches:
        if m != name:
            continue
        try:
            got = engines.resolve(engines.load(spec), mod, starts)
        except engines.RuleError as e:
            raise PatchError(f'{where}: {e}')
        if got is None:
            if required:
                raise PatchError(f'{where}: {spec} does not apply to {name} (required)')
            out.append((spec, None))
            continue
        mod_sites = table.sites.setdefault(name, {})
        for off, orig, repl, why in got:
            if off in mod_sites:
                raise PatchError(f'{where}: {name}+{off:#x} ({spec}) is patched by {table.sources.get((name, off))} too')
            for o, (_, ws) in table.spans.get(name, {}).items():
                if o <= off < o + 4 * len(ws):
                    raise PatchError(f'{where}: {name}+{off:#x} ({spec}) is in a span')
            mod_sites[off] = (k, list(repl), orig)
            table.sources[(name, off)] = f'match {spec}'
            table.resolved.append((spec, name, off, orig, list(repl), why))
        out.append((spec, len(got)))
    return out


def load_mods(table, mods_dir, bases, env_prefix='ORBITALS_'):
    """Merges code patches shipped by mods into the table: each <mod>/mod.json "patches" lists the mod's own
    spans (a branch over code, which a site cannot replace) and sites (single instructions), in the same shape
    as the patch file but JSON. The sets land in the generated patches.h like the table's own (default off);
    enabling the mod sets their switches (the Mods page reads the same mod.json)."""
    import json
    import os
    try:
        names = sorted(os.listdir(mods_dir))
    except OSError:
        return   # no mods installed: the vanilla table
    for name in names:
        path = os.path.join(mods_dir, name, "mod.json")
        try:
            with open(path, encoding="utf-8") as f:
                mp = json.load(f).get("patches")
        except (OSError, ValueError):
            continue
        if not mp:
            continue
        # before the spans: a mod with spans only (Timer alone) used them unbound (UnboundLocalError)
        where = f'{path}: patches'
        index = {s[0]: i for i, s in enumerate(table.sets)}

        def clash(module, off, nwords):
            # names who already patches [off, off + 4*nwords): a site, a span, or None (like the mod
            # merger's overlap report: two mods patching one address stop the generate, never merge silently)
            if off in table.sites.get(module, {}):
                return table.sources.get((module, off))
            for o, (k, ws) in table.spans.get(module, {}).items():
                if off < o + 4 * len(ws) and o < off + 4 * nwords:
                    return table.sources.get((module, o))
            return None

        if mp.get("spans"):
            for sp in mp["spans"]:
                for k in ("set", "env", "module", "off", "words"):
                    if k not in sp:
                        raise PatchError(f'{where}: span misses "{k}"')
                _check_set(where, sp["set"], sp["env"])
                if not sp["env"].startswith(env_prefix):
                    raise PatchError(f'{where}: env switch {sp["env"]} needs its {env_prefix} prefix')
                if sp["set"] in index:
                    if table.sets[index[sp["set"]]][1] != sp["env"]:
                        raise PatchError(f'{where}: set {sp["set"]} has two env switches')
                else:
                    index[sp["set"]] = len(table.sets)
                    table.sets.append((sp["set"], sp["env"], 0))
                if sp["module"] not in bases:
                    raise PatchError(f'{where}: module {sp["module"]} not in the layout')
                try:
                    off, words = int(sp["off"], 16), [int(w, 16) for w in sp["words"]]
                except ValueError:
                    raise PatchError(f'{where}: span {sp["set"]} has non-hex words')
                if not words:
                    raise PatchError(f'{where}: span {sp["set"]} is empty')
                other = clash(sp["module"], off, len(words))
                if other is not None and other != name:
                    raise PatchError(f'{where}: span at {sp["module"]}+{off:#x} overlaps {other}, not merged')
                mod = table.spans.setdefault(sp["module"], {})
                if off in mod:
                    raise PatchError(f'{where}: {sp["module"]}+{off:#x} spanned twice')
                for o, (k, ws) in mod.items():
                    if off < o + 4 * len(ws) and o < off + 4 * len(words):
                        raise PatchError(f'{where}: {sp["module"]}+{off:#x} overlaps the span at {o:#x}')
                for o in table.sites.get(sp["module"], {}):
                    if off <= o < off + 4 * len(words):
                        raise PatchError(f'{where}: {sp["module"]}+{o:#x} is both a site and in a span')
                mod[off] = (index[sp["set"]], words)
                table.sources[(sp["module"], off)] = name
        for st in mp.get("sites", []):
            for k in ("set", "env", "module", "off", "orig", "repl"):
                if k not in st:
                    raise PatchError(f'{where}: site misses "{k}"')
            _check_set(where, st["set"], st["env"])
            if not st["env"].startswith(env_prefix):
                raise PatchError(f'{where}: env switch {st["env"]} needs its {env_prefix} prefix')
            if st["set"] in index:
                if table.sets[index[st["set"]]][1] != st["env"]:
                    raise PatchError(f'{where}: set {st["set"]} has two env switches')
            else:
                index[st["set"]] = len(table.sets)
                table.sets.append((st["set"], st["env"], 0))
            if st["module"] not in bases:
                raise PatchError(f'{where}: module {st["module"]} not in the layout')
            try:
                off, orig = int(st["off"], 16), int(st["orig"], 16)
                repl = [_replacement(where, w) for w in st["repl"]]
            except PatchError:
                raise
            except ValueError:
                raise PatchError(f'{where}: site {st["set"]} has non-hex words')
            other = clash(st["module"], off, 1)
            if other is not None and other != name:
                raise PatchError(f'{where}: site at {st["module"]}+{off:#x} overlaps {other}, not merged')
            mod = table.sites.setdefault(st["module"], {})
            if off in mod:
                raise PatchError(f'{where}: {st["module"]}+{off:#x} patched twice')
            for o, (k, ws) in table.spans.get(st["module"], {}).items():
                if o <= off < o + 4 * len(ws):
                    raise PatchError(f'{where}: {st["module"]}+{off:#x} is both a site and in a span')
            mod[off] = (index[st["set"]], repl, orig)
            table.sources[(st["module"], off)] = name


def check(table, mod, name):
    """Stops on a site whose original word differs from the module's."""
    for off, (_, _, want) in table.sites.get(name, {}).items():
        a = mod.base + off
        if not mod.in_text(a):
            raise PatchError(f'{name}+{off:#x}: patch site outside .text')
        have = mod.word(a)
        if have != want:
            raise PatchError(f'{name}+{off:#x}: module has {have:08x}, the patch expects {want:08x}')
    for off, (_, target, _, _, want, _) in table.guards.get(name, {}).items():
        if not mod.in_text(mod.base + off) or not mod.in_text(mod.base + target):
            raise PatchError(f'{name}+{off:#x}: guard or its target {name}+{target:#x} outside .text')
        have = mod.word(mod.base + off)
        if have != want:
            raise PatchError(f'{name}+{off:#x}: module has {have:08x}, the guard expects {want:08x}')
    for off, (_, words) in table.spans.get(name, {}).items():
        for i, want in enumerate(words):
            a = mod.base + off + 4 * i
            if not mod.in_text(a):
                raise PatchError(f'{name}+{off:#x}: patch span outside .text')
            have = mod.word(a)
            if have != want:
                raise PatchError(f'{name}+{off + 4 * i:#x}: module has {have:08x}, the span expects {want:08x}')
    for b, head in table.spins.get(name, {}).items():
        a = mod.base + b
        if not mod.in_text(a) or branch_target(mod.word(a), a) != mod.base + head:
            raise PatchError(f'{name}+{b:#x}: not a direct branch to the spin wait head {name}+{head:#x}')


def branch_target(w, a):
    """Target of the direct branch w at a (b, b.cond, cbz / cbnz, tbz / tbnz), or None."""
    if w >> 26 == 0x05:
        return a + ((((w & 0x3FFFFFF) ^ 0x2000000) - 0x2000000) << 2)
    if w & 0xFF000010 == 0x54000000 or w & 0x7E000000 == 0x34000000:
        return a + ((((w >> 5) & 0x7FFFF) ^ 0x40000) - 0x40000 << 2)
    if w & 0x7E000000 == 0x36000000:
        return a + ((((w >> 5) & 0x3FFF) ^ 0x2000) - 0x2000 << 2)
    return None


def load_image(table, path):
    """The enabled code mods' bytes (Orbitals' tools/prepare/prepare.py writes them from each mod.json "image": a list of
    {"mod", "module", "off" (hex), "bytes" (hex)}) into table.image; two mods changing one byte stop the generate with
    both names. Returns {module: [(offset, bytes)]} for the Module images."""
    import json
    owner, out = {}, {}
    for p in json.loads(Path(path).read_text(encoding="utf-8")):
        m, off, data = p["module"], int(p["off"], 16), bytes.fromhex(p["bytes"])
        if not isinstance(m, str) or not MODULE_NAME.fullmatch(m):
            raise PatchError(f'{path}: invalid module name {m!r}')
        for a in range(off, off + len(data)):
            other = owner.setdefault((m, a), p.get("mod", "?"))
            if other != p.get("mod", "?"):
                raise PatchError(f'{m}+{a:#x}: changed by both mods {other} and {p.get("mod", "?")}')
        table.image.append((m, off, data))
        out.setdefault(m, []).append((off, data))
    return out


def header_text(table, marker, tool='cradlelift', image=False):
    """patches.h. tool: options.tool_name; image: options.code_mods (the RT_IMAGE_PATCHES macros, Orbitals)."""
    lines = [f'// {marker}: code patch sets, generated by {tool}/gen.py --patches. Do not edit or commit.',
             '#pragma once', '', f'#define RT_PATCH_COUNT {len(table.sets)}',
             f'#define RT_PATCH_PAGE {table.page:#x}ull',
             '// X(index, name, env switch, default)',
             '#define RT_PATCH_SETS(X) ' + ' '.join(f'X({i}, {n}, "{e}", {d})' for i, (n, e, d) in
                                                    enumerate(table.sets)), '']
    if table.resolved:   # `match` rows: where each engine rule's cuts landed in this build
        lines[3:3] = ['// sites of the match rows (engine rules, cradlelift/engines.py):'] + [
            f'//   {spec}: {m}+{off:#x} {orig:08x} -> {" ".join(f"{w:08x}" for w in repl)}  {why}'
            for spec, m, off, orig, repl, why in table.resolved]
    if image:
        lines += ['// the enabled code mods\' bytes (gen.py --image): X(module, offset, "bytes", count)',
                  f'#define RT_IMAGE_PATCH_COUNT {len(table.image)}',
                  '#define RT_IMAGE_PATCHES(X) ' + ' '.join(
                      f'X("{m}", {off:#x}, "{"".join(f"\\x{b:02x}" for b in data)}", {len(data)})'
                      for m, off, data in table.image), '']
    return '\n'.join(lines)
