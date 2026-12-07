# SPDX-License-Identifier: GPL-3.0-or-later
"""Unreal Engine facts: what the HOS runtime's Unreal layer (CradleKit hos/core/engine_ue.c) writes or reads, found in a
module by the engine's own code and names, never by one build's addresses (CradleKit hos/engines/README.md, "Engine
facts"). gen.py runs it on every lifted module and writes what it finds into `<mod>/<mod>_engine.c` (a table the
runtime gets at start-up, `rt/engine_facts.h`), the module's manifest and its log.

Console variables found by their registered names (from nxnative dm/tools/ue_cvar.py @ fe138ad5, MIT, Copyright (c)
2026 seedds; the search is that file's, kept close to its form so a fix there can be carried over):

A TAutoConsoleVariable is a global in main's data. Its static constructor loads the name (adrp + add x1), registers
it, takes the object's address (adrp + add) and stores the variable's value pointer at +0x10 (str x0, [xN, #0x10]);
the value holds the game thread's copy, then the render thread's. Three forms:
- a bl with x0 an address made by adrp + add: the variable's own constructor, which registers it (UE 4.18); x0 is
  the object;
- a blr (IConsoleManager's register call, UE 4.2x and 5), after which the value pointer it returns is stored at +0x10
  of an address made by adrp + add (UE 5 calls a base constructor in between);
- UE 4.18's constructor inlined into a long static initializer that addresses every object from one page base made
  far before the name: str xV, [x22, #k] (the vtable), then after the call that returns the value pointer
  str x0, [x22, #k + 0x10]; the object is the base plus k (base_of).
Anything else (a lookup by name, a log line) is no registration, and a name registered at two objects gives none,
with a reason that starts '[RED] '. Names are TCHAR: UTF-16 (UE 4.2x and 5) or UTF-32 (older Switch builds).

Checked on Orbitals 0.2.0's main (Unreal Engine 5.6.1, Switch 2): t.MaxFPS, rhi.SyncInterval and
r.Streaming.PoolSize, the objects nxnative's ue_cvar.py names.
"""
import re
import struct

# Numeric TAutoConsoleVariables whose registration types are known. A matching string alone is not a fact.
CVAR_TYPES = {
    't.MaxFPS': 'FLOAT',
    'rhi.SyncInterval': 'INT',
    'nvn.SyncInterval': 'INT',
    'r.Streaming.PoolSize': 'INT',
    'r.ScreenPercentage': 'FLOAT',
    'r.ScreenPercentage.Default': 'FLOAT',
    'r.ScreenPercentage.Default.Desktop.Mode': 'INT',
    'r.ScreenPercentage.Default.Mobile.Mode': 'INT',
    'r.ScreenPercentage.Default.PathTracer.Mode': 'INT',
    'r.ScreenPercentage.Default.VR.Mode': 'INT',
    'r.ScreenPercentage.Auto.PixelCountMultiplier': 'FLOAT',
    'r.ScreenPercentage.MinResolution': 'FLOAT',
    'r.ScreenPercentage.MaxResolution': 'FLOAT',
    'r.SecondaryScreenPercentage.GameViewport': 'FLOAT',
    'r.DynamicRes.OperationMode': 'INT',
    'r.DynamicRes.MinScreenPercentage': 'FLOAT',
    'r.DynamicRes.MaxScreenPercentage': 'FLOAT',
    'r.DynamicRes.ThrottlingMaxScreenPercentage': 'FLOAT',
    'r.DynamicRes.FrameTimeBudget': 'FLOAT',
    'r.DynamicRes.UseGameThreadCriticalPath': 'INT',
    'r.DynamicRes.TargetedGPUHeadRoomPercentage': 'FLOAT',
    'r.DynamicRes.OverBudgetGPUHeadRoomPercentage': 'FLOAT',
    'r.DynamicRes.HistorySize': 'INT',
    'r.DynamicRes.FrameWeightExponent': 'FLOAT',
    'r.DynamicRes.MinResolutionChangePeriod': 'INT',
    'r.DynamicRes.IncreaseAmortizationBlendFactor': 'FLOAT',
    'r.DynamicRes.ChangePercentageThreshold': 'FLOAT',
    'r.DynamicRes.MaxConsecutiveOverBudgetGPUFrameCount': 'INT',
    'r.DynamicRes.UpperBoundQuantization': 'INT',
    'r.DynamicRes.UseCPUTimeLogic': 'INT',
    'r.AntiAliasingMethod': 'INT',
    'r.TemporalAA.Upsampling': 'INT',
    'r.TemporalAA.Upscaler': 'INT',
    'r.Upscale.Quality': 'INT',
    'r.Upscale.Softness': 'FLOAT',
    'sg.ResolutionQuality': 'FLOAT',
}
CVARS = tuple(CVAR_TYPES)
RET = 0xD65F03C0


def adrp_page(w, pc):
    imm = ((((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3)) << 12
    if imm & (1 << 32):
        imm -= 1 << 33
    return (pc & ~0xFFF) + imm


def is_adrp(w):
    return (w & 0x9F000000) == 0x90000000


def add_imm(w):
    """add Xd, Xn, #imm (64-bit, optionally shifted by 12): (d, n, imm), or None."""
    if (w & 0xFF800000) != 0x91000000:
        return None
    return w & 31, (w >> 5) & 31, ((w >> 10) & 0xFFF) << (12 * ((w >> 22) & 1))


def writes(u, r):
    """Whether the instruction u may write general register r (r < 31). Errs towards yes: a write it cannot rule out
    stops base_of's search, which then finds nothing."""
    d, n, t2 = u & 31, (u >> 5) & 31, (u >> 10) & 31
    if (u & 0x7C000000) == 0x14000000:
        return bool(u >> 31) and r == 30                          # b, bl: bl writes x30
    if (u & 0x1C000000) == 0x10000000:
        return d == r                                             # data processing, immediate
    if (u & 0x0E000000) == 0x0A000000:
        return d == r                                             # data processing, register
    if (u & 0x0A000000) == 0x08000000:                            # loads and stores
        if (u & 0x3F000000) == 0x08000000:
            return r in (d, t2, (u >> 16) & 31)                   # exclusives: the loaded registers, a store's status
        if (u & 0x3A000000) == 0x28000000:                        # pairs: loads write both, pre/post-index the base
            return bool((u >> 22) & 1 and not (u >> 26) & 1 and r in (d, t2)) or ((u >> 23) & 3 in (1, 3) and r == n)
        if (u & 0x3B000000) == 0x18000000:
            return d == r                                         # load literal
        if (u & 0x3B000000) == 0x38000000:                        # single register
            if (u >> 21) & 1 and (u >> 10) & 3 == 0:
                return d == r                                     # atomics (ldadd, swp, ...)
            if not (u >> 21) & 1 and (u >> 10) & 1 and r == n:
                return True                                       # pre- and post-index
            return ((u >> 22) & 3) != 0 and d == r and not (u >> 26) & 1   # a load into a general register
        if (u & 0x3B000000) == 0x39000000:
            return ((u >> 22) & 3) != 0 and d == r and not (u >> 26) & 1   # unsigned offset
        return False
    if (u & 0x0E000000) == 0x0E000000:
        return (u & 0x5F20FC00) == 0x1E200000 and d == r          # FP/SIMD: only moves and conversions to a GPR
    if (u & 0xFFF00000) == 0xD5300000:
        return d == r                                             # mrs
    return False


def branch_target(u, s):
    """The target of the direct branch u at s (b, bl, b.cond, cbz/cbnz, tbz/tbnz), or None."""
    def sx(v, bits):
        return v - (1 << bits) if v >> (bits - 1) else v
    if (u & 0x7C000000) == 0x14000000:
        return s + 4 * sx(u & 0x3FFFFFF, 26)
    if (u & 0xFF000010) == 0x54000000 or (u & 0x7E000000) == 0x34000000:
        return s + 4 * sx((u >> 5) & 0x7FFFF, 19)
    if (u & 0x7E000000) == 0x36000000:
        return s + 4 * sx((u >> 5) & 0x3FFF, 14)
    return None


def base_of(word, text_end, r, t):
    """The address in xr at byte offset t when the code before t made it by adrp xr (+ add xr, xr) with no other write
    to xr since, and every path to t passes there (UE 4.18's inlined static constructors take a page base once and
    address many variables from it, with if / else blocks between: a forward b over the else block). The search back
    crosses a forward b that lands at or before t, and stops (None) at a ret, a br, any other b, a call that may
    overwrite xr (x0-x18), any other write to xr or 4,096 instructions. Then no direct branch from outside [adrp, t)
    within 1 MiB (a conditional branch's reach) may land in (adrp, t], or there is a path to t that skips the adrp."""
    lo = None
    for s in range(t - 4, max(-4, t - 4 * 4096), -4):
        u = word(s)
        if u == RET or (u & 0xFFFFFC1F) == 0xD61F0000:
            return None                                                         # ret, br
        if (u & 0xFC000000) == 0x14000000:                                      # b, but not over an else block
            target = branch_target(u, s)
            if target is None or not s < target <= t:
                return None
        if r < 19 and ((u & 0xFC000000) == 0x94000000 or (u & 0xFFFFFC1F) == 0xD63F0000):
            return None                                                         # bl, blr: x0-x18 may change
        if not writes(u, r):
            continue
        if is_adrp(u) and u & 31 == r:
            break
        a = add_imm(u)
        if lo is None and a and a[0] == a[1] == r:
            lo = a[2]
            continue
        return None
    else:
        return None
    for b in range(max(0, s - 0x100000), min(text_end, t + 0x100000), 4):
        x = branch_target(word(b), b)
        if not s <= b < t and x is not None and s < x <= t:
            return None
    return adrp_page(u, s) + (lo or 0)


def registered_at(word, text_end, j):
    """The object registered under the name whose reference ends at byte offset j (add x1, the name, of the
    registration's call), or None (the module docstring has the forms). Registers are followed from the last call or
    branch before the name (UE 4.18 loads the object first); those a call or a load overwrites are forgotten, and an
    adrp x1 after the registration (the next variable's name) ends the search."""
    name_add = add_imm(word(j))
    if not name_add or name_add[0] != 1:
        return None
    val, name, registered = {}, False, False   # val: register -> address made by adrp + add (or a mov); name: x1 holds it
    stored, after = set(), 0                   # stored: (xN, offset) of 64-bit stores since the registration; after: calls
    for t in range(max(0, j - 64), min(text_end, j + 192), 4):
        u = word(t)
        call = (u & 0xFC000000) == 0x94000000 or (u & 0xFFFFFC1F) == 0xD63F0000   # bl, blr
        if t < j and (call or (u & 0xFC000000) == 0x14000000 or u == RET):
            val.clear()                                                         # before the name: another sequence
            continue
        if call:
            if not registered:
                if not name:
                    return None
                if u >> 26 == 0x25:
                    return val.get(0)                                           # the variable's constructor
                registered = True
            else:
                after += 1
            for r in range(19):
                val.pop(r, None)                                                # what the call may overwrite
            stored = {(n, k) for n, k in stored if n >= 19}
            name = False
            continue
        if (u & 0xFC000000) == 0x14000000 or u == RET:
            break                                                               # b, ret: the constructor ended
        if registered and (u & 0xFFC00000) == 0xF9000000:                       # str xT, [xN, #k]
            n, k = (u >> 5) & 31, ((u >> 10) & 0xFFF) * 8
            if u & 31 == 0 and k == 0x10 and n in val:
                return val[n]                                                   # str x0, [xN, #0x10]
            if u & 31 == 0 and after and n not in val and (n, k - 0x10) in stored:   # the inlined constructor
                b = base_of(word, text_end, n, t)
                return None if b is None else b + k - 0x10
            stored.add((n, k))
            continue
        a, d, v = add_imm(u), u & 31, None   # d: the register the instruction writes, v: the address it then holds
        if is_adrp(u):
            if registered and d == 1:
                break                                                           # the next variable's name
            v = adrp_page(u, t)
        elif a:
            v = val[a[1]] + a[2] if a[1] in val else None
        elif (u & 0xFFE0FFE0) == 0xAA0003E0:
            v = val.get((u >> 16) & 31)                                         # mov xD, xS
        elif (u & 0x0A000000) == 0x08000000:                                    # loads and stores
            if not (u >> 22) & 1:
                continue                                                        # a store writes no register
            if (u & 0x3A000000) == 0x28000000:
                val.pop((u >> 10) & 31, None)                                   # ldp: its second register too
        elif (u & 0x1C000000) == 0x14000000:
            continue                                                            # branches, system instructions
        if d == 1:
            name = t == j
        if v is None:
            val.pop(d, None)
        else:
            val[d] = v
    return None


def find_cvar(img, text_end, ro_off, data_off, name):
    """(module offset of the TAutoConsoleVariable registered under name, reason), or (None, why not); why starts
    '[RED] ' when the name is registered at more than one object. Offsets are module-relative (img is the module's
    image from offset 0, its text ending at text_end, its read-only data at ro_off, its data at data_off)."""
    def word(a):
        return struct.unpack_from('<I', img, a)[0]
    objs = set()
    for z in (2, 4):   # TCHAR: UTF-16 (UE 4.2x and 5), UTF-32 (older Switch builds)
        pat = name.encode('utf-16-le' if z == 2 else 'utf-32-le') + b'\0' * z
        s = img.find(pat, ro_off, data_off)
        while s >= 0:
            if s % z == 0:
                # its references: add xD, xN, #lo after an adrp xN of its page at most 5 words before
                lo = s & 0xFFF
                b1 = b''.join(re.escape(bytes([(lo & 0x3F) << 2 | r])) for r in range(4))   # imm bits 0-5, Xn's top
                # a lookahead: an unaligned match must not hide an aligned one
                pat_add = re.compile(rb'(?=[' + b1 + rb']' + re.escape(bytes([lo >> 6])) + rb'\x91)')
                for m in pat_add.finditer(img, 1, text_end):
                    j = m.start() - 1
                    if j % 4:
                        continue
                    a = add_imm(word(j))
                    if not a or a[2] != lo:
                        continue
                    if not any(is_adrp(word(i)) and word(i) & 31 == a[1] and adrp_page(word(i), i) == s & ~0xFFF
                               for i in range(max(0, j - 20), j, 4)):
                        continue
                    o = registered_at(word, text_end, j)
                    if o is not None:
                        objs.add(o)
            s = img.find(pat, s + z, data_off)
    if not objs:
        return None, f'{name}: not registered'
    if len(objs) > 1:
        return None, f'[RED] {name}: registered at {len(objs)} objects (' + ', '.join(f'{o:#x}' for o in sorted(objs)) + ')'
    o = objs.pop()
    return o, f'{name} at {o:#x}'


def find_cvars(img, text_end, ro_off, data_off, names=CVARS):
    """({name: module offset} of the names registered once, [reasons of those not found, [RED] ones first])."""
    found, why = {}, []
    for n in names:
        o, r = find_cvar(img, text_end, ro_off, data_off, n)
        if o is not None:
            found[n] = o
        else:
            why.append(r)
    return found, sorted(why, key=lambda r: not r.startswith('[RED] '))


def facts(mod):
    """The Unreal facts of a cradlelift Module: ([(fact name, guest address)], [lines for the log]). Fact names are
    'unreal.cvar:<variable>' (the TAutoConsoleVariable object). A module that is not Unreal's gives nothing."""
    n = mod.nso
    img = mod.image
    text_end, data_off = n.text[0] + n.text[1], n.data[0]
    ro_off = n.rodata[0] if n.rodata[1] else n.text[0]   # (a module with its read-only data in .text: the names there)
    found, why = find_cvars(img, text_end, ro_off, data_off)
    out = [(f'unreal.cvar:{k}', mod.base + v) for k, v in found.items()]
    log = [f'unreal: console variable {k} at {mod.name}+{v:#x}' for k, v in found.items()]
    log += [f'unreal: {w}' for w in why if w.startswith('[RED] ')]
    return out, log


def engine_c(module, items, header=''):
    """The text of <module>_engine.c: the facts as a table the runtime takes at start-up (rt/engine_facts.h). header:
    the generator's first line (gen.py header)."""
    lines = [header.rstrip('\n'), '#include "engine_facts.h"', '', 'static const RtEngineFact facts[] = {']
    for name, addr in items:
        prefix = 'unreal.cvar:'
        kind = CVAR_TYPES.get(name[len(prefix):]) if name.startswith(prefix) else None
        typed = f', RT_FACT_CVAR_{kind}' if kind else ''
        lines.append(f'    {{"{name}", {addr:#x}ull{typed}}},')
    lines += ['};', '', f'RT_ENGINE_FACTS_REGISTER("{module}", facts, {len(items)})', '']
    return '\n'.join(lines if header else lines[1:])
