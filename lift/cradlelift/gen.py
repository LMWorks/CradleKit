# SPDX-License-Identifier: GPL-3.0-or-later
# Adapted from LAS Recomp tools/gen.py @ da35b83 (MIT, Copyright (c) 2026 Peiikai), through TotK Recomp; merged from
# DKB Recomp recomp/gen.py @ 465a0f1 and Orbitals recomp/gen.py @ c7036a4.
"""Generate C for the ExeFS modules: function discovery, then parallel emission into chunked C files.

Usage: python3 -m cradlelift gen --exefs <dir|file.nup> --out <dir> --profile <file> [--jobs N] (cradlelift/__main__.py)

Output, under --out:
  layout.h, layout.json        module bases (cradlelift/layout.py, the profile's [layout])
  <mod>/<mod>_NNNN.c           one `void f_<addr>(Cpu *c)` per guest function, about chunk_bytes of C per file
  <mod>/<mod>_table.c          sorted <mod>_fn_addrs[] / <mod>_fn_ptrs[] / <mod>_fn_count for rt_dispatch
  <mod>/manifest.json          chunk list, function count, statistics and timings
  <mod>/<mod>_engine.c         engine facts for the runtime (cradlelift/unreal.py, rt/engine_facts.h), listed among
                               the chunks; only for a module with facts
  patches.h                    code patch sets for the runtime (cradlelift/patches.py; no sets without a table)

Function discovery runs in this process, vectorised over the module's .text words. Function starts are the module
seeds (.eh_frame_hdr, exported FUNC symbols, RELATIVE relocation targets), every BL target, code addresses
materialised by ADR or ADRP+ADD (except an ADR that anchors a jump table: one with a `br` in the next 16
instructions, or one an ADD register form uses as its base right after), and (options.padded_starts) any instruction
right after padding. A function is [start, next start). A direct branch whose target lies outside its
function makes the target a new start, until no new start appears.

Emission runs in worker processes, one chunk per task. Each worker loads the modules itself, lifts one function at a
time and resolves its jump tables (cradlelift/jumptables.py), so memory per worker does not grow with the module.
Chunks are sized from a per-instruction estimate of the C they produce, so their names and contents only depend on
the input; a chunk whose text did not change is not rewritten and keeps its mtime.
"""
import json
import multiprocessing as mp
import os
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import flags, function_list, hostmem, jumptables, nso, patches, regs, stamp, unreal
from .exefs import ExeFS
from .layout import layout, write as write_layout
from .lifter import hx, mark_text
from .module import Module
from .options import Options
from .sem import Block, Mark, Prestore, Seq

# Only SDK definitions are candidates; game definitions and relocations keep their normal behavior.
SDK_LIBC = frozenset(('memcpy', 'memmove', 'memset', 'memcmp', 'memchr', 'strlen', 'strnlen',
                      'strcmp', 'strncmp', 'strchr', 'strrchr'))

# A guest memory read or write in an instruction's C: the LD*/ST* accessors (plain, acquire/release, exclusive) and
# the runtime's exclusive-monitor ones.
LOAD = re.compile(r'\b(?:LD[A-Z]*\d*|rt_excl_load\w*|excl_load\w*)\(')
STORE = re.compile(r'\b(?:ST[A-Z]*\d*|rt_excl_store\w*|excl_store\w*)\(')
EA = re.compile(r'uint64_t ea = ([^;]+);')   # the address computation of a lifted load or store
# Vector registers: c->v[n] and the accessor macros (rt/simd.h VS32(n), VSF32(n), VREG(n), ...), numbered 100 + n
# beside the general registers. A helper that takes the Cpu and register numbers (fp_fma_s(c, 0, 1, 2), sl_lds(c, ...))
# writes vector registers the text does not show: an instruction with one is not followed (VHELPER).
VREF = re.compile(r'c->v\[(\d+)\]|\bV[A-Z0-9_]*\((\d+)\)')
VWRITE = re.compile(r'(?:c->v\[(\d+)\]|\bV[A-Z0-9_]*\((\d+)\))(?:\.\w+|\[\d+\])*\s*=(?!=)')
VHELPER = re.compile(r'\b(?!rt_)[a-z][a-z0-9_]*\(c,\s*\d')
UNTRACKED = re.compile(r'\brt_\w+\(')   # a runtime call inside an instruction: not followed
# options.dirty_marks (dirty_marks_plan): a lifted store's mark, the store's address computation, what writes X29 as
# a frame pointer, and what makes a run of stores end (a synchronising access or a runtime call: a mark may not move
# past one, or another thread could see the data's signal before the mark).
MARK_EA = re.compile(r' RT_MARK\(ea, (\d+)\);')
EA_BASE = re.compile(r'uint64_t ea = c->x\[(\d+)\](?: ([+-]) (0x[0-9a-f]+ull|\d+))?;')
PLAIN_PRESTORE = re.compile(r'\{ uint64_t ea = (c->sp|c->x\[\d+\]) ([+-]) (0x[0-9a-f]+ull|\d+); '
                            r'RT_PRESTORE\(ea, (\d+), ((?:ST(?:8|16|32|64|128)\([^;]+\); )+)RT_MARK\(ea, \4\);\); \}')
PLAIN_REG_ASSIGN = re.compile(r'(c->sp|c->x\[\d+\]) = \(uint(?:32|64)_t\)\((.*)\);')
PLAIN_REG_TOKEN = re.compile(r'c->sp|c->x\[\d+\]|\(uint(?:32|64)_t\)|0x[0-9a-f]+(?:ull|u)?|\d+(?:ull|u)?|[ ()+\-&|^]+')
FRAME_SET = re.compile(r'^c->x\[29\] = \(uint64_t\)\(c->sp \+ 0x[0-9a-f]+ull\);$')
# options.fast_fp (fast_fp_regions): the single-precision operations a fast copy makes host instructions, and what an
# instruction of a region may call: only those and helpers that move bits (no other FP helper: they rely on the
# host's flush mode, which a region changes, and none may write memory, the Cpu's FP state or the flags).
FF_SCALAR = re.compile(r'\b(fp_op_s|op_s)\(c, (FOP_ADD|FOP_SUB|FOP_MUL|FOP_DIV|FOP_SQRT|FOP_MADD),|\bfp_fma_s\(c, ')
FF_VECTOR = re.compile(r'\bSV_FOP_S\((FOP_ADD|FOP_SUB|FOP_MUL),')
C_CALL = re.compile(r'\b([A-Za-z_]\w*)\s*\(')
FF_PURE = frozenset({'fp_op_s', 'op_s', 'fp_fma_s', 'SV_FOP_S', 'VSF32', 'VS32', 'VS64', 'VS16', 'VS8', 'VSF64',
                     'FP_SETS', 'VW', 'VQ', 'VREG', 'VHI64', 'fb_s', 'fv_s', 'neg_s', 'vneg_s', 'vsplat_s', 'SHUF',
                     '__builtin_shufflevector', 'LD8', 'LD16', 'LD32', 'LD64', 'LD128', 'ROR32', 'ROR64'})
FF_BAD = ('c->fpsr', 'c->fpcr', 'c->nzcv', 'c->pc', 'goto', 'return', 'ST8', 'ST16', 'ST32', 'ST64', 'ST128',
          'RT_MARK', 'RT_PRESTORE', '__atomic', 'c->excl')
FF_REG = re.compile(r'c->x\[(\d+)\]|c->sp\b')
# Only these calls can occur between grouped marks. Atomics and unclassified helpers end the group.
MARK_GROUP_CALLS = frozenset({'RT_PRESTORE', 'RT_MARK', 'LD8', 'LD16', 'LD32', 'LD64', 'LD128',
                              'ST8', 'ST16', 'ST32', 'ST64', 'ST128', 'VS8', 'VS16', 'VS32', 'VS64'})
V0 = 100


def refs_all(code):
    """General and vector registers code reads or writes, once per occurrence (vector n as V0 + n)."""
    return regs.refs(code) + [V0 + int(m.group(1) or m.group(2)) for m in VREF.finditer(code)]


def written_all(code):
    return regs.written(code) | {V0 + int(m.group(1) or m.group(2)) for m in VWRITE.finditer(code)}


def reads_of(code):
    """Registers an instruction's C reads: every reference that is not only the target of a plain assignment."""
    targets = Counter(written_all(code))
    refs = Counter(refs_all(code))
    return {r for r, n in refs.items() if n > targets.get(r, 0)}


def loop_body(succ, head, back):
    """The natural loop of the back-edge back -> head over the flow succ (Lifter.flow): head and every instruction
    from which back is reachable without passing head, sorted. A call off the loop's path (a `bl` on a branch that
    leaves it) is then not part of the loop, as it is not in the linear range [head, back]."""
    preds = {}
    for i, ss in enumerate(succ):
        for t in ss:
            preds.setdefault(t, []).append(i)
    body, todo = {head, back}, [back]
    while todo:
        n = todo.pop()
        if n == head:
            continue
        for p in preds.get(n, ()):
            if p not in body:
                body.add(p)
                todo.append(p)
    return sorted(body)


CALLS = ('bl', 'blr', 'trap')


def call_free_loop(succ, kinds, head, back):
    """The call-free part of the loop of the back-edge back -> head (instruction indices) over the flow succ: the
    instructions on a path head -> ... -> back that passes no call (kinds[i] in CALLS) and does not pass head again,
    sorted; None when every such path passes a call (the loop is not call-free). Unlike loop_body it also holds for a
    loop entered in its middle (an irreducible loop: Orbitals main+0x377aa0, `yield; ldrb; tbnz -> yield` entered at
    the ldrb), whose backward walk from the back-edge leaves the loop through the other entry and reaches calls that
    are not on its cycle, so loop_body made it look as if it called."""
    def cut(i):
        return [] if i < len(kinds) and kinds[i] in CALLS else succ[i]
    fwd, todo = {head}, [head]
    while todo:
        n = todo.pop()
        for s in cut(n):
            if s != head and s not in fwd:
                fwd.add(s)
                todo.append(s)
    if back not in fwd or head not in cut(back) or (head < len(kinds) and kinds[head] in CALLS):
        return None
    preds = {}
    for i in fwd:
        for s in cut(i):
            if s in fwd:
                preds.setdefault(s, []).append(i)
    body, todo = {head, back}, [back]
    while todo:
        n = todo.pop()
        if n == head:
            continue
        for p in preds.get(n, ()):
            if p not in body:
                body.add(p)
                todo.append(p)
    return sorted(body)


def loop_reads_exit(insns, head, back, entry, patched, spanned, scope='exit_load', body=None):
    """Why the call-free loop [head, back] (instruction indices; back is its back-edge) needs the compiler barrier, or
    0 (options.loop_barrier_scope). Its ways out are its conditional branches, its computed branches and its returns;
    the registers those decide on (and, when a condition reads the flags, the registers of every flag-setting
    instruction in the loop, general or vector) are followed backwards through the loop to a fixed point. A load among
    them at an address the loop does not move ('load_invariant', 'load_sp': the compiler may hoist it) needs the
    barrier; with scope 'wait' only when the loop could then wait for ever or waits without doing work: its exit
    depends on nothing else that changes from pass to pass ('..._pure'), or the loop stores nothing ('..._nostore', a
    spin with a pass limit). Anything not followed needs it too: a patched or spanned word, inline asm, a runtime call,
    a helper that writes vector registers unseen."""
    body = range(head, back + 1) if body is None else body
    want, flag_conds = set(), False
    for i in body:
        ins, a = insns[i], entry + 4 * i
        if ins.kind not in ('op', 'b', 'bcond', 'ret', 'br'):
            return 'kind_' + ins.kind
        if a in patched or any(s <= a < e for s, (_, e) in spanned.items()):
            return 'patched'
        if ins.kind == 'br':   # a jump table: its index register decides where the loop goes
            want |= set(refs_all(str(ins.target)))
        elif ins.kind == 'bcond':
            want |= set(refs_all(ins.cond))
            if flags.effect(ins.cond)[0]:
                flag_conds = True
            if LOAD.search(ins.cond) or VHELPER.search(ins.cond) or UNTRACKED.search(ins.cond):
                return 'cond_untracked'
    if flag_conds:
        for i in body:
            ins = insns[i]
            if ins.kind == 'op' and ins.code and flags.effect(ins.code)[1]:
                if VHELPER.search(ins.code):
                    return 'untracked'   # compares registers named by number: not followed
                want |= set(refs_all(ins.code))
    # What the loop changes from one pass to the next, as the compiler sees it: start from every register the loop
    # writes and drop one when each of its writes reads only invariant registers, constants, or memory at an invariant
    # address (a load the compiler may assume repeats). A helper writing vector registers unseen makes this unknown.
    defs = {}
    stores = False
    for i in body:
        ins = insns[i]
        if ins.kind == 'op' and ins.code:
            if VHELPER.search(ins.code) and set(refs_all(ins.code)) & want or UNTRACKED.search(ins.code):
                return 'untracked'
            stores = stores or bool(STORE.search(ins.code))
            for r in written_all(ins.code):
                defs.setdefault(r, []).append(ins.code)
    variant = set(defs)
    changed = True
    while changed:
        changed = False
        for r in list(variant):
            if all(not reads_of(code) & variant for code in defs[r]):
                variant.discard(r)
                changed = True
    found = None
    changed = True
    while changed:
        changed = False
        for i in body:
            ins = insns[i]
            if ins.kind != 'op' or not ins.code:
                continue
            w = written_all(ins.code)
            if not w & want:
                continue
            if VHELPER.search(ins.code):
                return 'untracked'
            if LOAD.search(ins.code):
                ea = EA.search(ins.code)
                if not ea:
                    return 'load_no_ea'
                if not set(refs_all(ea.group(1))) & variant:   # the same address every pass: hoistable
                    found = found or ('load_sp' if 'c->sp' in ea.group(1) else 'load_invariant')
                continue   # the loaded value: nothing further back feeds it
            new = set(refs_all(ins.code)) - want
            if new:
                want |= new
                changed = True
    # A helper writes vector registers the text does not show: when the exit depends on any, do not trust the slice.
    if any(r >= V0 for r in want) and any(insns[i].kind == 'op' and insns[i].code and VHELPER.search(insns[i].code)
                                          for i in body):
        return 'untracked'
    if not found:
        return 0
    if scope == 'exit_load':
        return found
    if not want & variant:
        return found + '_pure'
    return found + '_nostore' if not stores else 0


TERMINATORS = ('b', 'br', 'ret', 'trap')
MUSTTAIL = '__attribute__((musttail)) return'
# options.setjmp = 'callsite' (DKB): imports that return twice. A call to one gets a host setjmp in the calling
# function's frame, armed by rt_setjmp_arm (DKB runtime/hostfn.c): the runtime's longjmp (HOST_OVERRIDE there)
# restores the guest registers and longjmps to it, so execution goes on after the call with the host frames above it
# unwound. The lifted guest longjmp would `br x30` into the middle of the caller instead, which rt_dispatch cannot
# enter. The CRT's setjmp: __builtin_setjmp restores no callee-saved register on Win64 (DKB runtime/kernel.c,
# exit_now).
SETJMP = frozenset({'setjmp', '_setjmp', '__setjmp'})
# options.setjmp = 'owner' (Orbitals): the setjmp entry points whose callers become setjmp owners.
SETJMP_NAMES = frozenset({'setjmp', '_setjmp', '__setjmp', 'sigsetjmp'})

# Estimated bytes of C per instruction, by class, for chunking (estimate_sizes()).
# Least squares over every function of main, subsdk0 and sdk (TotK 1.2.1) gives 62 / 75 / 48 bytes per instruction,
# 38 per function and 4.5 per instruction of a function with a `br` (switches; the all-label fallback costs about 60
# per instruction but is rare); the median error per function is 7 %.
EST_INT = 62
EST_SIMD = 75
EST_SIMD_LDST = 48
EST_FN = 38          # per function: signature, FN_ENTER, closing brace
EST_BR_LABELS = 10   # per instruction of a function with a `br`: switch cases, or labels if it falls back


def fname(a):
    return f'f_{a:x}'


def header(what, opt):
    return f'// {opt.marker}: {what}, generated by {opt.tool_name}/gen.py from game code. Do not edit or commit.\n'


# ------------------------------------------------------------------------------------------------ discovery

def _sext(v, n):
    v = v.astype(np.int64)
    return np.where(v & (1 << (n - 1)), v - (1 << n), v)


def discover(mod, opt=None):
    """Function starts of mod as a sorted int64 array of word indices into mod.words, plus discovery statistics."""
    opt = opt or Options()
    w = mod.words
    n = len(w)

    def idx(mask):
        return np.flatnonzero(mask).astype(np.int64)

    seeds = (np.asarray(mod.seeds(), dtype=np.int64) - mod.lo) >> 2

    # B and BL: imm26. BL targets are function starts; B targets join the fixpoint below.
    b_all = idx((w & 0x7C000000) == 0x14000000)
    imm = _sext(w[b_all] & 0x03FFFFFF, 26)
    is_bl = (w[b_all] >> 31).astype(bool)
    bl_tgt = b_all[is_bl] + imm[is_bl]
    br_src, br_tgt = [b_all[~is_bl]], [b_all[~is_bl] + imm[~is_bl]]
    # B.cond (the lifter accepts o1 = 1 too), CBZ/CBNZ: imm19 at bit 5. TBZ/TBNZ: imm14 at bit 5.
    for mask, val, nb in ((0xFE000010, 0x54000000, 19), (0x7E000000, 0x34000000, 19), (0x7E000000, 0x36000000, 14)):
        s = idx((w & mask) == val)
        br_src.append(s)
        br_tgt.append(s + _sext((w[s] >> 5) & ((1 << nb) - 1), nb))
    br_src, br_tgt = np.concatenate(br_src), np.concatenate(br_tgt)
    ok = (br_tgt >= 0) & (br_tgt < n)
    br_src, br_tgt = br_src[ok], br_tgt[ok]

    # ADR: pc + imm21. ADRP: page + (imm21 << 12), then ADD (imm, 64-bit, unshifted) of the same register within
    # 8 instructions. Targets must be aligned and in .text.
    def imm21(s):
        v = w[s]
        return _sext(((v >> 5) & 0x7FFFF) << 2 | ((v >> 29) & 3), 21)

    pc0 = np.int64(mod.lo)
    adr = idx((w & 0x9F000000) == 0x10000000)
    # Clang's jump tables add a table entry to an ADR anchor, the first case block, then `br`. That anchor is not a
    # function (it would split the switch): an ADR with a `br` in the next 16 instructions is not a seed, nor is one
    # whose register is the base of an ADD (shifted or extended register) in the next 4 instructions
    # (`adr xA, L; ldrb wO, [..]; add xA, xA, wO, lsl #2`), however far the scheduler moved the `br`.
    br = idx((w & 0xFFFFFC1F) == 0xD61F0000)
    nxt = np.searchsorted(br, adr)
    has_br = nxt < len(br)
    near = np.zeros(len(adr), dtype=bool)
    near[has_br] = br[nxt[has_br]] - adr[has_br] <= 16
    rd = w[adr] & 31
    for k in range(1, 5):
        x = w[np.minimum(adr + k, n - 1)]
        near |= (((x & 0xFF200000) == 0x8B000000) | ((x & 0xFFE00000) == 0x8B200000)) & (((x >> 5) & 31) == rd)
    adr = adr[~near]
    adr_bytes = pc0 + adr * 4 + imm21(adr)
    is_adrp = (w & 0x9F000000) == 0x90000000
    add = idx((w & 0xFFC00000) == 0x91000000)
    rn = ((w[add] >> 5) & 31).astype(np.int64)
    found = np.full(len(add), -1, dtype=np.int64)
    # options.adrp_clobber_check (Orbitals): an instruction between the two that writes the register (data
    # processing, or a load) ends the search: in `adrp x12, P; add x12, x10, x11; add x12, x12, #0x10` the last add is
    # not P + 0x10. Taken as one, it made a function start in the middle of Orbitals' main+0x35b1c0, whose switch then
    # lost three of its four cases (Orbitals issue #40: "no function at guest pc main+0x35bdf8").
    clobber = opt.adrp_clobber_check
    if clobber:
        dp = ((w & 0x1C000000) == 0x10000000) | ((w & 0x0E000000) == 0x0A000000)
        load = ((w & 0x0A000000) == 0x08000000) & ((w >> 22) & 1 == 1)
        writes = (dp | load) & ~is_adrp
        clobbered = np.zeros(len(add), dtype=bool)
    for k in range(1, 9):
        p = add - k
        cand = (found < 0) & (p >= 0)
        if clobber:
            cand &= ~clobbered
        pc = np.where(cand, p, 0)
        if clobber:
            same = (w[pc] & 31).astype(np.int64) == rn
            hit_k = cand & is_adrp[pc] & same
            found[hit_k] = p[hit_k]
            clobbered |= cand & ~hit_k & writes[pc] & same
        else:
            cand &= is_adrp[pc] & ((w[pc] & 31).astype(np.int64) == rn)
            found[cand] = p[cand]
    hit = found >= 0
    p = found[hit]
    page = ((pc0 + p * 4) & ~np.int64(0xFFF)) + (imm21(p) << 12)
    add_bytes = page + ((w[add[hit]] >> 10) & 0xFFF).astype(np.int64)
    mat = np.concatenate([adr_bytes, add_bytes])
    mat = mat[(mat >= mod.lo) & (mat < mod.hi) & (mat % 4 == 0)]
    mat = (mat - pc0) >> 2

    bl_tgt = bl_tgt[(bl_tgt >= 0) & (bl_tgt < n)]
    found_starts = [seeds, bl_tgt, mat]
    if opt.padded_starts:
        # An instruction right after padding (a zero word, `udf #0`, the linker's fill between functions): code never
        # falls through a `udf`, so the word after it is only entered by a jump to it, a function whose address the
        # steps above do not see. Orbitals (Unreal) calls such functions through C++ member-function pointers
        # `{ptr, adj}` it reads from objects (`blr` at main+0x122b98c): main+0x4137a50 (a PACIBSP prologue) and
        # main+0x4101cb0 (a leaf thunk, `ldr; ldr; ldr; br x1`, no prologue at all), each "no function at guest pc
        # ...: not a function start" until found here. In Orbitals' main every such word is 16-byte aligned.
        pad = (w != 0)
        pad[1:] &= w[:-1] == 0
        pad[0] = False
        pro = idx(pad)
        found_starts.append(pro)
    starts = np.unique(np.concatenate(found_starts))
    stats = {'seeds': int(len(seeds)), 'bl_targets': int(len(np.unique(bl_tgt))),
             'materialised_targets': int(len(np.unique(mat)))}
    if opt.padded_starts:
        stats['padded_starts'] = int(len(pro))
        stats['padded_starts_new'] = int(len(np.setdiff1d(pro, np.concatenate([seeds, bl_tgt, mat]))))
    stats['initial_starts'] = int(len(starts))

    rounds = 0
    while True:
        rounds += 1
        f = np.searchsorted(starts, br_src, side='right') - 1
        live = f >= 0
        f = np.where(live, f, 0)
        lo = starts[f]
        hi = np.where(f + 1 < len(starts), starts[np.minimum(f + 1, len(starts) - 1)], n)
        out = live & ((br_tgt < lo) | (br_tgt >= hi))
        new = np.setdiff1d(br_tgt[out], starts, assume_unique=False)
        if not len(new):
            break
        starts = np.union1d(starts, new)
    stats['rounds'] = rounds
    stats['functions'] = int(len(starts))
    return starts, stats


def estimate_sizes(mod, starts):
    """Estimated bytes of C per function (for chunking only; the manifest records the real sizes)."""
    w = mod.words
    cost = np.full(len(w), EST_INT, dtype=np.int64)
    cost[(w & 0x0E000000) == 0x0E000000] = EST_SIMD                    # FP/AdvSIMD data processing
    cost[((w & 0x0A000000) == 0x08000000) & (((w >> 26) & 1) == 1)] = EST_SIMD_LDST  # FP/SIMD load/store
    has_br = np.zeros(len(w), dtype=np.int64)
    has_br[np.flatnonzero((w & 0xFFFFFC1F) == 0xD61F0000)] = 1           # BR Xn
    csum = np.concatenate([[0], np.cumsum(cost)])
    bsum = np.concatenate([[0], np.cumsum(has_br)])
    ends = np.append(starts[1:], len(w))
    size = csum[ends] - csum[starts] + EST_FN
    with_br = (bsum[ends] - bsum[starts]) > 0
    size[with_br] += (ends[with_br] - starts[with_br]) * EST_BR_LABELS
    return size


def partition(est, max_fns, max_bytes, big_fn):
    """Contiguous [i0, i1) function ranges: at most max_fns functions and about max_bytes of C each; a function
    estimated above big_fn gets a file of its own so large functions compile in parallel."""
    chunks, i0, size = [], 0, 0
    for i, s in enumerate(est.tolist()):
        if s > big_fn:
            if i > i0:
                chunks.append((i0, i))
            chunks.append((i, i + 1))
            i0, size = i + 1, 0
            continue
        if i > i0 and (i - i0 >= max_fns or size + s > max_bytes):
            chunks.append((i0, i))
            i0, size = i, 0
        size += s
    if len(est) > i0:
        chunks.append((i0, len(est)))
    return chunks


def setjmp_owners(mod, starts):
    """options.setjmp = 'owner': function starts (absolute) of mod that call setjmp: through a PLT stub of an imported
    setjmp, or directly an exported one. They get a host setjmp point of their own (Orbitals runtime/cpu/sjlj.c) so
    that a guest longjmp can come back into them. starts: sorted absolute function starts."""
    n = mod.nso
    names = {mod.base + off: n.syms[sym][0] for off, typ, sym, _ in n.relocs
             if typ in (nso.R_AARCH64_JUMP_SLOT, nso.R_AARCH64_GLOB_DAT) and sym}
    w = mod.words.astype(np.int64)
    pcs = mod.lo + 4 * np.arange(len(w), dtype=np.int64)
    # PLT stub: ADRP x16, P; LDR x17, [x16, #o]; ADD x16, x16, #o; BR x17. Its GOT slot is P + o.
    m = np.flatnonzero(((w[:-3] & 0x9F00001F) == 0x90000010) & ((w[1:-2] & 0xFFC003FF) == 0xF9400211)
                       & ((w[2:-1] & 0xFFC003FF) == 0x91000210) & (w[3:] == 0xD61F0220))
    page = (pcs[m] & ~0xFFF) + (_sext(((w[m] >> 5) & 0x7FFFF) << 2 | ((w[m] >> 29) & 3), 21) << 12)
    got = page + (((w[m + 1] >> 10) & 0xFFF) << 3)
    targets = {int(a) for a, g in zip(pcs[m], got) if names.get(int(g)) in SETJMP_NAMES}
    targets |= {mod.base + value for name, info, shndx, value, _ in n.syms
                if shndx and (info & 0xF) == 2 and name in SETJMP_NAMES}
    if not targets:
        return set()
    bl = np.flatnonzero((w & 0xFC000000) == 0x94000000)
    tgt = pcs[bl] + 4 * _sext(w[bl] & 0x03FFFFFF, 26)
    sites = pcs[bl][np.isin(tgt, np.fromiter(targets, dtype=np.int64))]
    i = np.searchsorted(starts, sites, side='right') - 1
    return {int(starts[k]) for k in i[i >= 0]}


# ------------------------------------------------------------------------------------------------ emission

class Emitter:
    """C for the functions of one module. starts is the set of every function start of the module."""

    def __init__(self, mod, starts, patched=None, opt=None, spins=None, guards=None, spanned=None, hooks=None,
                 played=None, inline_keep=None):
        self.mod = mod
        self.opt = opt = opt or Options()
        self.hooks = hooks or {}
        self.sdk_libc = {mod.base + off: name for name, info, section, off, _ in mod.nso.syms
                         if name in SDK_LIBC and section and info & 0xf == 2} if mod.name == 'sdk' else {}
        self.guards = guards or {}     # {address: (set index, target, kind, register, action)} (patches.py `guard`)
        self.starts = starts
        self.patched = patched or {}   # {address: (set index, [replacement words])} (cradlelift/patches.py)
        self.spins = spins or {}       # {spin wait back-edge: its head} (patches.py `spin`)
        self.spanned = spanned or {}   # {span start: (set index, span end)} (skipped whole when the set is on)
        self.reg_locals = opt.reg_locals   # cradlelift/regs.py: registers per function in C locals
        self.played = played             # module offsets, or None to allow locals in every function
        self.inline_keep = inline_keep   # module offsets, or None for a module without observations
        self.kept = regs.CALLEE_SAVED if opt.callee_saved_trust else frozenset()   # not reloaded after a call
        # options.abi = 'pinned': the registers passed as arguments (regs.py "Pinned ABI"); () for the C convention
        self.pin = tuple(regs.PIN_ORDER[:opt.abi_regs]) if opt.abi == 'pinned' else ()
        self.uses_patches = False
        self.uses_guards = False
        self.uses_setjmp = False
        self.setjmp_stubs = mod.import_stubs(SETJMP) if opt.setjmp == 'callsite' else set()   # PLT stubs of setjmp
        self.sj_owners = (setjmp_owners(mod, np.fromiter(sorted(starts), dtype=np.int64))
                          if opt.setjmp == 'owner' else set())
        self.stats = Counter()
        self.unsupported = Counter()

    def scan(self, insns, entry, end):
        """Labels and jump tables of one function: {pc: sorted targets} for resolved tables, 'all' for an
        unresolved computed br."""
        mod, labels, tables = self.mod, set(), {}
        for i, ins in enumerate(insns):
            k = ins.kind
            if k in ('b', 'bcond'):
                if entry <= ins.target < end:
                    labels.add(ins.target)
            elif k == 'br':
                a = entry + 4 * i
                jt = jumptables.resolve(mod, a, entry, end)
                if jt:
                    tables[a] = jt
                    labels.update(jt)
                    self.stats['jump_tables'] += 1
                    self.stats['jump_table_targets'] += len(jt)
                elif jumptables.is_computed(mod, a, entry):
                    tables[a] = 'all'
                    self.stats['all_label_fallbacks'] += 1
                else:
                    self.stats['br_dispatch'] += 1
            elif k == 'trap':
                self.stats['traps'] += 1
                c = ins.code
                if c.startswith('rt_udf') and '/*' in c:
                    self.stats['unsupported'] += 1
                    msg = c[c.index('/*') + 2:c.rindex('*/')].strip()
                    self.unsupported[re.sub(r'\b[0-9a-f]{8}\b', '', msg).strip()] += 1
            elif k == 'asm':
                raise ValueError(f'{entry + 4 * i:#x}: asm instruction from the portable lifter')
        return labels, tables

    def replacements(self, a):
        """Lifted replacement words of the patched site a."""
        return [self.mod.lifter.lift(w, a) for w in self.patched[a][1]]

    @staticmethod
    def flow(insns, entry, end, tables):
        """Successors of each instruction inside the function [entry, end). Index len(insns) stands for falling
        through into the next function and has none."""
        def idx(t):
            return [(t - entry) // 4] if entry <= t < end else []

        succ = []
        for i, ins in enumerate(insns):
            k = ins.kind
            if k in ('op', 'bl', 'blr'):
                succ.append([i + 1])
            elif k == 'b':
                succ.append(idx(ins.target))
            elif k == 'bcond':
                succ.append(idx(ins.target) + [i + 1])
            elif k == 'br':
                jt = tables.get(entry + 4 * i)
                succ.append([t for x in jt for t in idx(x)] if jt and jt != 'all' else [])
            else:   # ret, trap
                succ.append([])
        succ.append([])
        return succ

    def flag_plan(self, insns, entry, end, tables, succ):
        """cradlelift/flags.py plan for the function: each instruction's flag use over the flow succ (flow())."""
        n = len(insns)
        calls, effects, exits = set(), [], {n}
        for i, ins in enumerate(insns):
            k, a = ins.kind, entry + 4 * i
            if k in ('bl', 'blr'):
                calls.add(i)
            elif k in ('b', 'bcond') and not entry <= ins.target < end:
                exits.add(i)
            elif k == 'br':
                exits.add(i)   # through rt_dispatch, also a table's default
            if a in self.patched:
                effects.append(self.patched_effect(ins, a))
                if any(r.kind == 'bl' for r in self.replacements(a)):
                    calls.add(i)
            else:
                effects.append(flags.effect(ins.cond if k == 'bcond' else ins.code or ''))
        effects.append((False, None))
        # Functions that execute MSR FPCR (rt_fpcr_sync) may change MXCSR.DAZ between FCMP and its consumer; keep
        # packed FCMP flags in those rare functions.
        lazy_fcmp = self.opt.lazy_fcmp and not any(ins.code and 'rt_fpcr_sync' in ins.code for ins in insns)
        return flags.plan(effects, succ, calls, exits, lazy_fcmp=lazy_fcmp)

    def patched_effect(self, ins, a):
        """Flag effect of a patched site: both alternatives must have the same one, in at most one word each."""
        alts = []
        for words in ([ins], self.replacements(a)):
            fx = [flags.effect(w.code or '') for w in words if w.kind == 'op']
            fx = [e for e in fx if e[0] or e[1]]
            if len(fx) > 1:
                raise patches.PatchError(f'{a:#x}: several flag-using words in one alternative')
            alts.append(fx[0] if fx else (False, None))
        if alts[0][1] != alts[1][1]:
            raise patches.PatchError(f'{a:#x}: the alternatives write different flags ({alts[0][1]}, {alts[1][1]})')
        if (alts[0][1] or alts[0][0] or alts[1][0]) and ins.kind == 'bl':
            raise patches.PatchError(f'{a:#x}: a patched call that uses flags')
        return alts[0][0] or alts[1][0], alts[0][1]

    def check_span(self, s, se, insns, entry, end, tables):
        """A span the switch skips whole: its words lift as usual inside if (!switch), so the function's control
        flow, labels and jump tables stay the original's. Entries into the span must be impossible with the switch
        on: its head is fall-through only, and an outside branch into its interior is allowed only when the source
        is itself unreachable without the span (a re-entry from the span's own early exit, like a timer block's
        mode check rejoining its tail)."""
        nins = len(insns)
        if not (entry <= s and se <= end):
            raise patches.PatchError(f'{s:#x}: span ends at {se:#x}, outside this function')
        si, se_i = (s - entry) // 4, (se - entry) // 4
        targets = {}   # branch source index: target indices in this function
        for i, ins in enumerate(insns):
            tgts = []
            if ins.kind in ('b', 'bcond'):
                tgts = [ins.target]
            elif ins.kind == 'br':
                jt = tables.get(entry + 4 * i)
                if jt == 'all':
                    raise patches.PatchError(f'{s:#x}: an unresolved computed branch with the span')
                tgts = [t for t in (jt or []) if entry <= t < end]
            targets[i] = [(t - entry) // 4 for t in tgts if entry <= t < end]
        for i, ins in enumerate(insns):
            a = entry + 4 * i
            if a in self.patched and s <= a < se:
                raise patches.PatchError(f'{a:#x}: a site inside the span at {s:#x}')
            for t in targets[i]:
                if not (s <= entry + 4 * t < se and not (si <= i < se_i)):
                    continue
                if entry + 4 * t == s:
                    raise patches.PatchError(f'{a:#x}: outside branch to the span head at {s:#x}')
                # a re-entry: allowed only when the source is unreachable without the span, walking
                # its predecessors back (through the span is gated; the function entry is not)
                ok, todo, back = True, [i], set()
                while todo:
                    j = todo.pop()
                    if j in back:
                        continue
                    back.add(j)
                    if si <= j < se_i:
                        continue   # through the span: gated
                    if j == 0:
                        ok = False   # function entry reaches it without the span
                        break
                    preds = [p for p in range(nins) if j in targets.get(p, [])]
                    pj = j - 1
                    if pj >= 0 and insns[pj].kind not in ('b', 'br', 'ret', 'trap'):
                        preds.append(pj)   # falls through from the previous instruction
                    if not preds:
                        ok = False
                        break
                    todo.extend(preds)
                if not ok:
                    raise patches.PatchError(f'{a:#x}: outside branch into the span at {s:#x}')
        self.stats['spans'] += 1

    def dirty_marks_plan(self, insns, entry, end, labels, guards, succ=None):
        """options.dirty_marks_skip 'frame' and dirty_marks_group: {instruction index: its C with marks dropped or
        shared} for the function [entry, end). Patched, guarded and spanned words keep what the lifter gave them."""
        opt, out = self.opt, {}

        def special(a):
            return a in self.patched or a in guards or any(s <= a < e for s, (_, e) in self.spanned.items())

        code = {i: ins.code for i, ins in enumerate(insns) if ins.kind == 'op' and ins.code}
        if opt.dirty_marks_skip == 'frame' and succ is not None and insns:
            # Forward dataflow over the CFG: X29 is a frame pointer at instruction i iff every path from function
            # entry reaches i with X29 set by `add x29, sp, #imm` (FRAME_SET) and not overwritten since (e.g. by
            # epilogue `ldp x29, x30, [sp]` or a general-purpose write). Starts False at entry so leaf functions
            # that never set X29 keep their marks.
            n = len(insns)
            in_fp = [None] * n
            in_fp[0] = False
            work = [0]
            while work:
                i = work.pop()
                cur = in_fp[i]
                a = entry + 4 * i
                if any(s <= a < e for s, (_, e) in self.spanned.items()):
                    nxt = False
                elif a in self.patched:
                    c = code.get(i, '')
                    rep = self.replacement_text(a)
                    if FRAME_SET.match(c) and FRAME_SET.match(rep):
                        nxt = True
                    elif 29 in regs.written(c) or 29 in regs.written(rep):
                        nxt = False
                    else:
                        nxt = cur
                elif insns[i].kind == 'op':
                    c = code.get(i, '')
                    if FRAME_SET.match(c):
                        nxt = True
                    elif 29 in regs.written(c):
                        nxt = False
                    else:
                        nxt = cur
                else:
                    nxt = cur
                for edge, s_idx in enumerate(succ[i]):
                    if s_idx >= n:   # falls through into the next function: not this one's frame
                        continue
                    # The guard edge is appended last and skips the instruction.
                    incoming = cur if a in guards and edge == len(succ[i]) - 1 else nxt
                    merged = incoming if in_fp[s_idx] is None else in_fp[s_idx] and incoming
                    if merged != in_fp[s_idx]:
                        in_fp[s_idx] = merged
                        work.append(s_idx)
            for i, c in code.items():
                if in_fp[i] is not True or 'RT_PRESTORE(ea, ' not in c or special(entry + 4 * i):
                    continue
                ea = EA_BASE.search(c)
                block = insns[i].sem
                if not ea or ea[1] != '29' or not isinstance(block, Block):
                    continue
                prestore = block.items[1]
                if isinstance(prestore, Prestore) and isinstance(prestore.body, Seq):
                    stores = Seq(s for s in prestore.body.items if not isinstance(s, Mark))
                    out[i] = Block([block.items[0], stores, *block.items[2:]]).s
                    self.stats['dirty_marks_frame'] += 1
        if not opt.dirty_marks_group:
            return out
        groups = {}   # base register: [(index, lo, hi)]

        def flush(r):
            g = groups.pop(r, None)
            if not g or len(g) < 2:
                return
            lo, hi = min(x[1] for x in g), max(x[2] for x in g)
            if hi - lo > 4096:
                return
            for i, _, _ in g:
                out[i] = MARK_EA.sub('', out.get(i, code[i]), count=1)
            off = f'+ {lo:#x}ull' if lo >= 0 else f'- {-lo:#x}ull'
            last = g[-1][0]
            out[last] += f' RT_MARK(c->x[{r}] {off}, {hi - lo});'
            self.stats['dirty_mark_groups'] += 1
            self.stats['dirty_marks_grouped'] += len(g)

        def flush_all():
            for r in list(groups):
                flush(r)

        for i, ins in enumerate(insns):
            a = entry + 4 * i
            if a in labels or ins.kind != 'op' or special(a):
                flush_all()
                continue
            c = out.get(i, code.get(i, ''))
            if not c:
                continue
            if any(call not in MARK_GROUP_CALLS for call in C_CALL.findall(c)):
                flush_all()
                continue
            w = written_all(c)
            for r in [r for r in groups if r in w]:
                flush(r)
            m, ea = MARK_EA.search(c), EA_BASE.search(c)
            if not m or c.count('RT_MARK(') != 1 or not ea or int(ea.group(1)) in w:
                continue
            r = int(ea.group(1))
            off = 0 if not ea.group(2) else int(ea.group(3).removesuffix('ull'), 0) * (1 if ea.group(2) == '+' else -1)
            groups.setdefault(r, []).append((i, off, off + int(m.group(1))))
        flush_all()
        return out

    def fast_fp_regions(self, insns, entry, labels, guards):
        """options.fast_fp: {first index: (last index, number of fast ops)} of the runs of the function lifted twice
        (rt/simd.h "fast float regions"): straight runs of plain instructions, none a label after the first, a patched,
        guarded or spanned word, a flag reader or writer, or an instruction calling anything but FF_PURE, holding at
        least fast_fp_min single-precision operations FF_SCALAR / FF_VECTOR make fast."""
        out, run = {}, []

        def flush():
            n = sum(len(FF_SCALAR.findall(insns[i].code)) + len(FF_VECTOR.findall(insns[i].code)) for i in run)
            if run and n >= self.opt.fast_fp_min:
                out[run[0]] = (run[-1], n)
            del run[:]

        for i, ins in enumerate(insns):
            a = entry + 4 * i
            c = ins.code or ''
            ok = (ins.kind == 'op' and c and a not in self.patched and a not in guards and
                  not any(s <= a < e for s, (_, e) in self.spanned.items()) and flags.effect(c) == (False, None) and
                  not any(b in c for b in FF_BAD) and all(f in FF_PURE for f in C_CALL.findall(c)) and
                  # every FP operation of it one the fast copy makes a host instruction
                  sum(f in ('fp_op_s', 'op_s', 'fp_fma_s', 'SV_FOP_S') for f in C_CALL.findall(c)) ==
                  len(FF_SCALAR.findall(c)) + len(FF_VECTOR.findall(c)))
            if not ok or (a in labels and run):
                flush()
            if ok:
                run.append(i)
        flush()
        return out

    def mirror_store_runs(self, insns, entry, labels, guards, marked):
        """Reserve and mark a short contiguous run of plain stores with no intervening memory access."""
        out = {}
        if not self.opt.dirty_marks or self.opt.dirty_marks_group:
            return out
        run, base, lo, hi = [], '', 0, 0

        def flush():
            if len(run) > 1:
                addr = f'{base} {"+" if lo >= 0 else "-"} {abs(lo):#x}ull'
                for i, text in run:
                    out[i] = text
                start, end = run[0][0], run[-1][0]
                out[start] = f'RT_PRESTORE({addr}, {hi - lo}, {out[start]}'
                out[end] += f' RT_MARK({addr}, {hi - lo}););'
            run.clear()

        for i, ins in enumerate(insns):
            a = entry + 4 * i
            if a in labels or a in guards or a in self.patched or any(s <= a < end for s, (_, end) in self.spanned.items()):
                flush()
                continue
            text = marked.get(i, ins.code or '')
            match = PLAIN_PRESTORE.fullmatch(text) if ins.kind == 'op' else None
            if not match:
                assign = PLAIN_REG_ASSIGN.fullmatch(ins.code or '') if ins.kind == 'op' else None
                if run and i - run[0][0] < 8 and assign and assign[1] != base and not PLAIN_REG_TOKEN.sub('', assign[2]):
                    continue
                flush()
                continue
            reg, sign, imm, size, stores = match.groups()
            offset = int(imm.removesuffix('ull'), 0) * (-1 if sign == '-' else 1)
            end = offset + int(size)
            if run and (reg != base or i - run[0][0] >= 8 or offset > hi or end < lo or max(end, hi) - min(offset, lo) > 128):
                flush()
            if run:
                lo, hi = min(lo, offset), max(hi, end)
            else:
                base, lo, hi = reg, offset, end
            run.append((i, f'{{ uint64_t ea = {reg} {sign} {imm}; {stores}}}'))
        flush()
        return out

    def fast_fp_text(self, insns, entry, i0, i1):
        """The fast copy of the region [i0, i1] and the jump over the exact copy after it (fast_fp_regions)."""
        exact = [insns[i].code for i in range(i0, i1 + 1)]
        fast = ' '.join(FF_VECTOR.sub(lambda m: f'SV_FF_S({m.group(1)},',
                                      FF_SCALAR.sub(lambda m: f'ff_{m.group(1) or "fp_fma_s"}(c, ' + (
                                          f'{m.group(2)},' if m.group(2) else ''), c)) for c in exact)
        xs = sorted({r for c in exact for r in regs.refs(c)})
        # vector registers a region's FP/SIMD words name (Rd, Rn, Rm, Ra) plus any c->v[N] / V*(N) in lifted C
        # (catches implicit registers of multi-register LD1/LD2/LD3/LD4 as well as helper args like fp_fma_s).
        vs = sorted(
            {(self.mod.word(entry + 4 * i) >> s) & 31 for i in range(i0, i1 + 1) for s in (0, 5, 10, 16)
             if (self.mod.word(entry + 4 * i) >> 25) & 7 == 7 or (self.mod.word(entry + 4 * i) >> 26) & 1} |
            {int(m.group(1) or m.group(2)) for c in exact for m in VREF.finditer(c)})
        save = ''.join(f'const uint64_t ffx{r} = {regs.cpu(r)}; ' for r in xs) + \
            ''.join(f'const u128 ffv{r} = c->v[{r}]; ' for r in vs) + 'const uint64_t ffsr = c->fpsr; '
        restore = ''.join(f'{regs.cpu(r)} = ffx{r}; ' for r in xs) + ''.join(f'c->v[{r}] = ffv{r}; ' for r in vs) + \
            'c->fpsr = ffsr;'
        label = f'L_ff_{entry + 4 * i0:x}'
        return (f'    {{ if (RT_FF_ON(c)) {{ {save}rt_ff_state ffm = rt_ff_begin(c); {fast} '
                f'if (__builtin_expect(rt_ff_end(c, ffm), 1)) goto {label}; {restore} }}', f'    {label}:; }}')

    def replacement_text(self, a):
        return ' '.join(r.code or '' for r in self.replacements(a))

    def function(self, entry, end):
        """(lines of C, referenced function starts) for the guest function [entry, end)."""
        mod, starts, opt = self.mod, self.starts, self.opt
        insns = [mod.lift(a) for a in range(entry, end, 4)]
        labels, tables = self.scan(insns, entry, end)
        refs = set()
        # options.setjmp = 'owner': a setjmp caller is re-entered at the setjmp's return address after a guest longjmp
        # (Orbitals runtime/cpu/sjlj.c), so it is built like a function with an unresolved computed br: every
        # instruction a label.
        sj_owner = entry in self.sj_owners
        all_labels = 'all' in tables.values() or sj_owner
        if sj_owner:
            self.stats['setjmp_owners'] += 1
        if all_labels:
            labels = set(range(entry, end, 4))
        guards = {a: g for a, g in self.guards.items() if entry <= a < end}
        for a, (_, t, _, _, _) in guards.items():
            if not entry <= t < end:
                raise patches.PatchError(f'{a:#x}: guard target {t:#x} outside the function {entry:#x}-{end:#x}')
            # The guard's edge leaves before the instruction runs, but the flow keeps it as an edge of that instruction
            # (state after it): safe only when the instruction changes no flags, makes no call (except a bl, below) and
            # does not escape.
            g = insns[(a - entry) // 4]
            # A bl is allowed: the check runs before the call, so the branch skips it with x30 untouched and the
            # registers still in their locals (the call spills them only after the check passes).
            if a in self.patched or g.kind not in ('op', 'bl') or (g.kind == 'op' and (
                    flags.effect(g.code or '')[1] or regs.ESCAPE.search(g.code or ''))):
                raise patches.PatchError(f'{a:#x}: a guard needs an unpatched op that writes no flags and does not '
                                         f'escape, or a bl, not a {g.kind}: {g.code}')
            labels.add(t)
        # An unresolved computed br re-enters the function through fb_<entry>, a C function of its own, which local
        # flags would not survive; such functions keep NZCV in c->nzcv.
        # The same holds for registers in locals (cradlelift/regs.py): fb_<entry> keeps them in the Cpu too.
        reg_count = self.reg_locals if self.played is None or entry - mod.base in self.played else 0
        local = not all_labels
        reg_local = local and bool(reg_count or self.pin)
        spill, reload, reload_call = (regs.SPILL, regs.RELOAD, regs.RELOAD_CALL) if reg_local else ('', '', '')
        # options.abi = 'pinned' (regs.py "Pinned ABI"): calls and tail calls pass the pinned registers as arguments
        # and spill only the other locals, a return stores the pinned caller-saved ones but X0, which it returns. A
        # function without locals works on the Cpu: it passes the pinned registers from there, and puts the pinned
        # callee-saved ones back after a call (a callee may leave a value there it later changed back).
        pinned = bool(self.pin)
        dispatch = 'rt_dispatch_p' if pinned else 'rt_dispatch'
        if pinned:
            spill_call, spill_ret = (regs.SPILL_CALL, regs.SPILL_RET) if local else ('', '')
            args = regs.ARGS if local else 'RT_PIN_ARGS(c)'
        else:
            spill_call = spill_ret = spill

        def tail(fn):
            return f'{MUSTTAIL} {fn}(c, {args});' if pinned else f'{MUSTTAIL} {fn}(c);'

        def callx(fn, ra=None):
            """A call that returns: its X0 is the value under the pinned ABI, and a pinned X30 is set to the return address
            ra after it (regs.KEEP_PIN)."""
            if not pinned:
                return f'{fn}(c);'
            if local:
                return f'c->x[0] = {fn}(c, {args});' + (f' c->x[30] = {hx(ra)};' if ra is not None and 30 in self.pin
                                                         else '')
            return f'{{ RT_PIN_KS_SAVE(c); c->x[0] = {fn}(c, {args}); RT_PIN_KS_RESTORE(c); }}'
        succ = self.flow(insns, entry, end, tables) if local else None
        if succ is not None:
            for a, (_, t, _, _, _) in guards.items():   # the guard's branch is an edge of the flow like any other
                succ[(a - entry) // 4].append((t - entry) // 4)
        fp = self.flag_plan(insns, entry, end, tables, succ) if local else None
        if fp and fp.used:
            self.stats['local_flag_functions'] += 1
            self.stats['flag_reads_direct'] += sum(1 for k in fp.reader if k and k != 'nz')
            self.stats['flag_reads_packed'] += sum(1 for k in fp.reader if k == 'nz')
            self.stats['flag_entry_functions'] += fp.entry
            self.stats['flag_entry_reads'] += fp.entry_read
            self.stats['flag_reads_after_call'] += fp.after_call
            self.stats['flag_publishing_exits'] += sum(1 for k in fp.exit if k)

        def fx(i, code):
            return fp.rewrite(i, code) if fp and fp.used else code

        def publish(i):
            return fp.publish(i) if fp and fp.used else ''

        def jump(t, i):
            if entry <= t < end:
                return f'goto L_{t:x};'
            if t in starts:
                refs.add(t)
                return f'{publish(i)}{spill_call}{tail(fname(t))}'
            self.stats['external_branches'] += 1
            return f'{publish(i)}{spill_call}c->pc = {hx(t)}; {tail(dispatch)}'

        hook = []
        if entry in self.hooks:
            group, host = self.hooks[entry]
            self.uses_patches = True
            hook = [f'    if (__atomic_load_n(&rt_patch_on[{group}], __ATOMIC_RELAXED)) {{']
            if pinned:
                hook.append('        RT_PIN_STORE(c);')
            hook += [f'        c->pc = {hx(entry)};',
                     f'        if (rt_entry_hook_{host}(c)) return' + (' c->x[0];' if pinned else ';')]
            if pinned:
                hook.extend(f'        {regs.param(r)} = {regs.cpu(r)};' for r in self.pin)
            hook.append('    }')
        elif entry in self.sdk_libc:
            symbol = self.sdk_libc[entry]
            hook = ['#ifdef RT_HOS_LIBC', '    if (hos_sdk_libc_enabled) {']
            if pinned:
                hook.append('        RT_PIN_STORE(c);')
            hook.append(f'        if (hos_sdk_libc_{symbol}(c)) return' + (' c->x[0];' if pinned else ';'))
            hook += ['    }', '#endif']

        if all_labels:
            # An unresolved computed br re-enters the function through fb_<entry>, which switches on c->pc to any
            # instruction. A goto to a shared dispatch block inside the body instead turns every instruction into
            # a loop header, and clang's loop passes then take tens of seconds on one function.
            fb = f'fb_{entry:x}'
            cases = ' '.join(f'case {hx(t)}: goto L_{t:x};' for t in range(entry, end, 4))
            redispatch = tail(fb)
            if not pinned:
                enter = f'rt_sj_owner(c, {fb}, {hx(entry)}, {hx(end)});' if sj_owner else redispatch
                out = [f'static void {fb}(Cpu *c);',
                       f'void {fname(entry)}(Cpu *c) {{', f'    FN_ENTER({hx(entry)});', *hook, f'    c->pc = {hx(entry)};',
                       f'    {enter}', '}',
                       f'static void {fb}(Cpu *c) {{', f'    switch (c->pc) {{ {cases} default: break; }}',
                       f'    {MUSTTAIL} rt_dispatch(c);']
            else:
                # The pinned registers go into the Cpu at entry; fb_ (a tail call target, so of the same type) reads
                # the Cpu and ignores its arguments. A setjmp owner's body runs under rt_sj_owner, which calls a C
                # function: fbc_ calls fb_ from there.
                fbc = f'fbc_{entry:x}'
                enter = (f'rt_sj_owner(c, {fbc}, {hx(entry)}, {hx(end)}); return c->x[0];' if sj_owner
                         else f'{MUSTTAIL} {fb}(c, RT_PIN_PASS);')
                out = [f'static RT_PIN_FN({fb});']
                if sj_owner:
                    out.append(f'static void {fbc}(Cpu *c) {{ c->x[0] = {fb}(c, RT_PIN_ARGS(c)); }}')
                out += [f'RT_PIN_FN({fname(entry)}) {{', f'    RT_PIN_FN_ENTER({hx(entry)});', *hook, '    RT_PIN_STORE(c);',
                        f'    c->pc = {hx(entry)};', f'    {enter}', '}',
                        f'static RT_PIN_FN({fb}) {{', f'    switch (c->pc) {{ {cases} default: break; }}',
                        f'    {tail(dispatch)}']
        else:
            redispatch = tail(dispatch)
            out = ([f'RT_PIN_FN({fname(entry)}) {{', f'    RT_PIN_FN_ENTER({hx(entry)});'] if pinned else
                   [f'void {fname(entry)}(Cpu *c) {{', f'    FN_ENTER({hx(entry)});'])
            out.extend(hook)
            if fp.used:
                out.append('    ' + fp.decl())

        # options.setjmp = 'callsite': a stub that is not a function start goes the normal way (rt_dispatch): the
        # setjmp lowering calls it directly.
        sj = {t for t in self.setjmp_stubs if t in starts}
        jbs = [entry + 4 * i for i, ins in enumerate(insns) if ins.kind == 'bl' and ins.target in sj]
        if jbs and all_labels:
            # fb_<entry> re-enters through a musttail call, which replaces the frame that holds the jmp_bufs.
            raise ValueError(f'{entry:#x}: setjmp call at {jbs[0]:#x} in a function with an unresolved computed br')
        if jbs:
            out.append('    ' + ' '.join(f'jmp_buf jb_{a:x};' for a in jbs))
            self.uses_setjmp = True
            self.stats['setjmp_sites'] += len(jbs)

        def call(t, a):
            if t in sj:   # the guest setjmp still runs, so env holds what it stores there
                jb = f'jb_{a:x}'
                refs.add(t)
                if pinned:   # after a longjmp every register comes from the Cpu, after a return as after any call
                    return (f'c->x[30] = {hx(a + 4)}; {spill}rt_setjmp_arm(c, {jb}); '
                            f'if (!RT_SETJMP({jb})) {{ {callx(fname(t), a + 4)}{reload_call} }} else {{{reload} }}')
                return (f'c->x[30] = {hx(a + 4)}; {spill}rt_setjmp_arm(c, {jb}); '
                        f'if (!RT_SETJMP({jb})) {fname(t)}(c);{reload}')
            if t in starts:
                refs.add(t)
                return f'c->x[30] = {hx(a + 4)}; {spill_call}{callx(fname(t), a + 4)}{reload_call}'
            self.stats['external_calls'] += 1
            return f'c->x[30] = {hx(a + 4)}; {spill_call}c->pc = {hx(t)}; {callx(dispatch, a + 4)}{reload_call}'

        def op(i, code):
            code = fx(i, code)
            return f'{spill}{code}{reload}' if regs.ESCAPE.search(code) else code

        def patch(i, ins, a):
            """if (switch) { replacement } else { original } for a patched site (cradlelift/patches.py)."""
            k, words = self.patched[a]
            if ins.kind not in ('op', 'bl'):
                raise patches.PatchError(f'{a:#x}: patched instruction is a {ins.kind}')
            repl = []
            for j, (w, r) in enumerate(zip(words, self.replacements(a))):
                if r.kind == 'op':
                    repl.append(op(i, r.code))
                elif r.kind == 'bl' and j == len(words) - 1:
                    repl.append(call(r.target, a))
                else:
                    raise patches.PatchError(f'{a:#x}: replacement word {w:08x} is a {r.kind}')
            orig = op(i, ins.code) if ins.kind == 'op' else call(ins.target, a)
            self.uses_patches = True
            self.stats['patched_sites'] += 1
            return f'    if (rt_patch_on[{k}]) {{ {" ".join(repl)} }} else {{ {orig} }}'

        body = []   # (instruction index or None for a label, line); a line belongs to the instruction it lifts

        def emit(i, line):
            body.append((i, line))

        open_span = None
        for s, (sk, se) in sorted(self.spanned.items()):
            if se <= entry or s >= end:
                continue
            self.check_span(s, se, insns, entry, end, tables)

        loops = Loops(self, insns, entry, end, tables, succ, local)
        barrier_wanted, barrier_why, poll_wanted = loops.barrier_wanted, loops.why, loops.poll_wanted
        marked = self.dirty_marks_plan(insns, entry, end, labels, guards, succ) if opt.dirty_marks else {}
        marked.update(self.mirror_store_runs(insns, entry, labels, guards, marked))
        ff = self.fast_fp_regions(insns, entry, labels, guards) if opt.fast_fp else {}
        ff_end = {}

        # options.loop_poll: a back-edge reads the thread's poll flag (rt/cpu.h RT_POLL_PENDING) and, only when it is
        # set, stores the registers kept in locals into the Cpu, calls rt_poll and reloads them: a safepoint with exact
        # guest registers (a GC's stop, preemption) at the price of one load and a predicted branch per pass.
        # options.loop_poll_sync = false: Grapnel's form, the call alone (registers in locals stay out of the Cpu).
        poll_text = (f'if (__builtin_expect(RT_POLL_PENDING(c), 0)) {{ {spill}rt_poll(c);{reload} }}'
                     if opt.loop_poll_sync else 'if (__builtin_expect(RT_POLL_PENDING(c), 0)) rt_poll(c);')

        k = None
        for i, ins in enumerate(insns):
            a = entry + 4 * i
            if open_span is not None and a == open_span:
                emit(None, '    }')
                open_span = None
            if a in self.spanned:
                sk, se = self.spanned[a]
                emit(None, f'    if (!rt_patch_on[{sk}]) {{')
                open_span = se
                self.uses_patches = True
            if a in labels:
                emit(None, f'L_{a:x}:;')
            k = ins.kind
            if a in guards:
                gk, gt, kind, r, act = guards[a]
                self.uses_patches |= gk is not None
                self.uses_guards |= kind != 'positive32'
                self.stats['guards'] += 1
                st = ''
                if act:   # ('st32', base register, signed offset, value)
                    _, b, o, v = act
                    mk = mark_text(opt, 'ea', 4, b)
                    store = f'ST32(ea, {v:#x}u);{mk}'
                    if mk:
                        store = f'RT_PRESTORE(ea, 4, {store});'
                    sign = '+' if o >= 0 else '-'
                    st = f'{{ uint64_t ea = c->x[{b}] {sign} {abs(o):#x}ull; {store} }} '
                arg = f'c->x[{r[0]}] + (c->x[{r[1]}] << {r[2]})' if isinstance(r, tuple) else f'c->x[{r}]'
                enabled = f'rt_patch_on[{gk}] && ' if gk is not None else ''
                failed = f'(int32_t)(uint32_t){arg} <= 0' if kind == 'positive32' else f'!rt_guard_{kind}({arg})'
                emit(i, f'    if ({enabled}{failed}) {{ {st}goto L_{gt:x}; }}')
            if i in ff:   # options.fast_fp: the fast copy, then the exact one as usual
                head, ff_tail = self.fast_fp_text(insns, entry, i, ff[i][0])   # (not `tail`: the tail-call helper)
                emit(i, head)
                ff_end[ff[i][0]] = ff_tail
                self.stats['fast_fp_regions'] += 1
                self.stats['fast_fp_ops'] += ff[i][1]
            if a in self.patched:
                emit(i, patch(i, ins, a))
            elif k == 'op':
                emit(i, '    ' + op(i, marked.get(i, ins.code)))
                if i in ff_end:
                    emit(i, ff_end.pop(i))
            elif k == 'trap':
                emit(i, f'    {spill}{fx(i, ins.code)}')
            elif k in ('b', 'bcond'):
                j = jump(ins.target, i)
                if self.spins.get(a) == ins.target and entry <= ins.target < end:
                    j = f'rt_spin_gate(c, {hx(ins.target)}); {j}'   # a pass of a spin wait
                    self.stats['spin_gates'] += 1
                elif barrier_wanted(i, ins):
                    # A loop without calls: guest loads are plain C loads, so clang may hoist one another thread
                    # changes out of the loop and leave a jmp to itself (the first lifted game's main+0x27ebb20). The
                    # barrier makes every pass reload memory, as the guest does.
                    why = barrier_why(i, ins)
                    if why:
                        j = f'__asm__ volatile("" ::: "memory"); {j}'
                        self.stats['loop_barriers'] += 1
                        self.stats['loop_barrier_' + why] += 1
                    else:
                        self.stats['loop_barriers_skipped'] += 1
                if opt.loop_poll and entry <= ins.target <= a and poll_wanted(i, ins):
                    j = f'{poll_text} {j}'
                    self.stats['loop_polls'] += 1
                emit(i, '    ' + j if k == 'b' else f'    if ({fx(i, ins.cond)}) {{ {j} }}')
            elif k == 'bl':
                emit(i, '    ' + call(ins.target, a))
            elif k == 'blr':
                emit(i, f'    c->pc = {ins.target}; c->x[30] = {hx(a + 4)}; {spill_call}{callx(dispatch, a + 4)}{reload_call}')
            elif k == 'br':
                jt = tables.get(a)
                if jt == 'all':
                    emit(i, f'    c->pc = {ins.target}; {redispatch}')
                elif jt:
                    cases = ' '.join(f'case {hx(t)}: goto L_{t:x};' for t in jt)
                    if opt.loop_poll and opt.loop_poll_scope == 'all' and any(entry <= t <= a for t in jt):
                        # a jump table with a case at or before it closes a loop: one poll before the switch
                        emit(i, f'    {poll_text}')
                        self.stats['loop_polls'] += 1
                    emit(i, f'    switch ({ins.target}) {{ {cases} default: break; }}')
                    emit(i, f'    {publish(i)}{spill_call}c->pc = {ins.target}; {redispatch}')
                else:
                    emit(i, f'    {publish(i)}{spill_call}c->pc = {ins.target}; {tail(dispatch)}')
            elif k == 'ret':
                emit(i, f'    {spill_ret}return c->x[0];' if pinned else f'    {spill}return;')
            else:
                raise ValueError(f'{a:#x}: unknown instruction kind {k!r}')
        n = len(insns)
        if open_span is not None:   # a span ending at the function end closes after its last word
            emit(None, '    }')
            open_span = None
        if k not in TERMINATORS:  # falls through into the next function
            if end < mod.hi:
                emit(n, '    ' + jump(end, n))
            else:
                emit(n, f'    {spill}rt_udf(c, {hx(end)});')
        if reg_local:
            texts = [''] * (n + 1)
            for i, line in body:
                if i is not None:
                    texts[i] += line
            # A guarded instruction is not clean: its guard edge leaves before it, so the dirty locals must be spilled
            # along that edge too
            clean = {i for i, ins in enumerate(insns) if entry + 4 * i not in self.patched
                     and entry + 4 * i not in self.guards
                     and (ins.kind in ('bl', 'blr') or (ins.kind == 'op' and regs.RELOAD in texts[i]))}
            calls = {i for i in clean if insns[i].kind in ('bl', 'blr')}
            rp = regs.plan(texts, succ, clean, reg_count, self.kept, self.pin, calls)
            if rp.regs:
                out.append('    ' + rp.decl())
            self.stats['local_reg_functions'] += bool(rp.regs)
            self.stats['reg_spills'] += sum(len(s) for s in rp.spill)
            out += [line if i is None else rp.resolve(i, line) for i, line in body]
        else:
            out += [line for _, line in body]
        out.append('}')
        self.stats['functions'] += 1
        self.stats['instructions'] += len(insns)
        return out, refs


class Loops:
    """options.loop_barrier and options.loop_poll for one function: which back-edges get the compiler barrier, and
    why, and which get a poll. Shared by the C backend (Emitter.function) and the IR backend (cradlelift/ir.py)."""

    def __init__(self, em, insns, entry, end, tables, succ, local):
        opt = self.opt = em.opt
        self.em, self.insns, self.entry = em, insns, entry
        # Calls up to each instruction: a loop with none needs a compiler barrier on its back-edge (below).
        calls = self.calls = [0]
        for ins in insns:
            calls.append(calls[-1] + (ins.kind in ('bl', 'blr', 'trap')))
        # Scope 'all' keeps Orbitals' rule (no call in the linear range [head, back-edge]) so its output is unchanged;
        # the narrower scopes look at the loop's call-free cycles (call_free_loop), where a call off the loop's path
        # does not count, wherever the loop is entered.
        # A function whose computed branches are not all resolved has no trustworthy flow: the linear range then.
        self.succ = None if opt.loop_barrier_scope == 'all' else (succ or (em.flow(insns, entry, end, tables)
                                                                          if local else None))
        self.kinds = [ins.kind for ins in insns]
        self.why_cache = {}

    def nodes(self, back, head):
        """The call-free cycles through the back-edge, wherever the loop is entered (call_free_loop)."""
        if self.succ is not None:
            return call_free_loop(self.succ, self.kinds, head, back)
        return range(head, back + 1)

    def call_free(self, back, head):
        if self.succ is None:
            return self.calls[back] == self.calls[head]
        return self.nodes(back, head) is not None

    def why(self, i, ins):
        """loop_barrier's reason for the call-free loop closed at i (gen.py loop_reads_exit), or 0."""
        if i not in self.why_cache:
            hd = (ins.target - self.entry) // 4
            em = self.em
            self.why_cache[i] = 'all' if self.opt.loop_barrier_scope == 'all' else \
                loop_reads_exit(self.insns, hd, i, self.entry, em.patched, em.spanned, self.opt.loop_barrier_scope,
                                self.nodes(i, hd))
        return self.why_cache[i]

    def barrier_wanted(self, i, ins):
        return self.opt.loop_barrier and self.entry <= ins.target <= self.entry + 4 * i and \
            self.call_free(i, (ins.target - self.entry) // 4)

    def poll_wanted(self, i, ins):
        """options.loop_poll_scope: does the back-edge at i (a branch to an earlier or the same instruction of this
        function) get a poll? 'all': every one; 'call_free': loops with no call on them (a loop that calls reaches
        the callee's polls only if the callee loops; see options.py); 'barrier': the loops loop_barrier marks."""
        scope = self.opt.loop_poll_scope
        if scope == 'all':
            return True
        if not self.call_free(i, (ins.target - self.entry) // 4):
            return False
        return scope == 'call_free' or bool(self.why(i, ins))


# A host call can reach Cpu through thread state. Keep the ordinary ABI spelling across those boundaries.
LEAF_ESCAPE = re.compile(r'\b(?:f_[0-9a-f]+|rt_(?!udf\()\w+|hos_\w+)\s*\(')
LEAF_MEMORY = re.compile(r'\b(?:LD|ST)(?:8|16|32|64|128)\(')


def chunk_text(name, number, emitter, fns, *, hot=False):
    """C text of one chunk. fns: [(entry, end)]."""
    body, refs = [], set()
    opt = emitter.opt
    outline = (opt.outline_unplayed_stores and opt.dirty_marks and not opt.mem_base
               and not opt.dirty_marks_group and emitter.inline_keep is not None
               and not hot)
    emitter.uses_patches = emitter.uses_guards = emitter.uses_setjmp = False
    for entry, end in fns:
        lines, r = emitter.function(entry, end)
        text = '\n'.join(lines)
        if (opt.restrict_simd_leaf and not emitter.pin and not r and 'c->v[' in text
                and text.startswith(f'void {fname(entry)}(Cpu *c) {{') and LEAF_MEMORY.search(text)
                and not LEAF_ESCAPE.search(text, text.index('{'))):
            text = text.replace('(Cpu *c)', '(Cpu *__restrict c)', 1)
        if outline and entry - emitter.mod.base not in emitter.inline_keep:
            # In this mode every mark is inside its reservation, including those for coalesced stores.
            text = text.replace('RT_PRESTORE(', f'RT_PRESTORE_OUTLINED_AT({hx(entry)}, ')
            text = text.replace('RT_MARK(', 'RT_MARK_OUTLINED(')
        body.append(text)
        refs |= r
    # Every referenced function gets a prototype, including ones defined later in this chunk.
    if emitter.pin:   # options.abi = 'pinned': rt_abi.h declares the convention
        protos = ''.join(f'RT_PIN_FN({fname(r)});\n' for r in sorted(refs))
    else:
        protos = ''.join(f'void {fname(r)}(Cpu *c);\n' for r in sorted(refs))
    hosts = sorted({emitter.hooks[a][1] for a, _ in fns if a in emitter.hooks})
    if hosts:
        protos += '#include "entry_hook.h"\n' + ''.join(f'RT_ENTRY_HOOK({h});\n' for h in hosts)
    if any(a in emitter.sdk_libc and a not in emitter.hooks for a, _ in fns):
        protos += '#ifdef RT_HOS_LIBC\n#include "sdk_libc.h"\n#endif\n'
    if emitter.uses_patches:
        protos += 'extern uint8_t rt_patch_on[];\n'
    if emitter.uses_setjmp:
        # _setjmp on POSIX: no signal mask to save, and the runtime's longjmp is _longjmp (DKB runtime/hostfn.c).
        protos += ('#include <setjmp.h>\nvoid rt_setjmp_arm(Cpu *c, void *jb);\n'
                   '#ifdef _WIN32\n#define RT_SETJMP setjmp\n#else\n#define RT_SETJMP _setjmp\n#endif\n')
    if emitter.uses_guards:
        protos += ('int rt_guard_ptr(uint64_t p);\nint rt_guard_vcall(uint64_t obj);\n'
                   'int rt_guard_edge(uint64_t node);\nint rt_guard_load(uint64_t p);\n')
    abi = '#include "rt_abi.h"\n' if emitter.pin else ''
    return (header(f'{name} chunk {number:04d}', emitter.opt) + prelude(emitter.opt)
            + '#include "cpu.h"\n#include "simd.h"\n' + abi + '\n' + protos + '\n' + '\n\n'.join(body) + '\n')


def abi_header(opt):
    """rt_abi.h: the lifted functions' calling convention (options.abi; regs.py "Pinned ABI"). rt/cpu.h includes it when
    the output folder is on the include path, so the runtime's rt/dispatch.c is built for the same convention."""
    out = header('calling convention of the lifted functions', opt) + '#pragma once\n'
    if opt.dirty_marks and not opt.dirty_marks_group and not opt.mem_base:
        out += '#define RT_SOFT_WATCH_MARKS 1\n'   # every store that can reach GPU memory marked, with exact writes
    if opt.abi != 'pinned':
        return out + '#define RT_ABI_PINNED 0   // options.abi = c: void f(Cpu *c)\n'
    pin = regs.PIN_ORDER[:opt.abi_regs]
    ks = [r for r in pin if r in regs.KEEP_PIN]
    cpu = [regs.cpu(r).replace('c->', '(c)->') for r in pin]
    sig = f'{len(pin)}{"n" if opt.abi_cc == "preserve_none" else "c"}_{zlib.crc32(repr(pin).encode()) & 0xffff:04x}'
    lr = regs.param(30) if 30 in pin else 'c->x[30]'
    lines = [
        f'// options.abi = pinned: {len(pin)} guest registers as arguments ({", ".join(regs.name(r) for r in pin)}), '
        f'X0 also the return value',
        '#define RT_ABI_PINNED 1',
        f'#define RT_PIN_N {len(pin)}',
        '#define RT_PIN_CC ' + ('__attribute__((preserve_none))' if opt.abi_cc == 'preserve_none' else ''),
        '#define RT_PIN_PARAMS ' + ', '.join(f'uint64_t {regs.param(r)}' for r in pin),
        '#define RT_PIN_PASS ' + ', '.join(regs.param(r) for r in pin),
        '#define RT_PIN_ARGS(c) ' + ', '.join(cpu),
        '#define RT_PIN_STORE(c) (' + ', '.join(f'{x} = {regs.param(r)}' for x, r in zip(cpu, pin)) + ')',
        '// the pinned callee-saved registers and X30, kept around a call by code that works on the Cpu (regs.py)',
        '#define RT_PIN_KS_SAVE(c) ' + (('uint64_t ' + ', '.join(f'rt_ks_{regs.name(r)} = {regs.cpu(r).replace("c->", "(c)->")}'
                                                                   for r in ks) + ';') if ks else '(void)0;'),
        '#define RT_PIN_KS_RESTORE(c) (' + (', '.join(f'{regs.cpu(r).replace("c->", "(c)->")} = rt_ks_{regs.name(r)}'
                                                      for r in ks) if ks else '(void)0') + ')',
        '#define RT_PIN_FN(name) RT_PIN_CC uint64_t name(Cpu *c, RT_PIN_PARAMS)',
        f'#define RT_PIN_FN_ENTER(a) do {{ if (__builtin_expect(g_fnprof, 0)) fnprof_hit(a, {lr}, px0); }} while (0)',
        '// the names carry the configuration: a runtime built for another one does not link',
        f'#define rt_dispatch_p rt_dispatch_pin{sig}',
        f'#define RT_ABI_TAG rt_abi_tag_pin{sig}',
        'extern const uint8_t RT_ABI_TAG;   // defined by the module tables, read by rt/dispatch.c',
        'typedef RT_PIN_CC uint64_t (*RtPinFn)(Cpu *c, RT_PIN_PARAMS);',
        'RT_PIN_FN(rt_dispatch_p);',
    ]
    return out + '\n'.join(lines) + '\n'


def prelude(opt):
    """Lines before the includes of every chunk: the guest-model macros the options fix (none by default)."""
    out = ''
    if opt.fpsr:
        out += '#define RT_FPSR 1   // options.fpsr: FPSR cumulative bits and QC in c->fpsr (rt/simd.h)\n'
    if opt.dirty_marks:
        out += '#define RT_DIRTY_MARKS 1   // options.dirty_marks: RT_MARK is platform.h plat_win_mark (rt/cpu.h)\n'
        if opt.dirty_marks_group:
            out += '#define RT_MIRROR_NO_PRESTORE 1\n'
    if opt.mem_base:
        # options.mem_base: rt/cpu.h adds it to every access; a runtime built with another value stops at compile time
        out += (f'#ifndef RT_MEM_BASE\n#define RT_MEM_BASE {opt.mem_base:#x}ull\n#endif\n'
                f'_Static_assert(RT_MEM_BASE == {opt.mem_base:#x}ull, "options.mem_base: RT_MEM_BASE differs");\n')
    return out


def write_if_changed(path, text):
    """Returns True if the file was written. An unchanged file keeps its mtime, so the build skips it. A changed one
    is written under a temporary name and renamed into place, so a reader never sees it half written."""
    data = text.encode()
    try:
        if path.stat().st_size == len(data) and path.read_bytes() == data:
            return False
    except FileNotFoundError:
        pass
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    try:
        _retry(os.replace, tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    return True


def _retry(fn, *args):
    """Windows refuses to rewrite or delete a file another process has open or mapped (clang maps its sources, so a
    build running on the output holds them; so can a scanner or an editor). Waits up to 30 s for it."""
    for i in range(120):
        try:
            return fn(*args)
        except OSError as e:
            if i == 119 or isinstance(e, FileNotFoundError):
                raise
            time.sleep(0.25)


# ------------------------------------------------------------------------------------------------ workers

_W = {}  # worker state: 'mods' {name: (path, base)}, 'starts' {name: sorted array}, 'emitters' {name: Emitter}


def _worker_init(mods, starts, table, opt, image=None, played=None, inline_keep=None):
    _W['mods'] = mods
    _W['starts'] = starts
    _W['patches'] = table
    _W['opt'] = opt
    _W['image'] = image or {}   # {module: [(offset, bytes)]}: enabled code mods (options.code_mods)
    _W['played'] = played
    _W['inline_keep'] = inline_keep or {}
    _W['emitters'] = {}


def _emitter(name):
    e = _W['emitters'].get(name)
    if e is None:
        path, base = _W['mods'][name]
        mod = Module(name, path, base, 'c', _W['image'].get(name, ()), _W['opt'])
        played = _W['played']
        e = _W['emitters'][name] = Emitter(mod, set(_W['starts'][name].tolist()),
                                           _W['patches'].for_module(name, base), _W['opt'],
                                           spins=_W['patches'].spins_for(name, base),
                                           guards=_W['patches'].guards_for(name, base),
                                           spanned=_W['patches'].spans_for(name, base), hooks=_W['patches'].hooks.get(name),
                                           played=None if played is None else played.get(name, ()),
                                           inline_keep=_W['inline_keep'].get(name))
    return e


def _emit_chunk(task):
    """Worker: write one chunk. Returns its statistics."""
    name, number, path, fns, hot = task
    t0 = time.perf_counter()
    e = _emitter(name)
    e.stats.clear()
    e.unsupported.clear()
    text = chunk_text(name, number, e, fns, hot=hot)
    error = None
    try:
        written = write_if_changed(Path(path), text)
    except OSError as ex:
        written, error = False, f'{path}: {ex}'
    return {'module': name, 'number': number, 'file': Path(path).name, 'functions': len(fns), 'bytes': len(text),
            'written': written, 'error': error, 'seconds': time.perf_counter() - t0, 'stats': dict(e.stats),
            'unsupported': dict(e.unsupported)}


# ------------------------------------------------------------------------------------------------ driver

def table_text(name, addrs, opt):
    if opt.abi == 'pinned':
        # The table keeps the type the runtimes' module glue declares (GuestFn); rt/dispatch.c calls through the pinned
        # type. RT_ABI_TAG: a runtime built for the C convention does not link with these tables (rt/dispatch.c).
        lines = [header(f'{name} function table', opt), '#include "cpu.h"\n#include "rt_abi.h"\n\n',
                 '__attribute__((weak)) const uint8_t RT_ABI_TAG = 1;\n']
        lines += [f'RT_PIN_FN({fname(a)});\n' for a in addrs]
        ptr = '(GuestFn){}'
    else:
        lines = [header(f'{name} function table', opt), '#include "cpu.h"\n\n']
        lines += [f'void {fname(a)}(Cpu *c);\n' for a in addrs]
        ptr = '{}'
    lines.append(f'\nconst uint64_t {name}_fn_addrs[] = {{\n')
    lines.append(',\n'.join(hx(a) for a in addrs))
    lines.append(f'\n}};\nconst GuestFn {name}_fn_ptrs[] = {{\n')
    lines.append(',\n'.join(ptr.format(fname(a)) for a in addrs))
    lines.append(f'\n}};\nconst uint64_t {name}_fn_count = {len(addrs)};\n')
    return ''.join(lines)


def remove_stale(moddir, name, nchunks, errors):
    """Delete chunks an earlier run wrote beyond this run's count, and temporary files an interrupted run left."""
    pat = re.compile(re.escape(name) + r'_(\d{4})\.c')
    removed = 0
    for p in moddir.iterdir():
        m = pat.fullmatch(p.name)
        if (m and int(m.group(1)) >= nchunks) or (p.name.startswith('.') and p.name.endswith('.tmp')):
            try:
                _retry(p.unlink)
                removed += 1
            except OSError as ex:
                errors.append(f'{p}: {ex}')
    return removed


# Peak memory of one emit worker on TotK 1.4.3 is 1.3 GiB (1.5 GiB with margin; Orbitals measured 0.7 GB a worker);
# the parent holds about 0.7 GiB.
WORKER_MEM = 1536 << 20
MEM_SHARE = 0.8  # of the free memory the workers may take, the rest is for the system and other programs


def pick_jobs(requested):
    """Worker count and the reason for it: jobs if given, else the CPU count capped by the free memory."""
    if requested:
        return requested, '--jobs'
    cpus = os.cpu_count() or 4
    free = hostmem.available_ram()
    if free is None:
        return cpus, f'{cpus} CPUs, free memory unknown'
    by_mem = max(1, int(free * MEM_SHARE) // WORKER_MEM)
    return min(cpus, by_mem), f'{cpus} CPUs, {free / 2**30:.1f} GiB free memory allows {by_mem}'


def run(profile, exefs, out, jobs=0, limit=stamp.Generation.limit, chunk_fns=stamp.Generation.chunk_fns,
        chunk_bytes=stamp.Generation.chunk_bytes, big_fn=stamp.Generation.big_fn, modules=None,
        mods_dir=None, image_path=None, manifest_options=True, no_hot_list=False, no_played_list=False):
    """Lift the ExeFS exefs (a folder or a .nup) into out with the profile's options, layout and patch table.
    modules: names to emit (default: the profile's list, else every module of the ExeFS). Returns 0, or 1 when files
    could not be written."""
    out = Path(out)
    fs = ExeFS(exefs)   # a folder or a .nup package, read in place
    settings = stamp.Generation(limit, chunk_fns, chunk_bytes, big_fn, manifest_options, no_hot_list, no_played_list)
    out.mkdir(parents=True, exist_ok=True)
    with stamp.lock_output(out):
        (out / stamp.STAMP).unlink(missing_ok=True)
        sources = stamp.inputs(profile, fs, settings, modules=modules, mods_dir=mods_dir, image_path=image_path)
        result = _run(profile, fs, out, jobs, settings, modules, mods_dir, image_path)
        if result == 0:
            if sources != stamp.inputs(profile, fs, settings, modules=modules, mods_dir=mods_dir, image_path=image_path):
                raise SystemExit('lift inputs changed during generation; relift with stable inputs')
            stamp.write(out, sources)
        return result


def _run(profile, fs, out, jobs, settings, modules, mods_dir, image_path):
    opt = profile.options
    hot = function_list.load(profile.hot_functions) if profile.hot_functions is not None and not settings.no_hot_list else {}
    played = (function_list.load(profile.played_functions)
              if profile.played_functions is not None and not settings.no_played_list else None)
    inline_keep = {name: set(offsets) for name, offsets in (played or {}).items()}
    if profile.outline_coverage is not None and not settings.no_played_list:
        coverage = function_list.load_coverage(profile.outline_coverage, opt.outline_min_calls)
        coverage.check_build_ids(fs)
        for name, offsets in coverage.entries.items():
            inline_keep.setdefault(name, set()).update(offsets)
    t0 = time.perf_counter()
    profile.check_build_ids(fs)
    mods = layout(fs.src, profile.window)
    write_layout(mods, out, opt.tool_name, opt.mem_base)
    write_if_changed(out / 'rt_abi.h', abi_header(opt))
    table = patches.load(profile.patches, mods) if profile.patches else patches.Table()
    bases = {n: b for n, b, _ in mods}
    image = {}
    if opt.code_mods:
        if mods_dir is not None:
            patches.load_mods(table, mods_dir, bases, opt.env_prefix)
        elif (fs.beside / 'mods').is_dir():
            patches.load_mods(table, fs.beside / 'mods', bases, opt.env_prefix)
        image = patches.load_image(table, image_path) if image_path else {}
    elif mods_dir is not None or image_path is not None:
        raise SystemExit('code mods (--mods, --image) need options.code_mods = true in the profile')
    want = modules or profile.modules or [n for n, _, _ in mods if n != 'rtld']   # rtld: placed, not lifted (eden)
    unknown = set(want) - {n for n, _, _ in mods}
    if unknown:
        raise SystemExit(f'not in {fs}: {", ".join(sorted(unknown))}')

    paths, starts_abs, info, tasks = {}, {}, {}, []
    for name, base, _ in mods:
        if name not in want:
            continue
        t = time.perf_counter()
        path = fs.spec(name)
        mod = Module(name, path, base, 'c', image.get(name, ()), opt)
        starts, dstats = discover(mod, opt)
        patches.resolve_hooks(table, mod, name, mod.lo + starts * 4)
        matched = patches.resolve_matches(table, mod, name, mod.lo + starts * 4)
        for spec, n in matched:
            print(f'{name}: match {spec}: ' + (f'{n} sites' if n is not None else 'does not apply'), file=sys.stderr)
        patches.check(table, mod, name)
        engine, engine_log = unreal.facts(mod)   # engine facts: found by the engine's code and names
        for line in engine_log:
            print(f'{name}: {line}', file=sys.stderr)
        est = estimate_sizes(mod, starts)
        abs_starts = mod.lo + starts * 4
        n = min(settings.limit, len(starts)) if settings.limit else len(starts)
        ends = np.append(abs_starts[1:], mod.hi)
        chunks = partition(est[:n], settings.chunk_fns, settings.chunk_bytes, settings.big_fn)
        moddir = out / name
        moddir.mkdir(parents=True, exist_ok=True)
        fns = list(zip(abs_starts[:n].tolist(), ends[:n].tolist()))
        hot_offsets = hot.get(name, ())
        hot_indices = [i for i, (a, _) in enumerate(fns) if a - base in hot_offsets]
        hot_set = set(hot_indices)
        for number, (i0, i1) in enumerate(chunks):
            cold = [fns[i] for i in range(i0, i1) if i not in hot_set]
            tasks.append((int(est[i0:i1].sum()), (name, number, str(moddir / f'{name}_{number:04d}.c'), cold, False)))
        hot_names = []
        hot_est = est[hot_indices]
        for i0, i1 in partition(hot_est, settings.chunk_fns, settings.chunk_bytes, settings.big_fn):
            number = len(chunks) + len(hot_names)
            filename = f'{name}_{number:04d}.c'
            hot_names.append(filename)
            group = [fns[i] for i in hot_indices[i0:i1]]
            tasks.append((int(hot_est[i0:i1].sum()), (name, number, str(moddir / filename), group, True)))
        if hot_offsets:
            print(f'{name}: {len(hot_indices)}/{len(hot_offsets)} hot functions in {len(hot_names)} chunks',
                  file=sys.stderr)
        paths[name] = (str(path), base)
        starts_abs[name] = abs_starts
        info[name] = {'base': base, 'lo': mod.lo, 'hi': mod.hi, 'emitted': abs_starts[:n].tolist(),
                      'chunks': len(chunks) + len(hot_names), 'hot_chunks': hot_names,
                      'discover': dstats, 'discover_seconds': time.perf_counter() - t,
                      'moddir': moddir, 'matched': matched, 'engine': engine}
        print(f'{name}: {dstats["functions"]} functions ({dstats["seeds"]} seeds, {dstats["rounds"]} rounds), '
              f'{len(chunks)} chunks, discovery {time.perf_counter() - t:.1f}s', file=sys.stderr, flush=True)
        del mod

    # after the match rows resolved: patches.h lists their sites
    write_if_changed(out / 'patches.h', patches.header_text(table, opt.marker, opt.tool_name, opt.code_mods))
    # Largest chunks first, so the pool does not end on a long tail.
    tasks.sort(key=lambda t: -t[0])
    results = {name: [] for name in info}
    done_at, errors = {}, []
    t_emit = time.perf_counter()
    ctx = mp.get_context('spawn')
    jobs, why = pick_jobs(jobs)
    print(f'emitting with {jobs} workers ({why})', file=sys.stderr, flush=True)
    with ctx.Pool(jobs, initializer=_worker_init,
                  initargs=(paths, starts_abs, table, opt, image, played, inline_keep)) as pool:
        for i, r in enumerate(pool.imap_unordered(_emit_chunk, [t for _, t in tasks], chunksize=1)):
            results[r['module']].append(r)
            if r['error']:
                errors.append(r['error'])
            done_at[r['module']] = time.perf_counter() - t_emit
            if (i + 1) % 200 == 0 or i + 1 == len(tasks):
                print(f'emitted {i + 1}/{len(tasks)} chunks, {time.perf_counter() - t_emit:.0f}s', file=sys.stderr,
                      flush=True)

    for name, d in info.items():
        rs = sorted(results[name], key=lambda r: r['number'])
        moddir = d['moddir']
        stats, unsupported = Counter(), Counter()
        for r in rs:
            stats.update(r['stats'])
            unsupported.update(r['unsupported'])
        t = time.perf_counter()
        table_written = write_if_changed(moddir / f'{name}_table.c', table_text(name, d['emitted'], opt))
        removed = remove_stale(moddir, name, d['chunks'], errors)
        engine_file = moddir / f'{name}_engine.c'
        if d['engine']:
            table_written += write_if_changed(engine_file, unreal.engine_c(
                name, d['engine'], header(f'{name} engine facts (cradlelift/unreal.py)', opt)))
        elif engine_file.exists():
            try:
                _retry(engine_file.unlink)
                removed += 1
            except OSError as ex:
                errors.append(f'{engine_file}: {ex}')
        s = {
            **d['discover'],
            'emitted_functions': stats['functions'],
            'instructions': stats['instructions'],
            'jump_tables': stats['jump_tables'],
            'jump_table_targets': stats['jump_table_targets'],
            'all_label_fallbacks': stats['all_label_fallbacks'],
            'br_dispatch': stats['br_dispatch'],
            'traps': stats['traps'],
            'patched_sites': stats['patched_sites'],
            'local_flag_functions': stats['local_flag_functions'],
            'flag_reads_direct': stats['flag_reads_direct'],
            'flag_reads_packed': stats['flag_reads_packed'],
            'flag_entry_functions': stats['flag_entry_functions'],
            'flag_entry_reads': stats['flag_entry_reads'],
            'flag_reads_after_call': stats['flag_reads_after_call'],
            'flag_publishing_exits': stats['flag_publishing_exits'],
            'spin_gates': stats['spin_gates'],
        }
        if opt.loop_poll:
            s['loop_polls'] = stats['loop_polls']
        if opt.dirty_marks:
            for k in ('dirty_marks_frame', 'dirty_mark_groups', 'dirty_marks_grouped'):
                s[k] = stats[k]
        if opt.fast_fp:
            s['fast_fp_regions'] = stats['fast_fp_regions']
            s['fast_fp_ops'] = stats['fast_fp_ops']
        if opt.loop_barrier:
            s['loop_barriers'] = stats['loop_barriers']
            s['loop_barriers_skipped'] = stats['loop_barriers_skipped']
            for k in sorted(stats):
                if k.startswith('loop_barrier_') and k != 'loop_barrier_all':
                    s[k] = stats[k]
        s.update({
            'unsupported': stats['unsupported'],
            'external_branches': stats['external_branches'],
            'external_calls': stats['external_calls'],
            'c_bytes': sum(r['bytes'] for r in rs),
            'largest_chunk_bytes': max((r['bytes'] for r in rs), default=0),
            'chunks_written': sum(r['written'] for r in rs) + table_written,
            'stale_chunks_removed': removed,
        })
        manifest = {
            'module': name,
            'marker': opt.marker,
            'base': f'{d["base"]:#x}',
            'text': [f'{d["lo"]:#x}', f'{d["hi"]:#x}'],
            'function_count': len(d['emitted']),
            'chunks': [r['file'] for r in rs] + ([engine_file.name] if d['engine'] else []),
            'table': f'{name}_table.c',
            'chunk_info': [{'file': r['file'], 'functions': r['functions'], 'bytes': r['bytes'],
                            'seconds': round(r['seconds'], 2)} for r in rs],
            'stats': s,
            'unsupported_census': dict(unsupported.most_common(50)),
            'timings': {
                'discover_s': round(d['discover_seconds'], 2),
                'emit_wall_s': round(done_at.get(name, 0.0), 2),
                'emit_worker_s': round(sum(r['seconds'] for r in rs), 2),
                'table_s': round(time.perf_counter() - t, 2),
            },
        }
        if d['hot_chunks']:
            manifest['hot_chunks'] = d['hot_chunks']
        if d['matched']:   # match rows: each engine rule's sites in this module (patches.py resolve_matches)
            manifest['matches'] = {spec: [f'{off:#x}' for s, m, off, *_ in table.resolved if s == spec and m == name]
                                   if n is not None else None for spec, n in d['matched']}
        if d['engine']:   # engine facts (cradlelift/unreal.py): the file is among the chunks, so a build compiles it
            manifest['engine_facts'] = {n: f'{a:#x}' for n, a in d['engine']}
        if settings.manifest_options:
            manifest['profile'] = profile.name
            manifest['options'] = opt.changed()
        write_if_changed(moddir / 'manifest.json', json.dumps(manifest, indent=1) + '\n')
        print(f'{name}: {s["emitted_functions"]} functions, {len(rs)} chunks, {s["c_bytes"] / 1e6:.0f} MB of C, '
              f'{s["jump_tables"]} jump tables, {s["all_label_fallbacks"]} all-label fallbacks, '
              f'{s["br_dispatch"]} br via dispatch, {s["traps"]} traps ({s["unsupported"]} unsupported)',
              file=sys.stderr)
    print(f'total {time.perf_counter() - t0:.0f}s', file=sys.stderr)
    if errors:
        print(f'{len(errors)} files could not be written or removed (held open by another process?):',
              file=sys.stderr)
        for e in errors:
            print(f'  {e}', file=sys.stderr)
        return 1
    return 0
