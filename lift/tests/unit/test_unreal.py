# SPDX-License-Identifier: GPL-3.0-or-later
"""Unreal facts (cradlelift/unreal.py) on synthetic code, no game files: console variables found by their registered
names in UE 4.18's constructor form with the object loaded before the name, UE 4.2x / 5's register call with the value
pointer stored after it (and a base constructor between), UE 4.18's inlined form from one page base, a lookup that
only reads the name, a name registered twice, UTF-32 names, the next variable's registration not taken for this one's
(the cases of nxnative's dm/tools/tests/test_ue_cvar.py @ fe138ad5, MIT, Copyright (c) 2026 seedds); and gen writing
<mod>_engine.c, listing it among the chunks, with C that compiles."""
import json
import shutil
import struct
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import sample  # noqa: E402
from cradlelift import gen, profile, unreal  # noqa: E402

RET = 0xd65f03c0
TEXT, RO, DATA, END = 0x8000, 0x8000, 0xa000, 0xc000
NAME, OTHER, OBJ, OBJ2, CTOR = 0x8100, 0x8200, 0xa5c8, 0xa700, 0x6000


def ADRP(d, pc, target):
    imm = ((target & ~0xFFF) - (pc & ~0xFFF)) >> 12
    return 0x90000000 | (imm & 3) << 29 | ((imm >> 2) & 0x7FFFF) << 5 | d


def ADDI(d, n, imm): return 0x91000000 | imm << 10 | n << 5 | d
def B(frm, to): return 0x14000000 | ((to - frm) >> 2) & 0x3FFFFFF
def bl(frm, to): return B(frm, to) | 0x80000000
def BLR(n): return 0xD63F0000 | n << 5
def LDRX(t, n, imm8=0): return 0xF9400000 | imm8 << 10 | n << 5 | t
def STRX(t, n, imm8=0): return 0xF9000000 | imm8 << 10 | n << 5 | t
def mov(d, s): return 0xAA0003E0 | s << 16 | d   # mov xD, xS


def put_name(img, at, s, z=2):
    img[at:at + (len(s) + 1) * z] = s.encode('utf-16-le' if z == 2 else 'utf-32-le') + b'\0' * z


def ctor_form(at, name, obj, nxt=None):
    """UE 4.18: the object into x19, the name into x1, x0 = x19, bl the constructor; then (nxt) the next variable
    registered inline, whose value pointer goes into another object."""
    w = [ADRP(19, at, obj), ADDI(19, 19, obj & 0xfff), ADRP(1, at + 8, name), ADDI(1, 1, name & 0xfff), mov(0, 19), 0]
    w[5] = bl(at + 20, CTOR)
    if nxt:
        a = at + 4 * len(w)
        w += [LDRX(8, 0), ADRP(1, a + 4, nxt), ADDI(1, 1, nxt & 0xfff), BLR(8), ADRP(19, a + 16, OBJ2),
              ADDI(19, 19, OBJ2 & 0xfff), LDRX(8, 0), BLR(8), STRX(0, 19, 2)]
    return w + [RET]


def register_form(at, name, obj, store=True, base_ctor=False):
    """UE 4.2x / 5: the name into x1, blr (register); the object into x19, (a base constructor with x0 = the object,)
    blr (AsVariable), str x0, [x19, #0x10]; without store: a lookup."""
    w = [LDRX(8, 0), ADRP(1, at + 4, name), ADDI(1, 1, name & 0xfff), BLR(8)]
    if not store:
        return w + [STRX(0, 20, 0), RET]   # the value read into another word
    a = at + 4 * len(w)
    w += [ADRP(19, a, obj), ADDI(19, 19, obj & 0xfff)]
    if base_ctor:
        w += [mov(1, 0), mov(0, 19), bl(at + 4 * (len(w) + 2), CTOR)]
    return w + [LDRX(8, 0), BLR(8), STRX(0, 19, 2), RET]


BASE = 0xa100   # the inlined form's page base (adrp x22 + add x22, x22, #0x100); OBJ is x22 + 0x4c8


def inline_form(at, name, obj, vtable=True, clobber=False, far=False):
    """UE 4.18 inlined: x22 = the page base, made once, then an if / else block and other work, then the name into x1,
    blr (register), str x0, [x22, #k + 8], str x8, [x22, #k] (the vtable), blr (the value pointer),
    str x0, [x22, #k + 0x10]. clobber writes x22 between; far ends the else block with a b past the store."""
    k = obj - BASE
    w = [ADRP(22, at, BASE), ADDI(22, 22, BASE & 0xfff), 0, mov(0, 1), mov(2, 3)]
    w += [mov(22, 0)] if clobber else [mov(4, 5)]
    w += [LDRX(8, 0), ADRP(1, at + 4 * (len(w) + 1), name), ADDI(1, 1, name & 0xfff), BLR(8),
          STRX(0, 22, (k + 8) // 8)]
    if vtable:
        w += [STRX(8, 22, k // 8)]
    w += [LDRX(8, 0), BLR(8), STRX(0, 22, (k + 0x10) // 8), RET]
    w[2] = B(at + 8, at + 4 * (len(w) + 4 if far else 4))   # skips the else block (one word), or past the store
    return w


def image(*seqs, z=2):
    img = bytearray(END)
    put_name(img, NAME, 't.MaxFPS', z)
    put_name(img, OTHER, 'r.Other', z)
    struct.pack_into('<I', img, CTOR, RET)
    at = 0x1000
    for s in seqs:
        words = s(at)
        struct.pack_into('<' + 'I' * len(words), img, at, *words)
        at += 4 * len(words) + 0x40
    return img


def find(img, name='t.MaxFPS'):
    return unreal.find_cvar(bytes(img), TEXT, RO, DATA, name)


class FindCvar(unittest.TestCase):
    def test_constructor_form(self):
        o, why = find(image(lambda a: ctor_form(a, NAME, OBJ, nxt=OTHER)))
        self.assertEqual(o, OBJ, why)
        o, why = find(image(lambda a: ctor_form(a, NAME, OBJ, nxt=OTHER)), 'r.Other')   # registered inline after it
        self.assertEqual(o, OBJ2, why)

    def test_register_form(self):
        for base_ctor in (False, True):
            o, why = find(image(lambda a: register_form(a, NAME, 0, store=False),
                                lambda a, base_ctor=base_ctor: register_form(a, NAME, OBJ, base_ctor=base_ctor)))
            self.assertEqual(o, OBJ, why)

    def test_inlined_form(self):
        o, why = find(image(lambda a: inline_form(a, NAME, OBJ), z=4))
        self.assertEqual(o, OBJ, why)

    def test_inlined_form_needs_one_way_in(self):
        for kw in ({'clobber': True}, {'vtable': False}, {'far': True}):
            o, why = find(image(lambda a, kw=kw: inline_form(a, NAME, OBJ, **kw)))
            self.assertIsNone(o, kw)
        # a branch from elsewhere (at 0x1000) into the span (the second sequence, at 0x1048): a path that skips the adrp
        o, why = find(image(lambda a: [B(a, 0x1048 + 4 * 6), RET], lambda a: inline_form(a, NAME, OBJ)))
        self.assertIsNone(o, why)

    def test_utf32_name(self):
        o, why = find(image(lambda a: register_form(a, NAME, OBJ), z=4))
        self.assertEqual(o, OBJ, why)

    def test_lookup_only_is_not_found(self):
        o, why = find(image(lambda a: register_form(a, NAME, 0, store=False)))
        self.assertIsNone(o)
        self.assertFalse(why.startswith('[RED] '), why)

    def test_registered_twice_is_red(self):
        o, why = find(image(lambda a: register_form(a, NAME, OBJ), lambda a: register_form(a, NAME, OBJ2)))
        self.assertIsNone(o)
        self.assertTrue(why.startswith('[RED] ') and '2 objects' in why, why)

    def test_find_cvars(self):
        found, why = unreal.find_cvars(bytes(image(lambda a: register_form(a, NAME, OBJ))), TEXT, RO, DATA)
        self.assertEqual(found, {'t.MaxFPS': OBJ})
        self.assertEqual(len(why), len(unreal.CVARS) - 1)


# A module in miniature for gen: t.MaxFPS registered in the UE 5 form (the console manager's call through x8, the
# object's address made by adrp + add, the value pointer stored at +0x10). The data lies beyond adr's 1 MiB reach.
SRC = """
    .text
    .p2align 2
    .globl reg_cvars
reg_cvars:
    stp x29, x30, [sp, #-32]!
    str x19, [sp, #16]
    ldr x8, [x0]
    adrp x1, name_maxfps
    add x1, x1, :lo12:name_maxfps
    blr x8
    adrp x19, cvar_maxfps
    add x19, x19, :lo12:cvar_maxfps
    ldr x8, [x0]
    blr x8
    str x0, [x19, #16]
    ldr x19, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
    .section .rodata
    .zero 0x110000                  // out of adr's reach: the linker keeps adrp + add (it relaxes them to adr)
    .p2align 4
name_maxfps: .byte 't',0,'.',0,'M',0,'a',0,'x',0,'F',0,'P',0,'S',0,0,0
    .data
    .p2align 4
cvar_maxfps: .zero 32
"""


@unittest.skipUnless(sample.available(), 'needs clang with the AArch64 target, ld.lld and llvm-objcopy')
class Gen(unittest.TestCase):
    def test_engine_file(self):
        img, syms = sample.build(SRC)
        exefs = sample.exefs(img, [syms['reg_cvars'] - sample.BASE])
        prof = sample.WORK / 'unreal.toml'
        prof.write_text('name = "unreal"\n')
        out = sample.WORK / 'out-unreal'
        shutil.rmtree(out, ignore_errors=True)
        self.assertEqual(gen.run(profile.load(prof), exefs, out, jobs=1), 0)
        man = json.loads((out / 'main' / 'manifest.json').read_text())
        self.assertIn('main_engine.c', man['chunks'])
        self.assertEqual(man['engine_facts'], {'unreal.cvar:t.MaxFPS': f'{syms["cvar_maxfps"]:#x}'})
        text = (out / 'main' / 'main_engine.c').read_text()
        self.assertIn(f'{{"unreal.cvar:t.MaxFPS", {syms["cvar_maxfps"]:#x}ull, RT_FACT_CVAR_FLOAT}}', text)
        self.assertIn('RT_ENGINE_FACTS_REGISTER("main", facts, 1)', text)
        r = subprocess.run([sample.CLANG, '-fsyntax-only', '-Wall', '-Werror', '-I', str(Path(sample.ROOT) / 'rt'),
                            str(out / 'main' / 'main_engine.c')], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        # without facts the file goes away and the manifest lists no such chunk
        exefs2 = sample.exefs(sample.build(SRC.replace("'M',0", "'N',0"))[0], [syms['reg_cvars'] - sample.BASE])
        self.assertEqual(gen.run(profile.load(prof), exefs2, out, jobs=1), 0)
        man = json.loads((out / 'main' / 'manifest.json').read_text())
        self.assertNotIn('main_engine.c', man['chunks'])
        self.assertNotIn('engine_facts', man)
        self.assertFalse((out / 'main' / 'main_engine.c').exists())


if __name__ == '__main__':
    unittest.main()
