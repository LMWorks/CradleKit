# SPDX-License-Identifier: GPL-3.0-or-later
"""A real lifted caller enters a hooked function under both calling conventions."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner
import sample
from cradlelift import gen, patches
from cradlelift.options import Options
from cradlelift.module import Module
from cradlelift.nso import R_AARCH64_JUMP_SLOT

SRC = """
.text
.globl fn_call
fn_call:
    stp x29, x30, [sp, #-16]!
    mov x0, #8
    bl fn_target
after_call:
    add x0, x0, #1
    ldp x29, x30, [sp], #16
    ret
.globl fn_target
fn_target:
    add x0, x0, #2
    ret
"""
HOOK = """
#include "entry_hook.h"
static int count, replace;
RT_ENTRY_HOOK(adjust) {
    if (c->pc != SYM_fn_target || c->x[0] != 8 || c->x[30] != SYM_after_call) abort();
    count++;
    c->x[0] += 4;
    return replace;
}
"""


@unittest.skipUnless(sample.available() and sys.platform != 'win32', 'needs the native sample runner')
class EntryHook(unittest.TestCase):
    def test_call(self):
        _, syms = sample.build(SRC)
        target = syms['fn_target'] - sample.BASE
        table = f'set adjust TEST_ADJUST 1\nhook adjust main {target:x} adjust\n'
        call = f"CALL(f_{syms['fn_call']:x});"
        body = f"""
    {call}
    if (count || c->x[0] != 11) return 1;
    rt_patch_on[0] = 1;
    {call}
    if (count != 1 || c->x[0] != 15) return 2;
    replace = 1;
    {call}
    return count != 2 || c->x[0] != 13;
"""
        for abi in ('c', 'pinned'):
            with self.subTest(abi=abi):
                code, msg, out = runner.run('hook-' + abi, SRC, f'abi = "{abi}"', body, HOOK, patches=table)
                self.assertEqual(code, 0, msg)
                chunks = ''.join(p.read_text() for p in (out / 'main').glob('main_0*.c'))
                self.assertEqual(chunks.count('__atomic_load_n(&rt_patch_on[0]'), 1)

    def test_sdk_entry_has_optional_fast_path(self):
        img, syms = sample.build(SRC)
        caller, target = syms['fn_call'], syms['fn_target']
        path = sample.nso(img, [caller - sample.BASE, target - sample.BASE])
        for module in ('sdk', 'main'):
            mod = Module(module, path, sample.BASE)
            mod.nso.syms = [('memcpy', 0x12, 1, target - sample.BASE, 8)]
            for abi in ('c', 'pinned'):
                emitter = gen.Emitter(mod, {caller, target}, opt=Options(abi=abi))
                text = gen.chunk_text(module, 0, emitter, [(caller, target), (target, target + 8)])
                self.assertIn(f'f_{target:x}(c', text)
                if module == 'sdk':
                    self.assertIn('#include "sdk_libc.h"', text)
                    result = ' c->x[0]' if abi == 'pinned' else ''
                    self.assertIn(f'if (hos_sdk_libc_memcpy(c)) return{result};', text)
                else:
                    self.assertNotIn('hos_sdk_libc_memcpy', text)


class ImportHook(unittest.TestCase):
    def test_undefined_plt_entries(self):
        mod = Module.__new__(Module)
        mod.base = mod.lo = 0x7000000000
        stub = [0x90000010, 0xf9404211, 0x91020210, 0xd61f0220]  # GOT slot +0x80
        mod.words = np.array(stub + stub + [*stub[:2], 0xd503201f, stub[3]], dtype='<u4')
        mod.nso = SimpleNamespace(relocs=[(0x80, R_AARCH64_JUMP_SLOT, 1, 0)],
                                  syms=[None, ('strlen', 2, 0, 0, 0)])
        starts = [mod.base + i for i in (0, 16, 32)]
        table = patches.Table()
        table.hook_rows['main'] = [(0, 'import:strlen', 'scan', 'test')]
        patches.resolve_hooks(table, mod, 'main', starts)
        self.assertEqual(table.hooks['main'], {a: (0, 'scan') for a in starts[:2]})
        with self.assertRaises(patches.PatchError):
            patches.resolve_hooks(table, mod, 'main', starts[1:])
        mod.nso.syms[1] = ('strlen', 2, 1, 0, 0)
        with self.assertRaisesRegex(patches.PatchError, 'did not match'):
            patches.resolve_hooks(table, mod, 'main', starts)
