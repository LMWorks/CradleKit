# SPDX-License-Identifier: GPL-3.0-or-later
"""Run lifted sample functions on this machine: the generator's output for a hand-assembled module, compiled natively
with a small driver that maps the module at its guest address, gives the function a stack, calls it and reports what
the runtime hooks saw. For the options whose effect is behaviour rather than text (loop_poll's safepoint registers,
dirty_marks' pages), which the differential tests cannot see because they lift one instruction at a time.

run(src, options, driver) builds the sample, lifts it with gen.run and the options (TOML lines), and runs the C driver
(the body of a function `int drive(Cpu *c, uint8_t *stack)` that calls lifted f_<address> functions and returns 0 on
success), printing what it prints. Symbols of the sample are passed to the driver as macros SYM_<name> (addresses).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import sample  # noqa: E402
from cradlelift import gen, profile  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = ROOT.parent / 'include'   # CradleKit's include/ (platform.h: plat_win_mark for options.dirty_marks)

DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#define CPU_EXCL_DEFINE
#include "cpu.h"
#include "platform.h"
PLAT_WIN_DIRTY_TABLE(1ull << 32);   // options.dirty_marks: 1 MiB of marks, guest addresses masked into 2^20 pages
uint64_t plat_win_dirty_mask = (1ull << 20) - 1;
const uint8_t *plat_mirror_write_bitmap;
uint8_t plat_mirror_store_fence_required = 1;
static int (*test_prestore)(uint64_t, uint64_t) __attribute__((unused));
static void (*test_poststore)(int, uint64_t, uint64_t) __attribute__((unused));
PLAT_MIRROR_SLOW int plat_mirror_begin(uint64_t a, uint64_t n) { return test_prestore ? test_prestore(a, n) : 0; }
PLAT_MIRROR_SLOW void plat_mirror_end(int token, uint64_t a, uint64_t n) { if (test_poststore) test_poststore(token, a, n); }
PLAT_MIRROR_SLOW void plat_mirror_late(uint64_t a, uint64_t n) { (void)a; (void)n; }
PLAT_MIRROR_SLOW void plat_mirror_complete(int token, uint64_t a, uint64_t n) {
    if (token) plat_mirror_end(token, a, n);
    else if (n) plat_mirror_late(a, n);
}
int plat_mirror_touches(const uint8_t *bits, uint64_t a, uint64_t n) { (void)bits; (void)a; (void)n; return 0; }
volatile int g_fnprof;
uint8_t rt_patch_on[64];
void fnprof_hit(uint64_t a, uint64_t lr, uint64_t x0) { (void)a; (void)lr; (void)x0; }
#ifndef RUNNER_DISPATCH   // (a test defining it brings rt_dispatch, rt_dispatch_p and rt_svc in its hooks)
void rt_dispatch(Cpu *c) { fprintf(stderr, "rt_dispatch %llx\n", (unsigned long long)c->pc); exit(3); }
void rt_svc(Cpu *c, uint32_t imm, uint64_t pc) { (void)c; (void)imm; (void)pc; }
#endif
// options.abi: LIFTED(f) declares a lifted function, CALL(f) calls one as rt/dispatch.c's rt_dispatch enters lifted
// code (under abi = 'pinned' the pinned registers go in from the Cpu and X0 comes back)
#if RT_ABI_PINNED
#define LIFTED(f) RT_PIN_FN(f)
#define CALL(f) do { RT_PIN_KS_SAVE(c); c->x[0] = f(c, RT_PIN_ARGS(c)); RT_PIN_KS_RESTORE(c); } while (0)
#ifndef RUNNER_DISPATCH
RT_PIN_FN(rt_dispatch_p) {
    RT_PIN_STORE(c);
    fprintf(stderr, "rt_dispatch %llx\n", (unsigned long long)c->pc);
    exit(3);
}
#endif
#else
#define LIFTED(f) void f(Cpu *c)
#define CALL(f) f(c)
#endif
void rt_spin_gate(Cpu *c, uint64_t h) { (void)c; (void)h; }
void rt_brk(Cpu *c, uint32_t imm, uint64_t pc) { (void)c; (void)imm; (void)pc; exit(4); }
void rt_udf(Cpu *c, uint64_t pc) { (void)c; fprintf(stderr, "rt_udf %llx\n", (unsigned long long)pc); exit(5); }
uint64_t rt_ticks(void) { return 0; }
uint32_t rt_tick_hz(void) { return 19200000u; }
void rt_sj_owner(Cpu *c, GuestFn body, uint64_t lo, uint64_t hi) { (void)lo; (void)hi; body(c); }
int rt_guard_ptr(uint64_t p) { return p != 0; }
@hooks@
@protos@
static int drive(Cpu *c, uint8_t *stack) {
@body@
}
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    fseek(f, 0, SEEK_END);
    size_t n = (size_t)ftell(f), len = (n + 0xffff) & ~(size_t)0xffff;
    fseek(f, 0, SEEK_SET);
    void *img = mmap((void *)(uintptr_t)(@base@ + (uint64_t)RT_MEM_BASE), len, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
    if (img == MAP_FAILED || fread(img, 1, n, f) != n) return 2;
    static Cpu c;
    static uint8_t stack[1 << 16] __attribute__((aligned(16)));
    c.sp = (uint64_t)(uintptr_t)(stack + sizeof stack) - (uint64_t)RT_MEM_BASE;
    return drive(&c, stack);
}
"""


def run(name, src, options, body, hooks='', defines=(), kind='s', patches=None):
    """(exit code, stdout) of the driver body run against the sample src lifted with options."""
    img, syms = sample.build(src, kind)
    work = sample.WORK / f'run-{name}'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    seeds = [v - sample.BASE for k, v in syms.items() if k.startswith('fn_')]
    exefs = sample.exefs(img, seeds)
    prof = work / 'p.toml'
    table = ''
    if patches is not None:
        (work / 'test.patches').write_text(patches)
        table = 'patches = "test.patches"\n'
    prof.write_text(f'name = "{name}"\n{table}[options]\n{options}')
    out = work / 'out'
    if gen.run(profile.load(prof), exefs, out, jobs=1) != 0:
        raise RuntimeError('gen failed')
    fns = sorted({f'f_{v:x}' for k, v in syms.items() if k.startswith('fn_')})
    protos = ''.join(f'LIFTED({f});\n' for f in fns)
    macros = ''.join(f'#define SYM_{k} {v:#x}ull\n' for k, v in syms.items() if k.isidentifier())
    text = DRIVER
    for k, v in (('hooks', hooks), ('protos', protos), ('body', body), ('base', hex(sample.BASE) + 'ull')):
        text = text.replace(f'@{k}@', v)
    (work / 'driver.c').write_text(macros + text)
    (work / 'image.bin').write_bytes(img)
    exe = work / 'run'
    srcs = [str(p) for p in sorted((out / 'main').glob('main_*.c'))] + [str(work / 'driver.c')]
    subprocess.check_call(['clang', '-O1', '-fno-strict-aliasing', '-Wno-unused-label', '-I', str(ROOT / 'rt'),
                           '-I', str(INCLUDE), '-I', str(out), *[f'-D{d}' for d in defines], *srcs, '-o', str(exe)],
                          env=sample.env_clean())
    p = subprocess.run([str(exe), str(work / 'image.bin')], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr, out
