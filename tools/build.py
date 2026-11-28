#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds build/<target>/libcradlekit.a from src/common.c, src/window.c (the guest window's core) and src/<target>/*.c,
and with --tests every tests/t_*.c and tests/b_*.c into build/<target>/tests/<name>[.exe], linked against the library and
tests/test_config.c (the test's plat_config). --run runs the t_* tests; --bench runs the b_* benchmarks (never by
default: they take seconds and memory).

With --lib gfx it builds the graphics library instead (gfx/README.md): build/<target>/libcradlegfx.a from every
component folder gfx/<component>/ (its *.c and *.cpp, and those of its <target>/ subfolder), and the tests
gfx/tests/t_*.{c,cpp} and b_*, linked against both libraries. C is gnu17, C++ is C++20 without exceptions or RTTI.

  python3 tools/build.py --target {darwin,linux,win32,ps5} [--lib {kit,gfx}] [--tests] [--run] [--bench]

The compilers are the cross toolchains this machine has (paths below; LLVM_BIN and PS5_SDK override the PS5 ones as in
the runtimes' build scripts). PS5 tests are compiled but not linked: a PS5 executable needs the title link recipe of
the runtimes (CRT, SDK platform library, signing), which a library has no business duplicating.
"""
import argparse
import concurrent.futures
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NX = Path('/Volumes/Working/Git/nx')
CROSS = NX / 'hookshot-cross'
LLVM_BIN = Path(os.environ.get('LLVM_BIN', '/opt/homebrew/opt/llvm@21/bin'))
PS5_SDK = Path(os.environ.get('PS5_SDK', NX / 'ps5' / 'sdk-ps5'))

COMMON_FLAGS = ['-O2', '-g', '-Wall', '-fno-strict-aliasing']
LANG_FLAGS = {'.c': ['-std=gnu17'], '.cpp': ['-std=c++20', '-fno-exceptions', '-fno-rtti']}
# Vulkan's headers are header-only and the same for every target: Homebrew's vulkan-headers keg holds nothing else.
VULKAN_INC = Path(os.environ.get('VULKAN_INC', '/opt/homebrew/opt/vulkan-headers/include'))
TARGET_NAMES = ('darwin', 'linux', 'win32', 'ps5')
# The PS5 flags of the runtimes' build (dkb-ps5 tools/build_game.py PS5_FLAGS): -fno-plt lets lld relax calls into the
# one PIE, -femulated-tls is the console's TLS model, Zen 2 is x86-64-v3 and more.
PS5_FLAGS = ['--target=x86_64-sie-ps5', '-isysroot', str(PS5_SDK), '-isystem', str(PS5_SDK / 'target' / 'include'),
             '-fno-plt', '-femulated-tls', '-fno-stack-protector', '-march=znver2', '-fdenormal-fp-math=dynamic']

TARGETS = {
    'darwin': dict(cc=['clang'], cxx=['clang++'], ar=['ar', 'rcs'], flags=[], link=['-lpthread'], exe='', link_tests=True),
    'linux': dict(cc=[str(CROSS / 'emsdk' / 'upstream' / 'bin' / 'clang'), '--target=x86_64-unknown-linux-gnu',
                      f'--sysroot={CROSS / "sysroot"}'],
                  cxx=[str(CROSS / 'emsdk' / 'upstream' / 'bin' / 'clang++'), '--target=x86_64-unknown-linux-gnu',
                       f'--sysroot={CROSS / "sysroot"}'],
                  ar=[str(CROSS / 'emsdk' / 'upstream' / 'bin' / 'llvm-ar'), 'rcs'], flags=[],
                  link=['-fuse-ld=lld', '-lpthread', '-ldl'], exe='', link_tests=True),
    'win32': dict(cc=['x86_64-w64-mingw32-gcc'], cxx=['x86_64-w64-mingw32-g++'], ar=['x86_64-w64-mingw32-ar', 'rcs'], flags=[], link=[], exe='.exe',
                  link_tests=True),
    'ps5': dict(cc=[str(LLVM_BIN / 'clang')], cxx=[str(LLVM_BIN / 'clang++')], ar=[str(LLVM_BIN / 'llvm-ar'), 'rcs'], flags=PS5_FLAGS, link=[], exe='',
                link_tests=False),
}
HOST = {'Darwin': 'darwin', 'Linux': 'linux', 'Windows': 'win32'}.get(platform.system())


def run(cmd):
    """Runs cmd; returns (ok, output)."""
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode == 0, ' '.join(cmd) + '\n' + p.stdout if p.returncode else p.stdout


def compile_all(jobs, t):
    """jobs: [(source, object)]. Compiles in parallel; exits on the first failure after all have finished."""
    def one(job):
        src, obj = job
        obj.parent.mkdir(parents=True, exist_ok=True)
        cc = t['cxx'] if src.suffix == '.cpp' else t['cc']
        return src, run(cc + t['flags'] + COMMON_FLAGS + LANG_FLAGS[src.suffix] + t['inc'] + ['-c', str(src), '-o', str(obj)])
    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        for src, (ok, out) in pool.map(one, jobs):
            if out.strip():
                print(out.rstrip(), file=sys.stderr)
            if not ok:
                print(f'build: {src.relative_to(ROOT)} failed', file=sys.stderr)
                failed = True
    if failed:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', required=True, choices=sorted(TARGETS))
    ap.add_argument('--lib', default='kit', choices=('kit', 'gfx'), help='the OS layer (default) or the graphics library')
    ap.add_argument('--tests', action='store_true', help='also build tests/t_*.c')
    ap.add_argument('--run', action='store_true', help='build the tests and run them (target must be this host)')
    ap.add_argument('--bench', action='store_true', help='build the tests and run the b_* benchmarks (this host)')
    args = ap.parse_args()
    if args.bench:
        args.run = True
    if args.run:
        args.tests = True
        if args.target != HOST:
            sys.exit(f'build: --run needs --target {HOST}, the host')

    if args.lib == 'gfx':
        return build_gfx(args)
    name = args.target
    t = dict(TARGETS[name])
    t['inc'] = ['-I', str(ROOT / 'include'), '-I', str(ROOT / 'src' / name), '-I', str(ROOT / 'src')]
    out = ROOT / 'build' / name
    srcs = [ROOT / 'src' / 'common.c', ROOT / 'src' / 'window.c'] + sorted((ROOT / 'src' / name).glob('*.c'))
    objs = [out / 'obj' / s.relative_to(ROOT / 'src').with_suffix('.o') for s in srcs]
    compile_all(list(zip(srcs, objs)), t)
    lib = out / 'libcradlekit.a'
    lib.unlink(missing_ok=True)   # ar rcs would keep the members of deleted sources
    ok, msg = run(t['ar'] + [str(lib)] + [str(o) for o in objs])
    if not ok:
        sys.exit(msg)
    print(f'build: {lib.relative_to(ROOT)} ({len(objs)} objects)')
    if not args.tests:
        return

    tests = sorted((ROOT / 'tests').glob('t_*.c')) + sorted((ROOT / 'tests').glob('b_*.c'))
    cfg_src = ROOT / 'tests' / 'test_config.c'
    tsrcs = [cfg_src] + tests
    tobjs = [out / 'tests' / 'obj' / (s.stem + '.o') for s in tsrcs]
    t['inc'] = t['inc'] + ['-I', str(ROOT / 'tests')]
    compile_all(list(zip(tsrcs, tobjs)), t)
    # What a program linking the backend must add (system libraries, frameworks, -static): one flag per line of
    # src/<target>/link.txt, kept beside the backend that needs them
    link_txt = ROOT / 'src' / args.target / 'link.txt'
    extra = [l.strip() for l in link_txt.read_text().splitlines() if l.strip() and not l.startswith('#')] \
        if link_txt.exists() else []
    if not t['link_tests']:
        print(f'build: {len(tests)} tests compiled, not linked (PS5 executables need the title link)')
        return
    exes = []
    for src, obj in zip(tests, tobjs[1:]):
        exe = out / 'tests' / (src.stem + t['exe'])
        ok, msg = run(t['cc'] + t['flags'] + ['-g', '-o', str(exe), str(obj), str(tobjs[0]), str(lib)] + t['link'] + extra)
        if not ok:
            sys.exit(msg)
        exes.append(exe)
    print(f'build: {len(exes)} tests in {(out / "tests").relative_to(ROOT)}')
    if args.run:
        run_tests(exes, args.bench)


def run_tests(exes, bench):
    """Runs the t_* executables (b_* with bench); exits 1 when one failed."""
    failed = 0
    sys.stdout.flush()
    for exe in exes:
        if exe.name.startswith('b_') != bench:
            continue
        code = subprocess.run([str(exe)]).returncode
        print(f'{exe.name}: {"ok" if code == 0 else f"FAILED ({code})"}', flush=True)
        failed += code != 0
    sys.exit(1 if failed else 0)



def build_gfx(args):
    """The graphics library: needs build/<target>/libcradlekit.a (built first, as without --lib)."""
    name = args.target
    t = dict(TARGETS[name])
    gfx = ROOT / 'gfx'
    out = ROOT / 'build' / name
    t['inc'] = ['-I', str(ROOT / 'include'), '-I', str(gfx / 'include'), '-I', str(gfx), '-isystem', str(VULKAN_INC)]
    kit = out / 'libcradlekit.a'
    sub = subprocess.run([sys.executable, str(Path(__file__)), '--target', name])
    if sub.returncode:
        sys.exit(sub.returncode)
    comps = sorted(d for d in gfx.iterdir() if d.is_dir() and d.name not in ('include', 'tests', 'tools', 'shaders'))
    srcs = []
    for d in comps:
        for folder in (d, d / name):
            srcs += sorted(p for p in folder.glob('*') if p.suffix in ('.c', '.cpp'))
    objs = [out / 'gfx' / 'obj' / s.relative_to(gfx).with_suffix('.o') for s in srcs]
    compile_all(list(zip(srcs, objs)), t)
    lib = out / 'libcradlegfx.a'
    lib.unlink(missing_ok=True)
    if objs:
        ok, msg = run(t['ar'] + [str(lib)] + [str(o) for o in objs])
        if not ok:
            sys.exit(msg)
    print(f'build: {lib.relative_to(ROOT)} ({len(objs)} objects from {len(comps)} components)')
    if not args.tests:
        return
    tdir = gfx / 'tests'
    tests = sorted(p for p in tdir.glob('*') if p.suffix in ('.c', '.cpp') and p.name[:2] in ('t_', 'b_'))
    cfg_src = ROOT / 'tests' / 'test_config.c'
    tsrcs = [cfg_src] + tests
    tobjs = [out / 'gfx' / 'tests' / 'obj' / (s.stem + '.o') for s in tsrcs]
    t['inc'] = t['inc'] + ['-I', str(ROOT / 'tests'), '-I', str(tdir)]
    compile_all(list(zip(tsrcs, tobjs)), t)
    link_txt = ROOT / 'src' / name / 'link.txt'
    extra = [l.strip() for l in link_txt.read_text().splitlines() if l.strip() and not l.startswith('#')] \
        if link_txt.exists() else []
    if not t['link_tests']:
        print(f'build: {len(tests)} graphics tests compiled, not linked (PS5 executables need the title link)')
        return
    exes = []
    for src, obj in zip(tests, tobjs[1:]):
        exe = out / 'gfx' / 'tests' / (src.stem + t['exe'])
        libs = ([str(lib)] if lib.exists() else []) + [str(kit)]
        ok, msg = run(t['cxx'] + t['flags'] + ['-g', '-o', str(exe), str(obj), str(tobjs[0])] + libs + t['link'] + extra)
        if not ok:
            sys.exit(msg)
        exes.append(exe)
    print(f'build: {len(exes)} graphics tests in {(out / "gfx" / "tests").relative_to(ROOT)}')
    if args.run:
        run_tests(exes, args.bench)


if __name__ == '__main__':
    main()
