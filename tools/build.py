#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds build/<target>/libcradlekit.a from src/common.c, src/window.c (the guest window's core), src/window_table.c
(its dirty table, alone in its member so that an application can define its own) and src/<target>/*.c,
and with --tests every tests/t_*.c and tests/b_*.c into build/<target>/tests/<name>[.exe], linked against the library and
tests/test_config.c (the test's plat_config). --run runs the t_* tests; --bench runs the b_* benchmarks (never by
default: they take seconds and memory).

With --lib gfx it builds the graphics library instead (gfx/README.md): build/<target>/libcradlegfx.a from every
component folder gfx/<component>/ (its *.c and *.cpp, and those of its <target>/ subfolder), and the tests
gfx/tests/t_*.{c,cpp} and b_*, linked against the libraries (and x_*, command-line tools built the same way and never
run). A component folder may hold a build.txt for vendored code in subfolders, its include folders and extra flags
(component_config). --lib io does the same for the host input/output library
(window, input, audio: io/README.md), build/<target>/libcradleio.a. C is gnu17, C++ is C++20 without exceptions or RTTI.

  python3 tools/build.py --target {darwin,linux,win32,ps5} [--lib {kit,gfx,io}] [--tests] [--run] [--bench]
                        [--media LIST] [--media-deps DIR] [--gen DIR]

--gen (hos only) is the lifter's output folder the HOS library is built for: its rt_abi.h (the lifted functions'
calling convention, lift/cradlelift/options.py `abi`) goes on the include path before lift/rt, so lift/rt/cpu.h and
hos/kernel follow it. Without it HOS is built for the C convention.

--media (io only) is the game's list of codecs and containers for io/media (io/media/README.md): a comma list of
h264, hevc, vp9, av1, aac, mp4, webm, ivf, raw, or `all` (the default) or `none`. It becomes -DCIO_MEDIA_<NAME>=1 and,
when FFmpeg is found in --media-deps (default $CRADLEKIT_DEPS/<target>, CRADLEKIT_DEPS defaulting to
/Volumes/Working/Git/nx/cradlekit-deps; io/media/deps/build_ffmpeg.sh makes it), -DCIO_MEDIA_FFMPEG=1 with its
headers, and the tests link it (pkg-config of that folder).

The compilers are the cross toolchains this machine has (paths below; LLVM_BIN and PS5_SDK override the PS5 ones as in
the runtimes' build scripts). PS5 tests are compiled but not linked: a PS5 executable needs the title link recipe of
the runtimes (CRT, SDK platform library, signing), which a library has no business duplicating.
"""
import argparse
import concurrent.futures
import contextlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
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
# HOS on the Windows target: Homebrew's LLVM with the MinGW-w64 sysroot (the GCC toolchain of the other libraries lacks
# the clang builtins of lift/rt/cpu.h)
MINGW_CLANG = Path(os.environ.get('MINGW_CLANG', '/opt/homebrew/opt/llvm/bin/clang'))
MINGW_SYSROOT = Path(os.environ.get('MINGW_SYSROOT', '/opt/homebrew/opt/mingw-w64/toolchain-x86_64'))
# The PS5 flags of the runtimes' build (dkb-ps5 tools/build_game.py PS5_FLAGS): -fno-plt lets lld relax calls into the
# one PIE, -femulated-tls is the console's TLS model, Zen 2 is x86-64-v3 and more.
PS5_FLAGS = ['--target=x86_64-sie-ps5', '-isysroot', str(PS5_SDK), '-isystem', str(PS5_SDK / 'target' / 'include'),
             # Upstream clang advertises preserve_all on Prospero but rejects it when applied (platform.h's
             # PLAT_MIRROR_SLOW): the plain C convention instead.
             '-Dpreserve_all=unused', '-fno-plt', '-femulated-tls', '-fno-stack-protector', '-march=znver2',
             '-fdenormal-fp-math=dynamic']

TARGETS = {
    'darwin': dict(cc=['clang'], cxx=['clang++'], ar=['ar', 'rcs'], flags=[], link=['-lpthread'], exe='', link_tests=True),
    'linux': dict(cc=[str(CROSS / 'emsdk' / 'upstream' / 'bin' / 'clang'), '--target=x86_64-unknown-linux-gnu',
                      f'--sysroot={CROSS / "sysroot"}'],
                  cxx=[str(CROSS / 'emsdk' / 'upstream' / 'bin' / 'clang++'), '--target=x86_64-unknown-linux-gnu',
                       f'--sysroot={CROSS / "sysroot"}'],
                  ar=[str(CROSS / 'emsdk' / 'upstream' / 'bin' / 'llvm-ar'), 'rcs'], flags=[],
                  link=['-fuse-ld=lld', '-lpthread', '-ldl'], exe='', link_tests=True),
    # (-mno-ms-bitfields: MinGW lays C bit-fields out as MSVC does by default; Eden's instruction decoders in gfx/shader
    # and HOS's NVN state words over guest memory are written for the Itanium layout every other target has: an F16
    # operand decoded wrong failed translations on Windows only, as in ragingloop-cradle's build)
    'win32': dict(cc=['x86_64-w64-mingw32-gcc'], cxx=['x86_64-w64-mingw32-g++'], ar=['x86_64-w64-mingw32-ar', 'rcs'],
                  flags=['-mno-ms-bitfields'], link=[], exe='.exe', link_tests=True),
    # (C++: the SDK's libc++ headers before its C headers, as the runtimes' link scripts compile app_crt.cpp)
    'ps5': dict(cc=[str(LLVM_BIN / 'clang')],
                cxx=[str(LLVM_BIN / 'clang++'), '-isystem', str(PS5_SDK / 'target' / 'include' / 'c++' / 'v1')], ar=[str(LLVM_BIN / 'llvm-ar'), 'rcs'], flags=PS5_FLAGS, link=[], exe='',
                link_tests=False),
}
HOST = {'Darwin': 'darwin', 'Linux': 'linux', 'Windows': 'win32'}.get(platform.system())


LOCK_HELD = 'CRADLEKIT_BUILD_LOCK_HELD'   # set for the kit build a component build starts under its own lock


@contextlib.contextmanager
def target_lock(target):
    """One build of a target at a time: they share build/<target>. The OS drops the lock when the process ends."""
    if os.environ.get(LOCK_HELD) == target:
        yield
        return
    path = ROOT / 'build' / target / '.build-lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a+b') as f:
        if os.name == 'nt':
            import msvcrt

            def acquire():
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        waiting = False
        while True:
            try:
                acquire()
                break
            except (BlockingIOError, PermissionError):
                if not waiting:
                    print(f'build: waiting for another {target} build', file=sys.stderr, flush=True)
                    waiting = True
                time.sleep(0.2)
        yield


def archive(t, lib, objs):
    """Writes lib from objs, complete or not at all. A new file: ar rcs would keep the members of deleted sources."""
    pending = lib.with_name(lib.name + '.tmp')
    pending.unlink(missing_ok=True)
    ok, msg = run(t['ar'] + [str(pending)] + [str(o) for o in objs])
    if not ok:
        pending.unlink(missing_ok=True)
        sys.exit(msg)
    pending.replace(lib)


def run(cmd):
    """Runs cmd; returns (ok, output)."""
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode == 0, ' '.join(cmd) + '\n' + p.stdout if p.returncode else p.stdout


def compile_cached(cmd, obj, incremental):
    dep = obj.with_suffix('.d')
    stamp = obj.with_suffix('.cmd')
    if not incremental:
        stamp.unlink(missing_ok=True)
        return run(cmd)
    # Include compiler identity and environment paths that can affect implicit headers.
    compiler = Path(shutil.which(cmd[0]) or cmd[0]).resolve()
    try:
        compiler_mtime = compiler.stat().st_mtime_ns
    except OSError:
        return run(cmd)
    key = json.dumps(['start-time', cmd, str(compiler), compiler_mtime,
                      [os.environ.get(k) for k in ('SDKROOT', 'DEVELOPER_DIR', 'CPATH', 'C_INCLUDE_PATH',
                                                  'CPLUS_INCLUDE_PATH', 'MACOSX_DEPLOYMENT_TARGET')]])
    try:
        if stamp.read_text() == key:
            deps = dep.read_text().replace('\\\n', '').partition(': ')[2]
            paths = shlex.split(deps.replace('$$', '$'))
            started = stamp.stat().st_mtime_ns
            if obj.exists() and paths and all(Path(f).stat().st_mtime_ns < started for f in paths):
                return True, ''
    except (OSError, ValueError):
        pass
    # The stamp keeps the time the compile started, on the file system's clock: a header saved while it ran is newer.
    stamp.write_text('')
    started = stamp.stat().st_mtime_ns
    ok, out = run(cmd + ['-MD', '-MF', str(dep), '-MT', 'object'])
    if ok:
        pending = obj.with_suffix('.cmd.tmp')
        pending.write_text(key)
        os.utime(pending, ns=(started, started))
        pending.replace(stamp)
    return ok, out


def compile_all(jobs, t, workers, incremental=False):
    """jobs: [(source, object)] or [(source, object, extra flags)]. Compiles in parallel; exits on the first failure
    after all have finished."""
    def one(job):
        src, obj = job[0], job[1]
        extra = job[2] if len(job) > 2 else []
        obj.parent.mkdir(parents=True, exist_ok=True)
        cc = t['cxx'] if src.suffix == '.cpp' else t['cc']
        cmd = (cc + t['flags'] + COMMON_FLAGS + LANG_FLAGS[src.suffix] + t['inc'] + extra +
               ['-c', str(src), '-o', str(obj)])
        return src, compile_cached(cmd, obj, incremental)
    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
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
    ap.add_argument('--lib', default='kit', choices=('kit', 'gfx', 'io', 'hos'),
                    help='the OS layer (default), the graphics library, the host input/output library or the HOS library')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 4, help='maximum concurrent compile jobs')
    ap.add_argument('--incremental', action='store_true', help='reuse objects with unchanged compiler arguments and headers')
    ap.add_argument('--tests', action='store_true', help='also build the tests')
    ap.add_argument('--test', metavar='NAME', help='build just this test, by its filename stem')
    ap.add_argument('--test-arg', action='append', default=[], help='argument for the selected test (repeatable)')
    ap.add_argument('--run', action='store_true', help='build the tests and run them (target must be this host)')
    ap.add_argument('--bench', action='store_true', help='build the tests and run the b_* benchmarks (this host)')
    ap.add_argument('--media', default='all', help='io/media: codecs and containers to build (comma list, all, none)')
    ap.add_argument('--media-deps', default=None, help='io/media: the FFmpeg prefix (include/, lib/)')
    ap.add_argument('--gen', type=Path, default=None, help="hos: the lifted output whose rt_abi.h to build for")
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error('--jobs must be positive')
    if args.test_arg and not (args.test and args.run):
        ap.error('--test-arg requires --test and --run')
    if args.test:
        args.tests = True
    if args.bench:
        args.run = True
    if args.run:
        args.tests = True
        if args.target != HOST:
            sys.exit(f'build: --run needs --target {HOST}, the host')

    with target_lock(args.target):
        if args.lib != 'kit':
            build_component_lib(args, args.lib)
        else:
            build_kit(args)


def build_kit(args):
    name = args.target
    t = dict(TARGETS[name])
    t['inc'] = ['-I', str(ROOT / 'include'), '-I', str(ROOT / 'src' / name), '-I', str(ROOT / 'src')]
    out = ROOT / 'build' / name
    srcs = [ROOT / 'src' / 'common.c', ROOT / 'src' / 'window.c', ROOT / 'src' / 'window_table.c', ROOT / 'src' / 'soft_watch.c'] + \
        sorted((ROOT / 'src' / name).glob('*.c'))
    objs = [out / 'obj' / s.relative_to(ROOT / 'src').with_suffix('.o') for s in srcs]
    compile_all(list(zip(srcs, objs)), t, args.jobs, args.incremental)
    lib = out / 'libcradlekit.a'
    archive(t, lib, objs)
    print(f'build: {lib.relative_to(ROOT)} ({len(objs)} objects)')
    if not args.tests:
        return

    tests = sorted((ROOT / 'tests').glob('t_*.c')) + sorted((ROOT / 'tests').glob('b_*.c'))
    tests = select_tests(tests, args.test)
    cfg_src = ROOT / 'tests' / 'test_config.c'
    tsrcs = [cfg_src] + tests
    tobjs = [out / 'tests' / 'obj' / (s.stem + '.o') for s in tsrcs]
    t['inc'] = t['inc'] + ['-I', str(ROOT / 'tests')]
    compile_all(list(zip(tsrcs, tobjs)), t, args.jobs, args.incremental)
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
        run_tests(exes, args.bench, args.test_arg)


def select_tests(tests, name):
    if not name:
        return tests
    selected = [test for test in tests if test.stem == name]
    if len(selected) != 1:
        sys.exit(f'build: expected one test named {name!r}, found {len(selected)}')
    return selected


def run_tests(exes, bench, args=()):
    """Runs the t_* executables (b_* with bench); exits 1 when one failed."""
    failed = 0
    sys.stdout.flush()
    for exe in exes:
        if exe.name.startswith('x_') or exe.name.startswith('b_') != bench:
            continue
        code = subprocess.run([str(exe), *args]).returncode
        print(f'{exe.name}: {"ok" if code == 0 else f"FAILED ({code})"}', flush=True)
        failed += code != 0
    sys.exit(1 if failed else 0)



COMPONENT_LIBS = {'gfx': 'libcradlegfx.a', 'io': 'libcradleio.a', 'hos': 'libcradlehos.a'}
MEDIA_NAMES = ('h264', 'hevc', 'vp9', 'av1', 'aac', 'mp4', 'webm', 'ivf', 'raw')
CRADLEKIT_DEPS = Path(os.environ.get('CRADLEKIT_DEPS', NX / 'cradlekit-deps'))


def media_setup(args):
    """io/media's build list: (compile flags, test link flags) from --media and --media-deps."""
    names = [] if args.media == 'none' else list(MEDIA_NAMES) if args.media == 'all' else \
        [n.strip() for n in args.media.split(',') if n.strip()]
    for n in names:
        if n not in MEDIA_NAMES:
            sys.exit(f'build: --media: unknown name {n} (known: {", ".join(MEDIA_NAMES)})')
    flags = [f'-DCIO_MEDIA_{n.upper()}=1' for n in names]
    if not names:
        return flags, []
    # The system back ends' libraries (VideoToolbox direct, Media Foundation), with or without FFmpeg
    system = {'darwin': ['-framework', 'VideoToolbox', '-framework', 'CoreMedia', '-framework', 'CoreVideo',
                         '-framework', 'CoreFoundation', '-framework', 'CoreServices'],
              'win32': ['-lmfplat', '-lmfuuid', '-ld3d11', '-ldxgi', '-lole32', '-luuid']}.get(args.target, [])
    deps = Path(args.media_deps) if args.media_deps else CRADLEKIT_DEPS / args.target
    if not (deps / 'include' / 'libavcodec' / 'avcodec.h').exists():
        print(f'build: io/media: no FFmpeg in {deps} (io/media/deps/build_ffmpeg.sh): only the system decoders are built',
              file=sys.stderr)
        return flags, system
    flags += ['-DCIO_MEDIA_FFMPEG=1', '-isystem', str(deps / 'include')]
    vpx = []
    if 'vp9' in names and (deps / 'include' / 'vpx' / 'vp8dx.h').exists():   # libvpx's VP9 decoder (CIO_MB_LIBVPX)
        flags.append('-DCIO_MEDIA_LIBVPX=1')
        vpx = [str(deps / 'lib' / 'libvpx.a')]
    env = dict(os.environ, PKG_CONFIG_LIBDIR=f'{deps}/lib/pkgconfig:{deps}/libdata/pkgconfig', PKG_CONFIG_PATH='')
    pcs = [pc for pc in ('libavformat', 'libavcodec', 'libavutil') if
           (deps / 'lib' / 'pkgconfig' / f'{pc}.pc').exists() or (deps / 'libdata' / 'pkgconfig' / f'{pc}.pc').exists()]
    shared = (deps / 'bin').is_dir() and any((deps / 'bin').glob('avcodec-*.dll'))
    p = subprocess.run(['pkg-config'] + ([] if shared else ['--static']) + ['--libs'] + pcs, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode:
        sys.exit(f'build: pkg-config for {deps}: {p.stdout}')
    link = p.stdout.split()
    if shared:   # (Windows links -static: the DLLs' import libraries are named by path)
        link = [str(deps / 'lib' / f'lib{w[2:]}.dll.a') if w.startswith('-l') and (deps / 'lib' / f'lib{w[2:]}.dll.a').exists()
                else w for w in link]
    return flags, vpx + link + system


# Header-only packages a component's build.txt may name as $NAME (Homebrew's kegs, the same for every target)
HEADER_PACKAGES = {'SPIRV_INC': os.environ.get('SPIRV_INC', '/opt/homebrew/opt/spirv-headers/include')}


def component_config(d, target):
    """A component's optional build.txt: `sources:` globs (relative to the component, ** allowed) of vendored code in
    subfolders, `include:` folders (relative, or $NAME of HEADER_PACKAGES), `flags:` for all of its files,
    `vendored_flags:` for the vendored ones only, and `flags_<target>:` for one target. Lines starting with # are
    comments; a key may repeat."""
    cfg = {'sources': [], 'include': [], 'flags': [], 'vendored_flags': []}
    f = d / 'build.txt'
    if not f.exists():
        return cfg
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or ':' not in line:
            continue
        key, val = (s.strip() for s in line.split(':', 1))
        words = val.split()
        if key == 'sources':
            cfg['sources'] += words
        elif key == 'include':
            for w in words:
                if w.startswith('$'):
                    pkg, _, rest = w[1:].partition('/')
                    w = str(Path(HEADER_PACKAGES[pkg]) / rest) if rest else HEADER_PACKAGES[pkg]
                    cfg['include'] += ['-isystem', w]
                else:
                    cfg['include'] += ['-I', str(d / w)]
        elif key in ('flags', 'vendored_flags'):
            cfg[key] += words
        elif key == f'flags_{target}':
            cfg['flags'] += words
    return cfg


def build_component_lib(args, which):
    """A library made of component folders (gfx/ or io/): needs build/<target>/libcradlekit.a (built first, as without
    --lib). Its tests link it, the OS layer and, for io, the graphics library when that has been built."""
    name = args.target
    t = dict(TARGETS[name])
    gfx = ROOT / which
    out = ROOT / 'build' / name
    t['inc'] = ['-I', str(ROOT / 'include'), '-I', str(ROOT / 'gfx' / 'include'), '-I', str(ROOT / 'io' / 'include'),
                '-I', str(gfx), '-isystem', str(VULKAN_INC)]
    if which == 'hos':
        # HOS compiles against the lifted code's guest model (lift/rt: cpu.h, dispatch.h), whose clang builtins GCC
        # lacks: the Windows target uses clang with the MinGW sysroot there. Its components include each other's
        # internal headers by name.
        t['inc'] += (['-I', str(args.gen.resolve())] if args.gen else []) + \
            ['-I', str(ROOT / 'hos' / 'include'), '-I', str(ROOT / 'lift' / 'rt')]
        t['inc'] += [w for d in sorted((ROOT / 'hos').iterdir()) if d.is_dir() and d.name not in ('include', 'tests', 'engines')
                     for w in ('-I', str(d))]
        if name == 'win32':
            t['cc'] = [str(MINGW_CLANG), '--target=x86_64-w64-mingw32', f'--sysroot={MINGW_SYSROOT}', '-march=x86-64-v3']
    # Vendored public headers of link-time dependencies the application provides (io: SDL3), <lib>/third_party/*/include
    for inc in sorted((gfx / 'third_party').glob('*/include')):
        t['inc'] += ['-isystem', str(inc)]
    media_link = []
    if which == 'io':
        media_flags, media_link = media_setup(args)
        t['flags'] = t['flags'] + media_flags
    elif which == 'hos':   # (its tests of the media services run io/media: its decoders' libraries, --media-deps)
        media_link = media_setup(args)[1]
    kit = out / 'libcradlekit.a'
    kit_cmd = [sys.executable, str(Path(__file__)), '--target', name, '--jobs', str(args.jobs)]
    if args.incremental:
        kit_cmd.append('--incremental')
    sub = subprocess.run(kit_cmd, env=dict(os.environ, **{LOCK_HELD: name}))
    if sub.returncode:
        sys.exit(sub.returncode)
    comps = sorted(d for d in gfx.iterdir() if d.is_dir() and d.name not in ('include', 'tests', 'tools', 'shaders', 'third_party', 'engines'))
    srcs, extras = [], []
    for d in comps:
        cfg = component_config(d, name)
        own = []
        for folder in (d, d / name):
            own += sorted(p for p in folder.glob('*') if p.suffix in ('.c', '.cpp'))
        vendored = sorted({p for pat in cfg['sources'] for p in d.glob(pat) if p.suffix in ('.c', '.cpp')})
        srcs += own + vendored
        extras += [cfg['include'] + cfg['flags']] * len(own) + \
            [cfg['include'] + cfg['flags'] + cfg['vendored_flags']] * len(vendored)
    objs = [out / which / 'obj' / s.relative_to(gfx).with_suffix('.o') for s in srcs]
    compile_all(list(zip(srcs, objs, extras)), t, args.jobs, args.incremental)
    lib = out / COMPONENT_LIBS[which]
    if objs:
        archive(t, lib, objs)
    else:
        lib.unlink(missing_ok=True)
    print(f'build: {lib.relative_to(ROOT)} ({len(objs)} objects from {len(comps)} components)')
    if not args.tests:
        return
    tdir = gfx / 'tests'
    # (x_*: command-line tools linked like the tests and never run by --run, e.g. x_shader_tool)
    tests = sorted(p for p in tdir.glob('*') if p.suffix in ('.c', '.cpp') and p.name[:2] in ('t_', 'b_', 'x_'))
    tests = select_tests(tests, args.test)
    cfg_src = ROOT / 'tests' / 'test_config.c'
    # Per-target test support linked into every test (<lib>/tests/support_<target>.*: io's SDL3 stand-in where the
    # sysroot has no SDL3) and the flags of <lib>/tests/link_<target>.txt (io: SDL3 and system libraries)
    support = sorted(p for p in tdir.glob(f'support_{name}.*') if p.suffix in ('.c', '.cpp'))
    tsrcs = [cfg_src] + support + tests
    tobjs = [out / which / 'tests' / 'obj' / (s.stem + '.o') for s in tsrcs]
    t['inc'] = t['inc'] + ['-I', str(ROOT / 'tests'), '-I', str(tdir)]
    compile_all(list(zip(tsrcs, tobjs)), t, args.jobs, args.incremental)
    extra = []
    for link_txt in (ROOT / 'src' / name / 'link.txt', tdir / f'link_{name}.txt'):
        if link_txt.exists():
            extra += [l.strip() for l in link_txt.read_text().splitlines() if l.strip() and not l.startswith('#')]
    if not t['link_tests']:
        print(f'build: {len(tests)} {which} tests compiled, not linked (PS5 executables need the title link)')
        return
    exes = []
    for src, obj in zip(tests, tobjs[1 + len(support):]):
        exe = out / which / 'tests' / (src.stem + t['exe'])
        gfxlib, iolib = out / COMPONENT_LIBS['gfx'], out / COMPONENT_LIBS['io']
        # (hos: also the I/O library when it has been built, which brings io/media, and the graphics library)
        libs = ([str(lib)] if lib.exists() else []) + ([str(iolib)] if which == 'hos' and iolib.exists() else []) \
            + ([str(gfxlib)] if which in ('io', 'hos') and gfxlib.exists() else []) + [str(kit)]
        ok, msg = run(t['cxx'] + t['flags'] + ['-g', '-o', str(exe), str(obj), str(tobjs[0])] +
                      [str(o) for o in tobjs[1:1 + len(support)]] + libs + media_link + t['link'] + extra)
        if not ok:
            sys.exit(msg)
        if name == 'win32' and which == 'gfx' and src.stem == 't_driver_preset':
            for fixture in ('driver/preset_ps5.txt', 'driver/ps5/env.default.txt'):
                dest = exe.parent / fixture
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(gfx / fixture, dest)
        exes.append(exe)
    print(f'build: {len(exes)} {which} tests in {(out / which / "tests").relative_to(ROOT)}')
    if args.run:
        run_tests(exes, args.bench, args.test_arg)


if __name__ == '__main__':
    main()
