# SPDX-License-Identifier: GPL-3.0-or-later
"""Build helpers shared by CradleKit and port build scripts."""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

SCRIPT = Path(__file__).resolve()
KIT_ROOT = SCRIPT.parent.parent


@contextmanager
def checked_lift(gen, profile, exefs, *, relift, generation=None, modules=None, mods_dir=None, image_path=None):
    """Validate a completed lift and keep it stable during the build."""
    # Use this kit's lifter without importing its NumPy-dependent generator.
    sys.path.insert(0, str(KIT_ROOT / 'lift'))
    try:
        from cradlelift import stamp
        from cradlelift.exefs import ExeFS
        from cradlelift.profile import Profile, load
    finally:
        sys.path.pop(0)
    gen = Path(gen)
    path = gen / stamp.STAMP
    if not gen.is_dir():
        raise SystemExit(f'{path}: lift stamp missing. Relift with {relift}')
    with ExitStack() as stack:
        try:
            stack.enter_context(stamp.lock_output(gen))
        except (ValueError, OSError) as error:
            raise SystemExit(str(error)) from None
        try:
            actual = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(actual, dict):
                raise ValueError('expected a JSON object')
        except (ValueError, OSError) as error:
            raise SystemExit(f'{path}: lift stamp missing or unreadable ({error}). Relift with {relift}') from None
        try:
            expected = stamp.inputs(load(profile) if profile is not None else Profile(), ExeFS(exefs),
                                    stamp.Generation(**(generation or {})), modules=modules,
                                    mods_dir=mods_dir, image_path=image_path)
        except (ValueError, OSError) as error:
            raise SystemExit(f'{path}: cannot check lift inputs ({error}). Relift with {relift}') from None
        changed = [name for name in expected if name not in actual or expected[name] != actual[name]]
        changed += sorted(actual.keys() - expected.keys())
        if changed:
            raise SystemExit(f'{path}: stale lift ({", ".join(changed)} changed). Relift with {relift}')
        yield expected


def physical_memory():
    """Return the host's physical memory in bytes, or zero when unavailable."""
    try:
        if sys.platform == 'darwin':
            value = subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True)
            return int(value)
        if os.name == 'nt':
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                    ('total', ctypes.c_uint64), ('available', ctypes.c_uint64),
                    ('pagefile', ctypes.c_uint64), ('available_pagefile', ctypes.c_uint64),
                    ('virtual', ctypes.c_uint64), ('available_virtual', ctypes.c_uint64),
                    ('extended_virtual', ctypes.c_uint64),
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.total
            return 0
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def compile_jobs(requested, bytes_per_job, memory_fraction):
    """Limit parallel compiles by CPU count and the caller's memory budget."""
    if requested is not None:
        if requested < 1:
            raise ValueError('compile job count must be positive')
        return requested
    if bytes_per_job <= 0 or not 0 < memory_fraction <= 1:
        raise ValueError('compile memory budget must have a positive job size and a fraction in (0, 1]')
    memory = int(physical_memory() * memory_fraction)
    return max(1, min(os.cpu_count() or 1, memory // bytes_per_job))


def find_ccache(requested=None, disabled=False):
    """Return the requested compiler cache, ccache on PATH, or None."""
    if disabled:
        return None
    path = requested or shutil.which('ccache')
    return Path(path) if path else None


def ninja_path(path):
    """Escape a path in a Ninja build statement."""
    return Path(path).as_posix().replace('$', '$$').replace(' ', '$ ').replace(':', '$:')


def ninja_arg(value):
    """Quote a command argument and escape Ninja variable expansion."""
    word = value.as_posix() if isinstance(value, Path) else str(value)
    quoted = subprocess.list2cmdline([word]) if os.name == 'nt' else shlex.quote(word)
    return quoted.replace('$', '$$')


def ninja_compiler(compiler, cache=None):
    """Render a compiler command with an optional cache wrapper."""
    return ' '.join(ninja_arg(word) for word in (cache, compiler) if word is not None)


def hot_chunks(gen, modules):
    """Generated translation units that the game build should compile at -O2."""
    result = set()
    for module in modules:
        directory = gen / module
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        if isinstance(manifest, dict):
            result.update(directory / name for name in manifest.get('hot_chunks', ()))
    return result


HOSTMARK_SOURCE = SCRIPT.parent / 'softwatch' / 'hostmark.c'
HOSTMARK_LIFT_FLAGS = ('-DRT_GPU_MARK_BITMAP', '-DPLAT_WIN_SPAN_CONST=PLAT_WIN_DEFAULT_SPAN')
@dataclass(frozen=True)
class HostMarkBuild:
    clang: Path
    include: Path
    dll: Path
    marker: Path
    game_sources: frozenset[Path]

    def marks_source(self, source):
        source = source.resolve()
        return (source.is_relative_to(KIT_ROOT / 'hos') and source.suffix == '.c'
                or source in self.game_sources)

    def object_dependencies(self):
        """Implicit Ninja dependencies for each instrumented object."""
        return f' | {ninja_path(self.marker)} {ninja_path(SCRIPT)}'

    def ninja_rules(self):
        clang = ninja_arg(self.clang)
        rpath = f' -Wl,-rpath,{ninja_arg(self.dll.parent)}' if os.name != 'nt' else ''
        command = ' '.join(ninja_arg(word) for word in (Path(sys.executable), SCRIPT, 'mark-object', self.marker))
        return [
            'rule hostmark',
            f'  command = {clang} -O2 -I {ninja_arg(self.include)} -MD -MF $out.d -MQ $out '
            f'$in {ninja_arg(self.dll)}{rpath} -o $out',
            '  deps = gcc',
            '  depfile = $out.d',
            '  description = HOSTMARK $out',
            '',
            'rule cc_host_marks',
            f'  command = {command} $in $out {clang} $rtflags',
            '  deps = gcc',
            '  depfile = $out.d',
            '  description = CC+MARK $in',
            '',
            f'build {ninja_path(self.marker)}: hostmark {ninja_path(HOSTMARK_SOURCE)} '
            f'| {ninja_path(self.dll)} {ninja_path(self.clang)}',
            '',
        ]


def _llvm_config_path(clang, major, flag, env):
    """The directory an llvm-config of the compiler's major version answers to flag, or None."""
    candidates = [clang.parent / f'llvm-config-{major}', clang.parent / 'llvm-config']
    for name in (f'llvm-config-{major}', 'llvm-config'):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for tool in candidates:
        if not tool.is_file():
            continue
        res = subprocess.run([str(tool), '--version'], capture_output=True, text=True, env=env)
        if res.returncode or res.stdout.strip().partition('.')[0] != major:
            continue
        res = subprocess.run([str(tool), flag], capture_output=True, text=True, env=env)
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip())
    return None


def _find_posix_llvm_lib(clang, major, deps, env):
    dirs = []   # (folder, whether its unversioned libLLVM is known to be the compiler's)
    libdir = _llvm_config_path(clang, major, '--libdir', env)
    if libdir:
        dirs.append((libdir, True))
    dirs.extend([(clang.parent.parent / 'lib', True), (clang.parent.parent / 'lib64', True)])
    if deps:
        dirs.append((deps / 'lib', False))
    seen = set()
    for d, matches in dirs:
        try:
            key = d.resolve()
        except OSError:
            continue
        if key in seen or not d.is_dir():
            continue
        seen.add(key)
        if sys.platform == 'darwin':
            names = [d / 'libLLVM.dylib'] if matches else []
            names.append(d / f'libLLVM-{major}.dylib')
        else:
            names = [d / f'libLLVM-{major}.so', d / f'libLLVM.so.{major}']
            names.extend(sorted(d.glob(f'libLLVM.so.{major}.*')))
            if matches:
                names.append(d / 'libLLVM.so')
        for lib in names:
            if lib.is_file():
                return lib
    return None


def prepare_hostmark(gen, clang, out, *, deps=None, llvm_include=None, env=None, game_sources=()):
    """Validate a marked lift and find the compiler's LLVM C API for Ninja."""
    clang = Path(clang)
    out = Path(out)
    deps = Path(deps) if deps else None
    abi = Path(gen) / 'rt_abi.h'
    if not abi.is_file() or not re.search(r'^#define RT_SOFT_WATCH_MARKS 1\b',
                                         abi.read_text(encoding='utf-8'), re.M):
        raise ValueError('software write watch needs a compatible lift; regenerate with dirty_marks = true, '
                         'dirty_marks_group = false and dirty_marks_skip = "none" or "frame"')
    version = subprocess.run([str(clang), '-dumpversion'], capture_output=True, text=True, env=env)
    major = version.stdout.strip().partition('.')[0]
    if version.returncode or not major.isdigit():
        raise ValueError(f'cannot determine the LLVM version of {clang}')
    if os.name == 'nt':
        dll = clang.parent / f'libLLVM-{major}.dll'
        if not dll.is_file():
            raise ValueError(f'{dll} not found; hostmark needs the LLVM DLL matching {clang.name}')
        marker = out / 'hostmark.exe'
        inc_candidates = [Path(llvm_include).resolve()] if llvm_include else [clang.parent.parent / 'include']
    else:
        # Apple numbers its clang by Xcode release, so its major names no LLVM version.
        banner = subprocess.run([str(clang), '--version'], capture_output=True, text=True, env=env)
        if 'Apple clang' in banner.stdout:
            raise ValueError(f'{clang} is Apple clang; hostmark needs an LLVM toolchain whose libLLVM matches the '
                             'compiler (for example Homebrew llvm)')
        dll = _find_posix_llvm_lib(clang, major, deps, env)
        if dll is None:
            raise ValueError(f'LLVM {major} shared library not found; hostmark needs libLLVM matching {clang.name}')
        marker = out / 'hostmark'
        if llvm_include:
            inc_candidates = [Path(llvm_include).resolve()]
        else:
            inc_candidates = []
            cfg_inc = _llvm_config_path(clang, major, '--includedir', env)
            if cfg_inc:
                inc_candidates.append(cfg_inc)
            inc_candidates.append(clang.parent.parent / 'include')
    if not llvm_include and deps:
        inc_candidates.append(deps / 'include')
    headers = ('Core.h', 'BitReader.h', 'BitWriter.h', 'Target.h')
    for include in inc_candidates:
        if all((include / 'llvm-c' / name).is_file() for name in headers):
            return HostMarkBuild(clang, include, dll, marker,
                                 frozenset(Path(source).resolve() for source in game_sources))
    raise ValueError(f'LLVM {major} C headers not found; provide the matching LLVM include folder')


def compile_marked_object(marker, source, obj, clang, flags):
    """Compile to bitcode, add native write marks, then emit the object."""
    raw = Path(obj + '.raw.bc')
    marked = Path(obj + '.bc')
    target_flags = []
    for i, flag in enumerate(flags):
        if flag.startswith(('--target=', '-target=')):
            target_flags.append(flag)
        elif flag in ('--target', '-target', '-arch'):
            target_flags.extend(flags[i:i + 2])
    try:
        subprocess.run([clang, *flags, '-DRT_HOST_STORES_MARKED=1', '-MD', '-MF', obj + '.d',
                        '-MQ', obj, '-emit-llvm', '-c', source, '-o', str(raw)], check=True)
        subprocess.run([marker, str(raw), str(marked)], check=True)
        subprocess.run([clang, *target_flags, '-x', 'ir', '-O2', '-Xclang', '-disable-llvm-passes',
                        '-c', str(marked), '-o', obj], check=True)
    finally:
        raw.unlink(missing_ok=True)
        marked.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build one native object with software write marks')
    parser.add_argument('action', choices=('mark-object',))
    parser.add_argument('marker')
    parser.add_argument('source')
    parser.add_argument('object')
    parser.add_argument('clang')
    parser.add_argument('flags', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        compile_marked_object(args.marker, args.source, args.object, args.clang, args.flags)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
