# SPDX-License-Identifier: GPL-3.0-or-later
"""Build helpers shared by CradleKit and port build scripts."""
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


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
