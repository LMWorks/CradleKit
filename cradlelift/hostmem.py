# SPDX-License-Identifier: GPL-3.0-or-later
# From DKB Recomp tools/hostmem.py @ 465a0f1; Linux and macOS readings added.
"""Memory the machine can still give to new processes, for sizing worker pools (stdlib only).

Windows: the physical memory not in use, capped by a job memory limit. Linux: MemAvailable. macOS: free plus inactive
and purgeable pages (vm_stat), what the kernel can hand out without paging. Elsewhere None.
"""
import ctypes
import subprocess
import sys

JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
LIMIT_PROCESS_MEMORY = 0x100
LIMIT_JOB_MEMORY = 0x200


if sys.platform == 'win32':
    import ctypes.wintypes as wt
else:   # the structures below only need the names
    class wt:
        DWORD = HANDLE = ctypes.c_uint32


class _MemStatus(ctypes.Structure):
    _fields_ = [('dwLength', wt.DWORD), ('dwMemoryLoad', wt.DWORD)] + \
               [(n, ctypes.c_ulonglong) for n in ('total', 'avail', 'tpf', 'apf', 'tv', 'av', 'aev')]


class _JobLimits(ctypes.Structure):
    _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong), ('PerJobUserTimeLimit', ctypes.c_longlong),
                ('LimitFlags', wt.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wt.DWORD),
                ('Affinity', ctypes.c_size_t), ('PriorityClass', wt.DWORD), ('SchedulingClass', wt.DWORD),
                ('r_ops', ctypes.c_ulonglong), ('w_ops', ctypes.c_ulonglong), ('o_ops', ctypes.c_ulonglong),
                ('r_bytes', ctypes.c_ulonglong), ('w_bytes', ctypes.c_ulonglong), ('o_bytes', ctypes.c_ulonglong),
                ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]


def _job_headroom():
    """Bytes left under the memory limit of the job object this process runs in, or None without such a limit."""
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.QueryInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.c_void_p]
    info = _JobLimits()
    # A null handle asks about the job of the calling process.
    if not k32.QueryInformationJobObject(None, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info),
                                         ctypes.sizeof(info), None):
        return None
    if info.LimitFlags & LIMIT_JOB_MEMORY:
        return max(0, info.JobMemoryLimit - info.PeakJobMemoryUsed)
    if info.LimitFlags & LIMIT_PROCESS_MEMORY:
        return info.ProcessMemoryLimit
    return None


def available_ram():
    """Bytes of memory new processes can take now, or None where unknown."""
    if sys.platform.startswith('linux'):
        try:
            for line in open('/proc/meminfo'):
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
        except OSError:
            return None
        return None
    if sys.platform == 'darwin':
        try:
            out = subprocess.run(['vm_stat'], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None
        page = int(out.split('page size of ')[1].split()[0]) if 'page size of ' in out else 4096
        pages = {k.strip(): int(v.strip().rstrip('.')) for k, v in
                 (line.split(':', 1) for line in out.splitlines()[1:] if ':' in line) if v.strip().rstrip('.').isdigit()}
        return page * sum(pages.get(k, 0) for k in ('Pages free', 'Pages inactive', 'Pages purgeable'))
    if sys.platform != 'win32':
        return None
    status = _MemStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    headroom = _job_headroom()
    return status.avail if headroom is None else min(status.avail, headroom)
