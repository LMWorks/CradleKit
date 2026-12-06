// SPDX-License-Identifier: GPL-3.0-or-later
// Windows x64 sampling. Only context capture and bounded unwind run while a guest thread is suspended.
#include "hot_sample.h"

#if defined(_WIN32) && defined(__x86_64__)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <inttypes.h>
#include <stdlib.h>

#include "cfg.h"
#include "cradlehos/hos.h"
#include "host.h"
#include "outline_count.h"
#include "platform.h"

enum { TARGETS = 512 };
typedef struct { HANDLE handle; int live, role; } Target;
typedef struct {
    uintptr_t base, end;
    const RUNTIME_FUNCTION *table;
    size_t count;
} Image;

static HotSample sample;
static RtModule modules[16];
static Image images[3];   // executable, ntdll, KernelBase
static uintptr_t waits[16];
static size_t nwaits;
static Target targets[TARGETS];
static PlatMutex target_lock = PLAT_MUTEX_INIT;
static _Thread_local Target *self;
static int enabled, stopping, exit_done;
static PlatMutex exit_lock = PLAT_MUTEX_INIT;
static uint64_t frame, registration_failures;
static HANDLE stop, timer;
static PlatThread *sampler;
static char report_path[PLAT_PATH_MAX * 3];

void hos_hot_thread_enter(int role) {
    if (self || !__atomic_load_n(&enabled, __ATOMIC_ACQUIRE)) return;
    HANDLE handle = NULL;
    if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &handle,
                         THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, 0)) {
        __atomic_add_fetch(&registration_failures, 1, __ATOMIC_RELAXED);
        return;
    }
    plat_mutex_lock(&target_lock);
    if (__atomic_load_n(&enabled, __ATOMIC_RELAXED)) {
        for (int i = 0; i < TARGETS; i++)
            if (!targets[i].handle) {
                self = &targets[i];
                *self = (Target){handle, 1, role};
                handle = NULL;
                break;
            }
        if (handle) __atomic_add_fetch(&registration_failures, 1, __ATOMIC_RELAXED);
    }
    plat_mutex_unlock(&target_lock);
    if (handle) CloseHandle(handle);
}

void hos_hot_thread_leave(void) {
    if (!self) return;
    plat_mutex_lock(&target_lock);
    self->live = 0;
    self = NULL;
    plat_mutex_unlock(&target_lock);
}

void hos_hot_worker_enter(uint64_t entry, uint64_t arg) {
    if (!__atomic_load_n(&enabled, __ATOMIC_ACQUIRE)) return;
    HosSampleRole hint = hos_game.sample_worker_role ? hos_game.sample_worker_role(entry, arg) : HOS_SAMPLE_WORKER;
    hos_hot_thread_enter(hint == HOS_SAMPLE_RENDER ? HOT_RENDER : hint == HOS_SAMPLE_AUDIO ? HOT_AUDIO : HOT_WORKER);
}

void hos_hot_frame(uint64_t n) {
    if (!__atomic_load_n(&enabled, __ATOMIC_RELAXED)) return;
    uint64_t old = __atomic_load_n(&frame, __ATOMIC_RELAXED);
    while (old < n && !__atomic_compare_exchange_n(&frame, &old, n, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

static Image image(HMODULE module) {
    if (!module) return (Image){0};
    uintptr_t base = (uintptr_t)module;
    const IMAGE_DOS_HEADER *dos = (const void *)base;
    const IMAGE_NT_HEADERS64 *pe = (const void *)(base + dos->e_lfanew);
    IMAGE_DATA_DIRECTORY d = pe->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    return (Image){base, base + pe->OptionalHeader.SizeOfImage, (const void *)(base + d.VirtualAddress),
                   d.Size / sizeof(RUNTIME_FUNCTION)};
}

static const Image *containing(uintptr_t pc) {
    for (size_t i = 0; i < sizeof images / sizeof *images; i++)
        if (images[i].base && pc >= images[i].base && pc < images[i].end) return &images[i];
    return NULL;
}

static uintptr_t lifted_end(uintptr_t begin) {
    DWORD64 base = 0;
    if (!containing(begin)) return 0;
    PRUNTIME_FUNCTION f = RtlLookupFunctionEntry(begin, &base, NULL);
    return f && begin == base + f->BeginAddress ? base + f->EndAddress : 0;
}

#ifdef PLAT_MIRROR_LIFT_OUTLINE
static const char *coverage_ids[sizeof modules / sizeof *modules];
static size_t coverage_offsets[1 + sizeof modules / sizeof *modules];
static int coverage_modules;
static const char *coverage_path;

static size_t coverage_slot(uint64_t guest) {
    for (int i = 0; i < coverage_modules; i++) {
        const RtModule *m = &modules[i];
        if (guest < m->base || guest - m->base >= m->size) continue;
        size_t lo = 0, hi = m->count;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (m->addrs[mid] < guest) lo = mid + 1;
            else hi = mid;
        }
        if (lo < m->count && m->addrs[lo] == guest) return coverage_offsets[i] + lo;
        break;
    }
    return coverage_offsets[coverage_modules];
}

static void coverage_write(void *unused) {
    (void)unused;
    const size_t unknown = coverage_offsets[coverage_modules];
    const size_t slots = unknown + 1;
    uint64_t *counts = calloc(slots, sizeof *counts);
    if (!counts) {
        rt_log("MIRROR coverage: cannot allocate final counters");
        return;
    }
    uint64_t dropped;
    if (!plat_outline_count_finish(counts, &dropped)) {
        free(counts);
        return;
    }
    size_t size, functions;
    char *text = hot_coverage_text(modules, coverage_ids, coverage_modules, counts, dropped, &size, &functions);
    if (text && plat_file_write_atomic(coverage_path, text, size))
        rt_log("MIRROR coverage: wrote %zu functions to %s (unmapped=%" PRIu64 ", dropped=%" PRIu64 ")",
               functions, coverage_path, counts[unknown], dropped);
    else rt_log("MIRROR coverage: cannot write %s", coverage_path);
    free(text);
    free(counts);
}

static void coverage_finish(void) {
    static PlatOnce once = {0};
    plat_once(&once, coverage_write, NULL);
}

static void coverage_init(const char *path, int count) {
    if (count <= 0) {
        rt_log("MIRROR coverage: no lifted function table");
        return;
    }
    for (int i = 0; i < count; i++) {
        for (int j = 0; j < ldr_count(); j++) {
            const RtLoaded *m = ldr_module(j);
            if (!strcmp(m->name, modules[i].name)) {
                coverage_ids[i] = m->build_id;
                break;
            }
        }
        if (!coverage_ids[i] || !*coverage_ids[i]) {
            rt_log("MIRROR coverage: no loaded build ID for %s", modules[i].name);
            return;
        }
        coverage_offsets[i + 1] = coverage_offsets[i] + modules[i].count;
    }
    coverage_modules = count;
    coverage_path = path;
    plat_outline_count_start(coverage_offsets[count] + 1, coverage_slot);
    hos_on_exit(coverage_finish);
    rt_log("MIRROR coverage: recording to %s (%zu lifted entries)", path, coverage_offsets[count]);
}
#endif

// Static PE tables are sorted by RVA. Look them up directly while suspended to avoid the loader and dynamic
// function-table locks. The only images touched here are the executable and two process-lifetime system DLLs.
static const RUNTIME_FUNCTION *unwind_entry(const Image *im, uintptr_t pc) {
    DWORD off = (DWORD)(pc - im->base);
    size_t lo = 0, hi = im->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const RUNTIME_FUNCTION *f = &im->table[mid];
        if (off < f->BeginAddress) hi = mid;
        else if (off >= f->EndAddress) lo = mid + 1;
        else return f;
    }
    return NULL;
}

static int is_wait(uintptr_t pc) {
    for (size_t i = 0; i < nwaits; i++)
        if (pc >= waits[i] && pc - waits[i] < 0x20) return 1;
    return 0;
}

static void find_waits(HMODULE ntdll) {
    static const char *names[] = {
        "NtWaitForSingleObject", "NtWaitForMultipleObjects", "NtWaitForMultipleObjects32", "NtDelayExecution",
        "NtSignalAndWaitForSingleObject", "NtWaitForAlertByThreadId", "NtWaitForKeyedEvent",
        "NtRemoveIoCompletion", "NtRemoveIoCompletionEx", "NtReplyWaitReceivePort", "NtAlpcSendWaitReceivePort",
        "NtWaitForWorkViaWorkerFactory",
    };
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
        FARPROC fn = GetProcAddress(ntdll, names[i]);
        if (fn) waits[nwaits++] = (uintptr_t)fn;
    }
}

static size_t unwind(CONTEXT *c, uintptr_t pcs[HOT_DEPTH]) {
    MEMORY_BASIC_INFORMATION mem;
    if (!VirtualQuery((void *)(uintptr_t)c->Rsp, &mem, sizeof mem) || mem.State != MEM_COMMIT ||
        (mem.Protect & (PAGE_NOACCESS | PAGE_GUARD))) return 1;
    uintptr_t low = (uintptr_t)mem.BaseAddress, high = low + mem.RegionSize;
    for (size_t n = 1; n < HOT_DEPTH; n++) {
        DWORD64 sp = c->Rsp;
        uintptr_t pc = pcs[n - 1];
        const Image *im = containing(pc);
        if (!im || sp < low || sp > high || high - sp < sizeof(DWORD64) || (sp & 7)) return n;
        const RUNTIME_FUNCTION *f = unwind_entry(im, pc);
        if (f) {
            PVOID data;
            DWORD64 establisher;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, im->base, pc, (PRUNTIME_FUNCTION)f, c, &data, &establisher, NULL);
        } else {
            // x64 leaf without .pdata: its return address sits on top of the stack.
            if (!ReadProcessMemory(GetCurrentProcess(), (void *)(uintptr_t)sp, &c->Rip, sizeof c->Rip, NULL)) return n;
            c->Rsp += sizeof(DWORD64);
        }
        if (!c->Rip || c->Rsp <= sp || c->Rsp > high) return n;
        // Caller snapshots contain return addresses. Attribute the byte before them to the call.
        pcs[n] = c->Rip - 1;
    }
    return HOT_DEPTH;
}

static void take_sample(HANDLE thread, int role) {
    CONTEXT context = {0};
    context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
    uintptr_t pcs[HOT_DEPTH];
    size_t n = 0;
    int category = HOT_OTHER;
    uint64_t start = plat_now_ns();
    DWORD previous = SuspendThread(thread);
    if (previous != (DWORD)-1) {
        if (!previous && GetThreadContext(thread, &context) && context.Rip) {
            pcs[0] = context.Rip;
            if (is_wait(pcs[0])) {
                category = HOT_WAIT;
                n = 1;
            } else {
                category = containing(pcs[0]) == &images[0] ? HOT_RUNTIME : HOT_OTHER;
                n = unwind(&context, pcs);
            }
        }
        if (ResumeThread(thread) == (DWORD)-1) n = 0;
    }
    uint64_t ns = plat_now_ns() - start;
    sample.stop_ns += ns;
    if (ns > sample.max_stop_ns) sample.max_stop_ns = ns;
    if (n) hot_record(&sample, role, pcs, n, category);
    else if (previous != (DWORD)-1 && previous) sample.pre_suspended++;
    else sample.failures++;
}

static size_t gather(Target *out) {
    size_t n = 0;
    plat_mutex_lock(&target_lock);
    for (int i = 0; i < TARGETS; i++) {
        Target *t = &targets[i];
        if (!t->handle) continue;
        if (t->live) out[n++] = (Target){.handle = t->handle, .role = t->role};
        else {
            CloseHandle(t->handle);
            *t = (Target){0};
        }
    }
    plat_mutex_unlock(&target_lock);
    return n;
}

static void write_report(const char *reason) {
    const char *log = rt_log_path();
    size_t cap = sizeof report_path;
    if (log) snprintf(report_path, cap, "%s", log);
    else if (!plat_stderr_path(report_path, cap) && !plat_exe_path(report_path, cap)) return;
    size_t n = strlen(report_path);
    static const char suffix[] = ".hot-sample.txt";
    if (n + sizeof suffix > cap) return;
    memcpy(report_path + n, suffix, sizeof suffix);
    wchar_t path[PLAT_PATH_MAX * 3];
    FILE *f = MultiByteToWideChar(CP_UTF8, 0, report_path, -1, path, sizeof path / sizeof *path) ?
        _wfopen(path, L"w") : NULL;
    if (!f) {
        rt_log("hot sample: cannot open %s", report_path);
        return;
    }
    int ok = hot_report(f, &sample, reason);
    if (fclose(f)) ok = 0;
    rt_log("hot sample: %s %s", ok ? "wrote" : "write failed for", report_path);
}

static int wait_until(uint64_t ns) {
    LARGE_INTEGER due = {.QuadPart = -(LONGLONG)((ns + 99) / 100)};
    HANDLE events[] = {stop, timer};
    if (timer && SetWaitableTimer(timer, &due, 0, NULL, NULL, FALSE))
        return WaitForMultipleObjects(2, events, FALSE, INFINITE) != WAIT_OBJECT_0 + 1;
    return WaitForSingleObject(stop, (DWORD)((ns + 999999) / 1000000)) != WAIT_TIMEOUT;
}

static void sample_main(void *unused) {
    (void)unused;
    Target snapshot[TARGETS];
    uint64_t start = 0;
    int finished = 0;
    while (!__atomic_load_n(&stopping, __ATOMIC_RELAXED)) {
        uint64_t now = plat_now_ns();
        uint64_t nframe = __atomic_load_n(&frame, __ATOMIC_RELAXED);
        if (!start) {
            if (nframe < sample.from_frame) {
                if (wait_until(1000000)) break;
                continue;
            }
            start = now;
            sample.first_frame = nframe;
        }
        if (now - start >= sample.seconds * 1000000000ull) {
            finished = 1;
            break;
        }
        size_t n = gather(snapshot);
        // Rotate the starting thread so fixed order does not always interrupt a busy role first.
        size_t first = n ? sample.rounds % n : 0;
        for (size_t i = 0; i < n; i++) {
            Target *t = &snapshot[(first + i) % n];
            take_sample(t->handle, t->role);
            if (__atomic_load_n(&stopping, __ATOMIC_RELAXED)) break;
        }
        sample.rounds++;
        uint64_t spent = plat_now_ns() - now, interval = sample.interval_us * 1000;
        // If a round used the budget, yield for a full interval instead of immediately stopping threads again.
        if (wait_until(spent < interval ? interval - spent : interval)) break;
    }
    __atomic_store_n(&enabled, 0, __ATOMIC_RELEASE);
    sample.last_frame = __atomic_load_n(&frame, __ATOMIC_RELAXED);
    sample.elapsed_ns = start ? plat_now_ns() - start : 0;
    sample.targets_dropped = __atomic_load_n(&registration_failures, __ATOMIC_RELAXED);
    write_report(finished ? "window complete" : start ? "exit during window" : "exit before start frame");
}

static void hot_finish(void) {
    plat_mutex_lock(&exit_lock);
    if (exit_done) {
        plat_mutex_unlock(&exit_lock);
        return;
    }
    __atomic_store_n(&stopping, 1, __ATOMIC_RELAXED);
    SetEvent(stop);
    plat_thread_join(sampler);
    if (timer) CloseHandle(timer);
    CloseHandle(stop);
    plat_mutex_lock(&target_lock);
    for (int i = 0; i < TARGETS; i++)
        if (targets[i].handle) CloseHandle(targets[i].handle);
    plat_mutex_unlock(&target_lock);
    free(sample.ranges);
    exit_done = 1;
    plat_mutex_unlock(&exit_lock);
}

static uint64_t setting(const char *key, uint64_t fallback, uint64_t min, uint64_t max) {
    const char *s = cfg_get(key);
    if (!s) return fallback;
    char *end;
    uint64_t n = strtoull(s, &end, 10);
    if (*s < '0' || *s > '9' || *end || n < min || n > max) {
        rt_log("hot sample: invalid %s=%s, using %" PRIu64, key, s, fallback);
        return fallback;
    }
    return n;
}

void hos_hot_init(void) {
    const int want_sample = cfg_bool("HOT_SAMPLE");
    int want_outline = 0;
#ifdef PLAT_MIRROR_LIFT_OUTLINE
    const char *path = cfg_get("MIRROR_COVERAGE");
    want_outline = path && *path;
#endif
    if (!want_sample && !want_outline) return;
    int count = rt_linked_modules(modules, 16);
#ifdef PLAT_MIRROR_LIFT_OUTLINE
    if (want_outline) coverage_init(path, count);
#endif
    if (!want_sample) return;
    images[0] = image(GetModuleHandleW(NULL));
    sample.from_frame = setting("HOT_SAMPLE_FROM", 0, 0, UINT64_MAX - 1);
    sample.seconds = setting("HOT_SAMPLE_SECONDS", 20, 1, 3600);
    sample.interval_us = setting("HOT_SAMPLE_US", 500, 50, 1000000);
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    images[1] = image(ntdll);
    images[2] = image(GetModuleHandleW(L"KernelBase.dll"));
    if (ntdll) find_waits(ntdll);
    if (!hot_map_init(&sample, modules, count, lifted_end)) {
        rt_log("hot sample: no lifted function map");
        return;
    }
    stop = CreateEventW(NULL, TRUE, FALSE, NULL);
    timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_MODIFY_STATE | SYNCHRONIZE);
    if (!timer) timer = CreateWaitableTimerW(NULL, FALSE, NULL);
    if (stop) {
        __atomic_store_n(&enabled, 1, __ATOMIC_RELEASE);
        sampler = plat_thread_new(sample_main, NULL, "hot sampler");
        if (sampler) {
            hos_on_exit(hot_finish);
            rt_log("hot sample: from frame %" PRIu64 ", %" PRIu64 " s at %" PRIu64 " us",
                   sample.from_frame, sample.seconds, sample.interval_us);
            return;
        }
        __atomic_store_n(&enabled, 0, __ATOMIC_RELEASE);
        CloseHandle(stop);
    }
    if (timer) CloseHandle(timer);
    free(sample.ranges);
    rt_log("hot sample: cannot start sampling thread");
}
#endif
