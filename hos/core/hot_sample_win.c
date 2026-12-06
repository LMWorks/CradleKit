// SPDX-License-Identifier: GPL-3.0-or-later
// Windows x64 sampling. Only context capture and bounded unwind run with a target suspended.
#include "hot_sample.h"
#include "native_sample.h"

#if defined(_WIN32) && defined(__x86_64__)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dbghelp.h>
#include <tlhelp32.h>
#include <inttypes.h>
#include <stdlib.h>

#include "cfg.h"
#include "cradlehos/hos.h"
#include "host.h"
#include "gfx.h"
#include "nvn_api.h"
#include "outline_count.h"
#include "platform.h"

extern void plat_win32_sampling_unwind(int active);

enum { TARGETS = 512, IMAGES = 256, FIXED_IMAGES = 3 };
enum { GUEST_MODE = 1, NATIVE_MODE = 2 };
enum { NATIVE_IDLE = -1, NATIVE_ACTIVE = 1, NATIVE_PRESENTER = 2 };
typedef struct { HANDLE handle; int live, role, scope; } Target;
typedef struct {
    uintptr_t base, end;
    const RUNTIME_FUNCTION *table;
    size_t count;
    char name[256];
} Image;
typedef struct { DWORD64 low, high; } StackBounds;
static LONG (WINAPI *virtual_unwind2)(DWORD, DWORD64, DWORD64, PRUNTIME_FUNCTION, PCONTEXT, PBOOLEAN,
                                     PVOID *, PDWORD64, PKNONVOLATILE_CONTEXT_POINTERS, PDWORD64, PDWORD64,
                                     PEXCEPTION_ROUTINE *, DWORD);

typedef struct {
    HotSample stats;
    Target targets[TARGETS];
    uint64_t registration_failures;
    HANDLE stop, timer;
    PlatThread *thread;
    int mode;
    const char *reason;
} Sampler;

static Sampler guest_sampler = {.mode = GUEST_MODE};
static Sampler native_sampler = {.mode = NATIVE_MODE};
static RtModule modules[16];
static Image images[IMAGES];   // executable, ntdll, KernelBase, then native-mode DLLs
static size_t image_count = FIXED_IMAGES;
static uintptr_t waits[16];
static size_t nwaits;
static PlatMutex target_lock = PLAT_MUTEX_INIT;
static PlatMutex capture_lock = PLAT_MUTEX_INIT;
static _Thread_local Target *guest_self, *native_self;
static int enabled, stopping, exit_done, native_present, serialize_capture;
static uint64_t native_through, native_window, native_dropped, native_missed, native_unwind_faults;
static NativeStack *native_stacks;
static size_t native_count;
static PlatMutex exit_lock = PLAT_MUTEX_INIT;
static uint64_t guest_frame, native_frame;

static void register_thread(Sampler *s, Target **self, int role, int scope) {
    if (*self || !(__atomic_load_n(&enabled, __ATOMIC_ACQUIRE) & s->mode)) return;
    HANDLE handle = NULL;
    if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &handle,
                         THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION | SYNCHRONIZE, FALSE, 0)) {
        __atomic_add_fetch(&s->registration_failures, 1, __ATOMIC_RELAXED);
        return;
    }
    plat_mutex_lock(&target_lock);
    if (__atomic_load_n(&enabled, __ATOMIC_RELAXED) & s->mode) {
        for (int i = 0; i < TARGETS; i++) {
            Target *t = &s->targets[i];
            if (t->handle) continue;
            *t = (Target){handle, 1, role, scope};
            *self = t;
            handle = NULL;
            break;
        }
        if (handle) __atomic_add_fetch(&s->registration_failures, 1, __ATOMIC_RELAXED);
    }
    plat_mutex_unlock(&target_lock);
    if (handle) CloseHandle(handle);
}

void hos_hot_thread_enter(int role) {
    register_thread(&guest_sampler, &guest_self, role, 0);
}

int hos_native_sampling(void) { return !!(__atomic_load_n(&enabled, __ATOMIC_ACQUIRE) & NATIVE_MODE); }

void hos_native_core(int enter) {
    if (enter && !native_self) register_thread(&native_sampler, &native_self, NATIVE_IDLE, 0);
    if (!native_self) return;
    if (enter) __atomic_fetch_or(&native_self->scope, NATIVE_ACTIVE, __ATOMIC_RELAXED);
    else __atomic_fetch_and(&native_self->scope, ~NATIVE_ACTIVE, __ATOMIC_RELAXED);
}

void hos_native_recorder(void *user, int enter) {
    (void)user;
    if (enter) register_thread(&native_sampler, &native_self, NATIVE_RECORDER, 0);
    else hos_hot_thread_leave();
}

void hos_hot_thread_leave(void) {
    if (!guest_self && !native_self) return;
    plat_mutex_lock(&target_lock);
    if (guest_self) guest_self->live = 0;
    if (native_self) native_self->live = 0;
    guest_self = native_self = NULL;
    plat_mutex_unlock(&target_lock);
}

void hos_hot_worker_enter(uint64_t entry, uint64_t arg) {
    if (!(__atomic_load_n(&enabled, __ATOMIC_ACQUIRE) & GUEST_MODE)) return;
    HosSampleRole hint = hos_game.sample_worker_role ? hos_game.sample_worker_role(entry, arg) : HOS_SAMPLE_WORKER;
    hos_hot_thread_enter(hint == HOS_SAMPLE_RENDER ? HOT_RENDER : hint == HOS_SAMPLE_AUDIO ? HOT_AUDIO : HOT_WORKER);
}

static void advance_frame(uint64_t *frame, uint64_t n) {
    uint64_t old = __atomic_load_n(frame, __ATOMIC_RELAXED);
    while (old < n && !__atomic_compare_exchange_n(frame, &old, n, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

void hos_hot_frame(uint64_t n) {
    int modes = __atomic_load_n(&enabled, __ATOMIC_RELAXED);
    if (!modes) return;
    if ((modes & NATIVE_MODE) && native_present) {
        if (!native_self) register_thread(&native_sampler, &native_self, NATIVE_IDLE, NATIVE_PRESENTER);
        else if (native_self->role == NATIVE_IDLE &&
                 !(__atomic_load_n(&native_self->scope, __ATOMIC_RELAXED) & NATIVE_PRESENTER))
            __atomic_fetch_or(&native_self->scope, NATIVE_PRESENTER, __ATOMIC_RELAXED);
    }
    if (modes & GUEST_MODE) advance_frame(&guest_frame, n);
    if (modes & NATIVE_MODE)
        advance_frame(&native_frame, __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED));
}

static int read_self(uintptr_t at, void *out, size_t size) {
    return ReadProcessMemory(GetCurrentProcess(), (const void *)at, out, size, NULL);
}

static Image image(uintptr_t base, size_t mapped_size) {
    IMAGE_DOS_HEADER dos;
    IMAGE_NT_HEADERS64 pe;
    if (!base || !read_self(base, &dos, sizeof dos) || dos.e_magic != IMAGE_DOS_SIGNATURE ||
        dos.e_lfanew < (LONG)sizeof dos || (size_t)dos.e_lfanew > 0x100000 ||
        (mapped_size && ((size_t)dos.e_lfanew >= mapped_size || mapped_size - (size_t)dos.e_lfanew < sizeof pe)) ||
        !read_self(base + dos.e_lfanew, &pe, sizeof pe) || pe.Signature != IMAGE_NT_SIGNATURE ||
        pe.OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC || pe.FileHeader.SizeOfOptionalHeader < sizeof pe.OptionalHeader)
        return (Image){0};
    size_t size = pe.OptionalHeader.SizeOfImage;
    if (!size || (mapped_size && size > mapped_size) || size > UINTPTR_MAX - base) return (Image){0};
    Image im = {.base = base, .end = base + size};
    if (pe.OptionalHeader.NumberOfRvaAndSizes > IMAGE_DIRECTORY_ENTRY_EXCEPTION) {
        IMAGE_DATA_DIRECTORY d = pe.OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
        if (d.VirtualAddress && d.VirtualAddress < size && !(d.VirtualAddress & 3) && d.Size <= size - d.VirtualAddress) {
            im.table = (const void *)(base + d.VirtualAddress);
            im.count = d.Size / sizeof(RUNTIME_FUNCTION);
        }
    }
    return im;
}

static const Image *containing(uintptr_t pc, int native) {
    size_t count = native ? image_count : FIXED_IMAGES;
    for (size_t i = 0; i < count; i++)
        if (images[i].base && pc >= images[i].base && pc < images[i].end) return &images[i];
    return NULL;
}

static uintptr_t lifted_end(uintptr_t begin) {
    DWORD64 base = 0;
    if (!containing(begin, 0)) return 0;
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

// During capture the search is inside the SEH scope. At report time a DLL can have been unloaded.
static const RUNTIME_FUNCTION *unwind_entry(const Image *im, uintptr_t pc, RUNTIME_FUNCTION *copy, int read_safe) {
    DWORD off = (DWORD)(pc - im->base);
    size_t lo = 0, hi = im->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const RUNTIME_FUNCTION *f = &im->table[mid];
        if (read_safe) {
            if (!read_self((uintptr_t)f, copy, sizeof *copy)) return NULL;
            f = copy;
        }
        if (off < f->BeginAddress) hi = mid;
        else if (off >= f->EndAddress) lo = mid + 1;
        else return f;
    }
    return NULL;
}

static int current_code(const Image *im, uintptr_t pc) {
    MEMORY_BASIC_INFORMATION mem;
    if (!VirtualQuery((void *)pc, &mem, sizeof mem) || mem.Type != MEM_IMAGE || mem.State != MEM_COMMIT ||
        (uintptr_t)mem.AllocationBase != im->base || (mem.Protect & PAGE_GUARD)) return 0;
    DWORD protect = mem.Protect & 0xff;
    return protect == PAGE_EXECUTE || protect == PAGE_EXECUTE_READ || protect == PAGE_EXECUTE_READWRITE ||
           protect == PAGE_EXECUTE_WRITECOPY;
}

#if !defined(_MSC_VER)
static int sample_unwind_step(const Image *im, uintptr_t pc, CONTEXT *c, const StackBounds *bounds)
    __asm__("ck_sample_unwind_step") __attribute__((used, noinline));
#endif
static int sample_unwind_step(const Image *im, uintptr_t pc, CONTEXT *c, const StackBounds *bounds) {
    const int fixed = im < images + FIXED_IMAGES;
    const RUNTIME_FUNCTION *f = unwind_entry(im, pc, NULL, 0);
    if (f) {
        const size_t size = im->end - im->base;
        const DWORD info = f->UnwindData;
        if (f->EndAddress > size || (info & 3) || !info || info >= size || size - info < 4) return 0;
        if (!fixed) {
            unsigned char header[4];
            if (!read_self(im->base + info, header, sizeof header) ||
                sizeof header + ((header[2] + 1u) & ~1u) * 2 > size - info) return 0;
        }
        PVOID data;
        DWORD64 establisher;
        if (virtual_unwind2) {
            StackBounds limits = *bounds;
            PEXCEPTION_ROUTINE handler;
            return virtual_unwind2(UNW_FLAG_NHANDLER, im->base, pc, (PRUNTIME_FUNCTION)f, c, NULL,
                                   &data, &establisher, NULL, &limits.low, &limits.high, &handler, 0) == 0;
        }
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, im->base, pc, (PRUNTIME_FUNCTION)f, c, &data, &establisher, NULL);
        return 1;
    }
    // Only the fixed images use the x64 leaf convention without a function-table entry.
    if (!fixed || !read_self((uintptr_t)c->Rsp, &c->Rip, sizeof c->Rip)) return 0;
    c->Rsp += sizeof(DWORD64);
    return 1;
}

#if defined(_MSC_VER)
static int guarded_unwind_step(const Image *im, uintptr_t pc, CONTEXT *c, const StackBounds *bounds) {
    __try {
        return sample_unwind_step(im, pc, c, bounds);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return -1;
    }
}
#else
// GNU-mode Windows builds do not enable Clang's SEH syntax. This x64 PE scope has one protected call and a
// catch-all landing pad. The sampler keeps any PCs already recorded and resumes the target after a fault.
extern int guarded_unwind_step(const Image *, uintptr_t, CONTEXT *, const StackBounds *)
    __asm__("ck_guarded_unwind_step");
__asm__(
    ".text\n"
    ".globl ck_guarded_unwind_step\n"
    ".seh_proc ck_guarded_unwind_step\n"
    "ck_guarded_unwind_step:\n"
    "subq $40, %rsp\n"
    ".seh_stackalloc 40\n"
    ".seh_endprologue\n"
    ".Lsample_unwind_begin:\n"
    "callq ck_sample_unwind_step\n"
    "nop\n"
    ".Lsample_unwind_end:\n"
    "addq $40, %rsp\n"
    "retq\n"
    ".Lsample_unwind_fault:\n"
    "movl $-1, %eax\n"
    "jmp .Lsample_unwind_end\n"
    ".seh_handler __C_specific_handler, @unwind, @except\n"
    ".seh_handlerdata\n"
    ".long 1\n"
    ".rva .Lsample_unwind_begin, .Lsample_unwind_end\n"
    ".long 1\n"
    ".rva .Lsample_unwind_fault\n"
    ".text\n"
    ".seh_endproc\n"
);
#endif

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

static size_t unwind(CONTEXT *c, uintptr_t *pcs, size_t depth, int native) {
    MEMORY_BASIC_INFORMATION mem;
    if (!VirtualQuery((void *)(uintptr_t)c->Rsp, &mem, sizeof mem) || mem.State != MEM_COMMIT ||
        (mem.Protect & (PAGE_NOACCESS | PAGE_GUARD))) return 1;
    const StackBounds bounds = {(uintptr_t)mem.BaseAddress, (uintptr_t)mem.BaseAddress + mem.RegionSize};
    for (size_t n = 1; n < depth; n++) {
        DWORD64 sp = c->Rsp;
        uintptr_t pc = pcs[n - 1];
        const Image *im = containing(pc, native);
        if (!im || sp < bounds.low || sp > bounds.high || bounds.high - sp < sizeof(DWORD64) || (sp & 7)) return n;
        int fixed = im < images + FIXED_IMAGES;
        if (!fixed && (!virtual_unwind2 || !current_code(im, pc))) return n;
        const int step = guarded_unwind_step(im, pc, c, &bounds);
        if (step <= 0) {
            if (native && step < 0) native_unwind_faults++;
            return n;
        }
        if (!c->Rip || c->Rsp <= sp || c->Rsp > bounds.high) return n;
        // Caller snapshots contain return addresses. Attribute the byte before them to the call.
        pcs[n] = c->Rip - 1;
    }
    return depth;
}

// Keep module ranges and names for the report without keeping DLLs loaded.
static void refresh_images(void) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
    if (snap == INVALID_HANDLE_VALUE) return;
    MODULEENTRY32W entry = {.dwSize = sizeof entry};
    for (BOOL ok = Module32FirstW(snap, &entry); ok; ok = Module32NextW(snap, &entry)) {
        uintptr_t base = (uintptr_t)entry.modBaseAddr;
        size_t i = 0;
        while (i < image_count && images[i].base != base) i++;
        if (i < FIXED_IMAGES || i == IMAGES) continue;
        Image im = image(base, entry.modBaseSize);
        if (!im.base) continue;
        WideCharToMultiByte(CP_UTF8, 0, entry.szModule, -1, im.name, sizeof im.name, NULL, NULL);
        images[i] = im;
        if (i == image_count) image_count++;
    }
    CloseHandle(snap);
}

static int native_role(const Target *t) {
    if (t->role != NATIVE_IDLE) return t->role;
    int scope = __atomic_load_n(&t->scope, __ATOMIC_RELAXED);
    if (scope & NATIVE_ACTIVE) return NATIVE_CORE;
    return (scope & NATIVE_PRESENTER) ? NATIVE_PRESENT : NATIVE_IDLE;
}

static void take_sample(Sampler *s, const Target *t, uint64_t nframe) {
    const int native = s->mode == NATIVE_MODE;
    HotSample *stats = &s->stats;
    CONTEXT context = {0};
    context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
    uintptr_t pcs[NATIVE_DEPTH];
    size_t n = 0;
    int category = HOT_OTHER;
    int role = t->role;
    // Both modes may target the same thread. Serialize the suspend through resume pair.
    if (serialize_capture) plat_mutex_lock(&capture_lock);
    uint64_t start = plat_now_ns();
    DWORD previous = SuspendThread(t->handle);
    if (previous != (DWORD)-1) {
        if (native) role = native_role(t);
        if (!previous && role != NATIVE_IDLE && GetThreadContext(t->handle, &context) && context.Rip) {
            pcs[0] = context.Rip;
            n = 1;
            if (is_wait(pcs[0])) category = HOT_WAIT;
            else {
                category = containing(pcs[0], native) == &images[0] ? HOT_RUNTIME : HOT_OTHER;
                plat_win32_sampling_unwind(1);
                n = unwind(&context, pcs, native ? NATIVE_DEPTH : HOT_DEPTH, native);
                plat_win32_sampling_unwind(0);
            }
        }
        if (ResumeThread(t->handle) == (DWORD)-1) n = 0;
    }
    uint64_t ns = plat_now_ns() - start;
    if (serialize_capture) plat_mutex_unlock(&capture_lock);
    stats->stop_ns += ns;
    if (ns > stats->max_stop_ns) stats->max_stop_ns = ns;
    if (previous != (DWORD)-1 && previous) stats->pre_suspended++;
    else if (native && role == NATIVE_IDLE && previous != (DWORD)-1) native_missed++;
    else if (!n) stats->failures++;
    else if (!native) hot_record(stats, role, pcs, n, category);
    else if (native_count == NATIVE_CAPACITY) native_dropped++;
    else {
        NativeStack *row = &native_stacks[native_count++];
        row->frame = nframe;
        row->depth = (unsigned char)n;
        row->role = (unsigned char)role;
        row->wait = category == HOT_WAIT;
        memcpy(row->pcs, pcs, n * sizeof *pcs);
    }
}

static size_t gather(Sampler *s, Target **out) {
    size_t n = 0;
    plat_mutex_lock(&target_lock);
    for (int i = 0; i < TARGETS; i++) {
        Target *t = &s->targets[i];
        if (!t->handle) continue;
        if (t->live && (s->mode == GUEST_MODE || WaitForSingleObject(t->handle, 0) != WAIT_OBJECT_0)) {
            if (s->mode == GUEST_MODE || native_role(t) != NATIVE_IDLE) out[n++] = t;
        } else {
            CloseHandle(t->handle);
            *t = (Target){0};
        }
    }
    plat_mutex_unlock(&target_lock);
    return n;
}

typedef struct { DWORD rva; char short_name[9]; const char *long_name; } CoffSymbol;
static CoffSymbol *coff;
static size_t coff_count;
static const unsigned char *coff_file;
static HMODULE dbghelp;
static BOOL (WINAPI *sym_from_addr)(HANDLE, DWORD64, PDWORD64, PSYMBOL_INFO);
static BOOL (WINAPI *sym_cleanup)(HANDLE);
static uint64_t exact_dll_labels, near_dll_labels;

static int by_rva(const void *a, const void *b) {
    const CoffSymbol *x = a, *y = b;
    if (x->rva != y->rva) return (x->rva > y->rva) - (x->rva < y->rva);
    return strcmp(x->long_name ? x->long_name : x->short_name, y->long_name ? y->long_name : y->short_name);
}

// GNU-mode lld retains the PE/COFF function symbols, including local symbols, without a PDB.
static void open_coff(void) {
    if (!images[0].base) return;
    wchar_t path[PLAT_PATH_MAX * 3];
    DWORD len = GetModuleFileNameW(NULL, path, sizeof path / sizeof *path);
    if (!len || len >= sizeof path / sizeof *path) return;
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, 0, NULL);
    if (file == INVALID_HANDLE_VALUE) return;
    LARGE_INTEGER size;
    HANDLE map = GetFileSizeEx(file, &size) && size.QuadPart > 0 ?
        CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL) : NULL;
    CloseHandle(file);
    if (!map) return;
    coff_file = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(map);
    if (!coff_file) return;

    // The mapped executable is the same image as the already loaded PE. Use its validated section headers.
    const IMAGE_DOS_HEADER *dos = (const void *)images[0].base;
    const IMAGE_NT_HEADERS64 *pe = (const void *)(images[0].base + dos->e_lfanew);
    const IMAGE_SECTION_HEADER *sections = IMAGE_FIRST_SECTION(pe);
    uint64_t offset = pe->FileHeader.PointerToSymbolTable, count = pe->FileHeader.NumberOfSymbols;
    uint64_t strings = offset + count * IMAGE_SIZEOF_SYMBOL, length = (uint64_t)size.QuadPart;
    if (!offset || !count || strings + sizeof(DWORD) > length) return;
    DWORD string_size;
    memcpy(&string_size, coff_file + strings, sizeof string_size);
    if (string_size < sizeof(DWORD) || strings + string_size > length) return;

    // First count candidates to avoid allocating space for all the aux and non-function records.
    for (unsigned pass = 0; pass < 2; pass++) {
        size_t used = 0;
        for (uint64_t i = 0; i < count;) {
            IMAGE_SYMBOL sym;
            memcpy(&sym, coff_file + offset + i * IMAGE_SIZEOF_SYMBOL, IMAGE_SIZEOF_SYMBOL);
            i += 1u + sym.NumberOfAuxSymbols;
            if (!ISFCN(sym.Type) || sym.SectionNumber < 1 || sym.SectionNumber > pe->FileHeader.NumberOfSections)
                continue;
            const IMAGE_SECTION_HEADER *sec = &sections[sym.SectionNumber - 1];
            if (!(sec->Characteristics & IMAGE_SCN_MEM_EXECUTE) || sym.Value >= sec->Misc.VirtualSize) continue;
            CoffSymbol entry = {.rva = sec->VirtualAddress + sym.Value};
            if (sym.N.Name.Short) memcpy(entry.short_name, sym.N.ShortName, sizeof sym.N.ShortName);
            else {
                DWORD pos = sym.N.Name.Long;
                if (pos < sizeof(DWORD) || pos >= string_size) continue;
                entry.long_name = (const char *)coff_file + strings + pos;
                if (!memchr(entry.long_name, '\0', string_size - pos)) continue;
            }
            if (pass) coff[used] = entry;
            used++;
        }
        if (pass) coff_count = used;
        else if (!used || !(coff = malloc(used * sizeof *coff))) return;
    }
    qsort(coff, coff_count, sizeof *coff, by_rva);
}

static const CoffSymbol *coff_lookup(DWORD rva) {
    size_t lo = 0, hi = coff_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (coff[mid].rva <= rva) lo = mid + 1;
        else hi = mid;
    }
    return lo ? &coff[lo - 1] : NULL;
}

static void open_dbghelp(void) {
    dbghelp = LoadLibraryExW(L"dbghelp.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dbghelp) return;
    BOOL (WINAPI *init)(HANDLE, PCWSTR, BOOL) = (void *)GetProcAddress(dbghelp, "SymInitializeW");
    DWORD (WINAPI *options)(DWORD) = (void *)GetProcAddress(dbghelp, "SymSetOptions");
    BOOL (WINAPI *cleanup)(HANDLE) = (void *)GetProcAddress(dbghelp, "SymCleanup");
    if (!init || !options || !cleanup) return;
    options(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_NO_PROMPTS | SYMOPT_FAIL_CRITICAL_ERRORS);
    // Limit the symbol search to local files.
    if (init(GetCurrentProcess(), L".", TRUE)) {
        sym_cleanup = cleanup;
        sym_from_addr = (void *)GetProcAddress(dbghelp, "SymFromAddr");
    }
}

static uintptr_t resolve_native(uintptr_t pc) {
    const Image *im = containing(pc, 1);
    if (!im) return pc;
    RUNTIME_FUNCTION copy, other;
    const int dynamic = im >= images + FIXED_IMAGES;
    const RUNTIME_FUNCTION *fn = !dynamic || current_code(im, pc) ? unwind_entry(im, pc, &copy, dynamic) : NULL;
    if (im == &images[0]) {
        const CoffSymbol *sym = coff_lookup((DWORD)(pc - im->base));
        if (sym) {
            uintptr_t addr = im->base + sym->rva;
            if (addr == pc || (fn ? sym->rva == fn->BeginAddress :
                pc - addr < 256 && !unwind_entry(im, addr, &other, 0))) return addr;
        }
    }
    return fn ? im->base + fn->BeginAddress : pc;
}

static void print_native(FILE *out, uintptr_t pc) {
    const Image *im = containing(pc, 1);
    if (!im) {
        fprintf(out, "unknown@0x%" PRIxPTR, pc);
        return;
    }
    DWORD rva = (DWORD)(pc - im->base);
    const CoffSymbol *sym = im == &images[0] ? coff_lookup(rva) : NULL;
    fprintf(out, "%s+0x%lx", im->name[0] ? im->name : im == &images[0] ? "exe" : "system", (unsigned long)rva);
    if (sym && sym->rva == rva) {
        fprintf(out, "!%s", sym->long_name ? sym->long_name : sym->short_name);
    } else if (sym_from_addr) {
        union {
            SYMBOL_INFO info;
            char bytes[sizeof(SYMBOL_INFO) + 512];
        } buf = {.info = {.SizeOfStruct = sizeof(SYMBOL_INFO), .MaxNameLen = 512}};
        DWORD64 disp;
        if (sym_from_addr(GetCurrentProcess(), pc, &disp, &buf.info)) {
            if (!disp) {
                fprintf(out, "!%s", buf.info.Name);
                exact_dll_labels++;
            } else if (buf.info.Size && disp < buf.info.Size) {
                // An export can cover adjacent private code when DbgHelp has no PDB.
                fprintf(out, "~%s+0x%" PRIx64, buf.info.Name, (uint64_t)disp);
                near_dll_labels++;
            }
        }
    }
}

static int write_native(FILE *f, const HotSample *stats, const char *reason) {
    if (native_count) {
        open_coff();
        open_dbghelp();
    }
    fprintf(f, "Native CPU sampling (Windows x64)\n"
            "stop=%s, from=%" PRIu64 ", through=%" PRIu64 ", interval_us=%" PRIu64
            ", elapsed_ms=%.3f, rounds=%" PRIu64 ", achieved_rounds_per_second=%.1f\n"
            "failed=%" PRIu64 ", already_suspended=%" PRIu64 ", registration_failed=%" PRIu64
            ", submit_scope_ended=%" PRIu64 ", buffer_dropped=%" PRIu64 ", unwind_faults=%" PRIu64 "\n"
            "suspend_attempt_total_ms=%.3f, suspend_attempt_max_us=%.1f, COFF_functions=%zu, PE_images=%zu\n"
            "Frame N follows cumulative NVN present N-1. Non-wait stacks estimate CPU activity. "
            "Known syscall waits are counted separately.\n",
            reason, stats->from_frame, native_through, stats->interval_us, stats->elapsed_ns / 1e6, stats->rounds,
            stats->elapsed_ns ? stats->rounds * 1e9 / stats->elapsed_ns : 0.0, stats->failures, stats->pre_suspended,
            stats->targets_dropped, native_missed, native_dropped, native_unwind_faults,
            stats->stop_ns / 1e6, stats->max_stop_ns / 1e3,
            coff_count, image_count);
    int ok = native_report(f, native_stacks, native_count, stats->from_frame, native_window, resolve_native, print_native);
    fprintf(f, "\nDbgHelp label occurrences: exact=%" PRIu64 ", displaced (marked ~)=%" PRIu64 "\n",
            exact_dll_labels, near_dll_labels);
    ok &= !ferror(f);
    if (sym_cleanup) sym_cleanup(GetCurrentProcess());
    if (dbghelp) FreeLibrary(dbghelp);
    if (coff_file) UnmapViewOfFile(coff_file);
    free(coff);
    return ok;
}

static void write_report(const Sampler *s, const char *reason) {
    char report_path[PLAT_PATH_MAX * 3];
    const int native = s->mode == NATIVE_MODE;
    const char *log = rt_log_path();
    size_t cap = sizeof report_path;
    if (log) snprintf(report_path, cap, "%s", log);
    else if (!plat_stderr_path(report_path, cap) && !plat_exe_path(report_path, cap)) return;
    size_t n = strlen(report_path);
    const char *suffix = native ? ".native-sample.txt" : ".hot-sample.txt";
    if (n + strlen(suffix) + 1 > cap) return;
    strcpy(report_path + n, suffix);
    wchar_t path[PLAT_PATH_MAX * 3];
    FILE *f = MultiByteToWideChar(CP_UTF8, 0, report_path, -1, path, sizeof path / sizeof *path) ?
        _wfopen(path, L"w") : NULL;
    if (!f) {
        rt_log("%s sample: cannot open %s", native ? "native" : "hot", report_path);
        return;
    }
    int ok = native ? write_native(f, &s->stats, reason) : hot_report(f, &s->stats, reason);
    if (fclose(f)) ok = 0;
    rt_log("%s sample: %s %s", native ? "native" : "hot", ok ? "wrote" : "write failed for", report_path);
}

static int wait_until(const Sampler *s, uint64_t ns) {
    LARGE_INTEGER due = {.QuadPart = -(LONGLONG)((ns + 99) / 100)};
    HANDLE events[] = {s->stop, s->timer};
    if (s->timer && SetWaitableTimer(s->timer, &due, 0, NULL, NULL, FALSE))
        return WaitForMultipleObjects(2, events, FALSE, INFINITE) != WAIT_OBJECT_0 + 1;
    return WaitForSingleObject(s->stop, (DWORD)((ns + 999999) / 1000000)) != WAIT_TIMEOUT;
}

static void sample_main(void *arg) {
    Sampler *s = arg;
    HotSample *stats = &s->stats;
    const int native = s->mode == NATIVE_MODE;
    Target *snapshot[TARGETS];
    const uint64_t *frame = native ? &native_frame : &guest_frame;
    uint64_t start = 0, next_images = 0;
    uint32_t rng = (uint32_t)plat_now_ns() | 1;
    const char *finished = NULL;
    while (!__atomic_load_n(&stopping, __ATOMIC_RELAXED)) {
        uint64_t now = plat_now_ns();
        uint64_t nframe = __atomic_load_n(frame, __ATOMIC_RELAXED);
        if (native) nframe++;
        if (native && native_through && nframe > native_through) {
            finished = "end frame reached";
            break;
        }
        if (!start) {
            if (nframe < stats->from_frame) {
                if (wait_until(s, 1000000)) break;
                continue;
            }
            start = now;
            stats->first_frame = nframe;
        }
        if (now - start >= stats->seconds * 1000000000ull) {
            finished = native ? "duration reached" : "window complete";
            break;
        }
        if (native && now >= next_images) {
            refresh_images();
            next_images = now + 1000000000;
        }
        size_t n = gather(s, snapshot);
        // Rotate the starting thread so fixed order does not always interrupt a busy role first.
        size_t first = n ? stats->rounds % n : 0;
        for (size_t i = 0; i < n; i++) {
            take_sample(s, snapshot[(first + i) % n], nframe);
            if (__atomic_load_n(&stopping, __ATOMIC_RELAXED)) break;
        }
        stats->rounds++;
        uint64_t spent = plat_now_ns() - now, interval = stats->interval_us * 1000;
        if (native) {
            // Jitter the period to avoid phase-locking with fixed-rate presents.
            rng = rng * 1664525u + 1013904223u;
            interval = interval * (224 + (rng >> 26)) / 256;
        }
        // Let the target run for an interval when the round overruns its budget.
        if (wait_until(s, spent < interval ? interval - spent : interval)) break;
    }
    __atomic_fetch_and(&enabled, ~s->mode, __ATOMIC_RELEASE);
    stats->last_frame = __atomic_load_n(frame, __ATOMIC_RELAXED);
    stats->elapsed_ns = start ? plat_now_ns() - start : 0;
    stats->targets_dropped = __atomic_load_n(&s->registration_failures, __ATOMIC_RELAXED);
    s->reason = finished ? finished : start ? "exit during window" : "exit before start frame";
    if (native) rt_log("native sample: capture stopped (%s), report at exit", s->reason);
    else write_report(s, s->reason);
}

static void stop_sampler(Sampler *s) {
    if (!s->thread) return;
    plat_thread_join(s->thread);
    if (s->timer) CloseHandle(s->timer);
    CloseHandle(s->stop);
    plat_mutex_lock(&target_lock);
    for (int i = 0; i < TARGETS; i++)
        if (s->targets[i].handle) CloseHandle(s->targets[i].handle);
    plat_mutex_unlock(&target_lock);
}

static void hot_finish(void) {
    plat_mutex_lock(&exit_lock);
    if (!exit_done) {
        __atomic_store_n(&stopping, 1, __ATOMIC_RELAXED);
        if (guest_sampler.thread) SetEvent(guest_sampler.stop);
        if (native_sampler.thread) SetEvent(native_sampler.stop);
        stop_sampler(&guest_sampler);
        stop_sampler(&native_sampler);
        if (native_sampler.thread) write_report(&native_sampler, native_sampler.reason);
        free(native_stacks);
        free(guest_sampler.stats.ranges);
        exit_done = 1;
    }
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

static int start_sampler(Sampler *s, const char *name) {
    s->stop = CreateEventW(NULL, TRUE, FALSE, NULL);
    s->timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_MODIFY_STATE | SYNCHRONIZE);
    if (!s->timer) s->timer = CreateWaitableTimerW(NULL, FALSE, NULL);
    if (s->stop) {
        __atomic_fetch_or(&enabled, s->mode, __ATOMIC_RELEASE);
        s->thread = plat_thread_new(sample_main, s, name);
        if (s->thread) {
            rt_log("%s: from frame %" PRIu64 ", %" PRIu64 " s at %" PRIu64 " us",
                   name, s->stats.from_frame, s->stats.seconds, s->stats.interval_us);
            return 1;
        }
        __atomic_fetch_and(&enabled, ~s->mode, __ATOMIC_RELEASE);
        CloseHandle(s->stop);
    }
    if (s->timer) CloseHandle(s->timer);
    rt_log("%s: cannot start sampling thread", name);
    return 0;
}

static void init_guest_sampler(int count) {
    HotSample *stats = &guest_sampler.stats;
    stats->from_frame = setting("HOT_SAMPLE_FROM", 0, 0, UINT64_MAX - 1);
    stats->seconds = setting("HOT_SAMPLE_SECONDS", 20, 1, 3600);
    stats->interval_us = setting("HOT_SAMPLE_US", 500, 50, 1000000);
    if (!hot_map_init(stats, modules, count, lifted_end)) {
        rt_log("hot sample: no lifted function map");
        return;
    }
    if (!start_sampler(&guest_sampler, "hot sample")) {
        free(stats->ranges);
        stats->ranges = NULL;
    }
}

static void init_native_sampler(void) {
    HotSample *stats = &native_sampler.stats;
    native_present = cfg_bool("NATIVE_SAMPLE_PRESENT");
    stats->from_frame = setting("NATIVE_SAMPLE_FROM", 1, 1, UINT64_MAX - 1);
    native_through = setting("NATIVE_SAMPLE_THROUGH", 0, 0, UINT64_MAX - 1);
    native_window = setting("NATIVE_SAMPLE_WINDOW", 120, 0, UINT64_MAX - 1);
    stats->seconds = setting("NATIVE_SAMPLE_SECONDS", 60, 1, 3600);
    stats->interval_us = setting("NATIVE_SAMPLE_US", 750, 50, 1000000);
    if (native_through && native_through < stats->from_frame) {
        rt_log("native sample: THROUGH precedes FROM");
        return;
    }
    native_stacks = malloc(NATIVE_CAPACITY * sizeof *native_stacks);
    if (!native_stacks) {
        rt_log("native sample: cannot allocate stack buffer");
        return;
    }
    if (start_sampler(&native_sampler, "native sample")) {
        if (gfx_vulkan_native_sample_enable) gfx_vulkan_native_sample_enable();
    } else {
        free(native_stacks);
        native_stacks = NULL;
    }
}

void hos_hot_init(void) {
    const int want_guest = cfg_bool("HOT_SAMPLE"), want_native = cfg_bool("NATIVE_SAMPLE");
    int want_outline = 0;
#ifdef PLAT_MIRROR_LIFT_OUTLINE
    const char *path = cfg_get("MIRROR_COVERAGE");
    want_outline = path && *path;
#endif
    if (!want_guest && !want_native && !want_outline) return;
    int count = (want_guest || want_outline) ? rt_linked_modules(modules, 16) : 0;
#ifdef PLAT_MIRROR_LIFT_OUTLINE
    if (want_outline) coverage_init(path, count);
#endif
    if (!want_guest && !want_native) return;
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (ntdll) virtual_unwind2 = (void *)GetProcAddress(ntdll, "RtlVirtualUnwind2");
    images[0] = image((uintptr_t)GetModuleHandleW(NULL), 0);
    images[1] = image((uintptr_t)ntdll, 0);
    images[2] = image((uintptr_t)GetModuleHandleW(L"KernelBase.dll"), 0);
    strcpy(images[1].name, "ntdll.dll");
    strcpy(images[2].name, "KernelBase.dll");
    wchar_t exe[PLAT_PATH_MAX];
    DWORD len = GetModuleFileNameW(NULL, exe, PLAT_PATH_MAX);
    if (len && len < PLAT_PATH_MAX) {
        const wchar_t *name = wcsrchr(exe, L'\\');
        WideCharToMultiByte(CP_UTF8, 0, name ? name + 1 : exe, -1, images[0].name, sizeof images[0].name, NULL, NULL);
    }
    if (ntdll) find_waits(ntdll);
    serialize_capture = want_guest && want_native;
    if (want_guest) init_guest_sampler(count);
    if (want_native) init_native_sampler();
    if (guest_sampler.thread || native_sampler.thread) hos_on_exit(hot_finish);
}
#endif
