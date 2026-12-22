// SPDX-License-Identifier: GPL-3.0-or-later
// The 39-bit HOS layout uses absolute guest addresses. Its two reservations do not use window.c's page-state table.
#if defined(__linux__) && !defined(__PROSPERO__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "platform.h"
#include "outline_count.h"
#include "mark_scan.h"
#include "mirror_watch.h"
#if defined(_WIN32)
#include "win32/win32_int.h"
#elif defined(__linux__) && !defined(__PROSPERO__)
#include <errno.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

uint64_t plat_mark_host_limit;
static int mark_scan_profile;
#ifdef __AVX2__
static int mark_scan_avx2;
#endif
static PlatMarkScanStats mark_scan;

PlatMarkScanStats plat_mark_scan_stats(void) {
    return (PlatMarkScanStats){__atomic_load_n(&mark_scan.word_loads, __ATOMIC_RELAXED),
                               __atomic_load_n(&mark_scan.clean_pages, __ATOMIC_RELAXED)};
}
#if defined(__PROSPERO__) && defined(PLAT_WIN_SPAN_CONST)
#define GPU_MARK_SPAN PLAT_WIN_SPAN_CONST
#else
#define GPU_MARK_SPAN PLAT_WIN_DEFAULT_SPAN
#endif
#ifdef __PROSPERO__
__attribute__((section(".bss.plat_gpu_bits"), aligned(16384)))
#endif
static uint8_t gpu_bits[GPU_MARK_SPAN >> 15];
const uint8_t *plat_gpu_mark_bitmap;

void plat_gpu_mark_init(int enabled) {
#ifdef __PROSPERO__
    if (enabled && plat_win_span() > GPU_MARK_SPAN) abort();
#endif
    plat_gpu_mark_bitmap = enabled ? gpu_bits : NULL;
}

void plat_gpu_mark_mapping(uint64_t addr, uint64_t size) {
    if (!plat_gpu_mark_bitmap || !size) return;
#ifdef __PROSPERO__
    const uint64_t base = plat_win_base(), limit = plat_win_limit();
    if (addr < base || addr >= limit || size > limit - addr) return;
    addr -= base;
#else
    if (addr >= PLAT_WIN_DEFAULT_SPAN || size > PLAT_WIN_DEFAULT_SPAN - addr) return;
#endif
    uint64_t first = addr >> 12, last = (addr + size - 1) >> 12;
    if (first) first--;   // a lifted store can cross into the mapping from the preceding page
    uint64_t lo = first >> 3, hi = last >> 3;
    uint8_t start = (uint8_t)(0xffu << (first & 7)), end = (uint8_t)(0xffu >> (7 - (last & 7)));
    if (lo == hi) {
        __atomic_fetch_or(gpu_bits + lo, start & end, __ATOMIC_RELEASE);
        return;
    }
    __atomic_fetch_or(gpu_bits + lo, start, __ATOMIC_RELEASE);
    for (uint64_t i = lo + 1; i < hi; i++) __atomic_store_n(gpu_bits + i, 0xff, __ATOMIC_RELEASE);
    __atomic_fetch_or(gpu_bits + hi, end, __ATOMIC_RELEASE);
}

void plat_mark_host_enable(uint64_t span) {
    if ((span >> 12) == plat_win_dirty_table_bytes) {
        plat_win_dirty_mask = plat_win_dirty_table_bytes - 1;
        const char *profile = getenv("CG_CORE_SUBMIT_PROFILE");
        __atomic_store_n(&mark_scan_profile, profile && !strcmp(profile, "1"), __ATOMIC_RELAXED);
#ifdef __AVX2__
        const char *avx2 = getenv("CG_MARK_SCAN_AVX2");
        __atomic_store_n(&mark_scan_avx2, !avx2 || atoi(avx2) != 0, __ATOMIC_RELAXED);
#endif
        __atomic_store_n(&plat_mark_host_limit, span, __ATOMIC_RELEASE);
    }
}

static void mark_range(uint64_t a, uint64_t size, uint8_t value) {
#ifdef __PROSPERO__
    if (value) plat_win_mark_range(a, size);
#else
    uint64_t end = __atomic_load_n(&plat_mark_host_limit, __ATOMIC_ACQUIRE);
    if (!size || a >= end || size > end - a) return;
    uint64_t last = (a + size - 1) >> 12;
    for (uint64_t i = a >> 12; i <= last; i++) __atomic_store_n(plat_win_dirty_table + i, value, __ATOMIC_RELEASE);
#endif
}

static int mirror_note_untracked(uint64_t addr, uint64_t size, int on);
void plat_mark_discard(uint64_t addr, uint64_t size) {
    mirror_note_untracked(addr, size, 0);
    mark_range(addr, size, 0);
}

enum { MIRROR_CACHED_SLOTS = 4096, MIRROR_BUCKETS = 8192, MIRROR_BITMAP_BYTES = PLAT_WIN_DEFAULT_SPAN >> 15 };
enum { MIRROR_THREAD_LOGS = 256, MIRROR_LOG_RANGES = 128 };
typedef struct MirrorLog {
    struct MirrorLog *next;
    struct { uint64_t addr, size; } ranges[MIRROR_LOG_RANGES];
    unsigned count, folded;
} MirrorLog;
typedef struct MirrorSlot {
    uint64_t page;
    struct MirrorSlot *next;
    uint64_t *bits;
    uint16_t first, end;
} MirrorSlot;
typedef struct MirrorWriter {
    struct MirrorWriter *next;
    const PlatMirrorSpan *spans;
    uint64_t count;
    PlatMirrorSpan single;
} MirrorWriter;
static MirrorSlot *mirror_buckets[MIRROR_BUCKETS], *mirror_free;
static unsigned mirror_cached, mirror_used;
static MirrorWriter *mirror_writers;
static uint8_t *mirror_gpu, *mirror_full, *mirror_untracked;
static PlatMutex mirror_lock = PLAT_MUTEX_INIT;
static PlatCond mirror_changed = PLAT_COND_INIT;
static unsigned mirror_waiters;
static PlatMirrorStats mirror_stats;
static MirrorLog mirror_logs[MIRROR_THREAD_LOGS], *mirror_pending_logs;
static uint64_t mirror_log_generation;
_Static_assert(MIRROR_THREAD_LOGS % 64 == 0, "MIRROR free log bitmap must contain whole words");
static uint64_t mirror_free_logs[MIRROR_THREAD_LOGS / 64];
static _Thread_local uint64_t mirror_thread_generation;
static _Thread_local MirrorLog *mirror_thread_log;
static _Thread_local MirrorWriter mirror_writer;
static _Thread_local int mirror_inside_store;
const uint8_t *plat_mirror_write_bitmap;
uint8_t plat_mirror_store_fence_required = PLAT_MIRROR_LOCAL_FENCE;

#if !PLAT_MIRROR_LOCAL_FENCE && defined(__linux__) && defined(SYS_membarrier) && !defined(__PROSPERO__)
// Linux UAPI command values, also used when libc has the syscall number but no membarrier header.
enum { MEMBARRIER_CMD_QUERY = 0, MEMBARRIER_CMD_GLOBAL = 1, MEMBARRIER_CMD_PRIVATE_EXPEDITED = 1 << 3,
       MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED = 1 << 4 };
static int mirror_membarrier_command;
#endif

#if !PLAT_MIRROR_LOCAL_FENCE
static int mirror_process_barrier_available(void) {
#if defined(_WIN32)
    return 1;
#elif defined(__linux__) && defined(SYS_membarrier) && !defined(__PROSPERO__)
    // Called under mirror_lock. Registration belongs to the process, not to a Vulkan device.
    static int available = -1;
    if (available < 0) {
        const long support = syscall(SYS_membarrier, MEMBARRIER_CMD_QUERY, 0, 0);
        const int needed = MEMBARRIER_CMD_PRIVATE_EXPEDITED | MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED;
        if (support >= 0 && (support & needed) == needed &&
            syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0, 0) == 0 &&
            syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0) == 0)
            mirror_membarrier_command = MEMBARRIER_CMD_PRIVATE_EXPEDITED;
        else if (support >= 0 && (support & MEMBARRIER_CMD_GLOBAL) && syscall(SYS_membarrier, MEMBARRIER_CMD_GLOBAL, 0, 0) == 0)
            mirror_membarrier_command = MEMBARRIER_CMD_GLOBAL;
        available = mirror_membarrier_command != 0;
    }
    return available;
#else
    return 0;
#endif
}
#endif

static void mirror_record(uint64_t addr, uint64_t size);

static void mirror_lock_exclusive(void) {
    if (plat_mutex_trylock(&mirror_lock)) return;
    const uint64_t start = plat_now_ns();
    plat_mutex_lock(&mirror_lock);
    ++mirror_stats.exclusive_waits;
    mirror_stats.exclusive_wait_ns += plat_now_ns() - start;
}

static void mirror_drain_logs(void) {
    // The exclusive gate waits for each shared store to finish its data write and log entry.
    MirrorLog *log = __atomic_load_n(&mirror_pending_logs, __ATOMIC_RELAXED);
    if (log) __atomic_store_n(&mirror_pending_logs, NULL, __ATOMIC_RELAXED);
    while (log) {
        for (unsigned i = 0; i < log->count; ++i) mirror_record(log->ranges[i].addr, log->ranges[i].size);
        mirror_stats.stores += log->folded;
        mirror_stats.thread_ranges += log->count;
        mirror_stats.thread_folded += log->folded;
        log->count = log->folded = 0;
        log = log->next;
    }
}
void plat_mirror_lock(void) {
    mirror_lock_exclusive();
    mirror_drain_logs();
}
void plat_mirror_unlock(void) { plat_mutex_unlock(&mirror_lock); }

void plat_mirror_thread_exit(void) {
    if (!mirror_thread_log) return;
    plat_mirror_lock();
    // The drain unlinks the log and preserves its completed stores before another thread can claim it.
    if (mirror_thread_generation == mirror_log_generation) {
        const size_t id = (size_t)(mirror_thread_log - mirror_logs);
        __atomic_fetch_or(&mirror_free_logs[id / 64], 1ull << (id % 64), __ATOMIC_RELAXED);
    }
    mirror_thread_log = NULL;
    plat_mirror_unlock();
}

static MirrorLog *mirror_claim_log(void) {
    for (unsigned i = 0; i < sizeof mirror_free_logs / sizeof *mirror_free_logs; ++i) {
        uint64_t *word = &mirror_free_logs[i];
        uint64_t bits = __atomic_load_n(word, __ATOMIC_RELAXED);
        while (bits) {
            const unsigned bit = __builtin_ctzll(bits);
            if (__atomic_compare_exchange_n(word, &bits, bits & ~(1ull << bit), 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                return &mirror_logs[i * 64 + bit];
        }
    }
    return NULL;
}

static MirrorSlot **mirror_slot(uint64_t page) {
    MirrorSlot **link = &mirror_buckets[(page ^ (page >> 13)) & (MIRROR_BUCKETS - 1)];
    while (*link && (*link)->page != page) link = &(*link)->next;
    return link;
}

static MirrorSlot *mirror_allocate(MirrorSlot **link, uint64_t page) {
    MirrorSlot *entry = mirror_free;
    if (entry) {
        mirror_free = entry->next;
        --mirror_cached;
    } else entry = malloc(sizeof *entry);
    if (!entry) {
        fprintf(stderr, "MIRROR: could not allocate the exact write mask for page %#llx\n", (unsigned long long)(page << 12));
        abort();
    }
    if (++mirror_used > MIRROR_CACHED_SLOTS) ++mirror_stats.overflows;
    memset(entry, 0, sizeof *entry);
    entry->page = page;
    *link = entry;
    return entry;
}

static void mirror_release(MirrorSlot **link) {
    MirrorSlot *entry = *link;
    *link = entry->next;
    --mirror_used;
    free(entry->bits);
    if (mirror_cached == MIRROR_CACHED_SLOTS) free(entry);
    else {
        entry->next = mirror_free;
        mirror_free = entry;
        ++mirror_cached;
    }
}

static int mirror_bit(const uint8_t *bits, uint64_t page) {
    return __atomic_load_n(bits + (page >> 3), __ATOMIC_ACQUIRE) & (1u << (page & 7));
}

static void mirror_set(uint8_t *bits, uint64_t page, int on) {
    const uint8_t bit = (uint8_t)(1u << (page & 7));
    if (on) __atomic_fetch_or(bits + (page >> 3), bit, __ATOMIC_RELEASE);
    else __atomic_fetch_and(bits + (page >> 3), (uint8_t)~bit, __ATOMIC_RELEASE);
}

int plat_mirror_has_bytes(uint64_t addr) {
    const uint64_t page = addr >> 12;
    return mirror_bit(mirror_full, page) || *mirror_slot(page);
}

static void mirror_enable_locked(int enabled) {
    if (!enabled) __atomic_store_n(&plat_mirror_write_bitmap, NULL, __ATOMIC_RELEASE);
    else {
        if (!mirror_gpu) {
            mirror_gpu = calloc(1, 3 * MIRROR_BITMAP_BYTES + 1);
            if (!mirror_gpu) {
                fputs("MIRROR: could not allocate write-journal bitmaps\n", stderr);
                abort();
            }
            mirror_full = mirror_gpu + MIRROR_BITMAP_BYTES + 1;   // pad the lifted x86 word load starting at the last bitmap byte
            mirror_untracked = mirror_full + MIRROR_BITMAP_BYTES;
        } else memset(mirror_gpu, 0, 3 * MIRROR_BITMAP_BYTES + 1);
        memset(&mirror_stats, 0, sizeof mirror_stats);
        ++mirror_log_generation;
        memset(mirror_free_logs, 0xff, sizeof mirror_free_logs);
#if !PLAT_MIRROR_LOCAL_FENCE
        if (!mirror_process_barrier_available()) {
            fputs("MIRROR: no process-wide store barrier; rebuild the kit and lifted code with PLAT_MIRROR_LOCAL_FENCE=1\n", stderr);
            abort();
        }
#endif
        __atomic_store_n(&plat_mirror_write_bitmap, mirror_gpu, __ATOMIC_RELEASE);
    }
    for (size_t i = 0; i < MIRROR_BUCKETS; ++i)
        while (mirror_buckets[i]) mirror_release(&mirror_buckets[i]);
}

void plat_mirror_enable(int enabled) {
    if (!enabled && !__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) return;
    plat_mirror_lock();
    mirror_enable_locked(enabled);
    plat_mirror_unlock();
}

int plat_mirror_try_disable(void) {
    if (!__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) return 1;
    if (!plat_mutex_trylock(&mirror_lock)) return 0;
    mirror_drain_logs();
    mirror_enable_locked(0);
    plat_mirror_unlock();
    return 1;
}

static void mirror_set_bytes(uint64_t *bits, unsigned first, unsigned end) {
    for (unsigned i = first; i < end;) {
        const unsigned word_end = (i | 63) + 1;
        const unsigned stop = word_end < end ? word_end : end;
        bits[i >> 6] |= (UINT64_MAX << (i & 63)) & (UINT64_MAX >> ((64 - stop) & 63));
        i = stop;
    }
}

static uint64_t *mirror_dense(MirrorSlot *entry) {
    if (!entry->bits) {
        entry->bits = calloc(PLAT_MIRROR_WORDS, sizeof *entry->bits);
        if (!entry->bits) {
            fprintf(stderr, "MIRROR: could not allocate the fragmented write mask for page %#llx\n",
                    (unsigned long long)(entry->page << 12));
            abort();
        }
        mirror_set_bytes(entry->bits, entry->first, entry->end);
    }
    return entry->bits;
}

int plat_mirror_peek(uint64_t addr, uint64_t mask[PLAT_MIRROR_WORDS]) {
    const uint64_t page = addr >> 12;
    if (mirror_bit(mirror_full, page)) {
        if (mask) memset(mask, 0xff, PLAT_MIRROR_WORDS * sizeof *mask);
        return 1;
    }
    const MirrorSlot *entry = *mirror_slot(page);
    if (!entry) return 0;
    if (mask) {
        if (entry->bits) memcpy(mask, entry->bits, PLAT_MIRROR_WORDS * sizeof *mask);
        else {
            memset(mask, 0, PLAT_MIRROR_WORDS * sizeof *mask);
            mirror_set_bytes(mask, entry->first, entry->end);
        }
    }
    return 1;
}

int plat_mirror_take(uint64_t addr, uint64_t mask[PLAT_MIRROR_WORDS]) {
    const uint64_t page = addr >> 12;
    const int has_bytes = plat_mirror_peek(addr, mask);
    if (mirror_bit(mirror_full, page)) mirror_set(mirror_full, page, 0);
    MirrorSlot **link = mirror_slot(page);
    if (*link) mirror_release(link);
    return has_bytes;
}

void plat_mirror_consume(uint64_t addr, const uint64_t mask[PLAT_MIRROR_WORDS]) {
    uint64_t remaining[PLAT_MIRROR_WORDS], any = 0;
    if (!plat_mirror_take(addr, remaining)) return;
    for (unsigned w = 0; w < PLAT_MIRROR_WORDS; ++w) any |= (remaining[w] &= ~mask[w]);
    if (!any) return;
    const uint64_t page = addr >> 12;
    MirrorSlot *entry = mirror_allocate(mirror_slot(page), page);
    memcpy(mirror_dense(entry), remaining, sizeof remaining);
}

static int mirror_valid(uint64_t addr, uint64_t size) {
    return size && addr < PLAT_WIN_DEFAULT_SPAN && size <= PLAT_WIN_DEFAULT_SPAN - addr;
}

// Returns whether a page of the range is published.
static int mirror_note_untracked(uint64_t addr, uint64_t size, int on) {
    int published = 0;
    if (!__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE) || !mirror_valid(addr, size)) return 0;
    for (uint64_t page = addr >> 12, last = (addr + size - 1) >> 12; page <= last; ++page)
        if (mirror_bit(mirror_gpu, page)) mirror_set(mirror_untracked, page, on), published = 1;
    return published;
}

void plat_mark_host_write(const void *dst, uint64_t size) {
    uint64_t addr = (uintptr_t)dst;
    if (!__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE) || !mirror_valid(addr, size)) {
        mark_range(addr, size, 1);
        return;
    }
    for (const uint64_t end = addr + size; addr < end;) {
        const uint64_t left = end - addr, page = 4096 - (addr & 4095), n = left < page ? left : page;
        const int published = mirror_note_untracked(addr, n, 1);
        mark_range(addr, n, 1);
        if (!published) {
            // A first publication either finds this mark or is found here. It may have missed the mark, and an exact
            // store can replace it.
            plat_mirror_store_barrier();
            if (mirror_note_untracked(addr, n, 1)) mark_range(addr, n, 1);
        }
        addr += n;
    }
}

void plat_mirror_retry(uint64_t page, uint8_t mark) {
    if (mark == PLAT_MIRROR_FAST_MARK) mark_range(page, 1, mark);
    else plat_mark_host_write((const void *)(uintptr_t)page, 1);
}

void plat_mirror_forget(uint64_t addr, uint64_t size) {
    if (!__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE) || !mirror_valid(addr, size)) return;
    plat_mirror_lock();
    for (uint64_t page = addr >> 12, last = (addr + size - 1) >> 12; page <= last; ++page) {
        if (!mirror_bit(mirror_gpu, page)) continue;
        plat_mirror_take(page << 12, NULL);
        --mirror_stats.pages;
        mirror_set(mirror_gpu, page, 0);
        mirror_set(mirror_untracked, page, 0);
    }
    plat_mirror_unlock();
}

uint64_t plat_mirror_gpu_write(uint64_t addr, uint64_t size) {
    if (!__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE) || !mirror_valid(addr, size)) return 0;
    const uint64_t first = addr >> 12, last = (addr + size - 1) >> 12;
    const uint64_t lo = first >> 3, hi = last >> 3;
    const uint8_t start = (uint8_t)(0xffu << (first & 7)), end = (uint8_t)(0xffu >> (7 - (last & 7)));
    uint64_t pages = 0;
    mirror_lock_exclusive();   // existing journal entries are unaffected by a monotonic publication
    for (uint64_t i = lo; i <= hi; ++i) {
        const uint8_t mask = (i == lo ? start : 0xffu) & (i == hi ? end : 0xffu);
        const uint8_t old = __atomic_load_n(mirror_gpu + i, __ATOMIC_RELAXED);
        const uint8_t changed = mask & ~old;
        if (!changed) continue;
        __atomic_store_n(mirror_gpu + i, old | mask, __ATOMIC_RELEASE);
        pages += __builtin_popcount((unsigned)changed);
    }
    mirror_stats.pages += pages;
    plat_mirror_unlock();
    return pages;
}

void plat_mirror_publish_barrier(void) {
    // The local fence also orders the publisher's own stores and loads around the OS call.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#if !PLAT_MIRROR_LOCAL_FENCE
    const uint64_t start = plat_now_ns();
#if defined(_WIN32)
    FlushProcessWriteBuffers();
#elif defined(__linux__) && defined(SYS_membarrier) && !defined(__PROSPERO__)
    if (syscall(SYS_membarrier, mirror_membarrier_command, 0, 0) != 0) {
        fprintf(stderr, "MIRROR: membarrier command %d failed: %s\n", mirror_membarrier_command, strerror(errno));
        abort();
    }
#else
    abort();   // this platform never selects the process-wide barrier
#endif
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const uint64_t elapsed = plat_now_ns() - start;
    plat_mirror_lock();
    ++mirror_stats.heavy_barriers;
    mirror_stats.heavy_barrier_ns += elapsed;
    plat_mirror_unlock();
#endif
}

int plat_mirror_touches(const uint8_t *bits, uint64_t addr, uint64_t size) {
    for (uint64_t page = addr >> 12, last = (addr + size - 1) >> 12; page <= last; ++page)
        if (mirror_bit(bits, page)) return 1;
    return 0;
}

int plat_mirror_gpu_page(uint64_t addr) {
    const uint8_t *bits = __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE);
    return addr < PLAT_WIN_DEFAULT_SPAN && bits && mirror_bit(bits, addr >> 12);
}

PLAT_MIRROR_SLOW int plat_mirror_begin(uint64_t addr, uint64_t size) {
    if (mirror_inside_store) return 0;
    // The lifted word probe can hit a nearby page. Test the actual span before locking.
    const uint8_t *bits = __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE);
    if (!bits || !plat_mirror_test(bits, addr, size)) return 0;
    plat_mutex_lock_shared(&mirror_lock);
    if (!__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) {
        plat_mutex_unlock_shared(&mirror_lock);
        return 0;
    }
    if (mirror_thread_generation != mirror_log_generation) {
        mirror_thread_generation = mirror_log_generation;
        mirror_thread_log = NULL;
    }
    if (!mirror_thread_log) mirror_thread_log = mirror_claim_log();
    if (mirror_thread_log && mirror_thread_log->count < MIRROR_LOG_RANGES) {
        mirror_inside_store = 1;
        return 2;
    }
    // A full log uses the original exclusive path, which also drains all pending ranges.
    plat_mutex_unlock_shared(&mirror_lock);
    plat_mirror_lock();
    ++mirror_stats.thread_fallbacks;
    if (!__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) {
        plat_mirror_unlock();
        return 0;
    }
    mirror_inside_store = 1;
    return 1;
}

static void mirror_record(uint64_t addr, uint64_t size) {
    if (size) {
        const uint64_t end = addr + size;
        int logged = 0;
        while (addr < end) {
            const uint64_t page = addr >> 12, base = page << 12;
            const uint64_t next = end < base + 4096 ? end : base + 4096;
            if (mirror_bit(mirror_gpu, page)) {
                if (addr == base && next == base + 4096) {
                    plat_mirror_take(base, NULL);
                    mirror_set(mirror_full, page, 1);
                    logged = 1;
                    addr = next;
                    continue;
                }
                if (mirror_bit(mirror_full, page)) { addr = next; continue; }
                MirrorSlot **link = mirror_slot(page);
                MirrorSlot *entry = *link ? *link : mirror_allocate(link, page);
                const unsigned first = (unsigned)(addr - base), end = (unsigned)(next - base);
                if (!entry->bits && (entry->first == entry->end || (first <= entry->end && end >= entry->first))) {
                    if (entry->first == entry->end || first < entry->first) entry->first = first;
                    if (end > entry->end) entry->end = end;
                } else mirror_set_bytes(mirror_dense(entry), first, end);
                logged = 1;
            }
            addr = next;
        }
        mirror_stats.stores += logged;
    }
}

void plat_mirror_record_locked(uint64_t addr, uint64_t size) {
    if (!mirror_valid(addr, size)) return;
    mirror_record(addr, size);
    mark_range(addr, size, PLAT_MIRROR_FAST_MARK);
}

PLAT_MIRROR_SLOW void plat_mirror_end(int token, uint64_t addr, uint64_t size) {
    if (!token) return;
    if (token == 2) {
        MirrorLog *log = mirror_thread_log;
        if (size) {
            const unsigned i = log->count;
            const uint64_t last = addr + size;
            if (i && log->ranges[i - 1].addr <= last && addr <= log->ranges[i - 1].addr + log->ranges[i - 1].size) {
                const uint64_t old = log->ranges[i - 1].addr, end = old + log->ranges[i - 1].size;
                // Limiting the fold to one page keeps the split and ownership tests in the drain small.
                const uint64_t lo = addr < old ? addr : old, hi = last > end ? last : end;
                if ((lo >> 12) == ((hi - 1) >> 12)) {
                    log->ranges[i - 1].addr = lo;
                    log->ranges[i - 1].size = hi - lo;
                    ++log->folded;
                    goto done;
                }
            }
            log->ranges[i].addr = addr;
            log->ranges[i].size = size;
            ++log->count;
            if (!i) {
                log->next = __atomic_load_n(&mirror_pending_logs, __ATOMIC_RELAXED);
                while (!__atomic_compare_exchange_n(&mirror_pending_logs, &log->next, log, 0,
                                                     __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
            }
        }
    done:
        mirror_inside_store = 0;
        plat_mutex_unlock_shared(&mirror_lock);
        return;
    }
    mirror_record(addr, size);
    mirror_inside_store = 0;
    plat_mirror_unlock();
}

PLAT_MIRROR_SLOW void plat_mirror_late(uint64_t addr, uint64_t size) {
    const int token = plat_mirror_begin(addr, size);
    if (!token) return;
    // The first publisher might already have consumed the original dirty mark.
    mark_range(addr, size, PLAT_MIRROR_FAST_MARK);
    plat_mirror_end(token, addr, size);
}

PLAT_MIRROR_SLOW __attribute__((noinline)) void plat_mirror_complete(int token, uint64_t addr, uint64_t size) {
    if (token) plat_mirror_end(token, addr, size);
    else if (size) plat_mirror_late(addr, size);
}

#ifdef PLAT_MIRROR_LIFT_OUTLINE
PLAT_MIRROR_SLOW __attribute__((noinline))
int plat_mirror_lift_begin_preserve_all(uint64_t addr, unsigned size, const uint8_t *bits) {
    int token = plat_mirror_test(bits, addr, size) ? plat_mirror_begin(addr, size) : 0;
    // Keep the caller's data store after the ownership probe under LTO.
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    return token;
}

PLAT_MIRROR_SLOW __attribute__((noinline))
void plat_mirror_lift_mark_preserve_all(uint64_t addr, unsigned size, const uint8_t *bits, int token, int filter) {
    const uint64_t mask = PLAT_WIN_DIRTY_BYTES(PLAT_WIN_DEFAULT_SPAN) - 1;
    const uint64_t first = (addr >> 12) & mask;
    const uint8_t *mapped = filter ? plat_gpu_mark_bitmap : NULL;
    if (!mapped || plat_mirror_test_page(mapped, first)) {
        __atomic_store_n(&plat_win_dirty_table[first], PLAT_MIRROR_FAST_MARK, __ATOMIC_RELEASE);
        __atomic_store_n(&plat_win_dirty_table[((addr + size - 1) >> 12) & mask], PLAT_MIRROR_FAST_MARK, __ATOMIC_RELEASE);
    }
    // Even if the dirty filter rejected this page, a concurrent publication may need the exact bytes.
    plat_mirror_finish(bits, token, addr, size);
}

enum { OUTLINE_CACHE = 128, OUTLINE_PAGE = 256 };
typedef struct OutlinePage {
    struct OutlinePage *next;
    size_t first;
    uint64_t counts[OUTLINE_PAGE];
} OutlinePage;
typedef struct {
    uint64_t guest;
    uint64_t *count;
} OutlineCache;
typedef struct OutlineThread {
    struct OutlineThread *next;
    OutlinePage *used;
    OutlineCache cache[OUTLINE_CACHE];
    OutlinePage *pages[];
} OutlineThread;

static OutlineThread *outline_threads;
static _Thread_local OutlineThread *outline_self;
static size_t outline_slots, outline_pages;
static size_t (*outline_resolve)(uint64_t);
static uint64_t outline_dropped;
static int outline_on;

void plat_outline_count_start(size_t slots, size_t (*resolve)(uint64_t)) {
    outline_slots = slots;
    outline_pages = (slots + OUTLINE_PAGE - 1) / OUTLINE_PAGE;
    outline_resolve = resolve;
    __atomic_store_n(&outline_on, 1, __ATOMIC_RELEASE);
}

int plat_outline_count_finish(uint64_t *counts, uint64_t *dropped) {
    if (!__atomic_exchange_n(&outline_on, 0, __ATOMIC_ACQ_REL)) return 0;
    // Records stay alive so the next report includes threads which have already exited.
    for (OutlineThread *t = __atomic_load_n(&outline_threads, __ATOMIC_ACQUIRE); t; t = t->next) {
        for (OutlinePage *p = __atomic_load_n(&t->used, __ATOMIC_ACQUIRE); p; p = p->next) {
            size_t n = outline_slots - p->first;
            if (n > OUTLINE_PAGE) n = OUTLINE_PAGE;
            for (size_t i = 0; i < n; i++)
                counts[p->first + i] += __atomic_load_n(&p->counts[i], __ATOMIC_RELAXED);
        }
    }
    *dropped = __atomic_load_n(&outline_dropped, __ATOMIC_RELAXED);
    return 1;
}

// Keep vector-register spills in the profiling miss, off the journal helper's normal path.
static PLAT_MIRROR_SLOW __attribute__((noinline))
uint64_t *outline_count_miss(uint64_t guest, unsigned key, OutlineThread *t) {
    if (!t) {
        t = calloc(1, sizeof *t + outline_pages * sizeof *t->pages);
        if (!t) return NULL;
        t->next = __atomic_load_n(&outline_threads, __ATOMIC_ACQUIRE);
        while (!__atomic_compare_exchange_n(&outline_threads, &t->next, t, 1, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {}
        outline_self = t;
    }
    const size_t slot = outline_resolve(guest);
    const size_t page = slot / OUTLINE_PAGE;
    OutlinePage *p = t->pages[page];
    if (!p) {
        p = calloc(1, sizeof *p);
        if (!p) return NULL;
        p->first = page * OUTLINE_PAGE;
        p->next = __atomic_load_n(&t->used, __ATOMIC_RELAXED);
        t->pages[page] = p;
        __atomic_store_n(&t->used, p, __ATOMIC_RELEASE);
    }
    uint64_t *count = &p->counts[slot % OUTLINE_PAGE];
    t->cache[key] = (OutlineCache){guest, count};
    return count;
}

static inline __attribute__((always_inline)) void outline_count_hit(uint64_t guest) {
    OutlineThread *t = outline_self;
    const unsigned key = ((guest >> 2) ^ (guest >> 9)) & (OUTLINE_CACHE - 1);
    uint64_t *count = t && t->cache[key].guest == guest ? t->cache[key].count : NULL;
    if (!count) count = outline_count_miss(guest, key, t);
    if (count) {
        // One writer per counter. The reporter only reads.
        __atomic_store_n(count, __atomic_load_n(count, __ATOMIC_RELAXED) + 1, __ATOMIC_RELAXED);
    } else {
        __atomic_add_fetch(&outline_dropped, 1, __ATOMIC_RELAXED);
    }
}

PLAT_MIRROR_SLOW __attribute__((noinline))
int plat_mirror_lift_begin_counted_preserve_all(uint64_t guest, uint64_t addr, unsigned size, const uint8_t *bits) {
    if (__atomic_load_n(&outline_on, __ATOMIC_ACQUIRE)) outline_count_hit(guest);
    return plat_mirror_lift_begin_preserve_all(addr, size, bits);
}

PLAT_MIRROR_SLOW __attribute__((noinline))
void plat_mirror_lift_mark_counted_preserve_all(uint64_t guest, uint64_t addr, unsigned size,
                                               const uint8_t *bits, int token, int filter) {
    plat_mirror_lift_mark_preserve_all(addr, size, bits, token, filter);
    if (__atomic_load_n(&outline_on, __ATOMIC_ACQUIRE)) outline_count_hit(guest);
}
#endif

int plat_mirror_busy_span(uint64_t addr, uint64_t size, uint64_t *first, uint64_t *last) {
    uint64_t lo = addr + size, hi = lo;
    for (const MirrorWriter *w = mirror_writers; w; w = w->next)
        for (uint64_t i = 0; i < w->count; ++i) {
            const uintptr_t start = (uintptr_t)w->spans[i].addr;
            const uint64_t n = w->spans[i].size;
            if (!mirror_valid(start, n) || addr >= start + n || start >= addr + size) continue;
            const uint64_t a = start < addr ? addr : start;
            const uint64_t b = start + n < addr + size ? start + n : addr + size;
            if (a < lo) lo = a, hi = b;
            else if (a == lo && b > hi) hi = b;
        }
    *first = lo;
    *last = hi;
    return lo != addr + size;
}

int plat_mirror_busy(uint64_t addr, uint64_t size) {
    for (const MirrorWriter *w = mirror_writers; w; w = w->next)
        for (uint64_t i = 0; i < w->count; ++i) {
            const uintptr_t start = (uintptr_t)w->spans[i].addr;
            const uint64_t n = w->spans[i].size;
            if (mirror_valid(start, n) && addr < start + n && start < addr + size) return 1;
        }
    return 0;
}

void plat_mirror_wait_idle(uint64_t addr, uint64_t size) {
    plat_mirror_lock();
    if (plat_mirror_busy(addr, size)) {
        ++mirror_stats.retire_waits;
        ++mirror_waiters;
        do plat_cond_wait(&mirror_changed, &mirror_lock); while (plat_mirror_busy(addr, size));
        --mirror_waiters;
    }
    plat_mirror_unlock();
}

static int mirror_reserve(const PlatMirrorSpan *spans, uint64_t n) {
    plat_mirror_lock();
    ++mirror_stats.native_locks;
    mirror_writer.spans = spans;
    mirror_writer.count = n;
    mirror_writer.next = mirror_writers;
    mirror_writers = &mirror_writer;
    plat_mirror_unlock();
    return 1;
}

int plat_mirror_native_begin_many(const PlatMirrorSpan *spans, uint64_t n) {
    const uint8_t *bits = __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE);
    if (!bits || mirror_inside_store || mirror_writer.count) return 0;
    uint64_t i = 0;
    while (i < n && !plat_mirror_test(bits, (uintptr_t)spans[i].addr, spans[i].size)) ++i;
    return i == n ? 0 : mirror_reserve(spans, n);
}

int plat_mirror_native_begin(const void *addr, uint64_t size) {
    const uint8_t *bits = __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE);
    if (!bits || mirror_inside_store || mirror_writer.count || !plat_mirror_test(bits, (uintptr_t)addr, size)) return 0;
    mirror_writer.single = (PlatMirrorSpan){addr, size};
    return mirror_reserve(&mirror_writer.single, 1);
}

int plat_mirror_writeback_begin(const PlatMirrorSpan *spans, uint64_t n) {
    plat_mirror_lock();
    ++mirror_stats.native_locks;
    for (uint64_t i = 0; i < n; ++i) {
        if (!plat_mirror_busy((uintptr_t)spans[i].addr, spans[i].size)) continue;
        plat_mirror_unlock();
        return 0;
    }
    return 1;
}

static void mirror_writer_release(void) {
    MirrorWriter **link = &mirror_writers;
    while (*link != &mirror_writer) link = &(*link)->next;
    *link = mirror_writer.next;
    mirror_writer.count = 0;
    if (mirror_waiters) plat_cond_broadcast(&mirror_changed);
}

static int mirror_writer_contains(uint64_t addr, uint64_t size) {
    for (uint64_t i = 0; i < mirror_writer.count; ++i) {
        const uintptr_t base = (uintptr_t)mirror_writer.spans[i].addr;
        const uint64_t n = mirror_writer.spans[i].size;
        if (addr >= base && addr - base <= n && size <= n - (addr - base)) return 1;
    }
    return 0;
}

void plat_mirror_native_end_many(int token, const PlatMirrorSpan *spans, uint64_t n) {
    if (token) {
        plat_mirror_lock();
        ++mirror_stats.native_locks;
    }
    const uint8_t *bits = __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE);
    if (!token && mirror_inside_store) {
        for (uint64_t i = 0; i < n; ++i) plat_mark_host_write(spans[i].addr, spans[i].size);
        return;
    }
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t p = (uintptr_t)spans[i].addr, size = spans[i].size;
        if (!token && mirror_writer_contains(p, size)) continue;   // published by the outer producer
        if (token && bits && mirror_valid(p, size)) mirror_record(p, size);
        mark_range(p, size, bits ? PLAT_MIRROR_FAST_MARK : 1);
    }
    if (token) {
        mirror_writer_release();
        plat_mirror_unlock();
    } else if (bits) {
        plat_mirror_store_barrier();
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t p = (uintptr_t)spans[i].addr, size = spans[i].size;
            if (mirror_writer_contains(p, size) || !plat_mirror_test(bits, p, size)) continue;
            plat_mirror_lock();
            ++mirror_stats.native_locks;
            for (; i < n; ++i) {
                const uint64_t addr = (uintptr_t)spans[i].addr, bytes = spans[i].size;
                if (!mirror_writer_contains(addr, bytes)) plat_mirror_record_locked(addr, bytes);
            }
            plat_mirror_unlock();
            break;
        }
    }
}

void plat_mirror_native_end(int token, const void *addr, uint64_t size) {
    const PlatMirrorSpan span = {addr, size};
    plat_mirror_native_end_many(token, &span, 1);
}

void plat_mirror_mark_native(const void *addr, uint64_t size) {
    mark_range((uintptr_t)addr, size, PLAT_MIRROR_FAST_MARK);
}

uint64_t plat_mirror_keep(uint64_t addr) {
    if (!plat_mirror_gpu_page(addr)) return 0;
    if (mirror_bit(mirror_full, addr >> 12)) return 255;
    const MirrorSlot *entry = *mirror_slot(addr >> 12);
    if (!entry) return 0;
    if (entry->bits) return (entry->bits[(addr & 4095) >> 6] >> (addr & 63)) & 255u;
    const unsigned from = (unsigned)(addr & 4095);
    if (entry->end <= from || entry->first >= from + 8) return 0;
    const unsigned lo = entry->first > from ? entry->first - from : 0;
    const unsigned hi = entry->end < from + 8 ? entry->end - from : 8;
    return ((1u << hi) - 1) & ~((1u << lo) - 1);
}

void plat_mirror_measure(PlatMirrorStats *out) {
    plat_mirror_lock();
    *out = mirror_stats;
    plat_mirror_unlock();
}

typedef uint64_t MarkWord __attribute__((may_alias));

#ifdef __AVX2__
static inline __m256i mark_load32(const uint8_t *p) {
    __m256i value;
    // Read coherent x86 bytes without a C vector access racing byte stores.
    // A snapshot of the entire chunk is unnecessary: only byte exchanges consume marks.
    __asm__ volatile("vmovdqu %1, %0" : "=x"(value) : "m"(*(const uint8_t (*)[32])p));
    return value;
}

static inline int marks_clean256(const uint8_t *p) {
    __m256i bits = mark_load32(p);
    for (unsigned i = 32; i < 256; i += 32)
        bits = _mm256_or_si256(bits, mark_load32(p + i));
    return _mm256_testz_si256(bits, bits);
}
#endif

uint64_t plat_mark_collect_tagged(uint64_t a, uint64_t size, uint64_t *pages, uint8_t *tags, uint64_t max, int reset) {
    if (!size || !max) return 0;
    uint64_t end = __atomic_load_n(&plat_mark_host_limit, __ATOMIC_ACQUIRE);
    if (a >= end || size > end - a) return UINT64_MAX;
    uint64_t p = a >> 12, hi = ((a + size - 1) >> 12) + 1, got = 0;
    uint64_t words_loaded = 0, clean_pages = 0;
    const int profile = __atomic_load_n(&mark_scan_profile, __ATOMIC_RELAXED);
#ifdef __AVX2__
    const int avx2 = __atomic_load_n(&mark_scan_avx2, __ATOMIC_RELAXED);
#endif
    while (p < hi && got < max) {
        // The clean test never clears a neighbouring byte. Only a single-byte exchange consumes a store.
        if (!(p & 7) && hi - p >= 8) {
            const uint64_t n = !(p & 255) && hi - p >= 256 ? 256 : 8;
            int clean;
#ifdef __AVX2__
            if (avx2 && n == 256) {
                clean = marks_clean256(plat_win_dirty_table + p);
            } else
#endif
            {
                uint64_t bits = 0;
                // PLAT_WIN_DIRTY_TABLE page-aligns the base.
                const MarkWord *words = __builtin_assume_aligned(plat_win_dirty_table + p, sizeof(MarkWord));
                for (uint64_t i = 0; i < n / sizeof *words; i++)
                    bits |= __atomic_load_n(words + i, __ATOMIC_RELAXED);
                clean = !bits;
            }
            if (profile) words_loaded += n / sizeof(MarkWord);
            if (clean) {
                if (profile) clean_pages += n;
                p += n;
                continue;
            }
        }
        uint8_t *slot = plat_win_dirty_table + p;
        uint8_t mark = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
        if (mark && reset) mark = __atomic_exchange_n(slot, 0, __ATOMIC_ACQ_REL);
        if (mark) {
            if (reset && plat_mirror_gpu_page(p << 12)) {
                const uint8_t bit = (uint8_t)(1u << (p & 7));
                if (__atomic_fetch_and(&mirror_untracked[p >> 3], (uint8_t)~bit, __ATOMIC_ACQ_REL) & bit)
                    mark = 1;
            }
            if (tags) tags[got] = mark;
            pages[got++] = p << 12;
        }
        p++;
    }
    if (words_loaded) {
        __atomic_fetch_add(&mark_scan.word_loads, words_loaded, __ATOMIC_RELAXED);
        __atomic_fetch_add(&mark_scan.clean_pages, clean_pages, __ATOMIC_RELAXED);
    }
    return got;
}

uint64_t plat_mark_collect(uint64_t a, uint64_t size, uint64_t *pages, uint64_t max, int reset) {
    return plat_mark_collect_tagged(a, size, pages, NULL, max, reset);
}
