// SPDX-License-Identifier: GPL-3.0-or-later
// macOS backend: virtual memory at fixed addresses in the guest window [512 GiB, 1 TiB), 4 KiB guest pages on 16 KiB
// host pages, plat_mem_state, the write watch by write protection, and the fault and crash hooks.
#ifdef __APPLE__
#include <errno.h>
#include <fcntl.h>
#include <setjmp.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "platform.h"
#include "platform_discard.h"
#include "t.h"

#define KB 1024ull
#define MB (1024ull * KB)
#define GB (1024ull * MB)
#define PG (4 * KB)
#define HPG (16 * KB)

// Inside the window the project uses: 576 GiB and up
static const uint64_t BASE = 576 * GB;
static uint64_t R1, R2;   // an unwatched and a watched reservation

static volatile uint8_t *at(uint64_t a) { return (volatile uint8_t *)(uintptr_t)a; }

static int state(uint64_t a, uint64_t limit, uint64_t *end) { return plat_mem_state(a, limit, end); }

static int all_zero(uint64_t a, uint64_t n) {
    for (uint64_t i = 0; i < n; i++)
        if (at(a)[i]) return 0;
    return 1;
}

static void reserve(void) {
    R1 = BASE, R2 = BASE + 64 * MB;
    uint64_t end = 0;
    T_EQ_U64(state(R1, R1 + MB, &end), (uint64_t)PLAT_MEM_FREE);
    T_CHECK(plat_mem_reserve(R1, 4 * MB, 0));
    T_CHECK(!plat_mem_reserve(R1, 4 * MB, 0));             // taken
    T_CHECK(!plat_mem_reserve(R1 + 8 * MB + PG, HPG, 0));   // not on a host page
    T_CHECK(!plat_mem_reserve(R1 + 8 * MB, PG, 0));         // not whole host pages
    T_CHECK(!plat_mem_reserve(1ull << 41, HPG, 0));         // above the window the layer tracks
    T_EQ_U64(state(R1, R1 + 8 * MB, &end), (uint64_t)PLAT_MEM_RESERVED);
    T_EQ_U64(end, R1 + 4 * MB);
    T_EQ_U64(state(R1 + 4 * MB, R1 + 8 * MB, &end), (uint64_t)PLAT_MEM_FREE);
    T_CHECK(plat_mem_reserve(R2, 4 * MB, 1));
    T_CHECK(!plat_mem_readable(R1, PG));   // reserved: inaccessible
    uint8_t b;
    T_CHECK(!plat_mem_read(R1, &b, 1));
}

// 4 KiB guest pages on 16 KiB host pages: each guest page keeps its own state, the host page gets the strongest.
static void guest_pages(void) {
    uint64_t h = R1 + 16 * HPG, end = 0;   // one host page: guest pages h, h+4K, h+8K, h+12K
    T_CHECK(plat_mem_commit(h + PG, PG));
    T_EQ_U64(state(h, h + HPG, &end), (uint64_t)PLAT_MEM_RESERVED);
    T_EQ_U64(end, h + PG);
    T_EQ_U64(state(h + PG, h + HPG, &end), (uint64_t)PLAT_PROT_RW);
    T_EQ_U64(end, h + 2 * PG);
    T_EQ_U64(state(h + 2 * PG, h + HPG, &end), (uint64_t)PLAT_MEM_RESERVED);
    T_EQ_U64(end, h + HPG);
    T_CHECK(all_zero(h + PG, PG));   // fresh pages read zero
    memset((void *)(uintptr_t)(h + PG), 0x5a, PG);
    T_CHECK(plat_mem_commit(h + 2 * PG, PG));
    memset((void *)(uintptr_t)(h + 2 * PG), 0xa5, PG);
    T_CHECK(plat_mem_protect(h + PG, PG, PLAT_PROT_READ));
    T_EQ_U64(state(h + PG, h + HPG, &end), (uint64_t)PLAT_PROT_READ);
    T_EQ_U64(end, h + 2 * PG);
    T_EQ_U64(state(h + 2 * PG, h + HPG, &end), (uint64_t)PLAT_PROT_RW);
    T_CHECK(at(h + PG)[100] == 0x5a);
    T_CHECK(plat_mem_protect(h + PG, PG, PLAT_PROT_NONE));
    T_EQ_U64(state(h + PG, h + HPG, &end), (uint64_t)PLAT_PROT_NONE);
    T_CHECK(plat_mem_protect(h + PG, PG, PLAT_PROT_RW));
    // Decommit one guest page inside the host page: it reads zero once committed again, its neighbour keeps its data
    T_CHECK(plat_mem_decommit(h + PG, PG));
    T_EQ_U64(state(h + PG, h + HPG, &end), (uint64_t)PLAT_MEM_RESERVED);
    T_EQ_U64(end, h + 2 * PG);
    T_CHECK(at(h + 2 * PG)[0] == 0xa5 && at(h + 2 * PG)[PG - 1] == 0xa5);
    T_CHECK(plat_mem_commit(h + PG, PG));
    T_CHECK(all_zero(h + PG, PG));
    T_CHECK(plat_mem_readable(h + PG, 2 * PG));
    uint8_t buf[8];
    T_CHECK(plat_mem_read(h + 2 * PG, buf, sizeof buf) && buf[0] == 0xa5);
    T_CHECK(plat_mem_peek(buf, h + 2 * PG, sizeof buf) && buf[7] == 0xa5);
    T_CHECK(!plat_mem_poke(h + 2 * PG, buf, 1));   // no write through the protection on macOS
}

// A range of whole host pages and ragged ends: decommit drops the contents, the pages read zero again.
static void decommit(void) {
    uint64_t a = R1 + MB, n = 256 * KB, end = 0;
    T_CHECK(plat_mem_commit(a, n));
    memset((void *)(uintptr_t)a, 0x11, n);
    T_CHECK(plat_mem_decommit(a + PG, n - 2 * PG));   // 4 KiB in from both ends: partial host pages at each end
    T_EQ_U64(state(a, a + n, &end), (uint64_t)PLAT_PROT_RW);
    T_EQ_U64(end, a + PG);
    T_EQ_U64(state(a + PG, a + n, &end), (uint64_t)PLAT_MEM_RESERVED);
    T_EQ_U64(end, a + n - PG);
    T_CHECK(at(a)[0] == 0x11 && at(a + PG - 1)[0] == 0x11 && at(a + n - PG)[0] == 0x11 && at(a + n - 1)[0] == 0x11);
    T_CHECK(!plat_mem_readable(a + 2 * HPG, PG));   // whole host pages inside went back to inaccessible
    T_CHECK(plat_mem_commit(a, n));
    T_CHECK(all_zero(a + PG, n - 2 * PG));
    T_CHECK(at(a)[0] == 0x11 && at(a + n - 1)[0] == 0x11);
    // Fresh read-write pages over a range
    memset((void *)(uintptr_t)a, 0x22, n);
    T_CHECK(plat_mem_replace_anon(a, n));
    T_CHECK(all_zero(a, n));
    T_EQ_U64(state(a, a + n, &end), (uint64_t)PLAT_PROT_RW);
    T_EQ_U64(end, a + n);
    T_CHECK(plat_mem_decommit(a, n));
}

static void discard(void) {
    uint64_t a = R1 + 2 * MB, n = 12 * HPG, calls, bytes, end;
    T_CHECK(plat_mem_commit(a, n));
    memset((void *)(uintptr_t)a, 0x5a, n);
    T_CHECK(plat_mem_decommit(a + 7 * HPG, HPG));
    T_CHECK(plat_mem_protect(a + 9 * HPG + PG, PG, PLAT_PROT_READ));
    PlatDiscardPin *first = plat_mem_discard_pin(a + 4 * HPG - 1, 2);
    PlatDiscardPin *second = plat_mem_discard_pin(a + 4 * HPG + 1, HPG);
    T_CHECK(first && second);
    // Three runs: pages 2, 6 and 8. Page 9 is partly read-only. Pages 0/11 are
    // partial edges and pages 1/10 are the allocator margins.
    plat_mem_discard(a + PG, n - 2 * PG, &calls, &bytes);
    T_EQ_U64(calls, 3);
    T_EQ_U64(bytes, 3 * HPG);
    T_CHECK(at(a + HPG)[0] == 0x5a && at(a + 10 * HPG)[0] == 0x5a);
    T_CHECK(at(a + 3 * HPG)[0] == 0x5a && at(a + 5 * HPG)[0] == 0x5a);
    T_EQ_U64(state(a + 7 * HPG, a + 8 * HPG, &end), (uint64_t)PLAT_MEM_RESERVED);
    T_EQ_U64(state(a + 9 * HPG + PG, a + 10 * HPG, &end), PLAT_PROT_READ);
    plat_mem_discard_unpin(first);
    // The overlapping pin still excludes pages 4 and 5.
    plat_mem_discard(a + 2 * HPG, 5 * HPG, &calls, &bytes);
    T_EQ_U64(calls, 1);
    T_EQ_U64(bytes, HPG);
    plat_mem_discard_unpin(second);
    plat_mem_discard(a + 2 * HPG, 5 * HPG, &calls, &bytes);
    T_EQ_U64(calls, 1);
    T_EQ_U64(bytes, 3 * HPG);
    plat_mem_discard_reuse(a + 3 * HPG + PG, 3 * HPG - PG);
    T_CHECK(at(a + 4 * HPG)[0] == 0x5a || !at(a + 4 * HPG)[0]);
    at(a + 4 * HPG)[0] = 0x11;
    T_CHECK(at(a + 4 * HPG)[0] == 0x11);
    plat_mem_discard(UINT64_MAX - HPG, n, &calls, &bytes);
    T_EQ_U64(calls, 0);
    T_EQ_U64(bytes, 0);
    T_CHECK(plat_mem_decommit(a, n));
}

static int has(const uint64_t *pages, uint64_t n, uint64_t p) {
    for (uint64_t i = 0; i < n; i++)
        if (pages[i] == p) return 1;
    return 0;
}

// The write watch: a written host page reports its committed guest pages, nothing else; reset re-arms.
static void write_watch(void) {
    uint64_t pages[256], n, w = R2;
    T_CHECK(plat_mem_commit(w, 256 * KB));
    T_EQ_U64(plat_mem_written(w, 4 * MB, pages, 256, 1), 0);   // committed pages start unwritten
    at(w)[1] = 1;                     // guest page 0, host page 0
    at(w + 5 * PG)[7] = 1;            // guest page 5, host page 1
    at(w + 33 * PG + 100)[0] = 1;     // guest page 33, host page 8
    n = plat_mem_written(w, 4 * MB, pages, 256, 0);
    // 16 KiB host pages: every committed guest page of a written host page counts as written
    T_EQ_U64(n, 12);
    for (uint64_t g = 0; g < 8; g++) T_CHECK(has(pages, n, w + g * PG));
    for (uint64_t g = 32; g < 36; g++) T_CHECK(has(pages, n, w + g * PG));
    for (uint64_t i = 1; i < n && i < 256; i++) T_CHECK(pages[i] > pages[i - 1]);   // address order
    T_EQ_U64(plat_mem_written(w, 4 * MB, pages, 256, 0), 12);   // without reset: the same again
    T_EQ_U64(plat_mem_written(w, 4 * MB, pages, 5, 0), 5);       // at most max
    T_EQ_U64(plat_mem_written(w + 4 * PG, 4 * PG, pages, 256, 0), 4);   // only the range asked about
    T_EQ_U64(pages[0], w + 4 * PG);
    T_EQ_U64(plat_mem_written(w, 4 * MB, pages, 256, 1), 12);
    T_EQ_U64(plat_mem_written(w, 4 * MB, pages, 256, 1), 0);   // reset: unwritten again
    at(w + 6 * PG)[0] = 2;   // the re-armed host page faults again
    n = plat_mem_written(w, 4 * MB, pages, 256, 1);
    T_EQ_U64(n, 4);
    T_EQ_U64(pages[0], w + 4 * PG);

    // Exactly the pages written where each host page holds one committed guest page
    uint64_t s = w + MB;
    for (int i = 0; i < 8; i++) T_CHECK(plat_mem_commit(s + (uint64_t)i * HPG + PG, PG));   // guest page 1 of each
    T_EQ_U64(plat_mem_written(s, MB, pages, 256, 1), 0);
    at(s + 2 * HPG + PG)[5] = 3;
    at(s + 6 * HPG + PG + PG - 1)[0] = 3;
    n = plat_mem_written(s, MB, pages, 256, 1);
    T_EQ_U64(n, 2);
    T_EQ_U64(pages[0], s + 2 * HPG + PG);
    T_EQ_U64(pages[1], s + 6 * HPG + PG);

    // A read does not count; a page made read-only and back does not lose a later write
    T_CHECK(at(w + 9 * PG)[0] == 0);
    T_EQ_U64(plat_mem_written(w, 4 * MB, pages, 256, 1), 0);
    T_CHECK(plat_mem_protect(w + 8 * PG, 4 * PG, PLAT_PROT_READ));
    T_CHECK(plat_mem_protect(w + 8 * PG, 4 * PG, PLAT_PROT_RW));
    at(w + 10 * PG)[0] = 4;
    n = plat_mem_written(w, 4 * MB, pages, 256, 1);
    T_EQ_U64(n, 4);
    T_EQ_U64(pages[0], w + 8 * PG);

    // The kernel's writes: a pread into armed pages lands (plat_file_pread opens them first) and counts as written
    char path[] = "/Volumes/Working/tmp/cradlekit-t-darwin-mem-XXXXXX";
    int fd = mkstemp(path);
    T_CHECK(fd >= 0);
    if (fd >= 0) {
        static char data[2 * 16384];
        memset(data, 0x77, sizeof data);
        T_CHECK(write(fd, data, sizeof data) == (ssize_t)sizeof data);
        close(fd);
        // pread straight into an armed page fails: the kernel does not fault for us
        int raw = open(path, O_RDONLY);
        T_CHECK(raw >= 0 && pread(raw, (void *)(uintptr_t)(w + 20 * PG), 64, 0) < 0 && errno == EFAULT);
        if (raw >= 0) close(raw);
        PlatFile *f = plat_file_open(path);
        T_CHECK(f != NULL);
        if (f) {
            T_EQ_U64(plat_file_pread(f, (void *)(uintptr_t)(w + 20 * PG + 8), 2 * PG, 0), 2 * PG);
            T_CHECK(at(w + 20 * PG + 8)[0] == 0x77 && at(w + 22 * PG + 7)[0] == 0x77);
            plat_file_close(f);
        }
        n = plat_mem_written(w, 4 * MB, pages, 256, 1);
        T_EQ_U64(n, 4);   // guest pages 20-22 are in host page 5 (20-23)
        T_EQ_U64(pages[0], w + 20 * PG);
        unlink(path);
    }
    plat_mem_kernel_write((const void *)(uintptr_t)(w + 40 * PG), 1);
    n = plat_mem_written(w, 4 * MB, pages, 256, 1);
    T_EQ_U64(n, 4);
    T_EQ_U64(pages[0], w + 40 * PG);
    // The host's bulk writes: marked written at once
    plat_mem_prewrite(w + 48 * PG, 8 * PG);
    n = plat_mem_written(w, 4 * MB, pages, 256, 1);
    T_EQ_U64(n, 8);
    T_EQ_U64(pages[0], w + 48 * PG);
    T_EQ_U64(pages[7], w + 55 * PG);

    // Decommitted pages are no longer written; an unwatched committed range is untracked
    at(w + 60 * PG)[0] = 1;
    T_CHECK(plat_mem_decommit(w + 60 * PG, 4 * PG));
    T_EQ_U64(plat_mem_written(w, 4 * MB, pages, 256, 1), 0);
    T_EQ_U64(plat_mem_written(R1 + 16 * HPG + PG, PG, pages, 256, 0), UINT64_MAX);   // guest_pages()' committed page
    T_EQ_U64(plat_mem_written(R1 + 2 * MB, PG, pages, 256, 0), 0);             // reserved only: nothing written

    // Populated: the written host pages hold data, untouched reserved ones do not
    uint64_t runs[16][2];
    uint64_t r = plat_mem_populated(w, 64 * PG, runs, 16);
    T_CHECK(r != UINT64_MAX && r >= 1);
    if (r != UINT64_MAX && r >= 1) T_EQ_U64(runs[0][0], w);
    T_EQ_U64(plat_mem_populated(w + 2 * MB, MB, runs, 16), 0);
}

static void reserve_in(void) {
    uint64_t got = 0, lo = BASE + 128 * GB;
    T_CHECK(plat_mem_reserve(lo, 64 * MB, 0));   // the lowest hole is then above it
    T_CHECK(plat_mem_reserve_in(lo, lo + 4 * GB, 256 * MB, GB, 1, &got));
    T_EQ_U64(got, lo + GB);
    uint64_t end;
    T_EQ_U64(plat_mem_state(got, got + GB, &end), (uint64_t)PLAT_MEM_RESERVED);
    T_EQ_U64(end, got + 256 * MB);
    T_CHECK(!plat_mem_reserve_in(lo, lo + 64 * MB, 16 * MB, 0, 0, &got));   // all taken
    T_CHECK(!plat_mem_reserve_in(lo, lo + GB, 3 * GB, 0, 0, &got));         // larger than the range
}

// ---- hooks: a fault on a reserved page goes to the fault hook; when it leaves it, to the crash hook.

static volatile uint64_t hook_addr, hook_calls;
static volatile int hook_write, hook_commit;

static int fault_hook(uint64_t a) {
    hook_calls++;
    hook_addr = a;
    hook_write = plat_fault_write;
    if (hook_commit) return plat_mem_commit(a & ~(PG - 1), PG);
    return 0;
}

static void hooks_retry(void) {
    plat_mem_fault_hook(fault_hook);
    uint64_t p = R1 + 3 * MB + 2 * PG;
    hook_commit = 1, hook_calls = 0;
    at(p)[12] = 9;   // reserved: the hook commits it, the write runs again
    T_EQ_U64(hook_calls, 1);
    T_EQ_U64(hook_addr, p + 12);
    T_CHECK(hook_write == 1);
    T_CHECK(at(p)[12] == 9);
    uint64_t end;
    T_EQ_U64(plat_mem_state(p, p + PG, &end), (uint64_t)PLAT_PROT_RW);
    uint64_t q = R1 + 3 * MB + 8 * PG;   // another host page
    hook_calls = 0;
    T_CHECK(at(q)[0] == 0);   // a read goes to the hook too
    T_EQ_U64(hook_calls, 1);
    T_CHECK(hook_write == 0);
    hook_commit = 0;
}

// In a child, since the crash hook must end the process; its verdict comes back as the exit code (42: as expected).
static int child(void (*fn)(void)) {
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) {
        fn();
        _exit(1);   // not reached: the access crashes
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

static volatile uint64_t crash_at;

static void crash_check(const PlatCrash *c) {
    int ok = c->access == 1 && c->addr == crash_at && c->module == NULL && c->code == SIGBUS &&
             !strcmp(c->what, "bus error") && hook_calls == 1 && hook_addr == crash_at && c->rip &&
             c->offset == c->rip - plat_exe_base();
    if (!ok)
        fprintf(stderr, "crash record: %s code %u access %d addr %#llx module %s hook %llu rip %#lx offset %#lx\n",
                c->what, c->code, c->access, (unsigned long long)c->addr, c->module ? c->module : "(null)",
                (unsigned long long)hook_calls, (unsigned long)c->rip, (unsigned long)c->offset);
    _exit(ok ? 42 : 43);
}

static void crash_write(void) {
    hook_calls = 0, hook_commit = 0;
    plat_mem_fault_hook(fault_hook);
    plat_crash_hook(crash_check);
    crash_at = R1 + 3 * MB + 12 * PG + 24;   // reserved, never committed
    at(crash_at)[0] = 1;
}

static void wild_check(const PlatCrash *c) {
    int ok = c->access == 8 && c->addr == crash_at && c->rip == crash_at && c->module &&
             !strcmp(c->module, "no module") && c->offset == c->rip && c->ret != 0;
    if (!ok)
        fprintf(stderr, "wild record: %s access %d addr %#llx rip %#lx module %s ret %#lx\n", c->what, c->access,
                (unsigned long long)c->addr, (unsigned long)c->rip, c->module ? c->module : "(null)",
                (unsigned long)c->ret);
    _exit(ok ? 42 : 43);
}

static void crash_wild(void) {
    plat_crash_hook(wild_check);
    crash_at = R1 + 3 * MB + 16 * PG;   // reserved: a call there faults on the fetch, in no module
    void (*f)(void) = (void (*)(void))(uintptr_t)crash_at;
    f();
}

int main(void) {
    reserve();
    guest_pages();
    decommit();
    discard();
    write_watch();
    reserve_in();
    hooks_retry();
    T_EQ_U64(child(crash_write), 42);
    T_EQ_U64(child(crash_wild), 42);
    // plat_mem_alloc: zero, read-write
    uint8_t *m = plat_mem_alloc(1 << 20);
    T_CHECK(m && m[12345] == 0);
    if (m) m[0] = 1;
    void *al = plat_aligned_alloc(100, 4096);
    T_CHECK(al && ((uintptr_t)al & 4095) == 0);
    plat_aligned_free(al);
    T_CHECK(plat_mem_access_hook(NULL) == 0 && plat_mem_seal(R1, PG, 1) == 0);   // no sealed pages here
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
