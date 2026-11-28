// SPDX-License-Identifier: GPL-3.0-or-later
// macOS backend: threads, interrupting a running thread (plat_intr_stop / resume, a redirection and the way back
// through plat_intr_return, as kernel preemption does), fibers and priorities.
#ifdef __APPLE__
#include <stddef.h>
#include <string.h>

#include "platform.h"
#include "t.h"

// ---- threads

static volatile int32_t ran;
static void count(void *arg) { plat_add32(&ran, (int32_t)(intptr_t)arg); }

static void slow(void *arg) {
    (void)arg;
    plat_sleep_ms(50);
}

static void threads(void) {
    PlatThread *t[8];
    for (int i = 0; i < 8; i++) t[i] = plat_thread_new(count, (void *)(intptr_t)(i + 1), "t-darwin-count");
    for (int i = 0; i < 8; i++) {
        T_CHECK(t[i] != NULL);
        if (t[i]) plat_thread_join(t[i]);
    }
    T_EQ_U64(ran, 36);
    PlatThread *s = plat_thread_new_ex(slow, NULL, "t-darwin-slow", 256 << 10);
    T_CHECK(s != NULL);
    if (s) {
        T_CHECK(plat_thread_join_ns(s, 1000000) == 0);   // still running after 1 ms
        T_CHECK(plat_thread_join_ns(s, 5000000000ull) == 1);
    }
    T_CHECK(plat_thread_spawn(count, (void *)(intptr_t)100, "t-darwin-spawn", 0));
    for (int i = 0; i < 1000 && ran < 136; i++) plat_sleep_ms(1);
    T_EQ_U64(ran, 136);
    T_CHECK(plat_cpu_count() >= 1 && plat_cpu_usable() >= 1);
    uint64_t all = 0, first = 0;
    int cores = plat_cpu_cores(&all, &first);
    T_CHECK(cores >= 1 && all && first);
    T_CHECK(plat_thread_id() != 0);
    T_CHECK(plat_thread_cpu_ns(plat_thread_id()) > 0);
    uint64_t c0 = plat_self_cpu_ns();
    for (volatile int i = 0; i < 2000000; i++) {}
    T_CHECK(plat_self_cpu_ns() > c0);
    plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);
    T_EQ_U64(plat_thread_priority_get(), (uint64_t)PLAT_PRIO_BELOW_NORMAL);
    plat_thread_priority(PLAT_PRIO_NORMAL);
    T_EQ_U64(plat_thread_priority_get(), (uint64_t)PLAT_PRIO_NORMAL);
    T_CHECK(plat_thread_affinity(NULL, 1) == 0);   // no affinity on macOS: reported as failure
}

// ---- interruption. The spinning thread keeps live values in general and FP registers; a stop must freeze it, a
// resume let it go on, and a redirection to t_stub plus plat_intr_return must leave every register as it was.

static PlatIntr *spin_intr;
static volatile int spin_stop, spin_running;
static volatile uint64_t spin_progress, spin_iters, spin_sum;
static volatile double spin_fsum;

static void spin(void *arg) {
    (void)arg;
    spin_intr = plat_intr_self();
    __atomic_store_n(&spin_running, 1, __ATOMIC_RELEASE);
    uint64_t n = 0, s = 0x1234;
    double d = 0;
    while (!spin_stop) {
        s = s * 6364136223846793005ull + n;
        d += 0.5;
        spin_progress = ++n;
    }
    spin_iters = n, spin_sum = s, spin_fsum = d;
}

// What the stub needs: where the thread was stopped, and a count of its runs.
static volatile uint64_t stub_rip, stub_hits, stub_sp;
uint64_t t_stub_rip(void) { return stub_rip; }
void t_stub_hit(const PlatIntrCtx *c) {
    stub_hits++;
    stub_sp = c->sp;
}

// kernel.c's kern_ap_stub, cut down: below the 128-byte red zone, the whole context as a PlatIntrCtx, the interrupted
// pc from t_stub_rip, a call into C, and plat_intr_return to go back.
_Static_assert(offsetof(PlatIntrCtx, sp) == 248 && offsetof(PlatIntrCtx, pc) == 256 &&
                   offsetof(PlatIntrCtx, nzcv) == 264 && offsetof(PlatIntrCtx, fpcr) == 272 &&
                   offsetof(PlatIntrCtx, q) == 288 && sizeof(PlatIntrCtx) == 800,
               "t_stub frame layout");
void t_stub(void);
__asm__(".text\n"
        ".globl _t_stub\n"
        ".p2align 4\n"
        "_t_stub:\n"
        "    sub sp, sp, #928\n"
        "    stp x0, x1, [sp, #0]\n"
        "    stp x2, x3, [sp, #16]\n"
        "    stp x4, x5, [sp, #32]\n"
        "    stp x6, x7, [sp, #48]\n"
        "    stp x8, x9, [sp, #64]\n"
        "    stp x10, x11, [sp, #80]\n"
        "    stp x12, x13, [sp, #96]\n"
        "    stp x14, x15, [sp, #112]\n"
        "    stp x16, x17, [sp, #128]\n"
        "    stp x18, x19, [sp, #144]\n"
        "    stp x20, x21, [sp, #160]\n"
        "    stp x22, x23, [sp, #176]\n"
        "    stp x24, x25, [sp, #192]\n"
        "    stp x26, x27, [sp, #208]\n"
        "    stp x28, x29, [sp, #224]\n"
        "    str x30, [sp, #240]\n"
        "    add x9, sp, #928\n"
        "    str x9, [sp, #248]\n"
        "    mrs x9, nzcv\n"
        "    str x9, [sp, #264]\n"
        "    mrs x9, fpcr\n"
        "    mrs x10, fpsr\n"
        "    stp x9, x10, [sp, #272]\n"
        "    stp q0, q1, [sp, #288]\n"
        "    stp q2, q3, [sp, #320]\n"
        "    stp q4, q5, [sp, #352]\n"
        "    stp q6, q7, [sp, #384]\n"
        "    stp q8, q9, [sp, #416]\n"
        "    stp q10, q11, [sp, #448]\n"
        "    stp q12, q13, [sp, #480]\n"
        "    stp q14, q15, [sp, #512]\n"
        "    stp q16, q17, [sp, #544]\n"
        "    stp q18, q19, [sp, #576]\n"
        "    stp q20, q21, [sp, #608]\n"
        "    stp q22, q23, [sp, #640]\n"
        "    stp q24, q25, [sp, #672]\n"
        "    stp q26, q27, [sp, #704]\n"
        "    stp q28, q29, [sp, #736]\n"
        "    stp q30, q31, [sp, #768]\n"
        "    bl _t_stub_rip\n"
        "    str x0, [sp, #256]\n"
        "    mov x0, sp\n"
        "    bl _t_stub_hit\n"
        "    mov x0, sp\n"
        "    bl _plat_intr_return\n"
        "    brk #0x1\n");

static void wait_progress(uint64_t past) {
    for (int i = 0; i < 5000 && spin_progress <= past; i++) plat_sleep_ms(1);
}

static void intr(void) {
    PlatThread *t = plat_thread_new(spin, NULL, "t-darwin-spin");
    T_CHECK(t != NULL);
    if (!t) return;
    while (!__atomic_load_n(&spin_running, __ATOMIC_ACQUIRE)) plat_yield();
    T_CHECK(spin_intr != NULL);
    PlatIntr *me = plat_intr_self();
    uint64_t rip = 0, rsp = 0;
    T_CHECK(me && plat_intr_stop(me, &rip, &rsp) == 0);   // a thread cannot stop itself
    plat_intr_free(me);
    wait_progress(1000);

    // Stopped: no progress while it is held, progress again after the resume
    T_CHECK(plat_intr_stop(spin_intr, &rip, &rsp) == 1);
    T_CHECK(rip != 0 && rsp != 0);
    uint64_t p0 = spin_progress;
    plat_sleep_ms(20);
    T_EQ_U64(spin_progress, p0);
    T_CHECK(plat_intr_resume(spin_intr, 0) == 1);
    wait_progress(p0);
    T_CHECK(spin_progress > p0);

    // Many stop / resume rounds, then one sent to the stub, which comes back through plat_intr_return
    for (int i = 0; i < 200; i++)
        if (plat_intr_stop(spin_intr, &rip, &rsp)) plat_intr_resume(spin_intr, 0);
    T_CHECK(plat_intr_stop(spin_intr, &rip, &rsp) == 1);
    stub_rip = rip;
    p0 = spin_progress;
    T_CHECK(plat_intr_resume(spin_intr, (uint64_t)(uintptr_t)t_stub) == 1);
    for (int i = 0; i < 5000 && !stub_hits; i++) plat_sleep_ms(1);
    T_EQ_U64(stub_hits, 1);
    T_EQ_U64(stub_sp, rsp);   // the stub saw the stack pointer the thread was stopped with
    wait_progress(p0 + 1000);
    T_CHECK(spin_progress > p0 + 1000);   // and it runs on after the return
    // A second round trip through the stub
    T_CHECK(plat_intr_stop(spin_intr, &rip, &rsp) == 1);
    stub_rip = rip;
    p0 = spin_progress;
    T_CHECK(plat_intr_resume(spin_intr, (uint64_t)(uintptr_t)t_stub) == 1);
    for (int i = 0; i < 5000 && stub_hits < 2; i++) plat_sleep_ms(1);
    T_EQ_U64(stub_hits, 2);
    wait_progress(p0 + 1000);

    spin_stop = 1;
    plat_thread_join(t);
    // Every register the loop kept came back: the sums match the iteration count
    uint64_t s = 0x1234;
    for (uint64_t n = 0; n < spin_iters; n++) s = s * 6364136223846793005ull + n;
    T_EQ_U64(spin_sum, s);
    T_CHECK(spin_fsum == (double)spin_iters * 0.5);
    T_EQ_U64(spin_progress, spin_iters);
    plat_intr_free(spin_intr);
}

// ---- fibers

static PlatFiber *main_fiber, *other_thread_fiber, *back;
static PlatFiber *fib;
static volatile int fib_steps;
static volatile uint32_t fib_fpcr;

static void fiber_fn(void *arg) {
    T_CHECK(arg == (void *)&fib_steps);
    for (;;) {
        fib_steps++;
        fib_fpcr = plat_fp_get();
        // The fiber's own rounding mode: the thread that switches back must not see it
        plat_fp_set((plat_fp_get() & ~PLAT_FP_RC_MASK) | (PLAT_FP_RC_MASK & (PLAT_FP_RC_MASK >> 1)));
        plat_fiber_switch(back);
    }
}

static void fiber_thread(void *arg) {
    (void)arg;
    other_thread_fiber = plat_fiber_self();
    back = other_thread_fiber;
    plat_fiber_switch(fib);   // the fiber resumes on this thread
    plat_fiber_unself();
}

static void fibers(void) {
    main_fiber = plat_fiber_self();
    fib = plat_fiber_new(64 << 10, fiber_fn, (void *)&fib_steps);
    T_CHECK(fib != NULL);
    if (!fib) return;
    uint32_t fp = plat_fp_get();
    back = main_fiber;
    plat_fiber_switch(fib);
    T_EQ_U64(fib_steps, 1);
    T_EQ_U64(plat_fp_get(), fp);   // the switch back restored this context's FP control
    plat_fiber_switch(fib);
    T_EQ_U64(fib_steps, 2);
    PlatThread *t = plat_thread_new(fiber_thread, NULL, "t-darwin-fiber");
    T_CHECK(t != NULL);
    if (t) plat_thread_join(t);
    T_EQ_U64(fib_steps, 3);
    back = main_fiber;
    plat_fiber_switch(fib);
    T_EQ_U64(fib_steps, 4);
    T_EQ_U64(plat_fp_get(), fp);
    plat_fiber_unself();
    plat_fiber_free(fib);
}

int main(void) {
    threads();
    intr();
    fibers();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
