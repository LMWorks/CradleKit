// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: Orbitals runtime/platform/ps5.c @ c7036a4 + working tree of 2026-11-29 and DKB Recomp runtime/platform/ps5.c @ 465a0f1 (GPL-3.0-or-later); methods from PS5_Grapnel @ 1c1ef33 (GPL-3.0): SCHED_RR threads, the 8-byte cpuset.
// PS5 implementation of platform.h, threads, preemption and fibers (the parts: ps5_int.h), for the console's native
// title: a jailbroken PS5, the payload SDK's ps5platform layer, RADV linked in for the GPU. Orbitals' PS5 code was
// adapted from DKB Recomp's PS5 port, whose platform layer follows Grapnel's (morpheus302/PS5_Grapnel, GPL-3.0), which
// plays its game on the console.
//
// - Threads start as SCHED_RR: a title's threads are SCHED_FIFO, which never time-slices threads of one priority, and
//   the runtime's guest threads spin and hand cores over among themselves (kernel.c, kernel_cores.c), which needs them
//   sliced.
// - Native stacks grow through their own direct-memory fault path outside the guest window.
// - CPU affinity goes through the platform's 8-byte cpuset (libkernel answers ERANGE to FreeBSD's 32-byte one).
// - Preemption: linux.c's signal handshake (SIGUSR2) with FreeBSD's machine context (mc_rip, mc_rsp).
// - Fibers: the System V x86-64 stack switch of linux.c.
// - _setjmp and _longjmp without the signal mask's system call (the console's libc has only setjmp and longjmp).
#define _BSD_SOURCE
#include <pthread.h>
#include <pthread_np.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/ucontext.h>
#include <time.h>

#include <ps5platform/libc.h>

#include "platform.h"
#include "ps5_int.h"
#include "ps5_cpu_profile.h"

// ---- threads

struct PlatThread {
    pthread_t t;
    PlatThreadFn fn;
    void *arg;
    volatile int32_t tid;
    void *stack;
    void *signal_stack;
    size_t stack_size;
    PlatThread *reap_next;
    int detached, finished;
    char name[32];
};

enum { SIGNAL_STACK_BYTES = 64 << 10 };
static int set_alt_stack(void *p) {
    stack_t ss = {.ss_sp = p, .ss_size = SIGNAL_STACK_BYTES};
    return !sigaltstack(&ss, NULL);
}

// The main thread keeps its alternate stack for the life of the process.
void ps5_alt_stack(void) {
    stack_t cur;
    if (!sigaltstack(NULL, &cur) && !(cur.ss_flags & SS_DISABLE)) return;
    void *p = malloc(SIGNAL_STACK_BYTES);
    if (!p || !set_alt_stack(p)) {
        free(p);
        fputs("FATAL: PS5 could not install the main alternate signal stack\n", stderr);
        abort();
    }
}

static PlatOnce reap_once = PLAT_ONCE_INIT;
static PlatMutex reap_lock = PLAT_MUTEX_INIT;
static PlatCond reap_cv;
static PlatThread *reap_head, *reap_poisoned;
static int reap_ready;

static void thread_free(PlatThread *t) {
    ps5_stack_free(t->stack, t->stack_size);
    free(t->signal_stack);
    free(t);
}

static void *reap_main(void *unused) {
    (void)unused;
    for (;;) {
        plat_mutex_lock(&reap_lock);
        while (!reap_head) plat_cond_wait(&reap_cv, &reap_lock);
        PlatThread *t = reap_head;
        reap_head = t->reap_next;
        plat_mutex_unlock(&reap_lock);
        const int err = pthread_join(t->t, NULL);
        if (!err) thread_free(t);
        else {
            // No reclamation is safe without a successful join.
            t->reap_next = reap_poisoned;
            reap_poisoned = t;
            fprintf(stderr, "PS5: could not join detached thread '%s' (%d); entry poisoned\n", t->name, err);
        }
    }
}

static void reap_init(void *unused) {
    (void)unused;
    plat_cond_init(&reap_cv);
    pthread_attr_t attr;
    pthread_t t;
    if (pthread_attr_init(&attr)) return;
    if (!pthread_attr_setstacksize(&attr, 256 << 10) && !pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED))
        reap_ready = !pthread_create(&t, &attr, reap_main, NULL);
    pthread_attr_destroy(&attr);
}

static void reap_enqueue(PlatThread *t) {
    t->reap_next = reap_head;
    reap_head = t;
    plat_cond_signal(&reap_cv);
}

static void thread_finished(void *p) {
    PlatThread *t = p;
    ps5_fault_retry_clear((uint32_t)t->tid);
    plat_mirror_thread_exit();
    if (ps5_cpu_profile_frames) ps5_cpu_thread_finish();
    plat_mutex_lock(&reap_lock);
    t->finished = 1;
    if (t->detached) reap_enqueue(t);
    plat_mutex_unlock(&reap_lock);
}

// A title's threads are SCHED_FIFO: FreeBSD's ULE then runs one until it blocks or yields, and threads of one priority
// get no slices. The runtime's guest threads spin and hand cores over among themselves (kernel.c), which needs them
// sliced: each thread is made SCHED_RR at its priority's place in RR's range (Grapnel's ps5_platform.c
// hos_ps5_sched_apply). <env_prefix>PS5_SCHED=keep leaves the console's policy.
static void sched_rr(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = ps5_getenv("PS5_SCHED");
        mode = e && !strcmp(e, "keep") ? 0 : 1;
    }
    if (!mode) return;
    struct sched_param p;
    int pol = -1;
    if (pthread_getschedparam(pthread_self(), &pol, &p) || pol != SCHED_FIFO) return;
    int lo1 = sched_get_priority_min(SCHED_FIFO), hi1 = sched_get_priority_max(SCHED_FIFO);
    int lo2 = sched_get_priority_min(SCHED_RR), hi2 = sched_get_priority_max(SCHED_RR);
    if (hi1 > lo1 && hi2 >= lo2 && (lo1 != lo2 || hi1 != hi2))
        p.sched_priority = lo2 + (int)((int64_t)(p.sched_priority - lo1) * (hi2 - lo2) / (hi1 - lo1));
    pthread_setschedparam(pthread_self(), SCHED_RR, &p);
}

static void *thread_main(void *p) {
    PlatThread *t = p;
    if (!set_alt_stack(t->signal_stack)) {
        fputs("FATAL: PS5 could not install a native thread's alternate signal stack\n", stderr);
        abort();
    }
    sched_rr();
    __atomic_store_n(&t->tid, (int32_t)pthread_getthreadid_np(), __ATOMIC_RELEASE);
    if (t->name[0]) pthread_set_name_np(pthread_self(), t->name);
    if (ps5_cpu_profile_frames) ps5_cpu_thread_start(t->name);
    pthread_cleanup_push(thread_finished, t);
    t->fn(t->arg);
    pthread_cleanup_pop(1);
    return NULL;
}

PlatThread *plat_thread_new(PlatThreadFn fn, void *arg, const char *name) {
    return plat_thread_new_ex(fn, arg, name, 0);
}

PlatThread *plat_thread_new_ex(PlatThreadFn fn, void *arg, const char *name, size_t stack) {
    if (stack > SIZE_MAX - PS5_UNIT) return NULL;
    PlatThread *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->fn = fn;
    t->arg = arg;
    if (name) snprintf(t->name, sizeof t->name, "%s", name);
    t->stack_size = ((stack ? stack : PLAT_STACK_DEFAULT) + PS5_UNIT - 1) & ~(size_t)(PS5_UNIT - 1);
    t->stack = ps5_stack_new(t->stack_size);
    if (!t->stack) {
        free(t);
        return NULL;
    }
    t->signal_stack = malloc(SIGNAL_STACK_BYTES);
    if (!t->signal_stack) {
        thread_free(t);
        return NULL;
    }
    pthread_attr_t a;
    int e = pthread_attr_init(&a);
    if (!e) {
        e = pthread_attr_setstack(&a, (char *)t->stack + PS5_UNIT, t->stack_size - PS5_UNIT);
        if (!e) e = pthread_create(&t->t, &a, thread_main, t);
        pthread_attr_destroy(&a);
    }
    if (e) {
        thread_free(t);
        return NULL;
    }
    return t;
}

int plat_thread_spawn(PlatThreadFn fn, void *arg, const char *name, size_t stack) {
    plat_once(&reap_once, reap_init, NULL);
    if (!reap_ready) return 0;
    PlatThread *t = plat_thread_new_ex(fn, arg, name, stack);
    if (t) plat_thread_detach(t);
    return t != NULL;
}

void plat_thread_join(PlatThread *t) {
    const unsigned previous = ps5_cpu_enter(PS5_CPU_WAIT);
    const int result = pthread_join(t->t, NULL);
    ps5_cpu_leave(previous);
    if (!result) thread_free(t);
    else fprintf(stderr, "PS5: could not join thread '%s' (%d)\n", t->name, result);
}

int plat_thread_join_ns(PlatThread *t, uint64_t ns) {
    struct timespec at;
    clock_gettime(CLOCK_REALTIME, &at);
    uint64_t now = (uint64_t)at.tv_sec * 1000000000u + (uint64_t)at.tv_nsec;
    uint64_t end = ns > UINT64_MAX - now ? UINT64_MAX : now + ns;
    at.tv_sec = (time_t)(end / 1000000000u), at.tv_nsec = (long)(end % 1000000000u);
    const unsigned previous = ps5_cpu_enter(PS5_CPU_WAIT);
    const int result = pthread_timedjoin_np(t->t, NULL, &at);
    ps5_cpu_leave(previous);
    if (result) return 0;
    thread_free(t);
    return 1;
}

// Keep the pthread joinable so the reaper can prove it no longer executes on our stack.
void plat_thread_detach(PlatThread *t) {
    plat_once(&reap_once, reap_init, NULL);
    if (!reap_ready) {
        fputs("FATAL: PS5 could not start the detached-thread reaper\n", stderr);
        abort();
    }
    plat_mutex_lock(&reap_lock);
    t->detached = 1;
    if (t->finished) reap_enqueue(t);
    plat_mutex_unlock(&reap_lock);
}

// ---- processors. The console's CPU: eight Zen 2 cores with two threads each; a title may run on 13 of the 16
// (0x1fff). Logical processors 2k and 2k + 1 share core k.

// The console's affinity calls take an 8-byte set (Grapnel's win32_posix.c, EglantinePS5): FreeBSD's 32-byte cpuset_t
// gets ERANGE from libkernel.
static uint64_t affinity_of(pthread_t th) {
    uint64_t m = 0;
    return ps5_pthread_getaffinity_np(th, sizeof m, &m) ? 0 : m;
}

uint64_t plat_thread_affinity(PlatThread *t, uint64_t mask) {
    pthread_t th = t ? t->t : pthread_self();
    uint64_t old = affinity_of(th);
    if (!old || ps5_pthread_setaffinity_np(th, sizeof mask, &mask)) return 0;
    return old;
}

// The processors the title may use (Orbitals): its runtime sizes its worker pools and virtual cores by plat_cpu_count,
// and threads past the 13 only queue on the same 13. DKB answered 16 here but never calls it (it sizes by
// plat_cpu_usable, below, which answers the same 13).
uint32_t plat_cpu_count(void) {
    int n = __builtin_popcountll(affinity_of(pthread_self()));
    return n > 0 ? (uint32_t)n : 13;
}

uint32_t plat_cpu_usable(void) {
    uint64_t m = affinity_of(pthread_self());
    int n = __builtin_popcountll(m);
    return n > 0 ? (uint32_t)n : 13;
}

int plat_cpu_cores(uint64_t *all, uint64_t *first) {
    uint64_t m = affinity_of(pthread_self());
    if (!m) m = 0x1fff;
    *all = m, *first = 0;
    int cores = 0;
    for (int c = 0; c < 32; c++)
        if (m >> (2 * c) & 3) *first |= 1ull << (2 * c + !(m >> (2 * c) & 1)), cores++;
    return cores;
}

int plat_process_affinity(uint64_t mask) {
    // Threads started later inherit it from the one that starts them; the runtime calls this before its threads.
    return ps5_pthread_setaffinity_np(pthread_self(), sizeof mask, &mask) == 0;
}

uint64_t plat_thread_cpu_ns(uint32_t tid) {
    (void)tid;   // no way from a thread id to its clock here (no /proc, no pthread_getcpuclockid by id)
    return 0;
}

uint64_t plat_self_cpu_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)) return 0;
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

// Priorities stay as SCHED_RR gives them: one level for every thread, which the runtime's own scheduling assumes works
// (the Windows levels only nudge the OS there, and on Linux without CAP_SYS_NICE they are skipped the same way).
void plat_thread_priority(int prio) { (void)prio; }
void plat_thread_set_priority(PlatThread *t, int prio) { (void)t, (void)prio; }
int plat_thread_priority_get(void) { return PLAT_PRIO_NORMAL; }
void plat_yield(void) { sched_yield(); }

// ---- thread interruption: linux.c's signal handshake, with FreeBSD's machine context.
enum { INTR_IDLE, INTR_REQ, INTR_STOPPED, INTR_GO };
#define INTR_WAIT_NS 200000u

struct PlatIntr {
    pthread_t pt;
    volatile int32_t state;
    uint64_t rip, rsp, to;
};

static __thread PlatIntr *intr_me;
static int intr_sig;

static void intr_handler(int sig, siginfo_t *si, void *uc) {
    (void)sig, (void)si;
    PlatIntr *t = intr_me;
    ucontext_t *u = uc;
    if (!t) return;
    t->rip = (uint64_t)u->uc_mcontext.mc_rip;
    t->rsp = (uint64_t)u->uc_mcontext.mc_rsp;
    int32_t req = INTR_REQ;
    if (!__atomic_compare_exchange_n(&t->state, &req, INTR_STOPPED, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return;
    while (__atomic_load_n(&t->state, __ATOMIC_ACQUIRE) != INTR_GO) plat_pause();
    if (t->to) u->uc_mcontext.mc_rip = (__register_t)t->to;
    __atomic_store_n(&t->state, INTR_IDLE, __ATOMIC_RELEASE);
}

// On unless <env_prefix>PS5_INTR=0. Without it the runtime preempts at SVCs and indirect calls only (kernel.c, as with
// DKB_ASYNC_PREEMPT=0), and on the console DKB Recomp's game then crashed in two runs of three right after the mode
// select (a null pointer in main+0x172xxx-0x177xxx, after the first save commit); with it, every run since has played
// on.
PlatIntr *plat_intr_self(void) {
    static PlatMutex install = PLAT_MUTEX_INIT;
    static int allowed = -1;
    if (allowed < 0) {
        const char *e = ps5_getenv("PS5_INTR");
        allowed = !(e && !strcmp(e, "0"));
    }
    if (!allowed) return NULL;
    if (!__atomic_load_n(&intr_sig, __ATOMIC_ACQUIRE)) {
        plat_mutex_lock(&install);
        if (!intr_sig) {
            struct sigaction sa = {.sa_sigaction = intr_handler, .sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK};
            sigemptyset(&sa.sa_mask);
            if (!sigaction(SIGUSR2, &sa, NULL)) __atomic_store_n(&intr_sig, SIGUSR2, __ATOMIC_RELEASE);
        }
        plat_mutex_unlock(&install);
    }
    if (!intr_sig) return NULL;
    PlatIntr *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->pt = pthread_self();
    intr_me = t;
    return t;
}

void plat_intr_free(PlatIntr *t) {
    if (!t) return;
    if (intr_me == t) intr_me = NULL;
    else {
        while (__atomic_load_n(&t->state, __ATOMIC_ACQUIRE) == INTR_GO) plat_pause();
    }
    free(t);
}

int plat_intr_stop(PlatIntr *t, uint64_t *rip, uint64_t *rsp) {
    int32_t idle = INTR_IDLE;
    if (!__atomic_compare_exchange_n(&t->state, &idle, INTR_REQ, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return 0;
    if (pthread_kill(t->pt, intr_sig)) {
        __atomic_store_n(&t->state, INTR_IDLE, __ATOMIC_RELEASE);
        return 0;
    }
    uint64_t end = plat_now_ns() + INTR_WAIT_NS;
    while (__atomic_load_n(&t->state, __ATOMIC_ACQUIRE) != INTR_STOPPED) {
        if (plat_now_ns() < end) {
            plat_pause();
            continue;
        }
        int32_t req = INTR_REQ;
        if (__atomic_compare_exchange_n(&t->state, &req, INTR_IDLE, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return 0;
    }
    *rip = t->rip;
    *rsp = t->rsp;
    return 1;
}

int plat_intr_resume(PlatIntr *t, uint64_t to) {
    t->to = to;
    __atomic_store_n(&t->state, INTR_GO, __ATOMIC_RELEASE);
    return 1;
}

// ---- fibers: linux.c's stack switch (the same System V x86-64 ABI), stacks from ps5_mem.c.
struct PlatFiber {
    void *sp;
    void *stack;
    size_t size;
};

void plat_fiber_swap(void **save, void *load);
void plat_fiber_entry(void);
__asm__(".text\n"
        ".globl plat_fiber_swap\n"
        ".type plat_fiber_swap, @function\n"
        ".p2align 4\n"
        "plat_fiber_swap:\n"
        "    .cfi_startproc\n"
        "    pushq %rbp\n"
        "    pushq %rbx\n"
        "    pushq %r12\n"
        "    pushq %r13\n"
        "    pushq %r14\n"
        "    pushq %r15\n"
        "    subq $16, %rsp\n"
        "    stmxcsr 8(%rsp)\n"
        "    fnstcw (%rsp)\n"
        "    movq %rsp, (%rdi)\n"
        "    movq %rsi, %rsp\n"
        "    fldcw (%rsp)\n"
        "    ldmxcsr 8(%rsp)\n"
        "    addq $16, %rsp\n"
        "    popq %r15\n"
        "    popq %r14\n"
        "    popq %r13\n"
        "    popq %r12\n"
        "    popq %rbx\n"
        "    popq %rbp\n"
        "    ret\n"
        "    .cfi_endproc\n"
        ".size plat_fiber_swap, .-plat_fiber_swap\n"
        ".globl plat_fiber_entry\n"
        ".type plat_fiber_entry, @function\n"
        ".p2align 4\n"
        "plat_fiber_entry:\n"
        "    andq $-16, %rsp\n"
        "    movq %r13, %rdi\n"
        "    callq *%r12\n"
        "    ud2\n"
        ".size plat_fiber_entry, .-plat_fiber_entry\n");

static __thread PlatFiber *fiber_cur;
static __thread PlatFiber fiber_own;

PlatFiber *plat_fiber_self(void) {
    fiber_own = (PlatFiber){0};
    fiber_cur = &fiber_own;
    return &fiber_own;
}

void plat_fiber_unself(void) { fiber_cur = NULL; }

PlatFiber *plat_fiber_new(size_t stack, void (*fn)(void *arg), void *arg) {
    if (stack > SIZE_MAX - PS5_UNIT) return NULL;
    PlatFiber *f = calloc(1, sizeof *f);
    if (!f) return NULL;
    stack = (stack + PS5_UNIT - 1) & ~(size_t)(PS5_UNIT - 1);
    void *m = ps5_stack_new(stack);
    if (!m) {
        free(f);
        return NULL;
    }
    f->stack = m, f->size = stack;
    // The first switch pops the FP control words, r15..r12, rbx, rbp, then returns into plat_fiber_entry with
    // r12 = fn and r13 = arg (the 16-byte alignment the ABI wants at the call in plat_fiber_entry).
    uint64_t *top = (uint64_t *)(((uintptr_t)m + stack) & ~(uintptr_t)15);
    uint64_t *sp = top - 10;
    sp[0] = 0x037f;   // x87 control word
    sp[1] = 0x1f80;   // MXCSR
    sp[2] = sp[3] = 0;   // r15, r14
    sp[4] = (uint64_t)(uintptr_t)arg;   // r13
    sp[5] = (uint64_t)(uintptr_t)fn;    // r12
    sp[6] = sp[7] = 0;   // rbx, rbp
    sp[8] = (uint64_t)(uintptr_t)plat_fiber_entry;
    sp[9] = 0;
    f->sp = sp;
    return f;
}

void plat_fiber_switch(PlatFiber *to) {
    PlatFiber *from = fiber_cur;
    fiber_cur = to;
    plat_fiber_swap(&from->sp, to->sp);
}

void plat_fiber_free(PlatFiber *f) {
    if (!f) return;
    if (f->stack) ps5_stack_free(f->stack, f->size);
    free(f);
}

// ---- _setjmp and _longjmp (DKB): the console's libc has only setjmp and longjmp, which save and restore the signal
// mask with a system call. The lifted code's setjmp (gen.py RT_SETJMP) and hostfn.c's longjmp use the mask-less pair:
// the callee-saved registers, the stack pointer, the return address, MXCSR and the x87 control word, in the first 10
// words of the jmp_buf (FreeBSD's holds 12).
__asm__(".text\n"
        ".globl _setjmp\n"
        ".type _setjmp, @function\n"
        ".p2align 4\n"
        "_setjmp:\n"
        "    movq (%rsp), %rdx\n"        // the return address
        "    movq %rdx, 0(%rdi)\n"
        "    movq %rbx, 8(%rdi)\n"
        "    leaq 8(%rsp), %rdx\n"       // the stack pointer after the return
        "    movq %rdx, 16(%rdi)\n"
        "    movq %rbp, 24(%rdi)\n"
        "    movq %r12, 32(%rdi)\n"
        "    movq %r13, 40(%rdi)\n"
        "    movq %r14, 48(%rdi)\n"
        "    movq %r15, 56(%rdi)\n"
        "    fnstcw 64(%rdi)\n"
        "    stmxcsr 72(%rdi)\n"
        "    xorl %eax, %eax\n"
        "    ret\n"
        ".size _setjmp, .-_setjmp\n"
        ".globl _longjmp\n"
        ".type _longjmp, @function\n"
        ".p2align 4\n"
        "_longjmp:\n"
        "    movl %esi, %eax\n"
        "    testl %eax, %eax\n"
        "    jnz 1f\n"
        "    incl %eax\n"                // longjmp(env, 0) returns 1
        "1:\n"
        "    movq 8(%rdi), %rbx\n"
        "    movq 16(%rdi), %rsp\n"
        "    movq 24(%rdi), %rbp\n"
        "    movq 32(%rdi), %r12\n"
        "    movq 40(%rdi), %r13\n"
        "    movq 48(%rdi), %r14\n"
        "    movq 56(%rdi), %r15\n"
        "    fldcw 64(%rdi)\n"
        "    ldmxcsr 72(%rdi)\n"
        "    jmp *0(%rdi)\n"
        ".size _longjmp, .-_longjmp\n");
