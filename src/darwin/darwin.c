// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/darwin.c @ c7036a4 (+ working tree 2026-11-29) and DKB Recomp runtime/platform/darwin.c @ 465a0f1.
// macOS (Apple silicon) implementation of platform.h: pthreads and Mach threads, os_sync wait/wake locks, Mach virtual
// memory at fixed guest addresses with 16 KiB host pages, POSIX files, sysctl and Mach host statistics for the load
// counters, posix_spawn for child processes.
// The parts: darwin.c (threads, interruption, fibers), darwin_sync.c, darwin_fs.c, darwin_mem.c, darwin_sys.c.
#define _DARWIN_C_SOURCE
#include <errno.h>
#include <mach/mach.h>
#include <mach/thread_act.h>
#include <mach/thread_info.h>
#include <mach/thread_status.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "platform.h"
#include "darwin_int.h"

#define HOST_PAGE DARWIN_HOST_PAGE

// ---- threads

struct PlatThread {
    pthread_t t;
    PlatThreadFn fn;
    void *arg;
    pthread_override_t qos;   // a priority raised from outside (plat_thread_set_priority), kept until the next change
    char name[64];            // macOS keeps 63 characters
    // Completion for plat_thread_join_ns: macOS has no pthread_timedjoin_np.
    PlatMutex done_m;
    PlatCond done_c;
    int done;
    volatile int32_t refs;    // 2: creator + thread_main; last to drop frees t
};

// A signal stack for the calling thread, so the fault and crash handlers still run when its own stack is exhausted.
// Never freed: threads that end are few, and a stack freed while a handler might run on it would be worse.
void darwin_alt_stack(void) {
    stack_t cur;
    if (!sigaltstack(NULL, &cur) && !(cur.ss_flags & SS_DISABLE)) return;
    size_t size = 64 << 10;   // an arm64 signal frame with the NEON state takes about 1 KiB; the handlers need more
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return;
    stack_t ss = {.ss_sp = p, .ss_size = size};
    sigaltstack(&ss, NULL);
}

static void *thread_main(void *p) {
    PlatThread *t = p;
    darwin_alt_stack();
    if (t->name[0]) pthread_setname_np(t->name);   // macOS names only the calling thread
    t->fn(t->arg);
    plat_mirror_thread_exit();
    plat_mutex_lock(&t->done_m);
    t->done = 1;
    plat_cond_broadcast(&t->done_c);
    plat_mutex_unlock(&t->done_m);
    if (__atomic_sub_fetch(&t->refs, 1, __ATOMIC_ACQ_REL) == 0) {
        if (t->qos) pthread_override_qos_class_end_np(t->qos);
        free(t);
    }
    return NULL;
}

PlatThread *plat_thread_new(PlatThreadFn fn, void *arg, const char *name) {
    return plat_thread_new_ex(fn, arg, name, 0);
}

PlatThread *plat_thread_new_ex(PlatThreadFn fn, void *arg, const char *name, size_t stack) {
    PlatThread *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->fn = fn;
    t->arg = arg;
    t->refs = 2;
    if (name) snprintf(t->name, sizeof t->name, "%s", name);
    // The stack is mapped lazily, as Windows reserves it: only the pages a thread touches cost memory. pthreads wants
    // whole host pages, and at least PTHREAD_STACK_MIN.
    size_t sz = stack ? stack : PLAT_STACK_DEFAULT;
    sz = (sz + HOST_PAGE - 1) & ~(size_t)(HOST_PAGE - 1);
    if (sz < PTHREAD_STACK_MIN) sz = PTHREAD_STACK_MIN;
    pthread_attr_t a;
    pthread_attr_init(&a);
    pthread_attr_setstacksize(&a, sz);
    int e = pthread_create(&t->t, &a, thread_main, t);
    pthread_attr_destroy(&a);
    if (e) {
        free(t);
        return NULL;
    }
    return t;
}

// Apple silicon has no SMT: every logical processor is a core of its own, so "one per core" is the whole set and the
// caller's ONE_PER_CORE knob stays off. The count is hw.physicalcpu where the system gives it (never above the logical
// processors).
int plat_cpu_cores(uint64_t *all, uint64_t *first) {
    uint32_t n = plat_cpu_count();
    if (n > 64) n = 64;
    *all = n == 64 ? ~0ull : (1ull << n) - 1;
    *first = *all;
    uint64_t phys = 0;
    size_t sz = sizeof phys;
    if (sysctlbyname("hw.physicalcpu", &phys, &sz, NULL, 0) || !phys) return (int)n;
    return phys > (uint64_t)n ? (int)n : (int)phys;
}

// macOS has no thread affinity (the scheduler places threads on the performance and efficiency cores itself): both
// calls report failure, which the runtime treats as the OS choosing.
int plat_process_affinity(uint64_t mask) {
    (void)mask;
    return 0;
}

uint64_t plat_thread_affinity(PlatThread *t, uint64_t mask) {
    (void)t, (void)mask;
    return 0;
}

uint32_t plat_cpu_count(void) {
    int n = 0;
    size_t sz = sizeof n;
    if (!sysctlbyname("hw.activecpu", &n, &sz, NULL, 0) && n > 0) return (uint32_t)n;
    long k = sysconf(_SC_NPROCESSORS_ONLN);
    return k > 0 ? (uint32_t)k : 1;
}

// No affinity mask restricts a process here: every processor is usable.
uint32_t plat_cpu_usable(void) { return plat_cpu_count(); }

uint64_t plat_self_cpu_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

// tid is the thread's Mach port name (plat_thread_id), which thread_info takes; THREAD_BASIC_INFO has the user and
// system time in seconds and microseconds.
uint64_t plat_thread_cpu_ns(uint32_t tid) {
    thread_basic_info_data_t bi;
    mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT;
    if (!tid || thread_info((thread_act_t)tid, THREAD_BASIC_INFO, (thread_info_t)&bi, &n) != KERN_SUCCESS) return 0;
    return ((uint64_t)bi.user_time.seconds + (uint64_t)bi.system_time.seconds) * 1000000000u +
           ((uint64_t)bi.user_time.microseconds + (uint64_t)bi.system_time.microseconds) * 1000u;
}

// ---- thread interruption: Mach's thread_suspend and thread state in place of Windows' SuspendThread and
// Get/SetThreadContext. A port of a thread of this task carries the rights these need, so no signal handshake as on
// Linux: the caller stops the thread wherever it is, reads its pc and sp, may redirect it, and lets it go.
//
// A thread blocked in a system call is stopped too (Linux gives up after INTR_WAIT_NS there), with its pc at the
// trap in libsystem; the caller (kernel_preempt.c ap_try) redirects only a pc inside the game code, so such a thread
// goes on untouched.
//
// The way back from the code a thread was sent to is the caller's: Orbitals' stub jumps back through x18 (Darwin
// reserves it for the platform, so no compiled code holds it, and XNU keeps it across interrupts), DKB's saves the whole
// context and calls plat_intr_return below. Both only need plat_intr_resume's thread_set_state.

struct PlatIntr {
    mach_port_t thread;
    arm_thread_state64_t st;
};

PlatIntr *plat_intr_self(void) {
    PlatIntr *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->thread = pthread_mach_thread_np(pthread_self());
    if (t->thread == MACH_PORT_NULL) {
        free(t);
        return NULL;
    }
    return t;
}

void plat_intr_free(PlatIntr *t) { free(t); }

int plat_intr_stop(PlatIntr *t, uint64_t *rip, uint64_t *rsp) {
    // A thread suspending itself would never come back to resume
    if (!t || t->thread == pthread_mach_thread_np(pthread_self())) return 0;
    if (thread_suspend(t->thread) != KERN_SUCCESS) return 0;
    mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
    if (thread_get_state(t->thread, ARM_THREAD_STATE64, (thread_state_t)&t->st, &n) != KERN_SUCCESS) {
        thread_resume(t->thread);
        return 0;
    }
    *rip = (uint64_t)arm_thread_state64_get_pc(t->st);
    *rsp = (uint64_t)arm_thread_state64_get_sp(t->st);
    // A thread in an uninterruptible wait in the kernel (a page fault waiting for its page: from the compressor, the
    // disk, a busy page) reports the user pc of the faulting instruction, but a pc written now is lost: the fault's
    // return path goes back to the instruction. Seen in DKB (2026-11-29): every lost redirect had been sent to a thread
    // stopped at a store, and the one caught with the thread's state was sent in TH_STATE_UNINTERRUPTIBLE. Such a stop
    // is reported as inside an exception's dispatch, so a caller redirects it later.
    thread_basic_info_data_t bi;
    mach_msg_type_number_t bn = THREAD_BASIC_INFO_COUNT;
    if (thread_info(t->thread, THREAD_BASIC_INFO, (thread_info_t)&bi, &bn) == KERN_SUCCESS &&
        bi.run_state == TH_STATE_UNINTERRUPTIBLE)
        return PLAT_INTR_IN_EXCEPTION;
    return 1;
}

int plat_intr_resume(PlatIntr *t, uint64_t to) {
    if (!t) return 0;
    int ok = 1;
    if (to) {
        // pointer authentication is off for arm64 (not arm64e) processes: the plain address is the pc
        arm_thread_state64_set_pc_fptr(t->st, (void *)(uintptr_t)to);
        if (thread_set_state(t->thread, ARM_THREAD_STATE64, (thread_state_t)&t->st, ARM_THREAD_STATE64_COUNT) !=
            KERN_SUCCESS)
            ok = 0;
    }
    thread_resume(t->thread);
    return ok;
}

// plat_intr_return: the thread signals itself, and the handler writes the saved context over the one the signal
// interrupted, so sigreturn loads every register as it was when the thread was stopped. The signal is delivered before
// pthread_kill returns, on the thread's own stack below the saved context, which stays intact until the handler copied
// it. SIGUSR2 is not used otherwise.
#define INTR_RETURN_SIG SIGUSR2
static __thread const PlatIntrCtx *intr_ret;

static void intr_return_handler(int sig, siginfo_t *si, void *uc) {
    (void)sig, (void)si;
    const PlatIntrCtx *c = intr_ret;
    if (!c) return;
    intr_ret = NULL;
    ucontext_t *u = uc;
    for (int i = 0; i < 29; i++) u->uc_mcontext->__ss.__x[i] = c->x[i];
    arm_thread_state64_set_fp(u->uc_mcontext->__ss, c->x[29]);
    arm_thread_state64_set_lr_fptr(u->uc_mcontext->__ss, (void *)(uintptr_t)c->x[30]);
    arm_thread_state64_set_sp(u->uc_mcontext->__ss, c->sp);
    arm_thread_state64_set_pc_fptr(u->uc_mcontext->__ss, (void *)(uintptr_t)c->pc);
    u->uc_mcontext->__ss.__cpsr = (u->uc_mcontext->__ss.__cpsr & 0x0fffffffu) | ((uint32_t)c->nzcv & 0xf0000000u);
    memcpy(u->uc_mcontext->__ns.__v, c->q, sizeof u->uc_mcontext->__ns.__v);
    u->uc_mcontext->__ns.__fpsr = (uint32_t)c->fpsr;
    u->uc_mcontext->__ns.__fpcr = (uint32_t)c->fpcr;
}

static void intr_return_install(void) {
    struct sigaction sa = {.sa_sigaction = intr_return_handler, .sa_flags = SA_SIGINFO};
    sigemptyset(&sa.sa_mask);
    sigaction(INTR_RETURN_SIG, &sa, NULL);
}

void plat_intr_return(const PlatIntrCtx *c) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, intr_return_install);
    sigset_t s;
    sigemptyset(&s);
    sigaddset(&s, INTR_RETURN_SIG);
    pthread_sigmask(SIG_UNBLOCK, &s, NULL);
    intr_ret = c;
    pthread_kill(pthread_self(), INTR_RETURN_SIG);
    abort();   // not reached: the handler sent the thread back to c->pc
}

// ---- fibers: a stack switch of our own, as in linux.c. plat_fiber_swap saves x19-x29, x30 (the return address),
// d8-d15, FPCR and FPSR on the current stack, stores the stack pointer in *save and loads the other one. A new fiber's
// stack is laid out as plat_fiber_swap leaves one, returning into plat_fiber_entry, which calls fn(arg) (x19, x20).
// Frame (FIBER_FRAME_WORDS words): 0 x19 x20, 16 x21 x22, 32 x23 x24, 48 x25 x26, 64 x27 x28, 80 x29 x30,
// 96 d8-d15, 160 FPCR, 168 FPSR. Mach-O symbols carry a leading underscore and the assembler has no .type/.size.
struct PlatFiber {
    void *sp;
    void *stack;   // mapped stack (NULL for a thread's own context)
    size_t size;
};

void plat_fiber_swap(void **save, void *load);
void plat_fiber_entry(void);
#define FIBER_FRAME_WORDS 22
__asm__(".text\n"
        ".globl _plat_fiber_swap\n"
        ".p2align 4\n"
        "_plat_fiber_swap:\n"
        "    .cfi_startproc\n"
        "    sub sp, sp, #176\n"
        "    stp x19, x20, [sp, #0]\n"
        "    stp x21, x22, [sp, #16]\n"
        "    stp x23, x24, [sp, #32]\n"
        "    stp x25, x26, [sp, #48]\n"
        "    stp x27, x28, [sp, #64]\n"
        "    stp x29, x30, [sp, #80]\n"
        "    stp d8, d9, [sp, #96]\n"
        "    stp d10, d11, [sp, #112]\n"
        "    stp d12, d13, [sp, #128]\n"
        "    stp d14, d15, [sp, #144]\n"
        "    mrs x9, fpcr\n"
        "    mrs x10, fpsr\n"
        "    stp x9, x10, [sp, #160]\n"
        "    mov x9, sp\n"
        "    str x9, [x0]\n"
        "    mov sp, x1\n"
        "    ldp x9, x10, [sp, #160]\n"
        "    msr fpcr, x9\n"
        "    msr fpsr, x10\n"
        "    ldp x19, x20, [sp, #0]\n"
        "    ldp x21, x22, [sp, #16]\n"
        "    ldp x23, x24, [sp, #32]\n"
        "    ldp x25, x26, [sp, #48]\n"
        "    ldp x27, x28, [sp, #64]\n"
        "    ldp x29, x30, [sp, #80]\n"
        "    ldp d8, d9, [sp, #96]\n"
        "    ldp d10, d11, [sp, #112]\n"
        "    ldp d12, d13, [sp, #128]\n"
        "    ldp d14, d15, [sp, #144]\n"
        "    add sp, sp, #176\n"
        "    ret\n"
        "    .cfi_endproc\n"
        ".globl _plat_fiber_entry\n"
        ".p2align 4\n"
        "_plat_fiber_entry:\n"
        "    mov x0, x20\n"
        "    blr x19\n"
        "    brk #0\n");

static __thread PlatFiber *fiber_cur;
static __thread PlatFiber fiber_own;

PlatFiber *plat_fiber_self(void) {
    fiber_own = (PlatFiber){0};
    fiber_cur = &fiber_own;
    return &fiber_own;
}

void plat_fiber_unself(void) { fiber_cur = NULL; }

PlatFiber *plat_fiber_new(size_t stack, void (*fn)(void *arg), void *arg) {
    PlatFiber *f = calloc(1, sizeof *f);
    if (!f) return NULL;
    stack = (stack + HOST_PAGE - 1) & ~(size_t)(HOST_PAGE - 1);
    if (stack < 2 * HOST_PAGE) stack = 2 * HOST_PAGE;   // the guard page and at least one usable page
    // Mapped lazily; the lowest host page stays inaccessible, so an overflow faults instead of corrupting.
    void *m = mmap(NULL, stack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        free(f);
        return NULL;
    }
    mprotect(m, HOST_PAGE, PROT_NONE);
    f->stack = m, f->size = stack;
    uint64_t *top = (uint64_t *)(((uintptr_t)m + stack) & ~(uintptr_t)15);
    uint64_t *sp = top - FIBER_FRAME_WORDS;   // plat_fiber_swap's frame, all zero (FPCR, FPSR: the defaults) but these
    memset(sp, 0, FIBER_FRAME_WORDS * sizeof *sp);
    sp[0] = (uint64_t)(uintptr_t)fn;                  // x19
    sp[1] = (uint64_t)(uintptr_t)arg;                 // x20
    sp[11] = (uint64_t)(uintptr_t)plat_fiber_entry;   // x30
    f->sp = sp;
    return f;
}

void plat_fiber_switch(PlatFiber *to) {
    PlatFiber *from = fiber_cur;
    fiber_cur = to;   // on this thread; the switch back into from sets it on whichever thread that is
    plat_fiber_swap(&from->sp, to->sp);
}

void plat_fiber_free(PlatFiber *f) {
    if (!f) return;
    if (f->stack) munmap(f->stack, f->size);
    free(f);
}

int plat_thread_spawn(PlatThreadFn fn, void *arg, const char *name, size_t stack) {
    PlatThread *t = plat_thread_new_ex(fn, arg, name, stack);
    if (t) plat_thread_detach(t);
    return t != NULL;
}

void plat_thread_join(PlatThread *t) {
    pthread_join(t->t, NULL);
    if (t->qos) pthread_override_qos_class_end_np(t->qos);
    free(t);
}

int plat_thread_join_ns(PlatThread *t, uint64_t ns) {
    uint64_t now0 = plat_now_ns();
    uint64_t end = ns > UINT64_MAX - now0 ? UINT64_MAX : now0 + ns;
    plat_mutex_lock(&t->done_m);
    while (!t->done) {
        uint64_t now = plat_now_ns();
        if (now >= end) break;
        plat_cond_wait_ns(&t->done_c, &t->done_m, end - now);
    }
    int done = t->done;
    plat_mutex_unlock(&t->done_m);
    if (!done) return 0;
    plat_thread_join(t);   // fn returned: the thread is past its last use of t and ends at once
    return 1;
}

void plat_thread_detach(PlatThread *t) {
    if (!t) return;
    pthread_detach(t->t);
    if (__atomic_sub_fetch(&t->refs, 1, __ATOMIC_ACQ_REL) == 0) {
        if (t->qos) pthread_override_qos_class_end_np(t->qos);
        free(t);
    }
}

// QoS classes stand in for Windows' seven levels. A thread with no class of its own inherits the class of the thread
// that created it; every class here is one the runtime set, so the mapping back is unambiguous.
static qos_class_t qos_of(int prio) {
    return prio <= PLAT_PRIO_IDLE ? QOS_CLASS_BACKGROUND
         : prio <= PLAT_PRIO_BELOW_NORMAL ? QOS_CLASS_UTILITY
         : prio == PLAT_PRIO_NORMAL ? QOS_CLASS_DEFAULT
         : prio <= PLAT_PRIO_HIGHEST ? QOS_CLASS_USER_INITIATED
         : QOS_CLASS_USER_INTERACTIVE;
}

void plat_thread_priority(int prio) { pthread_set_qos_class_self_np(qos_of(prio), 0); }

// Another thread's class is changed through a QoS override, the form macOS offers for a running thread. An override
// only raises a thread above its own class: a lower level ends the previous override and leaves the thread at its own
// class, which is as low as another thread can put it.
void plat_thread_set_priority(PlatThread *t, int prio) {
    if (!t) return;
    if (t->qos) pthread_override_qos_class_end_np(t->qos);
    t->qos = NULL;
    qos_class_t own = QOS_CLASS_UNSPECIFIED;
    int rel = 0;
    if (pthread_get_qos_class_np(t->t, &own, &rel)) own = QOS_CLASS_UNSPECIFIED;
    qos_class_t want = qos_of(prio);
    if (want > own) t->qos = pthread_override_qos_class_start_np(t->t, want, 0);
}

int plat_thread_priority_get(void) {
    qos_class_t q = QOS_CLASS_DEFAULT;
    int rel = 0;
    pthread_get_qos_class_np(pthread_self(), &q, &rel);
    switch (q) {
    case QOS_CLASS_BACKGROUND: return PLAT_PRIO_IDLE;
    case QOS_CLASS_UTILITY: return PLAT_PRIO_BELOW_NORMAL;
    case QOS_CLASS_USER_INITIATED: return PLAT_PRIO_ABOVE_NORMAL;
    case QOS_CLASS_USER_INTERACTIVE: return PLAT_PRIO_TIME_CRITICAL;
    default: return PLAT_PRIO_NORMAL;
    }
}

void plat_yield(void) { sched_yield(); }
