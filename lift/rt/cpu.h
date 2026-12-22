// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from LAS Recomp runtime/cpu.h @ da35b83 (MIT, Copyright (c) 2026 Peiikai), through TotK Recomp; merged from
// DKB Recomp runtime/cpu.h @ 465a0f1 and Orbitals runtime/cpu/cpu.h @ c7036a4.
// Guest CPU state and helpers used by recompiled code: the guest model the lifted C compiles against.
//
// Build-time choices (README.md, "Guest model"), defined by the runtime's build for the lifted code and its own:
//   RT_EXCL_CAS        exclusive monitor by compare-and-swap alone (Orbitals); default: versioned granules (DKB)
//   RT_ARM_FPCR_GUEST  on an AArch64 host, the host FPCR is the guest's (DKB); default: the host FPCR mirrors only
//                      FPCR.FZ and the slow paths switch RMode around one operation (Orbitals). DKB's way skips the
//                      directed-rounding slow paths, and tests/diff/simd.py finds FRSQRTS wrong with it (README.md)
//   RT_GLOBALS_HIDDEN  g_fnprof and rt_patch_on have hidden visibility (Orbitals: defined beside the lifted code in a
//                      library of its own)
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct __attribute__((aligned(16))) Cpu {
    uint64_t x[32];          // x0-x30 (x[31] unused; sp is separate)
    uint64_t sp;             // 256
    uint64_t pc;             // 264: target for indirect dispatch
    uint64_t nzcv;           // 272: flags in bits 31..28
    uint64_t tpidr;          // 280
    uint64_t tpidrro;        // 288
    uint64_t excl_addr;      // 296
    uint64_t excl_val;       // 304
    void *thread;            // 312: runtime thread object
    uint64_t fpcr;           // 320: guest FPCR/FPSR (portable FP/SIMD lowering only; the asm path uses the host's)
    uint64_t fpsr;           // 328
    uint64_t excl_val_hi;    // 336: upper half of a 128-bit exclusive pair (LDXP/LDAXP of two X registers)
    uint64_t excl_ver;       // 344: version of the reservation granule at the load exclusive (cpu_excl_ver)
    void *sj;                // 352: the newest live setjmp owner of this guest thread (options.setjmp = owner)
    uint32_t poll;           // 360: options.loop_poll: nonzero asks the thread to call rt_poll at its next back-edge
    uint8_t _pad[512 - 364];
    __uint128_t v[32];       // 512
} Cpu;

_Static_assert(offsetof(Cpu, sp) == 256, "sp");
_Static_assert(offsetof(Cpu, pc) == 264, "pc");
_Static_assert(offsetof(Cpu, nzcv) == 272, "nzcv");
_Static_assert(offsetof(Cpu, fpcr) == 320, "fpcr");
_Static_assert(offsetof(Cpu, fpsr) == 328, "fpsr");
_Static_assert(offsetof(Cpu, poll) == 360, "poll");
_Static_assert(offsetof(Cpu, v) == 512, "v");

typedef void (*GuestFn)(Cpu *);

// ---- runtime services (runtime/*.c)
void rt_dispatch(Cpu *c);                 // call function at c->pc
void rt_spin_gate(Cpu *c, uint64_t head);  // a pass of a spin wait loop (kernel.c, recomp/patches.py `spin`)
void rt_svc(Cpu *c, uint32_t imm, uint64_t pc);
void rt_brk(Cpu *c, uint32_t imm, uint64_t pc) __attribute__((noreturn));
void rt_udf(Cpu *c, uint64_t pc) __attribute__((noreturn));
uint64_t rt_ticks(void);
uint32_t rt_tick_hz(void);   // the guest counter rate: 19.2 MHz (Switch), 31.25 MHz (Switch 2)
uint64_t rt_ticks_to_ns(uint64_t ticks);
uint64_t rt_ns_to_ticks(uint64_t ns);
// options.setjmp = 'owner': a setjmp caller's body runs under a host setjmp point of the runtime (Orbitals sjlj.c).
void rt_sj_owner(Cpu *c, GuestFn body, uint64_t lo, uint64_t hi);
// options.loop_poll: every polled loop back-edge (cradlelift/gen.py) tests RT_POLL_PENDING(c) and, when it is nonzero,
// stores the guest registers the function keeps in locals into *c and calls rt_poll(c), then reloads them. Another
// thread asks with __atomic_store_n(&c->poll, 1, __ATOMIC_RELEASE) (or anything nonzero); rt_poll is the runtime's and
// clears c->poll itself (it knows why it was asked: a GC stop reads the registers in *c, preemption hands the core on).
// NZCV may be in the function's locals then, not in c->nzcv. A runtime may define RT_POLL_PENDING to read its own
// per-thread flag instead (Grapnel's c->poll is the same idea, nx2/poll.py).
void rt_poll(Cpu *c);
#ifndef RT_POLL_PENDING
#define RT_POLL_PENDING(c) __atomic_load_n(&(c)->poll, __ATOMIC_RELAXED)
#endif

#if defined(__aarch64__) && defined(RT_ARM_FPCR_GUEST)
static inline uint64_t rt_get_fpcr(void) { uint64_t v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v; }
static inline uint64_t rt_get_fpsr(void) { uint64_t v; __asm__ volatile("mrs %0, fpsr" : "=r"(v)); return v; }
static inline void rt_set_fpcr(uint64_t v) { __asm__ volatile("msr fpcr, %0" :: "r"(v)); }
static inline void rt_set_fpsr(uint64_t v) { __asm__ volatile("msr fpsr, %0" :: "r"(v)); }
// Code lifted with --simd=c keeps the guest FPCR in c->fpcr and never writes the hardware register itself, so the host
// FPCR of a thread running guest code is made equal to it here (FZ, DN, AHP and RMode are the bits the guest can set).
// The FP helpers of runtime/simd.h then flush denormals, propagate NaNs and round as the instruction does, with no
// switching around one operation. Called wherever FPCR or the host FP context changes: MSR FPCR (cradlelift/lifter.py),
// thread and fiber entry, host code calling guest code, fiber resume (the same places as on x86-64).
static inline void rt_fpcr_sync(const Cpu *c) {
    uint64_t want = c->fpcr & 0x7c00000ull;
    if (rt_get_fpcr() != want) rt_set_fpcr(want);
}
#else
// Host FP state is not the guest's here: code lifted with --simd=c keeps FPCR/FPSR in Cpu (c->fpcr, zeroed
// with the Cpu), so the host-side reset in thread start-up has nothing to do.
static inline uint64_t rt_get_fpcr(void) { return 0; }
static inline uint64_t rt_get_fpsr(void) { return 0; }
static inline void rt_set_fpcr(uint64_t v) { (void)v; }
static inline void rt_set_fpsr(uint64_t v) { (void)v; }
#if defined(__aarch64__)
// Default (Orbitals): the host FPCR of a thread running guest code mirrors c->fpcr's FZ (bit 24 on both; the
// host's FZ flushes inputs and results as the guest's does) with RMode = nearest; the slow paths of rt/simd.h switch
// RMode around one operation, as on x86. Set wherever FPCR or the host FP context changes (see the x86 note below).
static inline void rt_fpcr_sync(const Cpu *c) {
    uint64_t cur, want;
    __asm__ volatile("mrs %0, fpcr" : "=r"(cur));
    want = (cur & ~((1ull << 24) | (3ull << 22))) | (c->fpcr & (1ull << 24));
    if (cur != want) __asm__ volatile("msr fpcr, %0" ::"r"(want));
}
#else
// The MXCSR of a host thread running guest code mirrors c->fpcr: FTZ|DAZ = FPCR.FZ, RC = nearest (FPCR.RMode takes
// the slow paths of runtime/simd.h, which switch RC around one operation). The FP helpers rely on it without checking,
// so it is set wherever FPCR or the host FP context changes: MSR FPCR (cradlelift/lifter.py), rt_call (thread and fiber
// entry, host code calling guest code), fiber resume (runtime/kernel.c fiber_resumed; fibers keep their own MXCSR).
static inline void rt_fpcr_sync(const Cpu *c) {
    unsigned cur = __builtin_ia32_stmxcsr();
    unsigned want = (cur & ~0xE040u) | (c->fpcr & (1u << 24) ? 0x8040u : 0);   // FTZ 0x8000, DAZ 0x40, RC 0x6000
    if (cur != want) __builtin_ia32_ldmxcsr(want);
}
#endif
#endif

#ifdef RT_DIRTY_MARKS
#include "platform.h"
enum { rt_dirty_value = 1 };
#if !defined(RT_MIRROR_NO_PRESTORE) && (!defined(RT_MEM_BASE) || RT_MEM_BASE == 0)
#define RT_MIRROR_PAGE(a) (((uint64_t)(a) >> 12) & ((PLAT_WIN_DEFAULT_SPAN >> 12) - 1))
#if defined(__x86_64__) && defined(__clang__) && defined(PLAT_WIN_SPAN_CONST) && PLAT_WIN_SPAN_CONST == PLAT_WIN_DEFAULT_SPAN && !defined(RT_MARK)
#define RT_MIRROR_PRECISE_X86 1
#if PLAT_MIRROR_LOCAL_FENCE
#define RT_MIRROR_ASM_FENCE "mfence;"
#else
#define RT_MIRROR_ASM_FENCE ""
#endif
typedef const uint8_t rt_dirty_bitmap_operand[PLAT_WIN_DEFAULT_SPAN >> 15];
typedef const uint8_t rt_mirror_bitmap_operand[(PLAT_WIN_DEFAULT_SPAN >> 15) + 1];
// One word covers both bits even when adjacent pages straddle a bitmap byte.
// The runtime rejects unrelated bits before taking a reservation.
#define RT_MIRROR_WORD(first) ((first) >> 3)
static const uint8_t *const rt_store_map = NULL;
// The byte range is only a compiler operand. The precheck must stay before the data store.
#define RT_MIRROR_PRE(m, f, l, a, n, hit) \
    __asm__ goto("test %[map], %[map]; jz 1f; cmpw $0, (%[map],%[word]); jnz %l4; 1:" \
                 :: [map] "r"(m), [word] "r"(RT_MIRROR_WORD(f)), \
                    "m"(*(const uint8_t (*)[n])(uintptr_t)(a)), "m"(*(rt_mirror_bitmap_operand *)(m)) \
                 : "cc" : hit)
#define RT_MIRROR_SKIP_RECHECK(m, t) do { if (t) (m) = NULL; } while (0)
#define RT_MIRROR_POST(m, f, l, t, hit) do { if (t) goto hit; } while (0)
#else
static inline __attribute__((always_inline)) int rt_mirror_written(const uint8_t *map, uint64_t first, uint64_t last) {
    return plat_mirror_test_page(map, first) || (first != last && plat_mirror_test_page(map, last));
}
#define RT_MIRROR_PRE(m, f, l, a, n, hit) do { \
    if (__builtin_expect((m) && rt_mirror_written(m, f, l), 0)) goto hit; \
} while (0)
#define RT_MIRROR_SKIP_RECHECK(m, t) ((void)0)
#define RT_MIRROR_POST(m, f, l, t, hit) do { \
    if (t) goto hit; \
    if (m) { \
        plat_mirror_store_barrier(); \
        if (__builtin_expect(rt_mirror_written(m, f, l), 0)) goto hit; \
    } \
} while (0)
#endif
#define RT_PRESTORE(a, n, ...) do { \
    __label__ rt_pre, rt_body, rt_post, rt_done; \
    const uint64_t rt_store_addr = (uint64_t)(a); \
    const uint8_t *rt_store_map = __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE); \
    const int rt_store_mirror __attribute__((unused)) = rt_store_map != NULL; \
    enum { rt_dirty_value = PLAT_MIRROR_FAST_MARK }; \
    unsigned rt_store_bytes __attribute__((unused)) = (n); \
    const uint64_t rt_first = RT_MIRROR_PAGE(rt_store_addr), rt_last = RT_MIRROR_PAGE(rt_store_addr + (n) - 1); \
    int rt_store_token = 0; \
    RT_MIRROR_PRE(rt_store_map, rt_first, rt_last, rt_store_addr, n, rt_pre); \
    goto rt_body; \
    rt_pre: rt_store_token = plat_mirror_begin(rt_store_addr, n); \
    RT_MIRROR_SKIP_RECHECK(rt_store_map, rt_store_token); \
    rt_body: __VA_ARGS__; \
    RT_MIRROR_POST(rt_store_map, rt_first, rt_last, rt_store_token, rt_post); \
    goto rt_done; \
    rt_post: plat_mirror_complete(rt_store_token, rt_store_addr, rt_store_bytes); \
    rt_done:; \
} while (0)
#else
#define RT_PRESTORE(a, n, ...) do { \
    const int rt_store_mirror __attribute__((unused)) = 0; \
    unsigned rt_store_bytes __attribute__((unused)) = (n); \
    __VA_ARGS__; \
} while (0)
#endif
#endif

// ---- memory: host address = guest address + RT_MEM_BASE
// RT_MEM_BASE (options.mem_base, written by the generator into layout.h and each chunk) is 0 in the games' own builds:
// guest addresses are host addresses. The Eden-hosted build (shared-platform-plan.md 3.5) sets it to the emulator's
// fast-memory arena, a constant, so it folds into each access's displacement. Code addresses (dispatch, return
// addresses, ADR) stay guest addresses; only data accesses add it.
#ifndef RT_MEM_BASE
#define RT_MEM_BASE 0
#endif
#define RT_HOST(a) ((uintptr_t)((uint64_t)(a) + (uint64_t)(RT_MEM_BASE)))
typedef uint16_t __attribute__((aligned(1), may_alias)) u16u;
typedef uint32_t __attribute__((aligned(1), may_alias)) u32u;
typedef uint64_t __attribute__((aligned(1), may_alias)) u64u;
typedef uint8_t __attribute__((may_alias)) u8a;

// Function-entry profiler (the runtime's fnprof): one predictable branch per call when off. With RT_GLOBALS_HIDDEN,
// g_fnprof and rt_patch_on (cradlelift/gen.py) are defined beside the generated code (Orbitals' build modules.c):
// hidden, so the game code library reads them directly rather than through an import.
#ifdef RT_GLOBALS_HIDDEN
extern volatile int g_fnprof __attribute__((visibility("hidden")));
extern uint8_t rt_patch_on[] __attribute__((visibility("hidden")));
#else
extern volatile int g_fnprof;
#endif
void fnprof_hit(uint64_t addr, uint64_t lr, uint64_t x0);
#define FN_ENTER(a) do { if (__builtin_expect(g_fnprof, 0)) fnprof_hit(a, c->x[30], c->x[0]); } while (0)

// options.dirty_marks: RT_MARK(a, n) after a guest store of n bytes (1 to 4096) at guest address a marks its pages in
// CradleKit's dirty table (include/platform.h plat_win_mark: the first and the last byte's page, release stores).
// RT_DIRTY_MARKS is defined by the generated chunks that use it; a runtime may define RT_MARK itself instead.
#if defined(RT_DIRTY_MARKS) && !defined(RT_MARK)
#include "platform.h"
#ifdef RT_MIRROR_PRECISE_X86
#ifdef RT_GPU_MARK_BITMAP
#define RT_DIRTY_BITMAP_LOCAL const uint8_t *rt_mark_mapped = plat_gpu_mark_bitmap;
#define RT_DIRTY_GATE "test %[mapped], %[mapped]; jz 1f; btl %k[first], (%[mapped]); jnc 2f; 1:"
#define RT_DIRTY_GATE_INPUTS , [mapped] "r"(rt_mark_mapped), "m"(*(rt_dirty_bitmap_operand *)rt_mark_mapped)
#else
#define RT_DIRTY_BITMAP_LOCAL
#define RT_DIRTY_GATE ""
#define RT_DIRTY_GATE_INPUTS
#endif
#define RT_DIRTY_MARK "movb %b[value], %[dirty_first]; movb %b[value], %[dirty_last];"
#define RT_DIRTY_OUTPUTS [dirty_first] "+m"(plat_win_dirty_table[rt_mark_first]), \
                         [dirty_last] "+m"(plat_win_dirty_table[rt_mark_last])
#define RT_DIRTY_INPUTS(n) [value] "iq"(rt_dirty_value), [first] "r"(rt_mark_first), \
    "m"(*(const uint8_t (*)[__builtin_constant_p(n) ? (n) : 4096])(uintptr_t)rt_mark_addr)
// x86 release stores need no fence here with a process-wide publisher barrier.
// The data operand pins this store before its marks. Only the dirty bytes are outputs.
// Mark and probe are one asm, so the compiler cannot move the probe before the marks.
#define RT_MARK(a, n) do { \
    __label__ rt_mark_late, rt_mark_done; \
    const uint64_t rt_mark_addr = (uint64_t)(a); \
    const unsigned rt_mark_size = (n); \
    const uint64_t rt_mark_first = RT_MIRROR_PAGE(rt_mark_addr); \
    const uint64_t rt_mark_last = RT_MIRROR_PAGE(rt_mark_addr + rt_mark_size - 1); \
    RT_DIRTY_BITMAP_LOCAL \
    if (rt_dirty_value == 1) { \
        __asm__ volatile(RT_DIRTY_GATE RT_DIRTY_MARK "2:" \
            : RT_DIRTY_OUTPUTS : RT_DIRTY_INPUTS(n) RT_DIRTY_GATE_INPUTS : "cc"); \
    } else { \
        __asm__ goto(RT_DIRTY_GATE RT_DIRTY_MARK "2: test %[mirror], %[mirror]; jz 3f;" \
                     RT_MIRROR_ASM_FENCE \
                     "cmpw $0, (%[mirror],%[word]); jnz %l[rt_mark_late]; 3:" \
            : RT_DIRTY_OUTPUTS : RT_DIRTY_INPUTS(n) RT_DIRTY_GATE_INPUTS, \
              [word] "r"(RT_MIRROR_WORD(rt_mark_first)), \
              [mirror] "r"(rt_store_map), "m"(*(rt_mirror_bitmap_operand *)rt_store_map) \
            : "cc" : rt_mark_late); \
    } \
    goto rt_mark_done; \
    rt_mark_late: plat_mirror_late(rt_mark_addr, rt_mark_size); \
    rt_mark_done:; \
} while (0)
#elif defined(RT_GPU_MARK_BITMAP)
#if defined(__x86_64__) && defined(__clang__) && defined(PLAT_WIN_SPAN_CONST) && \
    (PLAT_WIN_SPAN_CONST == PLAT_WIN_DEFAULT_SPAN || (defined(__PROSPERO__) && PLAT_WIN_SPAN_CONST < PLAT_WIN_DEFAULT_SPAN))
static inline __attribute__((always_inline)) void rt_mark_gpu_x86(uint64_t addr, unsigned size, uint8_t value) {
    const uint64_t mask = (PLAT_WIN_SPAN_CONST >> 12) - 1;
    const uint64_t first = (addr >> 12) & mask, last = ((addr + size - 1) >> 12) & mask;
    const uint8_t *map = plat_gpu_mark_bitmap;
    // Match plat_gpu_mark_value, including the mark of the last page when the store crosses a boundary.
    __asm__ volatile("test %[map], %[map]; jz 1f; btl %k[first], (%[map]); jnc 2f;"
                     "1: movb %b[value], (%[dirty],%[first]); movb %b[value], (%[dirty],%[last]); 2:"
        :: [map] "r"(map), [first] "r"(first), [last] "r"(last), [dirty] "r"(plat_win_dirty_table), [value] "iq"(value)
        : "cc", "memory");
}
#define RT_MARK(a, n) rt_mark_gpu_x86((uint64_t)(a), (unsigned)(n), rt_dirty_value)
#else
#define RT_MARK(a, n) plat_gpu_mark_value((uint64_t)(a), (uint64_t)(n), rt_dirty_value)
#endif
#else
#define RT_MARK(a, n) plat_win_mark_value((uint64_t)(a), (uint64_t)(n), rt_dirty_value)
#endif
#endif

// Generated for unobserved functions. Leave the store itself in place, including atomic and coalesced stores.
// An unsuccessful conditional store can skip the mark but must still release any reservation.
#if defined(RT_MIRROR_PRECISE_X86) && defined(PLAT_MIRROR_LIFT_OUTLINE)
#ifdef RT_GPU_MARK_BITMAP
#define RT_OUTLINED_MARK_FILTER 1
#else
#define RT_OUTLINED_MARK_FILTER 0
#endif
// With no journal, a regular dirty mark safely requests a whole-page copy. Keep the page
// arithmetic in the asm so each unobserved store needs fewer compiler operands.
// The memory clobber keeps the data store before these x86 release marks.
static inline __attribute__((always_inline)) void rt_outline_plain_mark(uint64_t addr, unsigned size) {
    uint64_t first, last;
    RT_DIRTY_BITMAP_LOCAL
    __asm__ volatile(
        "movq %[addr], %[first]; shrq $12, %[first]; andl $%c[mask], %k[first];"
        RT_DIRTY_GATE
        "movq %[addr], %[last]; addq %[tail], %[last];"
        "shrq $12, %[last]; andl $%c[mask], %k[last];"
        "movb $1, (%[dirty],%[first]); movb $1, (%[dirty],%[last]); 2:"
        : [first] "=&r"(first), [last] "=&r"(last)
        : [addr] "r"(addr), [tail] "ri"((uint64_t)size - 1), [mask] "i"((PLAT_WIN_DEFAULT_SPAN >> 12) - 1),
          [dirty] "r"(plat_win_dirty_table)
#ifdef RT_GPU_MARK_BITMAP
          , [mapped] "r"(rt_mark_mapped)
#endif
        : "cc", "memory");
}
#ifdef RT_MIRROR_COVERAGE
#include "outline_count.h"
#define RT_OUTLINE_SITE(guest) const uint64_t rt_outline_guest = (guest);
#define RT_OUTLINE_BEGIN(a, n, map) plat_mirror_lift_begin_counted_preserve_all(rt_outline_guest, a, n, map)
#define RT_OUTLINE_MARK(a, n, map, token) \
    plat_mirror_lift_mark_counted_preserve_all(rt_outline_guest, a, n, map, token, RT_OUTLINED_MARK_FILTER)
#define RT_PRESTORE_OUTLINED(a, n, ...) _Static_assert(0, "MIRROR coverage needs a lift with guest store IDs")
#else
#define RT_OUTLINE_SITE(guest)
#define RT_OUTLINE_BEGIN(a, n, map) plat_mirror_lift_begin_preserve_all(a, n, map)
#define RT_OUTLINE_MARK(a, n, map, token) \
    plat_mirror_lift_mark_preserve_all(a, n, map, token, RT_OUTLINED_MARK_FILTER)
#define RT_PRESTORE_OUTLINED(a, n, ...) RT_PRESTORE_OUTLINED_AT(0, a, n, __VA_ARGS__)
#endif
#define RT_PRESTORE_OUTLINED_AT(guest, a, n, ...) do { \
    RT_OUTLINE_SITE(guest) \
    const uint64_t rt_store_addr = (uint64_t)(a); \
    const uint8_t *rt_outline_map = __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE); \
    const int rt_store_mirror __attribute__((unused)) = rt_outline_map != NULL; \
    unsigned rt_store_bytes = (n); \
    int rt_outline_token = rt_outline_map ? RT_OUTLINE_BEGIN(rt_store_addr, n, rt_outline_map) : 0; \
    __VA_ARGS__; \
    if (rt_outline_token) plat_mirror_complete(rt_outline_token, rt_store_addr, rt_store_bytes); \
} while (0)
#define RT_MARK_OUTLINED(a, n) do { \
    if (rt_outline_map) { \
        RT_OUTLINE_MARK((uint64_t)(a), (n), rt_outline_map, rt_outline_token); \
    } else { \
        rt_outline_plain_mark((a), (n)); \
    } \
    rt_outline_token = 0; \
} while (0)
#else
#define RT_PRESTORE_OUTLINED_AT(guest, a, n, ...) RT_PRESTORE(a, n, __VA_ARGS__)
#define RT_PRESTORE_OUTLINED RT_PRESTORE
#define RT_MARK_OUTLINED RT_MARK
#endif

#define LD8(a)  (*(const u8a *)RT_HOST(a))
#define LD16(a) (*(const u16u *)RT_HOST(a))
#define LD32(a) (*(const u32u *)RT_HOST(a))
#define LD64(a) (*(const u64u *)RT_HOST(a))
#define ST8(a, v)  (*(u8a *)RT_HOST(a) = (uint8_t)(v))
#define ST16(a, v) (*(u16u *)RT_HOST(a) = (uint16_t)(v))
#define ST32(a, v) (*(u32u *)RT_HOST(a) = (uint32_t)(v))
#define ST64(a, v) (*(u64u *)RT_HOST(a) = (uint64_t)(v))

// ---- exclusive monitor
// LDAR and LDAXR (lda*, ldx*) are seq_cst loads: ARM keeps an earlier STLR before them (RCsc), while clang compiles an
// acquire load to LDAPR (RCpc) where the CPU has it, which may pass an earlier STLR. On x86-64 both are a plain mov.
// A load exclusive remembers the address, the value and the version of the address's 16-byte reservation granule
// (cpu_excl_ver). A store exclusive succeeds only if no store exclusive to that granule succeeded since, on any thread
// (the version is unchanged), and the memory still holds the remembered value (compare-and-swap). The version makes
// another thread's change and change back (ABA) fail the store, as on the console; the value check still covers plain
// stores, LSE atomics, CAS and host code, which do not move the version, so a change and change back made by those
// alone is not seen.
// While a store exclusive writes, its granule's version is odd; a load exclusive that reads an odd version, or a store
// exclusive that finds one, fails, which the architecture allows (a store exclusive may fail spuriously). The store
// runs out of line (excl_store*, defined once by CPU_EXCL_DEFINE in rt/excl.c), so it is never inside lifted code
// while the version is odd: asynchronous preemption only redirects a thread whose host rip is in lifted code
// (kernel.c ap_try), and a thread stopped with its granule odd would make every other thread's store exclusive to that
// granule fail until it ran again. Granules share slots by hash; a collision only adds spurious failures.
#ifndef RT_EXCL_CAS
#define EXCL_SLOTS 4096   // power of two: excl_slot takes the top 12 bits of the hash
extern uint64_t cpu_excl_ver[EXCL_SLOTS];
static inline uint64_t *excl_slot(uint64_t a) {
    return &cpu_excl_ver[((a >> 4) * 0x9e3779b97f4a7c15ull) >> 52];
}
static inline uint64_t excl_load_ver(uint64_t a) {   // before the value, so a store between the two fails the reservation
    return __atomic_load_n(excl_slot(a), __ATOMIC_ACQUIRE);
}
// Takes the granule (version ver -> ver + 1) if its version is still ver. 0: another store exclusive came first.
static inline int excl_take(uint64_t *slot, uint64_t ver) {
    return !(ver & 1) && __atomic_compare_exchange_n(slot, &ver, ver + 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
}
// Gives it back: a new version when the store was made, the old one when memory had changed and nothing was stored.
static inline void excl_give(uint64_t *slot, uint64_t ver, int stored) {
    __atomic_store_n(slot, stored ? ver + 2 : ver, __ATOMIC_RELEASE);
}
#ifdef CPU_EXCL_DEFINE
uint64_t cpu_excl_ver[EXCL_SLOTS] __attribute__((aligned(64)));
#define EXCL_STORE(N, T)                                                                   \
    __attribute__((noinline)) uint32_t excl_store##N(uint64_t a, uint64_t ver, uint64_t old, uint64_t v) { \
        uint64_t *slot = excl_slot(a);                                                     \
        if (!excl_take(slot, ver)) return 1;                                               \
        T expected = (T)old;                                                               \
        int stored = __atomic_compare_exchange_n((T *)RT_HOST(a), &expected, (T)v, 0,    \
                                                 __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);      \
        excl_give(slot, ver, stored);                                                      \
        return !stored;                                                                    \
    }
#else
#define EXCL_STORE(N, T) uint32_t excl_store##N(uint64_t a, uint64_t ver, uint64_t old, uint64_t v);
#endif
#define EXCL(N, T)                                                                         \
    EXCL_STORE(N, T)                                                                       \
    static inline uint64_t ldx##N(Cpu *c, uint64_t a) {                                    \
        c->excl_ver = excl_load_ver(a);                                                    \
        T v = __atomic_load_n((T *)RT_HOST(a), __ATOMIC_SEQ_CST);                        \
        c->excl_addr = a;                                                                  \
        c->excl_val = v;                                                                   \
        return v;                                                                          \
    }                                                                                      \
    static inline uint32_t stx##N(Cpu *c, uint64_t a, uint64_t v) {                        \
        uint64_t ea = c->excl_addr;                                                        \
        c->excl_addr = ~0ull;                                                              \
        if (ea != a) return 1;                                                             \
        return excl_store##N(a, c->excl_ver, c->excl_val, v);                              \
    }                                                                                      \
    static inline uint64_t lda##N(uint64_t a) {                                            \
        return __atomic_load_n((T *)RT_HOST(a), __ATOMIC_SEQ_CST);                       \
    }                                                                                      \
    static inline void stl##N(uint64_t a, uint64_t v) {                                    \
        __atomic_store_n((T *)RT_HOST(a), (T)v, __ATOMIC_RELEASE);                       \
    }
EXCL(8, uint8_t)
EXCL(16, uint16_t)
EXCL(32, uint32_t)
EXCL(64, uint64_t)

// Exclusive pair of two X registers: one 16-byte-aligned 128-bit access (cmpxchg16b; x86-64-v3 has CX16).
// A pair of two W registers is a 64-bit exclusive and uses ldx64/stx64. Versions as for ldxN/stxN above.
#ifdef CPU_EXCL_DEFINE
__attribute__((noinline)) uint32_t excl_store128(uint64_t a, uint64_t ver, uint64_t old_lo, uint64_t old_hi,
                                                 uint64_t lo, uint64_t hi) {
    uint64_t *slot = excl_slot(a);
    if (!excl_take(slot, ver)) return 1;
    __uint128_t expected = ((__uint128_t)old_hi << 64) | old_lo;
    __uint128_t v = ((__uint128_t)hi << 64) | lo;
    int stored = __atomic_compare_exchange_n((__uint128_t *)RT_HOST(a), &expected, v, 0, __ATOMIC_SEQ_CST,
                                             __ATOMIC_SEQ_CST);
    excl_give(slot, ver, stored);
    return !stored;
}
#else
uint32_t excl_store128(uint64_t a, uint64_t ver, uint64_t old_lo, uint64_t old_hi, uint64_t lo, uint64_t hi);
#endif
static inline __uint128_t ldxp128(Cpu *c, uint64_t a) {
    c->excl_ver = excl_load_ver(a);
    __uint128_t v = __atomic_load_n((__uint128_t *)RT_HOST(a), __ATOMIC_SEQ_CST);
    c->excl_addr = a;
    c->excl_val = (uint64_t)v;
    c->excl_val_hi = (uint64_t)(v >> 64);
    return v;
}
static inline uint32_t stxp128(Cpu *c, uint64_t a, uint64_t lo, uint64_t hi) {
    uint64_t ea = c->excl_addr;
    c->excl_addr = ~0ull;
    if (ea != a) return 1;
    return excl_store128(a, c->excl_ver, c->excl_val, c->excl_val_hi, lo, hi);
}
#else   // RT_EXCL_CAS (Orbitals): the monitor is a compare-and-swap of the remembered value alone, so another thread's
        // change and change back (ABA) between the load and the store exclusive goes unseen.
#define EXCL(N, T)                                                                         \
    static inline uint64_t ldx##N(Cpu *c, uint64_t a) {                                    \
        T v = __atomic_load_n((T *)RT_HOST(a), __ATOMIC_SEQ_CST);                        \
        c->excl_addr = a;                                                                  \
        c->excl_val = v;                                                                   \
        return v;                                                                          \
    }                                                                                      \
    static inline uint32_t stx##N(Cpu *c, uint64_t a, uint64_t v) {                        \
        uint64_t ea = c->excl_addr;                                                        \
        c->excl_addr = ~0ull;                                                              \
        if (ea != a) return 1;                                                             \
        T expected = (T)c->excl_val;                                                       \
        return !__atomic_compare_exchange_n((T *)RT_HOST(a), &expected, (T)v, 0,         \
                                            __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);           \
    }                                                                                      \
    static inline uint64_t lda##N(uint64_t a) {                                            \
        return __atomic_load_n((T *)RT_HOST(a), __ATOMIC_SEQ_CST);                       \
    }                                                                                      \
    static inline void stl##N(uint64_t a, uint64_t v) {                                    \
        __atomic_store_n((T *)RT_HOST(a), (T)v, __ATOMIC_RELEASE);                       \
    }
EXCL(8, uint8_t)
EXCL(16, uint16_t)
EXCL(32, uint32_t)
EXCL(64, uint64_t)
static inline __uint128_t ldxp128(Cpu *c, uint64_t a) {
    __uint128_t v = __atomic_load_n((__uint128_t *)RT_HOST(a), __ATOMIC_SEQ_CST);
    c->excl_addr = a;
    c->excl_val = (uint64_t)v;
    c->excl_val_hi = (uint64_t)(v >> 64);
    return v;
}
static inline uint32_t stxp128(Cpu *c, uint64_t a, uint64_t lo, uint64_t hi) {
    uint64_t ea = c->excl_addr;
    c->excl_addr = ~0ull;
    if (ea != a) return 1;
    __uint128_t expected = ((__uint128_t)c->excl_val_hi << 64) | c->excl_val;
    __uint128_t v = ((__uint128_t)hi << 64) | lo;
    return !__atomic_compare_exchange_n((__uint128_t *)RT_HOST(a), &expected, v, 0, __ATOMIC_SEQ_CST,
                                        __ATOMIC_SEQ_CST);
}
#endif   // RT_EXCL_CAS

// ---- LSE atomics (ARMv8.1; the A57 lacks them, the SDK carries them behind a CPU feature check).
// Add, clear, xor, set and swap map to __atomic builtins in the lifter; min/max need a CAS loop. Return the old value.
#define ATOMIC_MINMAX(N, T, S)                                                             \
    static inline T atomic_smax##N(uint64_t a, T v) {                                      \
        T o = __atomic_load_n((T *)RT_HOST(a), __ATOMIC_RELAXED);                        \
        while (!__atomic_compare_exchange_n((T *)RT_HOST(a), &o, (S)o > (S)v ? o : v, 1, \
                                            __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}        \
        return o;                                                                          \
    }                                                                                      \
    static inline T atomic_smin##N(uint64_t a, T v) {                                      \
        T o = __atomic_load_n((T *)RT_HOST(a), __ATOMIC_RELAXED);                        \
        while (!__atomic_compare_exchange_n((T *)RT_HOST(a), &o, (S)o < (S)v ? o : v, 1, \
                                            __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}        \
        return o;                                                                          \
    }                                                                                      \
    static inline T atomic_umax##N(uint64_t a, T v) {                                      \
        T o = __atomic_load_n((T *)RT_HOST(a), __ATOMIC_RELAXED);                        \
        while (!__atomic_compare_exchange_n((T *)RT_HOST(a), &o, o > v ? o : v, 1,       \
                                            __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}        \
        return o;                                                                          \
    }                                                                                      \
    static inline T atomic_umin##N(uint64_t a, T v) {                                      \
        T o = __atomic_load_n((T *)RT_HOST(a), __ATOMIC_RELAXED);                        \
        while (!__atomic_compare_exchange_n((T *)RT_HOST(a), &o, o < v ? o : v, 1,       \
                                            __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}        \
        return o;                                                                          \
    }
ATOMIC_MINMAX(8, uint8_t, int8_t)
ATOMIC_MINMAX(16, uint16_t, int16_t)
ATOMIC_MINMAX(32, uint32_t, int32_t)
ATOMIC_MINMAX(64, uint64_t, int64_t)

// ---- flags (packed NZCV in bits 31..28)
#define FLAG_N(c) (((c)->nzcv >> 31) & 1)
#define FLAG_Z(c) (((c)->nzcv >> 30) & 1)
#define FLAG_C(c) (((c)->nzcv >> 29) & 1)
#define FLAG_V(c) (((c)->nzcv >> 28) & 1)
#define COND_EQ(c) (FLAG_Z(c))
#define COND_NE(c) (!FLAG_Z(c))
#define COND_CS(c) (FLAG_C(c))
#define COND_CC(c) (!FLAG_C(c))
#define COND_MI(c) (FLAG_N(c))
#define COND_PL(c) (!FLAG_N(c))
#define COND_VS(c) (FLAG_V(c))
#define COND_VC(c) (!FLAG_V(c))
#define COND_HI(c) (FLAG_C(c) && !FLAG_Z(c))
#define COND_LS(c) (!(FLAG_C(c) && !FLAG_Z(c)))
#define COND_GE(c) (FLAG_N(c) == FLAG_V(c))
#define COND_LT(c) (FLAG_N(c) != FLAG_V(c))
#define COND_GT(c) (!FLAG_Z(c) && FLAG_N(c) == FLAG_V(c))
#define COND_LE(c) (!(!FLAG_Z(c) && FLAG_N(c) == FLAG_V(c)))

#define MKFLAGS(n, z, cy, v) \
    (((uint64_t)(n) << 31) | ((uint64_t)(z) << 30) | ((uint64_t)(cy) << 29) | ((uint64_t)(v) << 28))

static inline uint64_t adds64(Cpu *c, uint64_t a, uint64_t b) {
    uint64_t r = a + b;
    c->nzcv = MKFLAGS(r >> 63, r == 0, r < a, ((a ^ r) & (b ^ r)) >> 63);
    return r;
}
static inline uint64_t subs64(Cpu *c, uint64_t a, uint64_t b) {
    uint64_t r = a - b;
    c->nzcv = MKFLAGS(r >> 63, r == 0, a >= b, ((a ^ b) & (a ^ r)) >> 63);
    return r;
}
static inline uint32_t adds32(Cpu *c, uint32_t a, uint32_t b) {
    uint32_t r = a + b;
    c->nzcv = MKFLAGS(r >> 31, r == 0, r < a, ((a ^ r) & (b ^ r)) >> 31);
    return r;
}
static inline uint32_t subs32(Cpu *c, uint32_t a, uint32_t b) {
    uint32_t r = a - b;
    c->nzcv = MKFLAGS(r >> 31, r == 0, a >= b, ((a ^ b) & (a ^ r)) >> 31);
    return r;
}
static inline uint64_t logic64(Cpu *c, uint64_t r) { c->nzcv = MKFLAGS(r >> 63, r == 0, 0, 0); return r; }
static inline uint32_t logic32(Cpu *c, uint32_t r) { c->nzcv = MKFLAGS(r >> 31, r == 0, 0, 0); return r; }

#define ADC_IMPL(N, S)                                                                     \
    static inline uint##N##_t adc##N(Cpu *c, uint##N##_t a, uint##N##_t b) {               \
        return a + b + (uint##N##_t)FLAG_C(c);                                             \
    }                                                                                      \
    static inline uint##N##_t sbc##N(Cpu *c, uint##N##_t a, uint##N##_t b) {               \
        return a - b - 1 + (uint##N##_t)FLAG_C(c);                                         \
    }                                                                                      \
    static inline uint##N##_t adcs##N(Cpu *c, uint##N##_t a, uint##N##_t b) {              \
        uint##N##_t cin = FLAG_C(c), r = a + b + cin;                                      \
        int carry = cin ? r <= a : r < a;                                                  \
        c->nzcv = MKFLAGS(r >> (N - 1), r == 0, carry, ((a ^ r) & (b ^ r)) >> (N - 1));    \
        return r;                                                                          \
    }                                                                                      \
    static inline uint##N##_t sbcs##N(Cpu *c, uint##N##_t a, uint##N##_t b) {              \
        return adcs##N(c, a, (uint##N##_t)~b);                                             \
    }
ADC_IMPL(64, )
ADC_IMPL(32, )

// ---- function-local flags (cradlelift/flags.py)
// Generated functions keep NZCV in a local Flags F, never in c->nzcv. A definition of a known kind stores its
// operands (a - b, a + b, or a logic result in a); fc_<kind>(&F, CC_xx) computes a condition from them, so a compare
// and its branch become one host compare. F.nz holds the packed form for definitions only known packed (CCMP, FCMP,
// MSR, ADCS) and for readers that several kinds of definition reach. Every helper is always inlined with a constant
// condition, so F stays in registers and only the condition's own arithmetic remains.
typedef struct { uint64_t a, b, nz; float fa, fb; double da, db; } Flags;
enum { CC_EQ, CC_NE, CC_CS, CC_CC, CC_MI, CC_PL, CC_VS, CC_VC, CC_HI, CC_LS, CC_GE, CC_LT, CC_GT, CC_LE };
#define CPU_FL static inline __attribute__((always_inline))

CPU_FL int fl_cond(int cc, int n, int z, int cy, int v) {
    switch (cc) {
    case CC_EQ: return z;
    case CC_NE: return !z;
    case CC_CS: return cy;
    case CC_CC: return !cy;
    case CC_MI: return n;
    case CC_PL: return !n;
    case CC_VS: return v;
    case CC_VC: return !v;
    case CC_HI: return cy && !z;
    case CC_LS: return !cy || z;
    case CC_GE: return n == v;
    case CC_LT: return n != v;
    case CC_GT: return !z && n == v;
    default: return z || n != v;
    }
}

// Subtract (SUBS, CMP): conditions as host compares of the operands.
#define FL_SUB(N, U, S)                                                                    \
    CPU_FL U fsub##N(Flags *f, U a, U b) { f->a = a; f->b = b; return (U)(a - b); }            \
    CPU_FL int fc_sub##N(const Flags *f, int cc) {                                             \
        U a = (U)f->a, b = (U)f->b, r = (U)(a - b);                                        \
        switch (cc) {                                                                      \
        case CC_EQ: return a == b;                                                         \
        case CC_NE: return a != b;                                                         \
        case CC_CS: return a >= b;                                                         \
        case CC_CC: return a < b;                                                          \
        case CC_MI: return (S)r < 0;                                                       \
        case CC_PL: return (S)r >= 0;                                                      \
        case CC_VS: return (S)((a ^ b) & (a ^ r)) < 0;                                     \
        case CC_VC: return (S)((a ^ b) & (a ^ r)) >= 0;                                    \
        case CC_HI: return a > b;                                                          \
        case CC_LS: return a <= b;                                                         \
        case CC_GE: return (S)a >= (S)b;                                                   \
        case CC_LT: return (S)a < (S)b;                                                    \
        case CC_GT: return (S)a > (S)b;                                                    \
        default: return (S)a <= (S)b;                                                      \
        }                                                                                  \
    }                                                                                      \
    CPU_FL uint64_t nz_sub##N(U a, U b) {                                                      \
        U r = (U)(a - b);                                                                  \
        return MKFLAGS((S)r < 0, r == 0, a >= b, (S)((a ^ b) & (a ^ r)) < 0);              \
    }                                                                                      \
    CPU_FL uint64_t fnz_sub##N(const Flags *f) { return nz_sub##N((U)f->a, (U)f->b); }
FL_SUB(64, uint64_t, int64_t)
FL_SUB(32, uint32_t, int32_t)

// Add (ADDS, CMN) and logic results (ANDS, TST, BICS): conditions from N, Z, C, V.
#define FL_ADD(N, U, S)                                                                    \
    CPU_FL U fadd##N(Flags *f, U a, U b) { f->a = a; f->b = b; return (U)(a + b); }            \
    CPU_FL uint64_t nz_add##N(U a, U b) {                                                      \
        U r = (U)(a + b);                                                                  \
        return MKFLAGS((S)r < 0, r == 0, r < a, (S)((a ^ r) & (b ^ r)) < 0);               \
    }                                                                                      \
    CPU_FL int fc_add##N(const Flags *f, int cc) {                                             \
        U a = (U)f->a, b = (U)f->b, r = (U)(a + b);                                        \
        return fl_cond(cc, (S)r < 0, r == 0, r < a, (S)((a ^ r) & (b ^ r)) < 0);           \
    }                                                                                      \
    CPU_FL uint64_t fnz_add##N(const Flags *f) { return nz_add##N((U)f->a, (U)f->b); }         \
    CPU_FL U flogic##N(Flags *f, U r) { f->a = r; return r; }                                  \
    CPU_FL int fc_logic##N(const Flags *f, int cc) {                                           \
        U r = (U)f->a;                                                                     \
        return fl_cond(cc, (S)r < 0, r == 0, 0, 0);                                        \
    }                                                                                      \
    CPU_FL uint64_t fnz_logic##N(const Flags *f) { return MKFLAGS((S)f->a < 0, (U)f->a == 0, 0, 0); }
FL_ADD(64, uint64_t, int64_t)
FL_ADD(32, uint32_t, int32_t)

// Packed flags.
CPU_FL int fc_nz(const Flags *f, int cc) {
    return fl_cond(cc, f->nz >> 31 & 1, f->nz >> 30 & 1, f->nz >> 29 & 1, f->nz >> 28 & 1);
}
CPU_FL uint64_t fnz_nz(const Flags *f) { return f->nz; }

// ADC, SBC, ADCS, SBCS with the carry in from F.
#define FL_ADC(N, U)                                                                       \
    CPU_FL U adc##N##f(int cin, U a, U b) { return (U)(a + b + (U)cin); }                      \
    CPU_FL U sbc##N##f(int cin, U a, U b) { return (U)(a - b - 1 + (U)cin); }                  \
    CPU_FL U adcs##N##f(Flags *f, int cin, U a, U b) {                                         \
        U r = (U)(a + b + (U)cin);                                                         \
        int carry = cin ? r <= a : r < a;                                                  \
        f->nz = MKFLAGS(r >> (N - 1), r == 0, carry, ((a ^ r) & (b ^ r)) >> (N - 1));      \
        return r;                                                                          \
    }                                                                                      \
    CPU_FL U sbcs##N##f(Flags *f, int cin, U a, U b) { return adcs##N##f(f, cin, a, (U)~b); }
FL_ADC(64, uint64_t)
FL_ADC(32, uint32_t)
#undef CPU_FL

// PACGA's 32-bit code (options.pacga): a fixed mix of the value and the modifier. Real pointer authentication uses a
// key the console never reveals; the game only compares codes it computed itself, so any deterministic function works.
static inline uint32_t rt_pacga(uint64_t v, uint64_t mod) {
    uint64_t h = (v ^ (mod * 0x9E3779B97F4A7C15ull)) * 0xC2B2AE3D27D4EB4Full;
    return (uint32_t)((h ^ h >> 29) >> 32);
}

// ---- bit ops
#define ROR64(v, r) ((uint64_t)(v) >> ((r) & 63) | (uint64_t)(v) << ((64 - ((r) & 63)) & 63))
#define ROR32(v, r) ((uint32_t)(v) >> ((r) & 31) | (uint32_t)(v) << ((32 - ((r) & 31)) & 31))
static inline uint64_t clz64(uint64_t v) { return v ? __builtin_clzll(v) : 64; }
static inline uint32_t clz32(uint32_t v) { return v ? __builtin_clz(v) : 32; }
static inline uint64_t cls64(uint64_t v) { return clz64(v ^ (uint64_t)((int64_t)v >> 1)) - 1; }
static inline uint32_t cls32(uint32_t v) { return clz32(v ^ (uint32_t)((int32_t)v >> 1)) - 1; }
static inline uint64_t rbit64(uint64_t v) { return __builtin_bitreverse64(v); }
static inline uint32_t rbit32(uint32_t v) { return __builtin_bitreverse32(v); }
static inline uint32_t rev16_32(uint32_t v) { return ((v & 0x00ff00ffu) << 8) | ((v >> 8) & 0x00ff00ffu); }
static inline uint64_t rev16_64(uint64_t v) {
    return ((v & 0x00ff00ff00ff00ffull) << 8) | ((v >> 8) & 0x00ff00ff00ff00ffull);
}
static inline uint64_t rev32_64(uint64_t v) {
    return ((uint64_t)__builtin_bswap32((uint32_t)v)) | ((uint64_t)__builtin_bswap32((uint32_t)(v >> 32)) << 32);
}
static inline uint64_t udiv64(uint64_t a, uint64_t b) { return b ? a / b : 0; }
static inline uint32_t udiv32(uint32_t a, uint32_t b) { return b ? a / b : 0; }
static inline uint64_t sdiv64(uint64_t a, uint64_t b) {
    if (!b) return 0;
    if ((int64_t)a == INT64_MIN && (int64_t)b == -1) return a;
    return (uint64_t)((int64_t)a / (int64_t)b);
}
static inline uint32_t sdiv32(uint32_t a, uint32_t b) {
    if (!b) return 0;
    if ((int32_t)a == INT32_MIN && (int32_t)b == -1) return a;
    return (uint32_t)((int32_t)a / (int32_t)b);
}

// ---- calling convention of the lifted functions (options.abi): rt_abi.h, which the generator writes beside layout.h.
// With the C convention (the default, or no rt_abi.h on the include path) a lifted function is a GuestFn. Under
// abi = 'pinned' it is RT_PIN_FN(f): `uint64_t f(Cpu *c, <pinned registers>)` returning X0, in RT_PIN_CC
// (preserve_none); the lifted code calls rt_dispatch_p (rt/dispatch.c) for its indirect branches, and the runtime enters
// lifted code through rt_dispatch, which stays a GuestFn (cradlelift/regs.py, "Pinned ABI").
#if defined(__has_include)
#if __has_include("rt_abi.h")
#include "rt_abi.h"
#endif
#endif
#ifndef RT_ABI_PINNED
#define RT_ABI_PINNED 0
#endif

// Portable FP/SIMD helpers for code lifted with --simd=c (cradlelift/gen.py includes simd.h itself as well). Every host,
// AArch64 too, runs the --simd=c code.
#if !defined(__cplusplus)
#include "simd.h"
#endif
