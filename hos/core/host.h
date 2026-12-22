// SPDX-License-Identifier: GPL-3.0-or-later
// The library's internal interface: guest memory, modules, kernel, IPC, file system and boot. From DKB Recomp
// runtime/host.h @ 465a0f1 (which came from TotK Recomp, MIT).
//
// Guest addresses are host addresses. Every guest-visible region lies below 2^39 (IPC buffer descriptors carry 39
// address bits). Fixed parts of the guest address map:
//   modules           MOD_<X>_BASE from layout.h, from 0x70_0000_0000
//   kernel region     RT_KERNEL_BASE, 256 MiB: TLR, TLS blocks, host objects the guest reads (mem_kernel_alloc)
//   host functions    RT_HOSTFN_BASE, 1 MiB, never accessible: synthetic addresses of host functions
// The stack, heap and alias regions are placed at start-up (mem_layout).
#pragma once
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "cpu.h"
#include "dispatch.h"
#ifdef __PROSPERO__
#include "platform.h"
#endif

// PS5 reports native outputs to its software marks after the writer returns.
static inline void hos_mark_output(const void *dst, size_t n) {
#ifdef __PROSPERO__
    if (dst) plat_win_mark_range((uintptr_t)dst, n);
#else
    (void)dst;
    (void)n;
#endif
}

// ---- logging and results
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));   // "[host] <msg>\n" to the log, one write
void rt_guest_dump(Cpu *c);                     // registers, sp/pc/lr and the guest frame chain (hos_main.c)
// A counter report's timestamp field in the game's raw unit (hos_main.c): guest ticks, or nanoseconds on the Switch 2.
uint64_t rt_report_time(uint64_t ticks);
uint64_t rt_report_to_ns(uint64_t raw);
// The log is stderr plus, in a game run whose stderr is not a file, logs/<exe_name>.log next to the exe (log_open).
// rt_logf and rt_log_raw write to both without the prefix and the newline: crash reports, fatal errors, guest output.
void rt_logf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void rt_vlogf(const char *fmt, va_list ap);
void rt_log_raw(const char *p, size_t n);
const char *rt_log_path(void);                  // the log file, NULL when this run writes none
enum { RT_TRACE_SVC = 1, RT_TRACE_HOSTCALL = 2, RT_TRACE_IPC = 4, RT_TRACE_FS = 8, RT_TRACE_GFX = 16, RT_TRACE_PERF = 32,
       RT_TRACE_SCHED = 64, RT_TRACE_AUDIO = 128, RT_TRACE_PRESENT = 256, RT_TRACE_CODEC = 512 };
extern unsigned rt_trace;                       // from TRACE=svc,host,ipc,fs,gfx,perf,sched,audio,present,codec (or all)
// The graphics or profiling side hooks in here when it is linked; without it these do nothing.
uint64_t perf_ph_begin(void);
void perf_ph_end(int part, uint64_t t0);
enum { PERF_PH_WW = 4 };
void perf_main_thread(void);                    // the calling thread is the guest main thread
#define RT_RESULT(module, desc) ((uint32_t)(module) | ((uint32_t)(desc) << 9))
void rt_sha256(const void *p, size_t n, uint8_t out[32]);   // BCrypt; fatal if the provider fails

// ---- guest address map (fixed part)
#define RT_ADDRESS_LIMIT (1ull << 39)
#define RT_KERNEL_BASE 0x7010000000ull
#define RT_KERNEL_SIZE 0x10000000ull
#define RT_HOSTFN_BASE 0x7020000000ull
// The game's application/program id (main.npdm ACI0, read at start by boot.c): GetInfo 18 returns it and save data
// is kept for it alone.
extern uint64_t rt_application_id;
#define RT_HOSTFN_SIZE 0x100000ull

// ---- AAPCS64 argument access for host functions (section 2.2)
static inline uint64_t arg_x(const Cpu *c, int i) { return i < 8 ? c->x[i] : LD64(c->sp + 8 * (uint64_t)(i - 8)); }
static inline void *arg_p(const Cpu *c, int i) { return (void *)(uintptr_t)arg_x(c, i); }
static inline float arg_s(const Cpu *c, int i) { uint32_t b = (uint32_t)c->v[i]; float f; memcpy(&f, &b, 4); return f; }
static inline double arg_d(const Cpu *c, int i) { uint64_t b = (uint64_t)c->v[i]; double d; memcpy(&d, &b, 8); return d; }
static inline void ret_x(Cpu *c, uint64_t v) { c->x[0] = v; }
static inline void ret_s(Cpu *c, float f) { uint32_t b; memcpy(&b, &f, 4); c->v[0] = b; }
static inline void ret_d(Cpu *c, double d) { uint64_t b; memcpy(&b, &d, 8); c->v[0] = b; }

void hos_sdk_libc_init(int enabled, uint64_t base, uint64_t limit);

// ---- host functions (hostfn.c)
// Every host function is a GuestFn at a synthetic address RT_HOSTFN_BASE + 16*i. It runs on the calling guest thread,
// may clobber x0-x18, v0-v7, v16-v31, must preserve x19-x29, sp, v8-v15, tpidr, and returns to the guest BL site with
// a C return. On entry c->pc holds the function's own synthetic address.
typedef struct { const char *name; GuestFn fn; } RtHostEntry;
#define RT_CAT2(a, b) a##b
#define RT_CAT(a, b) RT_CAT2(a, b)
// File-scope declarations; fn must be declared before. The loader binds them by symbol name. The entries of every
// object file meet in one section per kind, which hostfn.c walks: on PE/COFF ".ovr$m", which the linker sorts between
// hostfn.c's ".ovr$a" and ".ovr$z" markers; on ELF "hos_ovr", which the linker brackets with __start_hos_ovr and
// __stop_hos_ovr; on Mach-O "__DATA,__hos_ovr", which ld64 brackets with section$start$__DATA$__hos_ovr and
// section$end$__DATA$__hos_ovr.
#ifdef _WIN32
#define RT_HOST_SECTION(kind) section("." #kind "$m")
#elif defined(__APPLE__)
#define RT_HOST_SECTION(kind) section("__DATA,__hos_" #kind)
#else
#define RT_HOST_SECTION(kind) section("hos_" #kind)
#endif
#define HOST_OVERRIDE(sym, fn) /* replaces sym in every GOT/GLOB_DAT/ABS64 of every module */                  \
    __attribute__((used, RT_HOST_SECTION(ovr))) static const RtHostEntry RT_CAT(rt_ovr_, __COUNTER__) = {sym, fn}
#define HOST_OBSERVER(sym, fn) /* JUMP_SLOT only; fn calls rt_original(c) */                                    \
    __attribute__((used, RT_HOST_SECTION(obs))) static const RtHostEntry RT_CAT(rt_obs_, __COUNTER__) = {sym, fn}
uint64_t hostfn_register(const char *name, GuestFn fn);    // synthetic address; before hostfn_seal only. The same
                                                           // (name, fn) pair returns the same address
GuestFn hostfn_override(const char *name);                 // NULL if none
GuestFn hostfn_observer(const char *name);                 // NULL if none
void hostfn_add_override(const char *name, GuestFn fn);    // an override outside the linker table (probes); before
                                                           // ldr_load
const char *hostfn_name(uint64_t addr);                    // name registered at a synthetic address, NULL if none
void hostfn_seal(void);                                    // build the dispatch table (rt_dispatch_init over every
                                                           // linked module); idempotent; registration ends here
uint64_t hostfn_calls(void);                               // host-function calls so far, all threads
void hostfn_report(void);                                  // call count per host function to stderr, busiest first
int hostfn_table_size(int observers);                      // linked HOST_OVERRIDE (0) / HOST_OBSERVER (1) entries
const char *hostfn_table_name(int observers, int i);       // symbol of linked entry i, NULL past the end
uint64_t rt_original(Cpu *c);                              // inside an observer: call the guest definition with the
                                                           // current x0..x7, return x0. Uses c->pc, so call it before
                                                           // anything that changes c->pc (rt_call restores it)
uint64_t rt_call(Cpu *c, uint64_t fn, int n, ...);         // host -> guest, section 2.3. n <= 8 arguments, each read
                                                           // as uint64_t: cast every argument. Seals the dispatch
                                                           // table on first use. Sets x30 = RT_RET_HOST, restores
                                                           // x30 and pc, returns x0. Does not touch sp
#define RT_RET_HOST 0x70200ff000ull                        // x30 sentinel inside the host-function window; a jump to
                                                           // it is a named fatal

// ---- NVN capture and replay (nvn/cap_hos.c, CradleKit gfx/cap)
void hos_cap_arm(void);                                    // CAPTURE=<file>: wraps the NVN procs; before rt_boot seals
int hos_cap_replay_layout(int argc, char **argv);          // before mem_init: --replay's layout (MEM_AT); 1 for a replay
int hos_cap_replay(int argc, char **argv);                 // --replay CAPTURE [options]: the exit code
int hos_cap_tool(int argc, char **argv);                   // --cap info|verify|dump|images ...: the exit code
void hos_cap_presented(uint64_t n);                        // after each present (present.c rt_frame_presented)
void hos_cap_crash_note(void);                             // a replay's crash report: the NVN calls it made last

// ---- guest memory (memory.c)
typedef struct { uint64_t base, size; } RtRange;
typedef struct { RtRange aslr, stack, heap, alias, kernel, hostfn; uint64_t pool; } RtGuestLayout;
typedef struct { uint64_t base, size; uint32_t state, attr, perm, ipc, device, pad; } RtMemoryInfo;   // Horizon layout
void mem_init(void);                                       // reserve every region; on a collision re-run the process
                                                           // (up to 20 times, REEXEC), then fatal
const RtGuestLayout *mem_layout(void);
uint32_t mem_set_heap_size(uint64_t size, uint64_t *addr);                      // 0x01
uint32_t mem_set_permission(uint64_t a, uint64_t n, uint32_t perm);             // 0x02
uint32_t mem_set_attribute(uint64_t a, uint64_t n, uint32_t mask, uint32_t at); // 0x03
uint32_t mem_map(uint64_t dst, uint64_t src, uint64_t n);                       // 0x04
uint32_t mem_unmap(uint64_t dst, uint64_t src, uint64_t n);                     // 0x05
uint32_t mem_query(uint64_t a, RtMemoryInfo *out);                              // 0x06
uint32_t mem_map_physical(uint64_t a, uint64_t n);                              // 0x2C
uint32_t mem_unmap_physical(uint64_t a, uint64_t n);                            // 0x2D
int mem_info(uint32_t id, uint64_t *out);                  // GetInfo memory ids 2-7, 12-17, 21, 22, 28; 0 if not a memory id
void *mem_kernel_alloc(uint64_t size, uint64_t align);     // zeroed, guest-visible, in the kernel region; align <= 64 KiB
uint64_t mem_written_pages(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max);
// Nonzero while no NVN capture takes written pages too (mem_cap_merge): a query may then span bytes no pool holds
int mem_written_spans_ok(void);
uint64_t mem_written_grain(void);
int mem_mirror_ready(void);
int mem_mirror_tracking(uint64_t addr, uint64_t size);
void mem_watch_present(void);
uint64_t mem_take_marks(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max, int reset);
                                                           // GetWriteWatch(RESET): fills pages[] (4 KiB addresses)
                                                           // with the pages of [addr, addr+size) written since the
                                                           // last call, returns their count (at most max; a page
                                                           // past max stays reported next time). The range must lie
                                                           // inside the stack/heap block or the alias region
                                                           // (write watch); otherwise returns UINT64_MAX
uint64_t mem_written_peek(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max);
                                                           // the same without the reset: the bits stay for the next
                                                           // mem_written_pages (verify checks only)
int mem_freeze(uint64_t a);                                // makes the 2 MiB region at a (2 MiB aligned, watched,
                                                           // committed PAGE_READWRITE) read-only until a write or
                                                           // mem_thaw thaws it; 1 frozen (or already), 0 refused
int mem_frozen(uint64_t a);                                // the 2 MiB region of a is frozen: no page in it changed
                                                           // since its freeze
// Thaws the regions over [a, a+n) for good: mem_freeze refuses them.
void mem_freeze_exclude(uint64_t a, uint64_t n);
// Called by mem_thaw, before its lock, for a range with such regions.
void mem_thaw_hook(void (*fn)(uint64_t a, uint64_t n));
// Called by memory.c after decommitting [a, a+n) (under memory.c's lock, after frz_lock is released).
void mem_decommit_hook(void (*fn)(uint64_t a, uint64_t n));
// Called by memory.c before committing or decommitting [a, a+n) (no memory.c lock held but the caller's), so the
// graphics core frees what it still keeps over those pages
void mem_map_hook(void (*fn)(uint64_t a, uint64_t n));
void mem_thaw(uint64_t a, uint64_t n);                     // makes the frozen regions over [a, a+n) writable again;
                                                           // before a kernel write (file read) into guest memory
int mem_guest_readable(uint64_t a, uint64_t n);            // 1 a read of [a, a+n) succeeds (heap, mapped alias pages;
                                                           // GPU-owned staged pages fault into the fetch), 0 it may
                                                           // not, -1 not guest heap or alias memory; from memory.c's
                                                           // own map, no system call
int mem_guest_ok(uint64_t a, uint64_t n);                  // a guest pointer usable: the map, else the platform
void mem_capture_replay(void);                             // a capture replay: the map knows no range (mem_guest_*)
uint64_t mem_map_generation(void);                         // bumped on unmap/decommit/prot-none so caches invalidate
void hostfn_clear_cpu(Cpu *c);                             // drop armed setjmp slots for a dying guest thread
void mem_touch_stats(uint64_t out[4]);                     // mem_touch totals: calls, 64 KiB chunks the commit map
                                                           // answered, chunks queried, map errors (TOUCH_MAP=verify)
void mem_touch(uint64_t a, uint64_t n);                    // commits the lazy guest heap (HEAP_LAZY) over [a, a+n)
                                                           // before a kernel or driver access; no-op otherwise
// Read probe (memory.c, STAGED_READ_PROBE, Windows only): mem_probe_on reads the switch once; mem_probe_protect
// makes the pages of a range PAGE_NOACCESS until their first access, which is counted; mem_probe_release lifts it
// uncounted; mem_probe_copy copies guest memory without lifting it; mem_probe_log logs the counts (final: the totals).
int mem_probe_on(void);
void mem_probe_protect(uint64_t a, uint64_t n);
void mem_probe_release(uint64_t a, uint64_t n);
void mem_probe_copy(void *dst, uint64_t src, uint64_t n);
void mem_probe_log(uint64_t frame, int final);
extern volatile uint64_t mem_probe_frame;                  // the present being made (vk_mem_census)
// GPU-owned pages (memory.c, vk_memory.c staged mirror with STAGED_WB=fault, Windows only): mem_guard_own makes a
// page PAGE_NOACCESS (1 when it changed the protection); its first access, or a kernel-path release (mem_thaw,
// mem_touch, plat_mem_read), calls the hook with the page read-write and claimed, and the hook fetches the GPU's bytes
// and calls mem_guard_clear. mem_guard_tryclaim claims another owned page the same way (0: not owned or busy).
// mem_guard_state: 1 owned, 2 being settled, 0 neither. mem_guard_drop opens a range's owned pages without fetching
// (the pool goes away) and returns how many; *claimed: the pages it left to the threads that claim them. mem_thaw_keep
// is mem_thaw without settling guarded pages.
void mem_guard_hook(int (*fetch)(uint64_t page, int write, uint64_t rip, int kernel));
int mem_guard_own(uint64_t p);
int mem_guard_own_range(uint64_t a, uint64_t n, int *failed);   // mem_guard_own over a range, one protection per run
int mem_guard_tryclaim(uint64_t p);
void mem_guard_clear(uint64_t p);
int mem_guard_state(uint64_t a);
int mem_guard_drop(uint64_t a, uint64_t n, int *claimed);
void mem_thaw_keep(uint64_t a, uint64_t n);
void mem_touch_keep(uint64_t a, uint64_t n);               // mem_touch without settling guarded pages
void mem_commit_later(uint64_t a, uint64_t n);             // mem_touch_keep over [a, a+n) on a thread of its own, about
                                                           // 2 s later (a staged pool, never imported); no-op without
                                                           // HEAP_LAZY
void mem_commit_later_stats(uint64_t out[4]);              // since the last call: ranges, bytes, ns, ranges dropped
void hos_mem_discard_stats(uint64_t *calls, uint64_t *bytes);
void mem_commit_report(const char *when);                  // logs where the process's commit goes (MEM_REPORT)
void mem_freeze_stats(uint64_t *frozen, uint64_t *freezes, uint64_t *fault_thaws, uint64_t *other_thaws);
                                                           // regions frozen now; freezes and thaws since the last call
#define MEM_FRZ_NO_N 4
void mem_freeze_refusals(uint64_t out[MEM_FRZ_NO_N]);     // mem_freeze's refusals since the last call: a guarded page,
                                                           // held after a thaw, never frozen, page states (memory.c)
void mem_kernel_free(void *p, uint64_t size);              // TLR/TLS reuse after thread exit

// ---- modules (loader.c)
typedef struct {
    const char *name; uint64_t base, size, text_end, data_off;   // text_end, data_off: offsets from base
    uint64_t init, init_array, init_array_size, ctor_flag;  // absolute guest addresses; init_array_size in bytes
    char build_id[65];    // full NSO build ID as hex, including trailing zero bytes
} RtLoaded;
void ldr_load(const char *exefs_dir);                      // load, relocate (overrides applied), seal; once
int ldr_count(void);
const RtLoaded *ldr_module(int i);                         // order: main, subsdk0, sdk
uint64_t ldr_symbol(const char *name);                     // exported definition, 0 if none
// services/ov_time2.c: point the Switch 2 SDK musl's two clock pointers at host clocks (after each DT_INIT; `when` is
// for the log)
void hos_musl_clock_hooks(const char *when);
uint64_t ldr_plt_stub(const char *module, const char *name); // PLT stub whose GOT slot holds name, 0 if none
const char *ldr_describe(uint64_t a, char *buf, int n);    // "main+0x1234 (symbol+0x10)", "host <name>", or the address
// ---- engine facts (core/engine_ue.c; lift/rt/engine_facts.h, hos/engines/README.md)
uint64_t engine_fact(const char *name, const char **module);   // guest address of the named fact, 0 if none
void engine_ue_startup(void);                              // after guest module constructors
void engine_ue_present(void);                              // every present: Unreal's console variables (UE_FPS, ...)
// ---- game arguments (core/game_args.c): GAME_ARGS to nn::os right before nninitStartup (services/ov_system.c)
int game_args_layout(const char *line, uint8_t *mem, uint64_t guest, uint64_t n);   // argv in mem; argc or 0
void game_args_apply(Cpu *c);
uint8_t *ldr_read_verified(const char *dir, const char *file, size_t *len);   // whole file, SHA-256 checked against
                                                           // modules.c (fatal on mismatch); free() it

// Written by the game's build into its modules.c (module glue).
typedef struct { const char *file, *sha256; } RtFileHash;
extern const RtFileHash rt_exefs_sha256[];                 // tools/data/expected-<version>.json "exefs_sha256"
extern const int rt_exefs_sha256_count;
extern const char rt_default_exefs[], rt_default_romfs[], rt_default_profile[];
extern const char rt_game_target[];                        // the build target ("v0")
extern const char rt_game_display[];                       // the game version it is for ("1.0.0")
extern const char rt_port_version[];                       // the port's version, with its commit

// ---- kernel (kernel.c)
typedef struct RtThread RtThread;
uint32_t kern_thread_identity(uint64_t *entry);             // current guest thread's handle and entry
Cpu *kern_cpu(void);                                       // current guest thread's Cpu, NULL on host threads
void kern_cores_report(const char *tag);                    // logs each virtual core's owner and where its host
                                                           // thread runs (one sample); from a guest thread, rare
uint32_t kern_main_thread(Cpu **cpu);                      // main thread object and Cpu for the calling host thread
                                                           // (main.npdm's stack at the top of the stack region, its
                                                           // priority and core); on the main thread: its handle
void kern_main_stack(uint64_t *base, uint64_t *size);      // the main thread's stack, size 0 before kern_main_thread;
                                                           // svc.c reports it to QueryMemory, memory.c does not know it
void kern_run_on_guest_main(void (*fn)(Cpu *c));           // start the guest main host thread, run fn there, join
int kern_core_away(void);                                  // give the virtual core up around a blocking host wait
void kern_core_back(int *away);
// One terminal exit owner. Other guests stop at the outermost host boundary until process exit.
int kern_begin_exit(void);
extern int kern_exit_started;
static inline int kern_terminating(void) { return __atomic_load_n(&kern_exit_started, __ATOMIC_ACQUIRE); }
void kern_checkpoint(void);                                // preemption point, at every SVC and indirect call
void kern_act_svc(int n, uint64_t pc);                     // rt_svc: +1 entering, -1 leaving an SVC (a safe point for
                                                           // SetThreadActivity; leaving parks a paused thread)
// SCHED_HANDOFF (kernel.c, "directed core hand-off"): rt_svc calls kern_svc_return after each SVC while it is
// nonzero. Off unless set.
extern int kern_sched_handoff;
void kern_svc_return(void);
// A preempt request is pending for the thread (Cpu.thread): its RtThread starts with the flag (kernel.c).
static inline int kern_preempt_pending(const void *thread) { return __atomic_load_n((const int *)thread, __ATOMIC_RELAXED); }
// Track nested host calls even without asynchronous preemption. Only the outer return can stop a guest.
static inline int *kern_host_depth(void *thread) { return (int *)thread + 1; }
void kern_host_left(void *thread);
static inline int kern_host_pending(const void *thread) { return kern_preempt_pending(thread) || kern_terminating(); }
int kern_core_diag_on(void);                               // CORE_DIAG
void kern_core_diag_frame(uint64_t frame, uint64_t interval_ns);   // present.c rt_frame_presented, every present (also logs the
                                                           // asynchronous preemption counters)
// perf_present, every present: closes the frame's core wait counters (kernel.c); log bit 0 logs this frame, bit 1 the
// window since the previous bit-1 call.
void kern_core_waits_frame(uint64_t frame, uint64_t interval_ns, int log);
void kern_core_waits_exit(void);                           // the run's core wait counters (TRACE=perf, at exit)
void kern_ap_exit(void);                                   // asynchronous preemption counters at exit
void kern_guest_cpu_profile(uint64_t frame);              // CPU time in guest threads over 120 presents
void kern_sched_report(uint64_t frame);                    // TRACE=sched: per-thread time split, on present
uint32_t kern_handle_new(int kind, void *obj);             // kind: KERN_SESSION or KERN_TMEM (ipc.c)
void *kern_handle_get(uint32_t h, int kind);
struct IpcSession;
struct IpcSession *kern_session_acquire(uint32_t h);        // retained under the handle lock; release after use
void kern_handle_close(uint32_t h);                        // CloseHandle from the host side, any thread; fatal on a
                                                           // bad handle
enum { KERN_SESSION = 4, KERN_TMEM = 5 };
uint32_t kern_event_new(void);                             // writable handle
uint32_t kern_event_readable(uint32_t writable);
void kern_event_signal(uint32_t writable);
void kern_bind_system_event(Cpu *c, uint64_t ev, int autoclear);   // guest thread only
void kern_signal_system_event(uint64_t ev);                // any thread
void kern_clear_system_event(uint64_t ev);                 // any thread; the event must be bound already
int kern_svc(Cpu *c, uint32_t imm);                        // thread/sync SVCs; 1 if handled
uint64_t kern_now_ns(void);
extern uint64_t rt_guest_start_ns;   // kern_now_ns when the guest started (boot.c), 0 before
typedef struct { uint64_t svcs, threads, host_calls; } RtStats;
RtStats rt_stats(void);                                    // host_calls: hostfn_calls()

// ---- IPC (ipc.c)
int ipc_svc(Cpu *c, uint32_t imm);                         // 0x15, 0x1F, 0x21, 0x22; 1 if handled
void ipc_handle_closed(int kind, void *obj);               // CloseHandle on a KERN_SESSION/KERN_TMEM handle
void ipc_session_retain(struct IpcSession *session);        // atomic retain; caller owns a ref or holds the handle lock

// ---- file system (romfs.c / fs_host.c)
void fs_init(void);                                        // idempotent; paths from rt_config()

// ---- account (ov_system.c)
void account_uid(uint64_t out[2]);                         // the local user's nn::account::Uid {lo, hi}, persistent in
                                                           // <profile>/account.uid; fs_host.c names save data after it

// ---- code patches (patches.c)
void rt_patches_init(void);                                // after ldr_load: switches from the environment, the patch
                                                           // page committed; logs the sets
int rt_patch_set(const char *name);                        // index of a set of generated patches.h, -1 if absent
int rt_patch_enabled(int set);                             // the set is on (0 for -1)
int rt_patch_wanted(int set);                              // the switch rt_patches_init gives it, readable before
void rt_patch_disable(int set);                            // before the guest starts: a set needs another that is off
void rt_patch_switch(int set, int on);                     // at run time (live settings): each site takes the new code
                                                           // the next time it runs
void *rt_patch_page(void);                                 // the page the patched code reads (NULL without the table)
void rt_guard_stats(uint64_t *checks, uint64_t *misses);   // pointer guards run and page-cache misses since the last call
int rt_knob(const char *name, const char *def);            // a switch read from the settings: 0 off, 1 on (cfg.c)
#define RT_KNOB_ON(mode) (mode)
// ---- boot (boot.c, hos_main.c)
typedef struct { const char *exefs, *romfs, *profile; int boot; double seconds; const char *shot, *gpu; } RtConfig;
                                                           // romfs: the extracted RomFS folder; shot: --shot PATH;
                                                           // gpu: the GPU setting
const RtConfig *rt_config(void);
// 8-bit RGBA PNG with stored deflate blocks (boot.c); stops with rt_fatal when the file cannot be written.
void rt_write_png(const char *path, const uint8_t *rgba, uint32_t w, uint32_t h);
void rt_boot_event(const char *what, Cpu *c, const char *detail);   // checkpoint log; "nvn" ends --boot
void rt_boot(void);                                        // boot.c
int rt_window_wanted(void);                                // boot.c: this run draws into a window
int rt_window_start(void);                                 // boot.c: the window library set up for it; 1 started
// The game's name and icon for the windows (control.c): the NACP's name, else HosGame.name; the icon as RGBA8, NULL
// without one. Read once, after the paths are known.
const char *hos_title(void);
const uint8_t *hos_icon(int *w, int *h);
void rt_stats_line(void);                                  // "boot: passed (SVCs, threads, host calls)" (boot.c)
void hos_run_exit_hooks(void);                             // hos_on_exit's hooks, in order (hos_main.c)
// Modes of the exe: hos_main has run mem_init and parsed the paths; each mode calls ldr_load itself if it needs the
// modules, registers its host functions, then seals (hostfn_seal, or implicitly at the first rt_call). Return the
// process exit code.
int probe_loader(void);
