// SPDX-License-Identifier: GPL-3.0-or-later
// nn::time functions ov_system.c does not replace, and the SDK's C and C++ clocks. From orbitals-cradle
// runtime/sdk/ov/ov_time2.c @ 410b44f (Orbitals 0.2.0, SDK 21.4.2; that file began as MKW's), the version that carries
// the clocks; DKB's runtime has no such file. The host clock is the network clock (ov_system.c answers
// StandardNetworkSystemClock from it), so it is accurate and the network clock never needs a correction from the ntc
// service.
#include <stdint.h>
#include <string.h>

#include "cradlehos/hos.h"
#include "host.h"
#include "platform.h"

// bool StandardNetworkSystemClock::IsAccuracySufficient()
static void ov_accuracy(Cpu *c) { ret_x(c, 1); }

// void GetDeviceLocationName(LocationName *out): char[0x24], the host's time zone (plat_time_zone), else UTC. Without it
// the SDK asks the time service over IPC and aborts (Orbitals' main DT_INIT).
static void ov_location(Cpu *c) {
    char *out = arg_p(c, 0);
    if (!out) return;
    int token = plat_mirror_prewrite(out, 0x24);
    memset(out, 0, 0x24);
    if (!plat_time_zone(out, 0x24)) memcpy(out, "UTC", 3);
    plat_mirror_native_end(token, out, 0x24);
    static int32_t logged;
    if (!plat_xchg32(&logged, 1)) rt_log("time: device location %s", out);
}

// Result LoadTimeZoneRule(TimeZoneRule *out, const LocationName &): ov_system.c's ToCalendarTime answers in host local
// time without a rule, so the rule is left empty.
static void ov_load_rule(Cpu *c) { ret_x(c, 0); }

// AsyncEnsureNetworkClockAvailabilityTask wraps nn::ntc's correction task; its constructor, Initialize and
// GetFinishEvent stay the SDK's (they create and hand out the finish event). StartTask finishes at once: it signals
// that event, and GetResult reports success.
static uint64_t sdk_fn(const char *name) {
    uint64_t a = ldr_symbol(name);
    if (!a) rt_fatal("time: SDK function %s not found", name);
    return a;
}
static void ov_task_start(Cpu *c) {
    static uint64_t finish_event, signal;
    if (!signal) {
        finish_event = sdk_fn("_ZN2nn4time39AsyncEnsureNetworkClockAvailabilityTask14GetFinishEventEv");
        signal = sdk_fn("_ZN2nn2os17SignalSystemEventEPNS0_15SystemEventTypeE");
    }
    uint64_t self = arg_x(c, 0);
    uint64_t ev = rt_call(c, finish_event, 1, self);
    rt_call(c, signal, 1, ev);
    ret_x(c, 0);
}
static void ov_task_result(Cpu *c) { ret_x(c, 0); }

HOST_OVERRIDE("_ZN2nn4time26StandardNetworkSystemClock20IsAccuracySufficientEv", ov_accuracy);
HOST_OVERRIDE("_ZN2nn4time21GetDeviceLocationNameEPNS0_12LocationNameE", ov_location);
HOST_OVERRIDE("_ZN2nn4time16LoadTimeZoneRuleEPNS0_12TimeZoneRuleERKNS0_12LocationNameE", ov_load_rule);
HOST_OVERRIDE("_ZN2nn4time39AsyncEnsureNetworkClockAvailabilityTask9StartTaskEv", ov_task_start);
HOST_OVERRIDE("_ZN2nn4time39AsyncEnsureNetworkClockAvailabilityTask9GetResultEv", ov_task_result);

// ---- the C and C++ clocks (Orbitals: libc++'s std::chrono::steady_clock::now threw a system_error, its
// clock_gettime having failed in the SDK's musl). From the host's clocks: CLOCK_REALTIME (0) the wall clock, every
// other id (MONOTONIC 1, BOOTTIME 7...) the monotonic one. musl's timespec and timeval are two int64s.
static void ov_clock_gettime(Cpu *c) {
    int64_t *ts = arg_p(c, 1);
    if (!ts) { ret_x(c, (uint64_t)-1); return; }
    uint64_t ns = (int32_t)arg_x(c, 0) == 0 ? plat_unix_time_ns() : plat_now_ns();
    ts[0] = (int64_t)(ns / 1000000000u), ts[1] = (int64_t)(ns % 1000000000u);
    hos_mark_output(ts, 2 * sizeof *ts);
    ret_x(c, 0);
}
static void ov_gettimeofday(Cpu *c) {   // int gettimeofday(struct timeval *, void *tz)
    int64_t *tv = arg_p(c, 0);
    uint64_t ns = plat_unix_time_ns();
    if (tv) tv[0] = (int64_t)(ns / 1000000000u), tv[1] = (int64_t)(ns % 1000000000u / 1000u);
    hos_mark_output(tv, 2 * sizeof *tv);
    ret_x(c, 0);
}
static void ov_time(Cpu *c) {   // time_t time(time_t *)
    int64_t *t = arg_p(c, 0), s = (int64_t)(plat_unix_time_ns() / 1000000000u);
    if (t) *t = s;
    hos_mark_output(t, sizeof *t);
    ret_x(c, (uint64_t)s);
}
// steady_clock::time_point steady_clock::now(): nanoseconds; system_clock::now(): microseconds since 1970 (libc++'s
// system_clock duration). A timed condition_variable wait reads steady_clock::now for its deadline, then musl's clock:
// the musl pointers are checked again here (two loads once set up), in case something set the SDK's stubs back.
static void ov_steady_now(Cpu *c) {
    hos_musl_clock_hooks("steady_clock::now");
    ret_x(c, plat_now_ns());
}
static void ov_system_now(Cpu *c) { ret_x(c, plat_unix_time_ns() / 1000u); }
HOST_OVERRIDE("clock_gettime", ov_clock_gettime);
HOST_OVERRIDE("gettimeofday", ov_gettimeofday);
HOST_OVERRIDE("time", ov_time);
HOST_OVERRIDE("_ZNSt3__16chrono12steady_clock3nowEv", ov_steady_now);
HOST_OVERRIDE("_ZNSt3__16chrono12system_clock3nowEv", ov_system_now);

// ---- the SDK's musl clocks (Switch 2 SDKs; Orbitals' 21.4.2). The overrides above reach only calls through a GOT.
// musl's own callers (pthread_cond_clockwait / timedwait, sdk+0x173970 in Orbitals' SDK) call its clock_gettime with a
// bl, and its body (sdk+0xb5430) reads CLOCK_REALTIME and CLOCK_MONOTONIC through two function pointers in the SDK's
// .data: `bl thunk; cbnz w0, EAGAIN`, each thunk `adrp x8, page; ldr x1, [x8, #off]; br x1`. Left as they are, those
// pointers return nonzero, so musl sets errno 11 (EAGAIN): libc++'s condition_variable::wait_until then threw
// "condition_variable timed_wait failed: Resource temporarily unavailable". The pointers get host clocks here: the
// same two clocks clock_gettime above returns, so a deadline from steady_clock::now matches musl's own reading.
// They take (timespec *) in x0 and return 0.
static void ov_musl_realtime(Cpu *c) {
    int64_t *ts = arg_p(c, 0);
    uint64_t ns = plat_unix_time_ns();
    if (ts) ts[0] = (int64_t)(ns / 1000000000u), ts[1] = (int64_t)(ns % 1000000000u);
    hos_mark_output(ts, 2 * sizeof *ts);
    ret_x(c, ts ? 0 : 22);
}
static void ov_musl_monotonic(Cpu *c) {
    int64_t *ts = arg_p(c, 0);
    uint64_t ns = plat_now_ns();
    if (ts) ts[0] = (int64_t)(ns / 1000000000u), ts[1] = (int64_t)(ns % 1000000000u);
    hos_mark_output(ts, 2 * sizeof *ts);
    ret_x(c, ts ? 0 : 22);
}
static uint64_t musl_clock[2];   // the host functions' synthetic addresses, registered before hostfn_seal
__attribute__((constructor)) static void musl_clock_register(void) {
    musl_clock[0] = hostfn_register("<musl clock realtime>", ov_musl_realtime);
    musl_clock[1] = hostfn_register("<musl clock monotonic>", ov_musl_monotonic);
}

static uint64_t branch_target(uint64_t pc, uint32_t w) {   // b / bl imm26
    int64_t imm = (int64_t)((uint64_t)(w & 0x3FFFFFFu) << 38) >> 36;
    return pc + (uint64_t)imm;
}

// The .data slot a `adrp x8, page; ldr x1, [x8, #off]; br x1` thunk at a jumps through, 0 for other code.
static uint64_t thunk_slot(uint64_t a) {
    const uint32_t *w = (const uint32_t *)(uintptr_t)a;
    if ((w[0] & 0x9F00001Fu) != 0x90000008u || (w[1] & 0xFFC003FFu) != 0xF9400101u || w[2] != 0xD61F0020u) return 0;
    int64_t imm = (int64_t)((uint64_t)(((w[0] >> 5) & 0x7FFFFu) << 2 | ((w[0] >> 29) & 3u)) << 43) >> 31;   // 21 bits, << 12
    return (a & ~0xFFFull) + (uint64_t)imm + ((w[1] >> 10) & 0xFFFu) * 8;
}

static int in_data(uint64_t a) {   // a writable word of a loaded module (after .text/.rodata, which are sealed)
    for (int i = 0; i < ldr_count(); i++) {
        const RtLoaded *m = ldr_module(i);
        if (a >= m->base + m->data_off && a + 8 <= m->base + m->size) return 1;
    }
    return 0;
}

// Called after each module's DT_INIT (boot.c) and at steady_clock::now: the SDK's own constructors put its stubs in
// those slots after nn::time::Initialize, so a slot that does not hold the host clock is logged with what it held and
// set again. Switch 2 games only: a Switch SDK's clock_gettime works as it is.
void hos_musl_clock_hooks(const char *when) {
    if (hos_game.generation != HOS_SWITCH2) return;
    static int searched;
    static uint64_t slot[2];
    if (!searched) {
        searched = 1;
        uint64_t f = ldr_symbol("clock_gettime");
        if (!f) { rt_log("time: no clock_gettime in the SDK; musl's clock hooks left alone"); return; }
        uint32_t w = *(const uint32_t *)(uintptr_t)f;
        if ((w & 0xFC000000u) == 0x14000000u) f = branch_target(f, w);   // the export is `b body`
        // The body: the first two bl to a thunk, CLOCK_REALTIME's first (Orbitals: sdk+0xb5478 and sdk+0xb5488)
        int n = 0;
        for (int i = 0; i < 48 && n < 2; i++) {
            uint64_t pc = f + 4u * (uint64_t)i;
            uint32_t x = *(const uint32_t *)(uintptr_t)pc;
            if ((x & 0xFC000000u) != 0x94000000u) continue;
            uint64_t s = thunk_slot(branch_target(pc, x));
            if (s && in_data(s) && (!n || s != slot[0])) slot[n++] = s;
        }
        if (n != 2) {
            char d[160];
            rt_log("time: musl's clock_gettime at %s has not the two clock pointers (%d found); left alone",
                   ldr_describe(f, d, sizeof d), n);
            slot[0] = slot[1] = 0;
            return;
        }
    }
    if (!slot[0]) return;
    static const char *const kind[2] = {"realtime", "monotonic"};
    for (int i = 0; i < 2; i++) {
        uint64_t *p = (uint64_t *)(uintptr_t)slot[i], was = __atomic_load_n(p, __ATOMIC_ACQUIRE);
        if (was == musl_clock[i]) continue;
        char d[160], b[160];
        rt_log("time: %s: musl's %s clock pointer %s held %s; set to the host clock", when, kind[i],
               ldr_describe(slot[i], d, sizeof d), ldr_describe(was, b, sizeof b));
        mem_thaw(slot[i], 8);
        __atomic_store_n(p, musl_clock[i], __ATOMIC_RELEASE);
        hos_mark_output(p, sizeof *p);
    }
}
