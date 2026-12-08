// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef CRADLEKIT_PS5_CPU_PROFILE_H
#define CRADLEKIT_PS5_CPU_PROFILE_H

enum Ps5CpuPhase {
    PS5_CPU_HOST = 1, PS5_CPU_GUEST, PS5_CPU_WAIT,
    PS5_CPU_WALK, PS5_CPU_ENCODE, PS5_CPU_SUBMIT
};

#ifdef __PROSPERO__
#ifdef __cplusplus
extern "C" {
#endif
extern unsigned ps5_cpu_profile_frames;
unsigned ps5_cpu_change(unsigned phase);
void ps5_cpu_guest(unsigned handle);
#ifdef __cplusplus
}
#endif

static inline unsigned ps5_cpu_enter(unsigned phase) {
    return __builtin_expect(ps5_cpu_profile_frames != 0, 0) ? ps5_cpu_change(phase) : 0;
}

static inline void ps5_cpu_leave(unsigned previous) {
    if (previous) ps5_cpu_change(previous);
}
#else
static inline unsigned ps5_cpu_enter(unsigned phase) { (void)phase; return 0; }
static inline void ps5_cpu_leave(unsigned previous) { (void)previous; }
#endif

#ifdef __cplusplus
struct Ps5CpuScope {
    unsigned previous;
    explicit Ps5CpuScope(unsigned phase) : previous(phase ? ps5_cpu_enter(phase) : 0) {}
    void stop() { ps5_cpu_leave(previous); previous = 0; }
    ~Ps5CpuScope() { stop(); }
};
#endif
#endif
