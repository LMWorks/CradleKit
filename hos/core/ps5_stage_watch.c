// SPDX-License-Identifier: GPL-3.0-or-later
#ifdef __PROSPERO__
#include <errno.h>
#include <stdlib.h>

#include "cfg.h"
#include "platform.h"
#include "ps5_stage_watch.h"

static uint64_t first_deadline, exit_budget, present_cap;
static uint64_t first_flip_at, exit_started_at;
// Bypass the PS5 runtime's exit wrapper and let the kernel report the exit status.
extern _Noreturn void __real__exit(int code);

static uint64_t setting(const char *key) {
    const char *value = cfg_get(key);
    if (!value || *value < '0' || *value > '9') return 0;
    char *end;
    errno = 0;
    const uint64_t number = strtoull(value, &end, 10);
    return *end || errno == ERANGE ? 0 : number;
}

static uint64_t budget_ns(const char *key) {
    const uint64_t seconds = setting(key);
    return seconds <= UINT32_MAX ? seconds * UINT64_C(1000000000) : 0;
}

static void stage_watch(void *arg) {
    (void)arg;
    for (;;) {
        const uint64_t now = plat_now_ns();
        const uint64_t first = __atomic_load_n(&first_flip_at, __ATOMIC_ACQUIRE);
        if (first_deadline && now >= first_deadline && (!first || first >= first_deadline))
            __real__exit(EXIT_FAILURE);

        const uint64_t exiting = __atomic_load_n(&exit_started_at, __ATOMIC_ACQUIRE);
        if (exit_budget && exiting && now >= exiting && now - exiting >= exit_budget)
            __real__exit(EXIT_FAILURE);
        plat_sleep_ms(10);
    }
}

int ps5_stage_watch_start(uint64_t started_at) {
    const uint64_t first_budget = budget_ns("PS5_FIRST_FLIP_TIMEOUT_S");
    exit_budget = budget_ns("PS5_EXIT_TIMEOUT_S");
    present_cap = setting("EXIT_AFTER_PRESENTS");
    if (!first_budget && !exit_budget) return 1;
    if (first_budget) first_deadline = started_at + first_budget;

    // One 64 KiB unit of a PS5 stack is its guard: ask for several so the stack keeps committed pages.
    return plat_thread_spawn(stage_watch, NULL, "stage watchdog", 256 << 10);
}

uint64_t ps5_stage_present_cap(void) { return present_cap; }

int ps5_stage_need_first_flip(void) {
    return (first_deadline || (exit_budget && present_cap)) &&
           !__atomic_load_n(&first_flip_at, __ATOMIC_ACQUIRE);
}

static void mark_once(uint64_t *checkpoint, uint64_t now) {
    uint64_t unset = 0;
    __atomic_compare_exchange_n(checkpoint, &unset, now, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
}

void ps5_stage_displayed(uint64_t shown) {
    if (!shown || !ps5_stage_need_first_flip()) return;
    const uint64_t now = plat_now_ns();
    if (exit_budget && present_cap) mark_once(&exit_started_at, now);
    mark_once(&first_flip_at, now);
}

void ps5_stage_exit_started(void) {
    if (exit_budget) mark_once(&exit_started_at, plat_now_ns());
}
#endif
