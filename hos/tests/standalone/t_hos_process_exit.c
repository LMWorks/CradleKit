// SPDX-License-Identifier: GPL-3.0-or-later
// Link as for t_hos_gfx_exit. Real HOS threads and host dispatch, with a single synthetic guest entry.
#include "cfg.h"
#include "cradlehos/hos.h"
#include "kernel.h"
#include "nvn_api.h"
#include "platform.h"
#include "t.h"

const HosGame hos_game = {.name = "process exit test"};
const char rt_game_display[] = "";
#define ENTRY 0x7000000000ull
const RtLayoutEntry rt_layout[] = {{"test", ENTRY, 0x10000}};
const int rt_layout_count = 1;
static uint64_t wait_fn, nested_fn;
static PlatEvent entered;
static int returned, unwound, duplicate;
static sync_t pending;

void nvnp_nvnSyncWait(Cpu *c);

static void second_exit(void *arg) {
    (void)arg;
    duplicate = kern_begin_exit();
}

typedef struct { sync_t target, other; uint32_t state; } Publication;

static void publish(void *arg) {
    Publication *p = arg;
    plat_event_wait(&entered);
    plat_sleep_ms(2);
    nvn_sync_publish(&p->other, SYNC_FAILED);
    plat_sleep_ms(2);
    nvn_sync_publish(&p->target, p->state);
}

static void test_publication(Cpu *c, uint32_t state, uint32_t expected) {
    Publication p = {.state = state};
    plat_event_reset(&entered);
    PlatThread *thread = plat_thread_new(publish, &p, "publish sync");
    T_CHECK(thread != NULL);
    if (!thread) return;
    T_EQ_U64(rt_call(c, wait_fn, 2, (uint64_t)(uintptr_t)&p.target, (uint64_t)1000000000), expected);
    plat_thread_join(thread);
}

static void nested_wait(Cpu *c) {
    rt_call(c, wait_fn, 2, (uint64_t)(uintptr_t)&pending, UINT64_MAX);
    __atomic_store_n(&unwound, 1, __ATOMIC_RELEASE);
}

static void host_wait(Cpu *c) {
    plat_event_set(&entered);
    nvnp_nvnSyncWait(c);
}

static void worker(Cpu *c) {
    if (c->x[0]) {
        c->x[1] = c->x[2] = 0;
        c->x[3] = UINT64_MAX;
        rt_svc(c, 0x18, ENTRY);   // WaitSynchronization, no handles
    } else {
        rt_call(c, nested_fn, 0);
    }
    __atomic_store_n(&returned, 1, __ATOMIC_RELEASE);
    rt_svc(c, 0x0a, ENTRY);
}

int rt_linked_modules(RtModule *out, int max) {
    static const uint64_t addr = ENTRY;
    static const GuestFn fn = worker;
    if (!max) return 0;
    *out = (RtModule){"test", ENTRY, 0x10000, &addr, &fn, 1};
    return 1;
}

static uint32_t start(Cpu *c, int kind) {
    c->x[1] = ENTRY;
    c->x[2] = kind;
    c->x[3] = c->sp - (kind + 1) * 0x10000;
    c->x[4] = 42;
    c->x[5] = 1;
    rt_svc(c, 0x08, ENTRY);
    T_EQ_U64(c->x[0], 0);
    uint32_t handle = (uint32_t)c->x[1];
    c->x[0] = handle;
    rt_svc(c, 0x09, ENTRY);
    T_EQ_U64(c->x[0], 0);
    return handle;
}

int main(void) {
    cfg_set("ASYNC_PREEMPT", "0");
    cfg_set("CORE_DEVICE", "none");
    cfg_set("CORE_MANIFEST", "0");
    cfg_set("CORE_PREBUILD", "0");
    cfg_set("CORE_TRANSLATION_CACHE", "0");
    mem_init();
    Cpu *c;
    kern_main_thread(&c);
    plat_event_init(&entered, 1, 0);
    wait_fn = hostfn_register("wait", host_wait);
    nested_fn = hostfn_register("nested_wait", nested_wait);
    hostfn_seal();
    sync_t failed = {.fenced = SYNC_FAILED};
    T_EQ_U64(rt_call(c, wait_fn, 2, (uint64_t)(uintptr_t)&failed, UINT64_MAX), NVN_SYNC_WAIT_RESULT_FAILED);
    T_EQ_U64(rt_call(c, wait_fn, 2, (uint64_t)(uintptr_t)&pending, (uint64_t)0), NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED);
    uint64_t before = plat_now_ns();
    T_EQ_U64(rt_call(c, wait_fn, 2, (uint64_t)(uintptr_t)&pending, (uint64_t)2500000), NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED);
    T_CHECK(plat_now_ns() - before >= 2500000);
    test_publication(c, SYNC_SIGNALED, NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED);
    test_publication(c, SYNC_FAILED, NVN_SYNC_WAIT_RESULT_FAILED);
    plat_event_reset(&entered);
    uint32_t blocked = start(c, 1);
    for (int i = 0; i < 1000 && kern_thread_state(blocked) != KERN_WAIT_SYNC; ++i) plat_sleep_ms(1);
    T_EQ_U64(kern_thread_state(blocked), KERN_WAIT_SYNC);
    start(c, 0);
    T_CHECK(plat_event_wait_ns(&entered, 1000000000));
    T_CHECK(!kern_terminating());
    T_CHECK(kern_begin_exit());
    T_CHECK(kern_terminating());
    T_CHECK(__atomic_load_n(&unwound, __ATOMIC_ACQUIRE));
    T_CHECK(!__atomic_load_n(&returned, __ATOMIC_ACQUIRE));
    duplicate = -1;
    PlatThread *other = plat_thread_new(second_exit, NULL, "duplicate exit");
    if (!other || !plat_thread_join_ns(other, 1000000000)) return 1;
    T_EQ_U64(duplicate, 0);
    int held, peak;
    kern_core_stats(&held, &peak);
    T_EQ_U64(held, 0);
    return T_DONE();
}
