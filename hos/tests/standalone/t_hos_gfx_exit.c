// SPDX-License-Identifier: GPL-3.0-or-later
// Offscreen HOS on the real graphics core. Link with the kit, gfx, io and hos
// libraries, the io link dependencies, lift/rt/excl.c and lift/rt/dispatch.c.
#include <stdio.h>

#include "cfg.h"
#include "cradlehos/hos.h"
#include "dispatch.h"
#include "gfx.h"
#include "nvn_api.h"
#include "platform.h"
#include "t.h"

const HosGame hos_game = {.name = "gfx exit test"};
const char rt_game_display[] = "";
int rt_linked_modules(RtModule *out, int max) { (void)out; (void)max; return 0; }

void nvnp_nvnQueueSubmitCommands(Cpu *c);
void nvnp_nvnQueueFenceSync(Cpu *c);
void nvnp_nvnSyncWait(Cpu *c);
extern const GfxBackend gfx_core_backend;

typedef struct {
    uint64_t ticket;
    PlatEvent entered;
    int result;
} Wait;

static void wait_for_ticket(void *arg) {
    Wait *w = arg;
    plat_event_set(&w->entered);
    w->result = gfx_core_backend.fence_wait(w->ticket, UINT64_MAX);
}

static void release_core(void *arg) {
    (void)arg;
    gfx_core_backend.exit_release();
}

int main(void) {
    cfg_set("CORE_DEVICE", "none");
    cfg_set("CORE_MANIFEST", "0");
    cfg_set("CORE_PREBUILD", "0");
    const GfxBackend *b = &gfx_core_backend;
    T_CHECK(gfx_backend() == b);

    // Capture a real nonzero ticket through NVN's queue publication path.
    Cpu cpu = {0};
    queue_t queue = {0};
    sync_t queue_sync = {0};
    cpu.x[0] = (uintptr_t)&queue;
    nvnp_nvnQueueSubmitCommands(&cpu);
    cpu.x[1] = (uintptr_t)&queue_sync;
    nvnp_nvnQueueFenceSync(&cpu);
    T_EQ_U64(__atomic_load_n(&queue_sync.fenced, __ATOMIC_ACQUIRE), SYNC_QUEUED);
    T_EQ_U64(queue_sync.fence, 1);
    cpu.x[0] = (uintptr_t)&queue_sync;
    cpu.x[1] = 0;
    nvnp_nvnSyncWait(&cpu);
    T_EQ_U64(cpu.x[0], NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED);

    // Start the completion thread with a batch carrying a guest effect.
    sync_t command_sync = {0};
    struct {
        op_hdr begin, fence;
        p_fence_sync sync;
        op_hdr end;
    } rec = {
        {OP_BEGIN, sizeof(op_hdr)}, {OP_FENCE_SYNC, sizeof(op_hdr) + sizeof(p_fence_sync)},
        {&command_sync}, {OP_END, sizeof(op_hdr)},
    };
    const uint64_t handle = (uintptr_t)&rec;
    const uint64_t ticket = b->submit(&handle, 1, 0);
    T_EQ_U64(ticket, 2);
    T_CHECK(b->fence_wait(ticket, 1000000000));
    T_EQ_U64(__atomic_load_n(&command_sync.fenced, __ATOMIC_ACQUIRE), SYNC_SIGNALED);

    // An unissued ticket has no signal to wake the waiter. Exit must release it.
    Wait pending = {.ticket = ticket + 1, .result = -1};
    plat_event_init(&pending.entered, 1, 0);
    PlatThread *waiter = plat_thread_new(wait_for_ticket, &pending, "test-fence");
    if (!waiter || !plat_event_wait_ns(&pending.entered, 1000000000)) return 1;
    PlatThread *exit_thread = plat_thread_new(release_core, NULL, "test-exit");
    if (!exit_thread || !plat_thread_join_ns(exit_thread, 1000000000)) return 1;
    if (!plat_thread_join_ns(waiter, 1000000000)) return 1;
    T_EQ_U64(pending.result, 0);
    T_CHECK(b->fence_failed(pending.ticket));
    T_EQ_U64(b->submit(NULL, 0, 0), 0);
    T_EQ_U64(b->fence_done(), 0);
    b->exit_release();
    return T_DONE();
}
