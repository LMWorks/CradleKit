// SPDX-License-Identifier: GPL-3.0-or-later
// Offscreen HOS on the real graphics core. Link with the kit, gfx, io and hos
// libraries, the io link dependencies, lift/rt/excl.c and lift/rt/dispatch.c.
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "cradlegfx/core.h"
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

typedef struct {
    uint32_t blends, attributes;
    CgRecState blend;
    CgVattr attr;
} CapturedBindings;

static void capture_bindings(void *user, const void *key, uint32_t key_len, const void *data, uint64_t bytes) {
    if (key_len != sizeof CG_REC_SAVED_KEY - 1 || memcmp(key, CG_REC_SAVED_KEY, key_len)) return;
    T_CHECK(cg_rec_valid(data, bytes));
    CapturedBindings *out = user;
    const uint8_t *p = data;
    for (size_t offset = 0; offset < bytes;) {
        const CgRecHdr *h = (const CgRecHdr *)(p + offset);
        if (h->op == CG_REC_STATE) {
            const CgRecState *state = (const CgRecState *)(h + 1);
            if (state->kind == CG_STATE_BLEND && state->v[0] == 3) {
                out->blend = *state;
                out->blends++;
            }
        } else if (h->op == CG_REC_VATTR) {
            const CgRecVattr *attrs = (const CgRecVattr *)(h + 1);
            if (attrs->first <= 2 && attrs->first + attrs->n > 2) {
                out->attr = attrs->a[2 - attrs->first];
                out->attributes++;
            }
        }
        offset += h->size;
    }
}

static uint64_t test_state_dedup(const GfxBackend *b) {
    struct {
        op_hdr begin, blend_hdr;
        p_bind_state blend;
        uint32_t pad;
        op_hdr attr_hdr;
        p_bind_vattr attr;
        op_hdr end;
    } cmds = {
        {OP_BEGIN, sizeof(op_hdr)}, {OP_BIND_STATE, sizeof(op_hdr) + sizeof(p_bind_state) + 4},
        {0, {0}}, 0, {OP_BIND_VATTR, sizeof(op_hdr) + sizeof(p_bind_vattr)}, {2, 1, {0}},
        {OP_END, sizeof(op_hdr)}
    };
    const blend_st blend = {.target = 3, .src_rgb = 0x61, .dst_rgb = 1};
    const va_st attr = {.fmt = NVN_FORMAT_RGBA8, .offset = 12, .stream = 5};
    memcpy(cmds.blend.bytes, &blend, sizeof blend);
    memcpy(cmds.attr.st, &attr, sizeof attr);
    const uint64_t handle = (uintptr_t)&cmds;
    const uint64_t first = b->submit(&handle, 1, 0);
    const uint64_t repeated = b->submit(&handle, 1, 0);
    T_CHECK(first && repeated > first && b->fence_wait(repeated, UINT64_MAX));
    CapturedBindings before = {0};
    GfxCapSink sink = {.u = &before, .res = capture_bindings};
    b->cap_snapshot(&sink);
    T_EQ_U64(before.blends, 1);
    T_EQ_U64(before.attributes, 1);
    T_EQ_U64(before.blend.v[1], blend.src_rgb);
    T_EQ_U64(before.attr.stream, attr.stream);

    _Alignas(8) uint8_t bytes[128];
    CgRecWriter writer = {bytes, sizeof bytes, 0, 0};
    CgRecState *state = cg_rec_put(&writer, CG_REC_STATE, sizeof *state);
    *state = before.blend;
    state->v[1] = 2;
    CgRecVattr *v = cg_rec_put(&writer, CG_REC_VATTR, offsetof(CgRecVattr, a) + sizeof(CgVattr));
    v->first = 2, v->n = 1, v->a[0] = before.attr, v->a[0].stream = 1;
    cg_rec_end(&writer);
    T_CHECK(b->cap_resource_write(CG_REC_SAVED_KEY, sizeof CG_REC_SAVED_KEY - 1, bytes, writer.used));
    CapturedBindings restored = {0};
    sink.u = &restored;
    b->cap_snapshot(&sink);
    T_EQ_U64(restored.blend.v[1], 2);
    T_EQ_U64(restored.attr.stream, 1);

    const uint64_t ticket = b->submit(&handle, 1, 0);
    T_CHECK(ticket && b->fence_wait(ticket, UINT64_MAX));
    CapturedBindings after = {0};
    sink.u = &after;
    b->cap_snapshot(&sink);
    T_EQ_U64(after.blends, 1);
    T_EQ_U64(after.attributes, 1);
    T_CHECK(!memcmp(&after.blend, &before.blend, sizeof after.blend));
    T_CHECK(!memcmp(&after.attr, &before.attr, sizeof after.attr));
    return ticket;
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
    const uint64_t last = test_state_dedup(b);
    Wait pending = {.ticket = last + 1, .result = -1};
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
