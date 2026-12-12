// SPDX-License-Identifier: GPL-3.0-or-later
// Offscreen HOS on the real graphics core. Link with the kit, gfx, io and hos
// libraries, the io link dependencies, lift/rt/excl.c and lift/rt/dispatch.c.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#define dup _dup
#define dup2 _dup2
#define close _close
#define fileno _fileno
#define fdopen _fdopen
#else
#include <unistd.h>
#endif

#include "cfg.h"
#include "cradlegfx/core.h"
#include "cradlegfx/shader.h"
#include "cradlehos/hos.h"
#include "dispatch.h"
#include "gfx.h"
#include "gfx_c0.h"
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
void nvnp_nvnCommandBufferInitialize(Cpu *c);
void nvnp_nvnCommandBufferFinalize(Cpu *c);
void nvnp_nvnCommandBufferBeginRecording(Cpu *c);
void nvnp_nvnCommandBufferEndRecording(Cpu *c);
void nvnp_nvnCommandBufferWaitSync(Cpu *c);
void nvnp_nvnCommandBufferCallCommands(Cpu *c);
void nvnp_nvnCommandBufferCopyCommands(Cpu *c);

static uint64_t record_waits(cmd_t *cmd, const sync_t *syncs, unsigned count, uint64_t call) {
    Cpu c = {0};
    c.x[0] = (uintptr_t)cmd;
    nvnp_nvnCommandBufferInitialize(&c);
    cmd->game_size = cmd->ctl_size = 65536;
    c.x[0] = (uintptr_t)cmd;
    nvnp_nvnCommandBufferBeginRecording(&c);
    if (call) {
        c.x[1] = 1;
        c.x[2] = (uintptr_t)&call;
        nvnp_nvnCommandBufferCallCommands(&c);
        nvnp_nvnCommandBufferCopyCommands(&c);
    }
    for (unsigned i = 0; i < count; i++) {
        c.x[0] = (uintptr_t)cmd;
        c.x[1] = (uintptr_t)&syncs[i & 1];
        nvnp_nvnCommandBufferWaitSync(&c);
    }
    c.x[0] = (uintptr_t)cmd;
    nvnp_nvnCommandBufferEndRecording(&c);
    return c.x[0];
}

static void check_wait_index(uint64_t handle, uint64_t target, unsigned indexed, unsigned refs) {
    NvnWaitCounts counts = {0};
    nvn_wait_counts = &counts;
    nvn_submit_prepare(&handle, 1);
    nvn_wait_counts = NULL;
    T_EQ_U64(counts.handles, 1);
    T_EQ_U64(counts.target, target);
    T_EQ_U64(counts.indexed, indexed);
    T_EQ_U64(counts.refs, refs);
    const char *check = getenv("CG_NV_WAIT_INDEX_CHECK");
    if (check && atoi(check)) T_EQ_U64(counts.checked, indexed);
}

static void test_wait_index(uint64_t last) {
    T_CHECK(last > 1);
    const char *opt = getenv("CG_NV_WAIT_INDEX");
    const unsigned indexed = !(opt && atoi(opt) == 0) && !getenv("TEST_WAIT_UNTRACKED");
    sync_t syncs[2] = {
        {.magic = MAGIC('S', 'Y', 'N', 'C'), .fenced = SYNC_QUEUED, .fence = 1},
        {.magic = MAGIC('S', 'Y', 'N', 'C'), .fenced = SYNC_QUEUED, .fence = 1},
    };
    cmd_t child = {0}, parent = {0}, cap = {0}, overflow = {0};
    uint64_t nested = record_waits(&child, syncs, 2, 0);
    uint64_t repeated = record_waits(&parent, syncs, 1, nested);
    uint64_t at_cap = record_waits(&cap, syncs, 32, 0);
    uint64_t over_cap = record_waits(&overflow, syncs, 33, 0);
    check_wait_index(repeated, 1, indexed, indexed ? 5 : 0);
    __atomic_store_n(&syncs[1].fence, last, __ATOMIC_RELEASE);
    check_wait_index(repeated, last, indexed, indexed ? 5 : 0);
    check_wait_index(at_cap, last, indexed, indexed ? 32 : 0);
    check_wait_index(over_cap, last, 0, 0);
    __atomic_store_n(&syncs[1].fenced, SYNC_SIGNALED, __ATOMIC_RELEASE);
    check_wait_index(repeated, 1, indexed, indexed ? 5 : 0);
    cmd_t *order[] = {&parent, &child, &cap, &overflow};
    for (unsigned i = 0; i < sizeof order / sizeof *order; i++) {
        Cpu c = {0};
        c.x[0] = (uintptr_t)order[i];
        nvnp_nvnCommandBufferFinalize(&c);
    }
}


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

static uint8_t *command(uint8_t *at, uint32_t op, const void *payload, size_t size) {
    const op_hdr h = {op, (sizeof h + size + 7) & ~(size_t)7};
    memset(at, 0, h.size);
    memcpy(at, &h, sizeof h);
    if (size) memcpy(at + sizeof h, payload, size);
    return at + h.size;
}

static void restore_graphics_c0(const GfxBackend *b, p_bind_buf storage, uint32_t samples, uint32_t size) {
    p_bind_buf ssbo[16] = {0}, ubo[16] = {0};
    const uint32_t dispatch[3] = {0};
    uint8_t bank[GFX_C0_BYTES];
    ssbo[storage.index] = storage;
    T_CHECK(gfx_c0_fill(bank, storage.stage, ssbo, ubo, dispatch, 0, NULL, NULL, samples, 1));
    _Alignas(8) uint8_t bytes[2 * sizeof(CgRecHdr) + sizeof(CgRecConst) + GFX_C0_GRAPHICS_BYTES];
    CgRecWriter writer = {bytes, sizeof bytes, 0, 0};
    CgRecConst *r = cg_rec_put(&writer, CG_REC_CONST, sizeof *r + size);
    *r = (CgRecConst){.stage = storage.stage, .bank = 0, .size = size};
    memcpy(r + 1, bank, r->size);
    cg_rec_end(&writer);
    T_CHECK(b->cap_resource_write(CG_REC_SAVED_KEY, sizeof CG_REC_SAVED_KEY - 1, bytes, writer.used));
}

static FILE *open_temp_log(char *path, size_t path_size) {
    const char *dir = getenv("TMPDIR");
#ifdef _WIN32
    if (!dir || !*dir) dir = getenv("TEMP");
    if (!dir || !*dir) dir = getenv("TMP");
    if (!dir || !*dir) dir = ".";
#else
    if (!dir || !*dir) dir = "/tmp";
#endif
    const unsigned pid = (unsigned)plat_process_id();
    for (unsigned attempt = 0; attempt < 64; attempt++) {
        const int n = snprintf(path, path_size, "%s/t_hos_gfx_exit_%u_%u.log", dir, pid, attempt);
        if (n <= 0 || (size_t)n >= path_size) return NULL;
#ifdef _WIN32
        const int fd = _open(path, _O_RDWR | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        const int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0600);
#endif
        if (fd >= 0) {
            FILE *f = fdopen(fd, "w+b");
            if (!f) {
                close(fd);
                remove(path);
            }
            return f;
        }
        if (errno != EEXIST) return NULL;
    }
    return NULL;
}

static struct {
    unsigned fs_emits;
    uint32_t fs_size;
    uint8_t fs_bank[GFX_C0_BYTES];
} observed_c0;

static tex_t *reinitialize_on_c0;

static void observe_c0_emit(int stage, const uint8_t *bank, uint32_t size) {
    if (stage != CG_STAGE_FS) return;
    if (reinitialize_on_c0) {
        reinitialize_on_c0->serial = nvn_new_serial();
        reinitialize_on_c0 = NULL;
    }
    observed_c0.fs_emits++;
    observed_c0.fs_size = size;
    if (size <= sizeof observed_c0.fs_bank) memcpy(observed_c0.fs_bank, bank, size);
}

static uint64_t c0_u64(const uint8_t *bank, uint32_t offset) {
    uint64_t v = 0;
    memcpy(&v, bank + offset, sizeof v);
    return v;
}

static uint32_t c0_u32(const uint8_t *bank, uint32_t offset) {
    uint32_t v = 0;
    memcpy(&v, bank + offset, sizeof v);
    return v;
}

static uint64_t test_graphics_banks(const GfxBackend *b) {
    uint32_t ctl[2][CG_SHADER_CONTROL_SIZE / 4] = {{0}};
    uint64_t code[2][(CG_SHADER_HEADER_SIZE + 32) / 8] = {{0}};
    prog_t prog = {.nstage = 2, .serial = 1};
    for (unsigned st = 0; st < 2; st++) {
        ctl[st][0] = 0x98761234, ctl[st][1] = 0xc9;
        ctl[st][0x38 / 4] = ctl[st][0x40 / 4] = ctl[st][0x44 / 4] = sizeof code[st];
        ctl[st][0x54 / 4] = st << 16;
        uint64_t *insn = code[st] + CG_SHADER_HEADER_SIZE / 8;
        code[st][0] = st ? 0x1462 : 0x461;   // Fragment and vertex program headers.
        insn[0] = 0x794d, insn[1] = 7u << 23;   // EXIT
        insn[2] = 0xfffffff000007947ull, insn[3] = 0x0383ffff;   // BRA self
        prog.sd[st].control = (const uint8_t *)ctl[st];
        prog.sd[st].data = (uintptr_t)code[st];
    }
    _Alignas(8) uint8_t cmds[2048];
    const uint64_t handle = (uintptr_t)cmds;
    p_bind_buf ssbo = {CG_STAGE_FS, 1, 0x10000, 4};
    const p_bind_buf slot0_bind = {CG_STAGE_FS, 0, 0x20000, 12};
    p_bind_buf restored_slot1 = {0};
    const p_set_rt rt_1x = {0};
    p_push_const push = {.bytes = 4, .w = {1}};
    const p_draw draw = {.prim = 4, .count = 3, .instances = 1};
    uint64_t ticket = 0;
    char log_path[512];
    FILE *log = open_temp_log(log_path, sizeof log_path);
    T_CHECK(log != NULL);
    if (!log) return b->fence_done();
    const int stderr_fd = fileno(stderr);
    const int saved_stderr = dup(stderr_fd);
    const int redirected = saved_stderr >= 0 && dup2(fileno(log), stderr_fd) >= 0;
    T_CHECK(redirected);
    if (!redirected) {
        fclose(log);
        remove(log_path);
        if (saved_stderr >= 0) close(saved_stderr);
        return b->fence_done();
    }
    memset(&observed_c0, 0, sizeof observed_c0);
    gfx_c0_emit_hook = observe_c0_emit;
    enum { RESTORE_C0 = 9, INVALID_SLOT, BIND_SLOT0, REPAIR_SLOT1, REPEAT_BIND, SET_RT_1X, RESTORE_THEN_1X, SHORT_THEN_1X };
    // Restoring 4x FS C0 with slot 1 = B preserves both slot 1 and 4x sample rows through a draw, invalid bind,
    // binding slot 0 = C, and rebinding slot 1 = A; setting a 1x target (after binds, after restoring a 4x bank,
    // and after restoring a truncated FS bank lacking sample rows) updates the cached sample count and emits 1x rows.
    const unsigned constants[] = {2, 0, 2, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1};
    const unsigned storage[] = {1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0};
    for (unsigned i = 0; i < sizeof constants / sizeof constants[0]; i++) {
        observed_c0.fs_emits = 0;
        uint8_t *at = command(cmds, OP_BEGIN, NULL, 0);
        if (i == 0 || i == 2 || i == 7 || i == 8) {
            const p_bind_program bind = {i == 7 ? NULL : &prog, 1u << (i == 0 ? CG_STAGE_VS : CG_STAGE_FS)};
            at = command(at, OP_BIND_PROGRAM, &bind, sizeof bind);
        }
        if (i == 0) at = command(at, OP_PUSH_CONST, &push, sizeof push);
        if (i == RESTORE_C0 || i == RESTORE_THEN_1X || i == SHORT_THEN_1X) {
            restored_slot1 = ssbo;
            restored_slot1.addr += i == SHORT_THEN_1X ? 32 : 16;
            restore_graphics_c0(b, restored_slot1, 4, i == SHORT_THEN_1X ? 0x530 : GFX_C0_GRAPHICS_BYTES);
        }
        if (i == SET_RT_1X || i == RESTORE_THEN_1X || i == SHORT_THEN_1X)
            at = command(at, OP_SET_RT, &rt_1x, sizeof rt_1x);
        if (storage[i]) {
            if (i == 4) ssbo.size += UINT64_C(1) << 32;   // outside the packed size field
            if (i == 5) ssbo.size++;
            if (i == 6 || i == 7) ssbo.addr += 16;
            p_bind_buf bind = i == BIND_SLOT0 ? slot0_bind : ssbo;
            if (i == INVALID_SLOT) bind.index = 16;
            at = command(at, OP_BIND_SSBO, &bind, sizeof bind);
        }
        at = command(at, OP_DRAW, &draw, sizeof draw);
        if (i == SHORT_THEN_1X) {
            const p_bind_program unbind = {NULL, (1u << CG_STAGE_VS) | (1u << CG_STAGE_FS)};
            at = command(at, OP_BIND_PROGRAM, &unbind, sizeof unbind);
        }
        command(at, OP_END, NULL, 0);
        ticket = b->submit(&handle, 1, 0);
        T_CHECK(ticket && b->fence_wait(ticket, UINT64_MAX));
        if (i == RESTORE_C0 || i == INVALID_SLOT || i == REPEAT_BIND) {
            T_EQ_U64(observed_c0.fs_emits, 0);
        } else if (i == BIND_SLOT0) {
            T_EQ_U64(observed_c0.fs_emits, 1);
            T_EQ_U64(observed_c0.fs_size, GFX_C0_GRAPHICS_BYTES);
            T_EQ_U64(c0_u64(observed_c0.fs_bank, 0x510), slot0_bind.addr);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x518), (uint32_t)slot0_bind.size);
            T_EQ_U64(c0_u64(observed_c0.fs_bank, 0x520), restored_slot1.addr);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x528), (uint32_t)restored_slot1.size);
            T_EQ_U64(observed_c0.fs_bank[0x620], 0x26);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x630), 3);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x634), 2);
        } else if (i == REPAIR_SLOT1) {
            T_EQ_U64(observed_c0.fs_emits, 1);
            T_EQ_U64(observed_c0.fs_size, GFX_C0_GRAPHICS_BYTES);
            T_EQ_U64(c0_u64(observed_c0.fs_bank, 0x510), slot0_bind.addr);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x518), (uint32_t)slot0_bind.size);
            T_EQ_U64(c0_u64(observed_c0.fs_bank, 0x520), ssbo.addr);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x528), (uint32_t)ssbo.size);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x630), 3);
        } else if (i == SET_RT_1X) {
            T_EQ_U64(observed_c0.fs_emits, 1);
            T_EQ_U64(observed_c0.fs_bank[0x620], 0x88);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x630), 0);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x634), 0);
        } else if (i == RESTORE_THEN_1X || i == SHORT_THEN_1X) {
            T_EQ_U64(observed_c0.fs_emits, 1);
            T_EQ_U64(c0_u64(observed_c0.fs_bank, 0x510), 0);
            T_EQ_U64(c0_u64(observed_c0.fs_bank, 0x520), restored_slot1.addr);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x528), (uint32_t)restored_slot1.size);
            T_EQ_U64(observed_c0.fs_bank[0x620], 0x88);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x630), 0);
            T_EQ_U64(c0_u32(observed_c0.fs_bank, 0x634), 0);
        }
        // Print and reset the existing walk counters after each submission.
        __atomic_store_n(&gfx_counters.frames, (i + 1) * 120 - 1, __ATOMIC_RELAXED);
        b->present(NULL, NULL, 0);
    }
    // Compare recorded targets within a submit, then repeat the final binding across a submit boundary.
    const unsigned target_frame = sizeof constants / sizeof constants[0] + 1;
    tex_t color_a = {.serial = nvn_new_serial(), .d = {.width = 32, .height = 32, .samples = 4}};
    tex_t color_b = color_a, depth = color_a;   // Same serial, distinct objects.
    p_set_rt rt = {.n = 1, .color = {&color_a}};
    _Alignas(8) uint8_t rt_commands[8192];
    const uint64_t rt_handle = (uintptr_t)rt_commands;
    uint8_t *at = command(rt_commands, OP_BEGIN, NULL, 0);
    const p_bind_program bind = {&prog, (1u << CG_STAGE_VS) | (1u << CG_STAGE_FS)};
    at = command(at, OP_BIND_PROGRAM, &bind, sizeof bind);
    for (unsigned i = 0; i < 8; ++i) {
        if (i == 1) rt.has_cview[0] = 1, rt.cview[0].set_layers = 1, rt.cview[0].nlayers = 1;
        if (i == 2) rt.cview[0].nlayers = 2;
        if (i == 3) rt.color[0] = &color_b;
        if (i == 4) rt.n = 2;
        if (i == 5) rt.depth = &depth;
        if (i == 6) rt.has_dview = 1, rt.dview.set_levels = 1, rt.dview.nlevels = 1;
        if (i == 7) rt.dview.nlevels = 2;
        at = command(at, OP_SET_RT, &rt, sizeof rt);
        at = command(at, OP_SET_RT, &rt, sizeof rt);
    }
    at = command(at, OP_DRAW, &draw, sizeof draw);
    at = command(at, OP_SET_RT, &rt, sizeof rt);
    at = command(at, OP_SET_RT, &rt, sizeof rt);
    command(at, OP_END, NULL, 0);
    reinitialize_on_c0 = &color_b;
    ticket = b->submit(&rt_handle, 1, 0);
    T_CHECK(ticket && b->fence_wait(ticket, UINT64_MAX));
    T_CHECK(!reinitialize_on_c0 && color_b.serial != color_a.serial);
    reinitialize_on_c0 = NULL;
    __atomic_store_n(&gfx_counters.frames, target_frame * 120 - 1, __ATOMIC_RELAXED);
    b->present(NULL, NULL, 0);

    at = command(rt_commands, OP_BEGIN, NULL, 0);
    at = command(at, OP_SET_RT, &rt, sizeof rt);
    at = command(at, OP_SET_RT, &rt, sizeof rt);
    const p_bind_program unbind = {NULL, (1u << CG_STAGE_VS) | (1u << CG_STAGE_FS)};
    at = command(at, OP_BIND_PROGRAM, &unbind, sizeof unbind);
    command(at, OP_END, NULL, 0);
    ticket = b->submit(&rt_handle, 1, 0);
    T_CHECK(ticket && b->fence_wait(ticket, UINT64_MAX));
    __atomic_store_n(&gfx_counters.frames, (target_frame + 1) * 120 - 1, __ATOMIC_RELAXED);
    b->present(NULL, NULL, 0);

    gfx_c0_emit_hook = NULL;
    fflush(stderr);
    const int restored_stderr = dup2(saved_stderr, stderr_fd);
    T_CHECK(restored_stderr >= 0);
    close(saved_stderr);
    rewind(log);
    unsigned observed_const[sizeof constants / sizeof constants[0]] = {0};
    unsigned observed_ssbo[sizeof storage / sizeof storage[0]] = {0};
    char line[512], op[32];
    unsigned frame, count, observed_rt[2] = {0};
    while (fgets(line, sizeof line, log)) {
        if (sscanf(line, "[host] core: NVN walk through frame %u: %31s %u records", &frame, op, &count) != 3 ||
            !frame || frame % 120) continue;
        if (frame / 120 >= target_frame && frame / 120 <= target_frame + 1 &&
            !strcmp(op, cg_rec_op_name(CG_REC_TARGETS))) observed_rt[frame / 120 - target_frame] = count;
        if (frame / 120 > sizeof constants / sizeof constants[0]) continue;
        if (!strcmp(op, cg_rec_op_name(CG_REC_CONST))) observed_const[frame / 120 - 1] = count;
        if (!strcmp(op, cg_rec_op_name(CG_REC_SSBO))) observed_ssbo[frame / 120 - 1] = count;
    }
    fclose(log);
    remove(log_path);
    T_EQ_U64(observed_rt[0], 9);
    T_EQ_U64(observed_rt[1], 1);
    for (unsigned i = 0; i < sizeof constants / sizeof constants[0]; i++) {
        T_EQ_U64(observed_const[i], constants[i]);
        T_EQ_U64(observed_ssbo[i], storage[i]);
    }
    return ticket;
}

int main(void) {
    T_CHECK(plat_setenv("CG_CORE_SUBMIT_PROFILE", "1"));
    T_CHECK(plat_setenv("CG_VK_PREBUILD_RESIDENCY", "0"));
    cfg_set("CORE_DEVICE", "none");
    if (getenv("TEST_WAIT_UNTRACKED")) cfg_set("CMD_TRACK_FAST", "0");
    cfg_set("CALL_REF", getenv("TEST_WAIT_NO_CALL_REF") ? "0" : "1");
    cfg_set("CORE_MANIFEST", "0");
    cfg_set("CORE_PREBUILD", "0");
    cfg_set("CORE_TRANSLATION_CACHE", "0");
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
    test_state_dedup(b);
    const uint64_t last = test_graphics_banks(b);
    test_wait_index(last);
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
