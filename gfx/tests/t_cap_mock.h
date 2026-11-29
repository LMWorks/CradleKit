// SPDX-License-Identifier: GPL-3.0-or-later
// The capture tests' stand-ins for a runtime, a renderer and a game (no GPU, no game data):
//   - MockCpu: a guest CPU context (x registers, v registers) as the runtimes keep one;
//   - Mock: a fake NVN renderer. Its procs log what they receive (normalised: the values a renderer chooses, its
//     handles and GPU addresses, are logged as what they stand for), keep private bytes in the objects (a magic and
//     a pointer to the instance, so a replay that wrote recorded object bytes back is caught) and in the control
//     memory the game hands over, execute submitted recordings by checksumming the vertex memory they bind, and
//     present an image made from those checksums. Two instances differ in their GPU address bias, handle numbering
//     and texture handle encoding, as two renderers would;
//   - the game: a boot (device, pool, command buffers, a static recording made once) and frames that write vertex
//     data, record, submit, acquire, present; a memory callback that adds command memory from inside a draw; an
//     unknown proc; a wait with an unbounded timeout.
// Tests include this once; everything is static.
#pragma once
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cap/cap_int.h"
#include "cradlegfx/cap.h"
#include "platform.h"
#include "t.h"

struct MockCpu {
    uint64_t x[32];
    uint64_t sp;
    uint64_t pad[31];
    uint8_t v[32][16];
};
static const CgCapCpuLayout mock_layout = {0, (uint32_t)offsetof(MockCpu, v), 16};

// ---- the fake renderer
enum {
    P_DEVB_DEFAULTS, P_DEVB_FLAGS, P_DEV_INIT, P_POOLB_DEFAULTS, P_POOLB_DEVICE, P_POOLB_STORAGE, P_POOL_INIT,
    P_POOL_ADDR, P_CMD_INIT, P_CMD_ADD_CMDMEM, P_CMD_ADD_CTRLMEM, P_CMD_SET_CB, P_CMD_BEGIN, P_CMD_END, P_CMD_BIND_VB,
    P_CMD_VIEWPORTS, P_CMD_LINEWIDTH, P_CMD_DRAW, P_QB_DEFAULTS, P_Q_INIT, P_Q_SUBMIT, P_Q_ACQUIRE, P_Q_PRESENT,
    P_SYNC_WAIT, P_DEV_TEXHANDLE, P_CMD_BIND_TEX, P_UNKNOWN, P_COUNT
};
static const char *const mock_names[P_COUNT] = {
    "nvnDeviceBuilderSetDefaults", "nvnDeviceBuilderSetFlags", "nvnDeviceInitialize", "nvnMemoryPoolBuilderSetDefaults",
    "nvnMemoryPoolBuilderSetDevice", "nvnMemoryPoolBuilderSetStorage", "nvnMemoryPoolInitialize",
    "nvnMemoryPoolGetBufferAddress", "nvnCommandBufferInitialize", "nvnCommandBufferAddCommandMemory",
    "nvnCommandBufferAddControlMemory", "nvnCommandBufferSetMemoryCallback", "nvnCommandBufferBeginRecording",
    "nvnCommandBufferEndRecording", "nvnCommandBufferBindVertexBuffers", "nvnCommandBufferSetViewports",
    "nvnCommandBufferSetLineWidth", "nvnCommandBufferDrawArrays", "nvnQueueBuilderSetDefaults", "nvnQueueInitialize",
    "nvnQueueSubmitCommands", "nvnQueueAcquireTexture", "nvnQueuePresentTexture", "nvnSyncWait",
    "nvnDeviceGetTextureHandle", "nvnCommandBufferBindTexture", "nvnMockUnknownThing",
};

#define MOCK_MAGIC 0x4b434f4d4b434f4dull   // "MOCKMOCK"
#define MOCK_IMG_W 16
#define MOCK_IMG_H 8

// A callback stand-in address the replay adapter made: the mock calls fn(user, regs) instead of guest code.
struct MockStandin {
    uint64_t magic;
    CgCapCallbackFn fn;
    void *user;
};

struct Mock {
    const char *name;
    uint64_t gpu_bias, handle_next, tex_xor;
    struct Rec {
        std::vector<std::string> ops;          // what a submit executes
        std::vector<std::pair<uint64_t, uint64_t>> draws;   // vertex memory ranges read at submit
    };
    std::map<uint64_t, Rec> recordings;        // by handle
    std::map<uint64_t, Rec> open;              // by command buffer
    std::map<uint64_t, uint64_t> storage;      // pool object -> storage address
    std::map<uint64_t, uint64_t> storage_size;
    std::map<uint64_t, int64_t> budget;        // command buffer -> command memory left
    std::map<uint64_t, uint64_t> callback;     // command buffer -> callback address
    std::map<uint64_t, std::pair<uint64_t, uint64_t>> ctrl;   // command buffer -> control memory it encoded
    std::vector<std::string> log;
    uint64_t foreign = 0, bad_handle = 0, clobbered = 0, frames = 0, sum = 0;
    std::map<uint32_t, uint64_t> threads;   // OS threads the adapter's calls came on
    // what the replay restored of the GPU state (pool_write, resource_write): key -> FNV of the bytes, in arrival order
    std::vector<std::pair<std::string, uint64_t>> gpu_restored;
    uint64_t calls_before_restore = UINT64_MAX;   // log entries made before the first restore
    PlatRMutex lock;   // a draw calls the game's callback, which calls back in
    uint8_t image[MOCK_IMG_W * MOCK_IMG_H * 4];
};

static Mock *mock_active;   // the instance the procs act on
// The last sequence number t_cap_scope's other thread passed to nvnMockUnknownThing (x0 = 0x77 << 32 | n)
static uint64_t mock_unknown_last;

static inline void mock_logf(Mock *m, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static inline void mock_logf(Mock *m, const char *fmt, ...) {
    char b[512];
    va_list a;
    va_start(a, fmt);
    vsnprintf(b, sizeof b, fmt, a);
    va_end(a);
    m->log.push_back(b);
}

static inline void obj_init(Mock *m, uint64_t obj) {
    uint64_t w[2] = {MOCK_MAGIC, (uint64_t)(uintptr_t)m};
    memcpy((void *)(uintptr_t)obj, w, sizeof w);
}
static inline void obj_check(Mock *m, uint64_t obj) {
    uint64_t w[2];
    memcpy(w, (void *)(uintptr_t)obj, sizeof w);
    if (w[0] != MOCK_MAGIC || w[1] != (uint64_t)(uintptr_t)m) m->foreign++;
}

static inline uint64_t ctrl_pattern(Mock *m, uint64_t i) { return (m->gpu_bias * 31 + i) * 0x9e3779b97f4a7c15ull; }

static inline uint64_t fnv(const void *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 0x100000001b3ull;
    return h;
}

static inline float fl(const MockCpu *c, int i) {
    float f;
    memcpy(&f, c->v[i], 4);
    return f;
}

// Calls guest code at addr: a stand-in the adapter made, or (recording) the game's host function.
static inline void mock_guest_call(uint64_t addr, MockCpu *c) {
    const MockStandin *s = (const MockStandin *)(uintptr_t)addr;
    if (s->magic == MOCK_MAGIC) {
        CgCapRegs r;
        cg_cap_regs_from_ctx(&mock_layout, c, &r);
        s->fn(s->user, &r);
        cg_cap_regs_to_ctx(&mock_layout, c, &r);
        return;
    }
    ((void (*)(void *))(uintptr_t)addr)(c);
}

static inline void mock_dispatch(Mock *m, int p, MockCpu *c) {
    uint64_t *x = c->x;
    switch (p) {
    case P_DEVB_DEFAULTS: case P_POOLB_DEFAULTS: case P_QB_DEFAULTS:
        obj_init(m, x[0]);
        mock_logf(m, "%s %#llx", mock_names[p], (unsigned long long)x[0]);
        break;
    case P_DEVB_FLAGS: case P_POOLB_DEVICE:
        obj_check(m, x[0]);
        mock_logf(m, "%s %#llx %#llx", mock_names[p], (unsigned long long)x[0], (unsigned long long)x[1]);
        break;
    case P_DEV_INIT: case P_Q_INIT: case P_CMD_INIT:
        obj_check(m, x[1]);
        obj_init(m, x[0]);
        mock_logf(m, "%s %#llx %#llx", mock_names[p], (unsigned long long)x[0], (unsigned long long)x[1]);
        x[0] = 1;
        break;
    case P_POOLB_STORAGE: {
        obj_check(m, x[0]);
        uint64_t w[2] = {x[1], x[2]};   // the builder's private bytes hold the storage
        memcpy((void *)(uintptr_t)(x[0] + 16), w, sizeof w);
        mock_logf(m, "%s %#llx %#llx %#llx", mock_names[p], (unsigned long long)x[0], (unsigned long long)x[1],
                  (unsigned long long)x[2]);
        break;
    }
    case P_POOL_INIT: {
        obj_check(m, x[1]);
        uint64_t w[2];
        memcpy(w, (void *)(uintptr_t)(x[1] + 16), sizeof w);
        obj_init(m, x[0]);
        m->storage[x[0]] = w[0], m->storage_size[x[0]] = w[1];
        mock_logf(m, "%s %#llx storage %#llx+%#llx", mock_names[p], (unsigned long long)x[0], (unsigned long long)w[0],
                  (unsigned long long)w[1]);
        x[0] = 1;
        break;
    }
    case P_POOL_ADDR:
        obj_check(m, x[0]);
        mock_logf(m, "%s %#llx", mock_names[p], (unsigned long long)x[0]);
        x[0] = m->storage[x[0]] + m->gpu_bias;
        break;
    case P_CMD_ADD_CMDMEM:
        obj_check(m, x[0]);
        m->budget[x[0]] += (int64_t)x[3];
        mock_logf(m, "%s %#llx pool %#llx +%#llx %#llx", mock_names[p], (unsigned long long)x[0],
                  (unsigned long long)x[1], (unsigned long long)x[2], (unsigned long long)x[3]);
        break;
    case P_CMD_ADD_CTRLMEM: {
        obj_check(m, x[0]);
        for (uint64_t i = 0; i + 8 <= x[2]; i += 8) {   // the driver's own encoding in the memory it was given
            uint64_t v = ctrl_pattern(m, i);
            memcpy((void *)(uintptr_t)(x[1] + i), &v, 8);
        }
        m->ctrl[x[0]] = {x[1], x[2]};
        mock_logf(m, "%s %#llx %#llx %#llx", mock_names[p], (unsigned long long)x[0], (unsigned long long)x[1],
                  (unsigned long long)x[2]);
        break;
    }
    case P_CMD_SET_CB:
        obj_check(m, x[0]);
        m->callback[x[0]] = x[1];
        mock_logf(m, "%s %#llx %s", mock_names[p], (unsigned long long)x[0], x[1] ? "set" : "none");
        break;
    case P_CMD_BEGIN:
        obj_check(m, x[0]);
        m->open[x[0]] = Mock::Rec();
        mock_logf(m, "%s %#llx", mock_names[p], (unsigned long long)x[0]);
        break;
    case P_CMD_END: {
        obj_check(m, x[0]);
        uint64_t h = m->handle_next++;
        m->recordings[h] = m->open[x[0]];
        m->open.erase(x[0]);
        mock_logf(m, "%s %#llx", mock_names[p], (unsigned long long)x[0]);
        x[0] = h;
        break;
    }
    case P_CMD_BIND_VB: {
        obj_check(m, x[0]);
        const uint64_t *r = (const uint64_t *)(uintptr_t)x[3];
        char head[96];
        snprintf(head, sizeof head, "%s %#llx", mock_names[p], (unsigned long long)x[0]);
        std::string s = head;
        for (uint64_t i = 0; i < x[2]; i++) {
            uint64_t storage = r[2 * i] - m->gpu_bias;   // what the address stands for
            char b[64];
            snprintf(b, sizeof b, " %#llx+%#llx", (unsigned long long)storage, (unsigned long long)r[2 * i + 1]);
            s += b;
            m->open[x[0]].draws.push_back({storage, r[2 * i + 1]});
        }
        mock_logf(m, "%s", s.c_str());
        break;
    }
    case P_CMD_VIEWPORTS: {
        obj_check(m, x[0]);
        const float *f = (const float *)(uintptr_t)x[3];
        char head[96];
        snprintf(head, sizeof head, "%s %#llx", mock_names[p], (unsigned long long)x[0]);
        std::string s = head;
        for (uint64_t i = 0; i < x[2] * 4; i++) {
            char b[32];
            snprintf(b, sizeof b, " %g", f[i]);
            s += b;
        }
        mock_logf(m, "%s", s.c_str());
        break;
    }
    case P_CMD_LINEWIDTH:
        obj_check(m, x[0]);
        mock_logf(m, "%s %#llx %g", mock_names[p], (unsigned long long)x[0], fl(c, 0));
        m->open[x[0]].ops.push_back("lw");
        break;
    case P_CMD_DRAW: {
        obj_check(m, x[0]);
        m->budget[x[0]] -= 1024;
        if (m->budget[x[0]] < 0 && m->callback[x[0]]) {   // out of command memory: the game's callback adds some
            MockCpu cb;
            memset(&cb, 0, sizeof cb);
            cb.x[0] = x[0], cb.x[1] = 0, cb.x[2] = 4096, cb.x[3] = 0;
            uint64_t cmd = x[0];
            mock_guest_call(m->callback[cmd], &cb);
        }
        mock_logf(m, "%s %#llx %llu %llu %llu", mock_names[p], (unsigned long long)x[0], (unsigned long long)x[1],
                  (unsigned long long)x[2], (unsigned long long)x[3]);
        m->open[x[0]].ops.push_back("draw");
        break;
    }
    case P_Q_SUBMIT: {
        obj_check(m, x[0]);
        const uint64_t *hs = (const uint64_t *)(uintptr_t)x[2];
        std::string s = mock_names[p];
        for (uint64_t i = 0; i < x[1]; i++) {
            auto it = m->recordings.find(hs[i]);
            if (it == m->recordings.end()) {
                m->bad_handle++;
                if (getenv("CAPDBG")) {
                    fprintf(stderr, "%s: bad handle %#llx; have", m->name, (unsigned long long)hs[i]);
                    for (auto &e : m->recordings) fprintf(stderr, " %#llx", (unsigned long long)e.first);
                    fprintf(stderr, "\n");
                }
                s += " ?";
                continue;
            }
            for (auto &d : it->second.draws) {   // the GPU reads the vertex memory now
                uint64_t h = fnv((const void *)(uintptr_t)d.first, (size_t)d.second);
                m->sum = m->sum * 31 + h;
                char b[48];
                snprintf(b, sizeof b, " %016llx", (unsigned long long)h);
                s += b;
            }
        }
        for (auto &cm : m->ctrl)   // the control memory still holds this driver's encoding
            for (uint64_t i = 0; i + 8 <= cm.second.second; i += 8) {
                uint64_t v;
                memcpy(&v, (const void *)(uintptr_t)(cm.second.first + i), 8);
                if (v != ctrl_pattern(m, i)) {
                    m->clobbered++;
                    break;
                }
            }
        mock_logf(m, "%s", s.c_str());
        break;
    }
    case P_Q_ACQUIRE: {
        obj_check(m, x[0]);
        int idx = (int)(m->frames % 2);
        memcpy((void *)(uintptr_t)x[2], &idx, 4);
        mock_logf(m, "%s", mock_names[p]);   // the index is the renderer's choice
        x[0] = 0;
        break;
    }
    case P_Q_PRESENT:
        obj_check(m, x[0]);
        m->frames++;
        for (int i = 0; i < MOCK_IMG_W * MOCK_IMG_H; i++) {
            uint64_t v = (m->sum + (uint64_t)i * 0x9e3779b97f4a7c15ull) * 0xff51afd7ed558ccdull;
            m->image[i * 4] = (uint8_t)(v >> 56), m->image[i * 4 + 1] = (uint8_t)(v >> 48),
            m->image[i * 4 + 2] = (uint8_t)(v >> 40), m->image[i * 4 + 3] = 255;
        }
        mock_logf(m, "%s %#llx %llu sum %016llx", mock_names[p], (unsigned long long)x[1], (unsigned long long)x[2],
                  (unsigned long long)m->sum);
        m->sum = 0;   // the image is the frame's
        break;
    case P_SYNC_WAIT:
        mock_logf(m, "%s %#llx", mock_names[p], (unsigned long long)x[0]);   // the timeout is capped by the replay
        x[0] = 0;
        break;
    case P_DEV_TEXHANDLE:
        obj_check(m, x[0]);
        mock_logf(m, "%s %llu %llu", mock_names[p], (unsigned long long)x[1], (unsigned long long)x[2]);
        x[0] = ((x[2] << 20) | x[1]) ^ m->tex_xor;
        break;
    case P_CMD_BIND_TEX:
        obj_check(m, x[0]);
        mock_logf(m, "%s %#llx stage %llu slot %llu handle %#llx", mock_names[p], (unsigned long long)x[0],
                  (unsigned long long)x[1], (unsigned long long)x[2], (unsigned long long)(x[3] ^ m->tex_xor));
        break;
    case P_UNKNOWN:
        mock_logf(m, "%s %#llx %#llx %#llx %#llx %#llx %#llx %#llx %#llx %g", mock_names[p], (unsigned long long)x[0],
                  (unsigned long long)x[1], (unsigned long long)x[2], (unsigned long long)x[3], (unsigned long long)x[4],
                  (unsigned long long)x[5], (unsigned long long)x[6], (unsigned long long)x[7], fl(c, 0));
        if (x[0] >> 32 == 0x77) __atomic_store_n(&mock_unknown_last, x[0] & 0xffffffffu, __ATOMIC_SEQ_CST);
        x[0] = 77;
        break;
    }
}

template <int I>
static inline void mock_fn(void *ctx) {
    Mock *m = mock_active;
    plat_rmutex_lock(&m->lock);
    mock_dispatch(m, I, (MockCpu *)ctx);
    plat_rmutex_unlock(&m->lock);
}
typedef void (*MockFn)(void *);
template <int... I>
static const MockFn *mock_fns_of(std::integer_sequence<int, I...>) {
    static const MockFn f[] = {&mock_fn<I>...};
    return f;
}
static const MockFn *mock_fns = mock_fns_of(std::make_integer_sequence<int, P_COUNT>{});

static inline void mock_init(Mock *m, const char *name, uint64_t bias, uint64_t handles, uint64_t tex_xor) {
    m->name = name, m->gpu_bias = bias, m->handle_next = handles, m->tex_xor = tex_xor;
    memset(&m->lock, 0, sizeof m->lock);   // zero is unlocked
}

// The mock as a recorder host: thunks are plain function pointers called with a MockCpu.
static inline uint64_t host_make_proc(void *self, const char *name, void *fn, void *user) {
    (void)self, (void)name, (void)user;
    return (uint64_t)(uintptr_t)fn;
}
static inline int host_read_present(void *self, CgCapImage *img) {
    Mock *m = (Mock *)self;
    *img = CgCapImage{MOCK_IMG_W, MOCK_IMG_H, MOCK_IMG_W * 4, CG_CAP_IMG_RGBA8, m->image};
    return 1;
}

// The mock as a replay adapter.
static inline uint64_t ad_get_proc(void *self, const char *name) {
    (void)self;
    for (int i = 0; i < P_COUNT; i++)
        if (!strcmp(name, mock_names[i])) return (uint64_t)i + 1;
    return 0;
}
static inline void ad_call(void *self, uint64_t proc, CgCapRegs *r) {
    Mock *m = (Mock *)self;
    MockCpu c;
    memset(&c, 0, sizeof c);
    cg_cap_regs_to_ctx(&mock_layout, &c, r);
    plat_rmutex_lock(&m->lock);
    m->threads[plat_thread_id()]++;
    mock_dispatch(m, (int)proc - 1, &c);
    plat_rmutex_unlock(&m->lock);
    cg_cap_regs_from_ctx(&mock_layout, &c, r);
}
static inline uint64_t ad_make_callback(void *self, CgCapCallbackFn fn, void *user) {
    (void)self;
    MockStandin *s = new MockStandin{MOCK_MAGIC, fn, user};
    return (uint64_t)(uintptr_t)s;
}
static inline int ad_read_present(void *self, CgCapImage *img) { return host_read_present(self, img); }
static inline void ad_counters(void *self, CgCapCounters *c) {
    Mock *m = (Mock *)self;
    memset(c, 0, sizeof *c);
    c->draws = m->log.size();
}
static inline void ad_pool_write(void *self, uint64_t pool, uint64_t offset, const void *data, uint64_t n) {
    Mock *m = (Mock *)self;
    if (m->calls_before_restore == UINT64_MAX) m->calls_before_restore = m->log.size();
    char k[64];
    snprintf(k, sizeof k, "pool %#llx+%#llx", (unsigned long long)pool, (unsigned long long)offset);
    m->gpu_restored.emplace_back(k, fnv(data, n));
}
static inline int ad_resource_write(void *self, const void *key, uint32_t key_len, const void *data, uint64_t n) {
    Mock *m = (Mock *)self;
    if (m->calls_before_restore == UINT64_MAX) m->calls_before_restore = m->log.size();
    m->gpu_restored.emplace_back(std::string((const char *)key, key_len), n ? fnv(data, n) : 0);
    return 1;
}
static inline CgCapAdapter mock_adapter(Mock *m) {
    CgCapAdapter a;
    memset(&a, 0, sizeof a);
    a.self = m, a.name = m->name, a.get_proc = ad_get_proc, a.call = ad_call, a.make_callback = ad_make_callback;
    a.read_present = ad_read_present, a.counters = ad_counters;
    a.pool_write = ad_pool_write, a.resource_write = ad_resource_write;
    return a;
}

// ---- the game
struct Game {
    uint64_t proc[P_COUNT];        // what the game got for each name (a thunk while recording)
    uint64_t base;                 // its memory: objects, stack, pool storage, control memory
    uint64_t dev, devb, poolb, pool, qb, queue, cmd, cmd2, win, sync, stack, storage, ctrl;
    uint64_t static_handle, gpu;
    uint64_t frame;
};

static const uint64_t G_OBJ = 0, G_STACK = 0x100000, G_STORAGE = 0x200000, G_CTRL = 0x800000, G_SIZE = 0x1000000;

static inline uint64_t game_call(Game *g, int p, uint64_t x0, uint64_t x1 = 0, uint64_t x2 = 0, uint64_t x3 = 0,
                          uint64_t x4 = 0, float f0 = 0) {
    MockCpu c;
    memset(&c, 0, sizeof c);
    c.x[0] = x0, c.x[1] = x1, c.x[2] = x2, c.x[3] = x3, c.x[4] = x4;
    memcpy(c.v[0], &f0, 4);
    ((void (*)(void *))(uintptr_t)g->proc[p])(&c);
    return c.x[0];
}

static Game *game_cb_game;
// The game's command memory callback (guest code in a real title): adds memory, a call made inside a draw.
static inline void game_mem_cb(void *ctx) {
    MockCpu *c = (MockCpu *)ctx;
    Game *g = game_cb_game;
    static uint64_t next;
    game_call(g, P_CMD_ADD_CMDMEM, c->x[0], g->pool, 0x100000 + (next++ % 16) * 0x1000, 4096);
}

// Asks for every proc by name: the runtime's lookup, wrapping each one in the recorder's thunk when it is armed.
static inline void game_lookup(Game *g, int wrap) {
    for (int i = 0; i < P_COUNT; i++) {
        uint64_t real = (uint64_t)(uintptr_t)mock_fns[i];
        uint64_t t = wrap ? cg_cap_rec_wrap(mock_names[i], real, (void *)mock_fns[i], nullptr) : 0;
        g->proc[i] = t ? t : real;
    }
}

static inline void game_reserve(Game *g) {
    g->base = plat_win_base() + 0x100000000ull;
    T_CHECK(plat_win_reserve(g->base, G_SIZE));
    T_CHECK(plat_win_commit(g->base, G_SIZE, PLAT_WIN_RW, PLAT_WIN_EAGER));
}

static inline void game_boot(Game *g) {
    game_cb_game = g;
    uint64_t o = g->base + G_OBJ;
    g->devb = o + 0x0, g->dev = o + 0x1000, g->poolb = o + 0x5000, g->pool = o + 0x5100, g->qb = o + 0x5300;
    g->queue = o + 0x6000, g->cmd = o + 0x9000, g->cmd2 = o + 0x9200, g->win = o + 0xa000, g->sync = o + 0xa400;
    g->stack = g->base + G_STACK, g->storage = g->base + G_STORAGE, g->ctrl = g->base + G_CTRL;
    game_call(g, P_DEVB_DEFAULTS, g->devb);
    game_call(g, P_DEVB_FLAGS, g->devb, 5);
    T_CHECK(game_call(g, P_DEV_INIT, g->dev, g->devb) == 1);
    game_call(g, P_POOLB_DEFAULTS, g->poolb);
    game_call(g, P_POOLB_DEVICE, g->poolb, g->dev);
    game_call(g, P_POOLB_STORAGE, g->poolb, g->storage, 0x400000);
    T_CHECK(game_call(g, P_POOL_INIT, g->pool, g->poolb) == 1);
    g->gpu = game_call(g, P_POOL_ADDR, g->pool);
    game_call(g, P_QB_DEFAULTS, g->qb);
    game_call(g, P_Q_INIT, g->queue, g->qb);
    game_call(g, P_CMD_INIT, g->cmd, g->dev);
    game_call(g, P_CMD_INIT, g->cmd2, g->dev);
    game_call(g, P_CMD_ADD_CMDMEM, g->cmd, g->pool, 0x300000, 4096);
    game_call(g, P_CMD_ADD_CMDMEM, g->cmd2, g->pool, 0x310000, 8192);
    game_call(g, P_CMD_ADD_CTRLMEM, g->cmd, g->ctrl, 0x1000);
    game_call(g, P_CMD_ADD_CTRLMEM, g->cmd2, g->ctrl + 0x1000, 0x1000);
    game_call(g, P_CMD_SET_CB, g->cmd, (uint64_t)(uintptr_t)&game_mem_cb);
    // Static vertex data and a recording made once, submitted every frame.
    uint8_t *st = (uint8_t *)(uintptr_t)(g->storage + 100 * 4096);
    for (int i = 0; i < 4096; i++) st[i] = (uint8_t)(i * 7 + 3);
    memcpy((void *)(uintptr_t)(g->storage + 101 * 4096), st, 4096);   // the same page twice: stored once
    game_call(g, P_CMD_BEGIN, g->cmd2);
    uint64_t range[2] = {g->gpu + 100 * 4096, 4096};
    memcpy((void *)(uintptr_t)g->stack, range, sizeof range);
    game_call(g, P_CMD_BIND_VB, g->cmd2, 0, 1, g->stack);
    game_call(g, P_CMD_DRAW, g->cmd2, 4, 0, 3);
    g->static_handle = game_call(g, P_CMD_END, g->cmd2);
    g->frame = 0;
}

// One frame: vertex data written into a page of the pool (a different one each frame), a recording, a submit of it and
// the static one, an acquire and a present.
static inline void game_frame(Game *g) {
    uint64_t f = g->frame++;
    uint64_t page = g->storage + (f % 8) * 4096;
    uint8_t *v = (uint8_t *)(uintptr_t)page;
    for (int i = 0; i < 4096; i++) v[i] = (uint8_t)(f * 31 + (uint64_t)i * 13);
    game_call(g, P_CMD_BEGIN, g->cmd);
    uint64_t range[2] = {g->gpu + (f % 8) * 4096, 2048 + (f % 3) * 512};
    memcpy((void *)(uintptr_t)(g->stack + 0x100), range, sizeof range);
    game_call(g, P_CMD_BIND_VB, g->cmd, 0, 1, g->stack + 0x100);
    float vp[8] = {0, 0, 1280, 720, (float)f, 1, 2, 3};
    memcpy((void *)(uintptr_t)(g->stack + 0x200), vp, sizeof vp);
    game_call(g, P_CMD_VIEWPORTS, g->cmd, 0, 2, g->stack + 0x200);
    game_call(g, P_CMD_LINEWIDTH, g->cmd, 0, 0, 0, 0, 1.5f + (float)f);
    uint64_t th = game_call(g, P_DEV_TEXHANDLE, g->dev, f % 5, 2);
    game_call(g, P_CMD_BIND_TEX, g->cmd, 4, 1, th);
    for (int d = 0; d < 3; d++) game_call(g, P_CMD_DRAW, g->cmd, 4, (uint64_t)d, 3);   // the callback runs now and then
    uint64_t h = game_call(g, P_CMD_END, g->cmd);
    uint64_t hs[2] = {h, g->static_handle};
    memcpy((void *)(uintptr_t)(g->stack + 0x300), hs, sizeof hs);
    game_call(g, P_Q_SUBMIT, g->queue, 2, g->stack + 0x300);
    MockCpu c;   // the unknown proc: every register means something only to the renderer
    memset(&c, 0, sizeof c);
    for (int i = 0; i < 8; i++) c.x[i] = 0x1000 * (uint64_t)i + f;
    float fv = 0.25f * (float)f;
    memcpy(c.v[0], &fv, 4);
    ((void (*)(void *))(uintptr_t)g->proc[P_UNKNOWN])(&c);
    game_call(g, P_SYNC_WAIT, g->sync, UINT64_MAX);
    game_call(g, P_Q_ACQUIRE, g->queue, g->win, g->stack + 0x400);
    int idx;
    memcpy(&idx, (void *)(uintptr_t)(g->stack + 0x400), 4);
    game_call(g, P_Q_PRESENT, g->queue, g->win, (uint64_t)idx);
}

// The game's memory as the replay must leave it: everything but the objects and the control memory (renderer-owned).
static inline std::vector<uint8_t> game_memory(const Game *g) {
    std::vector<uint8_t> m((size_t)(G_SIZE - G_STORAGE));
    memcpy(m.data(), (const void *)(uintptr_t)(g->base + G_STORAGE), m.size());
    memset(&m[G_CTRL - G_STORAGE], 0, 0x2000);
    return m;
}

// Wipes the game's memory (as a fresh replay process would have it): decommitted, so it reads zero.
static inline void game_wipe(Game *g) {
    T_CHECK(plat_win_decommit(g->base, G_SIZE));
}

static inline const char *tmp_dir(void) {
    const char *t = getenv("TMPDIR");
    if (!t || !*t) t = getenv("TEMP");
    return t && *t ? t : "/tmp";
}

// The original's entries [from, to) against the replay log's last entries; skip: entries starting with it are left out
// of both (renderer-internal timing, such as when a renderer runs out of command memory).
static inline int log_tail_equal(const std::vector<std::string> &all, size_t from, size_t to, const std::vector<std::string> &rall,
                          const char *skip = nullptr) {
    std::vector<std::string> orig, rep;
    for (size_t i = from; i < to; i++)
        if (!skip || all[i].compare(0, strlen(skip), skip)) orig.push_back(all[i]);
    for (const std::string &e : rall)
        if (!skip || e.compare(0, strlen(skip), skip)) rep.push_back(e);
    from = 0;
    size_t n = orig.size() - from;
    if (rep.size() < n) {
        fprintf(stderr, "replay log has %zu entries, the original's tail %zu\n", rep.size(), n);
        return 0;
    }
    size_t off = rep.size() - n;
    for (size_t i = 0; i < n; i++)
        if (orig[from + i] != rep[off + i]) {
            fprintf(stderr, "log entry %zu differs:\n  original: %s\n  replay:   %s\n", i, orig[from + i].c_str(),
                    rep[off + i].c_str());
            return 0;
        }
    return 1;
}
