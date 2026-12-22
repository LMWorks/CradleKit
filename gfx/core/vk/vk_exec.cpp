// SPDX-License-Identifier: GPL-3.0-or-later
// The Vulkan back end's encoder: one batch's schedule into one command buffer. Single-threaded. The state records are
// applied as they come; a draw sets only the dynamic state that changed since the last draw, binds its program's
// shader objects when the program changed, and pushes a stage's descriptors only when that stage's bindings changed
// (descriptor generations). Ordering between passes and transfers is one full barrier each (the plan's starting point:
// relax it to what the game asked for plus range conflicts later).
#include <stdio.h>
#include <stdlib.h>

#include "vk_int.h"
#include "vk_vertex.h"
#include "vk_snapshot.h"
#include <algorithm>
#include <bitset>
#include <span>
#include <atomic>
#include <bit>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "../submit_trace.h"

#ifdef __APPLE__
#include <malloc/malloc.h>
#endif

namespace cg {

// Both the encoder and the snapshot planner follow the same storage handle and virtual mapping.
static uint64_t storage_address(Vk *v, const uint8_t *word, uint32_t &size, uint64_t *guest_addr = nullptr) {
    uint64_t addr;
    memcpy(&addr, word, 8);
    memcpy(&size, word + 8, 4);
    if (addr >> 45) size = (uint32_t)((addr >> 45) << 4), addr = (addr & ((1ull << 45) - 1)) << 4;
    if (guest_addr) *guest_addr = addr;
    if (addr && v->virt && addr - v->virt->lo < v->virt->hi - v->virt->lo)
        addr = vk_mem_virt_resolve(v, addr, &size);
    return addr;
}

const PoolBuf *StorageDescriptorCache::descriptor_pool(Vk *v, int stage, uint32_t slot, uint64_t addr, uint64_t size) {
    if (ubo_desc_pool_gen != v->pool_generation || ubo_desc_virt_gen != v->virt_generation) {
        ubo_desc_pool_gen = v->pool_generation, ubo_desc_virt_gen = v->virt_generation;
        for (auto &row : ubo_desc_pool)
            for (auto &entry : row) entry = {};
    }
    auto &entry = ubo_desc_pool[stage][slot];
    if (entry.covers(addr, size)) return entry.pool;
    CgRange span{};
    const PoolBuf *pool = vk_mem_descriptor_pool(v, addr, size, &span);
    const UboDescPool next{span.addr, span.size, pool};
    if (next.covers(addr, size)) entry = next;
    return pool;
}

const PoolBuf *vk_storage_target(Vk *v, const uint8_t *word, bool fast, bool mirror_plan, StorageDescriptorCache *cache,
                                 VkDescriptorBufferInfo &out, uint64_t &addr, uint32_t &size,
                                 StorageMiss *miss, uint64_t *guest_addr) {
    uint64_t guest, raw0 = 0, bit = 0;
    uint32_t raw1 = 0, slot = 0;
    if (cache) {
        // Cache only the decoded target. The descriptor bytes are read anew at each lookup.
        memcpy(&raw0, word, sizeof raw0);
        memcpy(&raw1, word + sizeof raw0, sizeof raw1);
        slot = (raw0 ^ (raw0 >> 12) ^ (raw0 >> 24) ^ (raw0 >> 42) ^ raw1) & 255;
        bit = 1ull << (slot & 63);
        cache->check_storage_generation(v->pool_generation, v->virt_generation);
        const auto &entry = cache->storage_targets[slot];
        if ((cache->storage_target_valid[slot >> 6] & bit) && entry.raw0 == raw0 && entry.raw1 == raw1) {
            addr = entry.addr, size = entry.size, out = entry.info;
            if (guest_addr) *guest_addr = entry.guest;
            return entry.pool;
        }
    }
    addr = storage_address(v, word, size, &guest);
    if (guest_addr) *guest_addr = guest;
    if (!addr) {
        if (miss) *miss = guest ? StorageMiss::VirtualUnmapped : StorageMiss::NullAddress;
        return nullptr;
    }
    if (mirror_plan) {
        const PoolBuf *pb = vk_mem_find(v, addr, 1);
        if (!pb || !pb->cpu_visible || pb->kind != POOL_COPY || pb->texture_only) return nullptr;
    }
    const PoolBuf *pb = fast ? vk_mem_storage_buf(v, addr, 1) : vk_mem_buf(v, addr, 1);
    if (!pb) {
        if (miss) *miss = StorageMiss::NoBuffer;
        return nullptr;
    }
    const uint64_t align = v->props.limits.minStorageBufferOffsetAlignment ? v->props.limits.minStorageBufferOffsetAlignment : 16;
    const uint64_t off = addr - pb->addr;
    const uint64_t base = (align & (align - 1)) == 0 ? off & ~(align - 1) : off / align * align;
    const uint64_t room = pb->size - base;
    uint64_t want = size ? size + (off - base) : room;   // (a size of 0: to the pool's end)
    if (want > room) want = room;
    if (want > v->props.limits.maxStorageBufferRange) want = v->props.limits.maxStorageBufferRange / 4 * 4;
    out = {pb->buf, base, want};
    if (cache) {
        cache->storage_targets[slot] = {raw0, addr, guest, raw1, size, pb, out};
        cache->storage_target_valid[slot >> 6] |= bit;
    }
    return pb;
}

namespace {

enum {
    D_VIEWPORT = 1 << 0, D_SCISSOR = 1 << 1, D_BLEND_EQ = 1 << 2, D_MASK = 1 << 3, D_DS = 1 << 4, D_POLY = 1 << 5,
    D_STENCIL = 1 << 6, D_VERTEX = 1 << 7, D_TOPOLOGY = 1 << 8, D_MISC = 1 << 9,
    D_BLEND_CONST = 1 << 10, D_ALL = (1 << 11) - 1
};

struct State {
    uint32_t program = 0;
    float vp[16][4];
    int nvp = 1;
    int32_t sc[16][4];
    float dr[16][2];
    uint32_t blend[8][7];          // target, src rgb, dst rgb, src a, dst a, eq rgb, eq a (NVN)
    uint32_t blend_en = 0, logic_op = 3, alpha_func = 8, chmask = 0xffffffffu;
    uint32_t ms[5] = {1, 0, 0, 0, 0};
    uint32_t poly[4] = {0, 1, 2, 0};
    uint32_t ds[12] = {0, 1, 2, 0, 8, 8, 1, 1, 1, 1, 1, 1};
    uint32_t st_vmask[2] = {0xff, 0xff}, st_wmask[2] = {0xff, 0xff}, st_ref[2] = {0, 0};
    float poly_offset[3] = {0, 0, 0}, blend_color[4] = {0, 0, 0, 0};
    int flags[CG_FLAGS] = {0, 0, 1, 0};
    int restart = 0;
    CgVattr va[CG_MAX_VERTEX];
    uint32_t stride[CG_MAX_VERTEX], divisor[CG_MAX_VERTEX];
    CgRange vb[CG_MAX_VERTEX];
    CgRange ubo[CG_STAGES][CG_MAX_UBO];
    uint32_t gen[CG_STAGES];       // bindings of the stage changed
    uint32_t ubo_gen[CG_STAGES][CG_MAX_UBO], inline_gen[CG_STAGES];
    int prim = -1;
    uint32_t cprogram = 0;         // the program dispatches run (CgRecProgram of CG_PROGRAM_COMPUTE)
    // Constant banks given inline (CG_REC_CONST: NVN 1's bank 2, NVN 2 compute's c0), by value (the state carries over
    // batches, the recordings do not); two a stage, bank -1 none
    struct Inline { int32_t bank = -1; uint32_t size = 0; uint8_t data[CG_CONST_MAX]; } cbank[CG_STAGES][2];
    uint32_t inline_mask[CG_STAGES] = {}, inline_empty_mask[CG_STAGES] = {};
};

// A single-sampled image of a resolve's source format (msaa_to_one): kept for the device's life and grown as needed;
// an outgrown one goes once the batches that used it (fence) are done
struct Scratch {
    VkImage img = VK_NULL_HANDLE;
    Alloc a;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0, layers = 0;
    uint64_t fence = 0;
};
struct AttachmentLookups {
    std::vector<uint64_t> prepared, begun;
    std::vector<VkImageView> views;
};

enum PassEnd {
    PASS_BATCH_END = SPLIT_NONE, PASS_TARGETS = SPLIT_TARGETS, PASS_DEP = SPLIT_DEP,
    PASS_FEEDBACK = SPLIT_FEEDBACK, PASS_BARRIER = SPLIT_BARRIER, PASS_OTHER = SPLIT_OTHER,
    PASS_MIRROR, PASS_GS_DRAW, PASS_GS_PRESTEP, PASS_PART_CUT, PASS_BATCH_CLEANUP, PASS_END_COUNT
};
static const char *const pass_end_names[PASS_END_COUNT] = {
    "batch-end", "targets", "dependency", "feedback", "barrier", "other",
    "mirror-publish", "geometry-draw", "geometry-prestep", "command-buffer-cut", "batch-cleanup"
};

struct PassCauseAttachment {
    uint64_t addr, key;
    uint32_t w, h, level, layer, layers, format, samples, slot;
    VkAttachmentLoadOp load;
    VkAttachmentStoreOp store;
    bool operator==(const PassCauseAttachment &) const = default;
};
struct PassCauseHash {
    size_t operator()(const PassCauseAttachment &a) const {
        uint64_t h = a.key;
        for (uint32_t x : {a.slot, a.level, a.layer, a.layers, a.format, (uint32_t)a.load, (uint32_t)a.store})
            h = (h ^ x) * 0x100000001b3ull;
        return (size_t)h;
    }
};

struct PassCauseCounts {
    uint64_t ends = 0, restarts = 0, omitted = 0;
    struct Row {
        uint64_t ends = 0, restarts = 0, batch = 0;
        uint32_t pass = 0;
    };
    std::unordered_map<PassCauseAttachment, Row, PassCauseHash> rows;
};
struct PassCauses {
    PassCauseCounts count[PASS_END_COUNT];
    PassCauseAttachment active[CG_MAX_COLOR + 2];
    uint32_t nactive = 0;
    PassEnd pending = PASS_END_COUNT;
};

// A clear that writes only some channels (clear_rect, clear_in_pass): a triangle over the rectangle, its pixel stage
// writing the push constant's four components. The vertex stage's source:
//   void main() { gl_Position = vec4(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0, 0.0, 1.0); }
// and the pixel stage's, between whose halves goes its component type (float, int or uint, as the target's format):
//   layout(push_constant) uniform P { vec4 v; }; layout(location = 0) out vec4 o; void main() { o = v; }
static const uint32_t CLEAR_VS[] = {
    0x07230203, 0x00010300, 0x0008000b, 0x00000022, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001,
    0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000000,
    0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000011, 0x00030047, 0x0000000b, 0x00000002, 0x00050048,
    0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001,
    0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b,
    0x00000004, 0x00040047, 0x00000011, 0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015,
    0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a,
    0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a, 0x00040020,
    0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e,
    0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000, 0x00040020, 0x00000010, 0x00000001,
    0x0000000e, 0x0004003b, 0x00000010, 0x00000011, 0x00000001, 0x0004002b, 0x0000000e, 0x00000013, 0x00000001,
    0x00020014, 0x00000014, 0x0004002b, 0x00000006, 0x00000016, 0x40400000, 0x0004002b, 0x00000006, 0x00000017,
    0xbf800000, 0x0004002b, 0x0000000e, 0x0000001a, 0x00000002, 0x0004002b, 0x00000006, 0x0000001d, 0x00000000,
    0x0004002b, 0x00000006, 0x0000001e, 0x3f800000, 0x00040020, 0x00000020, 0x00000003, 0x00000007, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000e, 0x00000012,
    0x00000011, 0x000500aa, 0x00000014, 0x00000015, 0x00000012, 0x00000013, 0x000600a9, 0x00000006, 0x00000018,
    0x00000015, 0x00000016, 0x00000017, 0x000500aa, 0x00000014, 0x0000001b, 0x00000012, 0x0000001a, 0x000600a9,
    0x00000006, 0x0000001c, 0x0000001b, 0x00000016, 0x00000017, 0x00070050, 0x00000007, 0x0000001f, 0x00000018,
    0x0000001c, 0x0000001d, 0x0000001e, 0x00050041, 0x00000020, 0x00000021, 0x0000000d, 0x0000000f, 0x0003003e,
    0x00000021, 0x0000001f, 0x000100fd, 0x00010038,
};
static const uint32_t CLEAR_FS_HEAD[] = {
    0x07230203, 0x00010300, 0x00070000, 0x0000000e, 0x00000000, 0x00020011, 0x00000001, 0x0003000e, 0x00000000,
    0x00000001, 0x0006000f, 0x00000004, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00030010, 0x00000001,
    0x00000007, 0x00040047, 0x00000002, 0x0000001e, 0x00000000, 0x00030047, 0x00000003, 0x00000002, 0x00050048,
    0x00000003, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000004, 0x00030021, 0x00000005, 0x00000004,
};
static const uint32_t CLEAR_FS_TAIL[] = {
    0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b,
    0x00000008, 0x00000002, 0x00000003, 0x0003001e, 0x00000003, 0x00000007, 0x00040020, 0x00000009, 0x00000009,
    0x00000003, 0x0004003b, 0x00000009, 0x0000000a, 0x00000009, 0x00050036, 0x00000004, 0x00000001, 0x00000000,
    0x00000005, 0x000200f8, 0x0000000b, 0x0004003d, 0x00000003, 0x0000000c, 0x0000000a, 0x00050051, 0x00000007,
    0x0000000d, 0x0000000c, 0x00000000, 0x0003003e, 0x00000002, 0x0000000d, 0x000100fd, 0x00010038,
};
// What such a clear's pipeline is made for: the pass's attachment formats, the colour attachment cleared (slot), its
// component type (CG_SHADER_TYPE_*) and the channels written. Zeroed before it is filled: its bytes are the key.
struct ClearTargets {
    VkFormat color[CG_MAX_COLOR], depth, stencil;
    uint32_t ncolor, slot, samples, type, mask;
};
struct ClearPipes {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::unordered_map<std::string, VkPipeline> pipes;   // by ClearTargets
};
static uint32_t format_channels(uint32_t f);
static VkPipeline clear_pipeline(Vk *v, ClearPipes &c, const ClearTargets &t);

// What the encoder keeps over batches (Vk::exec_state).
struct ExecState {
    StorageDescriptorCache storage_cache;
    std::vector<uint8_t> refresh_pools;
    std::vector<uint64_t> refresh_pool_ends;
    State s;
    std::unique_ptr<State> mirror_bindings;
    std::vector<Scratch> scratch, retired;
    ClearPipes clear_pipes;
    std::vector<MirrorPublish> mirror_publications, mirror_uploads;
    AttachmentLookups attachment_lookups;
    std::unique_ptr<PassCauses> pass_causes;
    // Layered targets (by the image key of their first attachment): in how many batches they were drawn, the last
    struct Layered { uint32_t batches; uint64_t seq; };
    std::unordered_map<uint64_t, Layered> layered;
};

// A buffer range in the staging ring (the geometry emulation's, a stand-in's); 0 size: none
struct StagingRange { VkBuffer b; VkDeviceSize off, size; };
// The work of one emulated draw: its program's sets and pipelines, its dispatch, its buffers B0-B3 (the staging
// ring's, for this draw alone)
struct GsDraw {
    const CgRecHdr *h = nullptr;   // nullptr: not made before its pass (gs_prestep), drawn the per-draw way
    Program *p = nullptr;
    VkProg *vp = nullptr, *ds = nullptr, *cs = nullptr;
    int prim = 0, lc = 0, standin = 0, store_restart = 0, store_prim = 0;
    VkPipeline store = VK_NULL_HANDLE, drawp = VK_NULL_HANDLE;
    uint32_t groups = 0, I = 1, inst = 0, P = 0;
    StagingRange emu[4] = {};
};

// Larger batches give eager speculative copies more opportunities to serve a reader.
static bool allow_speculative_eager_detile(const Vk *v, const Batch &b) {
    static const size_t min_passes = [] {
        const char *setting = getenv("CG_VK_EAGER_SPECULATIVE_MIN_PASSES");
        return static_cast<size_t>(setting ? std::max(0, atoi(setting)) : 1);
    }();
    return v->strict_import && b.s && b.s->passes.size() >= min_passes;
}

struct PoolSpanCache {
    uint64_t generation = 0, begin = 0, end = 0;
    const PoolBuf *pool = nullptr;

    const PoolBuf *cached(const Vk *v, uint64_t addr, uint64_t size) const {
        if (generation == v->pool_generation && addr >= begin && addr < end && size <= end - addr) return pool;
        return nullptr;
    }

    const PoolBuf *find(Vk *v, uint64_t addr, uint64_t size) {
        if (const PoolBuf *p = cached(v, addr, size); p && p->buf) return p;
        const PoolBuf *p = vk_mem_buf(v, addr, size);
        if (p && p->buf) {
            // A later registration shadows this pool from its base onward.
            const uint64_t limit = p + 1 == v->pools.data() + v->pools.size() ? UINT64_MAX : (p + 1)->addr;
            generation = v->pool_generation, begin = p->addr, end = begin + std::min(p->size, limit - begin);
            pool = p;
        }
        return p;
    }
};

struct BufferBinding {
    VkDescriptorBufferInfo info;
    uint32_t binding;
    VkDescriptorType type;
    bool inline_descriptor;

    bool matches(const BufferBinding &other) const {
        return binding == other.binding && type == other.type && info.buffer == other.info.buffer &&
               info.offset == other.info.offset && info.range == other.info.range;
    }

    VkWriteDescriptorSet write() const {
        return {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, binding, 0, 1, type, nullptr, &info};
    }
};

// A stage's descriptors from its reflection and the bound state.
struct Writes {
    static constexpr uint32_t CAP = 512;
    VkWriteDescriptorSet w[CAP];
    BufferBinding bindings[CAP];
    uint32_t n = 0;
    int bad = 0;   // A binding the shader uses was left unwritten.
    bool compact = false;
    std::vector<const PoolBuf *> import_writes;
    std::vector<CgRange> import_ranges;

    void reset(bool use_compact) { n = 0, bad = 0, compact = use_compact; import_writes.clear(); import_ranges.clear(); }
};

// The emitted payload within one command buffer and bind point, using the same layout.
struct Set0History {
    BufferBinding writes[Writes::CAP];
    VkPipelineLayout layout = VK_NULL_HANDLE;
    const VkProg *program = nullptr;
    uint64_t generation = 0, pool_generation = 0;
    uint32_t count = 0;
    uint16_t stage_begin[CG_STAGES] = {};
    uint16_t stage_count[CG_STAGES] = {};
};

enum : uint32_t {
    WORK_COLOR_WRITE = 1u << 0, WORK_DEPTH_WRITE = 1u << 1, WORK_GFX_READ = 1u << 2, WORK_GFX_SHADER = 1u << 3,
    WORK_COMPUTE = 1u << 4, WORK_INDIRECT = 1u << 5, WORK_TRANSFER = 1u << 6, WORK_ALL = 1u << 7,
};

struct Enc {
    Vk *v;
    ExecState *xs = nullptr;
    PassCauses *causes = nullptr;
    Batch *b;
    VkCommandBuffer cb;
    bool barrier_clean = false;
    uint32_t dirty_work = WORK_ALL;   // A new command buffer can follow untracked work.
    void mark_dirty(uint32_t mask = WORK_ALL) { barrier_clean = false; dirty_work |= mask; }
    VkCommandBuffer work_cb(uint32_t mask = WORK_ALL) { mark_dirty(mask); return cb; }
    State *state_ptr = nullptr;
    State &state() const { return *state_ptr; }
    uint32_t dirty = D_ALL;
    VertexBuffers vertex;
    struct {
        bool valid = false;
        uint32_t na = 0, nb = 0;
        VkVertexInputAttributeDescription2EXT at[CG_MAX_VERTEX]{};
        VkVertexInputBindingDescription2EXT bd[CG_MAX_VERTEX]{};
    } emitted_vertex_input;
    uint32_t vertex_inputs = 0, vertex_streams = 0, vertex_unresolved = 0, vertex_changed = 0;
    uint64_t vertex_pool_generation = 0;
    bool measure_imports = false;
    const std::vector<uint8_t> *import_used = nullptr;
    struct UniformBinding {
        CgRange guest;
        VkDescriptorBufferInfo info;
    };
    UniformBinding uniform_bindings[CG_STAGES][CG_MAX_UBO] = {};
    uint32_t uniform_valid[CG_STAGES] = {};
    uint64_t uniform_pool_generation = 0;
    uint32_t fits_inputs = 0;
    bool fits_valid = false, fits = false;
    bool profile_layout_reset = true, profile_layout_changed = false;
    uint32_t bound_program = 0;
    Program *program_cache[256] = {};
    uint32_t pushed_gen[CG_STAGES];
    uint32_t pushed_ubo_gen[CG_STAGES][CG_MAX_UBO], pushed_inline_gen[CG_STAGES];
    uint32_t pushed_ubo_fallback[CG_STAGES] = {};

    void reset_pushed() {
        memset(pushed_gen, 0, sizeof pushed_gen);
        memset(pushed_ubo_gen, 0, sizeof pushed_ubo_gen);
        memset(pushed_inline_gen, 0, sizeof pushed_inline_gen);
        memset(pushed_ubo_fallback, 0, sizeof pushed_ubo_fallback);
    }

    void remember_pushed(const VkProg *vp, int st) {
        const int ss = vp->state_of[st];
        pushed_gen[st] = state().gen[ss];
        pushed_inline_gen[st] = state().inline_gen[ss];
        memcpy(pushed_ubo_gen[st], state().ubo_gen[ss], sizeof pushed_ubo_gen[st]);
    }

    struct InlineBinding {
        uint64_t flush_gen;
        uint32_t inline_gen;
        int32_t bank;
        uint32_t size;
        VkDescriptorBufferInfo info;
    } inline_bindings[CG_STAGES][2] = {};
    StorageDescriptorCache &storage_cache() const { return xs->storage_cache; }
    std::vector<const PoolBuf *> import_storage_writes[2];
    std::vector<CgRange> import_storage_ranges[2];
    std::vector<const PoolBuf *> stage_storage_writes[CG_STAGES];
    std::vector<CgRange> stage_storage_ranges[CG_STAGES];
    bool storage_inputs_ready = false;
    const VkProg *storage_inputs_program = nullptr;
    IndexPoolSpan ibuf_pool;
    IndexPoolSpan vbuf_pool[CG_MAX_VERTEX]{};
    PoolSpanCache ubo_pool[CG_STAGES][CG_MAX_UBO];
    VkBuffer bound_ibuf = VK_NULL_HANDLE;
    VkDeviceSize bound_ioff = UINT64_MAX;
    VkIndexType bound_itype = VK_INDEX_TYPE_MAX_ENUM;
    VkShaderStageFlags push_const_stages = 0;
    uint32_t push_const_bytes = 0, push_const_limit = 0;
    uint64_t push_const_gpages = 0, push_const_gen = UINT64_MAX;
    VkPipelineLayout push_const_layout = VK_NULL_HANDLE;
    bool const_dynamic_set = false;
    uint64_t emitted_chmask = UINT64_MAX;
    uint32_t emitted_samples = 0;
    uint32_t pass_int_attachments = 0, emitted_int_attachments = UINT32_MAX;
    uint32_t pass_color_fmt[CG_MAX_COLOR] = {};
    uint32_t emitted_dynamic = 0;
    VkViewport emitted_viewport{};
    VkRect2D emitted_scissor{};
    VkBool32 emitted_blend_en[8]{};
    VkColorBlendEquationEXT emitted_blend_eq[8]{};
    float emitted_blend_color[4]{};
    struct PolygonState {
        VkCullModeFlags cull{};
        VkFrontFace front_face{};
        VkPolygonMode mode{};
        VkBool32 bias_enable{};
        float bias[3]{};
    } emitted_poly{};
    struct MiscState {
        VkBool32 raster_discard{}, depth_clamp{}, alpha_to_coverage{};
    } emitted_misc{};
    VkBool32 emitted_restart = VK_FALSE;
    struct StencilOps {
        VkStencilOp fail, pass, depth_fail;
        VkCompareOp compare;
        bool operator==(const StencilOps &) const = default;
    };
    struct DepthStencil {
        bool valid = false;
        VkBool32 depth_test, depth_write, stencil_test;
        VkCompareOp compare;
        StencilOps ops[2];
    } emitted_ds;
    struct StencilMasks {
        bool valid = false;
        uint32_t compare[2], write[2], ref[2];
    } emitted_stencil;
    struct { const VkProg *program = nullptr; uint64_t owners = 0, images = 0, texels = 0; } import_outputs[2];
    uint64_t checked_texel_owners = 0, checked_texel_images = 0, checked_texel_epoch = 0;
    std::vector<uint32_t> import_sampled;
    struct CleanViews {
        const Program *program = nullptr;
        const VkProg *set = nullptr;   // the set the scan read: a geometry-stage program's is its topology's
        uint64_t dirty, writes, write_gen, copy_writes, readback_writes, pools, flush;
        uint32_t gen[CG_STAGES];
        // The recorded conclusion still stands: the same program, the same set of it (another set reads other
        // bindings), and nothing the scan read has changed since.
        bool hit(const Program *p, const VkProg *vp, const Vk *v, const uint32_t *state_gen) const {
            return program == p && set == vp && dirty == v->pool_dirty_gen && writes == v->import_write_epoch &&
                   write_gen == v->import_write_gen && copy_writes == v->copy_gpu_write_epoch &&
                   readback_writes == v->readback_write_epoch && pools == v->pool_generation &&
                   flush == v->flush_gen && !memcmp(gen, state_gen, sizeof gen);
        }
    } clean_views[2][2];
    uint64_t eager_sweep_dirty_gen = 0, eager_sweep_cpu_done = 0;
    uint64_t import_descriptors_seq = 0;
    const VkProg *import_inputs_program = nullptr;
    uint64_t readback_inputs_epoch = 0, readback_descriptors_epoch = 0;
    uint64_t copy_inputs_epoch = 0;
    std::map<uint64_t, std::array<uint8_t, 12>> recovered_descriptors;
    uint64_t import_inputs_epoch = 0;
    uint32_t import_inputs_gen[CG_STAGES] = {};
    int in_pass = 0;
    bool pass_storage_only = false;
    std::vector<MirrorPublish> mirror_publications, mirror_uploads;
    const Pass *pass = nullptr;
    PipeCompactFront *compact_pipe_front = nullptr;
    const Pass *pipe_format_pass = nullptr;
    PipeFormats pipe_pass_formats;
    uint32_t pass_layers = 1;
    int pass_oneshot = 0;          // a layered target drawn in few batches yet (must_draw)
    uint32_t nviewports = 1;       // viewports and scissors set (viewport_count)
    Img *dummy = nullptr;          // 1x1 for unbound texture slots
    VkSampler dummy_sampler = VK_NULL_HANDLE;
    uint64_t unsupported = 0;
    VkPipeline bound_pipe = VK_NULL_HANDLE;   // the pipeline path's
    // GPU-normalized indirect records for the open pass, kept through any command-buffer cuts.
    std::vector<std::pair<const CgRecHdr *, IndirectDraws>> indirect;
    const VkProg *bound_set = nullptr;        // shader objects: the stage set bound
    uint64_t bound_sh_key = 0;                // shader objects: typed pixel variant key bound
    // the geometry emulation's buffers B0-B3 for the draw being made (in the staging ring), 0 size: none
    typedef StagingRange EmuBuf;
    EmuBuf emu[4] = {};
    // The open pass's emulated draws whose steps 1 and 2 were made before it began (gs_prestep), in order; gs_next: the
    // first not drawn yet
    std::vector<GsDraw> gs_pre;
    size_t gs_next = 0;
    int no_query = 0;   // draws outside the game's occlusion queries (gs_prestep's storing draws)
    // Narrow barriers (CgCoreConfig.no_narrow_barriers off): buffer transfers between passes wait only for earlier
    // transfers whose bytes they meet. What the transfers since the last barrier wrote (w 1) and read (w 0):
    struct Pend { uint64_t lo, hi; uint8_t w; } pend[64];
    int npend = 0;
    // A stand-in draw's storage buffers (bank 254; gfx/shader/README.md, "Vertex pulling"): the layout block (0x40)
    // and A_k (0x100 + 16 k); 0 size: none
    EmuBuf pull_layout = {}, pull_a[32] = {};
    // The manifest (manifest.h): the bound state's generation, bumped by every record a pipeline key reads, and the
    // last draw state recorded (a draw records only when one of them changed)
    uint64_t rec_gen = 1, recorded_gen = 0, used_gen = 0;
    uint32_t used_program = 0;
    int used_prim = -1, used_restart = 0;
    uint32_t recorded_prog = 0;
    int recorded_prim = -1, recorded_restart = 0;
    // The descriptor pools' set (CG_SHADER_POOL_SET) as bound at each bind point (graphics, compute), by the layout it
    // was bound with: bound again after a push with another layout (sets of different layouts disturb each other)
    VkPipelineLayout pools_bound[2] = {};
    uint64_t fgen = 0;
    uint32_t part_draws = 0;
    uint32_t access_pass = UINT32_MAX;
    SubmitSample *profile = nullptr;
    Set0History *set0_history = nullptr;
    struct {
        VkBuffer dst = VK_NULL_HANDLE;
        uint64_t generation = 0, lap = 0, barriers = 0;
        uint32_t count = 0;
    } update_group;
    // Dispatches in a row (vk_exec, "Compute barriers"): cs_open, the last item was a dispatch whose barrier after it is
    // still to come; cs_game, the game ordered work since (a barrier record) and the next dispatch waits
    uint8_t cs_open = 0, cs_game = 0;
    uint32_t prof_label = 0, prof_prog = 0;   // the pass profiler's (Vk::prof): the open pass's label, its first program
    uint64_t dispatches = 0, dispatches_skipped = 0, storage_unresolved = 0;
    // where the compute stage's inline bank 0 went at its last push (the staging ring), for an indirect dispatch's
    // counts (CgRecDispatch.ind_c0); VK_NULL_HANDLE: not given inline
    Program *last_texel_base = nullptr, *last_texel_variant = nullptr;
    std::string last_texel_classes;
    const CgRecUpdate *known_upload = nullptr;   // last buffer update, until another GPU writer
    VkBuffer cs_c0_buf = VK_NULL_HANDLE;
    VkDeviceSize cs_c0_off = 0, cs_c0_size = 0;
};

// Only programs published to the pass builder are kept until core destruction.
static Program *encode_program(Enc &e, uint32_t id, SubmitMetric caller) {
    Program *&cached = e.program_cache[id % std::size(e.program_cache)];
    if (cached && cached->id == id) return cached;
    bool retained = false;
    Program *p = programs_get(e.b->progs, id, caller, &retained);
    if (retained) cached = p;
    return p;
}

static void pass_cause_event(Enc &e, PassEnd reason, bool restart) {
    auto &counts = e.causes->count[reason];
    if (restart) counts.restarts++;
    else counts.ends++;
    for (uint32_t i = 0; i < e.causes->nactive; i++) {
        const auto &a = e.causes->active[i];
        auto it = counts.rows.find(a);
        if (it == counts.rows.end()) {
            if (counts.rows.size() == 1024) {
                counts.omitted++;
                continue;
            }
            it = counts.rows.try_emplace(a).first;
            it->second.batch = e.b->fence;
            it->second.pass = e.access_pass;
        }
        if (restart) it->second.restarts++;
        else it->second.ends++;
    }
}

static inline void end_rendering(Enc &e, PassEnd reason) {
    vkCmdEndRendering(e.work_cb(WORK_GFX_READ));
    if (e.causes) {
        pass_cause_event(e, reason, false);
        e.causes->pending = reason >= PASS_MIRROR && reason <= PASS_PART_CUT ? reason : PASS_END_COUNT;
    }
}

static void pass_cause_attachment(Enc &e, uint32_t slot, const Attach &a, const VkRenderingAttachmentInfo &info,
                                  uint32_t layers) {
    if (!info.imageView) return;
    const auto im = e.v->imgs.find(a.key);
    if (im == e.v->imgs.end()) return;
    const Img &img = *im->second;
    VkFormat fmt = a.view.format ? vk_format_dev(e.v, a.view.format) : img.fmt;
    if (fmt == VK_FORMAT_UNDEFINED || img.astc_bw) fmt = img.fmt;
    e.causes->active[e.causes->nactive++] = {
        a.img.addr, a.key, a.w, a.h, a.view.base_level, a.view.base_layer, layers,
        (uint32_t)fmt, std::max(a.img.samples, 1u), slot, info.loadOp, info.storeOp
    };
}

static void count_work(Enc &e) {
    e.part_draws++;
    if (e.profile) {
        e.profile->part_work++;
        for (uint32_t &work : e.profile->cut_work) work++;
    }
}

static void count_prospective_cuts(SubmitSample &profile, bool in_pass) {
    const uint32_t thresholds[] = {240, 512, 1024};
    for (size_t i = 0; i < 3; i++) {
        if (profile.cut_work[i] < thresholds[i] * (in_pass ? 2 : 1)) continue;
        profile.cut_work[i] = 0;
        profile.value[SM_CUT_240 + i]++;
    }
}

static void forget_vertex(Enc &e) {
    if (e.profile) e.profile_layout_reset = true;
    e.vertex.valid = 0;
    e.emitted_vertex_input.valid = false;
    e.fits_valid = false;
    e.dirty |= D_VERTEX;
}

static void reset_bindings(Enc &e) {
    e.mark_dirty(WORK_ALL);
    e.dirty = D_ALL, e.bound_pipe = VK_NULL_HANDLE, e.bound_set = nullptr, e.bound_sh_key = 0, e.bound_program = 0;
    forget_vertex(e);
    e.pools_bound[0] = e.pools_bound[1] = VK_NULL_HANDLE;
    if (e.set0_history) {
        e.set0_history[0].layout = e.set0_history[1].layout = VK_NULL_HANDLE;
        e.set0_history[0].program = e.set0_history[1].program = nullptr;
    }
    e.bound_ibuf = VK_NULL_HANDLE;
    e.bound_ioff = UINT64_MAX;
    e.bound_itype = VK_INDEX_TYPE_MAX_ENUM;
    e.push_const_stages = 0, e.push_const_bytes = 0, e.push_const_gen = UINT64_MAX, e.push_const_layout = VK_NULL_HANDLE;
    e.const_dynamic_set = false;
    e.emitted_chmask = UINT64_MAX;
    e.emitted_samples = 0;
    e.emitted_int_attachments = UINT32_MAX;
    e.emitted_dynamic = 0;
    e.emitted_ds.valid = e.emitted_stencil.valid = false;
    e.storage_inputs_ready = false;
    e.storage_inputs_program = nullptr;
    e.state().prim = -1;
    e.reset_pushed();
}

[[nodiscard]] static bool sync_flush(Enc &e, bool keep_staging = false) {
    if (e.v->flush_gen == e.fgen) return true;
    e.mark_dirty(WORK_ALL);
    e.cb = e.v->cur_cb;   // (a split goes on in another command buffer)
    if (!keep_staging) e.gs_pre.clear(), e.gs_next = 0;
    if (!e.cb) return false;
    e.fgen = e.v->flush_gen;
    e.part_draws = 0;
    reset_bindings(e);   // (pending memory barriers still apply)
    return true;
}

static void checkpoint(Enc &e, Checkpoint kind, uint32_t detail = 0) {
    if (!e.v->checkpoint) return;
    e.mark_dirty(WORK_ALL);
    vk_checkpoint(e.v, kind, detail);
}

static void end_watch(Enc &e) {
    if (!e.v->watch_thread) return;
    e.mark_dirty(WORK_ALL);
    vk_watch_end(e.v);
}

static void barrier(Enc &e) {
    e.npend = 0;
    if (e.v->barrier_elide && e.barrier_clean) {
        e.b->barriers_saved++;
        return;
    }
    const uint32_t work = e.dirty_work;
    if (!e.v->scoped_barriers || !work || (work & WORK_ALL)) {
        vk_barrier_all(e.cb);
    } else {
        VkPipelineStageFlags2 stages = 0;
        VkAccessFlags2 access = 0;
        if (work & (WORK_GFX_READ | WORK_COLOR_WRITE | WORK_DEPTH_WRITE | WORK_GFX_SHADER))
            stages |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
        if (work & WORK_COLOR_WRITE) access |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        if (work & WORK_DEPTH_WRITE) access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        if (work & WORK_GFX_SHADER) access |= VK_ACCESS_2_SHADER_WRITE_BIT;
        if (work & WORK_COMPUTE) {
            stages |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            access |= VK_ACCESS_2_SHADER_WRITE_BIT;
        }
        if (work & WORK_INDIRECT) stages |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        if (work & WORK_TRANSFER) {
            stages |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            access |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
        }
        vk_barrier_scoped(e.cb, stages, access);
    }
    e.b->barriers++;
    e.barrier_clean = true;
    e.dirty_work = 0;
}
static int pend_meets(const Enc &e, uint64_t a, uint64_t n, int write) {
    for (int i = 0; i < e.npend; i++)
        if (a < e.pend[i].hi && e.pend[i].lo < a + n && (write || e.pend[i].w)) return 1;
    return 0;
}
static void pend_add(Enc &e, uint64_t a, uint64_t n, int write) {
    if (!n) return;
    if (e.npend == (int)(sizeof e.pend / sizeof *e.pend)) barrier(e);
    e.pend[e.npend++] = Enc::Pend{a, a + n, (uint8_t)write};
}

const VkBlendFactor blend_factor(uint32_t f) {
    switch (f) {
    case 0x1: return VK_BLEND_FACTOR_ZERO;
    case 0x2: return VK_BLEND_FACTOR_ONE;
    case 0x3: return VK_BLEND_FACTOR_SRC_COLOR;
    case 0x4: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 0x5: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 0x6: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 0x7: return VK_BLEND_FACTOR_DST_ALPHA;
    case 0x8: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 0x9: return VK_BLEND_FACTOR_DST_COLOR;
    case 0xa: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 0xb: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 0x10: return VK_BLEND_FACTOR_SRC1_COLOR;
    case 0x11: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case 0x12: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 0x13: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case 0x61: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 0x62: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 0x63: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 0x64: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default: return VK_BLEND_FACTOR_ONE;
    }
}
VkBlendOp blend_op(uint32_t e) { return e >= 1 && e <= 5 ? (VkBlendOp)(e - 1) : VK_BLEND_OP_ADD; }
VkCompareOp cmp(uint32_t f) { return f >= 1 && f <= 8 ? (VkCompareOp)(f - 1) : VK_COMPARE_OP_ALWAYS; }
VkStencilOp sop(uint32_t o) { return o >= 1 && o <= 8 ? (VkStencilOp)(o - 1) : VK_STENCIL_OP_KEEP; }

VkPrimitiveTopology topology(int p, int *ok) {
    *ok = 1;
    switch (p) {
    case 0: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case 1: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case 3: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case 4: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case 5: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    case 6: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case 10: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
    case 11: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    case 12: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
    case 13: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
    case 14: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    default: *ok = 0; return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;   // line loops, quads, polygons: not yet
    }
}

int topo_class(int prim) {   // NVN primitive -> 0 points, 1 lines, 2 triangles, 3 patches
    return prim == 0 ? 0 : (prim == 1 || prim == 2 || prim == 3 || prim == 10 || prim == 11) ? 1 : prim == 14 ? 3 : 2;
}

void init_state(State &s) {
    for (int i = 0; i < 16; i++) {
        s.vp[i][0] = s.vp[i][1] = 0, s.vp[i][2] = s.vp[i][3] = 1;
        s.sc[i][0] = s.sc[i][1] = 0, s.sc[i][2] = s.sc[i][3] = 0x7fffffff;
        s.dr[i][0] = 0, s.dr[i][1] = 1;
    }
    for (int i = 0; i < 8; i++) {
        uint32_t d[7] = {(uint32_t)i, 2, 1, 2, 1, 1, 1};
        memcpy(s.blend[i], d, sizeof d);
    }
    memset(s.va, 0, sizeof s.va), memset(s.stride, 0, sizeof s.stride), memset(s.divisor, 0, sizeof s.divisor);
    memset(s.vb, 0, sizeof s.vb), memset(s.ubo, 0, sizeof s.ubo);
    for (int st = 0; st < CG_STAGES; ++st) {
        s.gen[st] = s.inline_gen[st] = 1;
        for (uint32_t &g : s.ubo_gen[st]) g = 1;
        s.inline_mask[st] = s.inline_empty_mask[st] = 0;
        for (State::Inline &k : s.cbank[st]) k.bank = -1, k.size = 0;
    }
}

// Draw data (an index, vertex or uniform range) in no pool the core was given: the draw is skipped or reads zeros.
// Logged once per kind, since the only other trace is a counter (a front end that does not give the core every pool
// holding draw data makes whole frames vanish without a word).
void no_pool(Vk *v, const char *what, uint64_t addr) {
    static int told[3];
    const int k = what[0] == 'i' ? 0 : what[0] == 'v' ? 1 : 2;
    if (told[k]++ < 1)
        vk_log(v, "core: %s at %#llx is in no pool the core was given (draws using it are skipped or read zeros; "
               "logged once)", what, (unsigned long long)addr);
}

// a buffer range in the pool copies (materializes lazy PoolBuf on first buffer use)
int buf_of(Vk *v, uint64_t addr, uint64_t size, VkBuffer *b, VkDeviceSize *off) {
    const PoolBuf *p = vk_mem_buf(v, addr, size ? size : 1);
    if (!p) return 0;
    if (v->observe_images) vk_img_observe(v, 1u << IMG_OBS_GPU, addr, size ? size : 1);
    *b = p->buf, *off = addr - p->addr;
    return 1;
}

// The binding state replayed by both the snapshot planner and the encoder.
void apply_bindings(State &s, const CgRecHdr *h, bool dedup_ubo = false) {
    const void *a = h + 1;
    switch (h->op) {
    case CG_REC_PROGRAM:   // (a compute program's binding leaves the draws' bound, and the other way round)
        if (((const CgRecProgram *)a)->stages == CG_PROGRAM_COMPUTE) s.cprogram = ((const CgRecProgram *)a)->program;
        else s.program = ((const CgRecProgram *)a)->program;
        break;
    case CG_REC_VBUF: {
        const CgRecVbuf *r = (const CgRecVbuf *)a;
        if (r->first >= 0 && r->n > 0)
            for (int i = 0; i < r->n && i < CG_MAX_VERTEX && r->first + i < CG_MAX_VERTEX; i++) s.vb[r->first + i] = r->r[i];
        break;
    }
    case CG_REC_UBO: {
        const CgRecBuf *r = (const CgRecBuf *)a;
        if ((unsigned)r->stage < CG_STAGES && (unsigned)r->index < CG_MAX_UBO) {
            CgRange &cur = s.ubo[r->stage][r->index];
            if (!dedup_ubo || cur.addr != r->r.addr || cur.size != r->r.size)
                cur = r->r, s.gen[r->stage]++, s.ubo_gen[r->stage][r->index]++;
        }
        break;
    }
    case CG_REC_CONST: {
        const CgRecConst *k = (const CgRecConst *)a;
        if ((unsigned)k->stage >= CG_STAGES || k->size > CG_CONST_MAX) break;
        State::Inline *slot = &s.cbank[k->stage][0];
        if (slot->bank != k->bank) slot = s.cbank[k->stage][1].bank == k->bank || slot->bank >= 0 ? &s.cbank[k->stage][1] : slot;
        slot->bank = k->bank, slot->size = k->size;
        memcpy(slot->data, k + 1, k->size);
        uint32_t live = 0, empty = 0;
        for (const State::Inline &entry : s.cbank[k->stage]) {
            if ((uint32_t)entry.bank >= 32) continue;
            (entry.size ? live : empty) |= 1u << entry.bank;
        }
        s.inline_mask[k->stage] = live;
        s.inline_empty_mask[k->stage] = empty;
        s.gen[k->stage]++;
        s.inline_gen[k->stage]++;
        break;
    }
    default: break;
    }
}

void apply(Enc &e, const CgRecHdr *h) {
    State &s = e.state();
    const void *a = h + 1;
    switch (h->op) {
    case CG_REC_PROGRAM: {
        const auto *r = (const CgRecProgram *)a;
        uint32_t &bound = r->stages == CG_PROGRAM_COMPUTE ? s.cprogram : s.program;
        if (bound != r->program) {
            bound = r->program;
            ++e.rec_gen;
        }
        break;
    }
    case CG_REC_VIEWPORTS: {
        const CgRecViewports *r = (const CgRecViewports *)a;
        bool changed = false;
        if (r->first >= 0 && r->n > 0)
            for (int i = 0; i < r->n && i < 16 && r->first + i < 16; i++) {
                if (memcmp(s.vp[r->first + i], r->v[i], 16)) {
                    memcpy(s.vp[r->first + i], r->v[i], 16);
                    changed = true;
                }
            }
        if (changed) e.dirty |= D_VIEWPORT;
        break;
    }
    case CG_REC_SCISSORS: {
        const CgRecScissors *r = (const CgRecScissors *)a;
        bool changed = false;
        if (r->first >= 0 && r->n > 0)
            for (int i = 0; i < r->n && i < 16 && r->first + i < 16; i++) {
                if (memcmp(s.sc[r->first + i], r->r[i], 16)) {
                    memcpy(s.sc[r->first + i], r->r[i], 16);
                    changed = true;
                }
            }
        if (changed) e.dirty |= D_SCISSOR;
        break;
    }
    case CG_REC_DEPTH_RANGES: {
        const CgRecDepthRanges *r = (const CgRecDepthRanges *)a;
        bool changed = false;
        if (r->first >= 0 && r->n > 0)
            for (int i = 0; i < r->n && i < 16 && r->first + i < 16; i++) {
                if (memcmp(s.dr[r->first + i], r->r[i], 8)) {
                    memcpy(s.dr[r->first + i], r->r[i], 8);
                    changed = true;
                }
            }
        if (changed) e.dirty |= D_VIEWPORT;
        break;
    }
    case CG_REC_STATE: {
        const CgRecState *r = (const CgRecState *)a;
        switch (r->kind) {
        case CG_STATE_BLEND:
            if (r->v[0] < 8 && memcmp(s.blend[r->v[0]], r->v, 28)) {
                memcpy(s.blend[r->v[0]], r->v, 28);
                e.dirty |= D_BLEND_EQ;
                ++e.rec_gen;
            }
            break;
        case CG_STATE_COLOR:
            if (s.blend_en != r->v[0] || s.logic_op != r->v[1] || s.alpha_func != r->v[2]) {
                s.blend_en = r->v[0], s.logic_op = r->v[1], s.alpha_func = r->v[2];
                e.dirty |= D_BLEND_EQ;
                ++e.rec_gen;
            }
            break;
        case CG_STATE_CHMASK:
            if (s.chmask != r->v[0]) s.chmask = r->v[0], e.dirty |= D_MASK, ++e.rec_gen;
            break;
        case CG_STATE_MS:
            if (memcmp(s.ms, r->v, 20)) memcpy(s.ms, r->v, 20), e.dirty |= D_MISC, ++e.rec_gen;
            break;
        case CG_STATE_POLY:
            if (memcmp(s.poly, r->v, 16)) memcpy(s.poly, r->v, 16), e.dirty |= D_POLY, ++e.rec_gen;
            break;
        case CG_STATE_DS:
            if (memcmp(s.ds, r->v, 48)) memcpy(s.ds, r->v, 48), e.dirty |= D_DS, ++e.rec_gen;
            break;
        default: break;
        }
        break;
    }
    case CG_REC_VATTR: {
        const CgRecVattr *r = (const CgRecVattr *)a;
        bool changed = false;
        if (r->first >= 0 && r->n > 0)
            for (int i = 0; i < r->n && i < CG_MAX_VERTEX && r->first + i < CG_MAX_VERTEX; i++) {
                CgVattr &attr = s.va[r->first + i];
                changed |= attr.format != r->a[i].format ||
                           attr.offset != r->a[i].offset || attr.stream != r->a[i].stream;
                attr = r->a[i];
            }
        if (changed) ++e.rec_gen;
        if (e.profile) {
            e.profile->value[changed ? SM_VATTR_CHANGED : SM_VATTR_SAME]++;
            e.profile_layout_changed |= changed;
        }
        if (changed) {
            e.fits_valid = false;
            e.dirty |= D_VERTEX;
        }
        break;
    }
    case CG_REC_VSTREAM: {
        const CgRecVstream *r = (const CgRecVstream *)a;
        bool changed = false;
        if (r->first >= 0 && r->n > 0)
            for (int i = 0; i < r->n && i < CG_MAX_VERTEX && r->first + i < CG_MAX_VERTEX; i++) {
                const int at = r->first + i;
                changed |= s.stride[at] != r->stride[i] || s.divisor[at] != r->divisor[i];
                s.stride[at] = r->stride[i], s.divisor[at] = r->divisor[i];
            }
        if (changed) ++e.rec_gen;
        if (e.profile) {
            e.profile->value[changed ? SM_VSTREAM_CHANGED : SM_VSTREAM_SAME]++;
            e.profile_layout_changed |= changed;
        }
        if (changed) e.dirty |= D_VERTEX;
        break;
    }
    case CG_REC_VBUF: {
        const auto *r = (const CgRecVbuf *)a;
        uint32_t changed = 0;
        if (r->first >= 0 && r->first < CG_MAX_VERTEX)
            for (int i = 0; i < r->n && r->first + i < CG_MAX_VERTEX; ++i) {
                const int slot = r->first + i;
                auto &bound = s.vb[slot];
                if (bound.addr != r->r[i].addr || bound.size != r->r[i].size) {
                    bound = r->r[i];
                    changed |= 1u << slot;
                }
            }
        e.vertex_changed |= changed;
        break;
    }
    case CG_REC_STENCIL: {
        const CgRecStencil *r = (const CgRecStencil *)a;
        bool changed = false;
        for (int f = 0; f < 2; f++)
            if (r->face >> f & 1) {
                uint32_t *t = r->which == 0 ? s.st_vmask : r->which == 1 ? s.st_wmask : s.st_ref;
                if (t[f] != (uint32_t)r->value) {
                    t[f] = (uint32_t)r->value;
                    changed = true;
                }
            }
        if (changed) e.dirty |= D_STENCIL;
        break;
    }
    case CG_REC_POLY_OFFSET: {
        const CgRecPolyOffset *r = (const CgRecPolyOffset *)a;
        if (s.poly_offset[0] != r->factor || s.poly_offset[1] != r->units || s.poly_offset[2] != r->clamp) {
            s.poly_offset[0] = r->factor, s.poly_offset[1] = r->units, s.poly_offset[2] = r->clamp;
            e.dirty |= D_POLY;
        }
        break;
    }
    case CG_REC_BLEND_COLOR:
        if (memcmp(s.blend_color, ((const CgRecBlendColor *)a)->rgba, 16)) {
            memcpy(s.blend_color, ((const CgRecBlendColor *)a)->rgba, 16);
            e.dirty |= D_BLEND_CONST;
        }
        break;
    case CG_REC_FLAG: {
        const CgRecFlag *r = (const CgRecFlag *)a;
        if ((unsigned)r->flag < CG_FLAGS && s.flags[r->flag] != r->value) {
            s.flags[r->flag] = r->value;
            ++e.rec_gen;
            e.dirty |= r->flag == CG_FLAG_ORIGIN_UPPER_LEFT ? D_VIEWPORT : D_MISC;
        }
        break;
    }
    case CG_REC_PRIM_RESTART:
        if (s.restart != ((const CgRecPrimRestart *)a)->enable) {
            s.restart = ((const CgRecPrimRestart *)a)->enable;
            e.dirty |= D_TOPOLOGY;
            ++e.rec_gen;
        }
        break;
    case CG_REC_UBO: case CG_REC_CONST:
        apply_bindings(s, h, e.v->push_set0_delta || e.v->strict_import);
        break;
    default: break;
    }
}

static void record_dynamic(Enc &e, const Program *p, uint32_t d) {
    Vk *v = e.v;
    VkCommandBuffer cb = e.cb;
    State &s = e.state();
    const uint32_t valid = v->dynamic_diff ? e.emitted_dynamic : 0;
    if (!e.const_dynamic_set) {
        vkCmdSetDepthBoundsTestEnable(cb, VK_FALSE);
        vkCmdSetLineWidth(cb, 1.0f);
        e.const_dynamic_set = true;
    }
    if (d & D_VIEWPORT) {
        VkViewport vps[16];
        const uint32_t n = e.nviewports <= 16 ? e.nviewports : 16;
        for (uint32_t i = 0; i < n; i++) {
            VkViewport &vp = vps[i];
            vp = {s.vp[i][0], s.vp[i][1], s.vp[i][2], s.vp[i][3], s.dr[i][0], s.dr[i][1]};
            if (vp.width <= 0) vp.width = 1;
            if (vp.height == 0) vp.height = 1;
            if (s.flags[CG_FLAG_ORIGIN_UPPER_LEFT]) vp.y += vp.height, vp.height = -vp.height;   // clip +y up, row 0 on top
        }
        if (n != 1 || !(valid & D_VIEWPORT) || memcmp(&e.emitted_viewport, vps, sizeof *vps))
            vkCmdSetViewportWithCount(cb, n, vps);
        if (n == 1) {
            e.emitted_viewport = vps[0];
            e.emitted_dynamic |= D_VIEWPORT;
        } else e.emitted_dynamic &= ~D_VIEWPORT;
    }
    if (d & D_SCISSOR) {
        VkRect2D scs[16];
        const uint32_t n = e.nviewports <= 16 ? e.nviewports : 16;
        for (uint32_t i = 0; i < n; i++) {
            int64_t x = s.sc[i][0], y = s.sc[i][1], w = s.sc[i][2], h = s.sc[i][3];
            if (x < 0) w += x, x = 0;
            if (y < 0) h += y, y = 0;
            if (w < 0) w = 0;
            if (h < 0) h = 0;
            if (x + w > 0x7fffffff) w = 0x7fffffff - x;
            if (y + h > 0x7fffffff) h = 0x7fffffff - y;
            scs[i] = {{(int32_t)x, (int32_t)y}, {(uint32_t)w, (uint32_t)h}};
        }
        if (n != 1 || !(valid & D_SCISSOR) || memcmp(&e.emitted_scissor, scs, sizeof *scs))
            vkCmdSetScissorWithCount(cb, n, scs);
        if (n == 1) {
            e.emitted_scissor = scs[0];
            e.emitted_dynamic |= D_SCISSOR;
        } else e.emitted_dynamic &= ~D_SCISSOR;
    }
    if (d & D_BLEND_EQ) {
        VkBool32 en[8];
        VkColorBlendEquationEXT eq[8];
        const uint32_t ints = e.pass_int_attachments;
        e.emitted_int_attachments = ints;
        if (!(v->statics & PS_BLEND)) {
            for (int i = 0; i < 8; i++) {
                en[i] = (s.blend_en >> i & 1) && !(ints >> i & 1);
                const uint32_t *b = s.blend[i];
                eq[i] = {blend_factor(b[1]), blend_factor(b[2]), blend_op(b[5]), blend_factor(b[3]), blend_factor(b[4]), blend_op(b[6])};
            }
            if (!(valid & D_BLEND_EQ) || memcmp(e.emitted_blend_en, en, sizeof en)) {
                vkCmdSetColorBlendEnableEXT(cb, 0, 8, en);
                memcpy(e.emitted_blend_en, en, sizeof en);
            }
            if (!(valid & D_BLEND_EQ) || memcmp(e.emitted_blend_eq, eq, sizeof eq)) {
                vkCmdSetColorBlendEquationEXT(cb, 0, 8, eq);
                memcpy(e.emitted_blend_eq, eq, sizeof eq);
            }
        }
        if (!v->pipe_mode && !(valid & D_BLEND_EQ)) vkCmdSetLogicOpEnableEXT(cb, VK_FALSE);
        e.emitted_dynamic |= D_BLEND_EQ;
        if (s.alpha_func != 8 && s.alpha_func) e.unsupported++;   // the fixed-function alpha test: not yet
    }
    if ((d & D_BLEND_CONST) &&
        (!(valid & D_BLEND_CONST) || memcmp(e.emitted_blend_color, s.blend_color, sizeof s.blend_color))) {
        vkCmdSetBlendConstants(cb, s.blend_color);
        memcpy(e.emitted_blend_color, s.blend_color, sizeof s.blend_color);
        e.emitted_dynamic |= D_BLEND_CONST;
    }
    if (d & D_MASK) {
        // (within the components the program's pixel stage writes: Vulkan leaves the others undefined, NVN keeps them)
        if (!p) p = encode_program(e, e.state().program, SM_LOOKUP_DYNAMIC);
        const uint32_t chmask = s.chmask & program_colors(p ? &p->sum : nullptr);
        if (chmask != e.emitted_chmask) {
            e.emitted_chmask = chmask;
            VkColorComponentFlags m[8];
            for (int i = 0; i < 8; i++) m[i] = chmask >> (4 * i) & 0xf;
            if (!(v->statics & PS_WRITE_MASK)) vkCmdSetColorWriteMaskEXT(cb, 0, 8, m);
        }
    }
    if (d & D_DS) {
        static const int no_depth = getenv("CG_DIAG_NO_DEPTH") != nullptr;   // (diagnosis: depth tests off)
        const Enc::DepthStencil next{true, no_depth ? 0u : s.ds[0], s.ds[1], s.ds[3], cmp(s.ds[2]),
            {{sop(s.ds[6]), sop(s.ds[8]), sop(s.ds[7]), cmp(s.ds[4])},
             {sop(s.ds[9]), sop(s.ds[11]), sop(s.ds[10]), cmp(s.ds[5])}}};
        auto &last = e.emitted_ds;
        if (!last.valid || last.depth_test != next.depth_test) vkCmdSetDepthTestEnable(cb, next.depth_test);
        if (!last.valid || last.depth_write != next.depth_write) vkCmdSetDepthWriteEnable(cb, next.depth_write);
        if (!last.valid || last.compare != next.compare) vkCmdSetDepthCompareOp(cb, next.compare);
        if (!last.valid || last.stencil_test != next.stencil_test) vkCmdSetStencilTestEnable(cb, next.stencil_test);
        for (int f = 0; f < 2; ++f) {
            const auto &op = next.ops[f];
            if (!last.valid || last.ops[f] != op)
                vkCmdSetStencilOp(cb, f ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT,
                                  op.fail, op.pass, op.depth_fail, op.compare);
        }
        last = next;
    }
    if (d & D_STENCIL) {
        auto &last = e.emitted_stencil;
        for (int f = 0; f < 2; f++) {
            VkStencilFaceFlags face = f ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT;
            if (!last.valid || last.compare[f] != s.st_vmask[f]) vkCmdSetStencilCompareMask(cb, face, s.st_vmask[f]);
            if (!last.valid || last.write[f] != s.st_wmask[f]) vkCmdSetStencilWriteMask(cb, face, s.st_wmask[f]);
            if (!last.valid || last.ref[f] != s.st_ref[f]) vkCmdSetStencilReference(cb, face, s.st_ref[f]);
            last.compare[f] = s.st_vmask[f], last.write[f] = s.st_wmask[f], last.ref[f] = s.st_ref[f];
        }
        last.valid = true;
    }
    if (d & D_POLY) {
        const uint32_t bit = s.poly[2] == 0 ? 1 : s.poly[2] == 1 ? 2 : 4;
        const Enc::PolygonState next{
            s.poly[0] & 3u, s.poly[1] ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE,
            bit == 1 ? VK_POLYGON_MODE_POINT : bit == 2 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL,
            (s.poly[3] & bit) ? VK_TRUE : VK_FALSE, {s.poly_offset[1], s.poly_offset[2], s.poly_offset[0]}};
        auto &last = e.emitted_poly;
        const bool first = !(valid & D_POLY);
        if (first || next.cull != last.cull) vkCmdSetCullMode(cb, next.cull);
        if (first || next.front_face != last.front_face) vkCmdSetFrontFace(cb, next.front_face);
        if (!(v->statics & PS_POLYGON) && (first || next.mode != last.mode)) vkCmdSetPolygonModeEXT(cb, next.mode);
        if (first || next.bias_enable != last.bias_enable) vkCmdSetDepthBiasEnable(cb, next.bias_enable);
        if (first || memcmp(next.bias, last.bias, sizeof next.bias))
            vkCmdSetDepthBias(cb, next.bias[0], next.bias[1], next.bias[2]);
        last = next;
        e.emitted_dynamic |= D_POLY;
    }
    if (d & D_MISC) {
        const Enc::MiscState next{s.flags[CG_FLAG_RASTER_DISCARD] ? VK_TRUE : VK_FALSE,
                                  s.flags[CG_FLAG_DEPTH_CLAMP] ? VK_TRUE : VK_FALSE, s.ms[2] ? VK_TRUE : VK_FALSE};
        auto &last = e.emitted_misc;
        const bool first = !(valid & D_MISC);
        if (first || next.raster_discard != last.raster_discard) vkCmdSetRasterizerDiscardEnable(cb, next.raster_discard);
        if (!(v->statics & PS_DEPTH_CLAMP) && (first || next.depth_clamp != last.depth_clamp))
            vkCmdSetDepthClampEnableEXT(cb, next.depth_clamp);
        const uint32_t samples = e.pass && e.pass->ncolor && e.pass->has_color[0] && e.pass->color[0].img.samples > 1
                                     ? e.pass->color[0].img.samples
                                     : e.pass && e.pass->has_depth && e.pass->depth.img.samples > 1 ? e.pass->depth.img.samples : 1;
        if (!(v->statics & PS_SAMPLES) && (first || samples != e.emitted_samples)) {
            vkCmdSetRasterizationSamplesEXT(cb, (VkSampleCountFlagBits)samples);
            const VkSampleMask mask[] = {0xffffffffu, 0xffffffffu};
            vkCmdSetSampleMaskEXT(cb, (VkSampleCountFlagBits)samples, mask);
        }
        if (!(v->statics & PS_A2C) && (first || next.alpha_to_coverage != last.alpha_to_coverage))
            vkCmdSetAlphaToCoverageEnableEXT(cb, next.alpha_to_coverage);
        e.emitted_samples = samples;
        last = next;
        e.emitted_dynamic |= D_MISC;
    }
    if (d & D_TOPOLOGY) {
        const VkBool32 restart = s.restart ? VK_TRUE : VK_FALSE;
        if (!(valid & D_TOPOLOGY) || restart != e.emitted_restart) vkCmdSetPrimitiveRestartEnable(cb, restart);
        e.emitted_restart = restart;
        e.emitted_dynamic |= D_TOPOLOGY;
    }
}

inline void set_dynamic(Enc &e, const Program *p = nullptr) {
    constexpr uint32_t groups = D_VIEWPORT | D_SCISSOR | D_BLEND_EQ | D_BLEND_CONST | D_MASK |
                                D_DS | D_STENCIL | D_POLY | D_MISC | D_TOPOLOGY;
    const uint32_t d = e.dirty & groups;
    if (e.const_dynamic_set && !d) return;
    record_dynamic(e, p, d);
    e.dirty &= ~groups;
}

// The vertex input a draw of program p needs fits the device: every attribute location the vertex stage reads below
// maxVertexInputAttributes, every stream they come from below maxVertexInputBindings (NVN has 32 of each with the
// core's CG_MAX_VERTEX; Metal-based drivers typically 31). 0: the draw is skipped (an attribute dropped would leave
// an input the stage reads without a description, which Vulkan leaves undefined)
bool check_vertex_fits(Enc &e, const Program *p) {
    const State &s = e.state();
    const uint32_t inputs = p->sum.st[CG_STAGE_VS].inputs;
    const uint32_t na = e.v->props.limits.maxVertexInputAttributes, nb = e.v->props.limits.maxVertexInputBindings;
    for (uint32_t i = 0; i < CG_MAX_VERTEX; i++) {
        if (!(inputs >> i & 1)) continue;
        const int bad_loc = i >= na, bad_stream = s.va[i].format && s.va[i].stream < CG_MAX_VERTEX && s.va[i].stream >= nb;
        if (!bad_loc && !bad_stream) continue;
        static int told;
        if (!told++)
            vk_log(e.v, "core: draw skipped: program %u reads attribute %u (stream %u), the device has %u attributes and %u "
                   "streams (logged once)", p->id, i, s.va[i].stream, na, nb);
        return 0;
    }
    return 1;
}

bool vertex_fits(Enc &e, const Program *p) {
    const uint32_t inputs = p->sum.st[CG_STAGE_VS].inputs;
    if (!e.fits_valid || e.fits_inputs != inputs) {
        e.fits = check_vertex_fits(e, p);
        e.fits_inputs = inputs;
        e.fits_valid = true;
    }
    return e.fits;
}

void set_vertex_layout(Enc &e, uint32_t inputs) {
    submit_count(SM_VERTEX_LAYOUTS);
    const State &s = e.state();
    VkVertexInputAttributeDescription2EXT at[CG_MAX_VERTEX];
    VkVertexInputBindingDescription2EXT bd[CG_MAX_VERTEX];
    uint32_t na = 0, nb = 0, streams = 0;
    for (uint32_t m = inputs; m; m &= m - 1) {
        const uint32_t i = std::countr_zero(m);
        if (!s.va[i].format || s.va[i].stream >= CG_MAX_VERTEX) continue;
        if (i >= e.v->props.limits.maxVertexInputAttributes || s.va[i].stream >= e.v->props.limits.maxVertexInputBindings) {
            e.unsupported++;   // (vertex_fits skipped such a draw already)
            continue;
        }
        VkFormat f = vk_vertex_format(s.va[i].format);
        if (f == VK_FORMAT_UNDEFINED) {
            e.unsupported++;
            continue;
        }
        at[na++] = {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, i, s.va[i].stream, f, s.va[i].offset};
        streams |= 1u << s.va[i].stream;
    }
    for (uint32_t m = streams; m; m &= m - 1) {
        const uint32_t i = std::countr_zero(m);
        // (a divisor above 1 needs the device's divisor feature; without it the stream advances every instance)
        uint32_t div = s.divisor[i] > 1 && !e.v->has_divisor ? 1 : s.divisor[i] ? s.divisor[i] : 1;
        bd[nb++] = {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, i, s.stride[i],
                    s.divisor[i] ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX, div};
    }
    e.vertex_inputs = inputs;
    e.vertex_streams = streams;
    if (e.v->statics & PS_VERTEX) return;   // (in the pipeline)
    auto &last = e.emitted_vertex_input;
    if (e.v->dynamic_diff) {
        const auto same_attribute = [](const auto &a, const auto &b) {
            return a.location == b.location && a.binding == b.binding && a.format == b.format && a.offset == b.offset;
        };
        const auto same_binding = [](const auto &a, const auto &b) {
            return a.binding == b.binding && a.stride == b.stride && a.inputRate == b.inputRate && a.divisor == b.divisor;
        };
        if (last.valid && last.na == na && last.nb == nb &&
            std::equal(at, at + na, last.at, same_attribute) && std::equal(bd, bd + nb, last.bd, same_binding)) return;
        std::copy_n(at, na, last.at);
        std::copy_n(bd, nb, last.bd);
        last.na = na, last.nb = nb, last.valid = true;
    }
    vkCmdSetVertexInputEXT(e.cb, nb, bd, na, at);
}

static void empty_vertex_input(Enc &e) {
    e.emitted_vertex_input.valid = false;
    if (!(e.v->statics & PS_VERTEX)) vkCmdSetVertexInputEXT(e.cb, 0, nullptr, 0, nullptr);
}

// An empty NVN range supplies no vertex data, including when its address is nonzero.
const PoolBuf *vertex_pool(Vk *v, const CgRange &r) {
    return r.size ? vk_mem_buf(v, r.addr, 1) : nullptr;
}

void bind_vertex_buffers(Enc &e, uint32_t resolve) {
    uint32_t changed = 0;
    e.vertex_unresolved &= ~resolve;
    for (uint32_t streams = resolve; streams; streams &= streams - 1) {
        const uint32_t i = std::countr_zero(streams);
        const CgRange &r = e.state().vb[i];
        // Cut the range at the end of the backing buffer.
        const PoolBuf *pb = r.size ? e.vbuf_pool[i].find(e.v, r.addr, 1) : nullptr;
        if (!pb && r.size) {
            e.vertex_unresolved |= 1u << i;
            if (r.addr) no_pool(e.v, "vertex stream", r.addr);
        }
        const VkDeviceSize off = pb ? r.addr - pb->addr : 0;
        const VkDeviceSize size = pb ? std::min(r.size, pb->size - off) : 65536;
        const bool needs_bind = e.vertex.update(i, pb ? pb->buf : e.v->zero, off, size);
        if (needs_bind) changed |= 1u << i;
    }
    if (e.profile) {
        e.profile->value[SM_VERTEX_RESOLVED] += std::popcount(resolve);
        e.profile->value[SM_VERTEX_CHANGED] += std::popcount(changed);
    }
    // Only a stream of the current layout whose binding resolved and is still emitted may be bridged.
    const uint32_t bridge = e.vertex_streams & ~e.vertex_unresolved;
    e.vertex.bind(changed, true, [&](uint32_t first, uint32_t count, const VkBuffer *buffers,
                                    const VkDeviceSize *offsets, const VkDeviceSize *sizes) {
        vkCmdBindVertexBuffers2(e.cb, first, count, buffers, offsets, sizes, nullptr);
        if (e.profile) e.profile->value[SM_VERTEX_BINDS]++;
    }, bridge);
}

void set_vertex(Enc &e, const Program *p) {
    const uint32_t inputs = p->sum.st[CG_STAGE_VS].inputs;
    const bool layout = (e.dirty & D_VERTEX) || e.vertex_inputs != inputs;
    if (layout) {
        if (e.profile) {
            const SubmitMetric cause = e.profile_layout_reset ? SM_LAYOUT_RESET
                : e.vertex_inputs != inputs ? SM_LAYOUT_INPUTS
                : e.profile_layout_changed ? SM_LAYOUT_CHANGED
                : (e.dirty & D_VERTEX) ? SM_LAYOUT_IDENTICAL : SM_LAYOUT_VBUF_ONLY;
            e.profile->value[cause]++;
            e.profile_layout_reset = e.profile_layout_changed = false;
        }
        set_vertex_layout(e, inputs);
    }
    // A failed lookup may become usable on a later draw with the same bindings.
    if (e.vertex_pool_generation != e.v->pool_generation) {
        e.vertex_pool_generation = e.v->pool_generation;
        e.vertex.valid = 0;
    }
    const uint32_t resolve = e.vertex_streams & (e.vertex_changed | ~e.vertex.valid | e.vertex_unresolved);
    e.vertex_changed &= ~resolve;
    if (resolve) bind_vertex_buffers(e, resolve);
    e.dirty &= ~(uint32_t)D_VERTEX;
}

uint8_t *emu_alloc(Enc &e, uint64_t n, Enc::EmuBuf *out, int zero, SubmitMetric caller);
std::vector<uint64_t> trace_storage;   // (diagnosis: storage buffers a traced frame's stages read, their GPU bytes logged)

// The bytes a stage's bank is given inline (CG_REC_CONST), NULL none
const State::Inline *inline_bank(const State &s, int ss, uint32_t bank) {
    // A zero-size binding still takes precedence for storage and handle reads.
    if (bank < 32 && !((s.inline_mask[ss] | s.inline_empty_mask[ss]) & (1u << bank))) return nullptr;
    for (const State::Inline &k : s.cbank[ss])
        if (k.bank >= 0 && (uint32_t)k.bank == bank) return &k;
    return nullptr;
}

const State::Inline *inline_bank(const Enc &e, int ss, uint32_t bank) { return inline_bank(e.state(), ss, bank); }

// Only use bytes known to match the bound GPU data. A CPU-visible mirror can be stale.
template<bool Strict>
static const uint8_t *texel_word(Enc &e, const StageBin &bin, int stage, uint32_t bank, uint32_t offset,
                                 const CgRecDispatch *dispatch, uint64_t *ubo_word = nullptr,
                                 bool allow_updated = true) {
    ImportFetchScope timing(Strict ? e.b : nullptr, IF_FETCH_TEXEL);
    const uint64_t end = (uint64_t)offset + 4;
    if (bank == 1 && bin.c1_size)
        return end <= bin.c1_size ? bin.code.data() + bin.c1_off + offset : nullptr;
    if (const auto *k = inline_bank(e, stage, bank); k && k->size) {
        if (dispatch && dispatch->ind && dispatch->ind_c0 > 0 && stage == CG_STAGE_CS && bank == 0 &&
            end > (uint32_t)dispatch->ind_c0 && offset < (uint64_t)dispatch->ind_c0 + 12) return nullptr;
        const uint32_t used = bank < 18 && bin.refl ? bin.refl->constant_buffer_sizes[bank] : 0;
        return end <= k->size && (!used || end <= ((used + 15) & ~15u)) ? k->data + offset : nullptr;
    }
    if ((e.known_upload || ubo_word) && bank >= 3 && bank - 3 < CG_MAX_UBO) {
        const auto &range = e.state().ubo[stage][bank - 3];
        if (end > range.size || end > e.v->props.limits.maxUniformBufferRange || offset > UINT64_MAX - range.addr)
            return nullptr;
        const uint64_t addr = range.addr + offset;
        const PoolBuf *pool = e.ubo_pool[stage][bank - 3].cached(e.v, range.addr, range.size);
        if (!pool) pool = vk_mem_find(e.v, range.addr, range.size);
        if (!pool || !pool->buf || (range.addr - pool->addr) % e.v->props.limits.minUniformBufferOffsetAlignment)
            return nullptr;
        if (ubo_word) *ubo_word = addr;
        if (allow_updated && e.known_upload) {
            const auto &u = *e.known_upload;
            if (addr >= u.dst && u.size >= 4 && addr - u.dst <= u.size - 4 && vk_mem_find(e.v, u.dst, u.size) == pool)
                return reinterpret_cast<const uint8_t*>(&u + 1) + (addr - u.dst);
        }
        if (ubo_word) {
            if constexpr (Strict) {
                if (!allow_updated || e.v->encode_bytes || pool->kind != POOL_IMPORTED ||
                    !vk_mem_import_word_ready(e.v, *pool, addr)) return nullptr;
                return reinterpret_cast<const uint8_t *>(uintptr_t(addr));
            }
            if (vk_mem_copy_cpu_stale(*pool, addr, 4)) return nullptr;
            const uint8_t *word = vk_mem_mirror_uniform_word(e.v, *pool, addr);
            if (word) ++e.v->mirror_texel_uniform_hits;
            else ++e.v->mirror_texel_uniform_misses;
            return word;
        }
    }
    return nullptr;
}

template<bool Strict>
static Program *texel_program(Enc &e, Program *base, const CgRecDispatch *dispatch = nullptr) {
    if (base->texel_slots.empty()) return base;
    static thread_local std::string classes;
    classes.clear();
    bool resolved = false;
    for (const TexelSlot &slot : base->texel_slots) {
        const auto &bin = base->st[slot.stage];
        const uint8_t *word = texel_word<Strict>(e, bin, slot.stage, slot.bank, slot.offset, dispatch);
        if (Strict && word) e.b->import_count(IF_HANDLE_READS);
        uint8_t type = 0;
        if (word) {
            uint32_t id;
            memcpy(&id, word, 4);
            submit_count(SM_HANDLE_WORDS);
            id &= 0xfffff;
            if (id < e.v->texel_classes.size()) type = e.v->texel_classes[id];
        }
        classes.push_back(static_cast<char>(type));
        resolved |= type != 0;
    }
    if (!resolved) return base;
    if (e.last_texel_base == base && e.last_texel_classes == classes) return e.last_texel_variant;
    e.last_texel_base = base;
    e.last_texel_classes = classes;
    e.last_texel_variant = programs_texel_variant(e.b->progs, base, classes);
    return e.last_texel_variant;
}

static const PoolBuf *ubo_descriptor_pool(Enc &e, int stage, uint32_t slot, uint64_t addr, uint64_t size) {
    return e.storage_cache().descriptor_pool(e.v, stage, slot, addr, size);
}

// Resolve the storage address and descriptor range from the same banks for planning and binding.
template<bool Strict>
static const PoolBuf *storage_binding(Vk *v, const State &s, int ss, const CgShaderResource &res,
                                      VkDescriptorBufferInfo &out, uint64_t &addr, uint32_t &size, bool mirror_plan,
                                      StorageMiss *miss = nullptr, uint64_t *guest_addr = nullptr,
                                      Enc *encoder = nullptr, const VkProg *vp = nullptr) {
    ImportFetchScope timing(Strict ? v->batch : nullptr, IF_FETCH_STORAGE_BIND);
    if (Strict && encoder && encoder->storage_inputs_program != vp) encoder->storage_inputs_ready = false;
    const State::Inline *k = inline_bank(s, ss, res.bank);
    const uint8_t *word = nullptr;
    const PoolBuf *source = nullptr;
    uint64_t source_addr = 0;
    const uint64_t need = (uint64_t)res.offset + 12;
    auto missing = [&](StorageMiss reason) -> const PoolBuf * {
        if (miss) *miss = reason;
        return nullptr;
    };
    if (k) {
        if (need > k->size) return missing(StorageMiss::ShortBank);
        word = k->data + res.offset;
    } else if (res.bank >= 3 && res.bank - 3 < CG_MAX_UBO) {
        // The bound uniform bank holds the address and size as the CPU supplies them.
        const CgRange &u = s.ubo[ss][res.bank - 3];
        if (!u.size) return missing(StorageMiss::MissingBank);
        if (need > u.size || need > UINT64_MAX - u.addr) return missing(StorageMiss::ShortBank);
        source_addr = u.addr + res.offset;
        if (encoder)
            source = ubo_descriptor_pool(*encoder, ss, res.bank - 3, source_addr, 12);
        else
            source = Strict ? vk_mem_descriptor_pool(v, source_addr, 12) : vk_mem_find(v, source_addr, 12);
        if (!source || !source->cpu_visible || (mirror_plan && vk_mem_copy_cpu_stale(*source, source_addr, 12)))
            return missing(StorageMiss::UnreadableBank);
        if (encoder && !encoder->recovered_descriptors.empty()) {
            const auto it = encoder->recovered_descriptors.find(source_addr);
            if (it != encoder->recovered_descriptors.end()) {
                word = it->second.data();
                if constexpr (Strict) encoder->b->import_count(IF_DESCRIPTOR_CACHE_HITS);
            }
        }
    } else {
        return missing(StorageMiss::UnsupportedBank);
    }
    const bool cache = encoder && !mirror_plan && !v->observe_images &&
                       !v->watch_thread && !encoder->b->trace;
    uint8_t raw[12];
    {
        const bool live = Strict && !word && !v->encode_bytes;
        ImportDetailScope fetch(live ? v->batch : nullptr, IF_STORAGE_FETCH, true);
        if (!word) {
            if (Strict && encoder && encoder->storage_inputs_ready && encoder->storage_inputs_program == vp &&
                source && source->kind != POOL_COPY)
                word = (const uint8_t *)(uintptr_t)source_addr;
            else
                word = vk_encode_bytes(v, source_addr, 12, source);
        }
        if (!word) return missing(StorageMiss::UnreadableBank);
        memcpy(raw, word, sizeof raw);
        if constexpr (Strict) {
            if (live && v->batch) v->batch->import_count(IF_STORAGE_LIVE_READS);
            if (encoder) {
                encoder->b->import_count(IF_DESCRIPTOR_READS);
                if (k) encoder->b->import_count(IF_DESCRIPTOR_INLINE);
            }
        }
    }
    const bool fast_pool = Strict ? v->fast_descriptor_inputs : cache;
    return vk_storage_target(v, raw, fast_pool, mirror_plan,
                             cache ? &encoder->storage_cache() : nullptr, out, addr, size, miss, guest_addr);
}

// An empty span means the write may reach the full bound descriptor.
static std::span<const CgRange> bounded_storage_write(const MirrorStageWrites &stage,
                                                      const MirrorBindingWrite &write, uint64_t size) {
    if (stage.complete && !write.whole && !write.ranges.empty() &&
        write.ranges.back().addr + write.ranges.back().size <= size) return write.ranges;
    return {};
}

static void publish_storage(Vk *v, const PoolBuf &pool, const VkDescriptorBufferInfo &bound, uint32_t size,
                            const CgShaderResource &res, const MirrorStageWrites &stage, const MirrorBindingWrite *write, int slot,
                            const Program *program, std::vector<MirrorPublish> &publications, bool recording) {
    if (pool.kind != POOL_COPY || (!write && (stage.complete || !(res.flags & CG_SHADER_RES_WRITTEN)))) return;
    const uint64_t base = pool.addr + bound.offset;
    if (const auto ranges = write ? bounded_storage_write(stage, *write, bound.range) : std::span<const CgRange>{};
        !ranges.empty()) {
        for (const CgRange &range : ranges) {
            if (recording) vk_mem_copy_gpu_written(v, pool, base + range.addr, range.size);
            vk_mem_gpu_written(v, pool, base + range.addr, range.size, publications,
                               {MW_STORAGE_BOUNDED, program, slot, res.binding});
        }
        return;
    }
    if (recording) vk_mem_copy_gpu_written(v, pool, base, bound.range);
    vk_mem_gpu_written(v, pool, base, bound.range, publications,
                       {size ? MW_STORAGE : MW_STORAGE_END, program, slot, res.binding});
}

template<bool Strict>
static int storage_from_inline(Enc &e, int ss, const CgShaderResource &res, VkDescriptorBufferInfo *out,
                               const Program *program, const VkProg *vp, int slot, const VkProg::BindingMeta &meta,
                               StorageMiss &miss, uint64_t &guest_addr, Writes &wr) {
    uint64_t addr;
    uint32_t size;
    const PoolBuf *pb = storage_binding<Strict>(e.v, e.state(), ss, res, *out, addr, size, false, &miss, &guest_addr, &e, vp);
    if (!pb) return 0;
    const uint64_t base = out->offset, want = out->range;
    if (e.v->observe_images) vk_img_observe(e.v, 1u << IMG_OBS_GPU, pb->addr + base, want);
    const auto &writes = vp->mirror_stage[slot];
    if (pb->kind != POOL_COPY && meta.writable) {
        if (!e.v->track_import_ranges()) wr.import_writes.push_back(pb);
        else {
            const auto ranges = meta.write ? bounded_storage_write(writes, *meta.write, want) : std::span<const CgRange>{};
            if (ranges.empty()) {
                wr.import_writes.push_back(pb);
                wr.import_ranges.push_back({pb->addr + base, want});
            } else for (const CgRange &range : ranges) {
                wr.import_writes.push_back(pb);
                wr.import_ranges.push_back({pb->addr + base + range.addr, range.size});
            }
        }
    }
    publish_storage(e.v, *pb, *out, size, res, writes, meta.write, slot, program, e.mirror_publications, true);
    if (e.v->watch_thread && (res.flags & CG_SHADER_RES_WRITTEN))
        vk_watch_write(e.v, *pb, WatchWriteKind::Shader, base, want, addr, e.access_pass,
                       ss == CG_STAGE_CS ? (uint32_t)e.dispatches : 0, program->id, res.binding);
    if (e.b->trace && trace_storage.size() < 16) trace_storage.push_back(addr);
    if (e.b->trace) {
        vk_log(e.v, "core:   storage c%u+%#x: %#llx (%u bytes) -> pool %#llx +%#llx, %llu bytes", res.bank, res.offset,
               (unsigned long long)addr, size, (unsigned long long)pb->addr, (unsigned long long)base, (unsigned long long)want);
        if (pb->cpu_visible) {   // (its first words as the CPU has them)
            const uint32_t *wv = (const uint32_t *)(uintptr_t)addr;
            int up = 0;
            for (uint64_t pg = addr & ~4095ull; pg < addr + 65536; pg += 4096) up += e.v->traced_pages.count(pg) != 0;
            vk_log(e.v, "core:     %d of its first 16 pages went up at this batch's start", up);
            vk_log(e.v, "core:     cpu words: %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x", wv[0], wv[1], wv[2],
                   wv[3], wv[4], wv[5], wv[6], wv[7], wv[8], wv[9], wv[10], wv[11]);
        }
    }
    return 1;
}

// Collect the changed writes while retaining the full list for a cold or unsupported layout.
static uint32_t record_set0(Enc &e, const VkProg *vp, VkPipelineBindPoint at, const Writes &wr,
                            VkWriteDescriptorSet *delta = nullptr) {
    Set0History &last = e.set0_history[at == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0];
    const bool compatible = last.layout == vp->layout && last.generation == e.v->flush_gen;
    bool filter = delta && compatible && last.count == wr.n;
    uint32_t repeated = 0, changed = 0;
    for (uint32_t i = 0; i < wr.n; i++) {
        const BufferBinding &next = wr.bindings[i];
        if (compatible && i < last.count && last.writes[i].matches(next)) {
            last.writes[i].inline_descriptor = next.inline_descriptor;
            ++repeated;
            continue;
        }
        if (filter) {
            filter = last.writes[i].binding == next.binding && last.writes[i].type == next.type;
            if (filter) delta[changed++] = wr.compact ? next.write() : wr.w[i];
        }
        last.writes[i] = next;
    }
    if (delta && wr.compact && !filter)
        for (uint32_t i = 0; i < wr.n; ++i) delta[i] = wr.bindings[i].write();
    const bool identical = compatible && repeated == wr.n && last.count == wr.n;
    last.layout = wr.n ? vp->layout : VK_NULL_HANDLE;
    last.generation = e.v->flush_gen;
    last.pool_generation = e.v->pool_generation;
    last.count = wr.n;
    if (e.profile && wr.n) {
        uint64_t *counts = e.profile->value;
        if (vp->use_desc_set) {
            counts[SM_ALLOC_SETS]++;
            counts[SM_ALLOC_WRITES] += wr.n;
            counts[SM_ALLOC_REPEATED] += repeated;
            counts[SM_ALLOC_IDENTICAL] += identical;
        } else {
            counts[SM_PUSH_SETS]++;
            counts[SM_PUSH_WRITES] += wr.n;
            counts[SM_PUSH_REPEATED] += repeated;
            counts[SM_PUSH_ELIDABLE] += identical;
        }
    }
    return filter ? changed : wr.n;
}

template<bool Strict>
void push_stage(Enc &e, const Program *p, const VkProg *vp, int st, Writes &wr,
                std::bitset<Writes::CAP> *retained = nullptr, const BufferBinding *previous = nullptr) {
    ImportDetailScope timing(Strict ? e.b : nullptr, IF_DESC_PREP_RECORD, true);
    Vk *v = e.v;
    (void)p;
    const StageBin &sb = *vp->bin[st];
    const CgShaderReflection *r = sb.refl;
    const int ss = vp->state_of[st];   // whose bindings (the emulation's slots read the geometry stage's)
    uint32_t &n = wr.n;
    const bool same_inline = retained && !v->observe_images && e.pushed_inline_gen[st] == e.state().inline_gen[ss];
    const bool inline_storage = wr.compact && ss == st && st != CG_STAGE_CS && !v->observe_images &&
                                !v->watch_thread && !e.b->trace && e.recovered_descriptors.empty();
    // Vulkan guarantees a power-of-two uniform buffer offset alignment.
    uint64_t maxu = v->props.limits.maxUniformBufferRange, align = v->props.limits.minUniformBufferOffsetAlignment;
    for (uint32_t i = 0; i < r->resource_count; i++) {
        if (n >= Writes::CAP) {
            wr.bad = 1;
            break;
        }
        const CgShaderResource &res = r->resources[i];
        BufferBinding &x = wr.bindings[n];
        VkDescriptorBufferInfo &info = x.info;
        const auto &meta = vp->binding_meta[st][i];
        x.inline_descriptor = false;
        if (res.kind == CG_SHADER_RES_UNIFORM) {
            const uint32_t bank = res.bank;
            const State::Inline *k = inline_bank(e, ss, bank);
            if (retained && !v->observe_images && ((bank == 1 && vp->c1 && sb.c1_size) ||
                (same_inline && st != CG_STAGE_CS && bank < 18 && k && k->size && previous[n].inline_descriptor) ||
                (bank >= 3 && bank - 3 < CG_MAX_UBO && !(e.pushed_ubo_fallback[st] & (1u << (bank - 3))) &&
                 same_inline && e.pushed_ubo_gen[st][bank - 3] == e.state().ubo_gen[ss][bank - 3] && !k))) {
                retained->set(n);
                ++n;
                continue;
            }
            VkDescriptorBufferInfo &b = info;
            b = {v->zero, 0, 65536 < maxu ? 65536 : maxu};
            if (bank == 1 && vp->c1 && sb.c1_size) {
                b = {vp->c1, vp->c1_off[st], sb.c1_size};
            } else if (k && k->size) {   // given inline (CG_REC_CONST): its bytes through the staging ring, those the
                // stage reads (its reflection's used size: a graphics stage's c0 is mostly tables it never reads)
                uint64_t ua = align < 16 ? 16 : align, so;
                uint32_t size = k->size;
                if (bank < 18 && r->constant_buffer_sizes[bank] && r->constant_buffer_sizes[bank] < size)
                    size = std::min(k->size, (r->constant_buffer_sizes[bank] + 15) & ~15u);
                auto &cache = e.inline_bindings[ss][k - e.state().cbank[ss]];
                const uint32_t generation = e.state().inline_gen[ss];
                const bool reuse = wr.compact;
                if (reuse && cache.size == size && cache.bank == k->bank && cache.inline_gen == generation &&
                    cache.flush_gen == v->flush_gen) {
                    b = cache.info;
                } else {
                    uint8_t *m = vk_staging(v, size + ua, &so, SM_STAGE_INLINE);
                    if (!m && (!v->cur_cb || !sb.answers.empty() || vp->mirror_texel_writes)) { wr.bad = 1; return; }
                    if (m) {
                        uint64_t at = (so + ua - 1) & ~(ua - 1);
                        memcpy(m + (at - so), k->data, size);
                        b = {v->staging, at, size};
                        if (reuse) cache = {v->flush_gen, generation, k->bank, size, b};
                    }
                }
                x.inline_descriptor = b.buffer == v->staging;
                if (st == CG_STAGE_CS && bank == 0 && b.buffer == v->staging)
                    e.cs_c0_buf = b.buffer, e.cs_c0_off = b.offset, e.cs_c0_size = (uint32_t)b.range;
            } else if (bank >= 3 && bank - 3 < CG_MAX_UBO) {
                const uint32_t index = bank - 3, bit = 1u << index;
                const CgRange &u = e.state().ubo[ss][index];
                e.pushed_ubo_fallback[st] &= ~bit;
                if (wr.compact && e.uniform_pool_generation != v->pool_generation) {
                    e.uniform_pool_generation = v->pool_generation;
                    memset(e.uniform_valid, 0, sizeof e.uniform_valid);
                }
                auto &cached = e.uniform_bindings[ss][index];
                if (wr.compact && !v->observe_images && (e.uniform_valid[ss] & bit) &&
                    cached.guest.addr == u.addr && cached.guest.size == u.size) {
                    b = cached.info;
                } else if (const PoolBuf *pb = u.size ? e.ubo_pool[ss][index].find(v, u.addr, u.size) : nullptr;
                           pb && pb->buf) {
                    if (v->observe_images) vk_img_observe(v, 1u << IMG_OBS_GPU, u.addr, u.size);
                    const VkDeviceSize off = u.addr - pb->addr;
                    if (off & (align - 1)) {
                        e.unsupported++;
                        e.pushed_ubo_fallback[st] |= bit;
                    } else {
                        b = {pb->buf, off, u.size < maxu ? u.size : maxu};
                        if (wr.compact) cached = {u, b}, e.uniform_valid[ss] |= bit;
                    }
                } else if (u.size) {
                    no_pool(v, "uniform buffer", u.addr);
                    e.pushed_ubo_fallback[st] |= bit;
                }
            }
            x.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        } else if (res.kind == CG_SHADER_RES_STORAGE && res.bank == 254 && res.offset % 16 == 0 && res.offset / 16 < 4 &&
                   e.emu[res.offset / 16].size) {   // the geometry emulation's B0-B3
            const Enc::EmuBuf &eb = e.emu[res.offset / 16];
            info = {eb.b, eb.off, eb.size};
            x.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        } else if (res.kind == CG_SHADER_RES_STORAGE && res.bank == 254 &&
                   (res.offset == 0x40 ? e.pull_layout.size != 0
                                       : res.offset >= 0x100 && res.offset % 16 == 0 && (res.offset - 0x100) / 16 < 32 &&
                                             e.pull_a[(res.offset - 0x100) / 16].size)) {   // a stand-in's (pull_bind)
            const Enc::EmuBuf &eb = res.offset == 0x40 ? e.pull_layout : e.pull_a[(res.offset - 0x100) / 16];
            info = {eb.b, eb.off, eb.size};
            x.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        } else if (res.kind == CG_SHADER_RES_STORAGE) {
            // A storage descriptor whose address is in the stage's constant bank.
            x.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            const bool inline_readonly = inline_storage && meta.readonly && !meta.writable &&
                                         res.bank < 18 && inline_bank(e, ss, res.bank);
            if (same_inline && inline_readonly && previous[n].inline_descriptor) {
                retained->set(n);
                ++n;
                continue;
            }
            StorageMiss miss = StorageMiss::UnsupportedBank;
            uint64_t guest_addr = 0;
            if (storage_from_inline<Strict>(e, ss, res, &info, p, vp, st, meta, miss, guest_addr, wr)) {
                // Virtual remaps drain the encoder. Only physical descriptors qualify within this batch.
                x.inline_descriptor = inline_readonly &&
                    (!v->virt || guest_addr - v->virt->lo >= v->virt->hi - v->virt->lo);
            } else {
                constexpr uint64_t sink_size = 65536;
                static const bool shared_zero = [] {
                    const char *env = getenv("CG_VK_SHARED_STORAGE_ZERO");
                    return !env || strcmp(env, "0");
                }();
                const bool readonly = meta.readonly;
                e.storage_unresolved++;
                if (e.profile) {
                    e.profile->value[readonly ? SM_SINK_READ_ONLY : SM_SINK_POSSIBLY_WRITABLE]++;
                    auto &hit = e.profile->sink_sites[{p->id, st, res.bank, res.offset, miss, readonly}];
                    hit.count++;
                    if (!hit.address) hit.address = guest_addr;
                }
                static int told;
                if (told < 40) {
                    told++;
                    vk_log(v, "core: storage buffer not found: program %u stage %d c%u+%#x (%s), guest address %#llx",
                           p->id, st, res.bank, res.offset, storage_miss_name(miss), (unsigned long long)guest_addr);
                }
                // Resolution failed. Both zero buffers give the same reads for this binding.
                if (shared_zero && readonly) {
                    info = {v->zero, 0, sink_size};
                    if (e.profile) {
                        e.profile->value[SM_SINK_SHARED]++;
                        if (miss != StorageMiss::MissingBank && miss != StorageMiss::NullAddress)
                            e.profile->value[SM_SINK_SHARED_UNRESOLVED]++;
                    }
                } else {
                    Enc::EmuBuf sink;
                    if (!emu_alloc(e, sink_size, &sink, 1, SM_STAGE_EMU_SINK)) {
                        if (!v->cur_cb) { wr.bad = 1; return; }
                        if (vp->use_desc_set) wr.bad = 1;   // (a fresh set's binding would stay undefined)
                        continue;
                    }
                    submit_count(SM_SINK_ZERO_BYTES, sink_size);
                    info = {sink.b, sink.off, sink.size};
                }
            }
        } else {
            // textures, images and texel buffers come through the descriptor pools (set CG_SHADER_POOL_SET), never here
            e.unsupported++;
            if (vp->use_desc_set) wr.bad = 1;   // (a fresh set's binding would stay undefined)
            continue;
        }
        x.binding = meta.binding;
        if (!wr.compact) wr.w[n] = x.write();
        n++;
    }
}

// Layered / 3D render targets (such as one-shot colour-grading LUTs or volume bakes) may be rendered once and cached
// for the rest of the run: wait for their program and pipeline instead of skipping the draw in async mode. Only while
// the target is new (drawn in at most 2 batches): one drawn every frame (cube shadow maps, layered G-buffers) misses a
// frame like any other draw while its pipelines build, instead of a hitch for each
int must_draw(const Enc &e) { return e.b->sync || (e.pass && e.pass_layers > 1 && e.pass_oneshot); }

// The viewports a draw with stage set vp sets: all the state's (up to the device's) when a stage before the rasteriser
// writes ViewportIndex and the device has several, else one (D_VIEWPORT made dirty when it changes)
void viewport_count(Enc &e, const VkProg *vp) {
    uint32_t n = vp ? vp->viewports : 1u;
    if (n > 1 && !e.v->has_multi_viewport) {
        static int told;
        if (!told++) vk_log(e.v, "core: a stage writes ViewportIndex, the device has one viewport: viewport 0 only (logged once)");
        n = 1;
    }
    if (n > e.v->props.limits.maxViewports) n = e.v->props.limits.maxViewports ? e.v->props.limits.maxViewports : 1;
    if (n != e.nviewports) e.nviewports = n, e.dirty |= D_VIEWPORT | D_SCISSOR;
}

int bind_program(Enc &e, Program **out) {
    Program *p = encode_program(e, e.state().program, SM_LOOKUP_BIND);
    static int told;
    if (!p || !programs_ready(e.b->progs, p, must_draw(e))) {
        if (told++ < 4) vk_log(e.v, "core: draw skipped: program %u %s", e.state().program, p ? (p->state == PROG_FAILED ? p->why : "not ready") : "unknown");
        return 0;
    }
    VkProg *vp = (VkProg *)p->be;
    if (!vp || (!vp->sh[CG_STAGE_VS] && !vp->mod[CG_STAGE_VS])) {
        if (told++ < 4) vk_log(e.v, "core: draw skipped: program %u has no vertex stage object", e.state().program);
        return 0;
    }
    if (e.bound_program != e.state().program) {   // (its stages are bound at the draw: the set depends on the primitive)
        e.bound_program = e.state().program;
        e.dirty |= D_MASK;   // (the write mask: within its pixel stage's outputs)
    }
    *out = p;
    return 1;
}

uint64_t set_sh_key(const Enc &e, const VkProg *set) {
    if (e.v->pipe_mode || !e.in_pass || !e.pass_int_attachments || !set->sh[CG_STAGE_FS] || !set->bin[CG_STAGE_FS] ||
        !set->bin[CG_STAGE_FS]->refl)
        return 0;
    return fragment_variant(*set->bin[CG_STAGE_FS], e.pass_color_fmt, e.state().blend_en, false).key;
}

// Shader objects: a stage set's stages bound (only the stages the device has enabled may be named: tessellation is
// not); its descriptors pushed again
void bind_set(Enc &e, Program *p, VkProg *set, uint64_t sh_key) {
    if (e.v->pipe_mode || (set == e.bound_set && sh_key == e.bound_sh_key)) return;
    VkShaderEXT typed[CG_STAGES];
    const VkShaderEXT *src = set->sh;
    if (sh_key) {
        if (vk_sh_typed(e.v, p, set, e.pass_color_fmt, e.state().blend_en, typed)) src = typed;
        else sh_key = 0;
    }
    if (set == e.bound_set && sh_key == e.bound_sh_key) return;
    // (with mesh shaders on the device the task and mesh stages are named too: null for a vertex set, the vertex and
    // geometry stages null for a mesh set)
    VkShaderStageFlagBits st[5] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_GEOMETRY_BIT};
    VkShaderEXT sh[5] = {src[CG_STAGE_VS], src[CG_STAGE_FS], src[CG_STAGE_GS]};
    uint32_t n = e.v->has_geometry ? 3 : 2;
    if (e.v->has_mesh) st[n] = VK_SHADER_STAGE_MESH_BIT_EXT, sh[n++] = src[CG_STAGE_MESH];
    if (e.v->has_task) st[n] = VK_SHADER_STAGE_TASK_BIT_EXT, sh[n++] = src[CG_STAGE_TASK];
    vkCmdBindShadersEXT(e.cb, n, st, sh);
    e.bound_set = set;
    e.bound_sh_key = sh_key;
    e.push_const_stages = 0;   // RADV vkCmdBindShadersEXT does not dirty push_constant_stages on shader switches
    e.reset_pushed();
}

}   // namespace

// The pipeline key of a draw state on this device (the real pipeline, or with standin the stand-in: no vertex layout)
// for a draw of program p (variant: PipeDesc.variant) with topology class tc and the vertex stage's inputs
static PipeDesc desc_of(const Vk *v, const Program *p, const DrawKey &k, int tc, int variant, uint32_t vs_inputs, int standin) {
    PipeDesc d = k.d;
    d.program = p->id, d.topo_class = (uint8_t)tc, d.variant = (uint8_t)variant;
    if (standin) pipe_standin(&d);
    pipe_normalize(&d, v->statics, vs_inputs);
    return d;
}

namespace {

// The draw's state before the device's normalisation (pipeline.h DrawKey): every state a pipeline key may hold, only
// the dead state cleared
DrawKey draw_key(Enc &e, const Program *p, int prim, int store_restart) {
    DrawKey k;
    memset(&k, 0, sizeof k);
    PipeDesc &d = k.d;
    const State &s = e.state();
    d.polygon = (uint8_t)s.poly[2];
    const Pass &ps = *e.pass;
    d.ncolor = (uint8_t)ps.ncolor;
    uint32_t samples = 1;
    for (uint32_t i = 0; i < ps.ncolor; i++)
        if (ps.has_color[i]) {
            d.color_fmt[i] = ps.color[i].view.format ? ps.color[i].view.format : ps.color[i].img.format;
            if (ps.color[i].img.samples > 1) samples = ps.color[i].img.samples;
        }
    if (ps.has_depth) {
        d.depth_fmt = ps.depth.view.format ? ps.depth.view.format : ps.depth.img.format;
        if (ps.depth.img.samples > 1) samples = ps.depth.img.samples;
    }
    d.samples = (uint8_t)samples;
    for (int i = 0; i < CG_MAX_VERTEX; i++)
        if (s.va[i].format) d.attr_mask |= 1u << i, d.attr[i] = s.va[i];
    memcpy(d.stride, s.stride, sizeof d.stride), memcpy(d.divisor, s.divisor, sizeof d.divisor);
    d.blend_en = s.blend_en;
    for (int i = 0; i < CG_MAX_COLOR; i++) memcpy(d.blend[i], s.blend[i] + 1, sizeof d.blend[i]);
    d.chmask = s.chmask & program_colors(&p->sum), d.a2c = (uint8_t)(s.ms[2] != 0);
    d.depth_clamp = (uint8_t)(s.flags[CG_FLAG_DEPTH_CLAMP] != 0);
    pipe_normalize(&d, PS_ALL_STATIC, p->sum.st[CG_STAGE_VS].inputs);
    k.prim = (uint8_t)prim, k.store_restart = (uint8_t)store_restart;
    return k;
}

static constexpr char usage_header[] = "cradlegfx-manifest 1\n";
static constexpr size_t usage_limit = 8u << 20, usage_keys = 16384;

static void remember_usage_line(Vk *v, std::string line) {
    if (auto it = v->pipeline_history.find(line); it != v->pipeline_history.end()) {
        if (std::next(it->second) == v->pipeline_usage.end()) return;
        v->pipeline_usage.splice(v->pipeline_usage.end(), v->pipeline_usage, it->second);
    } else {
        v->pipeline_usage_bytes += line.size() + 1;
        auto entry = v->pipeline_usage.insert(v->pipeline_usage.end(), std::move(line));
        v->pipeline_history.emplace(*entry, entry);
        while (v->pipeline_usage_bytes + sizeof(usage_header) - 1 > usage_limit ||
               v->pipeline_usage.size() > usage_keys) {
            const std::string &old = v->pipeline_usage.front();
            v->pipeline_usage_bytes -= old.size() + 1;
            v->pipeline_history.erase(old);
            v->pipeline_usage.pop_front();
        }
    }
    v->pipeline_usage_dirty = true;
}

static void load_usage(Vk *v) {
    const std::string path = residency_usage_path(*v->cfg, v->device_id);
    uint64_t size = 0;
    if (uint8_t *file = plat_file_read(path.c_str(), &size)) {   // (the platform's file calls: any path, any console)
        const std::string_view text((const char *)file, (size_t)size);
        const size_t head = strlen(usage_header);
        if (text.substr(0, head) == usage_header)
            for (size_t at = head; at < text.size();) {
                const size_t end = std::min(text.find('\n', at), text.size());
                size_t n = end - at;
                if (n && text[at + n - 1] == '\r') n--;
                if (n >= 4095) break;
                if (n >= 34 && text[at + 1] == ' ' && (text[at] == 'P' || text[at] == 'D'))
                    remember_usage_line(v, std::string(text.substr(at, n)));
                at = end + 1;
            }
        free(file);
    }
    v->pipeline_usage_dirty = false;
}

// Sample each key once per checkpoint interval to keep history work off repeated draws.
static bool sample_usage(Vk *v, uint64_t hash) {
    if (v->pipeline_usage_seen.size() >= usage_keys) v->pipeline_usage_seen.clear();
    return v->pipeline_usage_seen.insert(hash).second;
}

static void remember_program(Vk *v, Program *p) {
    remember_usage_line(v, p->archived ? manifest_program_text(p) : "P " + hex16(p->hash));
}

static void remember_draw(Enc &e, Program *p, int prim, int store_restart) {
    Vk *v = e.v;
    if (!v->residency) return;
    if (e.used_gen == e.rec_gen && e.used_program == p->id && e.used_prim == prim && e.used_restart == store_restart) return;
    e.used_gen = e.rec_gen, e.used_program = p->id, e.used_prim = prim, e.used_restart = store_restart;
    DrawKey key = draw_key(e, p, prim, store_restart);
    key.d.program = p->id;
    const uint64_t hash = pipe_hash(key.d) ^ ((uint64_t(prim) | (uint64_t(store_restart) << 8)) * 0x9e3779b97f4a7c15ull);
    key.d.program = 0;
    if (sample_usage(v, hash)) {
        remember_usage_line(v, "D " + hex16(p->hash) + " " + drawkey_text(key));
        remember_program(v, p);   // the program stays in history as long as its draws do
    }
}

static void save_usage(Vk *v) {
    if (!v->residency) return;
    v->pipeline_usage_seen.clear();
    if (!v->pipeline_usage_dirty) return;
    std::string text = usage_header;
    text.reserve(text.size() + v->pipeline_usage_bytes);
    for (const auto &line : v->pipeline_usage) text.append(line).push_back('\n');
    const std::string path = residency_usage_path(*v->cfg, v->device_id);
    if (plat_file_write_cache(path.c_str(), text.data(), text.size())) v->pipeline_usage_dirty = false;
}

// The manifest's line for this draw's state when the state changed since the last one recorded (k: the key when the
// draw made it already)
void record(Enc &e, const Program *p, int prim, int store_restart, const DrawKey *k) {
    if (!e.b->manifest) {
        if (e.profile) e.profile->value[SM_MANIFEST_DRAW_DISABLED]++;
        return;
    }
    if (e.recorded_gen == e.rec_gen && e.recorded_prog == p->id && e.recorded_prim == prim &&
        e.recorded_restart == store_restart) return;
    if (e.profile) e.profile->value[SM_MANIFEST_DRAW_CHECKS]++;
    e.recorded_gen = e.rec_gen, e.recorded_prog = p->id, e.recorded_prim = prim, e.recorded_restart = store_restart;
    if (k) manifest_draw(e.b->manifest, p->hash, *k);
    else manifest_draw(e.b->manifest, p->hash, draw_key(e, p, prim, store_restart));
}

// The pipeline for a key (its time counted); NULL: being built or failed
VkPipeline pipe_get(Enc &e, const Program *p, const PipeDesc &d) {
    uint64_t t0 = plat_now_ns();
    const bool wait = must_draw(e) || p->restore;
    VkPipeline pl = (VkPipeline)pipelines_get_front(e.v->pipes, e.v->pipe_front, d, wait,
                                                    p->pair_key);
    e.b->pipeline_wait_ns += plat_now_ns() - t0;
    return pl;
}
// The stand-in for a key; NULL: being built or failed
VkPipeline standin_get(Enc &e, const Program *p, const PipeDesc &d) {
    uint64_t t0 = plat_now_ns();
    VkPipeline pl = (VkPipeline)pipelines_get_front(e.v->standin_pipes, e.v->standin_front, d,
                                                    e.b->sync || e.v->cfg->standin_only ||
                                                        p->restore,
                                                    p->pair_key);
    e.b->pipeline_wait_ns += plat_now_ns() - t0;
    return pl;
}

static bool compact_pipeline_keys(const Enc &e) {
    return e.compact_pipe_front != nullptr;
}

static VkPipeline draw_pipe(Enc &e, const Program *p, const DrawKey *key,
                            int topology, int variant, uint32_t inputs, bool standin = false) {
    if (!key) {
        if (e.pipe_format_pass != e.pass) {
            e.pipe_pass_formats = pipe_formats(*e.pass);
            e.pipe_format_pass = e.pass;
        }
        Pipelines *ps = standin ? e.v->standin_pipes : e.v->pipes;
        const bool sync = (standin ? e.b->sync || e.v->cfg->standin_only : must_draw(e)) || p->restore;
        // The enclosing draw scope samples lookup time on reporting frames.
        return (VkPipeline)pipelines_get_compact(ps, *e.compact_pipe_front, e.pipe_pass_formats,
                                                  p->id, topology, variant, standin, sync, &e.b->pipeline_wait_ns,
                                                  p->pair_key);
    }
    const PipeDesc desc = desc_of(e.v, p, *key, topology, variant, inputs, standin);
    return standin ? standin_get(e, p, desc) : pipe_get(e, p, desc);
}

// The real pipeline is asked for unless only stand-ins are (CgCoreConfig.standin_only) and the program has one
int want_real(const Enc &e, const Program *p) { return !(e.v->cfg->standin_only && ((const VkProg *)p->be)->pull); }


// A stand-in draw's storage buffers from the bound vertex state (gfx/shader/README.md, "Vertex pulling"): the layout
// block in the staging ring, each pulled attribute's stream bound from the storage alignment below its start (the rest
// in word 1), at most maxStorageBufferRange of it, never past its pool. 0: no staging memory (the draw skips)
int pull_bind(Enc &e, const Program *p) {
    Vk *v = e.v;
    const State &s = e.state();
    uint32_t mask = p->vs_pull.refl ? p->vs_pull.refl->pulled_attributes : 0;
    uint32_t top = 0;
    for (uint32_t k = 0; k < 32; k++)
        if (mask >> k & 1) top = k + 1;
    uint32_t *w = (uint32_t *)emu_alloc(e, 32ull * (top ? top : 1), &e.pull_layout, 1, SM_STAGE_EMU_PULL);
    if (!w) return 0;
    uint64_t align = v->props.limits.minStorageBufferOffsetAlignment, maxr = v->props.limits.maxStorageBufferRange;
    if (!align) align = 1;
    for (uint32_t k = 0; k < top; k++) {
        if (!(mask >> k & 1)) continue;
        uint32_t *a = w + 8 * k;
        const CgVattr *va = k < CG_MAX_VERTEX ? &s.va[k] : nullptr;
        e.pull_a[k] = Enc::EmuBuf{v->zero, 0, 65536};   // (no attribute, or no stream: zeros, its format word 0)
        if (!va || !va->format || va->stream >= CG_MAX_VERTEX) continue;
        const CgRange &r = s.vb[va->stream];
        const PoolBuf *pb = vertex_pool(v, r);
        uint64_t rem = 0, size = 65536;
        if (pb) {
            uint64_t off = r.addr - pb->addr, base = off / align * align;
            rem = off - base, size = rem + (r.size < pb->size - off ? r.size : pb->size - off);
            if (size > maxr) size = maxr / 4 * 4;
            e.pull_a[k] = Enc::EmuBuf{pb->buf, base, size};
        }
        a[0] = cg_shader_vertex_format(va->format), a[1] = (uint32_t)rem + va->offset;
        a[2] = s.stride[va->stream], a[3] = s.divisor[va->stream], a[4] = (uint32_t)size;
    }
    return 1;
}
void pull_unbind(Enc &e) {
    e.pull_layout = {};
    for (Enc::EmuBuf &b : e.pull_a) b = {};
}

// The descriptor pools' set, bound with this layout after its set 0 was pushed (a push with another layout disturbs it)
void bind_pools(Enc &e, VkPipelineLayout layout, VkPipelineBindPoint at) {
    const int point = at == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0;
    VkPipelineLayout &bound = e.pools_bound[point];
    if (bound == layout) return;
    if (e.set0_history && e.set0_history[point].layout != layout)
        e.set0_history[point].layout = VK_NULL_HANDLE;
    vkCmdBindDescriptorSets(e.cb, at, layout, CG_SHADER_POOL_SET, 1, &e.v->pool_set, 0, nullptr);
    static_assert(POOL_SET_LIMIT <= 32);
    e.v->cmds[(size_t)e.v->cur_cmd].pool_bindings |= 1u << e.v->pool_cur;
    e.v->pool_sets[e.v->pool_cur].fence = e.b->fence;
    bound = layout;
}

static bool restore_pools(Enc &e) {
    if (!sync_flush(e)) return false;
    if (e.v->pool_unready.empty()) return true;
    e.mark_dirty(WORK_ALL);
    const bool restored = vk_pool_restore(e.v, *e.b->bt);
    if (!sync_flush(e)) return false;
    if (!restored) return !vk_submit_terminal(e.v);
    for (int point = 0; point < 2; ++point) {
        const VkPipelineLayout layout = e.pools_bound[point];
        if (!layout) continue;
        e.pools_bound[point] = VK_NULL_HANDLE;
        bind_pools(e, layout, point ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS);
    }
    return true;
}

// A stage set's push constants: zeros, the guest page table's address at CG_SHADER_PUSH_GUEST_PAGES where the block
// reaches it (the stages' rescaling and render area words stay zero)
void push_consts(Enc &e, const VkProg *vp, const Program *program) {
    if (e.v->trace_loss) {
        auto &work = e.v->recording.work;
        if (work.empty() || work.back().pass != e.access_pass || work.back().program != program)
            work.push_back({e.access_pass, program});
    }
    if (!vp->push_bytes || !vp->push_stages) return;
    const uint32_t n = vp->push_bytes < 256 ? vp->push_bytes : 256;
    const uint32_t limit = e.v->shader_bounds ? e.v->pool_guest_limit : 0u;
    const bool has_access = n >= CG_SHADER_PUSH_ACCESS_LOG + 16 && e.v->shader_access_address && e.v->cur_frame >= 0;
    if (!has_access && e.push_const_gen == e.v->push_const_gen &&
        e.push_const_stages == vp->push_stages && e.push_const_bytes == vp->push_bytes &&
        e.push_const_gpages == e.v->gpages_addr && e.push_const_limit == limit &&
        (e.push_const_layout == vp->layout ||
         // Graphics layouts have one range at offset zero. Stage mask and size match above.
         (e.v->push_range_reuse &&
          (vp->push_stages & VK_SHADER_STAGE_ALL_GRAPHICS) == VK_SHADER_STAGE_ALL_GRAPHICS)))
        return;
    uint8_t b[256] = {};
    if (n >= CG_SHADER_PUSH_GUEST_PAGES + 8) memcpy(b + CG_SHADER_PUSH_GUEST_PAGES, &e.v->gpages_addr, 8);
    if (e.v->shader_bounds && n >= CG_SHADER_PUSH_POOL_LIMIT + 4)
        memcpy(b + CG_SHADER_PUSH_POOL_LIMIT, &e.v->pool_guest_limit, 4);
    if (has_access) {
        const uint64_t address = e.v->shader_access_address +
            sizeof(ShaderAccessRecord) * CG_SHADER_ACCESS_KINDS * e.v->cur_frame;
        memcpy(b + CG_SHADER_PUSH_ACCESS_LOG, &address, 8);
        memcpy(b + CG_SHADER_PUSH_ACCESS_LOG + 8, &program->id, 4);
        memcpy(b + CG_SHADER_PUSH_ACCESS_LOG + 12, &e.access_pass, 4);
    }
    vkCmdPushConstants(e.cb, vp->layout, vp->push_stages, 0, n, b);
    if (!has_access) {
        e.push_const_stages = vp->push_stages;
        e.push_const_bytes = vp->push_bytes;
        e.push_const_gpages = e.v->gpages_addr;
        e.push_const_limit = limit;
        e.push_const_gen = e.v->push_const_gen;
        e.push_const_layout = vp->layout;
    } else {
        e.push_const_stages = 0;
    }
}

// Allocate a per-frame descriptor set for a program whose set 0 exceeds maxPushDescriptors (reset on frame reuse/flush)
VkDescriptorSet alloc_set0(Vk *v, VkDescriptorSetLayout layout) {
    if (v->cur_frame < 0 || v->cur_frame >= Vk::NBATCH || !layout) return VK_NULL_HANDLE;
    Frame &f = v->frames[v->cur_frame];
    for (int attempt = 0; attempt < 2; attempt++) {
        while (f.desc_pool_cur < f.desc_pools.size()) {
            VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                                              f.desc_pools[f.desc_pool_cur], 1, &layout};
            VkDescriptorSet ds = VK_NULL_HANDLE;
            if (!vkAllocateDescriptorSets(v->dev, &ai, &ds)) return ds;
            f.desc_pool_cur++;
        }
        if (attempt) break;   // (a fresh pool that cannot hold the set: give up, never grow without bound)
        // every type a set 0 layout can carry (vk_prog.cpp desc_type), not only uniform and storage buffers
        VkDescriptorPoolSize ps[6] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4096},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192},
                                      {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1024},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1024},
                                      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1024},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024}};
        VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 256, 6, ps};
        VkDescriptorPool dp = VK_NULL_HANDLE;
        if (vkCreateDescriptorPool(v->dev, &pi, nullptr, &dp)) return VK_NULL_HANDLE;
        f.desc_pools.push_back(dp);
    }
    return VK_NULL_HANDLE;
}

void begin_rendering(Enc &e, const Pass &p, int load);

// Submit a recording writer before fetching its bytes, restoring the render scope if needed.
static bool encoder_cpu_ready(Enc &e, uint64_t writer) {
    if (writer <= e.v->import_cpu_done) return true;
    const bool restart = writer > e.v->seq_submitted && e.in_pass;
    if (restart) {
        end_rendering(e, PASS_PART_CUT);
        e.in_pass = 0, e.v->cur_in_pass = 0;
    }
    const bool ready = vk_mem_import_cpu(e.v, writer, IMPORT_WAIT_ENCODE);
    if (!sync_flush(e, true) || !ready) return false;
    if (restart) begin_rendering(e, *e.pass, e.pass_storage_only ? 2 : 1);
    return !restart || e.in_pass;
}

struct EncoderRead {
    VkBuffer buffer;
    uint64_t offset, size;
    void *bytes;
};

// Keep these reads private to the encoder. Publishing them into guest RAM could clobber newer CPU stores.
static bool recover_cpu_inputs(Enc &e, std::span<const EncoderRead> reads) {
    Vk *v = e.v;
    uint64_t size = 0, offset;
    for (const auto &read : reads) size += (read.size + 15) & ~15ull;
    if (!v->seq_tl) return false;
    const uint8_t *staged = vk_staging(v, size, &offset, SM_STAGE_READBACK, false);
    if (!staged) return false;
    const bool restart = e.in_pass;
    if (restart) {
        end_rendering(e, PASS_PART_CUT);
        e.in_pass = 0, v->cur_in_pass = 0;
    }
    barrier(e);
    uint64_t at = 0;
    for (const auto &read : reads) {
        const VkBufferCopy copy{read.offset, offset + at, read.size};
        vkCmdCopyBuffer(e.work_cb(), read.buffer, v->staging, 1, &copy);
        at += (read.size + 15) & ~15ull;
    }
    vk_mem_host_barrier(v, e.work_cb());
    const uint64_t seq = v->seq_submitted + 1;
    const bool ready = vk_mem_import_cpu(v, seq, IMPORT_WAIT_ENCODE_SPAN);
    if (!sync_flush(e, true) || !ready) return false;
    const bool copied = !vk_submit_part_failed(v, e.b->fence, seq);
    if (copied) {
        for (const auto &read : reads) {
            memcpy(read.bytes, staged, read.size);
            staged += (read.size + 15) & ~15ull;
        }
    }
    if (restart) begin_rendering(e, *e.pass, e.pass_storage_only ? 2 : 1);
    return copied && (!restart || e.in_pass);
}

template<bool Strict>
static bool prepare_cpu_inputs(Enc &e, const VkProg *vp, bool graphics) {
    ImportFetchScope timing(Strict ? e.b : nullptr, IF_FETCH_INPUTS);
    Vk *v = e.v;
    e.storage_inputs_ready = false;
    e.storage_inputs_program = nullptr;
    if constexpr (!Strict) {
        if (graphics) v->desktop_rebind_inputs = false;
    }
    if (!e.recovered_descriptors.empty()) {
        e.recovered_descriptors.clear();
        e.import_inputs_program = nullptr;
        e.reset_pushed();
    }
    if (!vp->cpu_buffer_inputs) {
        if constexpr (!Strict) {
            if (graphics) v->import_inputs_watch = {};
        }
        e.import_inputs_program = nullptr;
        return true;
    }
    auto mark_ready = [&]() {
        if constexpr (Strict) {
            if (!v->encode_bytes && !__atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE)) {
                e.storage_inputs_ready = true;
                e.storage_inputs_program = vp;
            }
        }
    };
    const bool clean_copy_inputs = Strict && v->fast_descriptor_inputs && !v->copy_gpu_write_epoch &&
                                   !__atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE);
    if constexpr (Strict) {
        const bool no_writers = !v->import_write_seq && !v->readback_write_epoch && !v->copy_gpu_write_epoch;
        // A completed writer can still require a graphics descriptor repush.
        const bool descriptors_current = !graphics || (e.readback_descriptors_epoch == v->readback_write_epoch &&
            (!v->import_write_seq || e.import_descriptors_seq >= v->import_cpu_done));
        if (no_writers || (clean_copy_inputs && v->import_write_seq <= v->import_cpu_done && descriptors_current)) {
            mark_ready();
            return true;
        }
    }
    if (e.import_inputs_epoch == v->import_write_epoch && e.readback_inputs_epoch == v->readback_write_epoch &&
        e.copy_inputs_epoch == v->copy_gpu_write_epoch &&
        e.import_inputs_program == vp &&
        !memcmp(e.import_inputs_gen, e.state().gen, sizeof e.import_inputs_gen)) {
        mark_ready();
        return true;
    }
    uint64_t descriptors = 0, handles = 0;
    uint64_t watch_begin = UINT64_MAX, watch_end = 0;
    bool buffer_descriptors = false;
    std::vector<EncoderRead> reads;
    for (uint32_t m = vp->active_stages; m; m &= m - 1) {
        const int st = std::countr_zero(m);
        if (!vp->bin[st] || !vp->bin[st]->refl) continue;
        if (vp->storage_resources[st].empty() && !vp->has_storage_image_writes) continue;
        const auto &refl = *vp->bin[st]->refl;
        const int stage = vp->state_of[st];
        if constexpr (Strict) {
            const uint32_t banks = vp->storage_bank_mask[st];
            if (clean_copy_inputs && !vp->has_storage_image_writes && banks) {
                uint64_t begin = UINT64_MAX, end = 0;
                uint32_t mask = banks;
                for (; mask; mask &= mask - 1) {
                    const uint32_t slot = std::countr_zero(mask);
                    const uint32_t lo = vp->storage_bank_lo[st][slot], hi = vp->storage_bank_hi[st][slot];
                    const CgRange &u = e.state().ubo[stage][slot];
                    if (inline_bank(e, stage, slot + 3) || lo >= hi || u.size < hi || hi > UINT64_MAX - u.addr)
                        break;
                    const PoolBuf *pool = ubo_descriptor_pool(e, stage, slot, u.addr, u.size);
                    // Lookups can return a pool for a range crossing a shadow boundary.
                    if (!e.storage_cache().ubo_desc_pool[stage][slot].covers(u.addr, u.size) || vk_mem_import_pending(v, pool))
                        break;
                    begin = std::min(begin, u.addr + lo);
                    end = std::max(end, u.addr + hi);
                }
                if (!mask) {
                    buffer_descriptors = true;
                    watch_begin = std::min(watch_begin, begin);
                    watch_end = std::max(watch_end, end);
                    descriptors = std::max(descriptors, v->import_write_seq ? v->import_cpu_done : 0);
                    continue;
                }
            }
        }
        auto writer = [&](uint32_t bank, uint64_t offset, uint64_t size, bool required) -> uint64_t {
            if (bank < 3 || bank - 3 >= CG_MAX_UBO || inline_bank(e, stage, bank)) return 0;
            buffer_descriptors |= required;
            const CgRange &u = e.state().ubo[stage][bank - 3];
            if (offset > u.size || size > u.size - offset ||
                offset > UINT64_MAX - u.addr || size > UINT64_MAX - (u.addr + offset)) return 0;
            const uint64_t addr = u.addr + offset;
            if (Strict || graphics) {
                watch_begin = std::min(watch_begin, addr);
                watch_end = std::max(watch_end, addr + size);
            }
            const PoolBuf *pool = nullptr;
            if (Strict || v->copy_gpu_write_epoch)
                pool = required ? ubo_descriptor_pool(e, stage, bank - 3, addr, size) : vk_mem_find(v, addr, size);
            if (v->copy_gpu_write_epoch && pool && vk_mem_copy_cpu_stale(*pool, addr, size)) {
                if (required) {
                    auto [it, added] = e.recovered_descriptors.try_emplace(addr);
                    if (added) reads.push_back({pool->buf, addr - pool->addr, size, it->second.data()});
                }
                return 0;   // A stale bookkeeping handle is unknown.
            }
            return std::max(vk_mem_import_writer(v, addr, size, pool),
                            vk_mem_readback_recording(v, addr, size));
        };
        for (const CgShaderResource *res : vp->storage_resources[st])
            descriptors = std::max(descriptors, writer(res->bank, res->offset, 12, true));
        if (vp->has_storage_image_writes) {
            for (const auto &res : std::span(refl.pooled, refl.pooled_count)) {
                if (res.kind != CG_SHADER_RES_IMAGE || !(res.flags & CG_SHADER_RES_WRITTEN) ||
                    (res.flags & CG_SHADER_RES_PER_DRAW) || res.count > 64) continue;
                for (uint64_t k = 0; k < std::max(1u, res.count); ++k) {
                    const uint64_t stride = k << res.size_shift;
                    handles = std::max(handles, writer(res.bank, res.offset + stride, 4, false));
                    if (res.flags & CG_SHADER_RES_SECONDARY)
                        handles = std::max(handles, writer(res.bank2, res.offset2 + stride, 4, false));
                }
            }
        }
    }
    if (!reads.empty() && !recover_cpu_inputs(e, reads)) return false;
    if (!encoder_cpu_ready(e, std::max(descriptors, handles))) return false;
    if (graphics && (descriptors > e.import_descriptors_seq ||
                     (buffer_descriptors && e.readback_descriptors_epoch != v->readback_write_epoch))) {
        e.readback_descriptors_epoch = v->readback_write_epoch;
        e.reset_pushed();
        e.import_descriptors_seq = v->seq_submitted;
    }
    // Desktop compute inputs do not install a watch for later writes within this part.
    e.import_inputs_program = !Strict && !graphics && v->desktop_import_ranges ? nullptr : vp;
    if (Strict || graphics)
        v->import_inputs_watch = watch_end > watch_begin ? CgRange{watch_begin, watch_end - watch_begin} : CgRange{};
    e.import_inputs_epoch = v->import_write_epoch;
    e.readback_inputs_epoch = v->readback_write_epoch;
    e.copy_inputs_epoch = v->copy_gpu_write_epoch;
    memcpy(e.import_inputs_gen, e.state().gen, sizeof e.import_inputs_gen);
    mark_ready();
    return true;
}

template<bool Strict>
static void mark_storage_writes(Enc &e, const VkProg *vp);

template<bool Strict>
static void queue_texel_writes(Enc &e, const Program *p, const VkProg *vp, const CgRecDispatch *dispatch);

template<bool Strict>
static void shader_written(Enc &e, const Program *p, const VkProg *vp, int point,
                           const CgRecDispatch *dispatch = nullptr) {
    Vk *v = e.v;
    const bool global = vp->mirror_global_writes && v->gpages, texel = vp->mirror_texel_writes;
    if (global) vk_mem_copy_global_written(v);
    if (v->mem_mode != CG_MEM_IMPORT || (!v->has_host_import && !v->has_placed)) return;
    if (global || (texel && !Strict && (!v->desktop_import_ranges || !v->fast_texel_writes))) {
        vk_mem_import_written(v, nullptr);
        return;
    }
    const auto &pools = e.import_storage_writes[point];
    if (Strict || v->desktop_import_ranges) {
        if (texel) {
            if constexpr (Strict) queue_texel_writes<true>(e, p, vp, dispatch);
            else vk_mem_import_texel_written(v, -1);   // All writable views, including dynamic handles.
        }
        const auto &ranges = e.import_storage_ranges[point];
        for (size_t i = 0; i < pools.size(); ++i)
            vk_mem_import_written(v, pools[i], ranges[i].addr, ranges[i].size, true);
    } else for (const PoolBuf *p : pools) vk_mem_import_written(v, p);
}

static bool import_program_views(Enc &e, bool compute, bool without_wait, int prim = -1);

// Check before an SSBO or storage texel can change imported bytes that still have a newer image copy.
enum class ImportOutputs { Ready, Rebind, Failed };
template<bool Strict>
static ImportOutputs prepare_import_outputs(Enc &e, const VkProg *vp, int point) {
    Vk *v = e.v;
    if constexpr (!Strict) return ImportOutputs::Ready;
    if (!vp->mirror_global_writes && !vp->mirror_storage_writes && !vp->mirror_texel_writes)
        return ImportOutputs::Ready;
    auto &cache = e.import_outputs[point];
    if (cache.program == vp && cache.owners == v->img_owner_gen && cache.images == v->imgs_gen &&
        cache.texels == v->mirror_texel_epoch)
        return ImportOutputs::Ready;
    ImportDetailScope timing(e.b, IF_OWNER_CHECK, true);
    std::vector<CgRange> hits;
    auto add = [&](uint64_t addr, uint64_t size) {
        e.b->import_count(IF_OWNER_PROBES);
        if (vk_img_import_has_owner(v, addr, size)) hits.push_back({addr, size});
    };
    if (vp->mirror_global_writes && v->gpages) {
        for (const PoolBuf &pool : v->pools)
            if (pool.kind == POOL_IMPORTED) add(pool.addr, pool.size);
    } else {
        for (const CgRange &r : e.import_storage_ranges[point]) add(r.addr, r.size);
        if (vp->mirror_texel_writes &&
            (e.checked_texel_owners != v->img_owner_gen || e.checked_texel_images != v->imgs_gen ||
             e.checked_texel_epoch != v->mirror_texel_epoch)) {
            const size_t before = hits.size();
            vk_img_import_texel_owners(v, hits);
            if (hits.size() == before) {
                e.checked_texel_owners = v->img_owner_gen;
                e.checked_texel_images = v->imgs_gen;
                e.checked_texel_epoch = v->mirror_texel_epoch;
            }
        }
    }
    if (hits.empty()) {
        cache = {vp, v->img_owner_gen, v->imgs_gen, v->mirror_texel_epoch};
        return ImportOutputs::Ready;
    }
    const bool resume = e.in_pass;
    const int load = e.pass_storage_only ? 2 : 1;
    if (resume) {
        end_rendering(e, PASS_PART_CUT);
        e.in_pass = 0, v->cur_in_pass = 0;
    }
    const uint64_t generation = v->flush_gen;
    e.mark_dirty(WORK_ALL);
    if (!vk_img_import_seed(v, std::move(hits))) return ImportOutputs::Failed;
    if (!sync_flush(e, true)) return ImportOutputs::Failed;
    bool seeded_refresh = true;
    const bool compute = point == 1;
    const Program *cur = encode_program(e, compute ? e.state().cprogram : e.state().program, SM_LOOKUP_BIND);
    const bool matches_cur = cur && __atomic_load_n(&cur->state, __ATOMIC_ACQUIRE) == PROG_READY &&
                             !cur->emulated && (const VkProg *)cur->be == vp;
    std::vector<uint32_t> prev_sampled;
    for (;;) {
        const bool merged = v->import_merge_pending;
        if (merged) {
            e.mark_dirty(WORK_ALL);
            if (!vk_img_merge_pending(v) || !sync_flush(e, true) || vk_submit_terminal(v))
                return ImportOutputs::Failed;
            seeded_refresh = true;
        }
        if (!v->import_images_pending) break;
        const bool known = matches_cur && import_program_views(e, compute, false);
        if (!sync_flush(e, true) || vk_submit_terminal(v)) return ImportOutputs::Failed;
        if (known && e.import_sampled.empty() && !v->import_merge_pending) break;
        if (known && !merged && !prev_sampled.empty() && e.import_sampled == prev_sampled) break;
        const uint32_t copy = v->pool_cur;
        const uint64_t dirty_add_gen = v->pool_dirty_add_gen;
        if (known) prev_sampled = e.import_sampled;
        vk_pool_sync(v, e.work_cb(), *e.b->bt, known ? &e.import_sampled : nullptr);
        if (!sync_flush(e, true) || vk_submit_terminal(v)) return ImportOutputs::Failed;
        seeded_refresh = true;
        if (copy != v->pool_cur) reset_bindings(e);
        else {
            e.pools_bound[1] = VK_NULL_HANDLE;
            if (e.set0_history) e.set0_history[1].layout = VK_NULL_HANDLE;
        }
        if (v->pool_dirty_add_gen == dirty_add_gen && !v->import_merge_pending) break;
    }
    if (resume) {
        begin_rendering(e, *e.pass, load);
        if (!e.in_pass) return ImportOutputs::Failed;
    }
    if (resume || seeded_refresh || generation != v->flush_gen) {
        reset_bindings(e);
        return ImportOutputs::Rebind;
    }
    cache = {vp, v->img_owner_gen, v->imgs_gen, v->mirror_texel_epoch};
    return ImportOutputs::Ready;
}

static bool publish_mirror_writes_pending(Enc &e) {
    vk_mem_mirror_collect(e.v, e.mirror_publications, e.mirror_uploads);
    if (e.mirror_uploads.empty()) return true;
    const bool rendering = e.in_pass;
    const int load = e.pass_storage_only ? 2 : 1;
    if (rendering) {
        end_rendering(e, PASS_MIRROR);
        e.in_pass = 0, e.v->cur_in_pass = 0;
    }
    vk_mem_mirror_publish(e.v, e.work_cb(), e.mirror_uploads);
    e.npend = 0;
    if (rendering) begin_rendering(e, *e.pass, load);
    return !rendering || e.in_pass;
}

static inline bool publish_mirror_writes(Enc &e) {
    return e.mirror_publications.empty() || publish_mirror_writes_pending(e);
}

struct TexelHandleWords {
    Enc &e;
    const StageBin &bin;
    int stage;
    const CgRecDispatch *dispatch;
    bool has_c1, global_writes, storage_writes;
    std::vector<uint64_t> &uniforms;
};

template<bool Strict>
static int64_t read_texel_word(void *user, uint32_t bank, uint32_t offset) {
    const auto &h = *static_cast<TexelHandleWords *>(user);
    if (bank == CG_SHADER_POOL_UNKNOWN_BANK || (offset & 3) || (bank == 1 && h.bin.c1_size && !h.has_c1)) return -1;
    uint64_t addr = UINT64_MAX;
    const uint8_t *word = texel_word<Strict>(h.e, h.bin, h.stage, bank, offset, h.dispatch, &addr, !h.storage_writes);
    if (!word || (addr != UINT64_MAX && h.global_writes)) return -1;
    if (addr != UINT64_MAX) h.uniforms.push_back(addr);
    uint32_t value;
    memcpy(&value, word, sizeof value);
    if constexpr (Strict) h.e.b->import_count(IF_HANDLE_READS);
    submit_count(SM_HANDLE_WORDS);
    return value;
}

template<bool Strict>
static void queue_texel_writes(Enc &e, const Program *p, const VkProg *vp, const CgRecDispatch *dispatch) {
    MirrorSource fallback;
    static thread_local std::vector<uint64_t> uniforms;
    static thread_local std::vector<std::pair<uint32_t, MirrorSource>> views;
    uniforms.clear();
    views.clear();
    for (const auto &write : vp->mirror_texels) {
        const auto &res = *write.resource;
        int64_t handle = -1;
        if (res.count <= 1) {
            const auto &bin = *vp->bin[write.stage];
            TexelHandleWords words{e, bin, vp->state_of[write.stage], dispatch, vp->c1 != VK_NULL_HANDLE,
                                   vp->mirror_global_writes, vp->mirror_storage_writes, uniforms};
            if (res.flags & CG_SHADER_RES_PER_DRAW)
                handle = cg_shader_handle_eval(bin.refl, res.handle_program, read_texel_word<Strict>, &words);
            else {
                handle = read_texel_word<Strict>(&words, res.bank, res.offset);
                if (Strict && handle >= 0) {
                    handle = (uint32_t)((uint64_t)handle << res.shift);
                    if (res.flags & CG_SHADER_RES_SECONDARY) {
                        const int64_t other = read_texel_word<Strict>(&words, res.bank2, res.offset2);
                        handle = other < 0 ? -1 : (int64_t)((uint32_t)handle | (uint32_t)((uint64_t)other << res.shift2));
                    }
                }
            }
        }
        if (handle >= 0)
            views.push_back({handle_tex((uint64_t)handle), {MW_TEXEL, p, write.stage, res.binding}});
        else if (fallback.kind == MW_OTHER)
            fallback = {MW_TEXEL_DYNAMIC, p, write.stage, res.binding};
    }
    for (const auto &[id, source] : views) {
        // A shader might change a handle while other invocations still read it. Check
        // every selected view against all the UBO words used to resolve this command.
        if (id < e.v->pool_texel_addr.size() && !uniforms.empty()) {
            const uint64_t addr = e.v->pool_texel_addr[id], size = e.v->pool_texel_write_size[id];
            if (size && std::any_of(uniforms.begin(), uniforms.end(),
                [&](uint64_t word) { return word + 4 > addr && word < addr + size; }))
                fallback = {MW_TEXEL_DYNAMIC, p, source.stage, source.binding};
        }
        if (Strict) vk_mem_import_texel_written(e.v, id);
        else vk_mem_mirror_queue_texel(e.v, id, source, e.mirror_publications, true);
    }
    // Credit exact views first even when the same command also writes through an unknown handle.
    if (fallback.kind == MW_TEXEL_DYNAMIC) {
        if (Strict) vk_mem_import_texel_written(e.v, -1);
        else vk_mem_mirror_queue_texel(e.v, -1, fallback, e.mirror_publications, true);
    }
}

static bool publish_mapped_epoch(Enc &e, const Program *p, const VkProg *vp, const CgRecDispatch *dispatch) {
    if (vp->mirror_texel_writes && !e.v->strict_import) queue_texel_writes<false>(e, p, vp, dispatch);
    if (!__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) return true;
    do {
        vk_mem_mirror_queue_mapped(e.v, p, vp, e.mirror_publications);
        if (!publish_mirror_writes(e)) return false;
        // Restarting a rendering scope can itself materialize an attachment's pool.
    } while (vk_mem_mirror_mapped_pending(e.v, vp));
    return true;
}

// Binding generations do not track pools lazily materialized by index or indirect argument lookup,
// or a storage texel handle supplied through a uniform-buffer update.
static inline bool publish_mapped_writes(Enc &e, const Program *p, const VkProg *vp, const CgRecDispatch *dispatch = nullptr) {
    if (e.v->strict_import && !__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) return true;
    return !(vp->mirror_texel_writes || vk_mem_mirror_mapped_pending(e.v, vp)) || publish_mapped_epoch(e, p, vp, dispatch);
}

static void profile_push_set0(Enc &e, uint32_t count, uint32_t total) {
    if (!e.profile) return;
    e.profile->value[SM_PUSH_EMITTED] += count != 0;
    e.profile->value[SM_PUSH_EMITTED_WRITES] += count;
    e.profile->value[SM_PUSH_SKIPPED] += !count && total != 0;
}

// 0: set 0 could not be given in full (the caller must not draw or dispatch with it: the shaders would read an unbound
// or partly undefined set, which a GPU may fault on)
template<bool Strict>
int bind_set0(Enc &e, const VkProg *vp, VkPipelineBindPoint at, Writes &wr) {
    if constexpr (Strict) e.b->import_count(IF_SET0_BUILDS);
    static int told;
    if (wr.bad) {
        if (told++ < 8) vk_log(e.v, "core: set 0 left incomplete (%u bindings written): the command is skipped", wr.n);
        return 0;
    }
    // A descriptor can itself bind one of the ranges the draw's stage will overwrite.
    // Preserve that invalidation after the caller assigned the pushed generations.
    if (!ps5_submit_optimizations && at == VK_PIPELINE_BIND_POINT_GRAPHICS &&
        e.v->desktop_rebind_inputs && e.v->desktop_pushed_gen)
        e.reset_pushed();
    e.import_storage_writes[at == VK_PIPELINE_BIND_POINT_COMPUTE] = wr.import_writes;
    if (e.v->track_import_ranges()) {
        const int point = at == VK_PIPELINE_BIND_POINT_COMPUTE;
        e.import_storage_ranges[point] = wr.import_ranges;
        e.import_outputs[point].program = nullptr;
    }
    if (!e.mirror_publications.empty()) [[unlikely]]
        if (!publish_mirror_writes_pending(e)) return 0;
    ImportDetailScope timing(Strict ? e.b : nullptr, IF_DESC_EMIT_RECORD, true);
    if (e.set0_history) e.set0_history[at == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0].program = nullptr;
    if (!vp->use_desc_set) {
        uint32_t count = wr.n;
        const VkWriteDescriptorSet *writes = wr.w;
        const bool filter = e.v->push_set0_delta && at == VK_PIPELINE_BIND_POINT_GRAPHICS && !e.b->trace;
        if (filter) {
            static thread_local VkWriteDescriptorSet delta[Writes::CAP];
            count = record_set0(e, vp, at, wr, delta);
            if (wr.compact || count != wr.n) writes = delta;
        } else if (e.profile) {
            record_set0(e, vp, at, wr);
        }
        if (count) {
            vkCmdPushDescriptorSetKHR(e.cb, at, vp->layout, 0, count, writes);
            if constexpr (Strict) e.b->import_count(IF_SET0_WRITES, count);
        }
        profile_push_set0(e, count, wr.n);
        return 1;
    }
    VkDescriptorSet ds = alloc_set0(e.v, vp->set[0]);
    if (!ds) {
        if (told++ < 8) vk_log(e.v, "core: no descriptor set 0 for a program (%u bindings): the command is skipped", wr.n);
        return 0;
    }
    for (uint32_t i = 0; i < wr.n; i++) wr.w[i].dstSet = ds;
    if (wr.n) {
        vkUpdateDescriptorSets(e.v->dev, wr.n, wr.w, 0, nullptr);
        if constexpr (Strict) e.b->import_count(IF_SET0_WRITES, wr.n);
    }
    vkCmdBindDescriptorSets(e.cb, at, vp->layout, 0, 1, &ds, 0, nullptr);
    if (e.profile) record_set0(e, vp, at, wr);
    else if (e.set0_history) e.set0_history[at == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0].layout = VK_NULL_HANDLE;
    return 1;
}

// One push (or per-frame descriptor set bind) of a stage set's descriptors and its push constants at a bind point
// 0: its set 0 could not be bound (bind_set0): the caller skips the command
template<bool Strict>
int push_set(Enc &e, const Program *p, const VkProg *vp, VkPipelineBindPoint at) {
    static thread_local Writes wr;
    wr.reset(e.v->push_set0_delta && !vp->use_desc_set && !e.b->trace &&
             at == VK_PIPELINE_BIND_POINT_GRAPHICS);
    uint64_t gen = e.v->flush_gen;
    for (uint32_t m = vp->active_stages; m; m &= m - 1) {
        const int st = std::countr_zero(m);
        push_stage<Strict>(e, p, vp, st, wr);
    }
    if (gen != e.v->flush_gen) {
        if (e.v->trace_loss) e.v->recording.descriptor_flushes++;
        // A cut retires staging already referenced by this set. The caller can retry with fresh bindings.
        return 0;
    }
    if (!bind_set0<Strict>(e, vp, at, wr)) return 0;
    e.pools_bound[at == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0] = VK_NULL_HANDLE;   // (a push may have disturbed it)
    bind_pools(e, vp->layout, at);
    push_consts(e, vp, p);
    return 1;
}

static void watch_draw(Enc &e, const CgRecHdr *h, const Program *p) {
    if (!e.v->watch_thread) return;
    WatchWork w{p, h->op};
    if (h->op == CG_REC_DRAW) {
        const auto &d = *(const CgRecDraw *)(h + 1);
        w.args[0] = d.count, w.args[1] = d.instances, w.args[2] = d.first, w.args[3] = d.base_instance;
        w.args[4] = d.prim;
    } else if (h->op == CG_REC_DRAW_IDX) {
        const auto &d = *(const CgRecDrawIdx *)(h + 1);
        w.args[0] = d.count, w.args[1] = d.instances, w.args[2] = d.base_vertex, w.args[3] = d.base_instance;
        w.args[4] = d.prim, w.args[5] = d.index_type, w.index = d.ibuf;
    } else if (h->op == CG_REC_DRAW_INDIRECT) {
        const auto &d = *(const CgRecDrawIndirect *)(h + 1);
        w.args[0] = d.prim, w.args[1] = d.index_type, w.args[2] = d.draws, w.args[3] = d.stride;
        w.address = d.ind, w.index = d.ibuf, w.count = d.count;
    } else {
        const auto &d = *(const CgRecDrawIdxInd *)(h + 1);
        w.args[0] = d.prim, w.args[1] = d.index_type, w.address = d.ind, w.index = d.ibuf;
    }
    if (w.index && (h->op == CG_REC_DRAW_IDX_IND || h->op == CG_REC_DRAW_INDIRECT))
        if (const PoolBuf *pool = vk_mem_find(e.v, w.index, 1))
            w.index_limit = (pool->size - (w.index - pool->addr)) >> std::min(w.args[1], 2u);
    vk_watch_work(e.v, w);
}

// The draw command itself (its index buffer bound); 0: not made (counted as skipped)
// A draw's occlusion query work (vk_query_draw), but for draws of the encoder's own (Enc::no_query)
static void query_draw(Enc &e, int end) {
    if (e.v->query_live && !e.no_query && vk_query_draw(e.v, e.cb, end)) e.mark_dirty(WORK_ALL);
}

static IndirectDraws prepared_indirect(const Enc &e, const CgRecHdr *h) {
    for (const auto &d : e.indirect)
        if (d.first == h) return d.second;
    return {};
}

static bool single_indirect_count(Vk *v, bool indexed) {
#ifdef __PROSPERO__
    if (indexed) return false;   // Normalize and validate the GPU-written index span.
#endif
    return v->full_indirect_count && (indexed ? !!v->draw_indexed_indirect_count : !!v->draw_indirect_count);
}

static void issue_arrays_indirect(Enc &e, VkBuffer buf, VkDeviceSize off, uint32_t mask = WORK_ALL) {
    constexpr uint32_t stride = sizeof(VkDrawIndirectCommand);
    query_draw(e, 0);
    if (single_indirect_count(e.v, false))
        e.v->draw_indirect_count(e.work_cb(mask), buf, off, buf, off, 1, stride);
    else
        vkCmdDrawIndirect(e.work_cb(mask), buf, off, 1, stride);
    query_draw(e, 1);
}

template<bool Strict>
int issue(Enc &e, const CgRecHdr *h, const Program *p, const VkProg *vp, bool standin, uint32_t extra_work = 0) {
    const uint32_t shader_mask = (!vp || vp->has_shader_writes || standin || e.v->shader_access_address) ? WORK_GFX_SHADER : 0;
    const uint32_t draw_mask = WORK_GFX_READ | shader_mask | extra_work;
    const uint32_t indirect_mask = draw_mask | WORK_INDIRECT;
    ImportDetailScope timing(Strict ? e.b : nullptr, IF_DRAW_COMMAND, true);
    if (h->op == CG_REC_DRAW) {
        const auto &d = *(const CgRecDraw *)(h + 1);
        if (d.count <= 0 || d.instances <= 0) return 0;
        if (!publish_mapped_writes(e, p, vp)) [[unlikely]] {
            e.b->draws_skipped++;
            return 0;
        }
        query_draw(e, 0);
        vkCmdDraw(e.work_cb(draw_mask), (uint32_t)d.count, (uint32_t)d.instances, (uint32_t)d.first, (uint32_t)d.base_instance);
        query_draw(e, 1);
        return 1;
    }
    const auto *direct = h->op == CG_REC_DRAW_IDX ? (const CgRecDrawIdx *)(h + 1) : nullptr;
    if (direct && (direct->count <= 0 || direct->instances <= 0)) return 0;
    CgRecDrawIndirect indirect{};
    if (h->op == CG_REC_DRAW_INDIRECT) {
        indirect = *(const CgRecDrawIndirect *)(h + 1);
    } else if (!direct) {
        const auto &old = *(const CgRecDrawIdxInd *)(h + 1);
        indirect = {old.prim, old.index_type, 1, 0, old.ibuf, old.ind, 0};
    }
    const int type = direct ? direct->index_type : indirect.index_type;
    const bool indexed = direct || h->op == CG_REC_DRAW_IDX_IND || type >= 0;
    uint32_t first_index = 0;
    if (indexed) {
        VkIndexType index = type == 2 ? VK_INDEX_TYPE_UINT32 : type == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT8_EXT;
        if (index == VK_INDEX_TYPE_UINT8_EXT && !e.v->has_uint8_index) {
            e.unsupported++;
            e.b->draws_skipped++;
            return 0;
        }
        VkBuffer buf;
        VkDeviceSize off;
        const uint64_t ibuf = direct ? direct->ibuf : indirect.ibuf;
        const bool valid_type = (unsigned)type <= 2;
        const uint32_t shift = valid_type ? (uint32_t)type : 0u;
        const uint64_t element = valid_type ? (1ull << shift) : 0ull;
        const uint64_t span = direct ? (uint64_t)direct->count * element : element;
        const uint64_t bytes = span ? span : 1;
        const PoolBuf *pb = element ? e.ibuf_pool.find(e.v, ibuf, bytes) : nullptr;
        if (!pb || ((ibuf - pb->addr) & (element - 1))) {
            no_pool(e.v, "index buffer", ibuf);
            e.b->draws_skipped++;
            return 0;
        }
        if (e.v->observe_images) vk_img_observe(e.v, 1u << IMG_OBS_GPU, ibuf, span ? span : 1);
        buf = pb->buf, off = ibuf - pb->addr;
        VkDeviceSize bind_off = off;
        if (direct && (off >> shift) + (uint64_t)direct->count <= UINT32_MAX) {
            first_index = (uint32_t)(off >> shift);
            bind_off = 0;
        }
        if (buf != e.bound_ibuf || bind_off != e.bound_ioff || index != e.bound_itype) {
            vkCmdBindIndexBuffer(e.cb, buf, bind_off, index);
            e.bound_ibuf = buf, e.bound_ioff = bind_off, e.bound_itype = index;
        }
    }
    if (direct) {
        if (!publish_mapped_writes(e, p, vp)) [[unlikely]] {
            e.b->draws_skipped++;
            return 0;
        }
        query_draw(e, 0);
        vkCmdDrawIndexed(e.work_cb(draw_mask), (uint32_t)direct->count, (uint32_t)direct->instances, first_index, direct->base_vertex,
                         (uint32_t)direct->base_instance);
        query_draw(e, 1);
        return 1;
    }
    if (!indirect.draws) return 0;
    const uint32_t bytes = indexed ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand);
    const bool fast = indirect.draws == 1 && !indirect.count && single_indirect_count(e.v, indexed);
    IndirectDraws args = fast ? IndirectDraws{} : prepared_indirect(e, h);
    if (fast && indirect_span(1, indirect.stride, bytes) &&
        buf_of(e.v, indirect.ind, bytes, &args.buffer, &args.offset) && !(args.offset & 3)) {
        if (!publish_mapped_writes(e, p, vp)) [[unlikely]] {
            e.b->draws_skipped++;
            return 0;
        }
        if (!indexed) {
            issue_arrays_indirect(e, args.buffer, args.offset, indirect_mask);
            return 1;
        }
        query_draw(e, 0);
        // Execute one draw only when the first word, indexCount, is nonzero.
        e.v->draw_indexed_indirect_count(e.work_cb(indirect_mask), args.buffer, args.offset, args.buffer, args.offset, 1, bytes);
        query_draw(e, 1);
        return 1;
    }
    if (!args.draws) {
        e.b->draws_skipped++;
        static uint64_t told = 0;
        if (!__atomic_fetch_add(&told, 1, __ATOMIC_RELAXED))
            vk_log(e.v, "core: %s skipped: cannot read or normalize %u indirect records at %#llx",
                   cg_rec_op_name(h->op), indirect.draws, (unsigned long long)indirect.ind);
        return 0;
    }
    if (!publish_mapped_writes(e, p, vp)) [[unlikely]] {
        e.b->draws_skipped++;
        return 0;
    }
    query_draw(e, 0);
    const VkDeviceSize count_offset = args.counted ? args.offset - sizeof(uint32_t) : 0;
    if (args.counted && indexed)
        e.v->draw_indexed_indirect_count(e.work_cb(indirect_mask), args.buffer, args.offset, args.buffer, count_offset, args.draws, args.stride);
    else if (args.counted)
        e.v->draw_indirect_count(e.work_cb(indirect_mask), args.buffer, args.offset, args.buffer, count_offset, args.draws, args.stride);
    else if (indexed) vkCmdDrawIndexedIndirect(e.work_cb(indirect_mask), args.buffer, args.offset, args.draws, args.stride);
    else vkCmdDrawIndirect(e.work_cb(indirect_mask), args.buffer, args.offset, args.draws, args.stride);
    query_draw(e, 1);
    return 1;
}

// ---- the geometry emulation (gfx/shader/README.md, "Geometry emulation")

// n bytes of the staging ring at the device's storage buffer alignment (zeroed with zero), for the emulation's buffers
uint8_t *emu_alloc(Enc &e, uint64_t n, Enc::EmuBuf *out, int zero, SubmitMetric caller) {
    uint64_t align = e.v->props.limits.minStorageBufferOffsetAlignment, off;
    if (align < 16) align = 16;
    uint8_t *m = vk_staging(e.v, n + align, &off, caller);
    if (!m) return nullptr;
    uint64_t a = (off + align - 1) / align * align;
    m += a - off;
    if (zero) memset(m, 0, n);
    submit_count(SM_STAGE_EMU);
    *out = Enc::EmuBuf{e.v->staging, a, n};
    return m;
}


// The draw's checks, its pipelines and its buffers (into e.emu, B1 and B3 written). 0: not drawn (counted as skipped
// where it is a skip, nothing recorded)
template<bool Strict>
int gs_prepare(Enc &e, const CgRecHdr *h, Program *p, int prim, GsDraw &g) {
    Vk *v = e.v;
    VkProg *vp = (VkProg *)p->be;
    int t = gs_input(prim);
    VkProg *ds = t >= 0 ? vp->topo[t] : nullptr, *cs = t >= 0 ? vp->emu_cs[t] : nullptr;
    int instances = h->op == CG_REC_DRAW ? ((const CgRecDraw *)(h + 1))->instances
                  : h->op == CG_REC_DRAW_IDX ? ((const CgRecDrawIdx *)(h + 1))->instances : 0;
    if (!ds || !cs || instances <= 0 || (uint32_t)instances > v->props.limits.maxComputeWorkGroupCount[2]) {   // (indirect draws: not yet)
        e.unsupported++, e.b->draws_skipped++, e.b->gs_skipped++;
        return 0;
    }
    const CgShaderReflection *cr = p->gs_cs[t].refl;
    uint32_t V = cr->emulation_input_vertices, I = cr->geometry_invocations ? cr->geometry_invocations : 1;
    uint32_t R = cr->emulation_region_vertices, WG = cr->emulation_workgroup ? cr->emulation_workgroup : 32;
    if (!V) {
        e.unsupported++, e.b->draws_skipped++, e.b->gs_skipped++;
        return 0;
    }
    // the vertices the draw uses, in order, as gl_VertexIndex values, and its input primitives (gfx/core/geometry.cpp)
    static thread_local std::vector<uint32_t> vx, list;
    static thread_local std::vector<uint8_t> recovered_indices;
    const void *indices = nullptr;
    if (h->op == CG_REC_DRAW_IDX) {
        const CgRecDrawIdx *d = (const CgRecDrawIdx *)(h + 1);
        if (d->count <= 0) return 0;   // (nothing drawn)
        const uint32_t size = d->index_type == 2 ? 4 : d->index_type == 1 ? 2 : 1;
        const uint64_t bytes = (uint64_t)d->count * size;
        const PoolBuf *pb = vk_mem_find(v, d->ibuf, bytes);
        if (pb && pb->buf && (!pb->cpu_visible || vk_mem_copy_cpu_stale(*pb, d->ibuf, bytes))) {
            if (bytes <= v->staging_size) {
                recovered_indices.resize(bytes);
                const EncoderRead read{pb->buf, d->ibuf - pb->addr, bytes, recovered_indices.data()};
                if (recover_cpu_inputs(e, {&read, 1})) indices = recovered_indices.data();
            }
        } else if (pb && pb->cpu_visible) {
            const uint64_t readback = vk_mem_readback_recording(v, d->ibuf, bytes);
            if (encoder_cpu_ready(e, std::max(vk_mem_import_writer(v, d->ibuf, bytes), readback)))
                indices = vk_encode_bytes(v, d->ibuf, bytes);
        }
        if (!indices) {
            e.unsupported++, e.b->draws_skipped++, e.b->gs_skipped++;
            return 0;
        }
    }
    // (B0 holds 1024 bytes a vertex: a draw past its limit below, skipped before its lists are made)
    if (h->op == CG_REC_DRAW && ((const CgRecDraw *)(h + 1))->count > (64 << 20) / 1024) {
        e.unsupported++, e.b->draws_skipped++, e.b->gs_skipped++;
        return 0;
    }
    uint32_t top = 0;
    if (!gs_vertices(h, indices, e.state().restart, vx, &top) || !gs_assemble(prim, vx.data(), vx.size(), list, e.state().restart) ||
        list.empty())
        return 0;   // (nothing drawn)
    uint32_t P = (uint32_t)(list.size() / V);
    uint32_t inst = (uint32_t)instances, vstride = top + 1;
    const GsSizes sz = gs_sizes(P, top, V, I, R, WG, inst);
    const uint32_t groups = sz.groups;
    const uint64_t b0 = sz.b0, b1 = sz.b1, b2 = sz.b2;
    {   // the dispatch (groups, invocations, instances) within the device's workgroup counts
        const uint32_t *lim = v->props.limits.maxComputeWorkGroupCount;
        if (groups > lim[0] || I > lim[1] || inst > lim[2]) {
            static int told;
            if (!told++)
                vk_log(v, "core: geometry emulation: %u x %u x %u workgroups past the device's %u x %u x %u: draw skipped "
                       "(logged once)", groups, I, inst, lim[0], lim[1], lim[2]);
            e.unsupported++, e.b->draws_skipped++, e.b->gs_skipped++;
            return 0;
        }
    }
    // the draw's pipelines first: none ready, nothing is recorded. Step 1 only invokes VS to populate B0 with
    // rasterisation off, so avoid adjacency and triangle-fan topologies (illegal without geometryShader / portability)
    const int store_restart = e.state().restart && h->op == CG_REC_DRAW_IDX && prim != 0;
    const int store_prim = store_restart ? 3 : 0;   // LINE_STRIP (allows core restart) or POINT_LIST
    VkPipeline store = VK_NULL_HANDLE, drawp = VK_NULL_HANDLE;
    uint32_t topo = ds->bin[CG_STAGE_VS]->refl->emulation_topology;   // 0 points, 1 lines, 4 triangles (GL's)
    int lc = topo == 0 ? 0 : topo == 1 ? 1 : 2;
    int standin = 0;   // the storing draw through the stand-in (its vertex stage pulling)
    if (v->pipe_mode) {
        ImportDetailScope timing(Strict ? e.b : nullptr, IF_PIPELINE_RECORD, true);
        DrawKey k;
        const DrawKey *key = nullptr;
        if (!compact_pipeline_keys(e)) k = draw_key(e, p, prim, store_restart), key = &k;
        record(e, p, prim, store_restart, key);
        const uint32_t in = p->sum.st[CG_STAGE_VS].inputs;
        store = want_real(e, p) ? draw_pipe(e, p, key, topo_class(store_prim), 0, in) : VK_NULL_HANDLE;
        if (!store && v->standins && vp->pull)
            store = draw_pipe(e, p, key, topo_class(store_prim), 0, in, true), standin = store != VK_NULL_HANDLE;
        drawp = store ? draw_pipe(e, p, key, lc, 1 + t, 0) : VK_NULL_HANDLE;
        if (!store || !drawp) {
            e.b->draws_skipped++, e.b->pipeline_waits++;
            return 0;
        }
    } else {
        record(e, p, prim, store_restart, nullptr);
    }
    if (b0 > (64ull << 20) || b1 > (64ull << 20) || b2 > (64ull << 20)) {   // (a far vertex index or a huge draw: not yet)
        e.unsupported++, e.b->draws_skipped++, e.b->gs_skipped++;
        return 0;
    }
    if (!prepare_cpu_inputs<Strict>(e, standin ? vp->pull : vp, true)) {
        e.b->draws_skipped++, e.b->gs_skipped++;
        return 0;
    }
    // (B0 not cleared: the storing vertex stage writes every vertex of vx, of which the primitives' list is made, for
    // every instance, before the compute program reads any; up to 64 MiB a draw otherwise)
    uint8_t *m1 = emu_alloc(e, b1, &e.emu[1], 1, SM_STAGE_EMU_GS), *m3 = m1 ? emu_alloc(e, 32, &e.emu[3], 1, SM_STAGE_EMU_GS) : nullptr;
    if (!m3 || !emu_alloc(e, b0, &e.emu[0], 0, SM_STAGE_EMU_GS) || !emu_alloc(e, b2, &e.emu[2], 0, SM_STAGE_EMU_GS)) {
        memset(e.emu, 0, sizeof e.emu);
        e.b->draws_skipped++;
        return 0;
    }
    memcpy(m1, list.data(), list.size() * 4);
    memcpy(m3 + 16, &P, 4);
    memcpy(m3 + 20, &vstride, 4);
    memcpy(m3 + 24, &inst, 4);
    g.h = h, g.p = p, g.vp = vp, g.ds = ds, g.cs = cs, g.prim = prim, g.lc = lc, g.standin = standin;
    g.store_restart = store_restart, g.store_prim = store_prim, g.store = store, g.drawp = drawp;
    g.groups = groups, g.I = I, g.inst = inst, g.P = P;
    memcpy(g.emu, e.emu, sizeof g.emu);
    return 1;
}

// 1. Inside a pass: the vertex stage stores every vertex the draw uses (B0, e.emu: the draw's), the rasteriser off.
// 0: not made (e.emu cleared; what was bound forgotten)
template<bool Strict>
int gs_store(Enc &e, const GsDraw &g, bool rebound = false) {
    Vk *v = e.v;
    if (g.standin && !pull_bind(e, g.p)) {
        memset(e.emu, 0, sizeof e.emu);
        e.b->draws_skipped++;
        return 0;
    }
    if (v->pipe_mode) vkCmdBindPipeline(e.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.store);
    else bind_set(e, g.p, g.vp, 0);   // (the vertex stage alone: no pixel stage, no geometry stage)
    int ok;
    if (g.store_prim != e.state().prim) vkCmdSetPrimitiveTopology(e.cb, topology(g.store_prim, &ok)), e.state().prim = g.store_prim;
    viewport_count(e, g.vp);
    set_dynamic(e);
    e.emitted_restart = g.store_restart ? VK_TRUE : VK_FALSE;
    vkCmdSetPrimitiveRestartEnable(e.cb, e.emitted_restart);
    int bound;
    forget_vertex(e);   // (the storing draw has its own vertex state)
    if (g.standin) {   // (no vertex input: the stage pulls)
        empty_vertex_input(e);
        bound = push_set<Strict>(e, g.p, g.vp->pull, VK_PIPELINE_BIND_POINT_GRAPHICS);
        pull_unbind(e);
    } else {
        set_vertex(e, g.p);
        bound = push_set<Strict>(e, g.p, g.vp, VK_PIPELINE_BIND_POINT_GRAPHICS);
    }
    const VkProg *vp = g.standin ? g.vp->pull : g.vp;
    const ImportOutputs outputs = bound ? prepare_import_outputs<Strict>(e, vp, 0) : ImportOutputs::Failed;
    if (outputs == ImportOutputs::Rebind && !rebound) return gs_store<Strict>(e, g, true);
    if (outputs == ImportOutputs::Ready) {
        vkCmdSetRasterizerDiscardEnable(e.cb, VK_TRUE);
        e.emitted_misc.raster_discard = VK_TRUE;
    }
    if (outputs != ImportOutputs::Ready || !issue<Strict>(e, g.h, g.p, vp, g.standin, WORK_ALL)) {
        if (outputs != ImportOutputs::Ready) e.b->draws_skipped++;
        memset(e.emu, 0, sizeof e.emu);
        reset_bindings(e);
        return 0;
    }
    if (v->mem_mode == CG_MEM_IMPORT) mark_storage_writes<Strict>(e, vp);
    shader_written<Strict>(e, g.p, vp, 0);
    e.known_upload = nullptr;
    e.dirty |= D_MISC | D_TOPOLOGY;   // restore state overridden by the storing draw
    return 1;
}

// 2. Outside a pass, its descriptors pushed (e.emu: the draw's): the compute program over the input primitives, their
// emitted vertices (B2) and the draw's arguments (B3)
template<bool Strict>
bool gs_dispatch(Enc &e, const GsDraw &g) {
    const ImportOutputs outputs = prepare_import_outputs<Strict>(e, g.cs, 1);
    if (outputs == ImportOutputs::Failed ||
        (outputs == ImportOutputs::Rebind && !push_set<Strict>(e, g.p, g.cs, VK_PIPELINE_BIND_POINT_COMPUTE)) ||
        !publish_mapped_writes(e, g.p, g.cs)) return false;
    vkCmdBindPipeline(e.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.cs->cs_pipe);
    vkCmdDispatch(e.work_cb(), g.groups, g.I, g.inst);
    if (e.v->mem_mode == CG_MEM_IMPORT) mark_storage_writes<Strict>(e, g.cs);
    shader_written<Strict>(e, g.p, g.cs, 1);
    e.known_upload = nullptr;
    return true;
}

// 3. Inside the pass (e.emu: the draw's): the draw stage and the pixel stage over B2, drawn indirectly; what the next
// draw finds bound is none of its own
template<bool Strict>
void gs_draw(Enc &e, const GsDraw &g, bool rebound = false) {
    Vk *v = e.v;
    if (v->pipe_mode) vkCmdBindPipeline(e.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.drawp);
    else bind_set(e, g.p, g.ds, set_sh_key(e, g.ds));
    viewport_count(e, g.ds);
    set_dynamic(e);
    e.emitted_misc.raster_discard = e.state().flags[CG_FLAG_RASTER_DISCARD] ? VK_TRUE : VK_FALSE;
    vkCmdSetRasterizerDiscardEnable(e.cb, e.emitted_misc.raster_discard);
    vkCmdSetPrimitiveTopology(e.cb, g.lc == 0 ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST : g.lc == 1 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                                                                        : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    vkCmdSetPrimitiveRestartEnable(e.cb, VK_FALSE);
    e.emitted_restart = VK_FALSE;
    empty_vertex_input(e);
    const bool bound = push_set<Strict>(e, g.p, g.ds, VK_PIPELINE_BIND_POINT_GRAPHICS);
    const ImportOutputs outputs = bound ? prepare_import_outputs<Strict>(e, g.ds, 0) : ImportOutputs::Failed;
    if (outputs == ImportOutputs::Rebind && !rebound) return gs_draw<Strict>(e, g, true);
    if (outputs == ImportOutputs::Ready && publish_mapped_writes(e, g.p, g.ds)) {
        issue_arrays_indirect(e, g.emu[3].b, g.emu[3].off);
        remember_draw(e, g.p, g.prim, g.store_restart);
        if (v->mem_mode == CG_MEM_IMPORT) mark_storage_writes<Strict>(e, g.ds);
        shader_written<Strict>(e, g.p, g.ds, 0);
    } else e.b->draws_skipped++;
    memset(e.emu, 0, sizeof e.emu);
    e.state().prim = -1, e.bound_program = 0, e.bound_pipe = VK_NULL_HANDLE, e.bound_set = nullptr, e.bound_sh_key = 0;
    forget_vertex(e);
    e.dirty |= D_TOPOLOGY | D_MISC;
    e.reset_pushed();
}

// A draw of a program whose geometry stage is emulated: the storing vertex stage with the rasteriser off (B0), the
// compute program over the input primitives (B2, B3), the draw stage and the pixel stage indirectly. A draw whose
// first two steps were made before its pass began (gs_prestep) makes only the third
template<bool Strict>
void draw_emulated(Enc &e, const CgRecHdr *h, Program *p, int prim) {
    Vk *v = e.v;
    for (size_t i = e.gs_next; i < e.gs_pre.size(); i++)
        if (e.gs_pre[i].h == h) {
            const GsDraw &g = e.gs_pre[i];
            e.gs_next = i + 1;
            if (!prepare_cpu_inputs<Strict>(e, g.ds, true)) {
                e.b->draws_skipped++;
                return;
            }
            memcpy(e.emu, g.emu, sizeof e.emu);
            gs_draw<Strict>(e, g);
            e.b->gs_draws++, e.b->gs_batched++, e.b->gs_primitives += (uint64_t)g.P * g.inst;
            if (g.standin) e.b->standin_draws++;
            return;
        }
    for (int attempt = 0; attempt < 2; attempt++) {
        GsDraw g;
        if (!gs_prepare<Strict>(e, h, p, prim, g) || !gs_store<Strict>(e, g)) return;
        end_rendering(e, PASS_GS_DRAW);
        e.in_pass = 0, v->cur_in_pass = 0;
        vk_barrier_all(e.cb);
        if (!prepare_cpu_inputs<Strict>(e, g.cs, false)) {
            e.b->draws_skipped++;
            memset(e.emu, 0, sizeof e.emu);
            if (!vk_submit_terminal(v)) begin_rendering(e, *e.pass, 1);
            reset_bindings(e);
            return;
        }
        const uint64_t gen = e.fgen;
        const int bound = push_set<Strict>(e, p, g.cs, VK_PIPELINE_BIND_POINT_COMPUTE);
        if (v->flush_gen != gen) {
            // Descriptor staging retired both the current draw's buffers and the pre-stepped draws.
            memset(e.emu, 0, sizeof e.emu);
            if (!sync_flush(e)) { e.b->draws_skipped++; return; }
            begin_rendering(e, *e.pass, 1);
            if (!e.in_pass) break;
            continue;
        }
        if (!bound) {
            begin_rendering(e, *e.pass, 1);
            memset(e.emu, 0, sizeof e.emu);
            reset_bindings(e);
            e.b->draws_skipped++;
            return;
        }
        if (g.standin) e.b->standin_draws++;
        if (!gs_dispatch<Strict>(e, g)) {
            if (!vk_submit_terminal(v)) begin_rendering(e, *e.pass, 1);
            memset(e.emu, 0, sizeof e.emu);
            e.b->draws_skipped++;
            return;
        }
        vk_barrier_all(e.cb);
        e.b->barriers += 2, e.b->gs_draws++, e.b->gs_primitives += (uint64_t)g.P * g.inst;
        if (!prepare_cpu_inputs<Strict>(e, g.ds, true)) {
            e.b->draws_skipped++;
            memset(e.emu, 0, sizeof e.emu);
            if (!vk_submit_terminal(v)) begin_rendering(e, *e.pass, 1);
            reset_bindings(e);
            return;
        }
        begin_rendering(e, *e.pass, 1);
        if (e.in_pass) gs_draw<Strict>(e, g);
        else e.b->draws_skipped++;
        return;
    }
    e.b->draws_skipped++;
}

static bool shader_may_write_guest(const Vk *v, const VkProg *vp) {
    if (!vp) return false;
    if ((vp->mirror_global_writes && v->gpages) || vp->mirror_texel_writes) return true;
    if (!vp->mirror_storage_writes) return false;
    for (uint32_t m = vp->active_stages; m; m &= m - 1) {
        const int st = std::countr_zero(m);
        if (!vp->bin[st] || !vp->bin[st]->refl) continue;
        const auto &r = *vp->bin[st]->refl;
        const auto &writes = vp->mirror_stage[st];
        for (const auto &res : std::span(r.resources, r.resource_count))
            if (res.kind == CG_SHADER_RES_STORAGE && res.bank != 254 &&
                (writes.bindings.count(res.binding) || (!writes.complete && (res.flags & CG_SHADER_RES_WRITTEN))))
                return true;
    }
    return false;
}

// Before a pass begins: steps 1 and 2 of its emulated draws, so that the pass itself is not broken at each of them
// (draw_emulated ends and begins it again around each one's dispatch). The pass's records are replayed onto the
// bound state (no draws but the emulated ones' storing draws, no clears, no counters) in a render pass instance of
// the pass's attachments, left untouched; each draw's state kept for its dispatch, made after it with a barrier on
// each side. The bound state is then as it was, nothing bound. A draw not made here is drawn the per-draw way.
// CG_VK_GS_BATCH=0: none made here (the A/B). 1: the pass profiler's timing began here (the pass's own, still open)
template<bool Strict>
int gs_prestep(Enc &e, const std::vector<Item> &items, size_t begin, const Pass &pass) {
    e.gs_pre.clear(), e.gs_next = 0;
    if (pass.gs_scan_unneeded) {
        submit_count(SM_GS_PRESTEP_SKIPPED);
        return 0;
    }
    submit_count(SM_GS_PRESTEP_SCANNED);
    Vk *v = e.v;
    const bool imports = v->mem_mode == CG_MEM_IMPORT && (v->has_host_import || v->has_placed);
    const bool pending = imports && v->import_write_seq > v->import_cpu_done;
    if (v->import_geometry_pending() || v->readback_recording_seq > v->seq_submitted ||
        (pending && v->virt)) return 0;
    // A pending import write need not cover this pass. Only precompute draws whose CPU inputs
    // are independent of it. GPU vertex reads stay after the pass-entry barrier.
    auto unsafe = [&](const VkProg *set) {
        return shader_may_write_guest(v, set) ||
               (pending && set && (set->cpu_buffer_inputs || set->has_storage_image_writes));
    };
    const uint32_t pi = items[begin].pass;
    size_t end = begin + 1;
    bool any = false;
    uint32_t checked_program = UINT32_MAX;
    Program *p = nullptr;
    uint32_t prog = e.state().program;   // (the programs drawn with, without the replay: is any emulated)
    for (; end < items.size() && !(items[end].kind == IT_END && items[end].pass == pi); end++) {
        if (items[end].kind != IT_REC) continue;
        const CgRecHdr *h = items[end].rec;
        if (h->op == CG_REC_PROGRAM && ((const CgRecProgram *)(h + 1))->stages != CG_PROGRAM_COMPUTE) {
            prog = ((const CgRecProgram *)(h + 1))->program;
            continue;
        }
        const bool direct = h->op == CG_REC_DRAW || h->op == CG_REC_DRAW_IDX;
        if (!direct && h->op != CG_REC_DRAW_IDX_IND && h->op != CG_REC_DRAW_INDIRECT &&
            h->op != CG_REC_DRAW_MESH) continue;
        if (prog != checked_program) {
            p = programs_get(e.b->progs, prog, SM_LOOKUP_GS_SCAN);
            // Prestepping could fetch indices or descriptors before an earlier draw writes them.
            if (!programs_ready(e.b->progs, p, must_draw(e)) || !p->be) return 0;
            const auto *vp = static_cast<const VkProg *>(p->be);
            if (pending && !p->texel_slots.empty()) return 0;
            const VkProg *sets[] = {vp, vp->mesh, vp->pull};
            for (const VkProg *set : sets)
                if (unsafe(set)) return 0;
            for (int t = 0; t < 5; ++t)
                for (const VkProg *set : {vp->topo[t], vp->emu_cs[t]})
                    if (unsafe(set)) return 0;
            checked_program = prog;
        }
        if (pending && p && p->emulated && h->op == CG_REC_DRAW_IDX) {
            const auto *d = (const CgRecDrawIdx *)(h + 1);
            if (d->count <= 0 || (unsigned)d->index_type > 2) return 0;
            const uint64_t bytes = (uint64_t)d->count << d->index_type;
            if (bytes > UINT64_MAX - d->ibuf) return 0;
            const PoolBuf *pb = vk_mem_find(v, d->ibuf, bytes);
            if (!pb || !pb->cpu_visible || pb->kind == POOL_COPY ||
                vk_mem_import_writer(v, d->ibuf, bytes, pb) > v->import_cpu_done ||
                vk_mem_readback_recording(v, d->ibuf, bytes)) return 0;
        }
        any |= direct && p && p->emulated;
    }
    if (!any) return 0;
    submit_count(SM_GS_PRESTEP_CANDIDATE);
    e.known_upload = nullptr;
    const char *env = getenv("CG_VK_GS_BATCH");   // (read at each such pass: the tests turn it off and on)
    if (env && !atoi(env)) return 0;
    static thread_local State s0;
    static thread_local std::vector<State> at;   // each draw's bound state, for its dispatch
    s0 = e.state(), at.clear();
    reset_bindings(e);
    begin_rendering(e, pass, 2);
    if (!e.in_pass) return 0;
    int timed = 0;
    if (v->prof) {
        e.mark_dirty(WORK_ALL);
        vk_prof_begin(v, e.prof_label);
        timed = 1;
    }
    e.no_query = 1;   // (the storing draws: not the game's occlusion queries')
    for (size_t i = begin + 1; i < end; i++) {
        if (items[i].kind != IT_REC) continue;
        const CgRecHdr *h = items[i].rec;
        if (h->op == CG_REC_COUNTER || h->op == CG_REC_CLEAR_COLOR || h->op == CG_REC_CLEAR_DS || h->op == CG_REC_DRAW_MESH ||
            h->op == CG_REC_DRAW_IDX_IND || h->op == CG_REC_DRAW_INDIRECT)
            continue;
        if (h->op != CG_REC_DRAW && h->op != CG_REC_DRAW_IDX) {
            apply(e, h);
            continue;
        }
        Program *p = programs_get(e.b->progs, e.state().program, SM_LOOKUP_GS_DRAW);
        if (!p || !p->emulated || !programs_ready(e.b->progs, p, must_draw(e))) continue;
        const VkProg *vp = (const VkProg *)p->be;
        const int prim = h->op == CG_REC_DRAW ? ((const CgRecDraw *)(h + 1))->prim : ((const CgRecDrawIdx *)(h + 1))->prim;
        int ok;
        topology(prim, &ok);
        if (!vp || (!vp->sh[CG_STAGE_VS] && !vp->mod[CG_STAGE_VS]) || !ok || !vertex_fits(e, p)) continue;
        // (a draw not made here is counted where it is drawn: these counts as they were)
        const uint64_t c0 = e.b->draws_skipped, c1 = e.b->gs_skipped, c2 = e.b->pipeline_waits, c3 = e.unsupported;
        GsDraw g;
        if (gs_prepare<Strict>(e, h, texel_program<Strict>(e, p), prim, g) && gs_store<Strict>(e, g)) {
            e.gs_pre.push_back(g), at.push_back(e.state());
        } else {
            if (!e.in_pass || vk_submit_terminal(v)) break;
            e.b->draws_skipped = c0, e.b->gs_skipped = c1, e.b->pipeline_waits = c2, e.unsupported = c3;
        }
        memset(e.emu, 0, sizeof e.emu);
    }
    e.no_query = 0;
    if (!sync_flush(e) || vk_submit_terminal(v)) {
        e.gs_pre.clear();
        timed = 0;
    } else if (e.in_pass) end_rendering(e, PASS_GS_PRESTEP);
    e.in_pass = 0, v->cur_in_pass = 0;
    if (!e.gs_pre.empty()) {
        barrier(e);
        for (size_t k = 0; k < e.gs_pre.size(); k++) {
            GsDraw &g = e.gs_pre[k];
            e.state() = at[k];
            memcpy(e.emu, g.emu, sizeof e.emu);
            if (!prepare_cpu_inputs<Strict>(e, g.cs, false)) {
                if (!sync_flush(e) || vk_submit_terminal(v)) { timed = 0; break; }
                if (k >= e.gs_pre.size()) break;
                e.gs_pre[k].h = nullptr;
                continue;
            }
            const uint64_t fg = v->flush_gen;
            const int bound = push_set<Strict>(e, g.p, g.cs, VK_PIPELINE_BIND_POINT_COMPUTE);
            if (v->flush_gen != fg) {
                // A mid-batch flush: the staging ring's bytes of these draws are free again (and B2 of those
                // dispatched not to be read): none of them made here, nothing more recorded with them
                if (!sync_flush(e)) e.gs_pre.clear();
                timed = 0;   // (its timestamp in the part sent)
                break;
            }
            if (!bound) {
                g.h = nullptr;   // (the per-draw way: skipped there)
                continue;
            }
            if (!gs_dispatch<Strict>(e, g)) {
                if (!sync_flush(e) || vk_submit_terminal(v)) { timed = 0; break; }
                if (k >= e.gs_pre.size()) break;
                e.gs_pre[k].h = nullptr;
            }
        }
        if (!e.cb || vk_submit_terminal(v)) {
            e.gs_pre.clear();
            timed = 0;
        } else if (!e.gs_pre.empty()) barrier(e);
        size_t n = 0;
        for (const GsDraw &g : e.gs_pre)
            if (g.h) e.gs_pre[n++] = g;
        e.gs_pre.resize(n);
    }
    e.state() = s0;
    memset(e.emu, 0, sizeof e.emu);
    reset_bindings(e);
    return timed;
}

// A compute dispatch (outside any pass: the builder ends the pass before one): the compute program's pipeline, its
// stage's descriptors from the compute stage's bound state (its c0 given inline by the front end), the work, and a full
// barrier on each side (its reads and writes are not tracked). A program whose stage reads bank 0 without one given
// inline (NVN 1's, whose c0 the front end does not lay out yet) is skipped and counted
// ---- storage images the GPU writes (vk_img_storage_writes): their handles as the CPU sees them, from the stage's
// inline banks or its bound uniform ranges in CPU-visible memory
struct HandleOf {
    Enc *e;
    int ss;
    bool without_wait = false, view_preflight = false;
};
template<bool Strict>
static int64_t handle_word(const HandleOf &h, uint32_t bank, uint64_t off) {
    ImportFetchScope timing(Strict && !h.view_preflight ? h.e->b : nullptr, IF_FETCH_HANDLE);
    uint32_t w = 0;
    if (const State::Inline *k = inline_bank(*h.e, h.ss, bank)) {
        if (off + 4 > k->size) return -1;
        memcpy(&w, k->data + off, 4);
        if constexpr (Strict) h.e->b->import_count(IF_HANDLE_READS);
        if (h.e->profile) h.e->profile->value[SM_HANDLE_WORDS]++;
        return w;
    }
    if (bank < 3 || bank - 3 >= CG_MAX_UBO) return -1;
    const CgRange &u = h.e->state().ubo[h.ss][bank - 3];
    if (u.size < off + 4) return -1;
    Vk *v = h.e->v;
    const uint64_t addr = u.addr + off;
    ImportDetailScope live_fetch(Strict && h.view_preflight ? h.e->b : nullptr, IF_VIEW_FETCH, true);
    // The imported word can be a copied readback destination even when its
    // buffer has no pending direct writer. Resolve it outside rendering.
    if (Strict && h.view_preflight && vk_mem_readback_pending(v, addr, 4) &&
        (h.without_wait || !vk_mem_readback_invalidate(v, addr, 4))) return -1;
    const PoolBuf *pb = vk_mem_handle_pool(v, addr, 4, h.e->profile);
    if (!pb || !pb->cpu_visible || vk_mem_copy_cpu_stale(*pb, addr, 4)) return -1;
    // A narrower, overlapping registration can select a different buffer for the word.
    if (pb->addr > u.addr && vk_mem_find(v, u.addr, u.size) != pb) return -1;
    const uint8_t *bytes;
    if (Strict && h.without_wait) {
        if (pb->kind == POOL_COPY || !vk_mem_import_word_ready(v, *pb, addr)) return -1;
        bytes = (const uint8_t *)(uintptr_t)addr;
    } else if (Strict && !v->encode_bytes && pb->kind != POOL_COPY &&
               vk_mem_import_word_ready(v, *pb, addr)) {
        bytes = vk_mem_readback_cpu(v, addr, 4) ? (const uint8_t *)(uintptr_t)addr : nullptr;
    } else bytes = vk_encode_bytes(v, addr, 4);
    if (!bytes) return -1;
    memcpy(&w, bytes, 4);
    if constexpr (Strict) {
        h.e->b->import_count(IF_HANDLE_READS);
        if (h.view_preflight) h.e->b->import_count(IF_VIEW_WORDS);
    }
    if (h.e->profile) h.e->profile->value[SM_HANDLE_WORDS]++;
    return w;
}
template<bool Strict>
static int64_t pooled_handle(void *u, const CgShaderResource &res, uint32_t k) {
    const HandleOf &h = *(const HandleOf *)u;
    if (res.flags & CG_SHADER_RES_PER_DRAW) return -1;
    const uint64_t at = (uint64_t)res.offset + ((uint64_t)k << res.size_shift);
    int64_t a = handle_word<Strict>(h, res.bank, at);
    if (a < 0 || !(res.flags & CG_SHADER_RES_SECONDARY)) return a < 0 ? -1 : (int64_t)((uint64_t)a << res.shift);
    int64_t b = handle_word<Strict>(h, res.bank2, (uint64_t)res.offset2 + ((uint64_t)k << res.size_shift));
    return b < 0 ? -1 : (int64_t)(((uint64_t)a << res.shift | (uint64_t)b << res.shift2) & 0xffffffffull);
}

static void import_dirty_view(Enc &e, uint32_t id) {
    if (id < e.v->pool_img.size())
        if (Img *im = e.v->pool_img[id]; im && im->dirty) e.import_sampled.push_back(id);
}

// Gather the dirty views the next program may use. An unresolved handle requires full validation.
// prim: the draw's primitive (-1: none), which picks a geometry-stage program's set.
static bool import_program_views(Enc &e, bool compute, bool without_wait, int prim) {
    ImportFetchScope timing(e.b, IF_FETCH_VIEWS);
    e.import_sampled.clear();
    const Program *p = encode_program(e, compute ? e.state().cprogram : e.state().program, SM_LOOKUP_BIND);
    if (!p || __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) != PROG_READY || !p->be || p->emulated)
        return false;
    const VkProg *vp = vk_precheck_set(p, compute, prim);
    if (!vp) return false;
    Vk *v = e.v;
    auto &clean = e.clean_views[compute][without_wait];
    const bool cache = !v->virt && !e.b->trace;
    if (cache && clean.hit(p, vp, v, e.state().gen)) return true;
    clean.program = nullptr;
    for (uint32_t m = vp->active_stages; m; m &= m - 1) {
        const int st = std::countr_zero(m);
        if (!vp->bin[st] || !vp->bin[st]->refl) continue;
        const auto *refl = vp->bin[st]->refl;
        HandleOf h = {&e, vp->state_of[st], without_wait, true};
        for (uint32_t i = 0; i < refl->pooled_count; ++i) {
            const auto &r = refl->pooled[i];
            if (r.kind != CG_SHADER_RES_TEXTURE && r.kind != CG_SHADER_RES_IMAGE) continue;
            if (r.count > 64 || ((r.flags & CG_SHADER_RES_PER_DRAW) && r.count > 1)) return false;
            // The dispatch record can supply different inline banks from the carried state.
            if (compute && ((r.flags & CG_SHADER_RES_PER_DRAW) || r.bank < 3 ||
                            ((r.flags & CG_SHADER_RES_SECONDARY) && r.bank2 < 3))) return false;
            // A writer may change a buffer-resident handle while its invocations read it.
            if (vp->mirror_global_writes || vp->mirror_storage_writes || vp->mirror_texel_writes) {
                if ((r.flags & CG_SHADER_RES_PER_DRAW) ||
                    (r.bank >= 3 && !inline_bank(e, h.ss, r.bank)) ||
                    ((r.flags & CG_SHADER_RES_SECONDARY) && r.bank2 >= 3 && !inline_bank(e, h.ss, r.bank2)))
                    return false;
            }
            const uint32_t count = r.count ? r.count : 1;
            for (uint32_t k = 0; k < count; ++k) {
                const int64_t handle = r.flags & CG_SHADER_RES_PER_DRAW
                    ? cg_shader_handle_eval(refl, r.handle_program,
                        [](void *u, uint32_t bank, uint32_t off) { return handle_word<true>(*static_cast<HandleOf *>(u), bank, off); }, &h)
                    : pooled_handle<true>(&h, r, k);
                if (handle < 0) return false;
                const uint32_t id = handle_tex((uint64_t)handle);
                import_dirty_view(e, id);
            }
        }
    }
    if (cache && e.import_sampled.empty()) {
        clean = {p, vp, v->pool_dirty_gen, v->import_write_epoch, v->import_write_gen, v->copy_gpu_write_epoch,
                 v->readback_write_epoch, v->pool_generation, v->flush_gen, {}};
        memcpy(clean.gen, e.state().gen, sizeof clean.gen);
    }
    return true;
}

static void refresh_import_images(Enc &e, bool resolve, bool compute, bool handles_ready, int prim) {
    Vk *v = e.v;
    const bool resume = e.in_pass;
    const int load = e.pass_storage_only ? 2 : 1;
    if (resume) {
        end_rendering(e, PASS_PART_CUT);
        e.in_pass = 0, v->cur_in_pass = 0;
    }
    // Converge merges, handle scanning, and demand pool sync: preparing one dirty view
    // can materialize an alias owner and collect page-wide marks that dirty another view
    // or arm another merge on the same operation.
    std::vector<uint32_t> prev_sampled;
    bool first_pass = true;
    for (;;) {
        const bool merged = v->import_merge_pending;
        if (merged) {
            e.mark_dirty(WORK_ALL);
            if (!vk_img_merge_pending(v) || !sync_flush(e) || vk_submit_terminal(v)) return;
            handles_ready = false;
        }
        // Handle words that a shader could have changed are read only after its recording part finishes.
        const bool known = resolve && (handles_ready || import_program_views(e, compute, false, prim));
        if (!sync_flush(e) || vk_submit_terminal(v)) return;
        if (!first_pass && known && !merged && (e.import_sampled.empty() || e.import_sampled == prev_sampled) &&
            !v->import_merge_pending)
            break;
        const uint32_t copy = v->pool_cur;
        const uint64_t dirty_add_gen = v->pool_dirty_add_gen;
        if (known) prev_sampled = e.import_sampled;
        vk_pool_sync(v, e.work_cb(), *e.b->bt, known ? &e.import_sampled : nullptr);
        if (!sync_flush(e) || vk_submit_terminal(v)) return;
        if (copy != v->pool_cur) reset_bindings(e);
        else {
            e.pools_bound[1] = VK_NULL_HANDLE;
            if (e.set0_history) e.set0_history[1].layout = VK_NULL_HANDLE;
        }
        if (v->pool_dirty_add_gen == dirty_add_gen && !v->import_merge_pending) break;
        handles_ready = false;
        first_pass = false;
    }
    if (resume) begin_rendering(e, *e.pass, load);
}

template<bool Strict>
static void mark_storage_writes(Enc &e, const VkProg *vp) {
    if (!vp->has_storage_image_writes) return;
    for (uint32_t m = vp->active_stages; m; m &= m - 1) {
        const int st = std::countr_zero(m);
        if (!vp->bin[st] || !vp->bin[st]->refl || !vp->bin[st]->refl->pooled_count) continue;
        HandleOf h = {&e, vp->state_of[st]};
        vk_img_storage_writes(e.v, vp->bin[st]->refl, pooled_handle<Strict>, &h);
    }
}

// Use the manifest hash prefix so a shader can be identified across launches.
static void shader_checkpoint(Enc &e, const Program *p, Checkpoint kind) {
    const uint8_t *h = p->hash;
    checkpoint(e, kind, (uint32_t)h[0] << 24 | (uint32_t)h[1] << 16 | (uint32_t)h[2] << 8 | h[3]);
}

template<bool Strict>
int dispatch(Enc &e, const CgRecHdr *h) {   // 1: work recorded
    Vk *v = e.v;
    const CgRecDispatch *d = (const CgRecDispatch *)(h + 1);
    Program *p = encode_program(e, e.state().cprogram, SM_LOOKUP_DISPATCH);
    e.dispatches++;
    // Always wait for compute shaders in async mode: compute dispatches populate GPU state and CPU readbacks
    // (culling, indirect args, DistanceField readback counts) that cannot be skipped without leaving stale memory.
    VkProg *vp = p && p->st[CG_STAGE_CS].present && programs_ready(e.b->progs, p, 1) ? (VkProg *)p->be : nullptr;
    if (vp) {
        p = texel_program<Strict>(e, p, d);
        vp = (VkProg *)p->be;
    }
    const char *why = !p ? "unknown" : !p->st[CG_STAGE_CS].present ? "has no compute stage"
                    : !vp ? (p->state == PROG_FAILED ? p->why : "not ready") : nullptr;
    if (!why && !vp->cs_pipe) why = "has no pipeline";
    if (!why && (vp->inline_banks[CG_STAGE_CS] & 1) && !inline_bank(e, CG_STAGE_CS, 0)) why = "reads a c0 not given";
    if (!why && e.in_pass) why = "inside a pass";
    VkBuffer ib = VK_NULL_HANDLE;
    VkDeviceSize ioff = 0;
    if (!why && d->ind && (!buf_of(v, d->ind, 12, &ib, &ioff) || (ioff & 3)))
        why = "indirect arguments missing or unaligned";
    const auto &limits = v->props.limits.maxComputeWorkGroupCount;
    if (!why && !d->ind && ((uint32_t)d->x > limits[0] || (uint32_t)d->y > limits[1] || (uint32_t)d->z > limits[2]))
        why = "dispatch exceeds device limits";
    if (why) {
        static uint64_t told[64];   // (a line for each program and reason, the first 64)
        uint64_t key = (uint64_t)e.state().cprogram << 32 | (uint32_t)(uintptr_t)why;
        int seen = 0, n = 0;
        for (uint64_t k : told) seen |= k == key, n += k != 0;
        if (!seen && n < 64) told[n] = key, vk_log(v, "core: dispatch skipped: compute program %u %s", e.state().cprogram, why);
        e.dispatches_skipped++;
        return 0;
    }
    if (!d->ind && (d->x <= 0 || d->y <= 0 || d->z <= 0)) return 0;
    if (!prepare_cpu_inputs<Strict>(e, vp, false)) {
        e.dispatches_skipped++;
        return 0;
    }
    // Compute barriers: a dispatch right after another waits for it only when the game put a barrier between them (NVN
    // orders dispatches only through nvnCommandBufferBarrier: one with nothing between may overlap on the console too);
    // the work after the last of a run waits for it (the loop's flush). CG_VK_CS_BARRIERS=1: a full barrier on each
    // side of every dispatch, as before
    static const int cs_full = getenv("CG_VK_CS_BARRIERS") && atoi(getenv("CG_VK_CS_BARRIERS"));
    if (!e.cs_open || e.cs_game || cs_full) barrier(e), e.cs_open = 0;
    else e.b->barriers_saved++;   // (still open: the dispatch before is waited for even when this one is skipped)
    e.cs_game = 0;
#ifdef __PROSPERO__
    if (d->ind) {
        const auto checked = vk_normalize_indirect(v, e.work_cb(), d->ind, 1, 0, 12, 0, 0, true);
        if (!checked.buffer) { e.dispatches_skipped++; return 0; }
        ib = checked.buffer;
        ioff = checked.offset;
        e.pools_bound[1] = VK_NULL_HANDLE;
        barrier(e);
    }
#endif
    // push_set stages inline banks / sinks first (which may flush_midbatch and reset e.cb), so bind the pipeline after.
    e.cs_c0_buf = VK_NULL_HANDLE;
    const uint64_t generation = e.fgen;
    if (!push_set<Strict>(e, p, vp, VK_PIPELINE_BIND_POINT_COMPUTE)) {
        if (v->flush_gen == generation || !sync_flush(e)) {
            e.dispatches_skipped++;
            return 0;
        }
        barrier(e);
        e.cs_c0_buf = VK_NULL_HANDLE;
        if (!push_set<Strict>(e, p, vp, VK_PIPELINE_BIND_POINT_COMPUTE)) {
            e.dispatches_skipped++;
            return 0;
        }
    }
    const ImportOutputs outputs = prepare_import_outputs<Strict>(e, vp, 1);
    if (outputs == ImportOutputs::Failed ||
        (outputs == ImportOutputs::Rebind && !push_set<Strict>(e, p, vp, VK_PIPELINE_BIND_POINT_COMPUTE))) {
        e.dispatches_skipped++;
        return 0;
    }
    // an indirect dispatch's counts into the stage's c0 where the shader reads them (NVN 2: c0 + 4), by the GPU: the
    // arguments are written earlier in the same submission
    if (d->ind && d->ind_c0 > 0 && e.cs_c0_buf && (uint64_t)d->ind_c0 + 12 <= e.cs_c0_size) {
        VkBufferCopy cp = {ioff, e.cs_c0_off + (VkDeviceSize)d->ind_c0, 12};
        vkCmdCopyBuffer(e.work_cb(), ib, e.cs_c0_buf, 1, &cp);
        barrier(e);
    }
    publish_mapped_writes(e, p, vp, d);
    vkCmdBindPipeline(e.cb, VK_PIPELINE_BIND_POINT_COMPUTE, vp->cs_pipe);
    if (v->checkpoint) shader_checkpoint(e, p, d->ind ? CP_COMPUTE_INDIRECT : CP_COMPUTE);
    if (vk_watch_begin(v, UINT32_MAX)) {
        e.mark_dirty(WORK_ALL);
        if (d->ind) vk_watch_indirect(v, d->ind, ib, ioff, 12);
        vk_watch_mark(v);
        vk_watch_work(v, {p, h->op, {(uint32_t)d->x, (uint32_t)d->y, (uint32_t)d->z}, d->ind});
    }
    if (d->ind) vkCmdDispatchIndirect(e.work_cb(WORK_COMPUTE | WORK_INDIRECT), ib, ioff);
    else vkCmdDispatch(e.work_cb(WORK_COMPUTE), (uint32_t)d->x, (uint32_t)d->y, (uint32_t)d->z);
    if (v->residency && sample_usage(v, (uint64_t(p->id) << 32) | p->id)) remember_program(v, p);
    end_watch(e);
    if (cs_full) barrier(e);
    else e.cs_open = 1;
    mark_storage_writes<Strict>(e, vp);
    shader_written<Strict>(e, p, vp, 1, d);
    return 1;
}

template<bool Strict>
void draw(Enc &e, const CgRecHdr *h, bool rebound = false) {
    Program *base;
    if (!e.in_pass || !bind_program(e, &base)) {
        e.b->draws_skipped++;
        return;
    }
    Program *p = texel_program<Strict>(e, base);
    VkProg *vp = (VkProg *)p->be;
    int prim = h->op == CG_REC_DRAW ? ((const CgRecDraw *)(h + 1))->prim
             : h->op == CG_REC_DRAW_IDX ? ((const CgRecDrawIdx *)(h + 1))->prim
             : h->op == CG_REC_DRAW_INDIRECT ? ((const CgRecDrawIndirect *)(h + 1))->prim
             : ((const CgRecDrawIdxInd *)(h + 1))->prim;
    int ok;
    VkPrimitiveTopology topo = topology(prim, &ok);
    if (!ok) {
        e.unsupported++;
        e.b->draws_skipped++;
        return;
    }
    if (!vertex_fits(e, p)) {
        e.unsupported++;
        e.b->draws_skipped++;
        return;
    }
    if (e.v->trace_draws) shader_checkpoint(e, p, (h->op == CG_REC_DRAW_IDX_IND || h->op == CG_REC_DRAW_INDIRECT) ? CP_INDIRECT : CP_DRAW);
    if (p->emulated) {
        watch_draw(e, h, p);
        draw_emulated<Strict>(e, h, p, prim);
        if (e.v->mem_mode != CG_MEM_IMPORT) {
            for (int t = 0; t < 5; t++)
                for (const VkProg *q : {vp->topo[t], vp->emu_cs[t]})
                    if (q) mark_storage_writes<Strict>(e, q);
            mark_storage_writes<Strict>(e, vp);
        }
        return;
    }
    int variant = 0;
    const int has_gs = p->st[CG_STAGE_GS].present;
    if (has_gs) {   // the set with the geometry stage for the draw's input topology
        int t = gs_input(prim);
        vp = t >= 0 ? vp->topo[t] : nullptr, variant = 1 + t;
        if (!vp) {
            e.unsupported++;
            e.b->draws_skipped++;
            return;
        }
    }
    const int store_restart = has_gs && e.state().restart && h->op == CG_REC_DRAW_IDX && prim != 0;   // (the draw key's)
    int standin = 0;   // drawn by the stand-in: its set, the vertex stage pulling
    VkPipeline pl = VK_NULL_HANDLE;
    if (e.v->pipe_mode) {   // the pipeline of this program and the state the device cannot set dynamically
        ImportDetailScope timing(Strict ? e.b : nullptr, IF_PIPELINE_RECORD, true);
        DrawKey k;
        const DrawKey *key = nullptr;
        if (!compact_pipeline_keys(e)) k = draw_key(e, p, prim, store_restart), key = &k;
        record(e, p, prim, store_restart, key);
        const uint32_t in = p->sum.st[CG_STAGE_VS].inputs;
        pl = want_real(e, p) ? draw_pipe(e, p, key, topo_class(prim), variant, in) : VK_NULL_HANDLE;
        VkProg *pull = ((VkProg *)p->be)->pull;
        if (!pl && !variant && e.v->standins && pull) {   // the real one being built: its stand-in while it is
            pl = draw_pipe(e, p, key, topo_class(prim), 0, in, true);
            if (pl) standin = 1, vp = pull;
        }
        if (!pl) {   // being built (or failed): the draw waits for a later frame
            e.b->draws_skipped++, e.b->pipeline_waits++;
            return;
        }
    } else {
        record(e, p, prim, store_restart, nullptr);
    }
    if constexpr (Strict) {
        if (!prepare_cpu_inputs<Strict>(e, vp, true)) {
            e.b->draws_skipped++;
            return;
        }
    }
    const uint64_t sh_key = set_sh_key(e, vp);
    const bool same_set = vp == e.bound_set && sh_key == e.bound_sh_key;
    if (!same_set) e.reset_pushed();   // (another layout or shader set)
    int changed = standin;
    changed |= e.set0_history && e.set0_history[0].program == vp &&
               e.set0_history[0].pool_generation != e.v->pool_generation;
    for (uint32_t m = vp->active_stages; m; m &= m - 1) {
        const int st = std::countr_zero(m);
        changed |= e.pushed_gen[st] != e.state().gen[vp->state_of[st]];
    }
    if constexpr (!Strict) {
        if (changed && !prepare_cpu_inputs<false>(e, vp, true)) {
            e.b->draws_skipped++;
            return;
        }
    }
    {
        ImportDetailScope timing(Strict ? e.b : nullptr, IF_DYNAMIC_RECORD, true);
        bind_set(e, p, vp, sh_key);
        if (e.v->pipe_mode) e.bound_set = vp;
        if (pl && pl != e.bound_pipe) vkCmdBindPipeline(e.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl), e.bound_pipe = pl;
        if (prim != e.state().prim) vkCmdSetPrimitiveTopology(e.cb, topo), e.state().prim = prim;
        viewport_count(e, vp);
        set_dynamic(e, base);
        if (standin) {   // no vertex input: the stage pulls its attributes from the streams as storage buffers
            if (!pull_bind(e, p)) {
                e.b->draws_skipped++;
                return;
            }
            empty_vertex_input(e);
            forget_vertex(e);
            e.b->standin_draws++;
        } else {
            set_vertex(e, p);
        }    }

    // one push of every stage's descriptors (one push-descriptor set a layout) when any stage's bindings changed; a
    // stand-in's every draw (its layout block is the draw's)
    if (changed) {
        static thread_local Writes wr;
        // Desktop writers and CPU-sourced handles need the full publication and invalidation path.
        const bool reuse_stages = Strict || (!vp->has_shader_writes && !vp->cpu_buffer_inputs);
        const bool partial = reuse_stages && same_set && !standin && !vp->use_desc_set && !e.b->trace &&
                             e.v->push_set0_delta && e.set0_history &&
                             e.set0_history[0].program == vp && e.set0_history[0].layout == vp->layout &&
                             e.set0_history[0].generation == e.v->flush_gen &&
                             e.set0_history[0].pool_generation == e.v->pool_generation;
        bool partial_ok = false;
        if (partial) {
            Set0History &last = e.set0_history[0];
            static thread_local VkWriteDescriptorSet delta[Writes::CAP];
            uint32_t delta_n = 0;
            bool ok = true;
            for (uint32_t m = vp->active_stages; m; m &= m - 1) {
                const int st = std::countr_zero(m);
                if (e.pushed_gen[st] == e.state().gen[vp->state_of[st]]) continue;
                wr.reset(true);
                const uint32_t base_idx = last.stage_begin[st];
                const bool complete = e.pushed_gen[st] && last.stage_count[st] == vp->binding_meta[st].size();
                std::bitset<Writes::CAP> retained;
                push_stage<Strict>(e, p, vp, st, wr, complete ? &retained : nullptr,
                                   complete ? last.writes + base_idx : nullptr);
                if (wr.bad || e.v->flush_gen != last.generation || e.v->pool_generation != last.pool_generation ||
                    wr.n != last.stage_count[st]) {
                    ok = false;
                    break;
                }
                for (uint32_t i = 0; i < wr.n; ++i) {
                    if (retained[i]) continue;
                    const BufferBinding &next = wr.bindings[i];
                    BufferBinding &prev = last.writes[base_idx + i];
                    if (prev.matches(next)) {
                        prev.inline_descriptor = next.inline_descriptor;
                        continue;
                    }
                    prev = next;
                    delta[delta_n++] = prev.write();
                }
                if (vp->mirror_storage_writes) {
                    e.stage_storage_writes[st] = wr.import_writes;
                    e.stage_storage_ranges[st] = wr.import_ranges;
                }
                e.remember_pushed(vp, st);
            }
            if (ok) {
                if constexpr (Strict) e.b->import_count(IF_SET0_BUILDS);
                if (vp->mirror_storage_writes) {
                    e.import_storage_writes[0].clear();
                    e.import_storage_ranges[0].clear();
                    for (uint32_t m = vp->active_stages; m; m &= m - 1) {
                        const int st = std::countr_zero(m);
                        e.import_storage_writes[0].insert(e.import_storage_writes[0].end(),
                                                          e.stage_storage_writes[st].begin(),
                                                          e.stage_storage_writes[st].end());
                        e.import_storage_ranges[0].insert(e.import_storage_ranges[0].end(),
                                                          e.stage_storage_ranges[st].begin(),
                                                          e.stage_storage_ranges[st].end());
                    }
                    e.import_outputs[0].program = nullptr;
                }
                if (!e.mirror_publications.empty()) [[unlikely]]
                    if (!publish_mirror_writes_pending(e)) {
                        e.reset_pushed();
                        last.layout = VK_NULL_HANDLE, last.program = nullptr;
                        e.b->draws_skipped++;
                        return;
                    }
                if (delta_n) {
                    ImportDetailScope timing(Strict ? e.b : nullptr, IF_DESC_EMIT_RECORD, true);
                    vkCmdPushDescriptorSetKHR(e.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, vp->layout, 0, delta_n, delta);
                    if constexpr (Strict) e.b->import_count(IF_SET0_WRITES, delta_n);
                }
                if (e.profile && last.count) {
                    e.profile->value[SM_PUSH_SETS]++;
                    e.profile->value[SM_PUSH_WRITES] += last.count;
                    e.profile->value[SM_PUSH_REPEATED] += last.count - delta_n;
                    e.profile->value[SM_PUSH_ELIDABLE] += delta_n == 0;
                }
                profile_push_set0(e, delta_n, last.count);
                if (e.pools_bound[0] != vp->layout) {
                    e.pools_bound[0] = VK_NULL_HANDLE;
                    bind_pools(e, vp->layout, VK_PIPELINE_BIND_POINT_GRAPHICS);
                }
                partial_ok = true;
            } else {
                last.layout = VK_NULL_HANDLE, last.program = nullptr;
                e.reset_pushed();
            }
        }
        if (!partial_ok) {
            wr.reset(e.v->push_set0_delta && !standin && !vp->use_desc_set && !e.b->trace);
            uint16_t stage_begin[CG_STAGES] = {}, stage_count[CG_STAGES] = {};
            for (uint32_t m = vp->active_stages; m; m &= m - 1) {
                const int st = std::countr_zero(m);
                stage_begin[st] = (uint16_t)wr.n;
                const size_t w0 = wr.import_writes.size();
                const size_t r0 = wr.import_ranges.size();
                push_stage<Strict>(e, p, vp, st, wr);
                stage_count[st] = (uint16_t)(wr.n - stage_begin[st]);
                if constexpr (Strict) {
                    if (vp->mirror_storage_writes) {
                        e.stage_storage_writes[st].assign(wr.import_writes.begin() + w0, wr.import_writes.end());
                        e.stage_storage_ranges[st].assign(wr.import_ranges.begin() + r0, wr.import_ranges.end());
                    }
                }
                e.remember_pushed(vp, st);
            }
            if (e.b->trace)
                for (uint32_t i = 0; i < wr.n; i++)
                    vk_log(e.v, "core:   push binding %u type %d buffer %p+%llu range %llu image %p sampler %p", wr.w[i].dstBinding,
                           (int)wr.w[i].descriptorType, wr.w[i].pBufferInfo ? (void *)wr.w[i].pBufferInfo->buffer : nullptr,
                           wr.w[i].pBufferInfo ? (unsigned long long)wr.w[i].pBufferInfo->offset : 0ull,
                           wr.w[i].pBufferInfo ? (unsigned long long)wr.w[i].pBufferInfo->range : 0ull,
                           wr.w[i].pImageInfo ? (void *)wr.w[i].pImageInfo->imageView : nullptr,
                           wr.w[i].pImageInfo ? (void *)wr.w[i].pImageInfo->sampler : nullptr);
            if (!bind_set0<Strict>(e, vp, VK_PIPELINE_BIND_POINT_GRAPHICS, wr)) {
                e.reset_pushed();   // (the next draw tries again)
                if (e.set0_history) e.set0_history[0].program = nullptr;
                if (standin) pull_unbind(e);
                e.b->draws_skipped++;
                return;
            }
            if (reuse_stages && e.set0_history && !standin && !vp->use_desc_set && !e.b->trace &&
                e.set0_history[0].layout == vp->layout && e.set0_history[0].generation == e.v->flush_gen) {
                e.set0_history[0].program = vp;
                memcpy(e.set0_history[0].stage_begin, stage_begin, sizeof stage_begin);
                memcpy(e.set0_history[0].stage_count, stage_count, sizeof stage_count);
            } else if (e.set0_history) {
                e.set0_history[0].program = nullptr;
            }
            if (e.pools_bound[0] != vp->layout) e.pools_bound[0] = VK_NULL_HANDLE;
            bind_pools(e, vp->layout, VK_PIPELINE_BIND_POINT_GRAPHICS);
            if (standin) {
                pull_unbind(e);
                e.reset_pushed();   // (the next draw pushes its own)
            }
        }
    }
    const ImportOutputs outputs = prepare_import_outputs<Strict>(e, vp, 0);
    if (outputs != ImportOutputs::Ready) {
        if (outputs == ImportOutputs::Rebind && !rebound) draw<Strict>(e, h, true);
        else e.b->draws_skipped++;
        return;
    }
    push_consts(e, vp, p);
    if (e.b->trace) {
        State &s = e.state();
        char vb[256] = "";
        size_t at = 0;
        for (int i = 0; i < CG_MAX_VERTEX; i++)
            if (s.va[i].format && s.va[i].stream < CG_MAX_VERTEX && (p->sum.st[CG_STAGE_VS].inputs >> i & 1) && at + 1 < sizeof vb) {
                int w = snprintf(vb + at, sizeof vb - at, " a%d:fmt%#x+%u s%u(%#llx+%llu stride %u%s)", i, s.va[i].format,
                                 s.va[i].offset, s.va[i].stream, (unsigned long long)s.vb[s.va[i].stream].addr,
                                 (unsigned long long)s.vb[s.va[i].stream].size, s.stride[s.va[i].stream],
                                 vk_mem_find(e.v, s.vb[s.va[i].stream].addr, 1) ? "" : " NOT IN A POOL");
                if (w > 0) at += (size_t)w < sizeof vb - at ? (size_t)w : sizeof vb - 1 - at;
            }
        for (int i = 0; i < CG_MAX_VERTEX; i++)   // (each attribute's first element as the CPU has it, as words)
            if (s.va[i].format && s.va[i].stream < CG_MAX_VERTEX && (p->sum.st[CG_STAGE_VS].inputs >> i & 1)) {
                uint64_t a = s.vb[s.va[i].stream].addr + s.va[i].offset;
                const PoolBuf *pa = vk_mem_find(e.v, a, 16);
                const uint32_t *wv = pa && pa->cpu_visible ? (const uint32_t *)(uintptr_t)a : nullptr;
                if (wv) vk_log(e.v, "core:   attribute %d (format %#x) element 0: %08x %08x %08x %08x", i, s.va[i].format, wv[0], wv[1], wv[2], wv[3]);
            }
        const PoolBuf *vp0 = s.vb[0].addr ? vk_mem_find(e.v, s.vb[0].addr, 96) : nullptr;
        if (vp0 && vp0->cpu_visible) {   // (a version in scratch has no CPU copy)
            const float *g = (const float *)(uintptr_t)s.vb[0].addr;
            vk_log(e.v, "core:   vertex 0 (cpu): %g %g %g | %08x | %g %g ; vertex 1: %g %g %g", g[0], g[1], g[2],
                   ((const uint32_t *)g)[3], g[4], g[5], g[6], g[7], g[8]);
        }
        auto stage_key = [&](int st) {   // (the start of the stage's key: its file in the cache's stages/)
            return (uint32_t)p->stage_hash[st][0] << 24 | (uint32_t)p->stage_hash[st][1] << 16 |
                   (uint32_t)p->stage_hash[st][2] << 8 | p->stage_hash[st][3];
        };
        vk_log(e.v, "core: draw op %s prim %d prog %u (fs %08x vs %08x): vp %.0f,%.0f %.0fx%.0f depth %.2f..%.2f sc %d,%d "
               "%dx%d blend en %#x [%u %u %u %u %u %u] chmask %#x ds test %u write %u func %u cull %u%s",
               cg_rec_op_name(h->op), prim, s.program, stage_key(CG_STAGE_FS), stage_key(CG_STAGE_VS), s.vp[0][0], s.vp[0][1], s.vp[0][2], s.vp[0][3], s.dr[0][0], s.dr[0][1],
               s.sc[0][0], s.sc[0][1], s.sc[0][2], s.sc[0][3], s.blend_en, s.blend[0][1], s.blend[0][2], s.blend[0][3],
               s.blend[0][4], s.blend[0][5], s.blend[0][6], s.chmask, s.ds[0], s.ds[1], s.ds[2], s.poly[0], vb);
        for (int st = 0; st < CG_STAGES; st++)
            if (vp->set_of[st] >= 0 && vp->bin[st] && vp->bin[st]->refl) {
                const CgShaderReflection *r = vp->bin[st]->refl;
                for (uint32_t i = 0; i < r->resource_count; i++) {
                    const CgShaderResource &res = r->resources[i];
                    if (res.kind == CG_SHADER_RES_UNIFORM) {
                        const CgRange u = res.bank >= 3 ? s.ubo[st][res.bank - 3] : CgRange{0, 0};
                        const PoolBuf *pb = res.bank >= 3 ? vk_mem_find(e.v, u.addr, 1) : nullptr;
                        float f[8] = {0};
                        if (pb && pb->cpu_visible && u.size >= 32) memcpy(f, (const void *)(uintptr_t)u.addr, 32);
                        if (pb && pb->cpu_visible && u.size >= 176) {   // (its first 128 floats, labelled by bank)
                            char line[4096];
                            size_t at = 0;
                            const float *g = (const float *)(uintptr_t)u.addr;
                            const int nk = u.size / 4 < 128 ? (int)(u.size / 4) : 128;
                            for (int k = 0; k < nk && at + 1 < sizeof line; k++) {
                                int w = snprintf(line + at, sizeof line - at, " %g", g[k]);
                                if (w > 0) at += (size_t)w < sizeof line - at ? (size_t)w : sizeof line - 1 - at;
                            }
                            vk_log(e.v, "core:   c%u floats:%s", res.bank, line);
                        }
                        vk_log(e.v, "core:   stage %d binding %u: c%u (%#llx+%llu)%s cpu %g %g %g %g %g %g %g %g", st, res.binding,
                               res.bank, (unsigned long long)u.addr, (unsigned long long)u.size,
                               res.bank >= 3 && !pb ? " NOT IN A POOL" : "", f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
                    } else {
                        vk_log(e.v, "core:   stage %d binding %u: kind %u (not bound)", st, res.binding, res.kind);
                    }
                }
                for (uint32_t i = 0; i < r->pooled_count; i++) {   // (what it reads through the descriptor pools)
                    const CgShaderResource &res = r->pooled[i];
                    const State::Inline *k = res.bank == 2 ? inline_bank(e, st, 2) : nullptr;
                    uint32_t hh = 0;
                    if (k && res.offset + 4 <= k->size) memcpy(&hh, k->data + res.offset, 4);
                    if (!k && res.bank >= 3 && res.bank - 3 < CG_MAX_UBO) {   // (the CPU's bytes of a uniform bank)
                        const CgRange u = s.ubo[st][res.bank - 3];
                        const PoolBuf *pb = u.size > res.offset + 4 ? vk_mem_find(e.v, u.addr + res.offset, 4) : nullptr;
                        if (pb && pb->cpu_visible) memcpy(&hh, (const void *)(uintptr_t)(u.addr + res.offset), 4), k = &s.cbank[0][0];
                    }
                    const TexEntry *t = k ? e.b->bt->texture(handle_tex(hh)) : nullptr;
                    const PoolBuf *tp = t ? vk_mem_find(e.v, t->img.addr, 1) : nullptr;
                    if (t && tp && tp->cpu_visible) {   // (how much of its storage the CPU sees is not zero)
                        uint64_t n = t->img.size < 65536 ? t->img.size : 65536, nz = 0;
                        for (uint64_t q = 0; q < n; q++) nz += ((const uint8_t *)(uintptr_t)t->img.addr)[q] != 0;
                        Img *im = vk_img_get(e.v, &t->img, 0);
                        vk_log(e.v, "core:     its storage: %llu of the first %llu bytes not zero; image %s gpu_written %d", (unsigned long long)nz,
                               (unsigned long long)n, im ? "made" : "NONE", im ? im->gpu_written : -1);
                    }
                    vk_log(e.v, "core:   stage %d pool binding %u: kind %u, handle from c%u+%#x%s%#x -> %s %ux%u fmt %#x target %u at %#llx%s",
                           st, res.binding, res.kind, res.bank, res.offset, k ? " = " : " (in GPU memory) ", hh,
                           t ? "texture" : "-", t ? t->img.width : 0, t ? t->img.height : 0, t ? t->img.format : 0,
                           t ? t->img.target : 0, t ? (unsigned long long)t->img.addr : 0ull,
                           !t ? "" : !tp ? " (in no pool)" : tp->cpu_visible ? " (CPU-visible)" : " (GPU-only)");
                }
            }
    }
    if (issue<Strict>(e, h, p, vp, standin)) {
        watch_draw(e, h, p);
        remember_draw(e, p, prim, store_restart);
        mark_storage_writes<Strict>(e, vp);
        shader_written<Strict>(e, p, vp, 0);
    }
}

// ---- mesh draws (CG_REC_DRAW_MESH; NVN 2's DrawMeshTasks*)

static void prepare_pass_indirect(Enc &e, const Pass &pass, const std::vector<Item> &items, size_t begin) {
    Vk *v = e.v;
    e.indirect.clear();
    if (!(pass.indirect & (PASS_INDIRECT_NORMALIZE |
                           (single_indirect_count(v, true) ? 0 : PASS_INDIRECT_INDEXED) |
                           (single_indirect_count(v, false) ? 0 : PASS_INDIRECT_ARRAYS)))) return;
    for (size_t i = begin + 1; i < items.size() && items[i].kind == IT_REC; ++i) {
        const CgRecHdr *h = items[i].rec;
        uint64_t address, count = 0;
        uint32_t draws = 1, stride = 0, bytes, index_limit = 0;
#ifdef __PROSPERO__
        uint64_t ibuf = 0;
        int index_type = -1;
#endif
        if (h->op == CG_REC_DRAW_IDX_IND && !single_indirect_count(v, true)) {
            const auto &d = *(const CgRecDrawIdxInd *)(h + 1);
            address = d.ind;
            bytes = 20;
#ifdef __PROSPERO__
            ibuf = d.ibuf, index_type = d.index_type;
#endif
        } else if (h->op == CG_REC_DRAW_INDIRECT) {
            const auto &d = *(const CgRecDrawIndirect *)(h + 1);
            const bool indexed = d.index_type >= 0;
            if (d.draws == 1 && !d.count && single_indirect_count(v, indexed)) continue;
            address = d.ind, count = d.count, draws = d.draws, stride = d.stride, bytes = indexed ? 20 : 16;
#ifdef __PROSPERO__
            ibuf = d.ibuf, index_type = d.index_type;
#endif
        } else if (h->op == CG_REC_DRAW_MESH && v->has_mesh) {
            const auto &d = *(const CgRecDrawMesh *)(h + 1);
            if (d.kind != CG_MESH_INDIRECT && d.kind != CG_MESH_INDIRECT_3D) continue;
            address = d.ind, count = d.count, draws = d.draws, stride = d.stride, bytes = d.kind == CG_MESH_INDIRECT ? 8 : 12;
        } else {
            continue;
        }
#ifdef __PROSPERO__
        if (bytes == sizeof(VkDrawIndexedIndirectCommand)) {
            if (index_type < 0 || index_type > 2) continue;
            const uint64_t element = 1u << index_type;
            const PoolBuf *pool = vk_mem_buf(v, ibuf, element);
            if (!pool) continue;
            const auto offset = ibuf - pool->addr;
            if (offset % element) continue;
            index_limit = (uint32_t)std::min<uint64_t>((pool->size - offset) / element, UINT32_MAX);
        }
#endif
        if (e.indirect.empty()) barrier(e);
        e.indirect.emplace_back(h, vk_normalize_indirect(v, e.work_cb(), address, draws, stride, bytes, count, index_limit));
        e.pools_bound[1] = VK_NULL_HANDLE;
    }
    // begin_rendering orders the compute writes before indirect reads.
}

// The workgroups of a direct draw within the device's limits (x with or without a task stage, and the total); 0: none
static uint32_t mesh_groups(const Vk *v, int task, uint32_t x, uint32_t y, uint32_t z, uint32_t out[3]) {
    const uint32_t mx = task ? v->mesh_max_task_x : v->mesh_max_mesh_x, tot = task ? v->mesh_max_task_total : v->mesh_max_mesh_total;
    out[0] = x < mx ? x : mx, out[1] = y, out[2] = z;
    if (!out[0] || !out[1] || !out[2]) return 0;
    // (y and z: NVN's 3D draws, taken as they are; x is cut to keep the total within the device's)
    const uint64_t yz = (uint64_t)out[1] * out[2];
    if ((uint64_t)out[0] * yz > tot) out[0] = (uint32_t)(tot / yz);
    return out[0] != 0;
}

template<bool Strict>
void draw_mesh(Enc &e, const CgRecHdr *h, bool rebound = false) {
    Vk *v = e.v;
    const CgRecDrawMesh *d = (const CgRecDrawMesh *)(h + 1);
    auto skip = [&](const char *why) {
        static uint64_t told[16];   // (a line for each reason, the first time)
        int seen = 0, n = 0;
        for (uint64_t k : told) seen |= k == (uint64_t)(uintptr_t)why, n += k != 0;
        if (!seen && n < 16) told[n] = (uint64_t)(uintptr_t)why, vk_log(v, "core: mesh draw skipped (program %u): %s (logged once)", e.state().program, why);
        e.b->draws_skipped++, e.b->mesh_skipped++;
    };
    if (!v->has_mesh) return skip(v->cfg->no_mesh_shaders ? "mesh shaders turned off" : "the device has no VK_EXT_mesh_shader");
    if (!e.in_pass) return skip("outside a pass");
    Program *p = encode_program(e, e.state().program, SM_LOOKUP_MESH);
    if (!p || !programs_ready(e.b->progs, p, must_draw(e)))
        return skip(p && p->state == PROG_FAILED ? "its program failed" : "its program is not ready");
    const Program *base = p;
    p = texel_program<Strict>(e, p);
    VkProg *vp = p->be ? ((VkProg *)p->be)->mesh : nullptr;
    if (!p->st[CG_STAGE_MESH].present) return skip("its program has no mesh stage");
    if (!vp) return skip(p->st[CG_STAGE_TASK].present && !v->has_task ? "the device has no task stages" : "no mesh set");
    if (e.bound_program != e.state().program) e.bound_program = e.state().program, e.dirty |= D_MASK;
    IndirectDraws args;
    if (d->kind == CG_MESH_INDIRECT || d->kind == CG_MESH_INDIRECT_3D) {
        if (!d->draws) return;
        args = prepared_indirect(e, h);
        if (!args.draws) return skip("its indirect records could not be normalized");
    } else if (d->kind != CG_MESH_DIRECT && d->kind != CG_MESH_DIRECT_3D) {
        return skip("an unknown kind");
    }
    uint32_t g[3] = {0, 0, 0};
    const int task = p->st[CG_STAGE_TASK].present;
    if (d->kind == CG_MESH_DIRECT) {
        static int told;
        if (d->x && told++ < 4) vk_log(v, "core: DrawMeshTasks with first %u (count %u): drawn from workgroup 0", d->x, d->y);
        if (!mesh_groups(v, task, d->y, 1, 1, g)) return;   // (no workgroups: nothing to draw)
        if (g[0] != d->y && told++ < 8) vk_log(v, "core: DrawMeshTasks of %u workgroups: %u, the device's most", d->y, g[0]);
    } else if (d->kind == CG_MESH_DIRECT_3D && !mesh_groups(v, task, d->x, d->y, d->z, g)) {
        return;
    }
    VkPipeline pl = VK_NULL_HANDLE;
    if (v->pipe_mode) {
        ImportDetailScope timing(Strict ? e.b : nullptr, IF_PIPELINE_RECORD, true);
        DrawKey k;
        const DrawKey *key = nullptr;
        if (!compact_pipeline_keys(e)) k = draw_key(e, p, PIPE_PRIM_MESH, 0), key = &k;
        record(e, p, PIPE_PRIM_MESH, 0, key);
        pl = draw_pipe(e, p, key, 2, PIPE_VARIANT_MESH, 0);
        if (!pl) {   // being built (or failed): the draw waits for a later frame
            e.b->draws_skipped++, e.b->pipeline_waits++;
            return;
        }
    } else {
        record(e, p, PIPE_PRIM_MESH, 0, nullptr);
    }
    if constexpr (Strict) {
        if (!prepare_cpu_inputs<Strict>(e, vp, true)) {
            e.b->draws_skipped++;
            return;
        }
    }
    const uint64_t sh_key = set_sh_key(e, vp);
    if (vp != e.bound_set || sh_key != e.bound_sh_key) e.reset_pushed();   // (another layout or shader set)
    int changed = 0;
    for (uint32_t m = vp->active_stages; m; m &= m - 1) {
        const int st = std::countr_zero(m);
        changed |= e.pushed_gen[st] != e.state().gen[vp->state_of[st]];
    }
    if constexpr (!Strict) {
        if (changed && !prepare_cpu_inputs<false>(e, vp, true)) {
            e.b->draws_skipped++;
            return;
        }
    }
    {
        ImportDetailScope timing(Strict ? e.b : nullptr, IF_DYNAMIC_RECORD, true);
        bind_set(e, p, vp, sh_key);
        if (v->pipe_mode) e.bound_set = vp;
        if (pl && pl != e.bound_pipe) vkCmdBindPipeline(e.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl), e.bound_pipe = pl;
        viewport_count(e, vp);
        set_dynamic(e, base);
    }
    if (changed) {
        static thread_local Writes wr;
        wr.reset(e.v->push_set0_delta && !vp->use_desc_set && !e.b->trace);
        for (uint32_t m = vp->active_stages; m; m &= m - 1) {
            const int st = std::countr_zero(m);
            push_stage<Strict>(e, p, vp, st, wr);
            e.remember_pushed(vp, st);
        }
        if (!bind_set0<Strict>(e, vp, VK_PIPELINE_BIND_POINT_GRAPHICS, wr)) {
            e.reset_pushed();   // (the next draw tries again)
            e.b->draws_skipped++, e.b->mesh_skipped++;
            return;
        }
        if (e.pools_bound[0] != vp->layout) e.pools_bound[0] = VK_NULL_HANDLE;
        bind_pools(e, vp->layout, VK_PIPELINE_BIND_POINT_GRAPHICS);
    }
    const ImportOutputs outputs = prepare_import_outputs<Strict>(e, vp, 0);
    if (outputs != ImportOutputs::Ready) {
        if (outputs == ImportOutputs::Rebind && !rebound) draw_mesh<Strict>(e, h, true);
        else skip("storage ownership preparation failed");
        return;
    }
    push_consts(e, vp, p);
    if (!publish_mapped_writes(e, p, vp)) return skip("attachment restart failed");
    if (e.b->trace)
        vk_log(v, "core: draw op DRAW_MESH kind %d prog %u: %u %u %u, indirect %#llx (%u, stride %u) count %#llx", d->kind,
               e.state().program, d->x, d->y, d->z, (unsigned long long)d->ind, d->draws, d->stride, (unsigned long long)d->count);
    {
        ImportDetailScope timing(Strict ? e.b : nullptr, IF_DRAW_COMMAND, true);
        query_draw(e, 0);
        if (v->trace_draws) shader_checkpoint(e, p, CP_MESH);
        if (v->watch_thread)
            vk_watch_work(v, {p, h->op, {(uint32_t)d->kind, d->x, d->y, d->z, d->draws, d->stride}, d->ind, 0, d->count});
        const uint32_t shader_mask = (!vp || vp->has_shader_writes || e.v->shader_access_address) ? WORK_GFX_SHADER : 0;
        const uint32_t draw_mask = WORK_GFX_READ | shader_mask;
        const uint32_t indirect_mask = draw_mask | WORK_INDIRECT;
        if (d->kind == CG_MESH_DIRECT || d->kind == CG_MESH_DIRECT_3D)
            vkCmdDrawMeshTasksEXT(e.work_cb(draw_mask), g[0], g[1], g[2]);
        else if (args.counted)
            vkCmdDrawMeshTasksIndirectCountEXT(e.work_cb(indirect_mask), args.buffer, args.offset, args.buffer, args.offset - sizeof(uint32_t),
                                             args.draws, args.stride);
        else vkCmdDrawMeshTasksIndirectEXT(e.work_cb(indirect_mask), args.buffer, args.offset, args.draws, args.stride);
        query_draw(e, 1);
    }
    remember_draw(e, p, PIPE_PRIM_MESH, 0);
    e.b->mesh_draws++;
    // (a mesh pipeline has no vertex input, topology or restart state: a vertex draw after it sets them again)
    forget_vertex(e);
    e.dirty |= D_TOPOLOGY, e.state().prim = -1;
    e.emitted_dynamic &= ~D_TOPOLOGY;
    mark_storage_writes<Strict>(e, vp);
    shader_written<Strict>(e, p, vp, 0);
}

// The pass's rendering; load: 1, every attachment loaded (the pass again, after the geometry emulation's dispatch);
// 2, every attachment left as it is, neither loaded where the device can leave it nor stored (gs_prestep's storing
// draws, the rasteriser off)
static Img *begin_image(Enc &e, const Attach &att) {
    if (e.profile) {
        e.profile->value[SM_BEGIN_IMG_GET]++;
        e.xs->attachment_lookups.begun.push_back(att.key);
    }
    return vk_img_get(e.v, &att.img, 1);
}

static VkImageView begin_view(Enc &e, Img *im, const CgView &view) {
    const auto handle = vk_img_view(e.v, im, &view, 1);
    if (e.profile) {
        e.profile->value[SM_BEGIN_VIEW_GET]++;
        if (handle) e.xs->attachment_lookups.views.push_back(handle);
    }
    return handle;
}

void begin_rendering(Enc &e, const Pass &p, int load) {
    Vk *v = e.v;
    if (!v->cur_cb) return;
    // (pass.cpp "Store actions": an attachment loaded and never written in the pass keeps its memory; CG_VK_STORE_KEEP=0
    // stores every attachment, the A/B)
    static const int keep_on = !(getenv("CG_VK_STORE_KEEP") && !atoi(getenv("CG_VK_STORE_KEEP")));
    auto keeps = [&](uint32_t slot) {
        if (load == 2) return 1;
        if (!keep_on) return 0;
        if (slot < CG_MAX_COLOR) return p.load[slot] == LOAD_LOAD && !p.wrote[slot] ? 1 : 0;
        return p.load_depth == LOAD_LOAD && p.load_stencil == LOAD_LOAD && !p.wrote_depth && !p.wrote_stencil ? 1 : 0;
    };
    VkRenderingAttachmentInfo ca[CG_MAX_COLOR], da, sa;
    Img *colors[CG_MAX_COLOR] = {}, *depth = nullptr;
    uint32_t cleared_colors = 0;
    const auto ready = [&](Img *im, const Attach &att, bool clear, bool keep, uint32_t layers, uint32_t slot,
                           bool &prepared) {
        const uint32_t level = att.view.base_level;
        if (slot < CG_MAX_COLOR && (cleared_colors >> slot & 1)) return true;
        const auto mip = [level](uint32_t dim) { return level < 32 ? std::max(1u, dim >> level) : 1u; };
        const uint32_t total = im->d.target == 2 ? mip(im->d.depth) : im->layers;
        const bool full_clear = clear && !att.view.base_layer && layers == total &&
                                p.w == mip(im->d.width) && p.h == mip(im->d.height);
        if (v->strict_import && v->host.written && !full_clear && !keep && im->aspects == VK_IMAGE_ASPECT_COLOR_BIT &&
            !im->astc_bw && im->d.samples <= 1 &&
            !vk_img_owns_all(im, level, att.view.base_layer, layers) &&
            vk_img_has_writable_subresource(v, im, level, im->d.target == 2 ? 0 : att.view.base_layer, layers)) {
            // Publish the hazard before draining copies admitted before this attachment load.
            vk_img_write_back_hint_subresource(v, im, level, im->d.target == 2 ? 0 : att.view.base_layer, layers);
            vk_mem_import_drain_cpu(v);
            vk_img_collect_image_marks(v, im);
        }
        if (!vk_img_upload_pending(im, level)) return true;
        if (full_clear) {
            vk_img_prepare_overwrite(v, e.work_cb(), im);
            if (slot < CG_MAX_COLOR) cleared_colors |= 1u << slot;
            return true;
        }
        if (v->strict_import && vk_img_prepare(v, e.work_cb(), im)) {
            e.pools_bound[1] = VK_NULL_HANDLE;
            if (e.set0_history) e.set0_history[1].layout = VK_NULL_HANDLE;
            if (!im->dirty) vk_pool_clear_dirty(v, im);
            if (!sync_flush(e) || vk_submit_terminal(v)) return false;
            prepared = true;
            return !vk_img_upload_pending(im, level);
        }
        return false;
    };
    uint32_t nc = p.ncolor, layers = UINT32_MAX, color_stores = 0;
    for (uint32_t i = 0; i < nc; i++) {
        ca[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (!p.has_color[i]) continue;
        Img *im = colors[i] = begin_image(e, p.color[i]);
        if (!im) {
            e.unsupported++;
            return;
        }
        const int keep = keeps(i);
        if (!keep) color_stores |= 1u << i;
        ca[i].imageView = begin_view(e, im, p.color[i].view);
        if (!ca[i].imageView) {
            e.unsupported++;
            return;
        }
        ca[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ca[i].loadOp = p.load[i] == LOAD_CLEAR && !load ? VK_ATTACHMENT_LOAD_OP_CLEAR
                       : keep && v->has_load_none ? VK_ATTACHMENT_LOAD_OP_NONE : VK_ATTACHMENT_LOAD_OP_LOAD;
        ca[i].storeOp = keep ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
        if (format_info(p.color[i].img.format).kind == FMT_COLOR_INT) memcpy(ca[i].clearValue.color.uint32, p.clear[i].u, 16);
        else memcpy(ca[i].clearValue.color.float32, p.clear[i].f, 16);
        uint32_t nl = vk_img_view_layers(im, &p.color[i].view, 1);
        if (nl < layers) layers = nl;
    }
    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {p.w ? p.w : 1, p.h ? p.h : 1}};
    ri.colorAttachmentCount = nc, ri.pColorAttachments = ca;
    if (p.has_depth) {
        Img *im = depth = begin_image(e, p.depth);
        if (!im || !(im->aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) {
            e.unsupported++;
            return;
        }
        const int keep = keeps(CG_MAX_COLOR);
        da = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = begin_view(e, im, p.depth.view);
        if (!da.imageView) {
            e.unsupported++;
            return;
        }
        da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        da.loadOp = p.load_depth == LOAD_CLEAR && !load ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = keep ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
        if (keep && (!p.read_ds || load == 2) && v->has_load_none) da.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
        da.clearValue.depthStencil = {p.clear_depth, p.clear_stencil};
        sa = da;
        sa.loadOp = p.load_stencil == LOAD_CLEAR && !load ? VK_ATTACHMENT_LOAD_OP_CLEAR
                    : keep && (!p.read_ds || load == 2) && v->has_load_none ? VK_ATTACHMENT_LOAD_OP_NONE : VK_ATTACHMENT_LOAD_OP_LOAD;
        if (im->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ri.pDepthAttachment = &da;
        if (im->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ri.pStencilAttachment = &sa;
        uint32_t nl = vk_img_view_layers(im, &p.depth.view, 1);
        if (nl < layers) layers = nl;
    }
    if (layers == UINT32_MAX || !layers) layers = 1;
    ri.layerCount = layers;
    // Re-check attachments if preparing a later attachment materialized an alias owner
    // and collected a page-wide mark that dirtied an earlier LOAD attachment.
    bool converged = false;
    for (uint32_t round = 0; round <= nc + 1; ++round) {
        bool prepared = false;
        for (uint32_t i = 0; i < nc; i++) {
            if (colors[i] && !ready(colors[i], p.color[i], ca[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR,
                                    !(color_stores >> i & 1), layers, i, prepared)) {
                e.unsupported++;
                return;
            }
        }
        if (depth && !ready(depth, p.depth, false, keeps(CG_MAX_COLOR), layers, CG_MAX_COLOR, prepared)) {
            e.unsupported++;
            return;
        }
        if (!prepared) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        e.unsupported++;
        return;
    }
    bool retired_upload = false;
    for (uint32_t i = 0; i < nc; i++) {
        Img *im = colors[i];
        if (!(color_stores >> i & 1)) continue;
        const uint32_t level = p.color[i].view.base_level;
        // A still-pending level was admitted only for a full attachment clear.
        if ((cleared_colors >> i & 1) && vk_img_upload_pending(im, level)) {
            vk_img_retire_upload(v, im, level);
            retired_upload = true;
        }
        vk_img_gpu_wrote(v, im, level, im->d.target == 2 ? 0 : p.color[i].view.base_layer, layers);
    }
    if (retired_upload && !restore_pools(e)) return;
    if (depth && !keeps(CG_MAX_COLOR)) vk_img_gpu_wrote(v, depth, p.depth.view.base_level);
    e.pass_oneshot = 0;
    if (layers > 1) {   // (must_draw: a layered target's batches, counted once a batch)
        const CgImage *first = nc && p.has_color[0] ? &p.color[0].img : p.has_depth ? &p.depth.img : nullptr;
        auto &seen = e.xs->layered;
        if (seen.size() > 4096) seen.clear();
        ExecState::Layered &l = seen.try_emplace(first ? cg_image_key(first) : 0, ExecState::Layered{0, 0}).first->second;
        if (l.seq != v->frame_seq) l.seq = v->frame_seq, l.batches++;
        e.pass_oneshot = l.batches <= 2;
    }
    barrier(e);
    uint32_t pass_mask = WORK_GFX_READ;
    for (uint32_t i = 0; i < nc; ++i)
        if (p.has_color[i] && (ca[i].storeOp == VK_ATTACHMENT_STORE_OP_STORE || ca[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR))
            pass_mask |= WORK_COLOR_WRITE;
    if (ri.pDepthAttachment && (da.storeOp == VK_ATTACHMENT_STORE_OP_STORE || da.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR))
        pass_mask |= WORK_DEPTH_WRITE;
    if (ri.pStencilAttachment && (sa.storeOp == VK_ATTACHMENT_STORE_OP_STORE || sa.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR))
        pass_mask |= WORK_DEPTH_WRITE;
    vkCmdBeginRendering(e.work_cb(pass_mask), &ri);
    if (e.causes) {
        e.causes->nactive = 0;
        for (uint32_t i = 0; i < nc; i++)
            if (p.has_color[i]) pass_cause_attachment(e, i, p.color[i], ca[i], layers);
        if (ri.pDepthAttachment) pass_cause_attachment(e, CG_MAX_COLOR, p.depth, da, layers);
        if (ri.pStencilAttachment) pass_cause_attachment(e, CG_MAX_COLOR + 1, p.depth, sa, layers);
        if (e.causes->pending != PASS_END_COUNT) {
            pass_cause_event(e, e.causes->pending, true);
            e.causes->pending = PASS_END_COUNT;
        }
    }
    e.in_pass = 1, e.pass = &p, e.pass_layers = layers, e.rec_gen++;
    e.pass_storage_only = load == 2;
    {
        const uint32_t samples = p.ncolor && p.has_color[0] && p.color[0].img.samples > 1
                                     ? p.color[0].img.samples
                                     : p.has_depth && p.depth.img.samples > 1 ? p.depth.img.samples : 1;
        uint32_t ints = 0;
        memset(e.pass_color_fmt, 0, sizeof e.pass_color_fmt);
        for (uint32_t i = 0; i < p.ncolor && i < 8; i++)
            if (p.has_color[i]) {
                const Attach &a = p.color[i];
                const uint32_t fmt = a.view.format ? a.view.format : a.img.format;
                e.pass_color_fmt[i] = fmt;
                if (format_color_type(fmt)) ints |= 1u << i;
            }
        if (samples != e.emitted_samples) e.dirty |= D_MISC;
        e.pass_int_attachments = ints;
        if (ints != e.emitted_int_attachments) e.dirty |= D_BLEND_EQ;
    }
    v->cur_in_pass = 1;
}
static void watch_pass(Enc &e, const Pass &p, const std::vector<Item> &items, size_t first) {
    Vk *v = e.v;
    if (!vk_watch_begin(v, e.access_pass, &p)) return;
    e.mark_dirty(WORK_ALL);
    auto copy = [&](uint64_t address, uint32_t bytes) {
        // Materialized pools have already recorded their uploads. Looking them up here cannot cut the part.
        const PoolBuf *pool = address ? vk_mem_find(v, address, bytes) : nullptr;
        if (pool && pool->buf) vk_watch_indirect(v, address, pool->buf, address - pool->addr, bytes);
    };
    for (size_t i = first; i < items.size() && items[i].kind == IT_REC; i++) {
        const CgRecHdr *h = items[i].rec;
        if (h->op == CG_REC_DRAW_IDX_IND) {
            copy(((const CgRecDrawIdxInd *)(h + 1))->ind, 20);
        } else if (h->op == CG_REC_DRAW_INDIRECT) {
            const auto &d = *(const CgRecDrawIndirect *)(h + 1);
            copy(d.count, 4);
            if (d.index_type < 0) copy(d.ind, 16);
            else if (indirect_span(d.draws, d.stride, 20)) {
                const uint32_t stride = d.stride ? d.stride : 20;
                for (uint32_t j = 0; j < std::min(d.draws, 1024u); ++j) copy(d.ind + (uint64_t)j * stride, 20);
            }
        } else if (h->op == CG_REC_DRAW_MESH) {
            const auto &d = *(const CgRecDrawMesh *)(h + 1);
            if (d.kind == CG_MESH_INDIRECT || d.kind == CG_MESH_INDIRECT_3D) {
                copy(d.count, 4);
                copy(d.ind, d.kind == CG_MESH_INDIRECT ? 8 : 12);
            }
        }
    }
    vk_watch_mark(v);
}

template<bool Strict>
void begin_pass(Enc &e, const Pass &p, const std::vector<Item> &items, size_t begin) {
    if (e.v->prof) e.prof_label = vk_prof_label(e.v), e.prof_prog = 0;
    const int timed = gs_prestep<Strict>(e, items, begin, p);   // (its time the pass's)
    if (!sync_flush(e) || !e.cb || vk_submit_terminal(e.v)) return;
    watch_pass(e, p, items, begin + 1);
    begin_rendering(e, p, 0);
    if (e.in_pass && e.v->prof && !timed) {
        e.mark_dirty(WORK_ALL);
        vk_prof_begin(e.v, e.prof_label);
    }
}

// The pass profiler's description of a program: its fragment (or compute) stage's name, the start of its key
static uint32_t prof_stage(Enc &e, uint32_t id, int stage) {
    const Program *p = id ? encode_program(e, id, SM_LOOKUP_PASS_PROFILE) : nullptr;
    if (!p) return 0;
    return (uint32_t)p->stage_hash[stage][0] << 24 | (uint32_t)p->stage_hash[stage][1] << 16 |
           (uint32_t)p->stage_hash[stage][2] << 8 | p->stage_hash[stage][3];
}
static void prof_pass_end(Enc &e, const Pass &p) {
    if (!e.v->prof) return;
    e.mark_dirty(WORK_ALL);
    vk_prof_end(e.v);
    char d[160];
    const uint32_t cf = p.ncolor && p.has_color[0] ? (uint32_t)p.color[0].img.format : 0;
    const uint32_t df = p.has_depth ? (uint32_t)p.depth.img.format : 0;
    const Program *pg = e.prof_prog ? encode_program(e, e.prof_prog, SM_LOOKUP_PASS_PROFILE) : nullptr;
    snprintf(d, sizeof d, "pass %ux%u L%u c%u f%u d%u load %u%u draws %u fs %08x vs %08x%s%s", p.w, p.h, e.pass_layers,
             p.ncolor, cf, df, p.ncolor ? p.load[0] : 9, p.has_depth ? p.load_depth : 9, p.draws,
             prof_stage(e, e.prof_prog, CG_STAGE_FS), prof_stage(e, e.prof_prog, CG_STAGE_VS),
             pg && pg->st[CG_STAGE_GS].present ? " gs" : "", pg && pg->emulated ? " emulated" : "");
    vk_prof_desc(e.v, e.prof_label, d);
}

// A colour clear of some of the format's channels inside the pass: vkCmdClearAttachments writes them all, so a
// triangle is drawn over the rectangle. False: not possible, nothing recorded
static bool clear_masked_in_pass(Enc &e, const Pass &p, const CgRecClearColor *c, const VkRect2D &rect, uint32_t fmt, uint32_t mask) {
    Vk *v = e.v;
    if (e.pass_layers != 1) return false;   // (the triangle reaches the first layer only)
    ClearTargets t;
    memset(&t, 0, sizeof t);
    t.ncolor = p.ncolor, t.slot = (uint32_t)c->slot, t.type = (uint32_t)format_color_type(fmt), t.mask = mask;
    t.samples = p.color[t.slot].img.samples > 1 ? p.color[t.slot].img.samples : 1;
    for (uint32_t i = 0; i < p.ncolor; i++)   // (as pipe_build_for names a pass's formats)
        if (p.has_color[i]) t.color[i] = vk_format_dev(v, p.color[i].view.format ? p.color[i].view.format : p.color[i].img.format);
    if (p.has_depth) {
        const uint32_t df = p.depth.view.format ? p.depth.view.format : p.depth.img.format;
        const VkImageAspectFlags aspects = vk_aspects(df);
        if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) t.depth = vk_format_dev(v, df);
        if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) t.stencil = vk_format_dev(v, df);
    }
    const VkPipeline pipe = clear_pipeline(v, e.xs->clear_pipes, t);
    if (!pipe) return false;
    const VkCommandBuffer cb = e.work_cb(WORK_GFX_READ | WORK_COLOR_WRITE);
    const VkViewport vp = {(float)rect.offset.x, (float)rect.offset.y, (float)rect.extent.width, (float)rect.extent.height, 0.0f, 1.0f};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdSetViewportWithCount(cb, 1, &vp);
    vkCmdSetScissorWithCount(cb, 1, &rect);
    vkCmdPushConstants(cb, e.xs->clear_pipes.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, c->c.u);
    vkCmdDraw(cb, 3, 1, 0, 0);
    ++v->push_const_gen;
    reset_bindings(e);
    return true;
}

void clear_in_pass(Enc &e, const CgRecHdr *h) {
    const Pass &p = *e.pass;
    VkClearAttachment ca;
    uint32_t color_fmt = 0, color_mask = 0;   // a colour clear's format, and its channels when they are not all of them
    if (h->op == CG_REC_CLEAR_COLOR) {
        const CgRecClearColor *c = (const CgRecClearColor *)(h + 1);
        if ((uint32_t)c->slot >= p.ncolor || !p.has_color[c->slot]) return;
        color_fmt = p.color[c->slot].view.format ? p.color[c->slot].view.format : p.color[c->slot].img.format;
        const uint32_t channels = format_channels(color_fmt), mask = (uint32_t)c->mask & channels;
        if (!mask) return;   // (no channel of the format: nothing is written)
        if (mask != channels) color_mask = mask;
        ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, ca.colorAttachment = (uint32_t)c->slot;
        memcpy(ca.clearValue.color.uint32, c->c.u, 16);
    } else {
        const CgRecClearDs *c = (const CgRecClearDs *)(h + 1);
        ca.aspectMask = 0, ca.colorAttachment = 0;
        if (c->depth_mask) ca.aspectMask |= VK_IMAGE_ASPECT_DEPTH_BIT;
        if (c->stencil_mask) ca.aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
        Img *im = p.has_depth ? vk_img_get(e.v, &p.depth.img, 1) : nullptr;
        if (im) ca.aspectMask &= im->aspects;
        if (!ca.aspectMask) return;
        ca.clearValue.depthStencil = {c->depth, (uint32_t)c->stencil};
    }
    int64_t x = e.state().sc[0][0], y = e.state().sc[0][1], w = e.state().sc[0][2], hh = e.state().sc[0][3];
    if (x < 0) w += x, x = 0;
    if (y < 0) hh += y, y = 0;
    if (x + w > p.w) w = (int64_t)p.w - x;
    if (y + hh > p.h) hh = (int64_t)p.h - y;
    if (w <= 0 || hh <= 0) return;
    VkClearRect r = {{{(int32_t)x, (int32_t)y}, {(uint32_t)w, (uint32_t)hh}}, 0, e.pass_layers};
    if (color_mask) {
        if (clear_masked_in_pass(e, p, (const CgRecClearColor *)(h + 1), r.rect, color_fmt, color_mask)) return;
        e.unsupported++;   // (every channel is cleared, as before)
    }
    uint32_t mask = WORK_GFX_READ;
    if (ca.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) mask |= WORK_COLOR_WRITE;
    if (ca.aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) mask |= WORK_DEPTH_WRITE;
    vkCmdClearAttachments(e.work_cb(mask), 1, &ca, 1, &r);
}

// A scratch image of format fmt holding at least w x h texels and layers layers (in the general layout), for this
// batch; NULL: none could be made
Scratch *scratch_image(Enc &e, VkFormat fmt, uint32_t w, uint32_t h, uint32_t layers) {
    Vk *v = e.v;
    std::vector<Scratch> &l = e.xs->scratch;
    size_t at = l.size();
    for (size_t i = 0; i < l.size(); i++)
        if (l[i].fmt == fmt) at = i;
    if (at < l.size() && l[at].w >= w && l[at].h >= h && l[at].layers >= layers) {
        l[at].fence = e.b->fence;
        return &l[at];
    }
    Scratch t;
    t.fmt = fmt, t.w = w, t.h = h, t.layers = layers;
    if (at < l.size()) {   // (grown to the larger of both; the old one retired)
        t.w = l[at].w > w ? l[at].w : w, t.h = l[at].h > h ? l[at].h : h, t.layers = l[at].layers > layers ? l[at].layers : layers;
        e.xs->retired.push_back(l[at]);
        l.erase(l.begin() + (long)at);
    }
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D, ci.format = fmt, ci.extent = {t.w, t.h, 1}, ci.mipLevels = 1, ci.arrayLayers = t.layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT, ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(v->dev, &ci, nullptr, &t.img)) return nullptr;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(v->dev, t.img, &req);
    if (!vk_alloc(v, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &t.a, 0, 1)) {
        vkDestroyImage(v->dev, t.img, nullptr);
        return nullptr;
    }
    vkBindImageMemory(v->dev, t.img, t.a.mem, t.a.off);
    VkImageMemoryBarrier2 ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED,
                                VK_QUEUE_FAMILY_IGNORED, t.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS}};
    vk_initial_layout(v, e.work_cb(), ib);
    t.fence = e.b->fence;
    l.push_back(t);
    return &l.back();
}

static bool overwrites_level(const Img *im, uint32_t level, const CgRegion &r, uint32_t first, uint32_t slices) {
    if (level >= (im->d.levels ? im->d.levels : 1) || level >= 32) return false;
    const auto mip = [level](uint32_t size) { return std::max(1u, size >> level); };
    const uint32_t height = im->d.target == 0 || im->d.target == 3 ? 1 : mip(im->d.height);
    const uint32_t depth = im->d.target == 2 ? mip(im->d.depth) : im->layers;
    return !r.x && !r.y && !first && r.w > 0 && (uint32_t)r.w == mip(im->d.width) &&
           (uint32_t)std::max(1, r.h) == height && slices == depth;
}

// Whether level of im holds the rectangle r and count layers (a 3D image's slices) from first. A block-compressed
// level ends at a whole block.
static bool region_fits(const Img *im, uint32_t level, const CgRegion &r, int64_t first, uint32_t count) {
    if (level >= (im->d.levels ? im->d.levels : 1) || level >= 32 || r.x < 0 || r.y < 0 || r.w <= 0 || first < 0) return false;
    const auto mip = [level](uint32_t size) { return std::max(1u, size >> level); };
    const FormatInfo f = format_info(im->d.format);
    const uint64_t bw = !im->astc_bw ? f.bw : im->astc_bc ? 4 : 1, bh = !im->astc_bw ? f.bh : im->astc_bc ? 4 : 1;
    const uint64_t width = (mip(im->d.width) + bw - 1) / bw * bw;
    const uint64_t height = im->d.target == 0 || im->d.target == 3 ? 1 : (mip(im->d.height) + bh - 1) / bh * bh;
    const uint64_t depth = im->d.target == 2 ? mip(im->d.depth) : im->layers;
    return (uint64_t)r.x + (uint64_t)r.w <= width && (uint64_t)r.y + (uint64_t)std::max(1, r.h) <= height &&
           (uint64_t)first + count <= depth;
}

static bool prepare_copy_image(Enc &e, Img *im, uint32_t level, bool overwrite = false,
                               bool dst = false, uint32_t first = 0, uint32_t layers = UINT32_MAX) {
    Vk *v = e.v;
    if (dst && !overwrite && v->strict_import && v->host.written && im->aspects == VK_IMAGE_ASPECT_COLOR_BIT &&
        !im->astc_bw && im->d.samples <= 1 &&
        !vk_img_owns_all(im, level, first, layers) &&
        vk_img_has_writable_subresource(v, im, level, im->d.target == 2 ? 0 : first, layers)) {
        // Preserve writes admitted before the destination became a GPU write hazard.
        vk_img_write_back_hint_subresource(v, im, level, im->d.target == 2 ? 0 : first, layers);
        vk_mem_import_drain_cpu(v);
        vk_img_collect_image_marks(v, im);
    }
    if (!vk_img_upload_pending(im, level)) return true;
    if (overwrite) {
        vk_img_prepare_overwrite(e.v, e.work_cb(), im);
        return true;
    }
    vk_img_prepare(v, e.work_cb(), im);
    e.pools_bound[1] = VK_NULL_HANDLE;
    if (e.set0_history) e.set0_history[1].layout = VK_NULL_HANDLE;
    if (!im->dirty) vk_pool_clear_dirty(v, im);
    return restore_pools(e) && !vk_img_upload_pending(im, level);
}

static void copy_wrote(Enc &e, Img *im, uint32_t level, bool overwrite, uint32_t layer, uint32_t layers) {
    vk_img_gpu_wrote(e.v, im, level, im->d.target == 2 ? 0 : layer, layers);
    if (overwrite && vk_img_upload_pending(im, level)) {
        vk_img_retire_upload(e.v, im, level);
        restore_pools(e);
    }
}

// The channels (NVN's clear mask bits, R 1 to A 8) a colour format has
static uint32_t format_channels(uint32_t f) {
    if (f >= 0x01 && f <= 0x0c) return 0x1;   // R
    if (f >= 0x0d && f <= 0x18) return 0x3;   // RG
    if ((f >= 0x19 && f <= 0x24) || f == 0x3c || f == 0x3f || f == 0x40) return 0x7;   // RGB, RGB565, R11G11B10F, RGB9E5F
    return 0xf;
}

// The pipeline of a channel-masked clear of t's attachment
static VkPipeline clear_pipeline(Vk *v, ClearPipes &c, const ClearTargets &t) {
    const std::string key((const char *)&t, sizeof t);
    if (auto it = c.pipes.find(key); it != c.pipes.end()) return it->second;
    if (!c.layout) {
        const VkPushConstantRange push = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
        const VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &push};
        if (vkCreatePipelineLayout(v->dev, &li, nullptr, &c.layout) != VK_SUCCESS) {
            c.layout = VK_NULL_HANDLE;
            return VK_NULL_HANDLE;
        }
    }
    std::vector<uint32_t> fs(std::begin(CLEAR_FS_HEAD), std::end(CLEAR_FS_HEAD));
    for (size_t i = 0; i + 3 < fs.size(); i++)   // OpDecorate %2 Location: the attachment written
        if (fs[i] == 0x00040047u && fs[i + 1] == 2 && fs[i + 2] == 0x1e) fs[i + 3] = t.slot;
    if (t.type) fs.insert(fs.end(), {0x00040015u, 6u, 32u, t.type == 1 ? 1u : 0u});   // %6 = OpTypeInt 32, signed or not
    else fs.insert(fs.end(), {0x00030016u, 6u, 32u});                                // %6 = OpTypeFloat 32
    fs.insert(fs.end(), std::begin(CLEAR_FS_TAIL), std::end(CLEAR_FS_TAIL));
    const VkShaderModuleCreateInfo mi[2] = {
        {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof CLEAR_VS, CLEAR_VS},
        {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs.size() * sizeof(uint32_t), fs.data()}};
    VkShaderModule mod[2] = {};
    VkPipeline out = VK_NULL_HANDLE;
    if (vkCreateShaderModule(v->dev, &mi[0], nullptr, &mod[0]) == VK_SUCCESS &&
        vkCreateShaderModule(v->dev, &mi[1], nullptr, &mod[1]) == VK_SUCCESS) {
        const VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, mod[0], "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, mod[1], "main", nullptr}};
        const VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        const VkPipelineViewportStateCreateInfo vps = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL, rs.cullMode = VK_CULL_MODE_NONE, rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = (VkSampleCountFlagBits)t.samples;
        // (no depth or stencil test, nothing written there)
        const VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState cba[CG_MAX_COLOR] = {};
        cba[t.slot].colorWriteMask = (VkColorComponentFlags)t.mask;   // (the same bits; the other attachments: none)
        VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = t.ncolor, cb.pAttachments = cba;
        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
        const VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn};
        VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = t.ncolor, ri.pColorAttachmentFormats = t.color;
        ri.depthAttachmentFormat = t.depth, ri.stencilAttachmentFormat = t.stencil;
        VkGraphicsPipelineCreateInfo gi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
        gi.stageCount = 2, gi.pStages = st, gi.pVertexInputState = &vi, gi.pInputAssemblyState = &ia;
        gi.pViewportState = &vps, gi.pRasterizationState = &rs, gi.pMultisampleState = &ms, gi.pDepthStencilState = &ds;
        gi.pColorBlendState = &cb, gi.pDynamicState = &dy, gi.layout = c.layout, gi.basePipelineIndex = -1;
        if (vkCreateGraphicsPipelines(v->dev, v->pcache, 1, &gi, nullptr, &out) != VK_SUCCESS) out = VK_NULL_HANDLE;
    }
    for (VkShaderModule m : mod)
        if (m) vkDestroyShaderModule(v->dev, m, nullptr);
    if (out) c.pipes.emplace(key, out);
    return out;
}

// The rectangle and channels of a texture clear, in count layers (a 3D image's slices) from first, as an attachment in
// the view's format. False: not possible, nothing recorded
static bool clear_rect(Enc &e, Img *im, const CgRecClearImage *c, uint32_t first, uint32_t count, uint32_t fmt, uint32_t mask) {
    Vk *v = e.v;
    const FormatInfo f = format_info(fmt), own = format_info(im->d.format);
    if (im->astc_bw || im->d.target == 0 || im->d.target == 3 || !(im->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        own.kind == FMT_COMPRESSED || f.bpb != own.bpb || (f.kind != FMT_COLOR_FLOAT && f.kind != FMT_COLOR_INT)) return false;
    const VkFormat vf = fmt == im->d.format ? im->fmt : vk_format_dev(v, fmt);
    if (vf == VK_FORMAT_UNDEFINED) return false;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(v->pd, vf, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) return false;
    const uint32_t samples = im->d.samples > 1 ? im->d.samples : 1;
    // vkCmdClearAttachments writes every channel: a partial mask is a draw, a layer at a time
    const bool masked = mask != format_channels(fmt);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (masked) {
        ClearTargets t;
        memset(&t, 0, sizeof t);
        t.color[0] = vf, t.ncolor = 1, t.samples = samples, t.type = (uint32_t)format_color_type(fmt), t.mask = mask;
        if (!(pipe = clear_pipeline(v, e.xs->clear_pipes, t))) return false;
    }
    const uint32_t step = masked ? 1 : count;
    CgView view;
    memset(&view, 0, sizeof view);
    view.target = 0xff, view.format = fmt == im->d.format ? 0 : fmt;
    view.base_level = c->view.base_level, view.levels = 1, view.layers = step;
    std::vector<VkImageView> views;
    for (uint32_t i = 0; i < count; i += step) {
        view.base_layer = first + i;
        views.push_back(vk_img_view(v, im, &view, 1));
        if (!views.back()) return false;
    }
    const VkRect2D rect = {{c->r.x, c->r.y}, {(uint32_t)c->r.w, (uint32_t)std::max(1, c->r.h)}};
    VkClearAttachment ca = {};
    ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    memcpy(ca.clearValue.color.uint32, c->c.u, 16);
    for (VkImageView target : views) {
        VkRenderingAttachmentInfo at = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        at.imageView = target, at.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        at.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, at.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = rect, ri.layerCount = step, ri.colorAttachmentCount = 1, ri.pColorAttachments = &at;
        vkCmdBeginRendering(e.work_cb(), &ri);
        if (masked) {
            const VkViewport vp = {(float)rect.offset.x, (float)rect.offset.y, (float)rect.extent.width,
                                   (float)rect.extent.height, 0.0f, 1.0f};
            vkCmdBindPipeline(e.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdSetViewportWithCount(e.cb, 1, &vp);
            vkCmdSetScissorWithCount(e.cb, 1, &rect);
            vkCmdPushConstants(e.cb, e.xs->clear_pipes.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, c->c.u);
            vkCmdDraw(e.cb, 3, 1, 0, 0);
        } else {
            const VkClearRect cr = {rect, 0, step};
            vkCmdClearAttachments(e.cb, 1, &ca, 1, &cr);
        }
        vkCmdEndRendering(e.cb);
    }
    if (masked) {
        ++v->push_const_gen;
        reset_bindings(e);
    }
    return true;
}

// A multisampled colour image into a single-sampled one of another format or size (vkCmdResolveImage wants both
// alike): resolved into a scratch image of the source's format, then copied as it is into a format of the same texel
// size (a UNORM image read back through its sRGB twin, the bits unchanged) or blitted (scaled, converted). 0: not
// possible (integer and float formats mixed, a format the device cannot blit, or no scratch image)
int msaa_to_one(Enc &e, const CgRecCopyImage *c, Img *s, Img *d, uint32_t s_layer, uint32_t d_layer, uint32_t n) {
    Vk *v = e.v;
    const uint32_t sh = (uint32_t)(c->sr.h > 0 ? c->sr.h : 1), dh = (uint32_t)(c->dr.h > 0 ? c->dr.h : 1);
    const FormatInfo sf = format_info(c->src.format), df = format_info(c->dst.format);
    const int same_extent = c->sr.w == c->dr.w && sh == dh;
    const int as_is = same_extent && sf.bw == 1 && df.bw == 1 && sf.bpb == df.bpb;   // (size-compatible formats)
    const int ints = (sf.kind == FMT_COLOR_INT) + (df.kind == FMT_COLOR_INT);
    if (!as_is) {
        if (ints) return 0;   // (a blit converts between float formats or alike integer ones: not taken)
        VkFormatProperties sp, dp;
        vkGetPhysicalDeviceFormatProperties(v->pd, s->fmt, &sp), vkGetPhysicalDeviceFormatProperties(v->pd, d->fmt, &dp);
        if (!(sp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !(dp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT))
            return 0;
    }
    Scratch *t = scratch_image(e, s->fmt, (uint32_t)c->sr.w, sh, n);
    if (!t) return 0;
    VkImageResolve rs = {{VK_IMAGE_ASPECT_COLOR_BIT, c->sv.base_level, s_layer, n}, {c->sr.x, c->sr.y, 0},
                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, n}, {0, 0, 0}, {(uint32_t)c->sr.w, sh, 1}};
    vkCmdResolveImage(e.work_cb(), s->img, VK_IMAGE_LAYOUT_GENERAL, t->img, VK_IMAGE_LAYOUT_GENERAL, 1, &rs);
    vk_barrier_all(e.cb);
    if (as_is) {
        VkImageCopy cp = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, n}, {0, 0, 0},
                          {VK_IMAGE_ASPECT_COLOR_BIT, c->dv.base_level, d_layer, n}, {c->dr.x, c->dr.y, 0},
                          {(uint32_t)c->sr.w, sh, 1}};
        vkCmdCopyImage(e.work_cb(), t->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
    } else {
        VkFilter flt = VK_FILTER_NEAREST;
        VkFormatProperties sp;
        vkGetPhysicalDeviceFormatProperties(v->pd, s->fmt, &sp);
        if ((c->flags & 1) && (sp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) flt = VK_FILTER_LINEAR;
        VkImageBlit bl = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, n}, {{0, 0, 0}, {c->sr.w, (int32_t)sh, 1}},
                          {VK_IMAGE_ASPECT_COLOR_BIT, c->dv.base_level, d_layer, n},
                          {{c->dr.x, c->dr.y, 0}, {c->dr.x + c->dr.w, c->dr.y + (int32_t)dh, 1}}};
        vkCmdBlitImage(e.work_cb(), t->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, flt);
    }
    return 1;
}

// A buffer write the GPU does not make (or whose bytes cannot come back): when it is into CPU-visible memory the guest
// never sees it (vk_mem_readback_dropped)
// Split a physical range across adjacent backing pools so merged virtual runs resolve cleanly.
static bool append_pool_runs(Vk *v, uint64_t addr, uint64_t size, std::vector<CgRange> &out) {
    uint64_t left = size;
    while (left) {
        const PoolBuf *p = vk_mem_find(v, addr, 1);
        if (!p) return false;
        const uint64_t chunk = std::min(left, p->addr + p->size - addr);
        out.push_back({addr, chunk});
        addr += chunk;
        left -= chunk;
    }
    return true;
}

static void dropped(Vk *v, uint64_t dst, uint64_t size, const char *why) {
    const PoolBuf *p = vk_mem_find(v, dst, size);
    if (p && p->cpu_visible && p->kind == POOL_COPY) vk_mem_readback_dropped(v, dst, size, why);
}

void transfer(Enc &e, const CgRecHdr *h) {
    e.known_upload = nullptr;
    Vk *v = e.v;
    const void *a = h + 1;
    // buffer to buffer: ordered only after the earlier transfers it meets (read after write, write after either)
    uint64_t src = 0, ns = 0, dst = 0, nd = 0;
    int narrow = !v->cfg->no_narrow_barriers;
    if (h->op == CG_REC_UPDATE) dst = ((const CgRecUpdate *)a)->dst, nd = ((const CgRecUpdate *)a)->size;
    else if (h->op == CG_REC_COPY_BUF) {
        const CgRecCopyBuf *c = (const CgRecCopyBuf *)a;
        src = c->src, ns = c->size, dst = c->dst, nd = c->size;
    } else if (h->op == CG_REC_FILL_BUF) dst = ((const CgRecFillBuf *)a)->dst, nd = ((const CgRecFillBuf *)a)->size;
    else narrow = 0;
    if (narrow) {
        if (pend_meets(e, dst, nd, 1) || pend_meets(e, src, ns, 0)) barrier(e);
    } else if (e.npend) {
        barrier(e);
    }
    switch (h->op) {
    case CG_REC_UPDATE: {
        const CgRecUpdate *u = (const CgRecUpdate *)a;
        const PoolBuf *dp = u->size ? vk_mem_buf(v, u->dst, u->size) : nullptr;
        VkDeviceSize so;
        uint8_t *s = dp ? vk_staging(v, u->size, &so, SM_STAGE_UPDATE) : nullptr;
        if (!s) {
            if (e.profile) e.update_group.count = 0;
            dropped(v, u->dst, u->size, dp ? "no staging bytes" : "no buffer for its pool");
            break;
        }
        if (!sync_flush(e)) return;
        memcpy(s, u + 1, u->size);
        if (e.b->trace) {
            const float *g = (const float *)(u + 1);
            vk_log(v, "core: update %#llx (%llu bytes): %g %g %g %g", (unsigned long long)u->dst, (unsigned long long)u->size,
                   u->size >= 4 ? g[0] : 0.f, u->size >= 8 ? g[1] : 0.f, u->size >= 12 ? g[2] : 0.f, u->size >= 16 ? g[3] : 0.f);
        }
        VkBufferCopy c = {so, u->dst - dp->addr, u->size};
        vk_mem_gpu_written(v, *dp, u->dst, u->size, e.mirror_publications, {MW_UPDATE});
        publish_mirror_writes(e);
        vkCmdCopyBuffer(e.work_cb(), v->staging, dp->buf, 1, &c);
        vk_mem_import_written(v, dp, u->dst, u->size);
        if (v->watch_thread)
            vk_watch_write(v, *dp, WatchWriteKind::Update, c.dstOffset, c.size, 0, e.access_pass,
                           0, 0, 0, 0, 0, s);
        e.known_upload = u;
        const bool readback = dp->cpu_visible && dp->kind == POOL_COPY;
        if (readback) vk_mem_readback_staged(v, u->dst, s, u->size, e.b->fence, dp->buf);
        if (e.profile) {
            uint64_t *counts = e.profile->value;
            counts[SM_UPDATE_COPIES]++;
            counts[SM_UPDATE_BYTES] += u->size;
            counts[SM_UPDATE_READBACKS] += readback;
            auto &group = e.update_group;
            // Transfer barriers already separate overlapping writes. Keep each group's copies in one
            // destination buffer, staging lap and command buffer, with no intervening work.
            if (group.count && group.dst == dp->buf && group.generation == v->flush_gen &&
                group.lap == v->staging_base && group.barriers == e.b->barriers) {
                counts[SM_UPDATE_GROUPS] += group.count == 1;
                counts[SM_UPDATE_ELIDABLE]++;
                group.count++;
            } else {
                group = {dp->buf, v->flush_gen, v->staging_base, e.b->barriers, 1};
            }
        }
        break;
    }
    case CG_REC_COPY_BUF: {
        const CgRecCopyBuf *c = (const CgRecCopyBuf *)a;
        if (v->strict_import && vk_img_import_has_owner(v, c->src, c->size)) {
            e.mark_dirty(WORK_ALL);
            if (!vk_img_import_seed(v, {{c->src, c->size}}) || !sync_flush(e, true)) return;
            e.pools_bound[1] = VK_NULL_HANDLE;
            if (e.set0_history) e.set0_history[1].layout = VK_NULL_HANDLE;
        }
        VkBuffer sb;
        VkDeviceSize so;
        const PoolBuf *dp = c->size ? vk_mem_buf(v, c->dst, c->size) : nullptr;
        if (c->size && dp && buf_of(v, c->src, c->size, &sb, &so)) {
            VkDeviceSize dof = c->dst - dp->addr;
            VkBufferCopy r = {so, dof, c->size};
            vk_mem_gpu_written(v, *dp, c->dst, c->size, e.mirror_publications, {MW_COPY});
            publish_mirror_writes(e);
            vkCmdCopyBuffer(e.work_cb(WORK_TRANSFER), sb, dp->buf, 1, &r);
            vk_mem_import_written(v, dp, c->dst, c->size);
            if (v->watch_thread) vk_watch_write(v, *dp, WatchWriteKind::Copy, dof, c->size, c->src, e.access_pass);
            if (dp->cpu_visible && dp->kind == POOL_COPY) {
                e.mark_dirty(WORK_ALL);
                vk_mem_readback_copy(v, sb, so, c->dst, c->size, e.b->fence, dp);
                if (!sync_flush(e)) return;
            }
        } else {
            e.unsupported++;
            if (c->size && !dp) dropped(v, c->dst, c->size, "no buffer for its pool");
        }
        if (e.b->trace)
            vk_log(v, "core: copy %#llx -> %#llx (%llu bytes)%s", (unsigned long long)c->src, (unsigned long long)c->dst,
                   (unsigned long long)c->size, buf_of(v, c->src, c->size, &sb, &so) ? "" : " SOURCE NOT IN A POOL");
        break;
    }
    case CG_REC_FILL_BUF: {
        const CgRecFillBuf *f = (const CgRecFillBuf *)a;
        const PoolBuf *dp = f->size ? vk_mem_buf(v, f->dst, f->size) : nullptr;
        uint64_t fill_sz = f->size & ~3ull;
        if (fill_sz && !dp) dropped(v, f->dst, fill_sz, "no buffer for its pool");
        if (fill_sz && dp && !((f->dst - dp->addr) % 4)) {
            vk_mem_gpu_written(v, *dp, f->dst, fill_sz, e.mirror_publications, {MW_FILL});
            publish_mirror_writes(e);
            vkCmdFillBuffer(e.work_cb(WORK_TRANSFER), dp->buf, f->dst - dp->addr, fill_sz, f->value);
            vk_mem_import_written(v, dp, f->dst, fill_sz);
            if (v->watch_thread)
                vk_watch_write(v, *dp, WatchWriteKind::Fill, f->dst - dp->addr, fill_sz, f->value, e.access_pass);
            if (dp->cpu_visible && dp->kind == POOL_COPY)
                vk_mem_readback_fill(v, f->dst, fill_sz, f->value, e.b->fence, dp->buf);
        }
        break;
    }
    case CG_REC_COPY_B2I: {
        const CgRecCopyBufImage *c = (const CgRecCopyBufImage *)a;
        const FormatInfo f = format_info(c->img.format);
        const auto footprint = buffer_image_footprint(*c, f);
        if (!footprint.bytes || footprint.bytes > UINT64_MAX - c->buf) {
            e.unsupported++;
            break;
        }
        Img *im = vk_img_get(v, &c->img, 0);
        if (!im || im->astc_bw) {
            e.unsupported++;
            break;
        }
        const bool virtual_source = v->virt && v->virt->has(c->buf);
        const uint64_t src = virtual_source ? v->virt->resolve(c->buf, footprint.bytes) : c->buf;
        const bool gather = (virtual_source && src == c->buf) || !vk_mem_find(v, src, footprint.bytes);
        std::vector<CgRange> runs;
        if (gather) {
            if (virtual_source) {
                const uint64_t end = c->buf + footprint.bytes;
                uint64_t cursor = c->buf;
                while (cursor < end) {
                    uint64_t pa, size;
                    if (v->virt->segment(cursor, end - cursor, &pa, &size) != VirtMap::SEG_MAPPED) break;
                    if (!append_pool_runs(v, pa, size, runs)) break;
                    cursor += size;
                }
                if (cursor != end) {
                    e.unsupported++;
                    break;
                }
            } else if (!append_pool_runs(v, src, footprint.bytes, runs)) {
                e.unsupported++;
                break;
            }
        }
        if (v->strict_import && v->owned_subresources) {
            std::vector<CgRange> owners;
            if (gather) {
                for (const CgRange &run : runs)
                    if (vk_img_import_has_owner(v, run.addr, run.size)) owners.push_back(run);
            } else if (vk_img_import_has_owner(v, src, footprint.bytes)) {
                owners.push_back({src, footprint.bytes});
            }
            if (!owners.empty()) {
                e.mark_dirty(WORK_ALL);
                if (!vk_img_import_seed(v, std::move(owners))) return;
                e.pools_bound[1] = VK_NULL_HANDLE;
                if (e.set0_history) e.set0_history[1].layout = VK_NULL_HANDLE;
            }
            if (!sync_flush(e, true)) return;
        }
        struct RunCopy { VkBuffer buf; VkBufferCopy copy; };
        std::vector<RunCopy> copies;
        VkBuffer b = VK_NULL_HANDLE;
        VkDeviceSize off = 0, gathered = 0;
        for (const CgRange &run : runs) {
            VkBuffer rb;
            VkDeviceSize roff;
            if (!buf_of(v, run.addr, run.size, &rb, &roff)) break;
            copies.push_back({rb, {roff, gathered, run.size}});
            gathered += run.size;
        }
        if (gather ? gathered != footprint.bytes : !buf_of(v, src, footprint.bytes, &b, &off)) {
            e.unsupported++;
            break;
        }
        const uint32_t level = c->view.base_level, slices = std::max(1, c->r.d);
        const int is3d = c->img.target == 2;
        const uint32_t first = (is3d ? 0 : c->view.base_layer) + (uint32_t)c->r.z;
        // (a copy names one aspect: the buffer's packed depth and stencil has no Vulkan copy)
        if (!region_fits(im, level, c->r, (int64_t)(is3d ? 0 : c->view.base_layer) + c->r.z, slices) ||
            (im->aspects & (im->aspects - 1))) {
            e.unsupported++;
            break;
        }
        const bool overwrite = overwrites_level(im, level, c->r, first, slices);
        const uint32_t h = std::max(1, c->r.h);
        const uint64_t pitch = footprint.split_stride;
        const uint64_t align = std::lcm(4u, (uint32_t)f.bpb);
        const uint64_t padding = align - 1;
        const bool staged = gather || off % align || pitch % align;
        const uint64_t row_bytes = ((uint64_t)c->r.w + f.bw - 1) / f.bw * f.bpb;
        const uint64_t capacity = v->staging_size & ~15ull;
        if (staged && row_bytes + padding > capacity) {
            e.unsupported++;
            break;
        }
        if (!prepare_copy_image(e, im, level, overwrite, true, first, slices)) {
            e.unsupported++;
            break;
        }
        if (staged) {
            const uint64_t row = footprint.row_length ? (uint64_t)(footprint.row_length / f.bw) * f.bpb : row_bytes;
            const uint32_t rows = (h + f.bh - 1) / f.bh;
            const uint64_t slice = pitch ? pitch : row * (footprint.image_height ? footprint.image_height / f.bh : rows);
            const uint64_t budget = std::min(capacity - padding, std::max(row_bytes, capacity / 2));
            const uint64_t strip_rows = 1 + (budget - row_bytes) / row;
            if (!gather) copies.push_back({b, {off, 0, footprint.bytes}});

            // Each strip starts at an aligned staging offset and covers one layer or depth slice.
            size_t run = 0;
            for (uint32_t i = 0; i < slices; ++i) {
                for (uint32_t y = 0; y < rows;) {
                    const uint32_t blocks = std::min<uint64_t>(strip_rows, rows - y);
                    const uint64_t start = slice * i + row * y;
                    const uint64_t bytes = row * (blocks - 1) + row_bytes;
                    const uint64_t end = start + bytes;
                    VkDeviceSize so;
                    if (!vk_staging(v, bytes + padding, &so, SM_STAGE_REALIGN)) {
                        e.unsupported++;
                        return;
                    }
                    if (!sync_flush(e)) return;
                    so = (so + padding) / align * align;
                    for (; run < copies.size(); ++run) {
                        const RunCopy &r = copies[run];
                        const uint64_t run_start = r.copy.dstOffset, run_end = run_start + r.copy.size;
                        if (run_end <= start) continue;
                        const uint64_t lo = std::max(start, run_start), hi = std::min(end, run_end);
                        const VkBufferCopy part{r.copy.srcOffset + (lo - run_start), so + (lo - start), hi - lo};
                        vkCmdCopyBuffer(e.work_cb(), r.buf, v->staging, 1, &part);
                        if (run_end >= end) break;
                    }
                    vk_barrier_all(e.cb);
                    const uint32_t y_px = y * f.bh;
                    const VkBufferImageCopy r = {so, footprint.row_length, 0,
                        {im->aspects, level, is3d ? 0 : first + i, 1},
                        {c->r.x, c->r.y + (int32_t)y_px, is3d ? c->r.z + (int32_t)i : 0},
                        {(uint32_t)c->r.w, std::min(blocks * f.bh, h - y_px), 1}};
                    vkCmdCopyBufferToImage(e.work_cb(), v->staging, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
                    y += blocks;
                }
            }
        } else {
            const uint32_t count = pitch ? 1 : slices;
            VkBufferImageCopy r = {off, footprint.row_length, footprint.image_height,
                                   {im->aspects, level, is3d ? 0 : first, is3d ? 1 : count},
                                   {c->r.x, c->r.y, is3d ? c->r.z : 0},
                                   {(uint32_t)c->r.w, h, is3d ? count : 1}};
            for (uint32_t i = 0; i < slices; i += count) {
                r.bufferOffset = off + pitch * i;
                if (is3d) r.imageOffset.z = c->r.z + (int32_t)i;
                else r.imageSubresource.baseArrayLayer = first + i;
                vkCmdCopyBufferToImage(e.work_cb(WORK_TRANSFER), b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
            }
        }
        copy_wrote(e, im, level, overwrite, first, slices);
        break;
    }
    case CG_REC_COPY_I2I: {
        const CgRecCopyImage *c = (const CgRecCopyImage *)a;
        Img *s = vk_img_get(v, &c->src, 0), *d = vk_img_get(v, &c->dst, 0);
        if (!s || !d || c->sr.w <= 0 || c->dr.w <= 0) {
            e.unsupported++;
            break;
        }
        uint32_t sh = (uint32_t)(c->sr.h > 0 ? c->sr.h : 1), dh = (uint32_t)(c->dr.h > 0 ? c->dr.h : 1);
        uint32_t sd = (uint32_t)(c->sr.d > 0 ? c->sr.d : 1), dd = (uint32_t)(c->dr.d > 0 ? c->dr.d : 1);
        int s3d = s->d.target == 2, d3d = d->d.target == 2;
        // A layered side's region starts at layer z past its view's (as a buffer copy's), and a copy covers n layers or
        // slices: with one side 3D, the other's layers are its slices (Vulkan: the 2D side's layer count is the
        // extent's depth)
        const uint32_t n = sd < dd ? sd : dd;
        uint32_t s_layer = s3d ? 0u : c->sv.base_layer + (uint32_t)(c->sr.z > 0 ? c->sr.z : 0);
        uint32_t d_layer = d3d ? 0u : c->dv.base_layer + (uint32_t)(c->dr.z > 0 ? c->dr.z : 0);
        const int64_t s_first = s3d ? c->sr.z : (int64_t)c->sv.base_layer + std::max(0, c->sr.z);
        const int64_t d_first = d3d ? c->dr.z : (int64_t)c->dv.base_layer + std::max(0, c->dr.z);
        if (!region_fits(s, c->sv.base_level, c->sr, s_first, s3d && d3d ? sd : n) ||
            !region_fits(d, c->dv.base_level, c->dr, d_first, s3d && d3d ? dd : n)) {
            e.unsupported++;
            break;
        }
        const uint32_t level = c->dv.base_level;
        const uint32_t first = d3d ? (uint32_t)c->dr.z : d_layer;
        const bool copy_overwrite = overwrites_level(d, level, c->dr, first, n);
        if (!prepare_copy_image(e, s, c->sv.base_level)) {
            e.unsupported++;
            break;
        }
        auto target_ready = [&](bool overwrite) {
            // A destination pre-drain can also dirty the source through a shared guest page.
            if (prepare_copy_image(e, d, level, overwrite, true, d_layer, n) &&
                prepare_copy_image(e, s, c->sv.base_level)) return true;
            e.unsupported++;
            return false;
        };
        uint32_t s_samp = s->d.samples > 1 ? s->d.samples : 1, d_samp = d->d.samples > 1 ? d->d.samples : 1;
        FormatInfo df = format_info(c->dst.format);
        int dst_compressed = df.bw > 1 && (!d->astc_bw || d->astc_bc != 0);
        int ds = s->aspects != VK_IMAGE_ASPECT_COLOR_BIT || d->aspects != VK_IMAGE_ASPECT_COLOR_BIT;
        int same_extent = (uint32_t)c->sr.w == (uint32_t)c->dr.w && sh == dh && s->aspects == d->aspects;
        // the same format and extent (any format, samples alike) is a copy: texels as they are, layers to slices
        if (s_samp == d_samp && same_extent && s->fmt == d->fmt && (!s3d || !d3d || sd == dd)) {
            if (!target_ready(copy_overwrite)) break;
            VkImageCopy cp = {{s->aspects, c->sv.base_level, s_layer, s3d ? 1u : n}, {c->sr.x, c->sr.y, s3d ? c->sr.z : 0},
                              {d->aspects, c->dv.base_level, d_layer, d3d ? 1u : n}, {c->dr.x, c->dr.y, d3d ? c->dr.z : 0},
                              {(uint32_t)c->sr.w, sh, (s3d || d3d) ? n : 1u}};
            vkCmdCopyImage(e.work_cb(WORK_TRANSFER), s->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
            copy_wrote(e, d, level, copy_overwrite, d_layer, n);
            break;
        }
        if (s_samp > 1 && d_samp == 1 && !ds && same_extent && s->fmt == d->fmt && !s3d && !d3d) {
            if (!target_ready(copy_overwrite)) break;
            VkImageResolve rs = {{s->aspects, c->sv.base_level, s_layer, n}, {c->sr.x, c->sr.y, 0},
                                 {d->aspects, c->dv.base_level, d_layer, n}, {c->dr.x, c->dr.y, 0},
                                 {(uint32_t)c->sr.w, sh, 1}};
            vkCmdResolveImage(e.work_cb(), s->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &rs);
            copy_wrote(e, d, level, copy_overwrite, d_layer, n);
            break;
        }
        if (s_samp > 1 && d_samp == 1 && !ds && !s3d && !d3d && !dst_compressed) {   // another format or size
            if (!target_ready(copy_overwrite)) break;
            if (msaa_to_one(e, c, s, d, s_layer, d_layer, n)) copy_wrote(e, d, level, copy_overwrite, d_layer, n);
            else e.unsupported++;
            break;
        }
        if (dst_compressed || s_samp > 1 || d_samp > 1) {
            e.unsupported++;
            break;
        }
        VkFilter flt = VK_FILTER_NEAREST;
        if (!ds && (c->flags & 1)) {
            VkFormatProperties fp;
            vkGetPhysicalDeviceFormatProperties(v->pd, s->fmt, &fp);
            if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) flt = VK_FILTER_LINEAR;
        }
        const bool blit_overwrite = s3d && d3d ? overwrites_level(d, level, c->dr, first, dd) : copy_overwrite;
        if (!target_ready(blit_overwrite)) break;
        if (s3d != d3d) {   // a blit between a 3D image and layers: one a slice (both sides' layer counts 1 then)
            for (uint32_t k = 0; k < n; k++) {
                const int32_t sz = s3d ? c->sr.z + (int32_t)k : 0, dz = d3d ? c->dr.z + (int32_t)k : 0;
                VkImageBlit bl = {{s->aspects, c->sv.base_level, s3d ? 0u : s_layer + k, 1},
                                  {{c->sr.x, c->sr.y, sz}, {c->sr.x + c->sr.w, c->sr.y + (int32_t)sh, sz + 1}},
                                  {d->aspects, c->dv.base_level, d3d ? 0u : d_layer + k, 1},
                                  {{c->dr.x, c->dr.y, dz}, {c->dr.x + c->dr.w, c->dr.y + (int32_t)dh, dz + 1}}};
                vkCmdBlitImage(e.work_cb(WORK_TRANSFER), s->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, flt);
            }
            copy_wrote(e, d, level, blit_overwrite, d_layer, n);
            break;
        }
        const uint32_t nl = s3d ? 1u : n;   // (both 3D: depth scales; both layered: n layers each)
        VkImageBlit bl = {{s->aspects, c->sv.base_level, s_layer, nl},
                          {{c->sr.x, c->sr.y, s3d ? c->sr.z : 0}, {c->sr.x + c->sr.w, c->sr.y + (int32_t)sh, s3d ? c->sr.z + (int32_t)sd : 1}},
                          {d->aspects, c->dv.base_level, d_layer, nl},
                          {{c->dr.x, c->dr.y, d3d ? c->dr.z : 0}, {c->dr.x + c->dr.w, c->dr.y + (int32_t)dh, d3d ? c->dr.z + (int32_t)dd : 1}}};
        vkCmdBlitImage(e.work_cb(WORK_TRANSFER), s->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, flt);
        copy_wrote(e, d, level, blit_overwrite, d_layer, n);
        break;
    }
    case CG_REC_CLEAR_IMAGE: {
        const CgRecClearImage *c = (const CgRecClearImage *)a;
        Img *im = vk_img_get(v, &c->img, 0);
        if (!im || im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) {
            e.unsupported++;
            break;
        }
        const uint32_t level = c->view.base_level, count = (uint32_t)std::max(1, c->r.d);
        const bool is3d = im->d.target == 2;
        const int64_t start = (int64_t)(is3d ? 0 : c->view.base_layer) + c->r.z;
        if (!region_fits(im, level, c->r, start, count)) {
            e.unsupported++;
            break;
        }
        const uint32_t first = (uint32_t)start, fmt = c->view.format ? c->view.format : im->d.format;
        const uint32_t channels = format_channels(fmt), mask = (uint32_t)c->mask & channels;
        if (!mask) break;   // (no channel of the format: nothing is written)
        // whole: every texel and channel of the layers (vkCmdClearColorImage: a 3D image's slices all at once)
        const bool whole = mask == channels && overwrites_level(im, level, c->r, is3d ? first : 0, is3d ? count : im->layers);
        const bool overwrite = whole && (is3d || (!first && count == im->layers));
        if (!prepare_copy_image(e, im, level, overwrite, true, first, count)) {
            e.unsupported++;
            break;
        }
        if ((!whole || fmt != im->d.format) && clear_rect(e, im, c, first, count, fmt, mask)) {
            copy_wrote(e, im, level, overwrite, first, count);
            break;
        }
        if (!whole) {
            e.unsupported++;
            break;
        }
        VkClearColorValue cv;
        memcpy(cv.uint32, c->c.u, 16);
        vk_img_drawn(v, im, fmt);
        VkImageSubresourceRange rg = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, is3d ? 0u : first, is3d ? 1u : count};
        vkCmdClearColorImage(e.work_cb(WORK_TRANSFER), im->img, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &rg);
        copy_wrote(e, im, level, overwrite, first, count);
        break;
    }
    case CG_REC_UPSCALE: {
        const CgRecUpscale *u = (const CgRecUpscale *)a;
        const bool evaluated = vk_dlss_evaluate(v, e.work_cb(), u);
        const uint32_t path = evaluated ? 1u : 2u;
        if (v->cfg->display_trace && !(v->upscale_paths_seen & path)) {
            v->upscale_paths_seen |= path;
            vk_log(v, "core: NVN2 upscale executed via %s (first occurrence)",
                   evaluated ? "DLSS" : "filtered copy fallback");
        }
        // Streamline may have recorded commands before reporting a failure.
        reset_bindings(e);
        if (evaluated) break;
        struct { CgRecHdr h; CgRecCopyImage c; } f;   // without DLSS: the input's rectangle filtered onto the output's
        memset(&f, 0, sizeof f);
        f.h.op = CG_REC_COPY_I2I, f.h.size = (uint32_t)sizeof f;
        f.c.src = u->color, f.c.dst = u->out, f.c.sv.target = f.c.dv.target = 0xff;
        f.c.sr = u->in, f.c.dr = u->dst, f.c.flags = 1;
        transfer(e, &f.h);
        break;
    }
    default: e.unsupported++; break;   // image-to-buffer copies: not yet
    }
    if (vk_submit_terminal(v)) return;
    if (narrow) {
        pend_add(e, dst, nd, 1), pend_add(e, src, ns, 0);
        e.b->barriers_saved++;
        return;
    }
    barrier(e);
}

// Before the first pass: every attachment the batch uses exists and has its layout and texels (no upload may happen
// inside a pass); the textures, which any stage may read through the pools, are vk_pool_sync's
bool prepare_images(Enc &e, const Schedule &s) {
    Vk *v = e.v;
    auto prepare = [&](const Attach &att, bool elided) {
        if (e.profile) {
            e.profile->value[SM_PREP_IMG_GET]++;
            e.profile->value[SM_PREP_IMG_ELIDED] += elided;
            e.xs->attachment_lookups.prepared.push_back(att.key);
        }
        if (Img *im = vk_img_get(v, &att.img, 1)) vk_img_prepare(v, e.work_cb(), im);
        return sync_flush(e);
    };
    for (const Pass &p : s.passes) {
        for (uint32_t i = 0; i < p.ncolor; i++)
            if (p.has_color[i] && !prepare(p.color[i], p.elided)) return false;
        if (p.has_depth && !prepare(p.depth, p.elided)) return false;
    }
    if (e.dummy) vk_img_prepare(v, e.work_cb(), e.dummy);
    return sync_flush(e);
}

}   // namespace

// The set a draw of p with primitive prim binds (draw()): a native geometry-stage program draws with the set of its
// input topology, which holds the geometry stage the base set leaves out. Null when that cannot be known before the
// work: a texel specialization not chosen yet (texel_program), a graphics draw that may fall back to its stand-in's
// set while the real pipeline is built, or a geometry-stage program without a draw record.
const VkProg *vk_precheck_set(const Program *p, bool compute, int prim) {
    const auto *vp = (const VkProg *)p->be;
    if (!p->texel_slots.empty()) return nullptr;
    if (compute) return vp;
    if (vp->pull) return nullptr;   // (only built with stand-ins on)
    if (!p->st[CG_STAGE_GS].present) return vp;
    if (prim < 0) return nullptr;
    const int t = gs_input(prim);
    return t >= 0 ? vp->topo[t] : nullptr;
}

// Test hook (gfx/tests/t_core_vk.cpp): the cache key of the clean-scan record (import_program_views), with every
// generation it reads taken from v as it stands. True: a scan recorded for `stored` is reused when `asked` comes up.
bool vk_clean_views_reused(const Program *p, const VkProg *stored, const VkProg *asked, const Vk *v) {
    Enc::CleanViews clean{};
    clean.program = p, clean.set = stored;
    clean.dirty = v->pool_dirty_gen, clean.writes = v->import_write_epoch, clean.write_gen = v->import_write_gen;
    clean.copy_writes = v->copy_gpu_write_epoch, clean.readback_writes = v->readback_write_epoch;
    clean.pools = v->pool_generation, clean.flush = v->flush_gen;
    memset(clean.gen, 0, sizeof clean.gen);
    static const uint32_t unchanged[CG_STAGES] = {};
    return clean.hit(p, asked, v, unchanged);
}


void vk_pipeline_usage_load(Vk *v) { load_usage(v); }
void vk_pipeline_usage_save(Vk *v) { save_usage(v); }

struct SnapshotProgram {
    struct Word {
        int stage;
        uint32_t bank;
        uint64_t offset;
        bool storage;
    };
    uint32_t uniforms[CG_STAGES] = {};
    std::vector<Word> words;
    const Program *program = nullptr;
    bool writes_images = false, writes_buffers = false;
};

static void snapshot_program_set(SnapshotProgram &plan, const VkProg *p) {
    if (!p) return;
    plan.writes_buffers |= p->mirror_global_writes || p->mirror_storage_writes || p->mirror_texel_writes;
    for (uint32_t m = p->active_stages; m; m &= m - 1) {
        const int slot = std::countr_zero(m);
        if (!p->bin[slot] || !p->bin[slot]->refl) continue;
        const int stage = p->state_of[slot];
        const CgShaderReflection &r = *p->bin[slot]->refl;
        for (uint32_t i = 0; i < r.resource_count; i++) {
            const auto &res = r.resources[i];
            if (res.bank < 3 || res.bank >= 3 + CG_MAX_UBO) continue;
            if (res.kind == CG_SHADER_RES_UNIFORM) plan.uniforms[stage] |= 1u << (res.bank - 3);
            if (res.kind == CG_SHADER_RES_STORAGE) plan.words.push_back({stage, res.bank, res.offset, true});
        }
        for (uint32_t i = 0; i < r.pooled_count; i++) {
            const auto &res = r.pooled[i];
            if (res.kind != CG_SHADER_RES_IMAGE || !(res.flags & CG_SHADER_RES_WRITTEN)) continue;
            plan.writes_images = true;
            const uint32_t count = res.count ? res.count : 1;
            if (count > 64 || (res.flags & CG_SHADER_RES_PER_DRAW)) continue;
            for (uint32_t k = 0; k < count; k++) {
                const uint64_t step = (uint64_t)k << res.size_shift;
                if (res.bank >= 3 && res.bank < 3 + CG_MAX_UBO)
                    plan.words.push_back({stage, res.bank, res.offset + step, false});
                if ((res.flags & CG_SHADER_RES_SECONDARY) && res.bank2 >= 3 && res.bank2 < 3 + CG_MAX_UBO)
                    plan.words.push_back({stage, res.bank2, res.offset2 + step, false});
            }
        }
    }
}

struct EncodeJob {
    Enc encoder;
    State state;
    GuestSnapshot guest, words, readbacks;
    std::vector<CgRange> input_ranges, word_ranges, readback_ranges;
    std::vector<uint64_t> storage_words;
    std::unordered_set<const PoolBuf *> lazy;
    std::vector<const CgImage *> image_writes;
    std::vector<Img *> pin_images;
    std::vector<uint64_t> records;
    std::unordered_map<uint32_t, SnapshotProgram> programs;
};

static const SnapshotProgram *snapshot_program(EncodeJob &job, Programs *progs, uint32_t id) {
    auto old = job.programs.find(id);
    if (old != job.programs.end()) return &old->second;
    Program *p = programs_get(progs, id, SM_LOOKUP_SNAPSHOT);
    if (id && !p) return nullptr;
    const int state = p ? __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) : PROG_FAILED;
    if (state != PROG_READY && state != PROG_FAILED) return nullptr;
    auto &plan = job.programs[id];
    if (state != PROG_READY) return &plan;
    plan.program = p;
    auto *vp = (const VkProg *)p->be;
    snapshot_program_set(plan, vp);
    if (vp) {
        snapshot_program_set(plan, vp->pull);
        snapshot_program_set(plan, vp->mesh);
        for (int t = 0; t < 5; t++) {
            snapshot_program_set(plan, vp->topo[t]);
            snapshot_program_set(plan, vp->emu_cs[t]);
        }
    }
    return &plan;
}

static const PoolBuf *snapshot_buffer(Vk *v, EncodeJob &job, uint64_t addr, uint64_t size) {
    const PoolBuf *p = size ? vk_mem_find(v, addr, size) : nullptr;
    if (p && p->cpu_visible && !p->buf && p->need_full) job.lazy.insert(p);
    return p;
}

static void snapshot_storage(Vk *v, EncodeJob &job, const uint8_t *word) {
    uint32_t size;
    const uint64_t addr = storage_address(v, word, size);
    if (addr) snapshot_buffer(v, job, addr, 1);
}

static bool snapshot_bindings(Vk *v, EncodeJob &job, const SnapshotProgram &plan, const State &s,
                              const CgRecUpdate *update, bool prior_gpu_writes) {
    if (!plan.program) return true;
    // A texel specialization can select a different backend program. Leave its
    // translation inline unless the existing draw cannot resolve its type.
    for (const TexelSlot &slot : plan.program->texel_slots) {
        const uint64_t end = (uint64_t)slot.offset + 4;
        const StageBin &bin = plan.program->st[slot.stage];
        if (slot.bank == 1 && bin.c1_size) {
            if (end <= bin.c1_size) return false;
        } else if (const auto *k = inline_bank(s, slot.stage, slot.bank); k && k->size) {
            if (end <= k->size) return false;
        } else if (update && slot.bank >= 3 && slot.bank < 3 + CG_MAX_UBO) {
            const CgRange &u = s.ubo[slot.stage][slot.bank - 3];
            const uint64_t addr = u.addr + slot.offset;
            if (end <= u.size && addr >= update->dst && update->size >= 4 && addr - update->dst <= update->size - 4)
                return false;
        }
    }
    for (int stage = 0; stage < CG_STAGES; stage++)
        for (uint32_t slots = plan.uniforms[stage]; slots; slots &= slots - 1) {
            const uint32_t i = std::countr_zero(slots);
            const auto *k = inline_bank(s, stage, i + 3);
            const CgRange &r = s.ubo[stage][i];
            if (!k || !k->size) snapshot_buffer(v, job, r.addr, r.size);
        }
    for (const auto &w : plan.words) {
        const uint64_t size = w.storage ? 12 : 4;
        if (const auto *k = inline_bank(s, w.stage, w.bank)) {
            if (w.storage && w.offset + size <= k->size) snapshot_storage(v, job, k->data + w.offset);
        } else {
            const CgRange &u = s.ubo[w.stage][w.bank - 3];
            if (w.offset + size > u.size || w.offset > UINT64_MAX - u.addr) continue;
            const uint64_t addr = u.addr + w.offset;
            const PoolBuf *p = vk_mem_find(v, addr, size);
            if (!p || !p->cpu_visible) continue;
            // A recovered descriptor can name a lazy backing outside the frozen inputs.
            if (w.storage && (prior_gpu_writes || (plan.program->emulated && plan.writes_buffers) ||
                              vk_mem_copy_cpu_stale(*p, addr, size))) return false;
            job.word_ranges.push_back({addr, size});
            if (w.storage) job.storage_words.push_back(addr);
        }
    }
    return true;
}

static bool snapshot_texels(Vk *v, EncodeJob &job, const CgImage &img) {
    if (vk_aspects(img.format) != VK_IMAGE_ASPECT_COLOR_BIT || !img.size) return true;
    const PoolBuf *p = vk_mem_find(v, img.addr, img.size);
    const bool unshadowed = p && (p + 1 == v->pools.data() + v->pools.size() ||
                                  img.size <= (p + 1)->addr - img.addr);
    if (unshadowed && !p->cpu_visible) return true;
    auto old = v->imgs.find(cg_image_key(&img));
    if (old != v->imgs.end() && !old->second->dirty) {
        job.pin_images.push_back(old->second);
        return true;
    }
    // Mixed storage needs a synchronous upload if any texels come from guest memory.
    if (!unshadowed) return !vk_img_has_any_guest_storage(v, img.addr, img.size);
    uint64_t layers = img.target == 2 ? 1 : img.target == 3 ? img.height : img.layers;
    layers = std::max<uint64_t>(layers, 1);
    if (img.layer_size && layers - 1 > img.size / img.layer_size) return false;
    const uint64_t layer = (layers - 1) * img.layer_size;
    for (uint32_t l = 0; l < std::max<uint32_t>(img.levels, 1); l++) {
        LevelLayout L;
        if (!level_layout(&img, l, &L)) break;
        if (L.offset > img.size - layer || L.size > img.size - layer - L.offset) return false;
    }
    job.input_ranges.push_back({img.addr, img.size});
    return true;
}

static void snapshot_readback(Vk *v, EncodeJob &job, uint64_t addr, uint64_t size) {
    const PoolBuf *p = snapshot_buffer(v, job, addr, size);
    if (p && p->cpu_visible && p->kind == POOL_COPY) job.readback_ranges.push_back({addr, size});
}

static void encode_batch(Enc &e);

static void run_encode(Vk *v, void *arg) {
    Ps5CpuScope cpu(PS5_CPU_ENCODE);
    auto &job = *static_cast<EncodeJob *>(arg);
    const uint64_t start = v->submit_trace ? plat_now_ns() : 0;
    submit_sample = job.encoder.profile;
    const uint64_t previous_encode = submit_sample ? submit_sample->value[SM_ENCODE] : 0;
    const uint64_t previous_prepare = submit_sample ? submit_sample->value[SM_PREPARE] : 0;
    if (submit_sample) {
        submit_sample->since = plat_now_ns();   // queue delay is separate from recording time
        submit_sample->phase = SM_PREPARE;
    }
    v->encode_bytes = &job.guest;
    v->encode_words = &job.words;
    encode_batch(job.encoder);
    v->encode_bytes = v->encode_words = nullptr;
    {
        ReadbackOwner owner(v);
        v->encode_readbacks = nullptr;
    }
    if (submit_sample) submit_sample->enter(SM_SUBMIT);
    if (start) {
        v->submit_trace->sample(SubmitTrace::ENCODE_WORK, submit_sample ?
                                submit_sample->value[SM_ENCODE] - previous_encode : plat_now_ns() - start);
        if (submit_sample) v->submit_trace->sample(SubmitTrace::ENCODE_PREPARE, submit_sample->value[SM_PREPARE] - previous_prepare);
    }
    submit_sample = nullptr;
}

enum class EncodeAdmission { Queued, Restricted, Capacity };

static EncodeAdmission defer_encode(Enc &e) {
    Vk *v = e.v;
    if (e.b->trace) return EncodeAdmission::Restricted;
    // Publication must catch pre-submit dirty bytes before the producer can write again.
    // Some destinations only become known while encoding, and publication then reads
    // live write-watch state and guest bytes outside the deferred snapshot.
    if (__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE))
        return EncodeAdmission::Restricted;
    if (!v->encode_job) v->encode_job = new EncodeJob{};
    EncodeJob &job = *v->encode_job;
    auto &inputs = job.input_ranges;
    inputs.clear();
    job.word_ranges.clear();
    job.storage_words.clear();
    job.readback_ranges.clear();
    job.image_writes.clear();
    job.pin_images.clear();
    job.lazy.clear();
    constexpr size_t default_budget = 16u << 20;
    const size_t budget = v->cfg->async_snapshot_bytes ?
                          (size_t)std::min<uint64_t>(v->cfg->async_snapshot_bytes, SIZE_MAX) : default_budget;
    size_t record_bytes = 0;
    bool image_storage = false, prior_gpu_writes = false;
    State &bindings = job.state;
    bindings = e.state();
    const SnapshotProgram *graphics = nullptr, *compute = nullptr;
    const CgRecUpdate *known_upload = nullptr;
    for (const Item &it : e.b->s->items) {
        if (it.kind != IT_REC) continue;
        const CgRecHdr &h = *it.rec;
        const size_t size = ((size_t)h.size + 7) & ~size_t(7);
        if (size > budget - record_bytes) return EncodeAdmission::Capacity;
        record_bytes += size;
        const void *data = &h + 1;
        if (h.op >= CG_REC_UPDATE && h.op <= CG_REC_CLEAR_IMAGE) known_upload = nullptr;
        switch (h.op) {
        case CG_REC_PROGRAM:
            if (static_cast<const CgRecProgram *>(data)->stages == CG_PROGRAM_COMPUTE) compute = nullptr;
            else graphics = nullptr;
            [[fallthrough]];
        case CG_REC_VBUF: case CG_REC_UBO: case CG_REC_CONST:
            apply_bindings(bindings, &h);
            break;
        case CG_REC_DRAW: case CG_REC_DRAW_IDX: case CG_REC_DRAW_IDX_IND: case CG_REC_DRAW_INDIRECT: case CG_REC_DRAW_MESH: {
            if (!graphics) graphics = snapshot_program(job, e.b->progs, bindings.program);
            if (!graphics || !snapshot_bindings(v, job, *graphics, bindings, known_upload, prior_gpu_writes)) return EncodeAdmission::Restricted;
            known_upload = nullptr;
            image_storage |= graphics->writes_images;
            prior_gpu_writes |= graphics->writes_buffers;
            if (h.op != CG_REC_DRAW_MESH)
                for (uint32_t streams = it.vertex_streams; streams; streams &= streams - 1) {
                    const CgRange &r = bindings.vb[std::countr_zero(streams)];
                    if (r.size) snapshot_buffer(v, job, r.addr, 1);
                }
            if (h.op == CG_REC_DRAW_IDX) {
                const auto &d = *static_cast<const CgRecDrawIdx *>(data);
                snapshot_buffer(v, job, d.ibuf, 1);
                if (graphics->program && graphics->program->emulated && d.count > 0) {
                    const uint64_t bytes = (uint64_t)d.count * (d.index_type == 2 ? 4 : d.index_type == 1 ? 2 : 1);
                    const PoolBuf *p = vk_mem_find(v, d.ibuf, bytes);
                    if (p && p->cpu_visible) inputs.push_back({d.ibuf, bytes});
                }
            } else if (h.op == CG_REC_DRAW_IDX_IND) {
                const auto &d = *static_cast<const CgRecDrawIdxInd *>(data);
                snapshot_buffer(v, job, d.ibuf, 1);
                snapshot_buffer(v, job, d.ind, 20);
            } else if (h.op == CG_REC_DRAW_INDIRECT) {
                const auto &d = *static_cast<const CgRecDrawIndirect *>(data);
                if (d.index_type >= 0) snapshot_buffer(v, job, d.ibuf, 1);
                const uint64_t bytes = indirect_span(d.draws, d.stride, d.index_type >= 0 ? 20 : 16);
                if (bytes) snapshot_buffer(v, job, d.ind, bytes);
                if (d.count) snapshot_buffer(v, job, d.count, 4);
            } else if (h.op == CG_REC_DRAW_MESH) {
                const auto &d = *static_cast<const CgRecDrawMesh *>(data);
                if (d.kind == CG_MESH_INDIRECT || d.kind == CG_MESH_INDIRECT_3D) {
                    const uint64_t bytes = indirect_span(d.draws, d.stride, d.kind == CG_MESH_INDIRECT ? 8 : 12);
                    if (bytes) snapshot_buffer(v, job, d.ind, bytes);
                    if (d.count) snapshot_buffer(v, job, d.count, 4);
                }
            }
            break;
        }
        case CG_REC_DISPATCH: {
            if (!compute) compute = snapshot_program(job, e.b->progs, bindings.cprogram);
            if (!compute || !snapshot_bindings(v, job, *compute, bindings, known_upload, prior_gpu_writes)) return EncodeAdmission::Restricted;
            known_upload = nullptr;
            image_storage |= compute->writes_images;
            prior_gpu_writes |= compute->writes_buffers;
            const auto &r = *static_cast<const CgRecDispatch *>(data);
            if (r.ind) snapshot_buffer(v, job, r.ind, 12);
            break;
        }
        case CG_REC_UPDATE: {
            const auto &r = *static_cast<const CgRecUpdate *>(data);
            snapshot_readback(v, job, r.dst, r.size);
            known_upload = &r;
            break;
        }
        case CG_REC_COPY_BUF: {
            const auto &r = *static_cast<const CgRecCopyBuf *>(data);
            snapshot_buffer(v, job, r.src, r.size);
            snapshot_readback(v, job, r.dst, r.size);
            break;
        }
        case CG_REC_FILL_BUF: {
            const auto &r = *static_cast<const CgRecFillBuf *>(data);
            snapshot_readback(v, job, r.dst, r.size);
            break;
        }
        case CG_REC_COPY_B2I: {
            const auto &r = *static_cast<const CgRecCopyBufImage *>(data);
            if (!snapshot_texels(v, job, r.img)) return EncodeAdmission::Restricted;
            const uint64_t bytes = buffer_image_footprint(r, format_info(r.img.format)).bytes;
            if (bytes && v->virt && v->virt->has(r.buf)) {
                if (bytes > UINT64_MAX - r.buf) return EncodeAdmission::Restricted;
                const uint64_t src = v->virt->resolve(r.buf, bytes);
                if (src != r.buf && vk_mem_find(v, src, bytes)) {
                    snapshot_buffer(v, job, src, bytes);
                } else {
                    // Pool mapping changes drain the encoder before changing the runs.
                    const uint64_t end = r.buf + bytes;
                    std::vector<CgRange> runs;
                    for (uint64_t cursor = r.buf; cursor < end;) {
                        uint64_t pa, size;
                        if (v->virt->segment(cursor, end - cursor, &pa, &size) != VirtMap::SEG_MAPPED)
                            return EncodeAdmission::Restricted;
                        runs.clear();
                        if (!append_pool_runs(v, pa, size, runs)) return EncodeAdmission::Restricted;
                        for (const CgRange &run : runs) snapshot_buffer(v, job, run.addr, run.size);
                        cursor += size;
                    }
                }
            } else if (bytes && !vk_mem_find(v, r.buf, bytes)) {
                if (bytes > UINT64_MAX - r.buf) return EncodeAdmission::Restricted;
                std::vector<CgRange> runs;
                if (append_pool_runs(v, r.buf, bytes, runs)) {
                    for (const CgRange &run : runs) snapshot_buffer(v, job, run.addr, run.size);
                }
            } else {
                snapshot_buffer(v, job, r.buf, bytes);
            }
            job.image_writes.push_back(&r.img);
            break;
        }
        case CG_REC_COPY_I2I: {
            const auto &r = *static_cast<const CgRecCopyImage *>(data);
            if (!snapshot_texels(v, job, r.src) || !snapshot_texels(v, job, r.dst)) return EncodeAdmission::Restricted;
            job.image_writes.push_back(&r.dst);
            break;
        }
        case CG_REC_CLEAR_IMAGE: {
            const auto &r = *static_cast<const CgRecClearImage *>(data);
            if (!snapshot_texels(v, job, r.img)) return EncodeAdmission::Restricted;
            job.image_writes.push_back(&r.img);
            break;
        }
        case CG_REC_UPSCALE:
            return EncodeAdmission::Restricted;
        }
    }
    for (const Pass &p : e.b->s->passes)
        for (uint32_t i = 0; i < p.ncolor; i++)
            if (p.has_color[i] && !snapshot_texels(v, job, p.color[i].img)) return EncodeAdmission::Restricted;
    if (e.dummy && !snapshot_texels(v, job, e.dummy->d)) return EncodeAdmission::Restricted;
    if (!job.words.plan(job.word_ranges, budget - record_bytes)) return EncodeAdmission::Capacity;
    const size_t available = budget - record_bytes - job.words.bytes.size();
    if (!job.guest.plan(inputs, available)) return EncodeAdmission::Capacity;
    for (const CgRange &r : job.readback_ranges)
        if (job.guest.overlaps(r.addr, r.size) || job.words.overlaps(r.addr, r.size)) return EncodeAdmission::Restricted;

    // Resolve pointers from the same frozen words the worker will read.
    std::sort(job.storage_words.begin(), job.storage_words.end());
    job.storage_words.erase(std::unique(job.storage_words.begin(), job.storage_words.end()), job.storage_words.end());
    ReadbackOwner owner(v);
    if (!job.words.capture()) return EncodeAdmission::Restricted;
    for (uint64_t addr : job.storage_words) snapshot_storage(v, job, job.words.find(addr, 12));
    for (const PoolBuf *p : job.lazy) {
        for (const CgRange &r : job.readback_ranges)
            if (r.addr < p->addr + p->size && p->addr < r.addr + r.size && vk_mem_find(v, r.addr, r.size) != p) {
                return EncodeAdmission::Restricted;
            }
        inputs.push_back({p->addr, p->size});
    }
    if ((!job.lazy.empty() && !job.guest.plan(inputs, available)) ||
        !job.readbacks.plan(job.readback_ranges, available - job.guest.bytes.size()))
        return EncodeAdmission::Capacity;
    for (const Vk::Readback &r : v->readbacks) {
        if (!job.guest.overlaps(r.dst, r.size) && !job.words.overlaps(r.dst, r.size)) continue;
        return EncodeAdmission::Restricted;
    }
    if (!job.guest.capture() || !job.readbacks.capture()) return EncodeAdmission::Restricted;
    // The baseline follows earlier GPU writebacks before this batch installs its readbacks.
    v->encode_readbacks = &job.readbacks;
    owner.release();

    // Pin only after admission. A fallback leaves image eviction untouched.
    for (Img *im : job.pin_images) im->last_frame = v->frame_seq;
    // Notify an explicit image reader before the worker has identified the actual writes.
    for (const auto &p : e.b->s->passes)
        for (uint32_t i = 0; i < p.ncolor; i++)
            if (p.has_color[i]) vk_img_write_back_hint(v, p.color[i].img);
    if (image_storage)
        for (const Img *im : v->pool_img)
            if (im && im->storage && !im->astc_bw && im->d.samples <= 1) vk_img_write_back_hint(v, im->d);
    for (const CgImage *im : job.image_writes) vk_img_write_back_hint(v, *im);

    job.records.resize((record_bytes + 7) / 8);
    auto *next = (uint8_t *)job.records.data();
    for (Item &it : e.b->s->items) {
        if (it.kind != IT_REC) continue;
        const uint32_t size = it.rec->size;
        memcpy(next, it.rec, size);
        it.rec = (const CgRecHdr *)next;
        next += ((size_t)size + 7) & ~size_t(7);
    }
    job.state = e.state();
    job.encoder = std::move(e);
    job.encoder.state_ptr = &job.state;
    if (submit_sample) {
        submit_sample->enter(SM_SUBMIT);
        submit_sample = nullptr;
    }
    if (v->submit_trace)
        v->submit_trace->encode_admission(record_bytes + job.words.bytes.size() + job.guest.bytes.size() + job.readbacks.bytes.size(), false, false);
    vk_submit_encode(v, run_encode, &job);
    return EncodeAdmission::Queued;
}

void vk_exec_pass_frame(void *self, uint64_t frame) {
    Vk *v = static_cast<Vk *>(self);
    if (frame % v->pass_causes_every || !v->exec_state) return;
    auto &causes = *static_cast<ExecState *>(v->exec_state)->pass_causes;
    for (unsigned reason = 0; reason < PASS_END_COUNT; reason++) {
        auto &c = causes.count[reason];
        if (!c.ends && !c.restarts) continue;
        const char *name = pass_end_names[reason];
        vk_log(v, "core: pass causes frames %llu-%llu %s: ends=%llu restarts=%llu attachment-rows=%zu overflow=%llu",
               (unsigned long long)(frame - v->pass_causes_every + 1), (unsigned long long)frame, name,
               (unsigned long long)c.ends, (unsigned long long)c.restarts, c.rows.size(), (unsigned long long)c.omitted);
        using Entry = decltype(c.rows)::value_type;
        std::vector<const Entry *> rows;
        for (const auto &row : c.rows) rows.push_back(&row);
        const size_t top = std::min(rows.size(), size_t{12});
        auto weight = [](const Entry *row) {
            const auto &[a, n] = *row;
            return double(a.w) * a.h * a.layers * a.samples *
                   (n.ends * (a.store == VK_ATTACHMENT_STORE_OP_STORE) +
                    n.restarts * (a.load == VK_ATTACHMENT_LOAD_OP_LOAD));
        };
        std::partial_sort(rows.begin(), rows.begin() + top, rows.end(), [&](const Entry *a, const Entry *b) {
            if (weight(a) != weight(b)) return weight(a) > weight(b);
            return a->second.ends + a->second.restarts > b->second.ends + b->second.restarts;
        });
        for (size_t i = 0; i < top; i++) {
            const auto &[a, n] = *rows[i];
            const char *aspect = a.slot < CG_MAX_COLOR ? "color" : a.slot == CG_MAX_COLOR ? "depth" : "stencil";
            vk_log(v, "core: pass causes frame %llu %s attachment=%#llx key=%#llx %s slot=%u %ux%u mip=%u layer=%u+%u "
                   "VkFormat=%u samples=%u loadOp=%u storeOp=%u ends=%llu restarts=%llu example-batch=%llu pass=%u",
                   (unsigned long long)frame, name, (unsigned long long)a.addr, (unsigned long long)a.key,
                   aspect, a.slot < CG_MAX_COLOR ? a.slot : 0, a.w, a.h, a.level, a.layer, a.layers, a.format, a.samples,
                   (unsigned)a.load, (unsigned)a.store, (unsigned long long)n.ends, (unsigned long long)n.restarts,
                   (unsigned long long)n.batch, n.pass);
        }
        c.ends = c.restarts = c.omitted = 0;
        c.rows.clear();
    }
}

void vk_exec_free(Vk *v) {   // (the device idle)
    delete v->encode_job;
    v->encode_job = nullptr;
    ExecState *xs = (ExecState *)v->exec_state;
    if (xs) {
        for (std::vector<Scratch> *l : {&xs->scratch, &xs->retired})
            for (Scratch &t : *l) vkDestroyImage(v->dev, t.img, nullptr), vk_free(v, &t.a);
        for (const auto &pipe : xs->clear_pipes.pipes) vkDestroyPipeline(v->dev, pipe.second, nullptr);
        if (xs->clear_pipes.layout) vkDestroyPipelineLayout(v->dev, xs->clear_pipes.layout, nullptr);
    }
    delete xs;
    v->exec_state = nullptr;
    if (v->indirect_pipeline) vkDestroyPipeline(v->dev, v->indirect_pipeline, nullptr);
    if (v->indirect_layout) vkDestroyPipelineLayout(v->dev, v->indirect_layout, nullptr);
    if (v->indirect_set) vkDestroyDescriptorSetLayout(v->dev, v->indirect_set, nullptr);
}

struct Snap { uint32_t w, h, pass, bpp; VkBuffer buf; Alloc a; };
static std::vector<Snap> snaps;   // diagnosis only (CORE_DUMP_FRAME): never on a normal batch

static void watch_batch_inputs(Vk *v, const Schedule &schedule) {
    auto &args = v->watch_index_args;
    args.clear();
    for (const Item &item : schedule.items) {
        if (item.kind != IT_REC) continue;
        const CgRecHdr *h = item.rec;
        if (h->op == CG_REC_DRAW_IDX_IND) args.push_back(((const CgRecDrawIdxInd *)(h + 1))->ind);
        if (h->op != CG_REC_DRAW_INDIRECT) continue;
        const auto &d = *(const CgRecDrawIndirect *)(h + 1);
        if (d.index_type < 0 || !indirect_span(d.draws, d.stride, 20)) continue;
        const uint32_t stride = d.stride ? d.stride : 20;
        for (uint32_t i = 0; i < std::min(d.draws, 1024u); ++i) args.push_back(d.ind + (uint64_t)i * stride);
    }
    std::sort(args.begin(), args.end());
    args.erase(std::unique(args.begin(), args.end()), args.end());
}

static void watch_texel_uniforms(Enc &e) {
    Vk *v = e.v;
    if (!v->mirror_has_uniform_texel.load(std::memory_order_relaxed) || !__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) return;
    if (v->mirror_uniform_words.size() >= 3072)
        std::erase_if(v->mirror_uniform_words, [&](const auto &entry) { return entry.second.requested + 1 < v->frame_seq; });

    if (!e.xs->mirror_bindings) e.xs->mirror_bindings = std::make_unique<State>();
    State &s = *e.xs->mirror_bindings;
    s.program = e.state().program, s.cprogram = e.state().cprogram;
    memcpy(s.ubo, e.state().ubo, sizeof s.ubo);
    bool graphics = true, compute = true;
    auto watch_set = [&](const VkProg *vp) {
        if (!vp) return;
        for (const auto &write : vp->mirror_texels) {
            const auto &r = *write.resource;
            if (r.count > 1 || (r.flags & CG_SHADER_RES_PER_DRAW) || r.bank < 3 || r.bank - 3 >= CG_MAX_UBO) continue;
            const CgRange &u = s.ubo[vp->state_of[write.stage]][r.bank - 3];
            if ((r.offset & 3) || u.size < uint64_t(r.offset) + 4 || r.offset > UINT64_MAX - u.addr) continue;
            if (const PoolBuf *pool = vk_mem_find(v, u.addr, u.size); pool && pool->mirror_tracked &&
                (u.addr - pool->addr) % v->props.limits.minUniformBufferOffsetAlignment == 0)
                vk_mem_mirror_watch_uniform(v, u.addr + r.offset);
        }
    };
    auto watch = [&](bool &changed, uint32_t id) {
        if (!changed) return;
        changed = false;
        const Program *p = programs_get(e.b->progs, id, SM_LOOKUP_WATCH);
        if (!p || __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) != PROG_READY || !p->be) return;
        const auto *vp = static_cast<const VkProg *>(p->be);
        watch_set(vp);
        watch_set(vp->mesh);
        watch_set(vp->pull);
        for (const auto *alt : vp->topo) watch_set(alt);
        for (const auto *alt : vp->emu_cs) watch_set(alt);
    };
    for (const Item &it : e.b->s->items) {
        if (it.kind != IT_REC) continue;
        const CgRecHdr *h = it.rec;
        switch (h->op) {
        case CG_REC_PROGRAM:
            if (((const CgRecProgram *)(h + 1))->stages == CG_PROGRAM_COMPUTE) compute = true;
            else graphics = true;
            apply_bindings(s, h);
            break;
        case CG_REC_UBO:
            if (((const CgRecBuf *)(h + 1))->stage == CG_STAGE_CS) compute = true;
            else graphics = true;
            apply_bindings(s, h);
            break;
        case CG_REC_DISPATCH:
            watch(compute, s.cprogram);
            break;
        case CG_REC_DRAW: case CG_REC_DRAW_IDX: case CG_REC_DRAW_IDX_IND: case CG_REC_DRAW_INDIRECT: case CG_REC_DRAW_MESH:
            watch(graphics, s.program);
            break;
        default: break;
        }
    }
}

// Replay only binding changes. A guest-memory pointer that can be resolved later by the encoder
// is not evidence that its current value names every possible destination.
static std::vector<uint8_t> *batch_refresh_pools(Enc &e) {
    Vk *v = e.v;
    if (!e.xs->mirror_bindings) e.xs->mirror_bindings = std::make_unique<State>();
    State &s = *e.xs->mirror_bindings;
    s = e.state();
    auto &used = e.xs->refresh_pools;
    used.assign(v->pools.size(), 0);
    // Pool starts are sorted, but a long pool can contain several shorter pools.
    auto &ends = e.xs->refresh_pool_ends;
    ends.clear();
    uint64_t furthest = 0;
    for (const PoolBuf &p : v->pools) {
        furthest = std::max(furthest, p.addr + p.size);
        ends.push_back(furthest);
    }
    auto mark = [&](uint64_t addr, uint64_t size) {
        if (!size) return;
        const uint64_t end = addr + std::min(size, UINT64_MAX - addr);
        const size_t first = std::upper_bound(ends.begin(), ends.end(), addr) - ends.begin();
        for (size_t i = first; i < v->pools.size() && v->pools[i].addr < end; ++i)
            if (v->pools[i].addr + v->pools[i].size > addr) used[i] = 1;
    };
    auto range = [&](const CgRange &r) { mark(r.addr, r.size); };
    auto image = [&](const CgImage &img) {
        // Buffer textures use their width and format when making VkBufferViews.
        mark(img.addr, img.target == 10 ? 1 : img.size);
    };
    bool pooled = false;
    auto program_set = [&](const VkProg *vp) {
        if (!vp) return true;
        for (int st = 0; st < CG_STAGES; ++st) {
            if (!vp->bin[st]) continue;
            const auto *r = vp->bin[st]->refl;
            if (!r || (r->features & CG_SHADER_F_GLOBAL_MEMORY)) return false;
            const int ss = vp->state_of[st];
            if ((unsigned)ss >= CG_STAGES) return false;
            // Reflection identifies contributing words and can omit arithmetic in the GPU handle.
            pooled |= r->pools || r->pooled_count;
            for (uint32_t i = 0; i < r->resource_count; ++i) {
                const auto &res = r->resources[i];
                const auto *k = inline_bank(s, ss, res.bank);
                if (res.kind == CG_SHADER_RES_UNIFORM) {
                    if ((!k || !k->size) && res.bank >= 3 && res.bank - 3 < CG_MAX_UBO)
                        range(s.ubo[ss][res.bank - 3]);
                } else if (res.kind == CG_SHADER_RES_STORAGE) {
                    if (res.bank == 254) continue;   // encoder-owned emulation buffers
                    if (!k) return false;   // storage descriptor read from live guest bytes
                    if ((uint64_t)res.offset + 12 <= k->size) {
                        uint32_t size;
                        const uint64_t addr = storage_address(v, k->data + res.offset, size);
                        if (addr) mark(addr, 1);   // the descriptor is clamped to this pool
                    }
                } else {
                    pooled = true;
                }
            }
        }
        return true;
    };
    auto program = [&](uint32_t id) {
        const Program *p = programs_get(e.b->progs, id, SM_LOOKUP_MIRROR_PREPARE);
        if (!p || __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) != PROG_READY || !p->be || !p->texel_slots.empty())
            return false;
        const auto *vp = static_cast<const VkProg *>(p->be);
        if (!program_set(vp) || !program_set(vp->mesh) || !program_set(vp->pull)) return false;
        for (int i = 0; i < 5; ++i)
            if (!program_set(vp->topo[i]) || !program_set(vp->emu_cs[i])) return false;
        return true;
    };

    for (const Pass &p : e.b->s->passes) {
        for (uint32_t i = 0; i < p.ncolor; ++i)
            if (p.has_color[i]) image(p.color[i].img);
        if (p.has_depth) image(p.depth.img);
    }
    bool graphics = true, compute = true, vertex = true;
    for (const Item &it : e.b->s->items) {
        if (it.kind != IT_REC) continue;
        const CgRecHdr *h = it.rec;
        const void *data = h + 1;
        switch (h->op) {
        case CG_REC_PROGRAM:
            if (static_cast<const CgRecProgram *>(data)->stages == CG_PROGRAM_COMPUTE) compute = true;
            else graphics = true;
            apply_bindings(s, h);
            break;
        case CG_REC_UBO: case CG_REC_CONST:
            graphics = compute = true;
            apply_bindings(s, h);
            break;
        case CG_REC_VBUF:
            vertex = true;
            apply_bindings(s, h);
            break;
        case CG_REC_DRAW: case CG_REC_DRAW_IDX: case CG_REC_DRAW_IDX_IND: case CG_REC_DRAW_INDIRECT: case CG_REC_DRAW_MESH:
            if (graphics && !program(s.program)) return nullptr;
            graphics = false;
            if (vertex && h->op != CG_REC_DRAW_MESH) {
                for (const CgRange &r : s.vb) range(r);
                vertex = false;
            }
            if (h->op == CG_REC_DRAW_IDX) {
                mark(static_cast<const CgRecDrawIdx *>(data)->ibuf, 1);
            } else if (h->op == CG_REC_DRAW_IDX_IND) {
                const auto &r = *static_cast<const CgRecDrawIdxInd *>(data);
                mark(r.ibuf, 1);
                mark(r.ind, 20);
            } else if (h->op == CG_REC_DRAW_INDIRECT) {
                const auto &r = *static_cast<const CgRecDrawIndirect *>(data);
                if (r.index_type >= 0) mark(r.ibuf, 1);
                mark(r.ind, indirect_span(r.draws, r.stride, r.index_type >= 0 ? 20 : 16));
                if (r.count) mark(r.count, 4);
            } else if (h->op == CG_REC_DRAW_MESH) {
                const auto &r = *static_cast<const CgRecDrawMesh *>(data);
                if (r.kind == CG_MESH_INDIRECT || r.kind == CG_MESH_INDIRECT_3D) {
                    mark(r.ind, indirect_span(r.draws, r.stride, r.kind == CG_MESH_INDIRECT ? 8 : 12));
                    if (r.count) mark(r.count, 4);
                }
            }
            break;
        case CG_REC_DISPATCH: {
            if (compute && !program(s.cprogram)) return nullptr;
            compute = false;
            const auto &r = *static_cast<const CgRecDispatch *>(data);
            if (r.ind) mark(r.ind, 12);
            break;
        }
        case CG_REC_COPY_BUF: {
            const auto &r = *static_cast<const CgRecCopyBuf *>(data);
            mark(r.src, r.size);
            mark(r.dst, r.size);
            break;
        }
        case CG_REC_UPDATE: {
            const auto &r = *static_cast<const CgRecUpdate *>(data);
            mark(r.dst, r.size);
            break;
        }
        case CG_REC_FILL_BUF: {
            const auto &r = *static_cast<const CgRecFillBuf *>(data);
            mark(r.dst, r.size);
            break;
        }
        case CG_REC_COPY_B2I: case CG_REC_COPY_I2B: {
            const auto &r = *static_cast<const CgRecCopyBufImage *>(data);
            const uint64_t bytes = buffer_image_footprint(r, format_info(r.img.format)).bytes;
            if (bytes && v->virt && v->virt->has(r.buf)) {
                const uint64_t end = r.buf + std::min(bytes, UINT64_MAX - r.buf);
                for (uint64_t cursor = r.buf; cursor < end;) {
                    uint64_t pa, size;
                    if (v->virt->segment(cursor, end - cursor, &pa, &size) == VirtMap::SEG_MAPPED)
                        mark(pa, size);
                    if (!size) break;
                    cursor += size;
                }
            } else {
                mark(r.buf, bytes);
            }
            image(r.img);
            break;
        }
        case CG_REC_COPY_I2I: {
            const auto &r = *static_cast<const CgRecCopyImage *>(data);
            image(r.src);
            image(r.dst);
            break;
        }
        case CG_REC_CLEAR_IMAGE:
            image(static_cast<const CgRecClearImage *>(data)->img);
            break;
        case CG_REC_UPSCALE: {
            const auto &r = *static_cast<const CgRecUpscale *>(data);
            for (const CgImage *img : {&r.color, &r.depth, &r.motion, &r.exposure, &r.bias, &r.out}) image(*img);
            break;
        }
        default:
            if (h->op >= CG_REC_DRAW && h->op != CG_REC_BARRIER && h->op != CG_REC_COUNTER) return nullptr;
            break;
        }
    }
    // Descriptor indexing can select any registered texture, including a buffer texture.
    if (pooled) {
        auto visit_slots = [](const std::vector<uint64_t> &slots, auto visit) {
            for (size_t i = 0; i < slots.size(); ++i)
                for (uint64_t bits = slots[i]; bits; bits &= bits - 1)
                    visit(i * 64 + std::countr_zero(bits));
        };
        visit_slots(e.b->bt->live_tex, [&](size_t id) { image(e.b->bt->tex[id].img); });
        if (v->strict_import) {
            visit_slots(v->pool_live_slots, [&](size_t id) {
                if (const Img *im = v->pool_img[id]) image(im->d);
                else mark(v->pool_texel_addr[id], 1);
            });
        } else {
            for (const Img *im : v->pool_img)
                if (im) image(im->d);
            for (uint64_t addr : v->pool_texel_addr)
                if (addr) mark(addr, 1);
        }
    }
    for (const CgRange &r : v->host_written) range(r);
    for (const CgRange &r : v->host_texels) range(r);
    return &used;
}

static bool image_eviction_pressure(const Vk *v) {
    return v->img_budget && (v->img_bytes > v->img_budget ||
                            (v->mem_allocated > v->img_budget * 3 && v->img_bytes > v->img_budget / 2));
}

bool vk_execute(Vk *v, Batch &b) {
    b.strict_texture_refresh = v->strict_import;
    b.profile_import &= v->strict_import && v->import_stats;
    ImportFrameTimer cpu(b.import_time(IF_ENCODE));
    b.import_count(IF_BATCHES);
    {
        ImportDetailScope retire(&b, IF_RETIRE);
        vk_submit_reclaim(v);
    }
    if (vk_submit_terminal(v)) return false;
    int fi = v->cur;
    Frame &f = v->frames[fi];
    v->cur = (v->cur + 1) % Vk::NBATCH;
    v->wait_why = Vk::WAIT_RING;
    const VkResult frame_ready = [&] {
        ImportDetailScope retire(&b, IF_RETIRE);
        return vk_wait(v, f.fence, "batch_ring", 0, false,
                       v->fast_readback ? ReadbackScope::ThroughBatch : ReadbackScope::CompletedParts);
    }();   // the frame's descriptors and retired buffers are free
    v->wait_why = Vk::WAIT_OTHER;
    if (frame_ready != VK_SUCCESS) return false;
    if (!f.mirror_uniform_pending.empty()) vk_mem_mirror_reap_uniforms(v, f, frame_ready == VK_SUCCESS);
    if (v->shader_access_address && frame_ready == VK_SUCCESS) {
        static const char *const kinds[] = {"global read miss", "global write or atomic miss",
                                            "storage buffer bounds", "descriptor index bounds"};
        auto *records = (ShaderAccessRecord *)v->shader_access_alloc.map + fi * CG_SHADER_ACCESS_KINDS;
        for (uint32_t i = 0; i < CG_SHADER_ACCESS_KINDS; i++) {
            const auto &record = records[i];
            if (!record.count) continue;
            v->shader_access_counts[i] += record.count;
            if (!(v->shader_access_seen & (1U << i))) {
                v->shader_access_seen |= 1U << i;
                vk_log(v, "core: shader access first %s: batch %llu pass %u program %u stage %u width %u address %#llx (%u samples)",
                       kinds[i], (unsigned long long)f.fence, record.pass, record.program, record.stage_width & 255,
                       record.stage_width >> 8, (unsigned long long)record.address, record.count);
                if (v->progs_ref) vk_log_shader_program(v, programs_get(v->progs_ref, record.program, SM_LOOKUP_SHADER_ACCESS));
            }
        }
        memset(records, 0, CG_SHADER_ACCESS_KINDS * sizeof *records);
    }
    {
        ImportDetailScope stats(&b, IF_CMD_BEGIN);
        WaitTiming timing("batch_ring_reset");
        for (auto &rb : f.retired) vkDestroyBuffer(v->dev, rb.buf, nullptr), vk_free(v, &rb.a);
        f.retired.clear();
        for (auto &ib : f.indirect) ib.used = 0;
        for (VkDescriptorPool dp : f.desc_pools) vkResetDescriptorPool(v->dev, dp, 0);
    }
    f.desc_pool_cur = 0;
    v->frame_seq++;
    vk_img_astc_poll(v, 0);
    v->batch = &b;
    v->progs_ref = b.progs;
    if (v->pipe_mode && !v->pipes) vk_pipe_init(v);
    v->cur_frame = fi;
    v->cur_in_pass = 0, v->batch_start = v->staging_head;
    {
        ImportDetailScope stats(&b, IF_CMD_BEGIN);
        vk_cmd_begin(v);   // the parts done before are counted with this batch
    }
    if (!v->cur_cb) {
        v->batch = nullptr;
        return false;
    }
    auto abandon = [&] {
        v->cur_cb = VK_NULL_HANDLE, v->cur_cmd = -1, v->cur_frame = -1;
        v->batch = nullptr;
        return false;
    };
    Enc e;
    e.v = v, e.b = &b, e.cb = v->cur_cb, e.fgen = v->flush_gen;
    static const bool compact_keys = [] {
        const char *setting = getenv("CG_VK_COMPACT_PIPELINE_KEYS");
        return !setting || atoi(setting);
    }();
    if (compact_keys && v->pipe_mode && !v->statics && !b.manifest && !v->residency) {
        if (!v->compact_pipe_front) v->compact_pipe_front = std::make_unique<PipeCompactFront>();
        e.compact_pipe_front = v->compact_pipe_front.get();
    }
    e.profile = submit_profiler();
    if (e.profile) {
        for (uint32_t &work : e.profile->cut_work) work = 0;
        e.profile->previous_handle_pool = UINT64_MAX;
        e.profile->first_queue_start = plat_now_ns();
    }
    // NVN's state lasts across command buffers and submits: the bound state carries over batches (the dynamic state
    // is set again in each command buffer: dirty starts full)
    if (!v->exec_state) {
        ExecState *xs = new ExecState;
        init_state(xs->s);
        if (v->pass_causes_every) xs->pass_causes = std::make_unique<PassCauses>();
        v->exec_state = xs;
    }
    ExecState *xs = (ExecState *)v->exec_state;
    e.xs = xs;
    e.measure_imports = v->import_stats && v->mem_mode == CG_MEM_IMPORT &&
                        (!v->strict_import || submit_profile_enabled);
    e.causes = xs->pass_causes.get();
    if (!xs->retired.empty()) {   // outgrown scratch images whose batches are done
        uint64_t done = 0;
        vk_timeline_poll(v->dev, v->timeline, &done);
        for (size_t i = 0; i < xs->retired.size();)
            if (xs->retired[i].fence <= done) {
                vkDestroyImage(v->dev, xs->retired[i].img, nullptr), vk_free(v, &xs->retired[i].a);
                xs->retired[i] = xs->retired.back(), xs->retired.pop_back();
            } else {
                i++;
            }
    }
    e.state_ptr = &xs->s;
    e.reset_pushed();
    Img *&dummy = v->dummy;
    CgSampler dummy_s;
    memset(&dummy_s, 0, sizeof dummy_s);
    dummy_s.max_anisotropy = 1;
    if (!dummy) {
        CgImage d;
        memset(&d, 0, sizeof d);
        d.addr = 0x7ffffffff000ull, d.size = 4, d.format = 0x25, d.target = 1, d.width = d.height = d.depth = 1;
        d.levels = d.layers = 1;
        dummy = vk_img_get(v, &d, 0);
    }
    e.dummy = dummy, e.dummy_sampler = vk_sampler(v, &dummy_s);
    if (v->watch_thread) {
        watch_batch_inputs(v, *b.s);
        vk_watch_mirror(v, false);
    }
    const bool has_gpu_work = !b.s || b.s->draws || b.s->dispatches || b.s->transfers || !b.s->passes.empty();
    static const bool skip_idle_marks = [] {
        const char *setting = getenv("CG_VK_SKIP_IDLE_MARKS");
        return !setting || atoi(setting) != 0;
    }();
    const bool collect_marks = !skip_idle_marks || !v->strict_import || has_gpu_work;
    {
        SubmitPhase upload(SM_UPLOAD);
        checkpoint(e, CP_MIRROR);
        watch_texel_uniforms(e);
        {
            WaitTiming timing("mirror_upload", b.fence);
            if (e.measure_imports) {
                ImportFrameTimer timing(b.import_time(IF_POOL_USE));
                ImportDetailScope diagnostics(&b, IF_DIAGNOSTICS);
                e.import_used = batch_refresh_pools(e);
            }
            auto upload_memory = [&] {
                ImportDetailScope upload_timing(v->strict_import ? &b : nullptr, IF_MEM_UPLOAD);
                return vk_mem_upload(v, e.work_cb(), collect_marks);
            };
            if (!upload_memory() && !vk_submit_terminal(v)) {
                if (!sync_flush(e)) return abandon();
                if (!upload_memory() && !vk_submit_terminal(v)) {
                    vk_log(v, "core: memory pool upload failed on retry, batch %llu", (unsigned long long)b.fence);
                    VkResult expected = VK_SUCCESS;
                    v->submit_error.compare_exchange_strong(expected, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                                            std::memory_order_acq_rel);
                }
            }
        }
        if (!sync_flush(e) || vk_submit_terminal(v)) return abandon();
    }
    if (submit_profile_enabled && submit_sample) submit_sample->enter(SM_PREPARE);
    vk_barrier_all(e.cb);
    if (!v->mirror_uniform_candidates.empty()) vk_mem_mirror_seed_uniforms(v, e.work_cb(), f);
    if (v->watch_thread) vk_watch_mirror(v, true);
    checkpoint(e, CP_POOL, v->pool_cur);
    if (vk_submit_terminal(v)) return abandon();
    static const std::vector<uint32_t> no_samples;
    const bool allow_eager = b.s && b.s->draws > 0;
    static const bool defer_idle_pool_sync = [] {
        const char *setting = getenv("CG_VK_DEFER_IDLE_POOL_SYNC");
        return !setting || atoi(setting) != 0;
    }();
    // Outside strict IMPORT even an idle registration can select a backing buffer.
    // Skip only a provably empty sparse sync, including image preparation and resets.
    const bool defer_pool = defer_idle_pool_sync && !has_gpu_work && v->pool_unready.empty() &&
                            !image_eviction_pressure(v) &&
                            (v->strict_import ||
                             (v->sparse_pool && v->pool_filled && !v->pool_reset_pending &&
                              !v->import_merge_pending && v->pool_dirty_images.empty() &&
                              b.bt->dirty_tex.empty() && b.bt->dirty_samp.empty()));
    if (!defer_pool)
        vk_pool_sync(v, e.work_cb(), *b.bt, v->strict_import ? &no_samples : nullptr, allow_eager,
                     allow_speculative_eager_detile(v, b));
    if (!sync_flush(e) || vk_submit_terminal(v)) return abandon();
    // Pending unbinds release image references before the eviction scan.
    if (image_eviction_pressure(v)) {
        const uint64_t target_keep = v->img_bytes > v->img_budget ? (v->img_budget * 3 / 4) : (v->img_budget / 2);
        vk_img_evict(v, v->img_bytes - target_keep, 0);
        if (vk_submit_terminal(v)) return abandon();
    }
    if (v->async_encode) {
        const uint64_t start = v->submit_trace ? plat_now_ns() : 0;
        const auto outcome = defer_encode(e);
        if (start) v->submit_trace->sample(SubmitTrace::ENCODE_SNAPSHOT, plat_now_ns() - start);
        if (outcome == EncodeAdmission::Queued) return true;
        if (v->submit_trace) v->submit_trace->encode_admission(0, outcome == EncodeAdmission::Restricted,
                                                               outcome == EncodeAdmission::Capacity);
    }
    encode_batch(e);
    return false;
}

// Resolve batch-known write destinations before emitting GPU work. Bindings that become known only while
// encoding still publish at their first use.
static void prepare_mirror_publications(Enc &e) {
    Vk *v = e.v;
    if (!__atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) return;
    if (!e.xs->mirror_bindings) e.xs->mirror_bindings = std::make_unique<State>();
    State &s = *e.xs->mirror_bindings;
    s = e.state();
    bool graphics = true, compute = true;
    auto program = [&](const Program *p, const VkProg *vp) {
        if (!vp) return;
        if (!vp->mirror_storage_writes) return;
        for (uint32_t m = vp->active_stages; m; m &= m - 1) {
            const int st = std::countr_zero(m);
            if (!vp->bin[st] || !vp->bin[st]->refl) continue;
            const auto &r = *vp->bin[st]->refl;
            for (uint32_t i = 0; i < r.resource_count; ++i) {
                const auto &res = r.resources[i];
                const auto &meta = vp->binding_meta[st][i];
                if (res.kind != CG_SHADER_RES_STORAGE || !meta.writable) continue;
                const auto &writes = vp->mirror_stage[st];
                VkDescriptorBufferInfo info;
                uint64_t addr;
                uint32_t size;
                if (const PoolBuf *pool = storage_binding<false>(v, s, vp->state_of[st], res, info, addr, size, true))
                    publish_storage(v, *pool, info, size, res, writes,
                                    meta.write, st, p, e.mirror_publications, false);
            }
        }
    };
    auto shader = [&](bool &changed, uint32_t id) {
        if (!changed) return;
        changed = false;
        Program *p = programs_get(e.b->progs, id, SM_LOOKUP_MIRROR_PREPARE);
        if (!p || __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) != PROG_READY || !p->be) return;
        const auto *vp = (const VkProg *)p->be;
        // Alternate stage sets publish when selected, with their actual bindings.
        if (vp->mesh || vp->pull) return;
        for (int i = 0; i < 5; ++i)
            if (vp->topo[i] || vp->emu_cs[i]) return;
        program(p, vp);
    };
    auto transfer_dest = [&](uint64_t addr, uint64_t size, MirrorWriteKind kind) {
        const PoolBuf *p = size ? vk_mem_find(v, addr, size) : nullptr;
        if (!p || !p->cpu_visible || p->kind != POOL_COPY || p->texture_only) return;
        if (const PoolBuf *buffer = vk_mem_buf(v, addr, size))
            vk_mem_gpu_written(v, *buffer, addr, size, e.mirror_publications, {kind});
    };
    for (const Item &it : e.b->s->items) {
        if (it.kind != IT_REC) continue;
        const CgRecHdr *h = it.rec;
        switch (h->op) {
        case CG_REC_PROGRAM:
            if (((const CgRecProgram *)(h + 1))->stages == CG_PROGRAM_COMPUTE) compute = true;
            else graphics = true;
            apply_bindings(s, h);
            break;
        case CG_REC_UBO: case CG_REC_CONST:
            graphics = compute = true;
            apply_bindings(s, h);
            break;
        case CG_REC_DRAW: case CG_REC_DRAW_IDX: case CG_REC_DRAW_IDX_IND: case CG_REC_DRAW_INDIRECT: case CG_REC_DRAW_MESH:
            shader(graphics, s.program);
            break;
        case CG_REC_DISPATCH:
            shader(compute, s.cprogram);
            break;
        case CG_REC_UPDATE: {
            const auto &r = *(const CgRecUpdate *)(h + 1);
            transfer_dest(r.dst, r.size, MW_UPDATE);
            break;
        }
        case CG_REC_COPY_BUF: {
            const auto &r = *(const CgRecCopyBuf *)(h + 1);
            transfer_dest(r.dst, r.size, MW_COPY);
            break;
        }
        case CG_REC_FILL_BUF: {
            const auto &r = *(const CgRecFillBuf *)(h + 1);
            if (!(r.dst & 3)) transfer_dest(r.dst, r.size & ~3ull, MW_FILL);
            break;
        }
        default: break;
        }
    }
    publish_mirror_writes(e);
}

static void summarize_attachment_lookups(Enc &e) {
    auto &lookup = e.xs->attachment_lookups;
    auto &value = e.profile->value;
    auto duplicates = [](auto &keys) {
        std::sort(keys.begin(), keys.end());
        const auto distinct = std::unique(keys.begin(), keys.end());
        const size_t count = (size_t)(keys.end() - distinct);
        keys.erase(distinct, keys.end());
        return count;
    };
    value[SM_PREP_IMG_REPEAT] += duplicates(lookup.prepared);
    value[SM_BEGIN_VIEW_REPEAT] += duplicates(lookup.views);
    std::sort(lookup.begun.begin(), lookup.begun.end());
    for (size_t i = 0, j = 0; i < lookup.begun.size();) {
        const size_t first = i++;
        const uint64_t key = lookup.begun[first];
        while (i < lookup.begun.size() && lookup.begun[i] == key) i++;
        while (j < lookup.prepared.size() && lookup.prepared[j] < key) j++;
        if (j < lookup.prepared.size() && lookup.prepared[j] == key)
            value[SM_BEGIN_IMG_PREPARED] += i - first;
        value[SM_BEGIN_IMG_REPEAT] += i - first - 1;
    }
}

template<bool Strict>
static void encode_batch_impl(Enc &e) {
    Vk *v = e.v;
    Batch &b = *e.b;
    Frame &f = v->frames[v->cur_frame];
    v->import_inputs_watch = {};
    struct DescriptorWatch {
        uint32_t **generations;
        ~DescriptorWatch() { if (generations) *generations = nullptr; }
    } descriptor_watch{Strict ? nullptr : &v->desktop_pushed_gen};
    if constexpr (!Strict) v->desktop_pushed_gen = e.pushed_gen;
    static const bool reuse_scratch = [] {
        const char *env = getenv("CG_VK_REUSE_ENCODE_SCRATCH");
        return !env || strcmp(env, "0");
    }();
    // core_drain_encode serializes batches, including a deferred encoder job.
    auto &publications = e.mirror_publications;
    auto &uploads = e.mirror_uploads;
    auto &lookups = e.xs->attachment_lookups;
    if (reuse_scratch) {
        publications.swap(e.xs->mirror_publications);
        uploads.swap(e.xs->mirror_uploads);
    } else {
        lookups = {};
    }
    if (e.profile) {
        lookups.prepared.clear();
        lookups.begun.clear();
        lookups.views.clear();
    }
    const auto publication_cap = publications.capacity(), upload_cap = uploads.capacity();
    const auto prepared_cap = lookups.prepared.capacity(), begun_cap = lookups.begun.capacity(), view_cap = lookups.views.capacity();
    vk_query_batch_begin(v, *b.s, e.work_cb());
    checkpoint(e, CP_PREPARE);
    {
        ImportDetailScope timing(Strict ? &b : nullptr, IF_ATTACH_PREP);
        if (!prepare_images(e, *b.s) || !restore_pools(e)) {
            v->cur_cb = VK_NULL_HANDLE, v->cur_cmd = -1, v->cur_frame = -1;
            v->batch = nullptr;
            return;
        }
    }
    prepare_mirror_publications(e);
    if (submit_sample) submit_sample->enter(SM_ENCODE);
    if (e.profile || (v->push_set0_delta && !b.trace)) {
        static thread_local Set0History history[2];
        history[0].layout = history[1].layout = VK_NULL_HANDLE;
        history[0].program = history[1].program = nullptr;
        e.set0_history = history;
    }
    {   // Log GPU memory watermarks in 512 MiB steps so growth and sub-allocator packing are visible
        static uint64_t mem_mark;
        if (v->mem_allocated >= mem_mark + (512ull << 20)) {
            mem_mark = v->mem_allocated;
            vk_log(v, "core: memory: %.1f MiB allocated (%.1f MiB used, %llu allocs), %.1f MiB images (%zu imgs), %llu/%zu pools backed",
                   v->mem_allocated / 1048576.0, v->mem_used / 1048576.0, (unsigned long long)v->mem_allocs,
                   v->img_bytes / 1048576.0, v->imgs.size(), (unsigned long long)v->pools_backed, v->pools.size());
        }
    }
    if (b.trace) {   // the schedule of the dumped frame: passes and the work in them
        for (const Item &it : b.s->items) {
            if (it.kind != IT_REC) vk_log(v, "core: item %s pass %u", it.kind == IT_BEGIN ? "BEGIN" : "END", it.pass);
            else if (it.rec->op >= CG_REC_DRAW) vk_log(v, "core: item %s", cg_rec_op_name(it.rec->op));
        }
    }
    uint32_t split_draws = 1024;
    if (const char *se = getenv("CG_VK_SPLIT_DRAWS")) {
        int sv = atoi(se);
        split_draws = sv > 0 ? (uint32_t)sv : 0;
    }
    // Draw paths nest writer and fetch scopes only for selected records. Exact
    // submission, wait, and mark scopes use the full reporting frame.
    uint32_t work_sample = 0;
    if constexpr (Strict) {
        e.eager_sweep_dirty_gen = v->pool_dirty_gen;
        e.eager_sweep_cpu_done = v->import_cpu_done;
    }
    static const bool reuse_time = [] {
        const char *env = getenv("CG_VK_REUSE_TIMESTAMPS");
        return !env || atoi(env) != 0;
    }();
    const auto &items = b.s->items;
    for (size_t i = 0; i < items.size(); ++i) {
        const Item &it = items[i];
        if constexpr (Strict) {
            if (vk_submit_terminal(v)) break;
            if (b.profile_import) {
                const uint32_t op = it.kind == IT_REC ? it.rec->op : CG_REC_END;
                const bool work = (op >= CG_REC_DRAW && op <= CG_REC_DISPATCH) ||
                                  op == CG_REC_DRAW_MESH || op == CG_REC_DRAW_INDIRECT;
                b.sample_import_record = work && (work_sample++ * 0x9e3779b9u < (1u << 28));
                b.import_count(IF_RECORDS, work);
                b.import_count(IF_SAMPLED_RECORDS, b.sample_import_record);
            }
        }
        ImportDetailScope draw_timing(Strict ? &b : nullptr, IF_DRAW_RECORD, true);
        if (!sync_flush(e)) break;
        if (e.profile && (it.kind != IT_REC || it.rec->op != CG_REC_UPDATE)) e.update_group.count = 0;
        if (e.cs_open) {   // (compute barriers: anything but state, another dispatch or the game's barrier waits for them)
            const uint32_t op = it.kind == IT_REC ? it.rec->op : CG_REC_END;
            if (op == CG_REC_BARRIER) e.cs_game = 1;
            else if (op != CG_REC_DISPATCH && !(it.kind == IT_REC && op < CG_REC_DRAW)) barrier(e), e.cs_open = 0;
        }
        // A pending readback can replace a handle even when every texture is ready.
        if constexpr (Strict) if (it.kind == IT_REC &&
            (v->import_images_pending || __atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE))) {
            const uint32_t op = it.rec->op;
            const bool draw = e.in_pass && (op == CG_REC_DRAW || op == CG_REC_DRAW_IDX ||
                                            op == CG_REC_DRAW_IDX_IND || op == CG_REC_DRAW_INDIRECT);
            const bool compute = !e.in_pass && op == CG_REC_DISPATCH;
            const bool resolve = draw || compute;
            if (resolve) b.import_count(IF_VIEW_CHECKS);
            const int prim = draw ? *(const int32_t *)(it.rec + 1) : -1;   // (each draw record starts with it)
            const bool known = resolve && import_program_views(e, compute, true, prim);
            if (resolve && !known) b.import_count(IF_VIEW_UNKNOWN);
            if (known && !e.import_sampled.empty()) b.import_count(IF_VIEW_DIRTY);
            if ((resolve && (!known || !e.import_sampled.empty() || v->import_merge_pending)) ||
                (e.in_pass && op == CG_REC_DRAW_MESH)) {
                refresh_import_images(e, resolve, compute, known, prim);
                if (vk_submit_terminal(v)) break;
            }
        }
        if (it.kind == IT_BEGIN) {
            if constexpr (Strict) {
                if (v->eager_ready_images && v->import_images_pending && !v->import_merge_pending &&
                    !v->pool_dirty_images.empty() && b.s->draws > 0 &&
                    (e.eager_sweep_dirty_gen != v->pool_dirty_gen || e.eager_sweep_cpu_done != v->import_cpu_done)) {
                    e.eager_sweep_dirty_gen = v->pool_dirty_gen;
                    e.eager_sweep_cpu_done = v->import_cpu_done;
                    vk_pool_sweep_ready(v, e.work_cb(), *b.bt, allow_speculative_eager_detile(v, b));
                    e.pools_bound[1] = VK_NULL_HANDLE;
                    if (e.set0_history) e.set0_history[1].layout = VK_NULL_HANDLE;
                }
            }
            ImportDetailScope timing(Strict ? &b : nullptr, IF_PASS_EDGES);
            e.access_pass = it.pass;
            if (v->trace_loss) v->recording.passes++;
            checkpoint(e, CP_PASS, it.pass);
            const size_t at = (size_t)(&it - b.s->items.data());
            prepare_pass_indirect(e, b.s->passes[it.pass], b.s->items, at);
            begin_pass<Strict>(e, b.s->passes[it.pass], b.s->items, at);
            continue;
        }
        if (it.kind == IT_END) {
            ImportDetailScope timing(Strict ? &b : nullptr, IF_PASS_EDGES);
            const bool trace_pass = b.trace && e.in_pass;
            if (e.in_pass) {
                prof_pass_end(e, b.s->passes[it.pass]);
                end_rendering(e, (PassEnd)it.end_reason);
            }
            e.access_pass = UINT32_MAX;
            end_watch(e);
            e.in_pass = 0, e.pass = nullptr, e.pass_int_attachments = 0;
            memset(e.pass_color_fmt, 0, sizeof e.pass_color_fmt);
            v->cur_in_pass = 0;
            barrier(e);
            const Pass &ps = b.s->passes[it.pass];
            if (trace_pass && ps.has_depth && snaps.size() < 64) {   // diagnosis: its depth as the pass left it (32-bit float)
                Img *im = vk_img_get(v, &ps.depth.img, 1);
                if ((im && im->fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) || (im && im->fmt == VK_FORMAT_D32_SFLOAT)) {
                    Snap sn;
                    sn.w = ps.w, sn.h = ps.h, sn.pass = it.pass + 1000, sn.bpp = 4;
                    sn.buf = vk_buffer(v, (uint64_t)sn.w * sn.h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &sn.a);
                    if (sn.buf) {
                        VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_DEPTH_BIT, ps.depth.view.base_level, 0, 1}, {0, 0, 0}, {sn.w, sn.h, 1}};
                        vkCmdCopyImageToBuffer(e.work_cb(), im->img, VK_IMAGE_LAYOUT_GENERAL, sn.buf, 1, &c);
                        vk_barrier_all(e.cb);
                        snaps.push_back(sn);
                    }
                }
            }
            if (trace_pass && ps.ncolor && ps.has_color[0] && (format_info(ps.color[0].img.format).bpb == 4 || format_info(ps.color[0].img.format).bpb == 8) &&
                format_info(ps.color[0].img.format).bw == 1 && snaps.size() < 64) {
                // diagnosis: the pass's first colour attachment as this pass left it
                Img *im = vk_img_get(v, &ps.color[0].img, 1);
                if (im) {
                    Snap sn;
                    sn.w = ps.w, sn.h = ps.h, sn.pass = it.pass;
                    sn.bpp = format_info(ps.color[0].img.format).bpb;
                    sn.buf = vk_buffer(v, (uint64_t)sn.w * sn.h * sn.bpp, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &sn.a);
                    if (sn.buf) {
                        VkBufferImageCopy c = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, ps.color[0].view.base_level, 0, 1}, {0, 0, 0}, {sn.w, sn.h, 1}};
                        vkCmdCopyImageToBuffer(e.work_cb(), im->img, VK_IMAGE_LAYOUT_GENERAL, sn.buf, 1, &c);
                        vk_barrier_all(e.cb);
                        snaps.push_back(sn);
                    }
                }
            }
            // Split oversized multi-pass frames between passes so a single Metal 4 command buffer stays bounded (the
            // part goes to the GPU at once, recording goes on in another command buffer: no wait)
            if (e.profile) count_prospective_cuts(*e.profile, false);
            if (split_draws && e.part_draws >= split_draws) {
                if (!vk_mem_split(v)) break;
                if (e.profile) e.profile->value[SM_PASS_CUTS]++;
                if (!sync_flush(e)) break;
            }
            continue;
        }
        const CgRecHdr *h = it.rec;
        switch (h->op) {
        case CG_REC_COUNTER: {
            const int op = ((const CgRecCounter *)(h + 1))->op;
            bool repeat = false;
            if (op == CG_COUNTER_TIMESTAMP || op == CG_COUNTER_TIMESTAMP_TOP) {
                // Only adjacent reports at the same stage share a GPU boundary.
                if (reuse_time && i && items[i - 1].kind == IT_REC) {
                    const CgRecHdr *prev = items[i - 1].rec;
                    repeat = prev->op == CG_REC_COUNTER && ((const CgRecCounter *)(prev + 1))->op == op;
                }
                if (!repeat) e.mark_dirty(WORK_ALL);
            }
            vk_query_op(v, e.cb, op, repeat);
            break;
        }
        case CG_REC_DRAW: case CG_REC_DRAW_IDX: case CG_REC_DRAW_IDX_IND: case CG_REC_DRAW_INDIRECT: {
            const uint64_t prev_skip = e.b->draws_skipped;
            if (!e.prof_prog) e.prof_prog = e.state().program;
            draw<Strict>(e, h);
            e.known_upload = nullptr;
            if (e.b->draws_skipped == prev_skip) count_work(e);
            // Split inside unusually long passes too (LOAD_OP_LOAD preserves every attachment)
            if (e.profile && e.in_pass) count_prospective_cuts(*e.profile, true);
            if (e.in_pass && split_draws && e.part_draws >= split_draws * 2) {
                const Pass *cur_pass = e.pass;
                end_rendering(e, PASS_PART_CUT);
                e.in_pass = 0, v->cur_in_pass = 0;
                if (!vk_mem_split(v)) goto recording_done;
                if (e.profile) e.profile->value[SM_IN_PASS_CUTS]++;
                if (!sync_flush(e)) goto recording_done;
                watch_pass(e, *cur_pass, b.s->items, (size_t)(&it - b.s->items.data()) + 1);
                begin_rendering(e, *cur_pass, 1);
            }
            break;
        }
        case CG_REC_DRAW_MESH: {
            const uint64_t prev_skip = e.b->draws_skipped;
            draw_mesh<Strict>(e, h);
            e.known_upload = nullptr;
            if (e.b->draws_skipped == prev_skip) count_work(e);
            break;
        }
        case CG_REC_CLEAR_COLOR: case CG_REC_CLEAR_DS:
            if (e.in_pass) clear_in_pass(e, h);
            break;
        case CG_REC_DISPATCH:
            if (v->trace_loss) v->recording.compute++;
            if (dispatch<Strict>(e, h)) count_work(e);
            e.known_upload = nullptr;   // (one skipped records nothing: no part of the split's count)
            break;
        case CG_REC_UPDATE: case CG_REC_COPY_BUF: case CG_REC_FILL_BUF: case CG_REC_COPY_B2I: case CG_REC_COPY_I2B:
        case CG_REC_COPY_I2I: case CG_REC_CLEAR_IMAGE: case CG_REC_UPSCALE:
            if (e.in_pass) e.unsupported++;   // the builder never leaves one inside a pass
            else {
                checkpoint(e, CP_TRANSFER, h->op);
                transfer(e, h);
            }
            break;
        case CG_REC_BARRIER:
            // One barrier. After a dispatch it waits for the next work (cs_game: the next dispatch's barrier, or
            // the loop's flush before anything else), so it is not given twice
            if (e.in_pass) e.unsupported++;
            else if (e.cs_open) e.b->barriers_saved++;
            else barrier(e);
            break;
        default: {
            const bool sample = Strict && b.profile_import &&
                uint32_t(b.import_frame[IF_STATE_RECORDS]++ * 0x9e3779b9u) < (1u << 26);
            if (sample) b.import_count(IF_STATE_SAMPLES);
            ImportDetailScope timing(sample ? &b : nullptr, IF_STATE_APPLY);
            apply(e, h);
            break;
        }
        }
    }
recording_done:
    if constexpr (Strict) b.sample_import_record = false;
    b.dispatches_skipped = e.dispatches_skipped;
    if (vk_submit_terminal(v)) {
        v->cur_cb = VK_NULL_HANDLE, v->cur_cmd = -1, v->cur_frame = -1;
        v->batch = nullptr;
        return;
    }
    {
        ImportDetailScope tail_timing(Strict ? &b : nullptr, IF_BATCH_TAIL);
        if (e.in_pass) end_rendering(e, PASS_BATCH_CLEANUP);
        end_watch(e);
        if (e.cs_open) barrier(e), e.cs_open = 0;
        v->pending_transfers = e.npend != 0;   // order the next batch's first mirror copy after these transfers
        if (e.state_ptr != &e.xs->s) e.xs->s = e.state();
        if (submit_profile_enabled && submit_sample) submit_sample->enter(SM_SUBMIT);
        if (e.profile) {
            e.profile->value[SM_ENCODER_MIRROR_SCRATCH_GROWTHS] +=
                (publications.capacity() > publication_cap) + (uploads.capacity() > upload_cap);
            e.profile->value[SM_ENCODER_ATTACHMENT_SCRATCH_GROWTHS] +=
                (lookups.prepared.capacity() > prepared_cap) + (lookups.begun.capacity() > begun_cap) +
                (lookups.views.capacity() > view_cap);
            summarize_attachment_lookups(e);
        }
        if (reuse_scratch) {
            publications.clear();
            uploads.clear();
            publications.swap(e.xs->mirror_publications);
            uploads.swap(e.xs->mirror_uploads);
        }
        {   // dispatches skipped and storage buffers whose address was not known: a line for the first batches with any
            static int told;
            if ((e.dispatches_skipped || e.storage_unresolved) && told++ < 8)
                vk_log(v, "core: batch: %llu dispatches (%llu skipped), %llu storage buffers not found (zeros bound)",
                       (unsigned long long)e.dispatches, (unsigned long long)e.dispatches_skipped,
                       (unsigned long long)e.storage_unresolved);
        }
        if (v->pipes && b.standin_draws) pipelines_standin_draws(v->pipes, b.standin_draws);   // (its log line's count)
        if (v->shader_access_address) {
            VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                   VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
            VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &mb};
            e.mark_dirty(WORK_ALL);
            vkCmdPipelineBarrier2(v->cur_cb, &di);
        }
        f.fence = b.fence;
        v->cur_frame = -1;
#ifndef __PROSPERO__
        // Keep at most one heavy batch in flight on the GPU: queuing multiple 100-600 ms command buffers trips Apple
        // Silicon's Metal command queue watchdog (VK_ERROR_DEVICE_LOST) and multiplies in-flight command memory. (A batch
        // split into parts sent its earlier parts already; this holds back its last one.)
        if (v->submitted && ((v->heavy_passes && b.s->passes.size() >= 68) || v->last_batch_ns >= 80000000ull)) {
            v->wait_why = Vk::WAIT_THROTTLE;
            vk_wait(v, v->submitted, "heavy_batch_throttle");
            v->wait_why = Vk::WAIT_OTHER;
        }
#endif
        vk_img_write_back_mark(v);   // (before the GPU can write them: a CPU read from then on may need the write-back)
        v->submitted = b.fence;
        if (!v->pool_sets.empty()) v->pool_sets[v->pool_cur].fence = b.fence;   // (the pools' copy this batch bound)
        vk_query_batch_end(v, b.fence);
        if (v->submit_trace) v->submit_trace->recorded(b.fence, plat_now_ns());
        if (v->observe_images) {
            const unsigned points = (1u << IMG_OBS_FENCE) |
                (b.queue_observers & CG_QUEUE_EVENT ? 1u << IMG_OBS_EVENT : 0) |
                (b.queue_observers & CG_QUEUE_REPORT ? 1u << IMG_OBS_REPORT : 0);
            vk_img_observe(v, points);
        }
    }
    const VkResult submitted = vk_cmd_submit(v, b.fence);
    if (submitted == VK_SUCCESS && e.measure_imports) vk_mem_import_batch_usage(v, e.import_used);
    if (submitted != VK_SUCCESS && v->strict_import) vk_sync_failed(v, submitted, "submit strict IMPORT batch");
    if (b.trace) {   // diagnosis: what the GPU's copies of the last draw's uniform block and vertices hold now
        vk_wait(v, b.fence, "debug_snapshot");
        const char *dir = getenv("CG_VK_SNAP_DIR");
        for (Snap &sn : snaps) {
            char path[512];
            snprintf(path, sizeof path, "%s/snap-p%02u-%ubpp.raw", dir ? dir : ".", sn.pass, sn.bpp);
            if (FILE *fo = fopen(path, "wb")) {
                uint32_t wh[2] = {sn.w, sn.h};
                fwrite(wh, 4, 2, fo), fwrite(sn.a.map, sn.bpp, (size_t)sn.w * sn.h, fo), fclose(fo);
            }
            vkDestroyBuffer(v->dev, sn.buf, nullptr), vk_free(v, &sn.a);
        }
        snaps.clear();
        std::vector<uint64_t> addrs = {e.state().ubo[CG_STAGE_VS][0].addr, e.state().vb[0].addr};
        addrs.insert(addrs.end(), trace_storage.begin(), trace_storage.end());
        trace_storage.clear();
        for (uint64_t a : addrs) {
            VkBuffer src;
            VkDeviceSize off;
            const uint64_t nb = 2048;   // (enough for a few of Unreal's 704-byte primitive records)
            if (!a) continue;
            if (!buf_of(v, a, nb, &src, &off)) continue;
            Alloc al;
            VkBuffer dst = vk_buffer(v, nb, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &al);
            if (!dst) continue;
            VkCommandPool pool;
            VkCommandBuffer cb = vk_once_begin(v, &pool);
            if (!cb) {
                vkDestroyBuffer(v->dev, dst, nullptr), vk_free(v, &al);
                continue;
            }
            VkBufferCopy c = {off, 0, nb};
            vkCmdCopyBuffer(cb, src, dst, 1, &c);
            vk_barrier_all(cb);
            if (vk_once_end(v, pool, cb) != VK_SUCCESS) break;
            const float *g = (const float *)al.map;
            vk_log(v, "core: GPU copy at %#llx: %g %g %g %g %g %g %g %g", (unsigned long long)a, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
            if (const char *dir = getenv("CG_VK_SNAP_DIR")) {   // (the 2 KiB, for a closer look)
                char path[512];
                snprintf(path, sizeof path, "%s/gpu-%llx.bin", dir, (unsigned long long)a);
                if (FILE *fo = fopen(path, "wb")) fwrite(al.map, 1, nb, fo), fclose(fo);
            }
            vkDestroyBuffer(v->dev, dst, nullptr), vk_free(v, &al);
        }
    }
    static uint64_t unsupported_total, told_at;
    unsupported_total += e.unsupported;
    if (unsupported_total > told_at * 2 + 16) {
        told_at = unsupported_total;
        vk_log(v, "core: %llu uses of what the Vulkan back end does not do yet (alpha test, storage, line loops...)",
               (unsigned long long)unsupported_total);
    }
    v->batch = nullptr;
}

static void encode_batch(Enc &e) {
    e.state().prim = -1;
#ifdef __PROSPERO__
    encode_batch_impl<true>(e);
#else
    if (e.v->strict_import) encode_batch_impl<true>(e);
    else encode_batch_impl<false>(e);
#endif
}


// ---- the pipeline path (pipeline.h): Vulkan graphics pipelines from a PipeDesc, on the build thread

static void *pipe_build_for(void *self, const PipeDesc &d, int *cache_hit, Program *p) {
    Vk *v = (Vk *)self;
    VkProg *vp = p ? (VkProg *)p->be : nullptr;
    const int mesh = d.variant == PIPE_VARIANT_MESH;
    if (vp && mesh) vp = vp->mesh;                                                   // the mesh set
    else if (vp && d.variant) vp = d.variant <= 5 ? vp->topo[d.variant - 1] : nullptr;   // per input topology (geometry)
    else if (vp && d.standin) vp = vp->pull;                                         // the stand-in's set
    if (!vp || !vp->mod[mesh ? CG_STAGE_MESH : CG_STAGE_VS]) return nullptr;
    VkPipelineShaderStageCreateInfo st[4];
    uint32_t nst = 0;
    for (int s : {CG_STAGE_TASK, CG_STAGE_MESH, CG_STAGE_VS, CG_STAGE_GS, CG_STAGE_FS}) {
        if (!vp->mod[s]) continue;
        st[nst] = vk_pipeline_stage_info(vp->bits[s], vp->mod[s], vp->stage_pin32 >> s & 1);
        ++nst;
    }
    // (the pixel stage with its outputs typed as the pass's integer targets are: the key holds their formats)
    if (nst && vp->mod[CG_STAGE_FS]) st[nst - 1].module = vk_fs_typed(v, p, vp, d.color_fmt, d.blend_en);
    // vertex input: the key's, or none when it is dynamic
    VkVertexInputAttributeDescription at[CG_MAX_VERTEX];
    VkVertexInputBindingDescription bd[CG_MAX_VERTEX];
    uint32_t na = 0, nb = 0, streams = 0;
    const uint32_t max_attr = v->props.limits.maxVertexInputAttributes, max_bind = v->props.limits.maxVertexInputBindings;
    for (uint32_t i = 0; i < CG_MAX_VERTEX; i++)
        if ((d.attr_mask >> i & 1) && d.attr[i].stream < CG_MAX_VERTEX) {
            if (i >= max_attr || d.attr[i].stream >= max_bind) return nullptr;   // (past the device's: no such pipeline)
            VkFormat vf = vk_vertex_format(d.attr[i].format);
            if (vf == VK_FORMAT_UNDEFINED) continue;
            at[na++] = {i, d.attr[i].stream, vf, d.attr[i].offset};
            streams |= 1u << d.attr[i].stream;
        }
    VkVertexInputBindingDivisorDescription bdiv[CG_MAX_VERTEX];
    uint32_t ndiv = 0;
    for (uint32_t i = 0; i < CG_MAX_VERTEX; i++)
        if (streams >> i & 1) {
            bd[nb++] = {i, d.stride[i], d.divisor[i] ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX};
            if (d.divisor[i] > 1 && v->has_divisor) bdiv[ndiv++] = {i, d.divisor[i]};   // (else every instance)
        }
    VkPipelineVertexInputDivisorStateCreateInfo vdiv = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO, nullptr, ndiv, bdiv};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, ndiv ? &vdiv : nullptr, 0, nb, bd, na, at};
    static const VkPrimitiveTopology rep_topo[4] = {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
                                                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, rep_topo[d.topo_class & 3], VK_FALSE};
    VkPipelineTessellationStateCreateInfo ts = {VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO, nullptr, 0, 3};
    VkPipelineViewportStateCreateInfo vps = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = d.polygon == 0 && (v->statics & PS_POLYGON) ? VK_POLYGON_MODE_POINT
                     : d.polygon == 1 && (v->statics & PS_POLYGON) ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    rs.depthClampEnable = d.depth_clamp ? VK_TRUE : VK_FALSE, rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = (VkSampleCountFlagBits)(d.samples ? d.samples : 1), ms.alphaToCoverageEnable = d.a2c;
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba[CG_MAX_COLOR];
    VkFormat cf[CG_MAX_COLOR];
    for (uint32_t i = 0; i < CG_MAX_COLOR; i++) {
        const uint32_t *b = d.blend[i];
        cba[i] = {(VkBool32)(d.blend_en >> i & 1), blend_factor(b[0]), blend_factor(b[1]), blend_op(b[4]), blend_factor(b[2]),
                  blend_factor(b[3]), blend_op(b[5]), (v->statics & PS_WRITE_MASK) ? (VkColorComponentFlags)(d.chmask >> (4 * i) & 0xf) : 0xfu};
        cf[i] = d.color_fmt[i] ? vk_format_dev(v, d.color_fmt[i]) : VK_FORMAT_UNDEFINED;
    }
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
                                              VK_LOGIC_OP_COPY, d.ncolor, cba, {0, 0, 0, 0}};
    VkDynamicState dyn[48];
    uint32_t nd = 0;
    for (VkDynamicState x : {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT, VK_DYNAMIC_STATE_LINE_WIDTH,
                             VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                             VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_CULL_MODE,
                             VK_DYNAMIC_STATE_FRONT_FACE, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
                             VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
                             VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
                             VK_DYNAMIC_STATE_STENCIL_OP, VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
                             VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE})
        dyn[nd++] = x;
    if (mesh)   // (no vertex input, topology or restart in a mesh pipeline: those dynamic states are not allowed)
        for (uint32_t i = 0; i < nd;) {
            if (dyn[i] == VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY || dyn[i] == VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE) dyn[i] = dyn[--nd];
            else i++;
        }
    if (!(v->statics & PS_VERTEX) && !mesh) dyn[nd++] = VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
    if (!(v->statics & PS_BLEND)) dyn[nd++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT, dyn[nd++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
    if (!(v->statics & PS_WRITE_MASK)) dyn[nd++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
    if (!(v->statics & PS_POLYGON)) dyn[nd++] = VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
    if (!(v->statics & PS_SAMPLES)) dyn[nd++] = VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT, dyn[nd++] = VK_DYNAMIC_STATE_SAMPLE_MASK_EXT;
    if (!(v->statics & PS_A2C)) dyn[nd++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
    if (!(v->statics & PS_DEPTH_CLAMP)) dyn[nd++] = VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT;
    VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, nd, dyn};
    VkFormat dfmt = d.depth_fmt ? vk_format_dev(v, d.depth_fmt) : VK_FORMAT_UNDEFINED;
    VkImageAspectFlags da = d.depth_fmt ? vk_aspects(d.depth_fmt) : 0;
    // creation feedback (Vulkan 1.3): whether the driver found the pipeline in its cache
    VkPipelineCreationFeedback fb = {}, fbs[CG_STAGES] = {};
    VkPipelineCreationFeedbackCreateInfo fbi = {VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO, nullptr, &fb, nst, fbs};
    VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, &fbi, 0, d.ncolor, cf,
                                        (da & VK_IMAGE_ASPECT_DEPTH_BIT) ? dfmt : VK_FORMAT_UNDEFINED,
                                        (da & VK_IMAGE_ASPECT_STENCIL_BIT) ? dfmt : VK_FORMAT_UNDEFINED};
    VkGraphicsPipelineCreateInfo gi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri, 0, nst, st,
                                       (v->statics & PS_VERTEX) && !mesh ? &vi : nullptr, mesh ? nullptr : &ia,
                                       d.topo_class == 3 && !mesh ? &ts : nullptr, &vps, &rs,
                                       &ms, &ds, &cb, &dy, vp->layout, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, -1};
    VkPipeline out = VK_NULL_HANDLE;
    if (vk_create_cached_pipeline(v, p, gi, d, &out, cache_hit)) return nullptr;
    if (*cache_hit < 0 && (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT))
        *cache_hit = (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) ? 1 : 0;
    return (void *)out;
}
static void *pipe_build(void *self, const PipeDesc &d, int *cache_hit) {
    Vk *v = static_cast<Vk *>(self);
    Program *p = v->progs_ref ? programs_get(v->progs_ref, d.program, SM_LOOKUP_PIPE_BUILD) : nullptr;
    return pipe_build_for(self, d, cache_hit, p);
}

static void pipe_destroy(void *self, void *p) { vkDestroyPipeline(((Vk *)self)->dev, (VkPipeline)p, nullptr); }
static size_t pipe_cache_save(void *self, void *out, size_t max) {
    Vk *v = (Vk *)self;
    size_t n = max;
    if (!v->pcache) return 0;
    if (!out) return vkGetPipelineCacheData(v->dev, v->pcache, &n, nullptr) == VK_SUCCESS ? n : 0;   // (its size)
    if (vkGetPipelineCacheData(v->dev, v->pcache, &n, out) != VK_SUCCESS) return 0;   // (grown since: next time)
    return n;
}
static void pipe_log(void *self, const char *line) { vk_log(static_cast<Vk *>(self), "%s", line); }

int vk_pipe_init(Vk *v) {
    if (!v->pipe_mode || v->pipes) return 1;
    PipeBackend be = {v, pipe_build, pipe_destroy, pipe_cache_save, pipe_log};
    v->pipes = pipelines_new(be, v->cfg->cache_dir, v->device_id, nullptr, v->residency);
    pipelines_set_prebuild(v->pipes, v->residency);   // (elsewhere a program's key only names it in the fault table)
    v->pipe_front = pipe_front_new(), v->standin_front = pipe_front_new();
    if (v->standins) {   // (their own thread and fault table; the driver's cache object is shared, saved by the above)
        std::string id = std::string(v->device_id) + "-standins";
        v->standin_pipes = pipelines_new(be, v->cfg->cache_dir, id.c_str(), nullptr, 1, false);
        pipelines_set_prebuild(v->standin_pipes, v->residency);
        pipelines_set_standins(v->pipes, v->standin_pipes);
    }
    if (v->residency) return 1;
    size_t n = 0;
    const void *data = pipelines_cache_data(v->pipes, &n);
    VkPipelineCacheCreateInfo pc = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, n, data};
    if (vkCreatePipelineCache(v->dev, &pc, nullptr, &v->pcache)) {   // (data of another driver: start empty)
        pc.initialDataSize = 0, pc.pInitialData = nullptr;
        vkCreatePipelineCache(v->dev, &pc, nullptr, &v->pcache);
    }
    pipelines_cache_consumed(v->pipes);
    return 1;
}

void vk_pipe_free(Vk *v) {
    pipelines_stop(v->standin_pipes);   // (its builds end first; the real ones' Pipelines saves the shared cache)
    if (v->pipes) pipelines_free(v->pipes);
    v->pipes = nullptr;
    if (v->standin_pipes) pipelines_free(v->standin_pipes);
    v->standin_pipes = nullptr;
    pipe_front_free(v->pipe_front), pipe_front_free(v->standin_front);
    v->pipe_front = v->standin_front = nullptr;
    v->compact_pipe_front.reset();
    if (v->pcache) vkDestroyPipelineCache(v->dev, v->pcache, nullptr);
    v->pcache = VK_NULL_HANDLE;
}

VkPipeline vk_pipe_for(Vk *v, const PipeDesc &d, int sync) { return (VkPipeline)pipelines_get(v->pipes, d, sync); }

// The prebuild (core.cpp): what draw() and draw_emulated() would ask for with this state
bool vk_prebuild_draw(void *self, Program *p, const DrawKey &k, int sync, bool cold) {
    Vk *v = (Vk *)self;
    VkProg *vp = p ? (VkProg *)p->be : nullptr;
    if (!vp || !v->pipes) return false;
    const uint32_t in = p->sum.st[CG_STAGE_VS].inputs;
    const int prim = k.prim, real = !(v->cfg->standin_only && vp->pull);
    const bool prebuild_standin = v->standins && vp->pull && (!v->residency || !real);
    bool ready = true, requested = false;
    auto get = [&](const PipeDesc &d) {
        requested = true;
        Pipelines *pipes = d.standin ? v->standin_pipes : v->pipes;
        if (cold) {
            const PipelineKey key = pipeline_key(d, p->pair_key);
            const auto status = pipelines_cold_begin(pipes, key, d);
            if (status != PrebuildPipeline::Build) {
                if (status == PrebuildPipeline::Faulted) ready = false;
                return;
            }
#ifdef __APPLE__
            const bool sample = v->residency_report && v->cold_report_samples++ < 8;
            malloc_statistics_t before{}, live{}, after{};
            if (sample) malloc_zone_statistics(nullptr, &before);
#endif
            const uint64_t start = plat_now_ns();
            int hit = -1;
            void *pipeline = pipe_build_for(v, d, &hit, p);
            const uint64_t ns = plat_now_ns() - start;
#ifdef __APPLE__
            if (sample) malloc_zone_statistics(nullptr, &live);
#endif
            const bool released = pipelines_cold_result(pipes, key, pipeline, hit, ns);
            if (!pipeline) ready = false;
#ifdef __APPLE__
            if (sample) {
                malloc_zone_statistics(nullptr, &after);
                vk_log(v, "core: residency cold pipeline %s %.3f ms cache_hit=%d outcome=%s "
                          "malloc before/live/after %zu/%zu/%zu KiB",
                       d.standin ? "stand-in" : "graphics", ns / 1e6, hit,
                       !pipeline ? "failed" : released ? "released" : "adopted",
                       before.size_in_use / 1024, live.size_in_use / 1024, after.size_in_use / 1024);
            }
#else
            (void)released;
#endif
        } else if (!pipelines_get(pipes, d, sync, p->pair_key)) ready = false;
    };
    if (prim == PIPE_PRIM_MESH) {   // a mesh draw's (draw_mesh)
        if (vp->mesh) get(desc_of(v, p, k, 2, PIPE_VARIANT_MESH, 0, 0));
        return requested && ready;
    }
    if (p->st[CG_STAGE_GS].present) {
        int t = gs_input(prim);
        if (t < 0 || !vp->topo[t]) return false;
        if (!p->emulated) {
            get(desc_of(v, p, k, topo_class(prim), 1 + t, in, 0));
            return requested && ready;
        }
        const int store_prim = k.store_restart ? 3 : 0;
        uint32_t topo = p->gs_ds[t].refl ? p->gs_ds[t].refl->emulation_topology : 4;
        if (real) get(desc_of(v, p, k, topo_class(store_prim), 0, in, 0));
        if (prebuild_standin) get(desc_of(v, p, k, topo_class(store_prim), 0, in, 1));
        get(desc_of(v, p, k, topo == 0 ? 0 : topo == 1 ? 1 : 2, 1 + t, 0, 0));
        return requested && ready;
    }
    if (real) get(desc_of(v, p, k, topo_class(prim), 0, in, 0));
    if (prebuild_standin) get(desc_of(v, p, k, topo_class(prim), 0, in, 1));
    return requested && ready;
}

bool vk_prebuild_shader_draw(void *self, Program *p, const DrawKey &k) {
    Vk *v = (Vk *)self;
    VkProg *vp = p ? (VkProg *)p->be : nullptr;
    if (!vp) return false;
    VkProg *set = vp;
    if (k.prim == PIPE_PRIM_MESH) set = vp->mesh;
    else if (p->st[CG_STAGE_GS].present) {
        int t = gs_input(k.prim);
        set = t >= 0 ? vp->topo[t] : nullptr;
    }
    if (!set || !set->sh[CG_STAGE_FS] || !set->bin[CG_STAGE_FS] || !set->bin[CG_STAGE_FS]->refl) return false;
    const auto variant = fragment_variant(*set->bin[CG_STAGE_FS], k.d.color_fmt, k.d.blend_en, false);
    if (!variant.key) return false;
    VkShaderEXT sh[CG_STAGES];
    return vk_sh_typed(v, p, set, k.d.color_fmt, k.d.blend_en, sh);
}

void vk_pipe_stats(void *self, PipeStats *real, PipeStats *standins) {
    Vk *v = (Vk *)self;
    memset(real, 0, sizeof *real), memset(standins, 0, sizeof *standins);
    if (v->pipes) *real = pipelines_stats(v->pipes);
    if (v->standin_pipes) *standins = pipelines_stats(v->standin_pipes);
}

}   // namespace cg
