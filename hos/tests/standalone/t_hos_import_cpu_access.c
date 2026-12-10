// SPDX-License-Identifier: GPL-3.0-or-later
// Link as for t_hos_gfx_exit with dead stripping. Pass "available" to model import access or "null" to test GPU=null.
#define HOS_TEST_IMPORT_ACCESS 1
#define cg_core_import_access_enabled mock_import_access_enabled
#define cg_core_finish_checked mock_finish
#define cg_core_import_probe mock_import_probe
#define cg_core_import_cpu_access mock_import_access
#define cg_core_import_copy_hazard mock_copy_hazard
#define cg_core_import_copy_hazard_detail mock_copy_hazard_detail
#define cg_core_import_copy_write_back mock_copy_write_back
#define cg_core_read_image mock_read_image
#define cg_core_fence_failed mock_fence_failed
#define cg_image_read_texels mock_read_texels
#include "../../nvn/gfx_core.c"
#undef cg_core_import_access_enabled
#undef cg_core_finish_checked
#undef cg_core_import_probe
#undef cg_core_import_cpu_access
#undef cg_core_import_copy_hazard
#undef cg_core_import_copy_hazard_detail
#undef cg_core_import_copy_write_back
#undef cg_core_read_image
#undef cg_core_fence_failed
#undef cg_image_read_texels
#include "t.h"

const HosGame hos_game = {.name = "NVN import CPU access test"};
const char rt_game_display[] = "";
int rt_linked_modules(RtModule *out, int max) { (void)out; (void)max; return 0; }

void nvnp_nvnMemoryPoolInitialize(Cpu *c);
void nvnp_nvnMemoryPoolFinalize(Cpu *c);
void nvnp_nvnTextureReadTexelsStrided(Cpu *c);
void nvnp_nvnTextureWriteTexelsStrided(Cpu *c);
int cg_image_read_texels(const uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r,
                         uint8_t *dst, uint64_t row, uint64_t slice);

static uint8_t imported[4096], ordinary[4096] __attribute__((aligned(4096)));
static int fail_access, terminal, read_fallbacks, reads, writes;
static uint64_t extra_import;
static uint8_t *pending_byte;
static uint8_t gpu_value;
static PlatEvent requested, completed;
static int check_copy_lock, direct_copy;
static int copy_lock_checks, copy_writebacks, copy_detail_checks;
static int backend_available, delay_retirement, retirement_failed;
static PlatEvent finishing, retire_now;
static uint8_t gpu_copy_dst, gpu_texel_dst;

int cg_core_finish_checked(CgCore *c);
int cg_core_import_access_enabled(const CgCore *c);

int mock_import_access_enabled(const CgCore *c) { return backend_available || cg_core_import_access_enabled(c); }

int mock_finish(CgCore *c) {
    if (delay_retirement) {
        plat_event_set(&finishing);
        if (!plat_event_wait_ns(&retire_now, 2000000000)) return 0;
        gpu_copy_dst = ordinary[2048];
        gpu_texel_dst = ordinary[0];
    }
    return cg_core_finish_checked(c) && !retirement_failed;
}

static void check_submit_lock(int held) {
    const int acquired = plat_mutex_trylock(&submit_mu);
    T_EQ_U64(acquired, !held);
    if (acquired) plat_mutex_unlock(&submit_mu);
}

static void gpu_access(void *unused) {
    (void)unused;
    if (!plat_event_wait_ns(&requested, 1000000000)) return;
    plat_sleep_ms(15);
    if (gpu_value) *pending_byte = gpu_value;
    else gpu_value = *pending_byte;
    plat_event_set(&completed);
}

int mock_import_probe(CgCore *c, uint64_t epoch, uint64_t addr, uint64_t size) {
    (void)c; (void)epoch;
    const uint64_t lo = (uintptr_t)imported;
    const int overlap = size && ((addr < lo + sizeof imported && lo < addr + size) ||
                                 (extra_import && addr <= extra_import && extra_import < addr + size));
    return CG_IMPORT_MASK_HIT | (overlap ? CG_IMPORT_OVERLAP : 0);
}

int mock_copy_hazard(const CgCore *c, uint64_t addr, uint64_t size) {
    (void)c;
    if (!direct_copy) return -1;
    return direct_copy == 2 && (mock_import_probe(NULL, 0, addr, size) & CG_IMPORT_OVERLAP);
}

int mock_copy_hazard_detail(const CgCore *c, uint64_t addr, uint64_t size) {
    ++copy_detail_checks;
    const int hazard = mock_copy_hazard(c, addr, size);
    return hazard > 0 ? 7 : hazard;
}

void mock_copy_write_back(CgCore *c, uint64_t addr, uint64_t size, CgRange *owned) {
    (void)c;
    check_submit_lock(1);
    ++copy_writebacks;
    if (owned) *owned = (CgRange){(uintptr_t)imported, sizeof imported};
    if (size && addr == (uintptr_t)imported) imported[0] = 0xcb;
}

int mock_import_access(CgCore *c, uint64_t addr, uint64_t size, int write) {
    (void)c;
    check_submit_lock(1);
    if (!size || addr >= (uintptr_t)imported + sizeof imported || addr + size <= (uintptr_t)imported) return 1;
    if (write) ++writes;
    else ++reads;
    if (fail_access) return 0;
    if (pending_byte && (uintptr_t)pending_byte >= addr && (uintptr_t)pending_byte - addr < size) {
        plat_event_set(&requested);
        const int ok = plat_event_wait_ns(&completed, 1000000000);
        pending_byte = NULL;
        return ok;
    }
    return 1;
}

int mock_fence_failed(CgCore *c, uint64_t value) { (void)c; (void)value; return terminal; }

int mock_read_image(CgCore *c, const CgImage *img, const CgView *view, const CgRegion *r,
                    uint8_t *dst, uint64_t row, uint64_t slice) {
    (void)c; (void)img; (void)view; (void)r; (void)dst; (void)row; (void)slice;
    check_submit_lock(1);
    return 0;
}

int mock_read_texels(const uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r,
                     uint8_t *dst, uint64_t row, uint64_t slice) {
    ++read_fallbacks;
    check_submit_lock(backend_available);
    return cg_image_read_texels(base, img, view, r, dst, row, slice);
}

static PlatThread *start_gpu(uint8_t *byte, uint8_t value) {
    pending_byte = byte;
    gpu_value = value;
    plat_event_reset(&requested);
    plat_event_reset(&completed);
    return plat_thread_new(gpu_access, NULL, "model-gpu");
}

static void checked_memmove(uint64_t dst, uint64_t src, uint64_t size) {
    if (check_copy_lock) {
        ++copy_lock_checks;
        check_submit_lock(check_copy_lock > 0);
    }
    memmove((void *)(uintptr_t)dst, (void *)(uintptr_t)src, size);
}

typedef struct {
    GuestFn call;
    Cpu cpu;
    PlatEvent entered, done;
} ClosingAccess;

static void closing_access(void *arg) {
    ClosingAccess *a = arg;
    plat_event_set(&a->entered);
    a->call(&a->cpu);
    plat_event_set(&a->done);
}

static void check_disjoint_access(GuestFn copy, Cpu write) {
    uint8_t src[52] = {0x43};
    write.x[3] = (uintptr_t)src;
    ClosingAccess access[2] = {
        {.call = copy, .cpu = {.x = {(uintptr_t)(ordinary + 2048), (uintptr_t)src, 1}}},
        {.call = nvnp_nvnTextureWriteTexelsStrided, .cpu = write},
    };
    // The bound spans across this gap between two block-linear rows, neither of which touches it.
    extra_import = (uintptr_t)ordinary + 8;
    for (unsigned i = 0; i < 2; ++i) {
        plat_event_init(&access[i].entered, 1, 0);
        plat_event_init(&access[i].done, 1, 0);
        plat_mutex_lock(&submit_mu);
        PlatThread *thread = plat_thread_new(closing_access, &access[i], "disjoint-access");
        T_CHECK(thread && plat_event_wait_ns(&access[i].entered, 1000000000));
        T_EQ_U64(plat_event_wait_ns(&access[i].done, 1000000000), 1);
        plat_mutex_unlock(&submit_mu);
        T_CHECK(thread && plat_thread_join_ns(thread, 2000000000));
    }
    T_EQ_U64(ordinary[2048], 0x43);
    T_EQ_U64(ordinary[0], 0x43);
    extra_import = 0;
}

static void close_core(void *arg) {
    (void)arg;
    gfx_backend()->exit_release();
}

static void check_closing_access(GuestFn copy, Cpu write) {
    ordinary[0] = 0x25, ordinary[2048] = 0x34, imported[0] = 0x61;
    ClosingAccess access[2] = {
        {.call = copy, .cpu = {.x = {(uintptr_t)(ordinary + 2048), (uintptr_t)imported, 1}}},
        {.call = nvnp_nvnTextureWriteTexelsStrided, .cpu = write},
    };
    PlatThread *callers[2];
    delay_retirement = 1;
    plat_event_init(&finishing, 1, 0);
    plat_event_init(&retire_now, 1, 0);
    CgCore *pin = core_acquire(0);
    PlatThread *closer = plat_thread_new(close_core, NULL, "close-core");
    for (unsigned i = 0; i < 1000 && !__atomic_load_n(&core_closing, __ATOMIC_ACQUIRE); ++i) plat_sleep_ms(1);
    T_CHECK(__atomic_load_n(&core_closing, __ATOMIC_ACQUIRE));
    for (unsigned i = 0; i < 2; ++i) {
        plat_event_init(&access[i].entered, 1, 0);
        plat_event_init(&access[i].done, 1, 0);
        callers[i] = plat_thread_new(closing_access, &access[i], "closing-access");
        T_CHECK(callers[i] && plat_event_wait_ns(&access[i].entered, 1000000000));
        T_CHECK(!plat_event_wait_ns(&access[i].done, 20000000));
    }
    check_submit_lock(0);
    core_release(&pin);
    T_CHECK(plat_event_wait_ns(&finishing, 1000000000));
    for (unsigned i = 0; i < 2; ++i) T_CHECK(!plat_event_wait_ns(&access[i].done, 20000000));
    plat_event_set(&retire_now);
    T_CHECK(closer && plat_thread_join_ns(closer, 2000000000));
    for (unsigned i = 0; i < 2; ++i) T_CHECK(callers[i] && plat_thread_join_ns(callers[i], 2000000000));
    T_EQ_U64(gpu_copy_dst, 0x34);
    T_EQ_U64(gpu_texel_dst, 0x25);
    T_EQ_U64(ordinary[2048], retirement_failed ? 0x34 : 0x61);
    T_EQ_U64(ordinary[0], retirement_failed ? 0x25 : 0x61);
}

int main(int argc, char **argv) {
    cfg_set("CORE_DEVICE", "none");
    cfg_set("CORE_MANIFEST", "0");
    if (argc == 2 && !strcmp(argv[1], "null")) {
        // Standalone tests skip hos_main, which normally initializes the runtime config.
        ((RtConfig *)rt_config())->gpu = "null";
        T_CHECK(gfx_backend() == &gfx_null_backend);
        T_EQ_U64(import_access, IMPORT_PENDING);
        T_CHECK(!core);
        const uint8_t source[] = {0x29, 0x62, 0x17};
        T_CHECK(nvn_guest_copy_bytes(ordinary, source, sizeof source));
        T_CHECK(!memcmp(ordinary, source, sizeof source));
        T_EQ_U64(import_access, IMPORT_PENDING);
        T_CHECK(!core);
        return T_DONE();
    }
    const GfxBackend *b = gfx_backend();
    retirement_failed = argc == 2 && !strcmp(argv[1], "unretired");
    backend_available = retirement_failed || (argc == 2 && !strcmp(argv[1], "available"));
    const int enabled = backend_available;
    T_CHECK(b->guest_memcpy != NULL);
    GuestFn mem_copy = hostfn_override("memcpy");
    if (!mem_copy) return 1;
    plat_event_init(&requested, 1, 0);
    plat_event_init(&completed, 1, 0);

    pool_t pool = {0};
    const pool_builder_t builder = {.mem = ordinary, .size = sizeof ordinary, .flags = NVN_MEMORY_POOL_FLAGS_CPU_CACHED};
    Cpu cpu = {.x = {(uintptr_t)&pool, (uintptr_t)&builder}};
    nvnp_nvnMemoryPoolInitialize(&cpu);
    T_EQ_U64(cpu.x[0], 1);
    T_EQ_U64(import_access, enabled ? IMPORT_ENABLED : IMPORT_UNAVAILABLE);
    tex_t tex = {.d = {.target = NVN_TEXTURE_TARGET_2D_ARRAY, .format = NVN_FORMAT_RGBA8,
                       .width = 2, .height = 2, .depth = 2, .levels = 1},
                 .mem = ordinary, .pool = &pool};
    nvn_tex_layout(&tex.d, &tex.L);
    const NVNcopyRegion region = {0, 0, 0, 2, 2, 2};
    uint8_t dst[40] = {0};
    const Cpu write = {.x = {(uintptr_t)&tex, 0, (uintptr_t)&region, (uintptr_t)imported, 12, 32}};
    const Cpu read = {.x = {(uintptr_t)&tex, 0, (uintptr_t)&region, (uintptr_t)dst, 8, 16}};
    imported[32 + 12 + 7] = 0x13;
    PlatThread *gpu = enabled ? start_gpu(&imported[32 + 12 + 7], 0x91) : NULL;
    const size_t pending_before_write = pend_n;
    cpu = write;
    nvnp_nvnTextureWriteTexelsStrided(&cpu);
    T_EQ_U64(pend_n, enabled ? 0 : pending_before_write + 1);
    if (enabled) T_CHECK(gpu && plat_thread_join_ns(gpu, 2000000000));
    cpu = read;
    nvnp_nvnTextureReadTexelsStrided(&cpu);
    T_EQ_U64(dst[31], enabled ? 0x91 : 0x13);
    T_EQ_U64(reads, enabled ? 4 : 0);
    T_EQ_U64(writes, 0);
    terminal = 1;
    memset(dst, 0, sizeof dst);
    cpu = read;
    nvnp_nvnTextureReadTexelsStrided(&cpu);
    T_EQ_U64(read_fallbacks, enabled ? 1 : 2);
    T_EQ_U64(dst[31], enabled ? 0 : 0x13);
    terminal = 0;

    if (enabled) {
        const CgRegion blocks = {.w = 5, .h = 5, .d = 2};
        const tex_t compressed = {.d.format = NVN_FORMAT_RGBA_ASTC_4x4};
        uint64_t span = 0;
        T_CHECK(texel_cpu_span(&compressed, &blocks, 48, 128, (uintptr_t)imported, 0, &span));
        T_EQ_U64(span, 208);
        T_CHECK(!texel_cpu_span(&compressed, &blocks, 48, UINT64_MAX, (uintptr_t)imported, 0, &span));
        T_CHECK(!texel_cpu_span(&compressed, &blocks, 48, 128, UINTPTR_MAX - 207, 0, &span));
        for (unsigned n = 1; n <= 1024; n *= 1024) {
            ordinary[1024] = 0;
            gpu = start_gpu(imported, 0x31);
            cpu = (Cpu){.x = {(uintptr_t)(ordinary + 1024), (uintptr_t)imported, n}};
            mem_copy(&cpu);
            T_CHECK(gpu && plat_thread_join_ns(gpu, 2000000000));
            T_EQ_U64(cpu.x[0], (uintptr_t)(ordinary + 1024));
            T_EQ_U64(ordinary[1024], 0x31);

            imported[0] = 0x72;
            ordinary[0] = 0x54;
            gpu = start_gpu(imported, 0);
            cpu = (Cpu){.x = {(uintptr_t)imported, (uintptr_t)ordinary, n}};
            mem_copy(&cpu);
            T_CHECK(gpu && plat_thread_join_ns(gpu, 2000000000));
            T_EQ_U64(gpu_value, 0x72);
            T_EQ_U64(imported[0], 0x54);
        }
        check_disjoint_access(mem_copy, write);
        check_copy_lock = 1;
        b->guest_memcpy((uintptr_t)imported + 1, (uintptr_t)imported, 1, 0, checked_memmove);
        T_EQ_U64(copy_lock_checks, 1);
        T_EQ_U64(imported[1], imported[0]);
        fail_access = 1;
        b->guest_memcpy((uintptr_t)imported, (uintptr_t)ordinary, 1, 0, checked_memmove);
        T_EQ_U64(copy_lock_checks, 1);
    } else {
        dst[0] = 0x29;
        imported[0] = 0x62;
        T_CHECK(!b->guest_memcpy((uintptr_t)dst, (uintptr_t)imported, 1, 0, checked_memmove));
        T_EQ_U64(dst[0], 0x29);
        cpu = (Cpu){.x = {(uintptr_t)dst, (uintptr_t)imported, 1}};
        mem_copy(&cpu);
        T_EQ_U64(dst[0], imported[0]);
        T_EQ_U64(reads + writes, 0);
    }
    if (enabled && import_stats_enabled) {
        T_CHECK(import_stats[IMPORT_MEMCPY].calls[0] >= 7);
        T_CHECK(import_stats[IMPORT_TEXELS].calls[0] >= 2);
        for (unsigned i = 0; i < IMPORT_CALL_KINDS; ++i) {
            T_CHECK(import_stats[i].calls[1] > import_stats[i].calls[2]);
            T_EQ_U64(import_stats[i].calls[2], import_stats[i].calls[3]);
            T_CHECK(import_stats[i].ns[0] > 0);
        }
        import_stats_present(599);
        T_CHECK(import_stats[IMPORT_MEMCPY].calls[0]);
        import_stats_present(600);
        T_EQ_U64(import_stats[IMPORT_MEMCPY].calls[0], 0);
        T_EQ_U64(import_stats[IMPORT_TEXELS].calls[0], 0);
    }
    if (enabled) {
        const int access_count = reads + writes;
        const int detail_before = copy_detail_checks;
        check_copy_lock = -1;
        direct_copy = 1;
        ordinary[0] = 0xaa;
        T_CHECK(b->guest_memcpy((uintptr_t)imported, (uintptr_t)ordinary, 1, 0x1234, checked_memmove));
        T_EQ_U64(imported[0], 0xaa);
        T_EQ_U64(copy_detail_checks - detail_before, import_stats_enabled ? 2 : 0);
        check_copy_lock = 1;
        direct_copy = 2;
        T_CHECK(b->guest_memcpy((uintptr_t)ordinary, (uintptr_t)imported, 1, 0x1234, checked_memmove));
        T_EQ_U64(ordinary[0], 0xcb);
        T_EQ_U64(copy_writebacks, 1);
        T_EQ_U64(copy_detail_checks - detail_before, import_stats_enabled ? 6 : 0);
        T_EQ_U64(reads + writes, access_count);
        T_EQ_U64(copy_lock_checks, 3);
        direct_copy = 0;
        check_copy_lock = 0;
    }
    if (enabled) check_closing_access(mem_copy, write);
    cpu = (Cpu){.x = {(uintptr_t)&pool}};
    nvnp_nvnMemoryPoolFinalize(&cpu);
    b->exit_release();
    return T_DONE();
}
