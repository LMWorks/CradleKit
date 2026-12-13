// SPDX-License-Identifier: GPL-3.0-or-later
// Offscreen NVN copy through the HOS walker and Vulkan. Link as for t_hos_gfx_exit.
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "cradlegfx/core.h"
#include "cradlehos/hos.h"
#include "dispatch.h"
#include "gfx.h"
#include "nvn_api.h"
#include "nvn_tex.h"
#include "t.h"

const HosGame hos_game = {.name = "NVN image stride test"};
const char rt_game_display[] = "";
int rt_linked_modules(RtModule *out, int max) { (void)out; (void)max; return 0; }

void nvnp_nvnMemoryPoolInitialize(Cpu *c);
void nvnp_nvnMemoryPoolFinalize(Cpu *c);
void nvnp_nvnCommandBufferInitialize(Cpu *c);
void nvnp_nvnCommandBufferAddCommandMemory(Cpu *c);
void nvnp_nvnCommandBufferAddControlMemory(Cpu *c);
void nvnp_nvnCommandBufferBeginRecording(Cpu *c);
void nvnp_nvnCommandBufferEndRecording(Cpu *c);
void nvnp_nvnCommandBufferFinalize(Cpu *c);
void nvnp_nvnCommandBufferSetCopyRowStride(Cpu *c);
void nvnp_nvnCommandBufferSetCopyImageStride(Cpu *c);
void nvnp_nvnCommandBufferCopyBufferToTexture(Cpu *c);
void nvnp_nvnTextureReadTexelsStrided(Cpu *c);
extern CgCore *gfx_core_current(void);

int main(int argc, char **argv) {
    const char *mode = argc == 2 ? argv[1] : "mirror";
    cfg_set("CORE_DEVICE", "vulkan");
    cfg_set("CORE_WINDOW", "0");
    cfg_set("CORE_MEM", mode);
    cfg_set("CORE_MANIFEST", "0");
    cfg_set("CORE_PREBUILD", "0");
#ifdef __APPLE__
    T_CHECK(gfx_vulkan_configure_import != NULL);
    if (gfx_vulkan_configure_import) gfx_vulkan_configure_import();
#endif
    const GfxBackend *b = gfx_backend();
    static uint8_t bytes[4 * 4096] __attribute__((aligned(4096)));
    static uint8_t control[4096] __attribute__((aligned(8)));
    pool_t pool = {0};
    const pool_builder_t builder = {.mem = bytes, .size = sizeof bytes, .flags = NVN_MEMORY_POOL_FLAGS_CPU_CACHED};
    Cpu cpu = {.x = {(uintptr_t)&pool, (uintptr_t)&builder}};
    nvnp_nvnMemoryPoolInitialize(&cpu);
    T_CHECK(cpu.x[0] == 1);
    CgCore *core = gfx_core_current();
    if (!core) {
        fprintf(stderr, "t_hos_copy_image_stride: no Vulkan core\n");
        return 1;
    }

#ifdef __APPLE__
    const int strict = !strcmp(mode, "strict");
    T_EQ_U64(b->guest_memcpy != NULL, strict);
    T_EQ_U64(cg_core_import_access_enabled(core), strict);
    T_EQ_U64(cg_core_may_access_import(core, (uintptr_t)bytes, 4), strict);
#endif
    memset(bytes, 0x11, 64);
    memset(bytes + 64, 0x22, 64);
    memset(bytes + 4096, 0x33, 64);
    b->guest_written((uintptr_t)bytes, 8192);

    tex_t tex[2] = {0};
    for (unsigned i = 0; i < 2; ++i) {
        tex[i].d = (nvn_texdesc){.target = NVN_TEXTURE_TARGET_2D_ARRAY, .format = NVN_FORMAT_RGBA8,
                                .width = 16, .height = 1, .depth = 2, .levels = 1};
        nvn_tex_layout(&tex[i].d, &tex[i].L);
        tex[i].mem = bytes + (i + 2) * 4096, tex[i].pool = &pool;
        tex[i].serial = nvn_new_serial();
    }
    cmd_t cmd = {0};
    cpu.x[0] = (uintptr_t)&cmd, cpu.x[1] = 0;
    nvnp_nvnCommandBufferInitialize(&cpu);
    cpu.x[0] = (uintptr_t)&cmd, cpu.x[1] = (uintptr_t)&pool, cpu.x[3] = 4096;
    nvnp_nvnCommandBufferAddCommandMemory(&cpu);
    cpu.x[1] = (uintptr_t)control, cpu.x[2] = sizeof control;
    nvnp_nvnCommandBufferAddControlMemory(&cpu);
    nvnp_nvnCommandBufferBeginRecording(&cpu);
    cpu.x[1] = 64;
    nvnp_nvnCommandBufferSetCopyRowStride(&cpu);
    const NVNcopyRegion region = {0, 0, 0, 16, 1, 2};
    for (unsigned i = 0; i < 2; ++i) {
        cpu.x[1] = i == 0 ? 4096 : 0;
        nvnp_nvnCommandBufferSetCopyImageStride(&cpu);
        cpu.x[1] = (uintptr_t)bytes, cpu.x[2] = (uintptr_t)&tex[i], cpu.x[3] = 0;
        cpu.x[4] = (uintptr_t)&region, cpu.x[5] = 0;
        nvnp_nvnCommandBufferCopyBufferToTexture(&cpu);
    }
    nvnp_nvnCommandBufferEndRecording(&cpu);
    const uint64_t handle = cpu.x[0];
    const uint64_t fence = b->submit(&handle, 1, 0);
    T_CHECK(fence && b->fence_wait(fence, UINT64_MAX));
    for (unsigned i = 0; i < 2; ++i) {
        uint8_t pixels[128] = {0};
        cpu.x[0] = (uintptr_t)&tex[i], cpu.x[1] = 0, cpu.x[2] = (uintptr_t)&region;
        cpu.x[3] = (uintptr_t)pixels, cpu.x[4] = cpu.x[5] = 64;
        nvnp_nvnTextureReadTexelsStrided(&cpu);
        for (unsigned j = 0; j < sizeof pixels; ++j)
            T_EQ_U64(pixels[j], j < 64 ? 0x11 : (i == 0 ? 0x33 : 0x22));
    }
    cpu.x[0] = (uintptr_t)&cmd;
    nvnp_nvnCommandBufferFinalize(&cpu);
    cpu.x[0] = (uintptr_t)&pool;
    nvnp_nvnMemoryPoolFinalize(&cpu);
    T_CHECK(!cg_core_may_access_import(core, (uintptr_t)bytes, 4));
    b->exit_release();
    return T_DONE();
}
