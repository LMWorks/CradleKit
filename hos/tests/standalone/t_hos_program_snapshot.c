// SPDX-License-Identifier: GPL-3.0-or-later
// Link nvn_api_obj.c and shader.c with dead stripping to test the real NVN program calls without a guest.
#include <stdlib.h>
#include <string.h>

#include "nvn_api.h"
#include "platform.h"
#include "t.h"

void nvnp_nvnProgramInitialize(Cpu *c);
void nvnp_nvnProgramSetShaders(Cpu *c);
void nvnp_nvnProgramFinalize(Cpu *c);

unsigned rt_trace;
void rt_log(const char *fmt, ...) { (void)fmt; }
uint64_t nvn_new_serial(void) { static uint64_t next; return ++next; }
void nvn_called(uint8_t *seen, const char *name) { (void)seen; (void)name; }
int kern_core_away(void) { return 0; }
void kern_core_back(int *away) { (void)away; }
int mem_guest_ok(uint64_t addr, uint64_t size) { return plat_mem_readable(addr, size); }
static void release(const prog_t *p) { (void)p; }
const GfxBackend *gfx_backend(void) {
    static const GfxBackend backend = {.program_release = release};
    return &backend;
}

int main(void) {
    uint32_t control[0xd8 / 4] = {[0] = 0x98761234, [1] = 0xc9, [0x38 / 4] = 16, [0x40 / 4] = 16, [0x44 / 4] = 32};
    const uint8_t original[32] = {0x4d, 0x79, [16] = 0x47, [17] = 0x79};
    uint8_t guest_code[sizeof original];
    memcpy(guest_code, original, sizeof original);
    NVNshaderData stage = {(uintptr_t)guest_code, control};
    prog_t program = {0};
    Cpu cpu = {.x = {(uintptr_t)&program}};
    nvnp_nvnProgramInitialize(&cpu);
    cpu.x[0] = (uintptr_t)&program, cpu.x[1] = 1, cpu.x[2] = (uintptr_t)&stage;
    nvnp_nvnProgramSetShaders(&cpu);
    T_CHECK(cpu.x[0] == 1);
    if (cpu.x[0] == 1) {
        memset(guest_code, 0x10, sizeof guest_code);
        memset(control, 0, sizeof control);
        const uint8_t *snapshot = (const uint8_t *)(uintptr_t)program.sd[0].data;
        T_CHECK(snapshot != guest_code && !memcmp(snapshot, original, sizeof original));
        T_CHECK(((const uint32_t *)program.sd[0].control)[0] == 0x98761234);

        // A bound slot can keep reading the snapshot after the NVN program is finalized.
        ProgShaderStorage *bound = program.shaders;
        nvn_program_storage_retain(bound);
        cpu.x[0] = (uintptr_t)&program;
        nvnp_nvnProgramFinalize(&cpu);
        T_CHECK(!memcmp(snapshot, original, sizeof original));
        nvn_program_storage_release(bound);
    }
    return T_DONE();
}
