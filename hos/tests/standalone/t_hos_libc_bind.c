// SPDX-License-Identifier: GPL-3.0-or-later
// Link the real relocation path with a small synthetic main, subsdk0 and sdk.
#include "../../loader/loader.c"
#include "t.h"

static GuestFn override, observer;
static void explicit_hook(Cpu *c) { (void)c; }
GuestFn hostfn_override(const char *name) { (void)name; return override; }
GuestFn hostfn_observer(const char *name) { (void)name; return observer; }
int hostfn_table_size(int observers) { (void)observers; return 0; }
const char *hostfn_table_name(int observers, int i) { (void)observers; (void)i; return NULL; }
const char *hostfn_name(uint64_t addr) { (void)addr; return NULL; }
void rt_log(const char *fmt, ...) { (void)fmt; }
void rt_fatal(const char *fmt, ...) { fputs(fmt, stderr); abort(); }
uint64_t hostfn_register(const char *name, GuestFn fn) {
    T_CHECK(!strcmp(name, "memcpy"));
    return fn == explicit_hook ? RT_HOSTFN_BASE + 16 : RT_HOSTFN_BASE;
}
uint64_t hostfn_register_observer(const char *name, GuestFn fn, uint64_t addr) {
    T_CHECK(!strcmp(name, "memcpy") && fn == observer && addr == mods[2].pub.base + 64);
    return RT_HOSTFN_BASE + 32;
}

int main(void) {
    const char *names[] = {"main", "subsdk0", "sdk"};
    Elf64Sym syms[3][2] = {0};
    uint64_t image[3][16] = {0};
    Res plain[3][2] = {0}, jump[3][2] = {0};
    nmods = 3;
    for (int i = 0; i < nmods; i++) {
        Mod *m = &mods[i];
        syms[i][1] = (Elf64Sym){.name = 1, .info = 0x12, .shndx = i == 2, .value = 64};
        m->pub = (RtLoaded){.name = names[i], .base = (uintptr_t)image[i], .size = sizeof image[i]};
        m->syms = syms[i];
        m->strtab = "\0memcpy";
        m->nsyms = 2;
        m->res_plain = plain[i];
        m->res_jump = jump[i];
        make_hash(m);
    }
    uint64_t sdk = mods[2].pub.base + 64;
    Elf64Rela reloc[] = {{0, (1ull << 32) | R_JUMP_SLOT, 0}, {8, (1ull << 32) | R_GLOB_DAT, 0},
                         {16, (1ull << 32) | R_ABS64, 0}, {24, (1ull << 32) | R_ABS64, 4}};
    for (hle_libc = 0; hle_libc <= 1; hle_libc++) {
        memset(plain, 0, sizeof plain);
        memset(jump, 0, sizeof jump);
        for (int i = 0; i < nmods; i++) {
            relocate_table(&mods[i], reloc, sizeof reloc / sizeof reloc[0]);
            T_EQ_U64(image[i][0], hle_libc && i != 2 ? RT_HOSTFN_BASE : sdk);
            T_EQ_U64(image[i][1], sdk);
            T_EQ_U64(image[i][2], sdk);
            T_EQ_U64(image[i][3], sdk + 4);
        }
    }
    override = observer = explicit_hook;
    memset(plain, 0, sizeof plain);
    memset(jump, 0, sizeof jump);
    relocate_table(&mods[0], reloc, 2);
    T_EQ_U64(image[0][0], RT_HOSTFN_BASE + 32);
    T_EQ_U64(image[0][1], RT_HOSTFN_BASE + 16);
    override = observer = NULL;
    syms[0][1].shndx = 1;
    free(mods[0].hash);
    make_hash(&mods[0]);
    memset(jump, 0, sizeof jump);
    relocate_table(&mods[1], reloc, 1);
    T_EQ_U64(image[1][0], mods[0].pub.base + 64);
    return T_DONE();
}
