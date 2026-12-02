// SPDX-License-Identifier: GPL-3.0-or-later
// core/game_args.c's layout of GAME_ARGS: argv[0] "game", the words split at spaces and tabs, the pointer array ending
// in NULL before the strings, guest addresses from the given base, and nothing for an empty line or one that does not fit.
#include <stdint.h>
#include <string.h>

#include "game_args.c"
#include "t.h"

// stand-ins for the HOS library (game_args_apply is not called here)
const char *cfg_get(const char *name) { (void)name; return NULL; }
void rt_log(const char *fmt, ...) { (void)fmt; }
uint64_t ldr_symbol(const char *name) { (void)name; return 0; }
void *mem_kernel_alloc(uint64_t size, uint64_t align) { (void)size, (void)align; return NULL; }
uint64_t rt_call(Cpu *c, uint64_t fn, int n, ...) { (void)c, (void)fn, (void)n; return 0; }

static uint8_t mem[256];
static uint64_t ptr_at(int i) {
    uint64_t v;
    memcpy(&v, mem + 8 * i, 8);
    return v;
}
static const char *str_at(uint64_t guest, int i) { return (const char *)mem + (ptr_at(i) - guest); }

int main(void) {
    const uint64_t g = 0x7030001000ull;
    T_EQ_U64(game_args_layout("  -NVNTempMemoryPageSize=8\t-ResX=1920 ", mem, g, sizeof mem), 3);
    T_CHECK(!strcmp(str_at(g, 0), "game"));
    T_CHECK(!strcmp(str_at(g, 1), "-NVNTempMemoryPageSize=8"));
    T_CHECK(!strcmp(str_at(g, 2), "-ResX=1920"));
    T_EQ_U64(ptr_at(3), 0);                 // argv[argc] is NULL
    T_EQ_U64(ptr_at(0), g + 8 * 4);         // the strings follow the array
    T_EQ_U64(game_args_layout("", mem, g, sizeof mem), 0);
    T_EQ_U64(game_args_layout("   ", mem, g, sizeof mem), 0);
    T_EQ_U64(game_args_layout(NULL, mem, g, sizeof mem), 0);
    char big[300];
    memset(big, 'x', sizeof big - 1), big[sizeof big - 1] = 0;
    T_EQ_U64(game_args_layout(big, mem, g, sizeof mem), 0);   // does not fit
    return T_DONE();
}
