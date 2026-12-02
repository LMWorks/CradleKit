// SPDX-License-Identifier: GPL-3.0-or-later
// The game's arguments (GAME_ARGS, split at spaces), in place before nninitStartup as on hardware: nn::os takes them
// from the process's argument region in nnosInitialize, and Unreal's nninitStartup reads its memory and NVN options
// there (-SwitchVirtualAddressSpaceSize=, -NVNTempMemoryPageSize=, ...; nxnative docs/reference/memory.md, "Unreal's
// engine address region and its options"). The host has no argument region (nn::init::Start gets 0), so the observer
// of nninitStartup (services/ov_system.c) hands them to nn::os::SetHostArgc / SetHostArgv right before it, as nxnative's
// dm/host/main.c does (@ fe138ad5, MIT, Copyright (c) 2026 seedds). argv[0] is "game"; unset or empty: nothing is set.
#include <stdint.h>
#include <string.h>

#include "cfg.h"
#include "host.h"

#define GAME_ARGS_MAX 63

// Lays out argv (argv[0] "game", then the words of line) in mem, whose guest address is guest and size n: the pointer
// array first, then the strings. Returns argc (1 + the words), or 0 when line has no word or it does not fit.
int game_args_layout(const char *line, uint8_t *mem, uint64_t guest, uint64_t n) {
    const char *words[GAME_ARGS_MAX];
    int len[GAME_ARGS_MAX], argc = 1;
    words[0] = "game", len[0] = 4;
    for (const char *s = line ? line : ""; *s && argc < GAME_ARGS_MAX;) {
        while (*s == ' ' || *s == '\t') s++;
        const char *e = s;
        while (*e && *e != ' ' && *e != '\t') e++;
        if (e > s) words[argc] = s, len[argc++] = (int)(e - s);
        s = e;
    }
    if (argc == 1) return 0;
    uint64_t at = 8 * (uint64_t)(argc + 1);
    for (int i = 0; i < argc; i++) at += (uint64_t)len[i] + 1;
    if (at > n) return 0;
    memset(mem, 0, at);
    at = 8 * (uint64_t)(argc + 1);
    for (int i = 0; i < argc; i++) {
        uint64_t a = guest + at;
        memcpy(mem + 8 * i, &a, 8);
        memcpy(mem + at, words[i], (size_t)len[i]);
        at += (uint64_t)len[i] + 1;
    }
    return argc;
}

// nninitStartup's observer, before the guest definition runs: GAME_ARGS to nn::os, when it is set.
void game_args_apply(Cpu *c) {
    const char *line = cfg_get("GAME_ARGS");
    if (!line || !*line) return;
    uint64_t set_argc = ldr_symbol("_ZN2nn2os11SetHostArgcEi"), set_argv = ldr_symbol("_ZN2nn2os11SetHostArgvEPPc");
    if (!set_argc || !set_argv) {
        rt_log("[RED] game arguments: the SDK exports no nn::os::SetHostArgc / SetHostArgv; GAME_ARGS=%s not set", line);
        return;
    }
    const uint64_t size = 0x1000;
    uint8_t *mem = mem_kernel_alloc(size, 16);
    int argc = game_args_layout(line, mem, (uint64_t)(uintptr_t)mem, size);
    if (!argc) {
        rt_log("[RED] game arguments: GAME_ARGS=%s has no word or is longer than %llu bytes laid out", line,
               (unsigned long long)size);
        return;
    }
    rt_call(c, set_argc, 1, (uint64_t)argc);
    rt_call(c, set_argv, 1, (uint64_t)(uintptr_t)mem);
    rt_log("game arguments before nninitStartup: %s (%d)", line, argc - 1);
}
