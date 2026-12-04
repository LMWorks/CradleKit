// SPDX-License-Identifier: GPL-3.0-or-later
// The production CRT handlers with the platform window's software dirty table. A nonzero test RT_MEM_BASE
// places the mapped bytes elsewhere in the same reservation, exposing host pointers passed back as guest addresses.
#if __has_include("layout.h")
#include "layout.h"
#endif
#include "host.h"
#include "platform.h"
#include "sdk_libc.h"
#include "t.h"

typedef int (*Hook)(Cpu *);

static uint64_t call(Hook hook, uint64_t a, uint64_t b, uint64_t n) {
    Cpu c = {.x = {a, b, n}};
    T_CHECK(hook(&c));
    return c.x[0];
}

int main(void) {
    // HOS sets up the address-indexed watch without initializing the platform window.
    uint64_t raw, marked[3];
    T_CHECK(!plat_win_base() && !plat_win_limit());
    if (!plat_mem_reserve_in(0x10000, RT_ADDRESS_LIMIT, RT_MEM_BASE + 0x4000, 0x10000, 0, &raw) ||
        !plat_mem_commit(raw, RT_MEM_BASE + 0x4000)) return 1;
    plat_mark_host_enable(RT_ADDRESS_LIMIT);
    plat_gpu_mark_init(1);
    hos_sdk_libc_init(1, 0x10000, RT_ADDRESS_LIMIT);
    T_CHECK(hos_sdk_libc_enabled);
    T_EQ_U64(call(hos_sdk_libc_memset, raw + 4095, 0x42, 4098), raw + 4095);
    T_EQ_U64(plat_mark_collect(raw, 0x4000, marked, 3, 1), 3);
    for (unsigned i = 0; i < 3; i++) T_EQ_U64(marked[i], raw + i * 4096);
    T_EQ_U64(LD8(raw + 8192), 0x42);
    Cpu large = {.x = {raw, 0x22, 256 * 1024 + 1}};
    T_CHECK(!hos_sdk_libc_memset(&large));

    const char *why = NULL;
    if (!plat_win_init(&why)) { fprintf(stderr, "%s\n", why); return 1; }
    uint64_t base = plat_win_base(), dst = base + 0x1fff, src = base + 0x8000;
    hos_sdk_libc_init(1, base, plat_win_limit());
    uint64_t span = RT_MEM_BASE + 0x10000, pages[8];
    if (!plat_win_reserve(base, span) || !plat_win_commit(base, span, PLAT_WIN_RW, PLAT_WIN_EAGER) ||
        plat_win_watch(base, span, PLAT_WIN_SRC_MARKS) < 0) return 1;
    memset((void *)RT_HOST(src), 0x55, 8194);
    const Hook writers[] = {hos_sdk_libc_memcpy, hos_sdk_libc_memmove, hos_sdk_libc_memset};
    for (unsigned i = 0; i < 3; i++) {
        T_EQ_U64(call(writers[i], dst, i == 2 ? 0x142 : src, 8194), dst);
        T_EQ_U64(LD8(dst), i == 2 ? 0x42 : 0x55);
        T_EQ_U64(LD8(dst + 8193), LD8(dst));
        T_EQ_U64(plat_win_written(base, span, pages, 8, 0), 4);
        for (unsigned j = 0; j < 4; j++) T_EQ_U64(pages[j], base + (j + 1) * 4096);
        T_EQ_U64(call(writers[i], dst, 0, 0), dst);
    }
    char *s = (char *)RT_HOST(src);
    strcpy(s, "abaca");
    call(hos_sdk_libc_memmove, src + 1, src, 6);
    T_CHECK(!strcmp(s, "aabaca"));
    T_EQ_U64(plat_win_written(base, span, pages, 8, 0), 1);
    T_EQ_U64(call(hos_sdk_libc_strlen, src, 0, 0), 6);
    T_EQ_U64(call(hos_sdk_libc_strnlen, src, 2, 0), 2);
    T_EQ_U64(call(hos_sdk_libc_strchr, src, 'a', 0), src);
    T_EQ_U64(call(hos_sdk_libc_strrchr, src, 'a', 0), src + 5);
    T_EQ_U64(call(hos_sdk_libc_strchr, src, 0, 0), src + 6);
    T_EQ_U64(call(hos_sdk_libc_memchr, src, 'b', 2), 0);
    T_EQ_U64(call(hos_sdk_libc_memchr, src, 'b', 3), src + 2);
    T_EQ_U64(call(hos_sdk_libc_strncmp, src, src + 1, 1), 0);
    T_EQ_U64(call(hos_sdk_libc_memcmp, src, src + 1, 1), 0);
    Cpu c = {.x = {src, src + 1, 2}};
    T_CHECK(!hos_sdk_libc_memcmp(&c) && c.x[0] == src);
    T_CHECK(!hos_sdk_libc_strcmp(&c) && c.x[0] == src);
    T_CHECK(!hos_sdk_libc_strncmp(&c) && c.x[0] == src);
    c = (Cpu){.x = {plat_win_limit() - 1, src, 2}};
    T_CHECK(!hos_sdk_libc_memcpy(&c));
    T_EQ_U64(plat_win_written(base, span, pages, 8, 0), 0);
    return T_DONE();
}
