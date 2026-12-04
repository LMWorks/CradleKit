// SPDX-License-Identifier: GPL-3.0-or-later
// The production CRT handlers with the platform window's software dirty table. A nonzero test RT_MEM_BASE
// places the mapped bytes elsewhere in the same reservation, exposing host pointers passed back as guest addresses.
#if __has_include("layout.h")
#include "layout.h"
#endif
#include "host.h"
#include "platform.h"
#include "t.h"

static uint64_t call(const char *name, uint64_t a, uint64_t b, uint64_t n) {
    Cpu c = {.x = {a, b, n}};
    hos_libc_import(name)(&c);
    return c.x[0];
}

int main(void) {
    const char *why = NULL;
    if (!plat_win_init(&why)) { fprintf(stderr, "%s\n", why); return 1; }
    uint64_t base = plat_win_base(), dst = base + 0x1fff, src = base + 0x8000;
    uint64_t span = RT_MEM_BASE + 0x10000, pages[8];
    if (!plat_win_reserve(base, span) || !plat_win_commit(base, span, PLAT_WIN_RW, PLAT_WIN_EAGER) ||
        plat_win_watch(base, span, PLAT_WIN_SRC_MARKS) < 0) return 1;
    memset((void *)RT_HOST(src), 0x55, 8194);
    const char *writers[] = {"memcpy", "memmove", "memset"};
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
    call("memmove", src + 1, src, 6);
    T_CHECK(!strcmp(s, "aabaca"));
    T_EQ_U64(plat_win_written(base, span, pages, 8, 0), 1);
    T_EQ_U64(call("strlen", src, 0, 0), 6);
    T_EQ_U64(call("strnlen", src, 2, 0), 2);
    T_EQ_U64(call("strchr", src, 'a', 0), src);
    T_EQ_U64(call("strrchr", src, 'a', 0), src + 5);
    T_EQ_U64(call("strchr", src, 0, 0), src + 6);
    T_EQ_U64(call("memchr", src, 'b', 2), 0);
    T_EQ_U64(call("memchr", src, 'b', 3), src + 2);
    T_CHECK((int32_t)call("strcmp", src, src + 1, 0) < 0);
    T_EQ_U64(call("strncmp", src, src + 1, 1), 0);
    T_CHECK((int32_t)call("memcmp", src + 1, src, 2) > 0);
    T_EQ_U64(plat_win_written(base, span, pages, 8, 0), 0);
    T_CHECK(hos_libc_import("strtok") == NULL);
    return T_DONE();
}
