// SPDX-License-Identifier: GPL-3.0-or-later
// Host fast paths at the original lifted SDK entries.
#if __has_include("layout.h")
#include "layout.h"
#endif
#include "host.h"
#include "cradlehos/hos.h"
#include "platform.h"
#include "sdk_libc.h"

int hos_sdk_libc_enabled;
static uint64_t guest_base, guest_limit;

void hos_sdk_libc_init(int enabled, uint64_t base, uint64_t limit) {
    guest_base = base;
    guest_limit = limit;
    hos_sdk_libc_enabled = enabled && guest_limit > guest_base;
}

static int in_guest(uint64_t a, uint64_t n) {
    return a >= guest_base && a < guest_limit && n <= guest_limit - a;
}

static void *ptr(uint64_t a) { return (void *)RT_HOST(a); }

static uint64_t guest_ptr(const void *p) {
    return p ? (uint64_t)(uintptr_t)p - RT_MEM_BASE : 0;
}

// The platform window and the zero-based HOS address space have separate watch setup.
void hos_mark_guest_write(uint64_t dst, uint64_t n) {
    plat_win_mark_range(dst, n);
#if defined(PLAT_HAS_SOFT_WATCH) && !defined(__PROSPERO__)
    // The zero-based HOS bitmap is indexed by guest address, including in a rebased arena.
    plat_mark_host_write((const void *)(uintptr_t)dst, n);
#endif
}

RT_SDK_LIBC(memmove) {
    uint64_t dst = c->x[0], src = c->x[1], n = c->x[2];
    if (!n) return 1;
    // Leave long writes to the lifted loop, which publishes marks and polls as it goes.
    if (n > 256 * 1024 || !in_guest(dst, n) || !in_guest(src, n)) return 0;
    int token = plat_mirror_prewrite((const void *)(uintptr_t)dst, n);
    memmove(ptr(dst), ptr(src), n);
    if (token || __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE))
        plat_mirror_native_end(token, (const void *)(uintptr_t)dst, n);
    else hos_mark_guest_write(dst, n);
    return 1;
}

RT_SDK_LIBC(memcpy) { return hos_sdk_libc_memmove(c); }

RT_SDK_LIBC(memset) {
    uint64_t dst = c->x[0], n = c->x[2];
    if (!n) return 1;
    if (n > 256 * 1024 || !in_guest(dst, n)) return 0;
    int token = plat_mirror_prewrite((const void *)(uintptr_t)dst, n);
    memset(ptr(dst), (unsigned char)c->x[1], n);
    if (token || __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE))
        plat_mirror_native_end(token, (const void *)(uintptr_t)dst, n);
    else hos_mark_guest_write(dst, n);
    return 1;
}

// Host and SDK comparison routines may use different magnitudes for unequal inputs.
RT_SDK_LIBC(memcmp) {
    uint64_t a = c->x[0], b = c->x[1], n = c->x[2];
    if (n && (!in_guest(a, n) || !in_guest(b, n) || memcmp(ptr(a), ptr(b), n))) return 0;
    c->x[0] = 0;
    return 1;
}

RT_SDK_LIBC(memchr) {
    uint64_t a = c->x[0], n = c->x[2];
    if (n && !in_guest(a, n)) return 0;
    c->x[0] = n ? guest_ptr(memchr(ptr(a), (unsigned char)c->x[1], n)) : 0;
    return 1;
}

RT_SDK_LIBC(strlen) {
    uint64_t a = c->x[0];
    if (!in_guest(a, 1)) return 0;
    c->x[0] = strlen(ptr(a));
    return 1;
}

RT_SDK_LIBC(strnlen) {
    uint64_t a = c->x[0], n = c->x[1];
    if (n && !in_guest(a, n)) return 0;
    c->x[0] = n ? strnlen(ptr(a), n) : 0;
    return 1;
}

RT_SDK_LIBC(strcmp) {
    uint64_t a = c->x[0], b = c->x[1];
    if (!in_guest(a, 1) || !in_guest(b, 1) || strcmp(ptr(a), ptr(b))) return 0;
    c->x[0] = 0;
    return 1;
}

RT_SDK_LIBC(strncmp) {
    uint64_t a = c->x[0], b = c->x[1], n = c->x[2];
    if (n && (!in_guest(a, n) || !in_guest(b, n) || strncmp(ptr(a), ptr(b), n))) return 0;
    c->x[0] = 0;
    return 1;
}

RT_SDK_LIBC(strchr) {
    uint64_t a = c->x[0];
    if (!in_guest(a, 1)) return 0;
    c->x[0] = guest_ptr(strchr(ptr(a), (unsigned char)c->x[1]));
    return 1;
}

RT_SDK_LIBC(strrchr) {
    uint64_t a = c->x[0];
    if (!in_guest(a, 1)) return 0;
    c->x[0] = guest_ptr(strrchr(ptr(a), (unsigned char)c->x[1]));
    return 1;
}
