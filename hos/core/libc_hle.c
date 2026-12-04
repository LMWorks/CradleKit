// SPDX-License-Identifier: GPL-3.0-or-later
// Leaf implementations for imports bound to the SDK by the loader.
#if __has_include("layout.h")
#include "layout.h"
#endif
#include "host.h"
#include "cradlehos/hos.h"
#include "platform.h"

static void *ptr(uint64_t a) { return (void *)RT_HOST(a); }

static uint64_t guest_ptr(const void *p) {
    return p ? (uint64_t)(uintptr_t)p - RT_MEM_BASE : 0;
}

// HOS uses OS write watch. Window users also have a software range mark.
void hos_mark_guest_write(uint64_t dst, uint64_t n) {
    plat_win_mark_range(dst, n);
#ifdef PLAT_HAS_SOFT_WATCH
    // The zero-based HOS bitmap is indexed by guest address, including in a rebased arena.
    plat_mark_host_write((const void *)(uintptr_t)dst, n);
#endif
}

static void h_copy(Cpu *c) {
    uint64_t dst = c->x[0], n = c->x[2];
    if (!n) return;
    memmove(ptr(dst), ptr(c->x[1]), n);
    hos_mark_guest_write(dst, n);
}

static void h_memset(Cpu *c) {
    uint64_t dst = c->x[0], n = c->x[2];
    if (!n) return;
    memset(ptr(dst), (unsigned char)c->x[1], n);
    hos_mark_guest_write(dst, n);
}

static void h_memcmp(Cpu *c) {
    c->x[0] = c->x[2] ? (uint32_t)memcmp(ptr(c->x[0]), ptr(c->x[1]), c->x[2]) : 0;
}

static void h_memchr(Cpu *c) {
    c->x[0] = c->x[2] ? guest_ptr(memchr(ptr(c->x[0]), (unsigned char)c->x[1], c->x[2])) : 0;
}

static void h_strlen(Cpu *c) { c->x[0] = strlen(ptr(c->x[0])); }
static void h_strnlen(Cpu *c) { c->x[0] = c->x[1] ? strnlen(ptr(c->x[0]), c->x[1]) : 0; }
static void h_strcmp(Cpu *c) { c->x[0] = (uint32_t)strcmp(ptr(c->x[0]), ptr(c->x[1])); }
static void h_strncmp(Cpu *c) {
    c->x[0] = c->x[2] ? (uint32_t)strncmp(ptr(c->x[0]), ptr(c->x[1]), c->x[2]) : 0;
}
static void h_strchr(Cpu *c) { c->x[0] = guest_ptr(strchr(ptr(c->x[0]), (unsigned char)c->x[1])); }
static void h_strrchr(Cpu *c) { c->x[0] = guest_ptr(strrchr(ptr(c->x[0]), (unsigned char)c->x[1])); }

GuestFn hos_libc_import(const char *name) {
    static const struct { const char *name; GuestFn fn; } entries[] = {
        {"memcpy", h_copy}, {"memmove", h_copy}, {"memset", h_memset}, {"memcmp", h_memcmp},
        {"memchr", h_memchr}, {"strlen", h_strlen}, {"strnlen", h_strnlen}, {"strcmp", h_strcmp},
        {"strncmp", h_strncmp}, {"strchr", h_strchr}, {"strrchr", h_strrchr},
    };
    for (size_t i = 0; i < sizeof entries / sizeof *entries; i++)
        if (!strcmp(name, entries[i].name)) return entries[i].fn;
    return NULL;
}
