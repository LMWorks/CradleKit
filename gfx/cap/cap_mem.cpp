// SPDX-License-Identifier: GPL-3.0-or-later
// Guest memory as the capture sees it: pages read with the tracked ranges (cap_track.cpp) zeroed, pages restored
// around them, and the window's page states made to match a recorded run.
#include "cap_int.h"

namespace {
struct Mask {
    uint64_t base;
    uint8_t *page;          // read: zero the range
    const uint8_t *src;     // restore: skip the range (src and page unused)
};
void zero_range(void *u, uint64_t lo, uint64_t hi) {
    Mask *m = (Mask *)u;
    memset(m->page + (lo - m->base), 0, hi - lo);
}
}   // namespace

// ---- the guest window's memory (the default)
namespace {
// The usable window [base, limit): the guest memory a capture holds and a replay needs at the same addresses
uint64_t win_base_size(int which) { return which ? plat_win_limit() - plat_win_base() : plat_win_base(); }
int win_state(uint64_t addr, int *prot, uint64_t *end) { return plat_win_state(addr, prot, end); }
int win_read(void *dst, uint64_t addr, size_t n) { return plat_win_read(dst, addr, n); }
uint64_t win_written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int flags) {
    return plat_win_written(addr, n, pages, max, flags);
}
int win_reserve(uint64_t addr, uint64_t n) { return plat_win_reserve(addr, n); }
// One page (a restore) is committed at once, a recorded region as it is touched.
int win_commit(uint64_t addr, uint64_t n, int prot) {
    return plat_win_commit(addr, n, prot, n <= PLAT_WIN_PAGE ? PLAT_WIN_EAGER : PLAT_WIN_ON_TOUCH);
}
int win_protect(uint64_t addr, uint64_t n, int prot) { return plat_win_protect(addr, n, prot); }
void win_mark(uint64_t addr, uint64_t n) { plat_win_mark_range(addr, n); }
CgCapMem win_mem = {0, 0, win_state, win_read, win_written, nullptr, win_reserve, win_commit, win_protect, win_mark};
}   // namespace

const CgCapMem *cap_m = &win_mem;

// The window's base and size are taken here: it may be reserved after win_mem is initialised.
void cap_mem_use(const CgCapMem *m) {
    if (m) {
        cap_m = m;
        return;
    }
    win_mem.base = win_base_size(0), win_mem.size = win_base_size(1);
    cap_m = &win_mem;
}

void cap_mem_mask(const CapTrack *t, uint64_t addr, uint8_t *page) {
    if (!t) return;
    Mask m = {addr, page, nullptr};
    cap_track_ranges(t, addr, PLAT_WIN_PAGE, zero_range, &m);
}

int cap_mem_read_masked(const CapTrack *t, uint64_t addr, uint8_t *dst) {
    if (!cap_m_read(dst, addr, PLAT_WIN_PAGE)) return 0;
    cap_mem_mask(t, addr, dst);
    return 1;
}

// Makes the page at addr writable for a restore: commits it when only reserved; returns the protection to put back
// (-1: none needed), or -2 when the page is outside the memory or free.
int cap_mem_writable(uint64_t addr) {
    if (cap_m->size && addr - cap_m->base >= cap_m->size) return -2;
    int prot = 0;
    int st = cap_m->state(addr, &prot, nullptr);
    if (st == PLAT_WIN_FREE) {
        if (!cap_m->reserve || !cap_m->reserve(addr, PLAT_WIN_PAGE)) return -2;
        st = PLAT_WIN_RESERVED;
    }
    if (st == PLAT_WIN_RESERVED) return cap_m->commit && cap_m->commit(addr, PLAT_WIN_PAGE, PLAT_WIN_RW) ? -1 : -2;
    if ((prot & PLAT_WIN_RW) == PLAT_WIN_RW) return -1;
    if (!cap_m->protect || !cap_m->protect(addr, PLAT_WIN_PAGE, prot | PLAT_WIN_RW)) return -2;
    return prot;
}

namespace {
struct Copy {
    uint64_t base, at;      // page address, next byte to copy
    const uint8_t *src;     // NULL: zeros
    int changed;
};
void copy_upto(Copy *c, uint64_t lo) {
    if (lo > c->at) {
        uint8_t *d = (uint8_t *)(uintptr_t)c->at;
        size_t n = (size_t)(lo - c->at);
        if (c->src) {
            const uint8_t *s = c->src + (c->at - c->base);
            if (memcmp(d, s, n)) memcpy(d, s, n), c->changed = 1;
        } else {
            for (size_t i = 0; i < n; i++)
                if (d[i]) {
                    memset(d, 0, n);
                    c->changed = 1;
                    break;
                }
        }
    }
}
void copy_skip(void *u, uint64_t lo, uint64_t hi) {
    Copy *c = (Copy *)u;
    copy_upto(c, lo);
    if (hi > c->at) c->at = hi;
}
}   // namespace

void cap_mem_restore(const CapTrack *t, uint64_t addr, const uint8_t *src, uint64_t n, int zero) {
    for (uint64_t off = 0; off < n; off += PLAT_WIN_PAGE) {
        uint64_t a = addr + off;
        // A page that is not committed, or reads zero already (read without faulting: an untouched first-touch page
        // stays untouched), needs no zero restore.
        if (zero) {
            uint64_t probe[PLAT_WIN_PAGE / 8];
            if (cap_m_state(a, nullptr, nullptr) != PLAT_WIN_COMMITTED) continue;
            if (cap_m_read(probe, a, PLAT_WIN_PAGE)) {
                uint64_t any = 0;
                for (size_t i = 0; i < PLAT_WIN_PAGE / 8; i++) any |= probe[i];
                if (!any) continue;
            }
        }
        int back = cap_mem_writable(a);
        if (back == -2) continue;
        Copy c = {a, a, zero ? nullptr : src + off, 0};
        if (t) cap_track_ranges(t, a, PLAT_WIN_PAGE, copy_skip, &c);
        copy_upto(&c, a + PLAT_WIN_PAGE);
        if (back >= 0) cap_m->protect(a, PLAT_WIN_PAGE, back);
        if (c.changed) cap_m_mark(a, PLAT_WIN_PAGE);   // the renderer's dirty source sees a CPU write
    }
}

int cap_mem_region(uint64_t addr, uint64_t len, uint32_t state, uint32_t prot) {
    // Pages are only ever added: a replay never takes memory away (its renderer may hold some of the window), and a
    // decommit the game made is followed by zero pages when it commits again.
    int ok = 1;
    for (uint64_t a = addr, end; a < addr + len; a = end) {
        int cur_prot = 0;
        int st = cap_m_state(a, &cur_prot, &end);
        if (end > addr + len || end <= a) end = addr + len;
        if (state == PLAT_WIN_FREE) continue;
        if (st == PLAT_WIN_FREE && (!cap_m->reserve || !cap_m->reserve(a, end - a))) {
            ok = 0;
            continue;
        }
        if (state == PLAT_WIN_COMMITTED) {
            if (st != PLAT_WIN_COMMITTED) ok &= cap_m->commit && cap_m->commit(a, end - a, (int)prot);
            else if ((uint32_t)cur_prot != prot) ok &= cap_m->protect && cap_m->protect(a, end - a, (int)prot);
        }
    }
    return ok;
}
