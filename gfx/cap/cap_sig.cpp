// SPDX-License-Identifier: GPL-3.0-or-later
// The proc signature table: the generated rows (cap_procs.inc, gfx/tools/gen_cap_procs.py) with each argument's
// register resolved, and the procs met at run time that the table lacks (recorded raw, flagged unknown).
#include <stdlib.h>

#include "cap_int.h"

#include "cap_procs.inc"

namespace {

constexpr uint32_t NSTATIC = sizeof cap_procs / sizeof cap_procs[0];
constexpr uint32_t MAX_DYN = 512;

CapSig sigs[NSTATIC];
int sigs_ready;
PlatMutex sig_lock = PLAT_MUTEX_INIT;

struct Dyn {
    CapProc p;
    CapSig s;
    char name[96];
};
Dyn dyn[MAX_DYN];
uint32_t ndyn;   // read without the lock: published with a release store after the row is written

void resolve(CapSig *s, const CapProc *p) {
    memset(s, 0, sizeof *s);
    s->p = p;
    s->args = &cap_args[p->first];
    if (p->flags & CG_CAP_F_RAW) {
        s->nx = 8, s->nv = 8;
        return;
    }
    uint8_t x = 0, v = 0;
    for (uint32_t i = 0; i < p->nargs && i < CAP_MAX_ARGS; i++) {
        uint8_t k = s->args[i].kind;
        if (k == CG_CAP_A_F32 || k == CG_CAP_A_F64) s->isv[i] = 1, s->reg[i] = v < 8 ? v++ : 7;
        else s->reg[i] = x < 8 ? x++ : 7;   // a ninth integer argument would be on the stack: none in NVN
    }
    s->nx = x, s->nv = v;
    if (p->nargs && s->args[0].kind == CG_CAP_A_OBJ) s->obj0 = s->args[0].type;
}

void ready() {
    if (__atomic_load_n(&sigs_ready, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&sig_lock);
    if (!sigs_ready) {
        for (uint32_t i = 0; i < NSTATIC; i++) resolve(&sigs[i], &cap_procs[i]);
        __atomic_store_n(&sigs_ready, 1, __ATOMIC_RELEASE);
    }
    plat_mutex_unlock(&sig_lock);
}

}   // namespace

uint32_t cap_sig_count(void) { return NSTATIC + __atomic_load_n(&ndyn, __ATOMIC_ACQUIRE); }

const CapSig *cap_sig(uint32_t id) {
    ready();
    if (id < NSTATIC) return &sigs[id];
    id -= NSTATIC;
    return id < __atomic_load_n(&ndyn, __ATOMIC_ACQUIRE) ? &dyn[id].s : nullptr;
}

uint32_t cap_sig_find(const char *name) {
    if (!name) return UINT32_MAX;
    uint32_t lo = 0, hi = NSTATIC;
    while (lo < hi) {   // the generated rows are sorted by name
        uint32_t mid = (lo + hi) / 2;
        int c = strcmp(cap_procs[mid].name, name);
        if (!c) return mid;
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    uint32_t n = __atomic_load_n(&ndyn, __ATOMIC_ACQUIRE);
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(dyn[i].name, name)) return NSTATIC + i;
    return UINT32_MAX;
}

uint32_t cap_sig_add_unknown(const char *name) {
    ready();
    plat_mutex_lock(&sig_lock);
    uint32_t id = cap_sig_find(name);
    if (id == UINT32_MAX && ndyn < MAX_DYN) {
        Dyn *d = &dyn[ndyn];
        snprintf(d->name, sizeof d->name, "%s", name);
        d->p = CapProc{d->name, 0, CG_CAP_C_OTHER, (uint16_t)(CG_CAP_F_RAW | CG_CAP_F_UNKNOWN),
                       {CG_CAP_A_VAL, 0, -1, 1, 0}, 0, 0, {CG_CAP_O_NONE, -1, -1, -1}};
        resolve(&d->s, &d->p);
        id = NSTATIC + ndyn;
        __atomic_store_n(&ndyn, ndyn + 1, __ATOMIC_RELEASE);
    }
    plat_mutex_unlock(&sig_lock);
    return id;
}

uint32_t cap_obj_type_count(void) { return sizeof cap_obj_types / sizeof cap_obj_types[0]; }
const CapObjType *cap_obj_type(uint32_t i) { return i < cap_obj_type_count() ? &cap_obj_types[i] : nullptr; }
uint32_t cap_obj_type_find(const char *name) {
    for (uint32_t i = 1; i < cap_obj_type_count(); i++)
        if (!strcmp(cap_obj_types[i].name, name)) return i;
    return 0;
}

uint64_t cap_arg_bytes(const CapSig *s, int i, const CgCapRegs *r) {
    const CapArg *a = &s->args[i];
    if (a->kind == CG_CAP_A_STR) {
        // A string in guest memory: up to its NUL, at most 4 KiB.
        uint64_t p = cap_arg_value(s, i, r);
        char buf[256];
        for (uint64_t n = 0; n < 4096; n += sizeof buf) {
            if (!cap_m_read(buf, p + n, sizeof buf)) {
                for (uint64_t k = 0; k < sizeof buf; k++) {   // the tail of a page: byte by byte
                    char ch;
                    if (!cap_m_read(&ch, p + n + k, 1)) return 0;
                    if (!ch) return n + k + 1;
                }
                continue;
            }
            const void *z = memchr(buf, 0, sizeof buf);
            if (z) return n + (uint64_t)((const char *)z - buf) + 1;
        }
        return 4096;
    }
    if (a->kind == CG_CAP_A_OBJARR) {
        uint64_t n = a->count >= 0 && a->count < (int)s->p->nargs ? cap_arg_value(s, a->count, r) : 1;
        return n > 4096 ? 0 : n * 8;
    }
    if (a->kind != CG_CAP_A_IN && a->kind != CG_CAP_A_OUT && a->kind != CG_CAP_A_DEFER) return 0;
    uint64_t n = 1;
    if (a->count >= 0 && a->count < (int)s->p->nargs) {
        n = cap_arg_value(s, a->count, r);
        if ((int64_t)n <= 0) return 0;
    }
    uint64_t bytes = n * a->mult * a->size;
    return bytes > (64u << 20) ? 0 : bytes;   // a count that large is garbage: not read
}

uint64_t cap_shader_control_size(uint64_t p) {
    uint32_t h[16];
    if (!p || !cap_m_read(h, p, sizeof h)) return 0;
    uint64_t n = 0x880;   // NVN 1: the control section's fixed layout ends there, or at its own length when shorter
    if (h[0] == 0x98761234u && h[1] != 0xC9u && h[8] >= 0x760 && h[8] < 0x880) n = h[8];   // (+0x20: SDK 10's 0x850)
    if (h[0] == 0x98761234u && h[1] == 0xC9u) {   // NVN 2: magic, version 0xC9, the size at +0x30 (0: 0xd8)
        n = h[12] ? h[12] : 0xd8;
        if (n < 0x40) n = 0x40;
        if (n > 0x10000) n = 0x10000;
    }
    if (!cap_m_read(h, p + n - 4, 4)) n = PLAT_WIN_PAGE - (p & (PLAT_WIN_PAGE - 1));   // the rest of its page at least
    return n;
}

uint64_t cap_shader_code_size(const uint8_t *ctl, uint64_t n) {
    uint32_t h[2], end = 0;
    if (n < 8) return 0;
    memcpy(h, ctl, 8);
    if (h[0] != 0x98761234u) return 0;
    uint64_t at = h[1] == 0xC9u ? 0x44 : 0x704;
    if (at + 4 > n) return 0;
    memcpy(&end, ctl + at, 4);
    return end <= (1u << 20) ? end : 0;
}

const char *cap_kind_name(uint8_t k) {
    static const char *const n[] = {"void", "val", "bool", "f32", "f64", "obj", "objarr", "in", "out", "str", "ptr",
                                    "gpuaddr", "handle", "callback", "defer"};
    return k < sizeof n / sizeof n[0] ? n[k] : "?";
}

uint64_t cap_now_ns(void) { return plat_now_ns(); }

int cap_obj_state_type(uint32_t type) {
    static int8_t memo[256];
    if (type >= 256) return 0;
    if (!memo[type]) {
        const CapObjType *t = cap_obj_type(type);
        size_t n = t && t->name ? strlen(t->name) : 0;
        // (a texture view is one too: a plain struct the game sets with SetDefaults and copies, never initialized)
        int yes = t && t->size && ((n > 7 && !strcmp(t->name + n - 7, "Builder")) || (n > 5 && !strcmp(t->name + n - 5, "State")) ||
                                   !strcmp(t->name, "NVNtextureView"));
        memo[type] = yes ? 1 : -1;
    }
    return memo[type] > 0;
}
