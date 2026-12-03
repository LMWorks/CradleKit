// SPDX-License-Identifier: GPL-3.0-or-later
// The capture's parts on their own: the LZ4 block codec (round trips, damaged input refused within bounds), CRC-32,
// the page hash, the PNG writer (decoded again by a small inflate here), the image comparison, the signature table,
// the object tracker and the journal's bounds over long runs.
#include <string>
#include <vector>

#include <algorithm>

#include "cap/cap_journal.h"
#include "t_cap_mock.h"

namespace {

// ---- a fixed-Huffman inflate: enough to read back what cap_png.cpp writes
struct InBits {
    const uint8_t *p;
    size_t n, pos = 0;
    int bit() {
        if (pos / 8 >= n) return -1;
        int b = p[pos / 8] >> (pos % 8) & 1;
        pos++;
        return b;
    }
    uint32_t bits(int k) {
        uint32_t v = 0;
        for (int i = 0; i < k; i++) v |= (uint32_t)bit() << i;
        return v;
    }
    uint32_t huff(int k) {
        uint32_t v = 0;
        for (int i = 0; i < k; i++) v = v << 1 | (uint32_t)bit();
        return v;
    }
};

int inflate_fixed(const uint8_t *z, size_t n, std::vector<uint8_t> &out) {
    static const uint16_t LB[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
                                    115, 131, 163, 195, 227, 258};
    static const uint8_t LE[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const uint16_t DB[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
                                    1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const uint8_t DE[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
                                   12, 13, 13};
    if (n < 6 || z[0] != 0x78) return 0;
    InBits b{z + 2, n - 6};
    if (b.bits(1) != 1 || b.bits(2) != 1) return 0;   // one final fixed block
    for (;;) {
        uint32_t c = b.huff(7), sym;
        if (c <= 0x17) sym = 256 + c;
        else {
            c = c << 1 | (uint32_t)b.bit();
            if (c >= 0x30 && c <= 0xbf) sym = c - 0x30;
            else if (c >= 0xc0 && c <= 0xc7) sym = 280 + c - 0xc0;
            else sym = 144 + ((c << 1 | (uint32_t)b.bit()) - 0x190);
        }
        if (sym < 256) out.push_back((uint8_t)sym);
        else if (sym == 256) break;
        else {
            uint32_t li = sym - 257;
            if (li >= 29) return 0;
            uint32_t len = LB[li] + b.bits(LE[li]), d = b.huff(5);
            if (d >= 30) return 0;
            uint32_t dist = DB[d] + b.bits(DE[d]);
            if (dist > out.size()) return 0;
            for (uint32_t k = 0; k < len; k++) out.push_back(out[out.size() - dist]);
        }
        if (b.pos / 8 > b.n) return 0;
    }
    uint32_t s1 = 1, s2 = 0;
    for (uint8_t v : out) s1 = (s1 + v) % 65521, s2 = (s2 + s1) % 65521;
    const uint8_t *ad = z + n - 4;
    return ((uint32_t)ad[0] << 24 | (uint32_t)ad[1] << 16 | (uint32_t)ad[2] << 8 | ad[3]) == (s2 << 16 | s1);
}

uint32_t be(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

void test_codec() {
    uint64_t seed = 88172645463325252ull;
    auto rnd = [&]() { return seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; };
    std::vector<size_t> sizes = {0, 1, 5, 12, 13, 17, 100, 4096, 65536, 300000};
    for (size_t n : sizes)
        for (int kind = 0; kind < 3; kind++) {
            std::vector<uint8_t> src(n);
            for (size_t i = 0; i < n; i++)
                src[i] = kind == 0 ? 0 : kind == 1 ? (uint8_t)rnd() : (uint8_t)("abcabcabd"[i % 9] + (i / 1000));
            std::vector<uint8_t> z(cap_lz_bound(n)), back(n);
            size_t zn = cap_lz_compress(src.data(), n, z.data(), z.size());
            T_CHECK(zn > 0);
            T_EQ_U64(cap_lz_decompress(z.data(), zn, back.data(), n), n);
            T_CHECK(back == src);
            if (kind == 0 && n >= 4096) T_CHECK(zn < n / 50);
            // Damaged input: refused or decoded within the bounds, never past them.
            for (int k = 0; k < 20 && zn; k++) {
                std::vector<uint8_t> d(z.begin(), z.begin() + (long)zn);
                d[rnd() % zn] ^= (uint8_t)(1u << (rnd() % 8));
                std::vector<uint8_t> o(n + 64, 0xee);
                int64_t got = cap_lz_decompress(d.data(), d.size(), o.data(), n);
                T_CHECK(got >= -1 && got <= (int64_t)n);
                for (size_t i = n; i < o.size(); i++) T_CHECK(o[i] == 0xee);
            }
            // The strong codec: the same bytes back; damaged input refused or kept within the bounds.
            std::vector<uint8_t> h;
            cap_lzh_compress(src.data(), n, &h);
            std::vector<uint8_t> hb(n + 1);
            T_EQ_U64(cap_lzh_decompress(h.data(), h.size(), hb.data(), n), n);
            T_CHECK(std::equal(src.begin(), src.end(), hb.begin()));
            if (kind == 2 && n >= 65536) T_CHECK(h.size() < cap_lz_compress(src.data(), n, z.data(), z.size()));
            for (int k = 0; k < 20 && !h.empty(); k++) {
                std::vector<uint8_t> d = h;
                d[rnd() % d.size()] ^= (uint8_t)(1u << (rnd() % 8));
                std::vector<uint8_t> o(n + 64, 0xee);
                int64_t got = cap_lzh_decompress(d.data(), d.size(), o.data(), n);
                T_CHECK(got >= -1 && got <= (int64_t)n);
                for (size_t i = n; i < o.size(); i++) T_CHECK(o[i] == 0xee);
            }
        }
    T_EQ_U64(cap_crc32(0, "123456789", 9), 0xcbf43926u);
    uint8_t page[4096] = {0};
    T_CHECK(cap_hash_eq(cap_hash_page(page), cap_zero_hash));
    CapHash h0 = cap_hash_page(page);
    page[4095] = 1;
    CapHash h1 = cap_hash_page(page);
    page[4095] = 0, page[0] = 0x80;
    CapHash h2 = cap_hash_page(page);
    T_CHECK(!cap_hash_eq(h0, h1) && !cap_hash_eq(h1, h2) && !cap_hash_eq(h0, h2));
}

void test_png() {
    const uint32_t W = 37, H = 23;
    std::vector<uint8_t> px(W * H * 4);
    for (uint32_t i = 0; i < W * H; i++)
        px[i * 4] = (uint8_t)(i * 3), px[i * 4 + 1] = (uint8_t)(i / W * 11), px[i * 4 + 2] = (uint8_t)(i % 7 * 40),
        px[i * 4 + 3] = 255;
    for (int fmt = CG_CAP_IMG_RGBA8; fmt <= CG_CAP_IMG_BGRA8; fmt++) {
        CgCapImage img = {W, H, W * 4, (uint32_t)fmt, px.data()};
        uint8_t *png = nullptr;
        size_t n = 0;
        T_CHECK(cap_png_encode(&img, &png, &n));
        if (!png) continue;
        T_CHECK(n > 57 && !memcmp(png, "\x89PNG\r\n\x1a\n", 8));
        T_EQ_U64(be(png + 16), W);
        T_EQ_U64(be(png + 20), H);
        size_t at = 8;
        std::vector<uint8_t> raw;
        while (at + 12 <= n) {   // every chunk's CRC, and the image data inflated
            uint32_t len = be(png + at);
            T_EQ_U64(cap_crc32(0, png + at + 4, len + 4), be(png + at + 8 + len));
            if (!memcmp(png + at + 4, "IDAT", 4)) T_CHECK(inflate_fixed(png + at + 8, len, raw));
            at += 12 + len;
        }
        T_EQ_U64(raw.size(), (W * 3 + 1) * H);
        int same = raw.size() == (W * 3 + 1) * H;
        for (uint32_t y = 0; same && y < H; y++) {
            T_EQ_U64(raw[y * (W * 3 + 1)], 1);   // Sub
            uint8_t prev[3] = {0, 0, 0};
            for (uint32_t x = 0; x < W; x++)
                for (int c = 0; c < 3; c++) {
                    uint8_t v = (uint8_t)(raw[y * (W * 3 + 1) + 1 + x * 3 + c] + prev[c]);
                    prev[c] = v;
                    int src = fmt == CG_CAP_IMG_BGRA8 ? 2 - c : c;
                    if (v != px[(y * W + x) * 4 + src]) same = 0;
                }
        }
        T_CHECK(same);
        free(png);
    }
    // Comparison: the same image, one pixel off by 3 and one by 200, against a threshold of 2.
    std::vector<uint8_t> q = px;
    q[5 * 4 + 1] += 3, q[7 * 4 + 2] += 200;   // pixel 7: blue 0 before
    CgCapImage a = {W, H, W * 4, CG_CAP_IMG_RGBA8, px.data()}, b = {W, H, W * 4, CG_CAP_IMG_RGBA8, q.data()};
    CgCapDiff d;
    T_CHECK(cg_cap_image_diff(&a, &a, 2, &d));
    T_EQ_U64(d.over, 0);
    T_CHECK(cg_cap_image_diff(&a, &b, 2, &d));
    T_EQ_U64(d.over, 2);
    T_EQ_U64(d.max, 200);
    CgCapImage c = {W - 1, H, W * 4, CG_CAP_IMG_RGBA8, q.data()};
    T_CHECK(!cg_cap_image_diff(&a, &c, 2, &d));
}

void test_table() {
    T_CHECK(cap_sig_count() > 700);
    uint32_t id = cap_sig_find("nvnQueueSubmitCommands");
    T_CHECK(id != UINT32_MAX);
    const CapSig *s = cap_sig(id);
    T_CHECK(s && s->p->cls == CG_CAP_C_QUEUE && (s->p->flags & CG_CAP_F_SYNC));
    T_CHECK(s && s->args[2].kind == CG_CAP_A_IN && s->args[2].type == CG_CAP_E_HCMD && s->args[2].size == 8);
    s = cap_sig(cap_sig_find("nvnCommandBufferSetLineWidth"));
    T_CHECK(s && s->isv[1] && s->reg[1] == 0 && s->nx == 1 && s->nv == 1);
    s = cap_sig(cap_sig_find("nvnCommandBufferSetPolygonOffsetClamp"));   // three floats: v0-v2
    T_CHECK(s && s->nv == 3 && s->reg[3] == 2);
    T_EQ_U64(cap_sig_find("nvnNoSuchProc"), UINT32_MAX);
    uint32_t u = cap_sig_add_unknown("nvnNoSuchProc");
    T_CHECK(u != UINT32_MAX && cap_sig_find("nvnNoSuchProc") == u);
    T_CHECK(cap_sig(u)->p->flags & CG_CAP_F_UNKNOWN);
    T_CHECK(cap_sig(u)->nx == 8 && cap_sig(u)->nv == 8);
    // Every row of the table is consistent: arguments resolved within the registers, counts within the arguments.
    int bad = 0;
    for (uint32_t i = 0; i < cap_sig_count(); i++) {
        const CapSig *t = cap_sig(i);
        if (!t || t->nx > 8 || t->nv > 8) bad++;
        for (int k = 0; t && k < t->p->nargs; k++)
            if (t->args[k].count >= t->p->nargs) bad++;
    }
    T_EQ_U64(bad, 0);
}

void test_track() {
    uint64_t base = plat_win_base() + 0x200000000ull;
    CapTrack *t = cap_track_new();
    uint32_t tex = cap_obj_type_find("NVNtexture");
    T_CHECK(tex != 0);
    uint32_t init = cap_sig_find("nvnTextureInitialize"), fini = cap_sig_find("nvnTextureFinalize");
    uint32_t bdef = cap_sig_find("nvnTextureBuilderSetDefaults");
    CgCapRegs r;
    memset(&r, 0, sizeof r);
    r.x[0] = base + 0x1000;   // the builder, set to its defaults
    cap_track_call(t, cap_sig(bdef), &r, nullptr, 0);
    r.x[0] = base + 0x100, r.x[1] = base + 0x1000;   // texture, builder
    cap_track_call(t, cap_sig(init), &r, nullptr, 0);
    T_CHECK(cap_track_any(t, base + 0x100, 1));
    T_CHECK(cap_track_any(t, base + 0x1000, 1));      // the builder too
    T_CHECK(!cap_track_any(t, base + 0x100 + cap_track_size(t, tex), 0x10));
    // An input array over the builder's bytes: its storage holds data now.
    uint32_t vp = cap_sig_find("nvnCommandBufferSetViewports");
    float f[8] = {0};
    CapInput in = {3, 32, base + 0x1000, (const uint8_t *)f};
    CgCapRegs v;
    memset(&v, 0, sizeof v);
    v.x[0] = base + 0x3000, v.x[1] = 0, v.x[2] = 2, v.x[3] = base + 0x1000;
    cap_track_call(t, cap_sig(vp), &v, &in, 1);
    T_CHECK(!cap_track_any(t, base + 0x1000, 1));
    T_CHECK(cap_track_any(t, base + 0x3000, 1));      // the command buffer named in that call
    // A texture the game copied by value (Unity's surfaces hold copies of the window's textures), named only inside
    // SetRenderTargets' array: never named by a call acting on it, so not live; its bytes stay in the capture. The
    // initialized one beside it in the same array stays live.
    uint32_t srt = cap_sig_find("nvnCommandBufferSetRenderTargets");
    uint64_t colors[2] = {base + 0x5000, base + 0x100};
    CapInput cin = {2, 16, base + 0x6000, (const uint8_t *)colors};
    CgCapRegs rt;
    memset(&rt, 0, sizeof rt);
    rt.x[0] = base + 0x3000, rt.x[1] = 2, rt.x[2] = base + 0x6000;
    cap_track_call(t, cap_sig(srt), &rt, &cin, 1);
    T_CHECK(!cap_track_any(t, base + 0x5000, 1));
    T_CHECK(cap_track_any(t, base + 0x100, 1));
    cap_track_call(t, cap_sig(fini), &r, nullptr, 0);
    T_CHECK(!cap_track_any(t, base + 0x100, 1));
    // Owned control memory.
    uint32_t ctl = cap_sig_find("nvnCommandBufferAddControlMemory");
    CgCapRegs c;
    memset(&c, 0, sizeof c);
    c.x[0] = base + 0x3000, c.x[1] = base + 0x10000, c.x[2] = 0x2000;
    cap_track_call(t, cap_sig(ctl), &c, nullptr, 0);
    T_CHECK(cap_track_any(t, base + 0x11fff, 1) && !cap_track_any(t, base + 0x12000, 1));
    cap_track_free(t);
}

uint64_t entries_of(CapJournal *j, uint32_t sig) {
    struct C {
        uint32_t sig;
        uint64_t n;
    } c = {sig, 0};
    cap_journal_each(j, [](void *u, const CapJEntry *e) {
        C *k = (C *)u;
        k->n += e->sig == k->sig;
    }, &c);
    return c.n;
}

void test_journal() {
    uint64_t base = plat_win_base() + 0x300000000ull;
    CapJournal *j = cap_journal_new(1, 4);
    uint32_t bdef = cap_sig_find("nvnTextureBuilderSetDefaults"), bsize = cap_sig_find("nvnTextureBuilderSetSize2D"),
             tinit = cap_sig_find("nvnTextureInitialize"), tfini = cap_sig_find("nvnTextureFinalize"),
             begin = cap_sig_find("nvnCommandBufferBeginRecording"), end = cap_sig_find("nvnCommandBufferEndRecording"),
             draw = cap_sig_find("nvnCommandBufferDrawArrays"), cinit = cap_sig_find("nvnCommandBufferInitialize");
    uint64_t seq = 0;
    auto call = [&](uint32_t sig, uint64_t x0, uint64_t x1 = 0, uint64_t x2 = 0, uint64_t ret = 0) {
        CgCapRegs r;
        memset(&r, 0, sizeof r);
        r.x[0] = x0, r.x[1] = x1, r.x[2] = x2;
        CapJEntry *e = cap_journal_call(j, sig, &r, nullptr, 0, ++seq, 1, 0, 0);
        cap_journal_ret(j, e, sig, &r, ret);
    };
    // Streaming textures: 2000 made, each finalized 10 later. One builder, set up again for each.
    const uint64_t B = base, T = base + 0x10000;
    for (uint64_t i = 0; i < 2000; i++) {
        call(bdef, B);
        call(bsize, B, 64 + i, 64);
        call(tinit, T + i * 0x100, B, 0, 1);
        if (i >= 10) call(tfini, T + (i - 10) * 0x100);
    }
    T_EQ_U64(entries_of(j, tinit), 10);    // the textures alive
    T_CHECK(entries_of(j, bsize) <= 11);   // and the builder states they were made from
    // Recordings: a static one made once and submitted every frame, and one recorded every frame.
    const uint64_t C1 = base + 0x200000, C2 = base + 0x200200;
    call(cinit, C1), call(cinit, C2);
    call(begin, C2), call(draw, C2, 4, 0, 3), call(end, C2, 0, 0, 0x7000);
    for (uint64_t f = 0; f < 300; f++) {
        call(begin, C1);
        for (int k = 0; k < 5; k++) call(draw, C1, 4, (uint64_t)k, 3);
        call(end, C1, 0, 0, 0x8000 + f);
        uint64_t hs[2] = {0x8000 + f, 0x7000};
        cap_journal_used(j, hs, 2);
        cap_journal_frame(j);
    }
    uint64_t draws = entries_of(j, draw);
    T_CHECK(draws >= 1 + 5 && draws <= 1 + 5 * 6);   // the static one and the last few frames' recordings
    T_CHECK(entries_of(j, begin) >= 2);
    T_CHECK(cap_journal_live(j) < 200);
    printf("journal: %llu calls made, %llu kept (textures 10, draws %llu)\n", (unsigned long long)cap_journal_total(j),
           (unsigned long long)cap_journal_live(j), (unsigned long long)draws);
    // A state object set again for every draw without SetDefaults: one entry per distinct call is kept, and the kept
    // calls, run in their order, leave every field as all the calls did.
    uint32_t mask = cap_sig_find("nvnChannelMaskStateSetChannelMask"), mdef = cap_sig_find("nvnChannelMaskStateSetDefaults");
    const uint64_t S = base + 0x400000;
    call(mdef, S);
    uint64_t live_before = cap_journal_live(j), want[8][4] = {{0}};
    for (uint64_t i = 0; i < 100000; i++) {
        uint64_t idx = (i * 7) % 8, v = (i / 3) % 3;   // 8 targets, values cycling through 3 patterns
        CgCapRegs r;
        memset(&r, 0, sizeof r);
        r.x[0] = S, r.x[1] = idx, r.x[2] = v & 1, r.x[3] = v >> 1, r.x[4] = 1, r.x[5] = (i & 7) == 0;
        for (int k = 6; k < 8; k++) r.x[k] = i * 0x9e37;   // registers the proc does not take: no part of the call
        CapJEntry *e = cap_journal_call(j, mask, &r, nullptr, 0, ++seq, 1, 0, 0);
        cap_journal_ret(j, e, mask, &r, 0);
        for (int k = 0; k < 4; k++) want[idx][k] = r.x[2 + k];
    }
    T_EQ_U64(entries_of(j, mask), 8 * 3);   // per target its 3 value patterns (the last component follows the target)
    struct Fold {
        uint32_t sig;
        uint64_t got[8][4];
    } fold = {mask, {{0}}};
    cap_journal_each(j, [](void *u, const CapJEntry *e) {
        Fold *f = (Fold *)u;
        if (e->sig == f->sig)
            for (int k = 0; k < 4; k++) f->got[e->regs.x[1]][k] = e->regs.x[2 + k];
    }, &fold);
    T_CHECK(!memcmp(fold.got, want, sizeof want));
    printf("journal: a state object set 100000 times keeps %llu entries\n",
           (unsigned long long)(cap_journal_live(j) - live_before));
    cap_journal_free(j);
}

// A journal with a call helper taking up to six x registers and one input (argument arg).
struct JT {
    CapJournal *j = cap_journal_new(1, 4);
    uint64_t seq = 0;
    ~JT() { cap_journal_free(j); }
    void operator()(const char *name, std::initializer_list<uint64_t> x, uint64_t ret = 0, int arg = -1,
                    const void *bytes = nullptr, uint32_t len = 0) {
        uint32_t sig = cap_sig_find(name);
        T_CHECK(sig != UINT32_MAX);
        CgCapRegs r;
        memset(&r, 0, sizeof r);
        int i = 0;
        for (uint64_t v : x) r.x[i++] = v;
        CapInput in = {(uint8_t)arg, len, 0x1000, (const uint8_t *)bytes};
        CapJEntry *e = cap_journal_call(j, sig, &r, &in, arg >= 0, ++seq, 1, 0, 0);
        cap_journal_ret(j, e, sig, &r, ret);
    }
    // Live entries of proc name whose x0 is obj (any x0 when obj is 0)
    uint64_t live(const char *name, uint64_t obj = 0) {
        struct C { uint32_t sig; uint64_t obj, n; } c = {cap_sig_find(name), obj, 0};
        cap_journal_each(j, [](void *u, const CapJEntry *e) {
            C *k = (C *)u;
            k->n += e->sig == k->sig && (!k->obj || e->regs.x[0] == k->obj);
        }, &c);
        return c.n;
    }
};

// An object whose epoch ended without a Finalize of its own (its Initialize read a pool finalized since) is no longer
// the current epoch of that object: the id goes to another object at the next compaction, and a later Initialize of
// the first object must not supersede (and so end) the second one's.
void test_journal_stale_epoch() {
    uint64_t base = plat_win_base() + 0x340000000ull;
    const uint64_t P = base, B = base + 0x1000, X = base + 0x2000, S = base + 0x3000, Y = base + 0x10000;
    JT c;
    c("nvnTextureBuilderSetDefaults", {B});
    c("nvnTextureBuilderSetStorage", {B, P, 0});
    c("nvnTextureInitialize", {X, B}, 1);
    c("nvnMemoryPoolFinalize", {P});
    T_EQ_U64(c.live("nvnTextureInitialize", X), 0);   // made in the pool gone
    // Enough dead entries for a compaction, which gives the dead epochs' ids to the next objects.
    c("nvnChannelMaskStateSetDefaults", {S});
    for (uint64_t i = 0; i < 5000; i++) c("nvnChannelMaskStateSetChannelMask", {S, i, 1, 1, 1, 1});
    c("nvnChannelMaskStateSetDefaults", {S});
    for (uint64_t i = 0; i < 16; i++) c("nvnTextureInitialize", {Y + i * 0x100, 0}, 1);
    c("nvnTextureInitialize", {X, 0}, 1);   // X made again
    T_EQ_U64(c.live("nvnTextureInitialize"), 17);
    T_EQ_U64(c.live("nvnTextureInitialize", X), 1);
    // A call on X now joins X's new epoch: it ends with X.
    c("nvnTextureSetDebugLabel", {X, 0});
    c("nvnTextureFinalize", {X});
    T_EQ_U64(c.live("nvnTextureInitialize", X) + c.live("nvnTextureSetDebugLabel", X), 0);
}

// One texture builder used for every texture without SetDefaults in between (Unreal): a pool finalized ends the
// textures made in it and the recordings that use them, not the textures the same builder made in other pools.
void test_journal_builder_named() {
    uint64_t base = plat_win_base() + 0x350000000ull;
    const uint64_t P1 = base, P2 = base + 0x1000, B = base + 0x2000, T1 = base + 0x3000, T2 = base + 0x3100,
                   C = base + 0x4000, WB = base + 0x5000, W = base + 0x6000;
    JT c;
    c("nvnCommandBufferInitialize", {C, 0});
    c("nvnTextureBuilderSetDefaults", {B});
    c("nvnTextureBuilderSetStorage", {B, P1, 0});
    c("nvnTextureInitialize", {T1, B}, 1);
    c("nvnTextureBuilderSetStorage", {B, P2, 0});
    c("nvnTextureInitialize", {T2, B}, 1);
    uint64_t wt[1] = {T2};   // a window presenting T2
    c("nvnWindowBuilderSetDefaults", {WB});
    c("nvnWindowBuilderSetTextures", {WB, 1, 0x1000}, 0, 2, wt, 8);
    c("nvnWindowInitialize", {W, WB}, 1);
    c("nvnCommandBufferBeginRecording", {C});
    c("nvnCommandBufferSetRenderTargets", {C, 0, 0, 0, T2, 0});   // T2 as the depth target
    c("nvnCommandBufferEndRecording", {C}, 0x9000);
    c("nvnMemoryPoolFinalize", {P1});
    T_EQ_U64(c.live("nvnTextureInitialize", T1), 0);
    T_EQ_U64(c.live("nvnTextureInitialize", T2), 1);
    T_EQ_U64(c.live("nvnWindowInitialize", W), 1);
    T_EQ_U64(c.live("nvnCommandBufferSetRenderTargets", C), 1);
    c("nvnMemoryPoolFinalize", {P2});   // now T2 goes, and what was made from it or uses it
    T_EQ_U64(c.live("nvnTextureInitialize", T2), 0);
    T_EQ_U64(c.live("nvnWindowInitialize", W), 0);
    T_EQ_U64(c.live("nvnCommandBufferSetRenderTargets", C), 0);
}

// The fn(ctx, user) calling style (Grapnel's): the recorder's single thunk finds its slot through user.
struct UserProc {
    void (*fn)(void *ctx, void *user);
    void *user;
};
int user_calls;
void user_impl(void *ctx, void *user) {
    MockCpu *c = (MockCpu *)ctx;
    user_calls += user == (void *)&user_calls;
    c->x[0] = c->x[1] + 1;
}
uint64_t user_make_proc(void *self, const char *name, void *fn, void *user) {
    (void)self, (void)name;
    return (uint64_t)(uintptr_t)new UserProc{(void (*)(void *, void *))fn, user};
}
void test_ctx_user() {
    CgCapRecHost host;
    memset(&host, 0, sizeof host);
    host.cpu = mock_layout, host.call_style = CG_CAP_CALL_CTX_USER, host.make_proc = user_make_proc;
    T_CHECK(cg_cap_rec_init(&host, nullptr));
    uint64_t a = cg_cap_rec_wrap("nvnDeviceGetCurrentTimestampInNanoseconds", 0, (void *)&user_impl, &user_calls);
    uint64_t b = cg_cap_rec_wrap("nvnSomethingNoTableHas", 0, (void *)&user_impl, &user_calls);
    T_CHECK(a && b && a != b);
    T_EQ_U64(cg_cap_rec_wrap("nvnSomethingNoTableHas", 0, (void *)&user_impl, &user_calls), b);   // the same thunk again
    char path[700];
    snprintf(path, sizeof path, "%s/t_cap_units.%u.cgcap", tmp_dir(), (unsigned)plat_thread_id());
    plat_file_delete(path);
    T_CHECK(cg_cap_rec_start(path, 0, 1));
    for (uint64_t pr : {a, b, a}) {
        MockCpu c;
        memset(&c, 0, sizeof c);
        c.x[1] = 41;
        const UserProc *u = (const UserProc *)(uintptr_t)pr;
        u->fn(&c, u->user);
        T_EQ_U64(c.x[0], 42);
    }
    T_EQ_U64(user_calls, 3);
    T_CHECK(cg_cap_rec_stop());
    CgCapRecStats st;
    cg_cap_rec_stats(&st);
    T_EQ_U64(st.calls, 3);
    T_EQ_U64(st.unknown_procs, 1);
    char *v[] = {(char *)"verify", path};
    T_EQ_U64(cg_cap_tool_main(2, v), 0);
    plat_file_delete(path);
}

// What a call reads through the pointers in its arrays goes with it: each shader stage's code (NVNshaderData.data, up
// to the end its control section gives) with SetShaders, the texture views SetRenderTargets names. A capture keeps the
// views out of its memory (objects), and the code's pool may hold other bytes by the time a later capture starts.
void test_pointed_inputs() {
    CgCapRecHost host;
    memset(&host, 0, sizeof host);
    host.cpu = mock_layout, host.call_style = CG_CAP_CALL_CTX_USER, host.make_proc = user_make_proc;
    T_CHECK(cg_cap_rec_init(&host, nullptr));   // (the recorder test_ctx_user made)
    uint64_t ss = cg_cap_rec_wrap("nvnProgramSetShaders", 0, (void *)&user_impl, &user_calls);
    uint64_t rt = cg_cap_rec_wrap("nvnCommandBufferSetRenderTargets", 0, (void *)&user_impl, &user_calls);
    const uint64_t base = plat_win_base() + 0x360000000ull, size = 1 << 20;
    T_CHECK(plat_win_reserve(base, size));
    T_CHECK(plat_win_commit(base, size, PLAT_WIN_RW, PLAT_WIN_EAGER));
    uint8_t *m = (uint8_t *)(uintptr_t)base;
    const uint64_t ctl = base + 0x1000, code = base + 0x2000, sd = base + 0x3000, v1 = base + 0x4000, v2 = base + 0x4010,
                   colors = base + 0x5000, views = base + 0x5010;
    uint32_t h[32] = {0x98761234u, 0xC9u};
    h[12] = 0xd8, h[0x44 / 4] = 0x180;   // NVN 2: the section's size; the code area's end
    memcpy(m + 0x1000, h, sizeof h);
    for (int i = 0; i < 0x180; i++) m[0x2000 + i] = (uint8_t)(i * 7 + 1);
    uint64_t sdv[2] = {code, ctl};
    memcpy(m + 0x3000, sdv, sizeof sdv);
    memset(m + 0x4000, 0xa1, 16), memset(m + 0x4010, 0xb2, 16);
    uint64_t arr[4] = {base + 0x6000, base + 0x6100, v1, v2};
    memcpy(m + 0x5000, arr, sizeof arr);
    char path[700];
    snprintf(path, sizeof path, "%s/t_cap_units.p%u.cgcap", tmp_dir(), (unsigned)plat_thread_id());
    plat_file_delete(path);
    T_CHECK(cg_cap_rec_start(path, 0, 1));
    MockCpu c;
    memset(&c, 0, sizeof c);
    c.x[0] = base + 0x7000, c.x[1] = 1, c.x[2] = sd;
    const UserProc *u = (const UserProc *)(uintptr_t)ss;
    u->fn(&c, u->user);
    memset(&c, 0, sizeof c);
    c.x[0] = base + 0x8000, c.x[1] = 2, c.x[2] = colors, c.x[3] = views;
    u = (const UserProc *)(uintptr_t)rt;
    u->fn(&c, u->user);
    T_CHECK(cg_cap_rec_stop());
    const char *why = nullptr;
    CapReader *r = cap_r_open(path, 0, &why);
    T_CHECK(r != nullptr);
    std::vector<std::string> names;
    int code_ok = 0, views_ok = 0;
    CapRec rec;
    while (r && cap_r_next(r, &rec) > 0) {
        if (rec.type == CAP_R_PROC) {
            CapRProc pr;
            memcpy(&pr, rec.p, sizeof pr);
            if (pr.id >= names.size()) names.resize(pr.id + 1);
            names[pr.id] = (const char *)rec.p + sizeof pr;
        }
        if (rec.type != CAP_R_CALL) continue;
        CapRCall k;
        memcpy(&k, rec.p, sizeof k);
        const uint8_t *b = rec.p + sizeof k + 8 * k.nx + 16 * k.nv;
        for (int i = 0; i < k.nin; i++) {
            CapRBuf bf;
            memcpy(&bf, b, sizeof bf);
            const uint8_t *d = b + sizeof bf;
            if (names[k.proc] == "nvnProgramSetShaders" && bf.arg == (2 | CAP_IN_PTRDATA) && bf.addr == code)
                code_ok = bf.len == 0x180 && !memcmp(d, m + 0x2000, 0x180);
            if (names[k.proc] == "nvnCommandBufferSetRenderTargets" && bf.arg == (3 | CAP_IN_OBJSTATE))
                views_ok += bf.len == 16 && ((bf.addr == v1 && d[0] == 0xa1) || (bf.addr == v2 && d[15] == 0xb2));
            b += sizeof bf + ((bf.len + 7) & ~7u);
        }
    }
    if (r) cap_r_close(r);
    T_CHECK(code_ok);
    T_EQ_U64(views_ok, 2);
    plat_file_delete(path);
    T_CHECK(plat_win_decommit(base, size));
}

}   // namespace

int main(void) {
    const char *why = nullptr;
    if (!plat_win_init(&why)) {
        fprintf(stderr, "plat_win_init: %s\n", why);
        return 1;
    }
    test_codec();
    test_png();
    test_table();
    test_track();
    test_journal();
    test_journal_stale_epoch();
    test_journal_builder_named();
    test_ctx_user();
    test_pointed_inputs();
    return T_DONE();
}
