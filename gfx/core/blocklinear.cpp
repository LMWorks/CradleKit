// SPDX-License-Identifier: GPL-3.0-or-later
// The Tegra block-linear layout NVN 1 and NVN 2 textures use: a GOB is 64 bytes by 8 rows (512 bytes), a block is
// 2^th GOBs high and 2^td GOBs deep, blocks are stored row-major, and inside a GOB the bytes follow the
// 32 / 16-byte, 2 / 1-row interleave below (Switch 2's GOB swaps two of its bits: CgImage.gob_order). Levels follow each other in a layer; a level's block height shrinks with its
// rows as the driver's does (the same rule as hos/nvn/nvn_tex.c, written from the layout, not copied).
#include <stdlib.h>

#include "core_int.h"

#include <algorithm>

namespace cg {

const bool uniform_gap_cache_enabled = [] {
    const char *setting = getenv("CG_CORE_UNIFORM_GAP_CACHE");
    return !setting || atoi(setting);
}();

static uint32_t mip(uint32_t s, uint32_t l) {
    s >>= l;
    return s ? s : 1;
}
static uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// The block height or depth a level uses: the image's, lowered while one GOB row (unit) times half of it covers dim
static uint8_t level_tile(uint32_t shift, uint32_t unit, uint32_t dim) {
    if (!shift) return 0;
    if (shift > 5) shift = 5;
    uint32_t x = unit << (shift - 1);
    if (x >= dim)
        while (--shift) {
            x >>= 1;
            if (x < dim) break;
        }
    return (uint8_t)shift;
}

static int dims(const CgImage *img, uint32_t *dpl) {   // 1, 2 or 3 dimensions of a level
    switch (img->target) {
    case 0: case 3: *dpl = 1; break;   // 1D, 1D array
    case 2: *dpl = 3; break;           // 3D
    case 10: return 0;                 // buffer textures: no levels
    default: *dpl = 2; break;
    }
    return 1;
}

// Sparse textures (NVN flag SPARSE 0x20): a level at least one 64 KiB tile wide, high and deep has its width padded to
// whole tiles (a tile is 128 GOBs / (block height x depth) wide); from the first smaller level on (the mip tail) the
// levels pack as usual. The tile's block height is the standard one of its block size in 2D (32 / 16 / 16 / 8 / 8 GOBs
// for 1 / 2 / 4 / 8 / 16 bytes), the image's own in 3D, as hos/nvn/nvn_tex.c lays them out (after nxnative). A packaged
// sparse 2D layout with another block height than the standard one is not told apart here.
static uint32_t sparse_shape_h(const CgImage *img, uint32_t dpl, uint32_t bpb) {
    if (dpl == 2) {
        if (bpb == 1) return 5;
        if (bpb == 2 || bpb == 4) return 4;
        if (bpb == 8 || bpb == 16) return 3;
    }
    return img->tile_h;
}

template<bool Table>
static int level_layout_through(const CgImage *img, uint32_t level, LevelLayout *o) {
    FormatInfo f = format_info(img->format);
    uint32_t dpl;
    if (!f.bpb || !dims(img, &dpl) || level >= (img->levels ? img->levels : 1)) return 0;
    uint32_t sx = img->samples == 2 ? 2 : img->samples == 4 ? 2 : img->samples == 8 ? 4 : 1;
    uint32_t sy = img->samples == 4 ? 2 : img->samples == 8 ? 2 : 1;
    uint64_t off = 0;
    int tiled = (img->flags & 0x20) && !img->linear;   // still in a sparse texture's levels of whole tiles
    uint32_t sh = tiled ? sparse_shape_h(img, dpl, f.bpb) : 0, tw = 128u >> (sh + img->tile_d);
    if (!tw) tw = 1;
    for (uint32_t l = 0;; l++) {
        LevelLayout L;
        L.w = div_up(mip(img->width * sx, l), f.bw);
        L.h = dpl >= 2 ? div_up(mip(img->height * sy, l), f.bh) : 1;
        L.d = dpl == 3 ? mip(img->depth ? img->depth : 1, l) : 1;
        L.row_bytes = L.w * f.bpb;
        L.bpb = f.bpb;
        L.gob = img->gob_order;
        if (img->linear) {
            L.th = L.td = 0, L.gx = div_up(L.row_bytes, 64);
            uint32_t stride = img->stride ? img->stride : L.row_bytes;
            L.offset = 0, L.size = (uint64_t)stride * L.h * L.d;
        } else {
            L.th = level_tile(img->tile_h, 8, L.h), L.td = level_tile(img->tile_d, 1, L.d);
            uint32_t gx = div_up(L.row_bytes, 64), gy = div_up(L.h, 8);
            tiled = tiled && L.row_bytes >= tw * 64 && L.h >= 8u << sh && L.d >= 1u << img->tile_d;
            if (tiled) gx = div_up(gx, tw) * tw;
            L.gx = gx;
            uint32_t by = (gy + (1u << L.th) - 1) >> L.th, bz = (L.d + (1u << L.td) - 1) >> L.td;
            L.offset = off, L.size = (uint64_t)gx * by * bz << (9 + L.th + L.td);
        }
        if constexpr (Table) o[l] = L;
        else if (l == level) *o = L;
        if (l == level) return 1;
        off += L.size;
    }
}

int level_layout(const CgImage *img, uint32_t level, LevelLayout *out) {
    return level_layout_through<false>(img, level, out);
}

int level_layouts(const CgImage *img, uint32_t count, LevelLayout *out) {
    return count && level_layout_through<true>(img, count - 1, out);
}

uint64_t bl_offset(const LevelLayout &L, uint32_t x, uint32_t y, uint32_t z) {
    uint32_t gx = L.gx, gy = (L.h + 7) / 8;
    uint32_t by = (gy + (1u << L.th) - 1) >> L.th;
    uint32_t gob_y = y >> 3, block_y = gob_y >> L.th, block_z = z >> L.td;
    uint64_t block = ((uint64_t)block_z * by + block_y) * gx + (x >> 6);
    uint64_t gob_in_block = (uint64_t)(z & ((1u << L.td) - 1)) << L.th | (gob_y & ((1u << L.th) - 1));
    uint32_t xi = x & 63, yi = y & 7;
    // Tegra X1: x/32 -> 256, y/2 -> 64, x/16 -> 32, y&1 -> 16, x&15. Switch 2 swaps bits 5 and 6:
    // x/32 -> 256, y/4 -> 128, x/16 -> 64, y/2&1 -> 32, y&1 -> 16, x&15 (16-byte runs stay contiguous in both).
    uint32_t in_gob = L.gob == CG_GOB_SWITCH2
        ? (xi & 32) << 3 | (yi & 4) << 5 | (xi & 16) << 2 | (yi & 2) << 4 | (yi & 1) << 4 | (xi & 15)
        : (xi & 32) << 3 | (yi & 6) << 5 | (xi & 16) << 1 | (yi & 1) << 4 | (xi & 15);
    return (block << (9 + L.th + L.td)) + (gob_in_block << 9) + in_gob;
}

// A full GOB contains eight 64-byte rows. Keep the eight rows hot while crossing block columns,
// and compute the block address once per strip. The last partial column and rows use bl_offset.
template <bool ToLinear, bool Switch2>
static void copy_gobs(uint8_t *bl, uint8_t *lin, uint64_t pitch, uint32_t width, uint64_t step) {
    for (uint32_t x = 0; x < width; x += 64) {
        uint8_t *gob = bl + (x >> 6) * step;
        for (unsigned row = 0; row < 8; ++row) {
            const unsigned off = Switch2 ? (row & 4) * 32 + (row & 3) * 16 : (row & 6) * 32 + (row & 1) * 16;
            uint8_t *b = gob + off, *l = lin + row * pitch + x;
            constexpr unsigned second = Switch2 ? 64 : 32;
            if constexpr (ToLinear) {
                memcpy(l, b, 16);
                memcpy(l + 16, b + second, 16);
                memcpy(l + 32, b + 256, 16);
                memcpy(l + 48, b + 256 + second, 16);
            } else {
                memcpy(b, l, 16);
                memcpy(b + second, l + 16, 16);
                memcpy(b + 256, l + 32, 16);
                memcpy(b + 256 + second, l + 48, 16);
            }
        }
    }
}
template <int TO_LINEAR>
static void walk(const CgImage *img, const LevelLayout &L, uint8_t *bl, uint32_t z0, uint32_t nz, uint8_t *lin,
                 uint64_t row_pitch, uint64_t slice_pitch) {
    if (img->linear) {
        uint32_t stride = img->stride ? img->stride : L.row_bytes;
        for (uint32_t z = 0; z < nz; z++)
            for (uint32_t y = 0; y < L.h; y++) {
                uint8_t *b = bl + ((uint64_t)(z0 + z) * L.h + y) * stride, *l = lin + z * slice_pitch + y * row_pitch;
                if (TO_LINEAR) memcpy(l, b, L.row_bytes);
                else memcpy(b, l, L.row_bytes);
            }
        return;
    }
    const uint32_t width = L.row_bytes & ~63u, height = L.h & ~7u;
    const uint64_t step = 512ull << (L.th + L.td);
    for (uint32_t z = 0; z < nz; z++) {
        if (width) {
            for (uint32_t y = 0; y < height; y += 8) {
                uint8_t *b = bl + bl_offset(L, 0, y, z0 + z);
                uint8_t *l = lin + z * slice_pitch + y * row_pitch;
                if (L.gob == CG_GOB_SWITCH2) copy_gobs<TO_LINEAR, true>(b, l, row_pitch, width, step);
                else copy_gobs<TO_LINEAR, false>(b, l, row_pitch, width, step);
            }
        }
        for (uint32_t y = width == L.row_bytes ? height : 0; y < L.h; y++) {
            uint8_t *l = lin + z * slice_pitch + y * row_pitch;
            uint32_t x = y < height ? width : 0;
            for (; x + 16 <= L.row_bytes; x += 16) {
                uint8_t *b = bl + bl_offset(L, x, y, z0 + z);
                if (TO_LINEAR) memcpy(l + x, b, 16);
                else memcpy(b, l + x, 16);
            }
            if (x < L.row_bytes) {   // a row of fewer than 16 bytes left (narrow levels)
                uint8_t *b = bl + bl_offset(L, x, y, z0 + z);
                if (TO_LINEAR) memcpy(l + x, b, L.row_bytes - x);
                else memcpy(b, l + x, L.row_bytes - x);
            }
        }
    }
}

void deswizzle(const CgImage *img, const LevelLayout &L, const uint8_t *src, uint32_t z0, uint32_t nz, uint8_t *dst,
               uint64_t row_pitch, uint64_t slice_pitch) {
    walk<1>(img, L, (uint8_t *)src, z0, nz, dst, row_pitch, slice_pitch);
}

void swizzle(const CgImage *img, const LevelLayout &L, uint8_t *dst, uint32_t z0, uint32_t nz, const uint8_t *src,
             uint64_t row_pitch, uint64_t slice_pitch) {
    walk<0>(img, L, dst, z0, nz, (uint8_t *)src, row_pitch, slice_pitch);
}

// The caller holds the journal gate across the keep-mask check and copy.
static void merge_texel_span(uint8_t *dst, const uint8_t *src, size_t bytes) {
    for (size_t i = 0; i < bytes;) {
        const uintptr_t at = (uintptr_t)(dst + i);
        const size_t n = std::min(bytes - i, 8 - (at & 7));
        const uint64_t keep = plat_mirror_keep(at & ~uintptr_t{7}) >> (at & 7);
        if (!keep) memcpy(dst + i, src + i, n);
        else
            for (size_t k = 0; k < n; ++k)
                if (!(keep & (1u << k))) dst[i + k] = src[i + k];
        i += n;
    }
}

struct TexelRegion {
    LevelLayout level;
    uint32_t x, x_end, y, rows, z, slices, layer;
    bool is3d;
};

static bool texel_region(const CgImage *img, const CgView *view, const CgRegion *r, TexelRegion &region) {
    uint32_t level = view ? view->base_level : 0, layer0 = view ? view->base_layer : 0;
    LevelLayout &L = region.level;
    if (!level_layout(img, level, &L)) return 0;
    FormatInfo f = format_info(img->format);
    if (r->x < 0 || r->y < 0 || r->z < 0 || r->w <= 0 || r->x % f.bw || r->y % f.bh) return 0;
    uint32_t bx0 = (uint32_t)r->x / f.bw, by0 = (uint32_t)r->y / f.bh;
    uint32_t bw = ((uint32_t)r->w + f.bw - 1) / f.bw, bh = ((uint32_t)(r->h > 0 ? r->h : 1) + f.bh - 1) / f.bh;
    uint32_t nz = (uint32_t)(r->d > 0 ? r->d : 1);
    int is3d = img->target == 2;
    if (bx0 + bw > L.w || by0 + bh > L.h || (is3d && (uint64_t)r->z + nz > L.d)) return 0;
    uint32_t layers = img->layers ? img->layers : 1;
    const uint64_t last_layer = is3d ? layer0 : (uint64_t)layer0 + (uint32_t)r->z + nz - 1;
    if (last_layer >= layers) return 0;
    if (img->size && (L.offset > img->size || L.size > img->size - L.offset ||
        (img->layer_size && last_layer > (img->size - L.offset - L.size) / img->layer_size))) return 0;
    region.x = bx0 * f.bpb, region.x_end = (bx0 + bw) * f.bpb;
    region.y = by0, region.rows = bh, region.slices = nz;
    region.z = is3d ? (uint32_t)r->z : 0;
    region.layer = is3d ? layer0 : layer0 + (uint32_t)r->z;
    region.is3d = is3d;
    return true;
}

static uint64_t texel_offset(const CgImage *img, const LevelLayout &L, uint32_t x, uint32_t y, uint32_t z) {
    if (!img->linear) return bl_offset(L, x, y, z);
    const uint32_t stride = img->stride ? img->stride : L.row_bytes;
    return ((uint64_t)z * L.h + y) * stride + x;
}

// Transfer a region of one level between storage and packed rows.
template <typename Transfer>
static int texel_offsets(const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *lin,
                        uint64_t row_bytes, uint64_t img_bytes, const Transfer &transfer) {
    TexelRegion region;
    if (!texel_region(img, view, r, region)) return 0;
    const LevelLayout &L = region.level;
    for (uint32_t z = 0; z < region.slices; z++) {
        const uint32_t slice = region.is3d ? region.z + z : 0;
        const uint32_t layer = region.is3d ? region.layer : region.layer + z;
        const uint64_t lvl = (uint64_t)layer * img->layer_size + L.offset;
        for (uint32_t y = 0; y < region.rows; y++) {
            uint8_t *l = lin + z * img_bytes + y * row_bytes;
            for (uint32_t x = region.x; x < region.x_end;) {
                const uint32_t remain = region.x_end - x;
                const uint32_t chunk = img->linear ? remain : std::min(remain, 16 - (x & 15));
                if (!transfer(lvl + texel_offset(img, L, x, region.y + y, slice), l, chunk)) return 0;
                x += chunk, l += chunk;
            }
        }
    }
    return 1;
}

template <int TO_STORAGE, typename Transfer>
static int texel_spans(uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *lin,
                      uint64_t row_bytes, uint64_t img_bytes, const Transfer &transfer) {
    return texel_offsets(img, view, r, lin, row_bytes, img_bytes, [&](uint64_t at, uint8_t *l, size_t bytes) {
        uint8_t *b = base + at;
        return transfer(TO_STORAGE ? b : l, TO_STORAGE ? l : b, bytes);
    });
}

int image_visit_texels(const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *lin,
                       uint64_t row, uint64_t slice, CgTexelSpanFn visit, void *user) {
    return texel_offsets(img, view, r, lin, row, slice, [&](uint64_t at, uint8_t *l, size_t bytes) {
        return visit(user, at, (uintptr_t)l, bytes);
    });
}

template <int TO_STORAGE, bool MARKS = true>
static int texels(uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *lin,
                  uint64_t row_bytes, uint64_t img_bytes, bool writeback = false,
                  const CgRange *allowed = nullptr, size_t allowed_count = 0) {
    const auto visit = [&](const auto &transfer) {
        return texel_spans<TO_STORAGE>(base, img, view, r, lin, row_bytes, img_bytes,
            [&](uint8_t *dst, const uint8_t *src, size_t bytes) {
                if (!allowed) return transfer(dst, src, bytes);
                const uint64_t addr = (uintptr_t)dst, end = addr + bytes;
                auto it = std::lower_bound(allowed, allowed + allowed_count, addr,
                    [](const CgRange &range, uint64_t a) { return range.addr + range.size <= a; });
                for (; it != allowed + allowed_count && it->addr < end; ++it) {
                    const uint64_t lo = std::max(addr, it->addr), hi = std::min(end, it->addr + it->size);
                    if (lo < hi && !transfer(dst + (lo - addr), src + (lo - addr), hi - lo)) return false;
                }
                return true;
            });
    };
    const uint8_t *bits = __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE);
    if (!bits)
        return visit(
            [](uint8_t *dst, const uint8_t *src, size_t bytes) {
                memcpy(dst, src, bytes);
                if constexpr (MARKS) plat_mark_host_write(dst, bytes);
                return true;
            });

    const auto mirror_test = [&] {
        if (!allowed) return plat_mirror_test(bits, (uintptr_t)base, img->size) != 0;
        bool hit = false;
        visit([&](uint8_t *dst, const uint8_t *, size_t bytes) {
            hit = plat_mirror_test(bits, (uintptr_t)dst, bytes);
            return !hit;
        });
        return hit;
    };
    bool copied = false;
    if (TO_STORAGE && img->size && !mirror_test()) {
        const int ok = visit(
            [](uint8_t *dst, const uint8_t *src, size_t bytes) {
                memcpy(dst, src, bytes);
                plat_mirror_mark_native(dst, bytes);
                return true;
            });
        plat_mirror_store_barrier();
        if (!mirror_test()) return ok;
        copied = true;   // first publication raced the copy; send its exact spans through the late path
    }

    std::vector<PlatMirrorSpan> spans;
    if (!visit(
        [&](uint8_t *dst, const uint8_t *, size_t bytes) {
            if (!spans.empty() && (uintptr_t)spans.back().addr + spans.back().size == (uintptr_t)dst)
                spans.back().size += bytes;
            else spans.push_back({dst, bytes});
            return true;
        })) return 0;
    std::sort(spans.begin(), spans.end(), [](const auto &a, const auto &b) { return (uintptr_t)a.addr < (uintptr_t)b.addr; });
    size_t count = 0;
    for (const auto span : spans) {
        const uintptr_t addr = (uintptr_t)span.addr;
        if (count && addr <= (uintptr_t)spans[count - 1].addr + spans[count - 1].size) {
            auto &last = spans[count - 1];
            last.size = std::max(last.size, addr + span.size - (uintptr_t)last.addr);
        } else spans[count++] = span;
    }
    if (writeback && !copied &&
        std::any_of(spans.begin(), spans.begin() + count,
            [&](const auto &span) { return plat_mirror_test(bits, (uintptr_t)span.addr, span.size); })) {
        // Writeback must keep CPU bytes journaled before the merge. Keep the gate until the merged ranges are marked.
        if (!plat_mirror_writeback_begin(spans.data(), count)) return 0;
        const int ok = visit(
            [](uint8_t *dst, const uint8_t *src, size_t bytes) { merge_texel_span(dst, src, bytes); return true; });
        for (size_t i = 0; i < count; ++i) plat_mirror_record_locked((uintptr_t)spans[i].addr, spans[i].size);
        plat_mirror_unlock();
        return ok;
    }
    const int token = copied ? 0 : plat_mirror_native_begin_many(spans.data(), count);
    const int ok = copied || visit(
        [](uint8_t *dst, const uint8_t *src, size_t bytes) { memcpy(dst, src, bytes); return true; });
    plat_mirror_native_end_many(token, spans.data(), count);
    return ok;
}

int image_writeback_texels(uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r,
                           uint8_t *src, uint64_t row, uint64_t slice, bool marks,
                           const CgRange *allowed, size_t allowed_count) {
    return marks ? texels<1>(base, img, view, r, src, row, slice, true, allowed, allowed_count)
                 : texels<1, false>(base, img, view, r, src, row, slice, true, allowed, allowed_count);
}

}   // namespace cg

extern "C" int cg_image_texel_storage_span(const CgImage *img, const CgView *view, const CgRegion *r, CgRange *span) {
    cg::TexelRegion area;
    if (!cg::texel_region(img, view, r, area)) return 0;
    const auto &L = area.level;
    // Both layouts increase in each coordinate. The corners bound all touched bytes.
    const uint64_t base = (uint64_t)area.layer * img->layer_size + L.offset;
    const uint64_t lo = base + cg::texel_offset(img, L, area.x, area.y, area.z);
    const uint64_t last_layer = area.is3d ? 0 : area.slices - 1;
    const uint32_t last_z = area.is3d ? area.z + area.slices - 1 : 0;
    const uint64_t hi = base + last_layer * img->layer_size +
                        cg::texel_offset(img, L, area.x_end - 1, area.y + area.rows - 1, last_z) + 1;
    if (hi <= lo || hi > img->size) return 0;
    *span = {lo, hi - lo};
    return 1;
}

extern "C" int cg_image_visit_write_spans(uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r,
                                           const uint8_t *src, uint64_t row, uint64_t slice,
                                           CgTexelSpanFn visit, void *user) {
    return cg::texel_spans<1>(base, img, view, r, (uint8_t *)src, row, slice,
        [&](uint8_t *dst, const uint8_t *in, size_t bytes) {
            return visit(user, (uintptr_t)dst, (uintptr_t)in, bytes);
        });
}

extern "C" int cg_image_write_texels(uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r,
                                     const uint8_t *src, uint64_t row_bytes, uint64_t img_bytes) {
    return cg::texels<1>(base, img, view, r, (uint8_t *)src, row_bytes, img_bytes);
}
extern "C" int cg_image_read_texels(const uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r,
                                    uint8_t *dst, uint64_t row_bytes, uint64_t img_bytes) {
    return cg::texels<0>((uint8_t *)base, img, view, r, dst, row_bytes, img_bytes);
}

namespace cg {

// ---- byte ranges

int RangeSet::first_end(uint64_t a) const {
    int l = 0, r = n;
    while (l < r) {
        int m = (l + r) / 2;
        if (hi[m] < a) l = m + 1;
        else r = m;
    }
    return l;
}

static inline bool gap_after(const RangeSet::Gap &x, const RangeSet::Gap &y) {   // the heap's order: smallest first
    return x.size > y.size || (x.size == y.size && x.left > y.left);
}

void RangeSet::gap_push(int k) {
    if (!gaps_live || k < 0 || k + 1 >= n) return;
    if (gaps.size() >= (size_t)CAP * 4) {   // mostly stale: built again from the set when next needed
        gaps_live = 0, gaps.clear();
        return;
    }
    gaps.push_back(Gap{lo[k + 1] - hi[k], lo[k]});
    std::push_heap(gaps.begin(), gaps.end(), gap_after);
}

int RangeSet::closest() {
    if (!gaps_live) {
        gaps.clear();
        gaps.reserve((size_t)CAP * 4);
        for (int k = 0; k + 1 < n; k++) gaps.push_back(Gap{lo[k + 1] - hi[k], lo[k]});
        std::make_heap(gaps.begin(), gaps.end(), gap_after);
        gaps_live = 1;
    }
    for (;;) {   // (every current gap is in the heap: it is never empty while n >= 2)
        const Gap g = gaps.front();
        int l = 0, r = n;   // the interval that starts at g.left
        while (l < r) {
            int m = (l + r) / 2;
            if (lo[m] < g.left) l = m + 1;
            else r = m;
        }
        if (l + 1 < n && lo[l] == g.left && lo[l + 1] - hi[l] == g.size) return l;
        std::pop_heap(gaps.begin(), gaps.end(), gap_after);
        gaps.pop_back();
    }
}

void RangeSet::add(uint64_t a, uint64_t b) {
    if (a >= b) return;
    if (last < n && lo[last] <= a && b <= hi[last]) return;   // the interval the last add met covers it
    int i = first_end(a);
    if (i < n && lo[i] <= b) {   // overlaps or touches: merge with every one it reaches
        if (lo[i] <= a && b <= hi[i]) {   // covered
            last = i;
            return;
        }
        uint64_t nl = lo[i] < a ? lo[i] : a, nh = hi[i] > b ? hi[i] : b;
        int j = i + 1;
        while (j < n && lo[j] <= nh) {
            if (hi[j] > nh) nh = hi[j];
            j++;
        }
        lo[i] = nl, hi[i] = nh;
        int gone = j - i - 1;
        if (gone) {
            memmove(&lo[i + 1], &lo[j], (size_t)(n - j) * 8);
            memmove(&hi[i + 1], &hi[j], (size_t)(n - j) * 8);
            n -= gone;
        }
        last = i;
        gap_push(i - 1), gap_push(i);
        return;
    }
    if (n == CAP) {   // full: the two closest neighbours become one
        // (as the pair's merge and then the add again would leave it, moving only the intervals between the two places:
        // [a, b) touches no interval, so it is either inside the joined gap, covered, or a new interval at its place)
        int best = closest();
        merges++;
        if (best == i - 1) {   // inside the joined gap
            hi[best] = hi[best + 1];
            memmove(&lo[best + 1], &lo[best + 2], (size_t)(n - best - 2) * 8);
            memmove(&hi[best + 1], &hi[best + 2], (size_t)(n - best - 2) * 8);
            n--;
            last = best;
            gap_push(best);
            return;
        }
        if (best < i) {   // the pair below: the ones between move down, the new one at i - 1
            hi[best] = hi[best + 1];
            memmove(&lo[best + 1], &lo[best + 2], (size_t)(i - best - 2) * 8);
            memmove(&hi[best + 1], &hi[best + 2], (size_t)(i - best - 2) * 8);
            lo[i - 1] = a, hi[i - 1] = b;
            last = i - 1;
            gap_push(best), gap_push(i - 2), gap_push(i - 1);
            return;
        }
        uint64_t h = hi[best + 1];   // the pair above: the ones from i move up, the pair ends at best + 1
        memmove(&lo[i + 1], &lo[i], (size_t)(best - i + 1) * 8);
        memmove(&hi[i + 1], &hi[i], (size_t)(best - i + 1) * 8);
        hi[best + 1] = h;
        lo[i] = a, hi[i] = b;
        last = i;
        gap_push(i - 1), gap_push(i), gap_push(best + 1);
        return;
    }
    memmove(&lo[i + 1], &lo[i], (size_t)(n - i) * 8);
    memmove(&hi[i + 1], &hi[i], (size_t)(n - i) * 8);
    lo[i] = a, hi[i] = b;
    n++;
    last = i;
    gap_push(i - 1), gap_push(i);
}

int RangeSet::overlaps(uint64_t a, uint64_t b) const {
    if (a >= b) return 0;
    int l = 0, r = n;   // the first interval whose end is past a
    while (l < r) {
        int m = (l + r) / 2;
        if (hi[m] <= a) l = m + 1;
        else r = m;
    }
    return l < n && lo[l] < b;
}

bool RangeSet::clean_gap(uint64_t a, uint64_t b, uint64_t &begin, uint64_t &end) const {
    if (a >= b) return true;   // matches overlaps for an empty interval, with no gap to cache
    int i = first_end(a);
    if (i < n && hi[i] == a) i++;
    if (i < n && lo[i] < b) return false;
    begin = i ? hi[i - 1] : 0;
    end = i < n ? lo[i] : UINT64_MAX;
    return true;
}

// ---- the bindless table

void Bindless::set_texture(uint32_t id, const CgImage *img, const CgView *view) {
    if (id >= (1u << 20)) return;
    if (id >= tex.size()) tex.resize((size_t)id + 1 > tex.size() * 2 ? (size_t)id + 1 : tex.size() * 2);
    TexEntry &e = tex[id];
    {
        const size_t word = id / 64;
        const uint64_t bit = 1ull << (id % 64);
        if (img && live_tex.size() <= word) live_tex.resize(word + 1);
        if (word < live_tex.size()) {
            if (img) live_tex[word] |= bit;
            else live_tex[word] &= ~bit;
        }
    }
    if (!e.queued) e.queued = 1, dirty_tex.push_back(id);
    if (!img) {
        e.valid = 0, e.gen++;
        patches++;
        return;
    }
    live_tex_lo = std::min(live_tex_lo, img->addr);
    live_tex_hi = std::max(live_tex_hi, img->addr + std::min(img->size, UINT64_MAX - img->addr));
    e.img = *img;
    if (view) e.view = *view;
    else memset(&e.view, 0, sizeof e.view), e.view.target = 0xff;
    e.key = cg_image_key(img);
    e.valid = 1, e.gen++;
    patches++;
}

void Bindless::set_sampler(uint32_t id, const CgSampler *s) {
    if (id >= (1u << 12)) return;
    if (id >= samp.size()) samp.resize((size_t)id + 1 > samp.size() * 2 ? (size_t)id + 1 : samp.size() * 2);
    SampEntry &e = samp[id];
    if (!e.queued) e.queued = 1, dirty_samp.push_back(id);
    if (!s) {
        e.valid = 0, e.gen++;
        patches++;
        return;
    }
    e.s = *s, e.valid = 1, e.gen++;
    patches++;
}

}   // namespace cg
