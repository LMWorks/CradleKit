// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <optional>
#include <string>
#include <vector>

#include "cradlegfx/shader.h"

namespace cg_shader {

// Files contain little-endian integers, with no struct padding, pointers or host-sized fields.
struct DiskWriter {
    std::vector<uint8_t> bytes;
    void raw(const void *src, size_t n) {
        if (!n) return;
        const auto *p = static_cast<const uint8_t *>(src);
        bytes.insert(bytes.end(), p, p + n);
    }
    template<class T> void integer(T value) {
        static_assert(std::is_integral_v<T>);
        static_assert(std::endian::native == std::endian::little);
        raw(&value, sizeof value);
    }
    template<class T, size_t N> void field(const T (&values)[N]) { raw(values, sizeof values); }
    template<class T> void field(T value) { integer(value); }
    template<class... Ts> void operator()(const Ts &...values) { (field(values), ...); }
};

struct DiskReader {
    const uint8_t *p;
    size_t left;
    bool ok = true;
    void raw(void *dst, size_t n) {
        if (!ok || n > left) { ok = false; return; }
        if (n) std::memcpy(dst, p, n);
        p += n;
        left -= n;
    }
    template<class T, size_t N> void field(T (&values)[N]) { raw(values, sizeof values); }
    template<class T> void field(T &value) {
        static_assert(std::is_integral_v<T>);
        static_assert(std::endian::native == std::endian::little);
        raw(&value, sizeof value);
    }
    template<class... Ts> void operator()(Ts &...values) { (field(values), ...); }
};

template<class Archive, class Host> void host_fields(Archive &ar, Host &h) {
    ar(h.spirv_version, h.subgroup_size, h.pinned_stages, h.storage_alignment, h.float16, h.int8, h.int16, h.float64,
       h.float32_atomic_add, h.storage_image_nonuniform, h.uniform_texel_nonuniform, h.storage_texel_nonuniform,
       h.handle_tables, h.broken_fragment_shuffle, h.gather_subpixel_offset, h.cooperative_matrix, h.nan_guard,
       h.position_invariant, h.fetch_bounds, h.fetch_bounds_buffers, h.nan_bits, h.global_table_loop, h.mma_order_given,
       h.mma_order_a, h.mma_order_b, h.mma_order_c, h.fused_fma, h.host_rounding, h.texture_pools,
       h.fragment_barycentric, h.shared_int64_atomics, h.image_int64_atomics, h.no_geometry_stages, h.no_denorm_flush32,
       h.no_denorm_preserve32, h.no_signed_zero16, h.no_signed_zero32, h.max_storage_buffers, h.min_gather_offset,
       h.max_gather_offset);
}

// NULL ends the list. The same order is used in a profile and in the translator stamp.
extern const char *const translation_switches[];
void shader_target(CgShaderHost &host, std::vector<std::optional<std::string>> &switches);

} // namespace cg_shader
