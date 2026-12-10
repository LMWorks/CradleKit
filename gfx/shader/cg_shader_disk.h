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

bool frozen_host(CgShaderHost *out);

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

template<class Field> void named_host_fields(Field field) {
    field("spirv_version", &CgShaderHost::spirv_version);
    field("subgroup_size", &CgShaderHost::subgroup_size);
    field("pinned_stages", &CgShaderHost::pinned_stages);
    field("storage_alignment", &CgShaderHost::storage_alignment);
    field("float16", &CgShaderHost::float16);
    field("int8", &CgShaderHost::int8);
    field("int16", &CgShaderHost::int16);
    field("float64", &CgShaderHost::float64);
    field("float32_atomic_add", &CgShaderHost::float32_atomic_add);
    field("storage_image_nonuniform", &CgShaderHost::storage_image_nonuniform);
    field("uniform_texel_nonuniform", &CgShaderHost::uniform_texel_nonuniform);
    field("storage_texel_nonuniform", &CgShaderHost::storage_texel_nonuniform);
    field("handle_tables", &CgShaderHost::handle_tables);
    field("broken_fragment_shuffle", &CgShaderHost::broken_fragment_shuffle);
    field("gather_subpixel_offset", &CgShaderHost::gather_subpixel_offset);
    field("cooperative_matrix", &CgShaderHost::cooperative_matrix);
    field("nan_guard", &CgShaderHost::nan_guard);
    field("position_invariant", &CgShaderHost::position_invariant);
    field("fetch_bounds", &CgShaderHost::fetch_bounds);
    field("fetch_bounds_buffers", &CgShaderHost::fetch_bounds_buffers);
    field("nan_bits", &CgShaderHost::nan_bits);
    field("global_table_loop", &CgShaderHost::global_table_loop);
    field("mma_order_given", &CgShaderHost::mma_order_given);
    field("mma_order_a", &CgShaderHost::mma_order_a);
    field("mma_order_b", &CgShaderHost::mma_order_b);
    field("mma_order_c", &CgShaderHost::mma_order_c);
    field("fused_fma", &CgShaderHost::fused_fma);
    field("host_rounding", &CgShaderHost::host_rounding);
    field("texture_pools", &CgShaderHost::texture_pools);
    field("access_diagnostics", &CgShaderHost::access_diagnostics);
    field("access_bounds", &CgShaderHost::access_bounds);
    field("no_guest_pages", &CgShaderHost::no_guest_pages);
    field("fragment_barycentric", &CgShaderHost::fragment_barycentric);
    field("shared_int64_atomics", &CgShaderHost::shared_int64_atomics);
    field("image_int64_atomics", &CgShaderHost::image_int64_atomics);
    field("no_geometry_stages", &CgShaderHost::no_geometry_stages);
    field("no_denorm_flush32", &CgShaderHost::no_denorm_flush32);
    field("no_denorm_preserve32", &CgShaderHost::no_denorm_preserve32);
    field("no_signed_zero16", &CgShaderHost::no_signed_zero16);
    field("no_signed_zero32", &CgShaderHost::no_signed_zero32);
    field("max_storage_buffers", &CgShaderHost::max_storage_buffers);
    field("min_gather_offset", &CgShaderHost::min_gather_offset);
    field("max_gather_offset", &CgShaderHost::max_gather_offset);
}

template<class Archive, class Host> void host_fields(Archive &ar, Host &h) {
    named_host_fields([&](const char *, auto member) { ar(h.*member); });
}

// NULL ends the list. The same order is used in a profile and in the translator stamp.
extern const char *const translation_switches[];
std::vector<std::optional<std::string>> read_translation_switches();
void shader_description_stamp(const CgShaderHost &host, const std::vector<std::optional<std::string>> &switches,
                              uint8_t out[CG_SHADER_KEY_SIZE]);
void shader_target(CgShaderHost &host, std::vector<std::optional<std::string>> &switches);

} // namespace cg_shader
