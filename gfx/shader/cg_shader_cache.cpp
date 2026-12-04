// SPDX-License-Identifier: GPL-3.0-or-later
#include "cg_shader_cache.h"
#include "cg_shader_disk.h"
#include "cg_shader_int.h"
#include "platform.h"

#include <cstdlib>
#include <memory>

namespace cg_shader {
namespace {

constexpr char magic[8] = {'C', 'G', 'T', 'R', 'A', 'N', 'S', '1'};
constexpr size_t header_size = sizeof magic + 2 * CG_SHADER_KEY_SIZE;
constexpr size_t max_entry_size = 16u << 20;
constexpr size_t max_reflection_items = 1u << 16;

template<class Archive, class R> void reflection_fields(Archive &ar, R &r) {
    ar(r.key, r.fnv_key, r.workgroup, r.shared_memory, r.local_memory, r.native_bytes, r.builtins, r.features,
       r.clip_distances, r.inputs, r.outputs, r.input_components, r.output_components, r.interpolation,
       r.color_outputs, r.color_components, r.uses_discard, r.mesh_topology, r.mesh_max_vertices,
       r.mesh_max_primitives, r.task_payload_bytes, r.geometry_output, r.geometry_max_vertices, r.geometry_invocations,
       r.constant_buffers, r.constant_buffer_sizes, r.bindings, r.push_constant_bytes, r.emulation_input_vertices,
       r.emulation_region_vertices, r.emulation_topology, r.emulation_workgroup, r.pulled_attributes, r.pools,
       r.storage_table_cut, r.mesh_primitive_generics);
}

template<class Archive, class R> void resource_fields(Archive &ar, R &r) {
    ar(r.kind, r.type, r.format, r.flags, r.binding, r.count, r.bank, r.bank2, r.shift, r.shift2, r.offset,
       r.offset2, r.size_shift, r.handle_program);
}

template<class Archive, class Q> void question_fields(Archive &ar, Q &q) {
    ar(q.question, q.bank, q.offset, q.value);
}

void write_words(DiskWriter &ar, const std::vector<uint32_t> &words) {
    ar(uint32_t(words.size()));
    ar.raw(words.data(), words.size() * sizeof(uint32_t));
}

bool read_words(DiskReader &ar, std::vector<uint32_t> &words) {
    uint32_t count = 0;
    ar(count);
    if (!ar.ok || count > ar.left / sizeof(uint32_t)) return false;
    words.resize(count);
    ar.raw(words.data(), count * sizeof(uint32_t));
    return true;
}

template<class T> bool read_count(DiskReader &ar, std::vector<T> &items, size_t min_item_bytes) {
    uint32_t count = 0;
    ar(count);
    if (!ar.ok || count > max_reflection_items || count > ar.left / min_item_bytes) return false;
    items.resize(count);
    return true;
}

bool read_resources(DiskReader &ar, std::vector<CgShaderResource> &resources) {
    if (!read_count(ar, resources, 32)) return false;
    for (auto &r : resources) resource_fields(ar, r);
    return ar.ok;
}

void payload(DiskWriter &ar, const CgShaderResult &r) {
    ar(uint32_t(r.refl.stage));
    reflection_fields(ar, r.refl);
    write_words(ar, r.spirv);
    ar(uint32_t(r.resources.size()));
    for (const auto &d : r.resources) resource_fields(ar, d);
    ar(uint32_t(r.pooled.size()));
    for (const auto &d : r.pooled) resource_fields(ar, d);
    ar(uint32_t(r.questions.size()));
    for (const auto &q : r.questions) question_fields(ar, q);
    ar(uint32_t(r.handle_programs.size()));
    for (const auto &words : r.handle_programs) write_words(ar, words);
}

bool restore(DiskReader &ar, CgShaderResult &r, const uint8_t *stage_key) {
    uint32_t stage = 0;
    ar(stage);
    if (stage > CG_SHADER_MESH) return false;
    auto &f = r.refl;
    f.stage = static_cast<CgShaderStage>(stage);
    reflection_fields(ar, f);
    if (std::memcmp(f.key, stage_key, CG_SHADER_KEY_SIZE) || !read_words(ar, r.spirv) ||
        r.spirv.size() < 5 || r.spirv[0] != 0x07230203u ||
        !read_resources(ar, r.resources) || !read_resources(ar, r.pooled) || !read_count(ar, r.questions, 10))
        return false;
    for (auto &q : r.questions) question_fields(ar, q);
    if (!read_count(ar, r.handle_programs, 4)) return false;
    for (auto &words : r.handle_programs) {
        if (!read_words(ar, words)) return false;
        r.handle_program_ptrs.push_back(words.data());
        r.handle_program_sizes.push_back(uint32_t(words.size()));
    }
    if (!ar.ok || ar.left) return false;
    f.resources = r.resources.data(), f.resource_count = uint32_t(r.resources.size());
    f.pooled = r.pooled.data(), f.pooled_count = uint32_t(r.pooled.size());
    f.questions = r.questions.data(), f.question_count = uint32_t(r.questions.size());
    f.handle_programs = r.handle_program_ptrs.data(), f.handle_program_sizes = r.handle_program_sizes.data();
    f.handle_program_count = uint32_t(r.handle_programs.size());
    r.status = CG_SHADER_OK;
    r.has_reflection = true;
    return true;
}

std::string hex(const uint8_t *key) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string name;
    for (size_t i = 0; i < CG_SHADER_KEY_SIZE; i++) {
        name += digits[key[i] >> 4];
        name += digits[key[i] & 15];
    }
    return name;
}

void checksum(const uint8_t *key, const uint8_t *bytes, size_t size, uint8_t *out) {
    Sha256 hash;
    hash.add(key, CG_SHADER_KEY_SIZE);
    hash.add(bytes, size);
    hash.finish(out);
}

CgShaderResult *load(const std::string &path, const uint8_t *key, const uint8_t *stage_key) {
    std::unique_ptr<PlatFile, decltype(&plat_file_close)> file(plat_file_open(path.c_str()), plat_file_close);
    PlatFileId id{};
    if (!file || !plat_file_id(file.get(), &id) || id.size < header_size || id.size > max_entry_size) return nullptr;
    const size_t n = size_t(id.size);
    std::vector<uint8_t> buf(n);
    if (plat_file_pread(file.get(), buf.data(), uint32_t(n), 0) != int64_t(n) ||
        std::memcmp(buf.data(), magic, sizeof magic) ||
        std::memcmp(buf.data() + sizeof magic, key, CG_SHADER_KEY_SIZE)) return nullptr;
    const uint8_t *data = buf.data() + header_size;
    uint8_t sum[CG_SHADER_KEY_SIZE];
    checksum(key, data, n - header_size, sum);
    if (std::memcmp(buf.data() + sizeof magic + CG_SHADER_KEY_SIZE, sum, sizeof sum)) return nullptr;
    auto result = std::make_unique<CgShaderResult>();
    DiskReader reader{data, size_t(n - header_size)};
    return restore(reader, *result, stage_key) ? result.release() : nullptr;
}

bool save(const std::string &path, const uint8_t *key, const CgShaderResult &result) {
    if (result.spirv.size() > max_entry_size / sizeof(uint32_t)) return false;
    DiskWriter ar;
    ar.raw(magic, sizeof magic);
    ar.raw(key, CG_SHADER_KEY_SIZE);
    ar.bytes.resize(header_size);
    payload(ar, result);
    if (ar.bytes.size() > max_entry_size) return false;
    checksum(key, ar.bytes.data() + header_size, ar.bytes.size() - header_size, ar.bytes.data() + sizeof magic + CG_SHADER_KEY_SIZE);
    return plat_file_write_cache(path.c_str(), ar.bytes.data(), ar.bytes.size()) != 0;
}

} // namespace

TranslationCache::TranslationCache(const std::string &cache_dir) {
    if (!cache_dir.empty()) {
        dir = cache_dir + "/translations-v1";
        plat_file_mkdir_p(dir.c_str());
    }
}

CgShaderStatus TranslationCache::translate(const CgShaderCode *code, const CgShaderStageInfo *info,
                                           const CgShaderAnswer *answers, uint32_t count, CgShaderResult **out) {
    uint8_t stage_key[CG_SHADER_KEY_SIZE], key[CG_SHADER_KEY_SIZE];
    std::string path;
    if (out && !dir.empty() && !shader_has_hooks() && cg_shader_key(code, stage_key)) {
        try {
            cg_shader_variant_key(stage_key, info, answers, count, key);
            path = dir + "/" + hex(key) + ".bin";
            const uint64_t start = plat_now_ns();
            if (CgShaderResult *result = load(path, key, stage_key)) {
                result->ns = plat_now_ns() - start;
                *out = result;
                hits.fetch_add(1, std::memory_order_relaxed);
                return CG_SHADER_OK;
            }
            misses.fetch_add(1, std::memory_order_relaxed);
        } catch (const std::bad_alloc &) {
            path.clear();   // the cache is optional
        }
    }
    const CgShaderStatus status = cg_shader_translate(code, info, answers, count, out);
    if (status == CG_SHADER_OK && !path.empty()) {
        try {
            if (save(path, key, **out)) writes.fetch_add(1, std::memory_order_relaxed);
            else write_failures.fetch_add(1, std::memory_order_relaxed);
        } catch (const std::bad_alloc &) {
            write_failures.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return status;
}

} // namespace cg_shader
