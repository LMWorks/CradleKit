// SPDX-License-Identifier: GPL-3.0-or-later
#include "vk_int.h"
#include "platform_file_map.h"

#include <algorithm>
#include <cstdio>
#ifndef __PROSPERO__
#include <chrono>
#include <filesystem>
#endif

namespace cg {
namespace {

constexpr uint32_t MAX_BYTES = 16u << 20;
constexpr uint32_t MAX_BINARIES = 32;

constexpr uint64_t CACHE_MAGIC = 0x3145484341434b56ull;    // "VKCACHE1"
constexpr uint64_t BINARY_MAGIC = 0x315952414e494256ull;   // "VBINARY1"
constexpr size_t BLOB_HEADER = 2 * sizeof(uint64_t);

uint64_t blob_hash(const std::vector<uint8_t> &bytes) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = BLOB_HEADER; i < bytes.size(); i++) hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    return hash;
}

std::vector<uint8_t> read_blob(const std::string &path, uint64_t magic) {
    std::vector<uint8_t> bytes;
    PlatFile *file = plat_file_open(path.c_str());
    if (!file) return bytes;
    PlatFileId id{};
    if (plat_file_id(file, &id) && id.size > BLOB_HEADER && id.size <= MAX_BYTES + BLOB_HEADER) {
        bytes.resize(size_t(id.size));
        if (plat_file_pread(file, bytes.data(), uint32_t(bytes.size()), 0) != int64_t(bytes.size())) bytes.clear();
    }
    plat_file_close(file);
    if (bytes.empty()) return bytes;
    uint64_t header[2];
    memcpy(header, bytes.data(), sizeof(header));
    if (header[0] != magic || header[1] != blob_hash(bytes)) bytes.clear();
    return bytes;
}

void write_blob(const std::string &path, std::vector<uint8_t> &bytes, uint64_t magic) {
    const uint64_t header[] = {magic, blob_hash(bytes)};
    memcpy(bytes.data(), header, sizeof(header));
    plat_file_write_cache(path.c_str(), bytes.data(), bytes.size());
}

std::string hex_key(const VkPipelineBinaryKeyKHR &key) {
    char text[2 * VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR + 1] = {};
    const char digits[] = "0123456789abcdef";
    for (uint32_t i = 0; i < key.keySize && i < VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR; i++) {
        text[2 * i] = digits[key.key[i] >> 4];
        text[2 * i + 1] = digits[key.key[i] & 15];
    }
    return text;
}

struct Binaries {
    Vk *v;
    VkPipelineBinaryKHR handles[MAX_BINARIES] = {};
    VkPipelineBinaryHandlesInfoKHR list{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};

    explicit Binaries(Vk *device) : v(device) {}
    ~Binaries() {
        for (VkPipelineBinaryKHR handle : handles)
            if (handle) vkDestroyPipelineBinaryKHR(v->dev, handle, nullptr);
    }

    bool make(const VkPipelineBinaryCreateInfoKHR &info, uint32_t n) {
        if (!n && vkCreatePipelineBinariesKHR(v->dev, &info, nullptr, &list) == VK_SUCCESS)
            n = list.pipelineBinaryCount;
        if (!n || n > MAX_BINARIES) return false;
        list.pipelineBinaryCount = n;
        list.pPipelineBinaries = handles;
        return vkCreatePipelineBinariesKHR(v->dev, &info, nullptr, &list) == VK_SUCCESS && list.pipelineBinaryCount == n;
    }
};

bool read_u32(const std::vector<uint8_t> &bytes, size_t &pos, uint32_t &value) {
    if (bytes.size() - pos < sizeof(value)) return false;
    memcpy(&value, bytes.data() + pos, sizeof(value));
    pos += sizeof(value);
    return true;
}

bool load_binaries(Binaries &b, const std::string &path) {
    std::vector<uint8_t> bytes = read_blob(path, BINARY_MAGIC);
    if (bytes.empty()) return false;
    uint32_t count = 0;
    size_t pos = BLOB_HEADER;
    if (!read_u32(bytes, pos, count) || !count || count > MAX_BINARIES) return false;
    VkPipelineBinaryKeyKHR keys[MAX_BINARIES] = {};
    VkPipelineBinaryDataKHR blobs[MAX_BINARIES] = {};
    for (uint32_t i = 0; i < count; i++) {
        uint32_t key_size = 0, size = 0;
        if (!read_u32(bytes, pos, key_size) || !read_u32(bytes, pos, size) ||
            !key_size || key_size > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR ||
            size_t(key_size) + size > bytes.size() - pos) return false;
        keys[i].sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;
        keys[i].keySize = key_size;
        memcpy(keys[i].key, bytes.data() + pos, key_size);
        pos += key_size;
        blobs[i] = {size, bytes.data() + pos};
        pos += size;
    }
    if (pos != bytes.size()) return false;
    VkPipelineBinaryKeysAndDataKHR data{count, keys, blobs};
    VkPipelineBinaryCreateInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR, nullptr, &data};
    return b.make(info, count);
}

void append_u32(std::vector<uint8_t> &bytes, uint32_t value) {
    const auto *p = reinterpret_cast<const uint8_t *>(&value);
    bytes.insert(bytes.end(), p, p + sizeof(value));
}

void save_binaries(Vk *v, VkPipeline pipeline, const std::string &path) {
    Binaries b(v);
    VkPipelineBinaryCreateInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR, nullptr, nullptr, pipeline};
    if (!b.make(info, 0)) return;
    std::vector<uint8_t> bytes(BLOB_HEADER);
    append_u32(bytes, b.list.pipelineBinaryCount);
    for (uint32_t i = 0; i < b.list.pipelineBinaryCount; i++) {
        VkPipelineBinaryDataInfoKHR data{VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR, nullptr, b.handles[i]};
        VkPipelineBinaryKeyKHR key{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
        size_t size = 0;
        if (vkGetPipelineBinaryDataKHR(v->dev, &data, &key, &size, nullptr) ||
            !key.keySize || key.keySize > sizeof(key.key) || !size || size > MAX_BYTES ||
            bytes.size() + 8 + key.keySize + size > MAX_BYTES + BLOB_HEADER) return;
        append_u32(bytes, key.keySize);
        append_u32(bytes, uint32_t(size));
        bytes.insert(bytes.end(), key.key, key.key + key.keySize);
        const size_t start = bytes.size(), expected = size;
        bytes.resize(start + size);
        if (vkGetPipelineBinaryDataKHR(v->dev, &data, &key, &size, bytes.data() + start) || size != expected) return;
    }
    write_blob(path, bytes, BINARY_MAGIC);
}

template <class Info, class Create>
VkResult create_pipeline(Vk *v, const Info &info, Create create, VkPipelineCache cache, VkPipeline *out) {
    auto ci = info;
    if (v->cache_only) ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    const VkResult result = create(v->dev, cache, 1, &ci, nullptr, out);
    if (v->cache_only && result == VK_PIPELINE_COMPILE_REQUIRED)
        vk_log(v, "core: pipeline cache miss (compilation disabled)");
    return result;
}

template <class Info, class Create>
VkResult create_cached(Vk *v, const Info &info, Create create, const std::string &stem, VkPipeline *out, int *hit,
                       bool use_pipeline_binary = true) {
    if (use_pipeline_binary && !v->cache_only && v->pipeline_binary && !v->pipeline_binary_key.empty()) {
        auto query = info;
        VkPipelineCreateInfoKHR wrap{VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR, &query};
        VkPipelineBinaryKeyKHR key{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
        if (vkGetPipelineKeyKHR(v->dev, &wrap, &key) == VK_SUCCESS && key.keySize) {
            const std::string path = stem + "-" + v->pipeline_binary_key + "-" + hex_key(key) + ".vkbin";
            Binaries b(v);
            if (load_binaries(b, path)) {
                auto ci = info;
                VkPipelineBinaryInfoKHR binaries{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR, ci.pNext,
                                                 b.list.pipelineBinaryCount, b.handles};
                ci.pNext = &binaries;
                if (create(v->dev, VK_NULL_HANDLE, 1, &ci, nullptr, out) == VK_SUCCESS) {
                    if (hit) *hit = 1;
                    return VK_SUCCESS;
                }
                // A driver may accept the handles but still require compilation. Use the cache below
                // instead of capturing the same unusable binaries on every run.
            } else {
                auto ci = info;
                VkPipelineCreateFlags2CreateInfoKHR flags{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
                    ci.pNext, VkPipelineCreateFlags2KHR(ci.flags) | VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR};
                ci.flags = 0;
                ci.pNext = &flags;
                if (create(v->dev, VK_NULL_HANDLE, 1, &ci, nullptr, out) == VK_SUCCESS) {
                    save_binaries(v, *out, path);
                    VkReleaseCapturedPipelineDataInfoKHR release{VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR,
                                                                 nullptr, *out};
                    vkReleaseCapturedPipelineDataKHR(v->dev, &release, nullptr);
                    if (hit) *hit = 0;
                    return VK_SUCCESS;
                }
            }
        }
    }

    // One cache per create. No unrelated entries are loaded or retained.
    const std::string path = stem + ".bin";
    VkPipelineCache cache = VK_NULL_HANDLE;
    bool seeded = false;
    {
        const auto bytes = read_blob(path, CACHE_MAGIC);
        VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0,
                                     bytes.empty() ? 0 : bytes.size() - BLOB_HEADER,
                                     bytes.empty() ? nullptr : bytes.data() + BLOB_HEADER};
        if (vkCreatePipelineCache(v->dev, &ci, nullptr, &cache) == VK_SUCCESS) seeded = !bytes.empty();
        else if (!bytes.empty()) {
            ci.initialDataSize = 0;
            ci.pInitialData = nullptr;
            vkCreatePipelineCache(v->dev, &ci, nullptr, &cache);
        }
    }

    const VkResult result = create_pipeline(v, info, create, cache, out);
    if (!cache) return result;
    bool cache_hit = false;
    for (auto *p = static_cast<const VkBaseInStructure *>(info.pNext); p; p = p->pNext) {
        if (p->sType != VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) continue;
        const auto &feedback = *reinterpret_cast<const VkPipelineCreationFeedbackCreateInfo *>(p);
        if (feedback.pPipelineCreationFeedback)
            cache_hit = feedback.pPipelineCreationFeedback->flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;
    }
    if (!v->cache_only && !result && (!seeded || !cache_hit)) {
        if (hit && *hit < 0 && !seeded) *hit = 0;
        size_t size = 0;
        if (!vkGetPipelineCacheData(v->dev, cache, &size, nullptr) && size > 32 && size <= MAX_BYTES) {
            std::vector<uint8_t> bytes(BLOB_HEADER + size);
            if (!vkGetPipelineCacheData(v->dev, cache, &size, bytes.data() + BLOB_HEADER) && size > 32) {
                bytes.resize(BLOB_HEADER + size);
                write_blob(path, bytes, CACHE_MAGIC);
            }
        }
    }
    vkDestroyPipelineCache(v->dev, cache, nullptr);
    return result;
}

std::string program_stem(const Vk *v, const Program *p) {
    return v->pipeline_store + "/" + hex16(p->hash) + "-" + hex16(p->pair_key);
}

constexpr std::string_view STORE_PREFIX = "pipeline-objects-v1-";

#ifndef __PROSPERO__
bool pipeline_store_name(std::string_view name) {
    if (!name.starts_with(STORE_PREFIX)) return false;
    name.remove_prefix(STORE_PREFIX.size());
    // vendor-device-driver-uuid-prefix-stamp (the UUID prefix is eight bytes)
    return name.size() > 50 && name[name.size() - 33] == '-' && name[name.size() - 50] == '-' &&
           std::count(name.begin(), name.end(), '-') == 4 &&
           name.find_first_not_of("0123456789abcdef-") == std::string_view::npos;
}

void prune_pipeline_stores(const std::string &dir, const std::string &active) {
    namespace fs = std::filesystem;
    std::error_code iter_error;
    const auto cutoff = fs::file_time_type::clock::now() - std::chrono::hours(30 * 24);
    const fs::path root(std::u8string(dir.begin(), dir.end()));
    for (fs::directory_iterator it(root, iter_error), end; !iter_error && it != end; it.increment(iter_error)) {
        const auto name = it->path().filename().u8string();
        const std::string_view utf8(reinterpret_cast<const char *>(name.data()), name.size());
        if (utf8 == active || !pipeline_store_name(utf8)) continue;
        std::error_code error;
        if (!fs::is_directory(it->symlink_status(error)) || error) continue;
        const auto modified = it->last_write_time(error);
        if (!error && modified < cutoff) fs::remove_all(it->path(), error);
    }
}

#endif

}   // namespace

void vk_pipeline_store_init(Vk *v) {
    uint8_t stamp[CG_SHADER_KEY_SIZE];
    cg_shader_stamp(stamp);
    const std::string name = std::string(STORE_PREFIX) + v->device_id + "-" + hex16(stamp);
    v->pipeline_store = std::string(v->cfg->cache_dir) + "/" + name;
    plat_file_mkdir_p(v->pipeline_store.c_str());
    plat_file_atomic_cleanup_dir(v->pipeline_store.c_str());
    if (!v->cache_only) {
        // Refresh the directory even if all this run's pipeline creates hit the cache.
        plat_file_write_cache((v->pipeline_store + "/last-used").c_str(), "1", 1);
#ifndef __PROSPERO__
        prune_pipeline_stores(v->cfg->cache_dir, name);
#endif
    }


    if (!v->pipeline_binary) return;
    if (!vkGetPipelineKeyKHR || !vkCreatePipelineBinariesKHR || !vkGetPipelineBinaryDataKHR ||
        !vkDestroyPipelineBinaryKHR || !vkReleaseCapturedPipelineDataKHR) {
        v->pipeline_binary = false;
        return;
    }
    VkPipelineBinaryKeyKHR key{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    if (vkGetPipelineKeyKHR(v->dev, nullptr, &key) == VK_SUCCESS) v->pipeline_binary_key = hex_key(key);
}

VkResult vk_create_cached_pipeline(Vk *v, const Program *p, const VkGraphicsPipelineCreateInfo &ci,
                                   const PipeDesc &desc, VkPipeline *out, int *hit) {
    if (!v->residency) return create_pipeline(v, ci, vkCreateGraphicsPipelines, v->pcache, out);
    PipeDesc stable = desc;
    stable.program = 0;
    char suffix[24];
    snprintf(suffix, sizeof suffix, "-g%016llx", (unsigned long long)pipe_hash(stable));
    return create_cached(v, ci, vkCreateGraphicsPipelines, program_stem(v, p) + suffix, out, hit);
}

VkResult vk_create_cached_pipeline(Vk *v, const Program *p, const VkComputePipelineCreateInfo &ci,
                                   unsigned variant, VkPipeline *out) {
    if (v->pipeline_store.empty()) return create_pipeline(v, ci, vkCreateComputePipelines, v->pcache, out);
    // A per-pipeline cache also covers compute pipelines that need several driver binaries.
    VkPipelineCreationFeedback feedback{};
    VkPipelineCreationFeedbackCreateInfo fbi{VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
                                             ci.pNext, &feedback, 0, nullptr};
    auto info = ci;
    info.pNext = &fbi;
    return create_cached(v, info, vkCreateComputePipelines, program_stem(v, p) + "-c" + std::to_string(variant),
                         out, nullptr, v->residency);
}

VkResult vk_create_builtin_pipeline(Vk *v, const char *name, const VkComputePipelineCreateInfo &info,
                                    VkPipeline *out) {
    auto ci = info;
    if (v->cache_only) ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    // Cache-only creation uses the same Vulkan pipeline cache blob as the offline build.
    if (!v->pipeline_store.empty())
        return create_cached(v, ci, vkCreateComputePipelines, v->pipeline_store + "/builtin-" + name, out, nullptr, false);
    return vkCreateComputePipelines(v->dev, v->pcache, 1, &ci, nullptr, out);
}

}   // namespace cg
