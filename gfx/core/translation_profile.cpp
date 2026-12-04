// SPDX-License-Identifier: GPL-3.0-or-later
#include "translation_profile.h"

#include <cstdlib>
#include <memory>

#include "platform.h"
#include "shader/cg_shader_disk.h"
#include "shader/cg_shader_int.h"

namespace cg {
namespace {

using namespace cg_shader;

constexpr char magic[] = "cradlegfx-translation-profile-1";
constexpr uint32_t max_profile_bytes = 64 << 10;
constexpr uint32_t absent = UINT32_MAX;

} // namespace

bool translation_profile_read(const char *path, TranslationProfile &out) {
    uint64_t size = 0;
    const int64_t expected = plat_file_size(path);
    if (expected < int64_t(sizeof magic + CG_SHADER_KEY_SIZE) || expected > max_profile_bytes) return false;
    std::unique_ptr<uint8_t, decltype(&std::free)> data(plat_file_read(path, &size), std::free);
    if (!data || size != uint64_t(expected) || std::memcmp(data.get(), magic, sizeof magic)) return false;
    const size_t content = size - CG_SHADER_KEY_SIZE;
    Sha256 hash;
    uint8_t digest[CG_SHADER_KEY_SIZE];
    hash.add(data.get(), content);
    hash.finish(digest);
    if (std::memcmp(data.get() + content, digest, sizeof digest)) return false;

    DiskReader ar{data.get() + sizeof magic, content - sizeof magic};
    TranslationProfile profile;
    ar(profile.stamp, profile.policy);
    host_fields(ar, profile.host);
    if (profile.policy & ~translation_policy_mask) return false;
    for (auto key = translation_switches; ar.ok && *key; ++key) {
        uint32_t n = 0;
        ar(n);
        if (!ar.ok) return false;
        if (n == absent) profile.switches.emplace_back();
        else {
            if (n > ar.left || std::memchr(ar.p, 0, n)) return false;
            std::string value(n, '\0');
            ar.raw(value.data(), n);
            profile.switches.push_back(std::move(value));
        }
    }
    if (!ar.ok || ar.left) return false;
    out = std::move(profile);
    return true;
}

bool translation_profile_write(const char *path, const TranslationProfile &profile) {
    DiskWriter ar;
    ar.raw(magic, sizeof magic);
    ar(profile.stamp, profile.policy);
    host_fields(ar, profile.host);
    for (const auto &value : profile.switches) {
        if (!value) ar(absent);
        else {
            if (value->size() > max_profile_bytes) return false;
            ar(uint32_t(value->size()));
            ar.raw(value->data(), value->size());
        }
    }
    Sha256 hash;
    uint8_t digest[CG_SHADER_KEY_SIZE];
    hash.add(ar.bytes.data(), ar.bytes.size());
    hash.finish(digest);
    ar(digest);
    return ar.bytes.size() <= max_profile_bytes && plat_file_write_atomic(path, ar.bytes.data(), ar.bytes.size());
}

} // namespace cg
