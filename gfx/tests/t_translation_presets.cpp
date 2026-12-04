// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/translation_presets.h"
#include "shader/cg_shader_disk.h"
#include "t.h"
#include "translation_caps.h"

int main() {
    using namespace cg;
    using namespace translation_fixtures;

    const struct {
        const char *preset, *device;
        VkTranslationCaps caps;
    } fixtures[] = {
        {"nvidia-ada", "NVIDIA GeForce RTX 4060", nvidia_ada},
        {"nvidia-ada", "NVIDIA GeForce RTX 4060 Laptop GPU", nvidia_ada},
        {"radv-rdna2", "AMD RADV NAVI21", ps5_radv},   // desktop name and the recorded gfx1013 translation capabilities
        {"radv-rdna3", "AMD Radeon RX 7900 XTX (RADV NAVI31)", radv_rdna3},
        {"steam-deck", "AMD Custom GPU 0932 (RADV VANGOGH)", steam_deck},
        {"apple-kosmickrisp", "Apple M4", kosmickrisp},
        {"apple-moltenvk", "Apple M4", moltenvk},
        {"intel-anv-dg2", "Intel(R) Arc(tm) A770 Graphics (DG2)", intel_dg2},
        {"ps5-radv", "PlayStation 5 GPU (RADV NAVI21)", ps5_radv},
    };
    for (const auto &fixture : fixtures) {
        const auto *preset = translation_preset(fixture.preset);
        T_CHECK(preset && preset == translation_preset_for({fixture.caps, fixture.device, {}, {}}));
        if (!preset) continue;
        for (unsigned flags = 0; flags < 4; ++flags) {
            CgCoreConfig cfg{};
            cfg.pipelines = !!(flags & 1);
            cfg.no_standins = !!(flags & 2);
            const auto expected = translation_preset_profile(*preset, cfg);
            auto actual = vk_translation_profile(fixture.caps, cfg);
            actual.switches.resize(expected.switches.size());
            cg_shader::shader_description_stamp(actual.host, actual.switches, actual.stamp);
            const auto differences = translation_profile_differences(expected, actual);
            for (const auto &difference : differences) fprintf(stderr, "%s: %s\n", fixture.preset, difference.c_str());
            T_CHECK(differences.empty());
            T_CHECK(!memcmp(expected.stamp, actual.stamp, CG_SHADER_KEY_SIZE));
        }
    }

    const auto *preset = translation_preset("radv-rdna3");
    const auto expected = translation_preset_profile(*preset, {});
    auto changed = radv_rdna3;
    changed.storage_alignment = 256;
    changed.shader_objects = false;
    auto actual = vk_translation_profile(changed, {});
    actual.switches = expected.switches;
    cg_shader::shader_description_stamp(actual.host, actual.switches, actual.stamp);
    const auto differences = translation_profile_differences(expected, actual);
    T_EQ_U64(differences.size(), 2);
    if (differences.size() == 2) {
        T_CHECK(differences[0] == "storage_alignment 4 -> 256");
        T_CHECK(differences[1] == "pipelines 0 -> 1");
    }
    T_CHECK(memcmp(expected.stamp, actual.stamp, CG_SHADER_KEY_SIZE) != 0);
    T_CHECK(!translation_preset_for({radv_rdna3, "AMD RADV NAVI48", {}, {}}));
    T_CHECK(!translation_preset_for({{}, "llvmpipe", {}, {}}));
    return t_report("t_translation_presets");
}
