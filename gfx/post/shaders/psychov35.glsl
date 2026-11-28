// SPDX-License-Identifier: MIT
// PsychoV35, the scene tone mapper of RenoDX's zelda-oot-oz mod (github.com/clshortfuse/renodx,
// src/games/zelda-oot-oz/scene_tonemap.slangi and src/shaders/tonemap/psychov/test35.hlsl; Copyright (c) 2025 Carlos
// Lopez Jr., MIT: LICENSE-renodx.md beside this file), at the mod's defaults, in GLSL. Ported from Grapnel's reduced
// form (gpu/vk/eden/shader_recompiler/ir_opt/psychov35.h, which Grapnel's tests/test_psychov35.py checks against a
// line-by-line port of RenoDX's path); gfx/tests/ref_post.h has both the reduced form and that port, and
// t_post_consts / t_gpu_post check the three against each other.
//
// In: scene-linear BT.709, 1.0 the paper white. gain: the output midgray's factor (1: the game's). peak: the display's
// peak over the paper white. Out: display-linear BT.709 over the paper white, at most peak in BT.2020 (the exact fit).

const float kPsyReferenceExposure = 1.4827717799416489;   // ACES(0.18) / 0.18, the game's Narkowicz fit
const float kPsyConeExponent = 1.3355037565264822;        // the game's tone slope
const float kPsyHueClip = 0.5;
const float kPsyMinAnchor = 1e-6, kPsyMaxAnchor = 0.95;
// (row-major in psychov35.h; GLSL's mat3 takes columns, hence the transposed literals)
const mat3 kPsyToRatio = mat3(1.51324785, 0.55073221, 0.14901612, 3.64325256, 4.31962362, 0.51444296, 0.39905514,
                              0.68519973, 4.89209648);
const mat3 kPsyToBt2020 = mat3(3.09283412, -0.24194003, -0.05344957, -2.19752558, 1.40626676, 0.03725273, 0.10469146,
                               -0.16432673, 1.01619683);
const mat3 kPsyToBt709 = mat3(5.28169094, -0.65886152, -0.09159885, -4.47806552, 1.86655129, -0.05987826, 0.19637458,
                              -0.20768976, 1.15147711);
const vec3 kPsyLuminance = vec3(0.2126390059, 0.7151686788, 0.0721923154);

float psy_mean(vec3 v) { return (v.x + v.y + v.z) * (1.0 / 3.0); }

vec3 psychov35(vec3 scene, float gain, float peak) {
    // hue clip emulation: half of the bend the game's fit gives hues as it clips them, at the input's luminance
    vec3 u = scene;
    const vec3 m = abs(u);
    const vec3 fit = clamp(m * (m * 2.51 + 0.03) / (m * (m * 2.43 + 0.59) + 0.14), 0.0, 1.0);
    const float fit_min = min(min(fit.x, fit.y), fit.z), fit_range = max(max(fit.x, fit.y), fit.z) - fit_min;
    const bool neutral = fit_range == 0.0;
    const float span = neutral ? 1.0 : fit_range, low = min(min(m.x, m.y), m.z);
    const float wide = max(max(m.x, m.y), m.z) - low;
    vec3 moved = (fit - fit_min) / span * wide + low;
    moved = mix(moved, -moved, lessThan(u, vec3(0.0)));
    if (neutral) moved = u;
    const vec3 bent = (moved - u) * kPsyHueClip + u;
    const float y = dot(kPsyLuminance, u), bent_y = dot(kPsyLuminance, bent);
    if (y > 0.0 && bent_y > 0.0) u = bent * (y / bent_y);

    // the cones' response around the anchors: in at 0.18, out at the game's exposure of 0.18
    const float anchor = clamp(gain * (0.18 * kPsyReferenceExposure) / peak, kPsyMinAnchor, kPsyMaxAnchor);
    const float rest = 1.0 - anchor;
    const float exponent = kPsyConeExponent / rest;
    const float offset = log2(anchor / rest);
    const vec3 ratio = max(kPsyToRatio * u, vec3(0.0));
    // (-inf at a zero cone: response 0, deficit 1. Written out and the exponent bounded, so a driver's fast maths, which
    // need not keep infinities, gives the same: MoltenVK compiles with Metal's fast maths by default)
    const bvec3 lit = greaterThan(ratio, vec3(0.0));
    const vec3 latent = clamp(exponent * log2(max(ratio, vec3(1e-30))) + offset, -120.0, 120.0);
    const vec3 response = mix(vec3(0.0), 1.0 / (1.0 + exp2(-latent)), lit);
    const vec3 deficit = mix(vec3(1.0), 1.0 / (1.0 + exp2(latent)), lit);
    const float response_mean = psy_mean(response), deficit_mean = psy_mean(deficit);
    const vec3 residual = response_mean > 0.5 ? deficit_mean - deficit : response - response_mean;
    const float radius = sqrt(dot(residual, residual));
    vec3 direction = radius > 0.0 ? residual / radius : vec3(0.0);
    // the Mean-A2 midpoint: halfway between the source's direction and the response's
    const vec3 source = ratio - psy_mean(ratio);
    const float source_radius = sqrt(dot(source, source));
    if (source_radius > 0.0 && radius > 0.0) {
        const vec3 middle = source / source_radius + direction;
        const float middle_length = sqrt(dot(middle, middle));
        if (middle_length > 0.0) direction = middle / middle_length;
    }

    // the exact fit into BT.2020 under the peak: the residual scaled down to the nearest face
    const float level = peak * response_mean, headroom = peak * deficit_mean;
    vec3 offset_lms = peak * radius * direction;
    const vec3 target = kPsyToBt2020 * offset_lms;
    float scale = 1.0;
    for (int i = 0; i < 3; i++) {
        if (target[i] > 0.0) scale = min(scale, headroom / target[i]);
        else if (target[i] < 0.0) scale = min(scale, level / -target[i]);
    }
    offset_lms *= scale;
    return max(level + kPsyToBt709 * offset_lms, vec3(0.0));
}
