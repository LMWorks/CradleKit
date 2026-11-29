// SPDX-License-Identifier: GPL-3.0-or-later
// Programs of the Vulkan back end: one linked set of shader objects (VK_EXT_shader_object) per program, so the
// pipeline key is the stages and nothing else; every other state is dynamic. Each stage's translation numbers its
// bindings from 0 in descriptor set 0. A pipeline layout may hold only one push-descriptor set, so all stages share set
// 0: each stage's bindings move up by the bindings of the stages before it (a rewrite of its Binding decorations), and
// one push-descriptor set layout is made from every stage's reflection. The stages' compiler constants
// (bank 1) go into a small buffer of the program's. Runs on the core's build thread.
#include <stdio.h>
#include <stdlib.h>

#include "vk_int.h"

namespace cg {

static VkShaderStageFlagBits stage_bit(int s) {
    switch (s) {
    case CG_STAGE_VS: return VK_SHADER_STAGE_VERTEX_BIT;
    case CG_STAGE_FS: return VK_SHADER_STAGE_FRAGMENT_BIT;
    case CG_STAGE_GS: return VK_SHADER_STAGE_GEOMETRY_BIT;
    case CG_STAGE_TCS: return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    case CG_STAGE_TES: return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    default: return VK_SHADER_STAGE_COMPUTE_BIT;
    }
}

// OpDecorate %x DescriptorSet s -> 0, OpDecorate %x Binding b -> b + base
static std::vector<uint32_t> with_binding_base(const uint32_t *w, size_t n, uint32_t base) {
    std::vector<uint32_t> out(w, w + n);
    for (size_t i = 5; i < n;) {
        uint32_t wc = out[i] >> 16, op = out[i] & 0xffff;
        if (!wc) break;
        if (op == 71 && wc == 4 && out[i + 2] == 34) out[i + 3] = 0;           // OpDecorate DescriptorSet
        if (op == 71 && wc == 4 && out[i + 2] == 33) out[i + 3] += base;       // OpDecorate Binding
        i += wc;
    }
    return out;
}

static VkDescriptorType desc_type(uint8_t kind) {
    switch (kind) {
    case CG_SHADER_RES_UNIFORM: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case CG_SHADER_RES_STORAGE: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case CG_SHADER_RES_TEXEL: return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    case CG_SHADER_RES_IMAGE_BUFFER: return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
    case CG_SHADER_RES_TEXTURE: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    default: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
}

int vk_program_build(void *self, Program *p) {
    Vk *v = (Vk *)self;
    VkProg *vp = new VkProg;
    for (int &s : vp->set_of) s = -1;
    static const int order[] = {CG_STAGE_VS, CG_STAGE_TCS, CG_STAGE_TES, CG_STAGE_GS, CG_STAGE_FS, CG_STAGE_CS};
    std::vector<VkDescriptorSetLayout> sets;
    std::vector<VkPushConstantRange> push;
    std::vector<VkDescriptorSetLayoutBinding> bl;
    int nstages = 0;
    uint32_t base = 0;
    for (int s : order) {
        StageBin &b = p->st[s];
        if (!b.present || !b.refl) continue;
        nstages++;
        vp->binding_base[s] = base;
        uint32_t top = 0;
        for (uint32_t i = 0; i < b.refl->resource_count; i++) {
            const CgShaderResource &r = b.refl->resources[i];
            uint32_t cnt = r.count ? r.count : 1;
            bl.push_back({base + r.binding, desc_type(r.kind), cnt, (VkShaderStageFlags)stage_bit(s), nullptr});
            if (r.binding + cnt > top) top = r.binding + cnt;
        }
        if (b.refl->bindings > top) top = b.refl->bindings;
        base += top;
        vp->set_of[s] = 0;
        if (b.refl->push_constant_bytes)
            push.push_back({(VkShaderStageFlags)stage_bit(s), 0, b.refl->push_constant_bytes}), vp->push_bytes = b.refl->push_constant_bytes;
    }
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                          VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, (uint32_t)bl.size(), bl.data()};
    if (vkCreateDescriptorSetLayout(v->dev, &li, nullptr, &vp->set[0])) {
        snprintf(p->why, sizeof p->why, "no descriptor set layout for %zu bindings", bl.size());
        p->be = vp;
        vk_program_release(self, p);
        return 0;
    }
    sets.push_back(vp->set[0]);
    VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, (uint32_t)sets.size(),
                                     sets.data(), (uint32_t)push.size(), push.data()};
    vkCreatePipelineLayout(v->dev, &pl, nullptr, &vp->layout);
    // the shader objects, linked when there is more than one graphics stage
    std::vector<std::vector<uint32_t>> code;
    std::vector<VkShaderCreateInfoEXT> ci;
    std::vector<int> which;
    code.reserve(6);
    for (int k = 0; k < 6; k++) {
        int s = order[k];
        StageBin &b = p->st[s];
        if (!b.present || !b.refl) continue;
        code.push_back(with_binding_base(b.spirv, b.words, vp->binding_base[s]));
        if (const char *dir = getenv("CG_VK_DUMP_SPV")) {   // diagnosis: every stage's SPIR-V as the device gets it
            char path[512];
            snprintf(path, sizeof path, "%s/p%u-s%d.spv", dir, p->id, s);
            if (FILE *f = fopen(path, "wb")) fwrite(code.back().data(), 4, code.back().size(), f), fclose(f);
            snprintf(path, sizeof path, "%s/p%u-s%d.ctl", dir, p->id, s);
            if (FILE *f = fopen(path, "wb")) fwrite(b.control.data(), 1, b.control.size(), f), fclose(f);
            snprintf(path, sizeof path, "%s/p%u-s%d.code", dir, p->id, s);
            if (FILE *f = fopen(path, "wb")) fwrite(b.code.data(), 1, b.code.size(), f), fclose(f);
        }
        VkShaderStageFlags next = 0;
        for (int j = k + 1; j < 5; j++)
            if (p->st[order[j]].present) {
                next = stage_bit(order[j]);
                break;
            }
        VkShaderCreateInfoEXT c = {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
        c.flags = nstages > 1 && s != CG_STAGE_CS ? VK_SHADER_CREATE_LINK_STAGE_BIT_EXT : 0;
        c.stage = stage_bit(s), c.nextStage = next, c.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        c.codeSize = code.back().size() * 4, c.pCode = code.back().data(), c.pName = "main";
        c.setLayoutCount = (uint32_t)sets.size(), c.pSetLayouts = sets.data();
        c.pushConstantRangeCount = (uint32_t)push.size(), c.pPushConstantRanges = push.data();
        ci.push_back(c);
        which.push_back(s);
    }
    if (v->pipe_mode) {   // the pipeline path: modules, made into pipelines per key (vk_pipe.cpp)
        for (size_t i = 0; i < which.size(); i++) {
            VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, ci[i].codeSize,
                                           (const uint32_t *)ci[i].pCode};
            VkResult r = vkCreateShaderModule(v->dev, &mi, nullptr, &vp->mod[which[i]]);
            if (r) {
                snprintf(p->why, sizeof p->why, "vkCreateShaderModule failed (%d)", (int)r);
                p->be = vp;
                vk_program_release(self, p);
                return 0;
            }
            vp->bits[which[i]] = stage_bit(which[i]);
        }
    } else {
        std::vector<VkShaderEXT> out(ci.size());
        VkResult r = ci.empty() ? VK_ERROR_UNKNOWN : vkCreateShadersEXT(v->dev, (uint32_t)ci.size(), ci.data(), nullptr, out.data());
        if (r) {
            snprintf(p->why, sizeof p->why, "vkCreateShadersEXT failed (%d)", (int)r);
            p->be = vp;
            vk_program_release(self, p);
            return 0;
        }
        for (size_t i = 0; i < which.size(); i++) vp->sh[which[i]] = out[i], vp->bits[which[i]] = stage_bit(which[i]);
    }
    // compiler constants
    uint64_t align = v->props.limits.minUniformBufferOffsetAlignment, total = 0;
    for (int s = 0; s < CG_STAGES; s++) {
        vp->c1_off[s] = total;
        if (p->st[s].present && p->st[s].c1_size) total += (p->st[s].c1_size + align - 1) / align * align;
    }
    if (total) {
        vp->c1 = vk_buffer(v, total, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &vp->c1a);
        for (int s = 0; vp->c1 && s < CG_STAGES; s++)
            if (p->st[s].present && p->st[s].c1_size)
                memcpy((uint8_t *)vp->c1a.map + vp->c1_off[s], p->st[s].code.data() + p->st[s].c1_off, p->st[s].c1_size);
    }
    p->be = vp;
    return 1;
}

void vk_program_release(void *self, Program *p) {
    Vk *v = (Vk *)self;
    VkProg *vp = (VkProg *)p->be;
    if (!vp) return;
    if (v->pipes) vk_pipe_free(v);   // (the core is going: its pipelines and their builds go before the modules)
    for (VkShaderEXT s : vp->sh)
        if (s) vkDestroyShaderEXT(v->dev, s, nullptr);
    for (VkShaderModule m : vp->mod)
        if (m) vkDestroyShaderModule(v->dev, m, nullptr);
    for (VkDescriptorSetLayout l : vp->set)
        if (l) vkDestroyDescriptorSetLayout(v->dev, l, nullptr);
    if (vp->layout) vkDestroyPipelineLayout(v->dev, vp->layout, nullptr);
    if (vp->c1) vkDestroyBuffer(v->dev, vp->c1, nullptr), vkFreeMemory(v->dev, vp->c1a.mem, nullptr);
    delete vp;
    p->be = nullptr;
}

}   // namespace cg
