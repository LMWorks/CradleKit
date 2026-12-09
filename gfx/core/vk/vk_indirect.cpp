// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>

#include "vk_int.h"
#include "shaders/indirect_spv.h"

namespace cg {

struct IndirectParams {
    uint32_t offset, stride, words, draws, count_offset, has_count, write_count;
    uint32_t check_index, index_limit, dispatch_x, dispatch_y, dispatch_z;
};

bool vk_indirect_init(Vk *v) {
    if (v->indirect_init) return v->indirect_pipeline != VK_NULL_HANDLE;
    v->indirect_init = true;
    VkDescriptorSetLayoutBinding bindings[3];
    for (uint32_t i = 0; i < 3; ++i)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                           VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 3, bindings};
    if (vkCreateDescriptorSetLayout(v->dev, &set, nullptr, &v->indirect_set) != VK_SUCCESS) return false;
    VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(IndirectParams)};
    VkPipelineLayoutCreateInfo layout = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
                                         &v->indirect_set, 1, &push};
    if (vkCreatePipelineLayout(v->dev, &layout, nullptr, &v->indirect_layout) != VK_SUCCESS) return false;
    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo shader = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(indirect_spv), indirect_spv};
    if (vkCreateShaderModule(v->dev, &shader, nullptr, &mod) != VK_SUCCESS) return false;
    VkPipelineShaderStageCreateInfo stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                              VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
    VkComputePipelineCreateInfo pipeline = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, stage, v->indirect_layout};
    const VkResult result = vk_create_builtin_pipeline(v, "indirect", pipeline, &v->indirect_pipeline);
    if (v->cache_only && result == VK_PIPELINE_COMPILE_REQUIRED)
        vk_log(v, "core: indirect pipeline cache miss (run the offline built-ins prebuild for this driver)");
    vkDestroyShaderModule(v->dev, mod, nullptr);
    return result == VK_SUCCESS;
}

static bool input_range(Vk *v, uint64_t address, uint64_t bytes, VkDescriptorBufferInfo *info, uint32_t *word_offset) {
    const PoolBuf *pool = vk_mem_buf(v, address, bytes);
    if (!pool) return false;
    const uint64_t offset = address - pool->addr, alignment = v->props.limits.minStorageBufferOffsetAlignment;
    const uint64_t start = offset & ~(alignment - 1), prefix = offset - start;
    if ((offset & 3) || prefix + bytes > v->props.limits.maxStorageBufferRange) return false;
    if (v->observe_images) vk_img_observe(v, 1u << IMG_OBS_GPU, address, bytes);
    *word_offset = (uint32_t)(prefix / 4);
    *info = {pool->buf, start, prefix + bytes};
    return true;
}

// Keep scratch alive through the batch fence, including draws resumed in a new command-buffer part.
static VkDescriptorBufferInfo indirect_output(Vk *v, VkDeviceSize bytes) {
    Frame &frame = v->frames[v->cur_frame];
    const VkDeviceSize alignment = v->props.limits.minStorageBufferOffsetAlignment;
    for (auto &b : frame.indirect) {
        const VkDeviceSize offset = (b.used + alignment - 1) & ~(alignment - 1);
        if (offset > b.size || bytes > b.size - offset) continue;
        b.used = offset + bytes;
        return {b.buf, offset, bytes};
    }
    Frame::IndirectBuffer b{};
    b.size = std::max<VkDeviceSize>(65536, bytes), b.used = bytes;
    b.buf = vk_buffer(v, b.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &b.allocation);
    if (b.buf) frame.indirect.push_back(b);
    return {b.buf, 0, bytes};
}

IndirectDraws vk_normalize_indirect(Vk *v, VkCommandBuffer cb, uint64_t args, uint32_t draws, uint32_t stride,
                                   uint32_t bytes, uint64_t count, uint32_t index_limit, bool dispatch) {
    ImportDetailScope timing(v->batch, IF_INDIRECT_NORMALIZE);
    if (v->batch) v->batch->import_count(IF_INDIRECT_CHECKS);
    const uint64_t span = indirect_span(draws, stride, bytes);
    const uint32_t output_stride = std::max(bytes, 12u);
    const bool counted = count && v->has_draw_indirect_count &&
        (bytes < 16 ? !!vkCmdDrawMeshTasksIndirectCountEXT : bytes == 16 ? !!v->draw_indirect_count : !!v->draw_indexed_indirect_count);
    const uint32_t count_bytes = counted ? sizeof(uint32_t) : 0;
    const uint64_t output_bytes = (uint64_t)draws * output_stride + count_bytes;
    if (!span || (draws > 1 && !v->multi_draw_indirect) || draws > v->props.limits.maxDrawIndirectCount ||
        output_bytes > v->props.limits.maxStorageBufferRange || !vk_indirect_init(v)) return {};
    IndirectParams push = {0, (stride ? stride : bytes) / 4, bytes / 4, draws, 0, count != 0, counted};
#ifdef __PROSPERO__
    push.check_index = bytes == sizeof(VkDrawIndexedIndirectCommand);
    push.index_limit = index_limit;
#else
    (void)index_limit;
#endif
    if (dispatch) {
        const auto &limit = v->props.limits.maxComputeWorkGroupCount;
        push.dispatch_x = limit[0], push.dispatch_y = limit[1], push.dispatch_z = limit[2];
    }
    VkDescriptorBufferInfo info[3];
    if (!input_range(v, args, span, &info[0], &push.offset)) return {};
    info[1] = info[0];
    if (count && !input_range(v, count, 4, &info[1], &push.count_offset)) return {};
    info[2] = indirect_output(v, output_bytes);
    if (!info[2].buffer) return {};
    VkWriteDescriptorSet writes[3];
    for (uint32_t i = 0; i < 3; ++i)
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, i, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info[i]};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->indirect_pipeline);
    vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->indirect_layout, 0, 3, writes);
    vkCmdPushConstants(cb, v->indirect_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
    ++v->push_const_gen;
    vkCmdDispatch(cb, std::min((draws + 63) / 64, v->props.limits.maxComputeWorkGroupCount[0]), 1, 1);
    return {info[2].buffer, info[2].offset + count_bytes, draws, output_stride, counted};
}

}   // namespace cg
