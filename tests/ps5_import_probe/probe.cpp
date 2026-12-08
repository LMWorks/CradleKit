// SPDX-License-Identifier: GPL-3.0-or-later
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cradlegfx/driver_ps5.h"
#include "driver/driver_int.h"
#include "core/vk/vk_host_import.h"
#include "platform.h"
#include "ps5_import.h"
#include "build_id.h"
#include "store_spv.h"

extern "C" {
#include "ps5_int.h"
}

extern "C" {
PLAT_WIN_DIRTY_TABLE(UINT64_C(1) << 30);
const PlatConfig plat_config = {
    .env_prefix = "CRADLEKIT_IMPORT_PROBE_",
    .app_name = "import-probe",
    .exe_name = "import-probe",
    .ps5_data_dir = "/app0",
    .win_base = UINT64_C(0x4000000000),
    .win_span = UINT64_C(1) << 30,
    .win_dirty_source = PLAT_WIN_SRC_MARKS,
};
}

namespace {

constexpr size_t unit = PS5_UNIT, host_page = 16 << 10, line_bytes = 64;
constexpr size_t source = 64, copy_bytes = 384, store_bytes = 256, fill_bytes = 132;
constexpr unsigned rounds = 8;
constexpr uint64_t ms = 1000000, submit_budget = 500 * ms, run_budget = 10000 * ms;

void log_line(const char *line) {
    char msg[1100];
    snprintf(msg, sizeof msg, "import-probe: %s\n", line);
    sceKernelDebugOutText(0, msg);
}

bool checked(VkResult result, const char *step) {
    cg_drv_log("%s VkResult=%d", step, result);
    return result == VK_SUCCESS;
}

#define CHECK(call) do { if (!checked((call), #call)) return false; } while (0)

struct Context {
    VkInstance instance{};
    VkDevice device{};
    VkQueue queue{};
    VkPhysicalDeviceMemoryProperties memory_props{};
    VkDeviceSize import_align{};
    PFN_vkGetMemoryHostPointerPropertiesEXT host_props{};
    VkCommandPool commands{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkBuffer control{};
    VkDeviceMemory control_mem{};
    void *control_map{};
    VkDescriptorPool descriptors{};
    VkDescriptorSetLayout set_layout{};
    VkDescriptorSet set{};
    VkPipelineLayout layout{};
    VkShaderModule shader{};
    VkPipeline compute{};
    uint64_t deadline{};
    unsigned marker{};

    ~Context();
    bool init();
    bool begin();
    bool submit(const char *phase, unsigned round, VkPipelineStageFlags2 stage, VkAccessFlags2 access,
                const volatile uint8_t *hot = nullptr, uint8_t *sample = nullptr);
};

Context::~Context() {
    if (device) {
        if (compute) vkDestroyPipeline(device, compute, nullptr);
        if (shader) vkDestroyShaderModule(device, shader, nullptr);
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (descriptors) vkDestroyDescriptorPool(device, descriptors, nullptr);
        if (set_layout) vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
        if (control_map) vkUnmapMemory(device, control_mem);
        if (control) vkDestroyBuffer(device, control, nullptr);
        if (control_mem) vkFreeMemory(device, control_mem, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (commands) vkDestroyCommandPool(device, commands, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
}

struct Pattern { uint32_t first_word, seed; };

bool Context::init() {
    const VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "CradleKit PS5 Import Probe", 1,
                                    "CradleKit", 1, VK_API_VERSION_1_3};
    const VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
    CHECK(vkCreateInstance(&ii, nullptr, &instance));
    uint32_t count = 1;
    VkPhysicalDevice physical{};
    CHECK(vkEnumeratePhysicalDevices(instance, &count, &physical));
    if (!count) {
        cg_drv_log("no physical device");
        return false;
    }

    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceDriverProperties driver = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &host};
    VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
    vkGetPhysicalDeviceProperties2(physical, &props);
    import_align = host.minImportedHostPointerAlignment;
    cg_drv_log("device=%s driver=%s (%s) api=%#x import_align=%" PRIu64, props.properties.deviceName,
               driver.driverName, driver.driverInfo, props.properties.apiVersion, import_align);
    if (driver.driverID != VK_DRIVER_ID_MESA_RADV || props.properties.apiVersion < VK_API_VERSION_1_3 ||
        import_align != host_page) {
        cg_drv_log("unexpected driver, Vulkan version or PS5 import alignment");
        return false;
    }
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_props);
    VkPhysicalDeviceSynchronization2Features sync = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
    VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &sync};
    vkGetPhysicalDeviceFeatures2(physical, &features);
    if (!sync.synchronization2) {
        cg_drv_log("synchronization2 unavailable");
        return false;
    }
    uint32_t family_count = 16, family = 0;
    VkQueueFamilyProperties families[16];
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families);
    // Use the universal queue for both transfers and compute.
    const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    while (family < family_count && (families[family].queueFlags & required) != required) ++family;
    if (family == family_count) {
        cg_drv_log("no universal queue");
        return false;
    }
    cg_drv_log("queue family=%u flags=%#x", family, families[family].queueFlags);
    const float priority = 1.f;
    const VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
    const char *ext = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    const VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &sync, 0, 1, &qi, 0, nullptr, 1, &ext};
    CHECK(vkCreateDevice(physical, &di, nullptr, &device));
    host_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(device, "vkGetMemoryHostPointerPropertiesEXT");
    if (!host_props) {
        cg_drv_log("vkGetMemoryHostPointerPropertiesEXT unavailable");
        return false;
    }
    vkGetDeviceQueue(device, family, 0, &queue);

    const VkCommandPoolCreateInfo ci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, family};
    CHECK(vkCreateCommandPool(device, &ci, nullptr, &commands));
    const VkCommandBufferAllocateInfo cb = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commands,
                                            VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    CHECK(vkAllocateCommandBuffers(device, &cb, &cmd));
    const VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    CHECK(vkCreateFence(device, &fi, nullptr, &fence));

    const VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, copy_bytes,
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    CHECK(vkCreateBuffer(device, &bi, nullptr, &control));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, control, &req);
    const uint32_t type = vk_coherent_host_type(memory_props, req.memoryTypeBits);
    if (type == UINT32_MAX) {
        cg_drv_log("control has no coherent memory type, mask=%#x", req.memoryTypeBits);
        return false;
    }
    cg_drv_log("control mask=%#x type=%u flags=%#x", req.memoryTypeBits, type, memory_props.memoryTypes[type].propertyFlags);
    const VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, type};
    CHECK(vkAllocateMemory(device, &ai, nullptr, &control_mem));
    CHECK(vkBindBufferMemory(device, control, control_mem, 0));
    CHECK(vkMapMemory(device, control_mem, 0, VK_WHOLE_SIZE, 0, &control_map));
    memset(control_map, 0xa5, copy_bytes);

    const VkDescriptorSetLayoutBinding binding = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
    const VkDescriptorSetLayoutCreateInfo si = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &binding};
    CHECK(vkCreateDescriptorSetLayout(device, &si, nullptr, &set_layout));
    const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    const VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &pool_size};
    CHECK(vkCreateDescriptorPool(device, &pi, nullptr, &descriptors));
    const VkDescriptorSetAllocateInfo sets = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptors, 1, &set_layout};
    CHECK(vkAllocateDescriptorSets(device, &sets, &set));
    const VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Pattern)};
    const VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout, 1, &push};
    CHECK(vkCreatePipelineLayout(device, &li, nullptr, &layout));
    const VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(store_spv), store_spv};
    CHECK(vkCreateShaderModule(device, &sm, nullptr, &shader));
    const VkPipelineShaderStageCreateInfo cs = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                                 VK_SHADER_STAGE_COMPUTE_BIT, shader, "main"};
    const VkComputePipelineCreateInfo cp = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, cs, layout};
    cg_drv_log("creating compute pipeline");
    CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp, nullptr, &compute));
    return true;
}

bool Context::begin() {
    if (plat_now_ns() >= deadline) {
        cg_drv_log("overall deadline before recording");
        return false;
    }
    CHECK(vkResetCommandPool(device, commands, 0));
    CHECK(vkResetFences(device, 1, &fence));
    const VkResult status = vkGetFenceStatus(device, fence);
    cg_drv_log("fence reset status=%d", status);
    if (status != VK_NOT_READY) return false;
    const VkCommandBufferBeginInfo start = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                             VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(cmd, &start));
    return true;
}

[[noreturn]] void park() {
    cg_drv_log("PARK completion unproven, retaining all GPU objects, pins and backing for operator recovery");
    for (;;) sleep(60);
}

bool Context::submit(const char *phase, unsigned round, VkPipelineStageFlags2 stage, VkAccessFlags2 access,
                     const volatile uint8_t *hot, uint8_t *sample) {
    const VkMemoryBarrier2 host_read = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, stage, access,
                                          VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
    const VkDependencyInfo sync = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &host_read};
    vkCmdPipelineBarrier2(cmd, &sync);
    CHECK(vkEndCommandBuffer(cmd));
    cg_drv_log("round=%u phase=%s submit marker=%u", round, phase, marker + 1);
    const uint64_t start = plat_now_ns();
    if (start >= deadline) {
        cg_drv_log("overall deadline before submit");
        return false;
    }
    const uint64_t limit = deadline - start < submit_budget ? deadline : start + submit_budget;
    const VkCommandBufferSubmitInfo buffer = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 1};
    const VkSubmitInfo2 submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1, &buffer};
    const VkResult queued = vkQueueSubmit2(queue, 1, &submit, fence);
    const uint64_t after_submit = plat_now_ns();
    cg_drv_log("marker=%u submit VkResult=%d elapsed_us=%" PRIu64, marker + 1, queued, (after_submit - start) / 1000);
    if (queued != VK_SUCCESS || after_submit >= limit) park();

    const uint64_t now = plat_now_ns();
    const VkResult waited = vkWaitForFences(device, 1, &fence, VK_TRUE, now < limit ? limit - now : 0);
    const VkResult status = waited == VK_SUCCESS ? vkGetFenceStatus(device, fence) : waited;
    const uint64_t end = plat_now_ns();
    if (waited == VK_SUCCESS && status == VK_SUCCESS && end < limit && hot)
        for (size_t i = 0; i < store_bytes; ++i) sample[i] = hot[i];
    cg_drv_log("round=%u phase=%s marker=%u wait=%d fence=%d elapsed_us=%" PRIu64,
               round, phase, marker + 1, waited, status, (end - start) / 1000);
    if (waited != VK_SUCCESS || status != VK_SUCCESS) park();
    ++marker;
    if (end >= limit) {
        cg_drv_log("completed marker arrived after deadline");
        return false;
    }
    return true;
}

struct GuestRange {
    Context &vk;
    uint64_t base{};
    size_t bytes{};
    bool pinned{};
    bool extra_pin{};
    VkHostImport import{};
    uint64_t payload{}, payload_size{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};

    bool open(size_t offset, size_t size);
    bool close();
};

bool GuestRange::open(size_t offset, size_t size) {
    if (!plat_mem_reserve_in(plat_win_base(), plat_win_limit(), bytes, unit, 1, &base) ||
        !plat_win_commit(base, bytes, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH)) {
        cg_drv_log("reserve/commit failed base=%#" PRIx64, base);
        return false;
    }
    if (!vk_host_import_span(base + offset, size, vk.import_align, import) ||
        import.lo < base || import.lo + import.size > base + bytes) {
        cg_drv_log("invalid rounded import span");
        return false;
    }
    payload = base + offset, payload_size = size;
    const char *why = plat_win_import_hold(import.lo, import.size, payload, payload_size, 0);
    pinned = !why;
    if (why) {
        cg_drv_log("import backing failed span=%#" PRIx64 "+%#" PRIx64 ": %s", import.lo, import.size, why);
        return false;
    }
    extra_pin = !plat_win_import_hold(import.lo, import.size, payload, payload_size, 0);
    if (!extra_pin || plat_win_decommit(payload, 1) || plat_win_protect(payload, 1, PLAT_WIN_R)) {
        cg_drv_log("backing can change while import is live");
        return false;
    }
    memset((void *)(uintptr_t)base, 0xa5, bytes);
    plat_win_mark_range(import.lo, import.size);
    uint64_t marks[64];
    const uint64_t expected = import.size / 4096;
    if (expected > 64 || plat_win_written(import.lo, import.size, marks, 64, 0) != expected ||
        marks[0] != import.lo || plat_win_written(import.lo, import.size, marks, 64, 0)) return false;

    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    why = vk_host_import_buffer(vk.device, vk.memory_props, size, usage, import, buffer, vk.host_props,
                                vkCreateBuffer, vkGetBufferMemoryRequirements);
    const uint32_t flags = import.type == UINT32_MAX ? 0 : vk.memory_props.memoryTypes[import.type].propertyFlags;
    cg_drv_log("RADV host requirements result=%d rejection=%s host_mask=%#x buffer_mask=%#x intersection=%#x "
               "type=%u flags=%#x req_size=%" PRIu64 " req_align=%" PRIu64,
               import.result, why ? why : "none", import.host_bits, import.requirements.memoryTypeBits,
               import.host_bits & import.requirements.memoryTypeBits, import.type, flags,
               import.requirements.size, import.requirements.alignment);
    if (!why) {
        why = vk_host_import_memory(vk.device, false, import, buffer, memory, vkAllocateMemory, vkBindBufferMemory);
        cg_drv_log("RADV import/bind result=%d rejection=%s", import.result, why ? why : "none");
    }
    cg_drv_log("effective=%s", why ? "NONE" : "HOST_POINTER_IMPORT");
    if (why) return false;

    const VkDescriptorBufferInfo desc = {buffer, 0, size};
    const VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, vk.set, 0, 0, 1,
                                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &desc};
    vkUpdateDescriptorSets(vk.device, 1, &write, 0, nullptr);
    return true;
}

bool GuestRange::close() {
    if (buffer) vkDestroyBuffer(vk.device, buffer, nullptr);
    if (memory) vkFreeMemory(vk.device, memory, nullptr);
    if (pinned) plat_win_import_release(import.lo, import.size, payload, payload_size);
    const bool overlap_held = !extra_pin || !plat_win_decommit(payload, 1);
    if (extra_pin) plat_win_import_release(import.lo, import.size, payload, payload_size);
    if (!base) return true;
    const bool reclaimed = !plat_win_gpu_pinned_any(base, bytes) && plat_win_release(base, bytes);
    cg_drv_log("guest cleanup overlap-held=%d released=%d", overlap_held, reclaimed);
    return overlap_held && reclaimed;
}

bool compare(const char *phase, unsigned round, const volatile uint8_t *got, const uint8_t *expected,
             size_t bytes, size_t base_offset = 0) {
    for (size_t i = 0; i < bytes; ++i) {
        const unsigned byte = got[i];
        if (byte == expected[i]) continue;
        cg_drv_log("MISMATCH round=%u phase=%s offset=%#zx expected=%02x got=%02x", round, phase, base_offset + i,
                   (unsigned)expected[i], byte);
        return false;
    }
    return true;
}

uint32_t warm(const volatile uint8_t *guest, size_t first, size_t last) {
    uint32_t checksum = 0;
    for (size_t at = first & ~(line_bytes - 1); at < last; at += line_bytes)
        checksum = checksum * 33 + guest[at];
    return checksum;
}

bool run_rounds(GuestRange &guest, size_t offset, size_t dest, uint32_t seed) {
    Context &vk = guest.vk;
    uint8_t expected[4 * unit];
    memset(expected, 0xa5, guest.bytes);
    uint8_t *const start = (uint8_t *)(uintptr_t)guest.base;
    const size_t target = offset + dest;
    for (unsigned round = 0; round < rounds; ++round) {
        // Every source byte changes on every round.
        for (size_t i = 0; i < copy_bytes; ++i)
            expected[offset + source + i] = (uint8_t)((seed >> (i % 4 * 8)) ^ (i * 73) ^ (round * 29));
        memcpy(start + offset + source, expected + offset + source, copy_bytes);
        if (!vk.begin()) return false;
        const VkBufferCopy copy = {source, 0, copy_bytes};
        vkCmdCopyBuffer(vk.cmd, guest.buffer, vk.control, 1, &copy);
        if (!vk.submit("cpu-to-gpu-copy", round, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT) ||
            !compare("control", round, (const volatile uint8_t *)vk.control_map, expected + offset + source, copy_bytes) ||
            !compare("guest-after-copy", round, start, expected, guest.bytes)) return false;

        if (!vk.begin()) return false;
        const uint32_t value = (seed ^ (0x11223344u * (1 + round)));
        const bool compute = (round & 1) != 0;
        const char *phase = compute ? "gpu-to-cpu-store" : "gpu-to-cpu-fill";
        if (compute) {
            const Pattern pattern = {(uint32_t)(dest / 4), value};
            vkCmdBindPipeline(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.compute);
            vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.layout, 0, 1, &vk.set, 0, nullptr);
            vkCmdPushConstants(vk.cmd, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pattern, &pattern);
            vkCmdDispatch(vk.cmd, 1, 1, 1);
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t word = value ^ (lane * 0x9e3779b9u);
                memcpy(expected + target + 8 * lane, &word, 4);
            }
        } else {
            vkCmdFillBuffer(vk.cmd, guest.buffer, dest, fill_bytes, value);
            for (size_t i = 0; i < fill_bytes; i += 4) memcpy(expected + target + i, &value, 4);
        }

        // Keep the guest lines hot through submit and sample them first after the corresponding fence.
        cg_drv_log("round=%u phase=%s cache-hot checksum=%08x", round, phase, warm(start, target, target + store_bytes));
        uint8_t observed[store_bytes];
        if (!vk.submit(phase, round, compute ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       compute ? VK_ACCESS_2_SHADER_WRITE_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT, start + target, observed) ||
            !compare(phase, round, observed, expected + target, store_bytes, target) ||
            !compare("guest-and-guards", round, start, expected, guest.bytes)) return false;
        cg_drv_log("round=%u verified copy, %s and all guard bytes", round, compute ? "compute" : "fill");
    }
    return true;
}

bool test_range(Context &vk, const char *name, size_t bytes, size_t offset, size_t size, size_t dest, uint32_t seed) {
    cg_drv_log("case=%s start", name);
    GuestRange guest{vk, 0, bytes};
    const bool verified = guest.open(offset, size) && run_rounds(guest, offset, dest, seed);
    const bool cleaned = guest.close();
    cg_drv_log("case=%s %s", name, verified && cleaned ? "PASS" : "FAIL");
    return verified && cleaned;
}

void run(void *result) {
    Context vk;
    if (!vk.init()) return;
    vk.deadline = plat_now_ns() + run_budget;
    // The second import begins inside one unit and ends inside the next. GPU writes straddle their boundary.
    const bool pass = test_range(vk, "whole-unit", 3 * unit, unit, unit, host_page + 4, 0x16d9b751) &&
                      test_range(vk, "neighbor-unit", 4 * unit, 2 * unit - host_page + 64, 2 * host_page - 64,
                                 host_page - 64 - 124, 0x83ca614f);
    if (pass && plat_now_ns() < vk.deadline) {
        cg_drv_log("PASS cases=2 rounds_per_case=%u markers=%u", rounds, vk.marker);
        *(int *)result = 0;
    }
}

} // namespace

int main() {
    cg_driver_log_hook(log_line);
    cg_drv_log("start executable=%s RADV_build=%s RADV_archive_sha256=%s", PROBE_BUILD, RADV_BUILD, RADV_SHA256);
    const char *flush = getenv("RADV_PS5_SUBMIT_CS_FLUSH");
    int result = 1;
    CgApplyReport preset{};
    const char *why = nullptr;
    if (!cg_ps5_region_check() || !plat_win_init(&why) || (flush && strcmp(flush, "1")) ||
        cg_ps5_driver_env_apply(&preset) || preset.failed) {
        cg_drv_log("FAIL startup policy: %s", why ? why : "RADV region or preset");
        return result;
    }
    // The PS5 preset requires a large stack for the RADV compiler.
    PlatThread *thread = plat_thread_new_ex(run, &result, "import probe", 16u << 20);
    if (thread) plat_thread_join(thread);
    else cg_drv_log("could not start probe thread");
    char memory[256];
    ps5_win_report(memory, sizeof memory);
    cg_drv_log("%s", memory);
    cg_drv_log("exit %s", result ? "FAIL" : "PASS");
    return result;
}
