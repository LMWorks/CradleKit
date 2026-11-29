// SPDX-License-Identifier: GPL-3.0-or-later
// The cooperative matrix order probe (shader.h cg_shader_mma_probe*): which of the host's cooperative matrix elements
// a lane's HMMA.16816.F16 fragment elements are. After Grapnel's gpu/vk/vk_coopmat.cpp (measure_order, build_shader):
// A (16x16), B (16x8) and C (16x8) loaded row major from words 0, 128 and 192, each element's value its position (row *
// columns + column, exact in f16); lane t writes its 8 A elements at 256 + 4t, its 4 B at 384 + 2t, its 4 C at
// 448 + 2t. Each console element is then found among the device's of the same lane: one order for every lane, or
// none (a host whose lanes hold other positions, or another number of elements, finds none).
#include <cstring>
#include <exception>
#include <vector>

#include <sirit/sirit.h>

#include "cradlegfx/shader.h"

namespace {

// The console's fragment positions: lane t (g = t / 4, i = t % 4), element e (two a register, low half first)
void console_a(int t, int e, int& r, int& k) {
    const int g = t / 4, i = t % 4;
    r = g + ((e >> 1) & 1) * 8;
    k = 2 * i + (e & 1) + (e >> 2) * 8;
}
void console_b(int t, int e, int& k, int& n) {
    const int g = t / 4, i = t % 4;
    k = 2 * i + (e & 1) + (e >> 1) * 8;
    n = g;
}
void console_c(int t, int e, int& r, int& n) {
    const int g = t / 4, i = t % 4;
    r = g + (e >> 1) * 8;
    n = 2 * i + (e & 1);
}

uint16_t to_half(int v) {   // (0..255: exact)
    if (v == 0) return 0;
    int e = 0;
    while ((v >> e) > 1) ++e;
    const uint32_t mant = (static_cast<uint32_t>(v) << (10 - e)) & 0x3ff;
    return static_cast<uint16_t>(((e + 15) << 10) | mant);
}
int from_half(uint16_t h) {   // (-1 when not a small integer)
    const int e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (h == 0) return 0;
    if (h & 0x8000 || e < 15 || e > 25) return -1;
    const int v = (1024 + m) >> (25 - e);
    return ((v << (25 - e)) == 1024 + m) ? v : -1;
}

std::vector<uint32_t> build() {
    using namespace Sirit;
    Module m{0x00010600};
    m.AddCapability(spv::Capability::Shader);
    m.AddCapability(spv::Capability::Float16);
    m.AddCapability(spv::Capability::CooperativeMatrixKHR);
    m.AddExtension("SPV_KHR_cooperative_matrix");
    m.AddCapability(spv::Capability::VulkanMemoryModel);
    m.AddExtension("SPV_KHR_vulkan_memory_model");
    m.SetMemoryModel(spv::AddressingModel::Logical, spv::MemoryModel::VulkanKHR);
    const Id void_t = m.TypeVoid();
    const Id u32 = m.TypeUInt(32);
    const Id uvec3 = m.TypeVector(u32, 3);
    const Id f16 = m.TypeFloat(16);
    const Id f16x2 = m.TypeVector(f16, 2);
    const Id runtime = m.TypeRuntimeArray(u32);
    m.Decorate(runtime, spv::Decoration::ArrayStride, 4U);
    const Id block = m.TypeStruct(runtime);
    m.Decorate(block, spv::Decoration::Block);
    m.MemberDecorate(block, 0U, spv::Decoration::Offset, 0U);
    const Id buf = m.AddGlobalVariable(m.TypePointer(spv::StorageClass::StorageBuffer, block), spv::StorageClass::StorageBuffer);
    m.Decorate(buf, spv::Decoration::DescriptorSet, 0U);
    m.Decorate(buf, spv::Decoration::Binding, 0U);
    const Id lid = m.AddGlobalVariable(m.TypePointer(spv::StorageClass::Input, uvec3), spv::StorageClass::Input);
    m.Decorate(lid, spv::Decoration::BuiltIn, spv::BuiltIn::LocalInvocationId);
    const Id u32_ptr = m.TypePointer(spv::StorageClass::StorageBuffer, u32);
    const auto c32 = [&](uint32_t v) { return m.Constant(u32, v); };
    const Id scope = c32(static_cast<uint32_t>(spv::Scope::Subgroup));
    const auto mat = [&](uint32_t r, uint32_t c, spv::CooperativeMatrixUse use) {
        return m.TypeCooperativeMatrixKHR(f16, scope, c32(r), c32(c), c32(static_cast<uint32_t>(use)));
    };
    const Id ta = mat(16, 16, spv::CooperativeMatrixUse::MatrixAKHR);
    const Id tb = mat(16, 8, spv::CooperativeMatrixUse::MatrixBKHR);
    const Id tc = mat(16, 8, spv::CooperativeMatrixUse::MatrixAccumulatorKHR);
    const Id main = m.OpFunction(void_t, spv::FunctionControlMask::MaskNone, m.TypeFunction(void_t));
    m.AddLabel();
    const Id lane = m.OpCompositeExtract(u32, m.OpLoad(uvec3, lid), 0U);
    const auto word_ptr = [&](Id index) { return m.OpAccessChain(u32_ptr, buf, c32(0), index); };
    const auto load = [&](Id type, uint32_t base, uint32_t stride_words) {
        return m.OpCooperativeMatrixLoadKHR(type, word_ptr(c32(base)), c32(0) /* RowMajorKHR */, c32(stride_words));
    };
    const Id a = load(ta, 0, 8), b = load(tb, 128, 4), c = load(tc, 192, 4);
    const auto out = [&](Id matrix, uint32_t base, uint32_t count) {
        const Id at = m.OpIAdd(u32, c32(base), m.OpIMul(u32, lane, c32(count / 2)));
        for (uint32_t w = 0; w < count / 2; w++) {
            const Id pair = m.OpCompositeConstruct(f16x2, m.OpCompositeExtract(f16, matrix, 2 * w),
                                                   m.OpCompositeExtract(f16, matrix, 2 * w + 1));
            m.OpStore(word_ptr(m.OpIAdd(u32, at, c32(w))), m.OpBitcast(u32, pair));
        }
    };
    out(a, 256, 8), out(b, 384, 4), out(c, 448, 4);
    m.OpReturn();
    m.OpFunctionEnd();
    m.AddEntryPoint(spv::ExecutionModel::GLCompute, main, "main", buf, lid);
    m.AddExecutionMode(main, spv::ExecutionMode::LocalSize, 32U, 1U, 1U);
    return m.Assemble();
}

} // namespace

extern "C" size_t cg_shader_mma_probe(uint32_t* spirv, size_t capacity) {
    try {
        const std::vector<uint32_t> code = build();
        if (spirv && capacity >= code.size()) std::memcpy(spirv, code.data(), code.size() * 4);
        return code.size();
    } catch (const std::exception&) {
        return 0;
    }
}

extern "C" void cg_shader_mma_probe_input(uint32_t data[CG_SHADER_MMA_PROBE_WORDS]) {
    std::memset(data, 0, CG_SHADER_MMA_PROBE_WORDS * 4);
    const auto put = [&](uint32_t base, int rows, int cols) {
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c += 2)
                data[base + (r * cols + c) / 2] = to_half(r * cols + c) | (static_cast<uint32_t>(to_half(r * cols + c + 1)) << 16);
    };
    put(0, 16, 16), put(128, 16, 8), put(192, 16, 8);
}

extern "C" int cg_shader_mma_probe_order(const uint32_t data[CG_SHADER_MMA_PROBE_WORDS], CgShaderHost* host) {
    const auto dev_value = [&](uint32_t base, uint32_t words, int t, int j) {
        const uint32_t w = data[base + t * words + j / 2];
        return from_half(static_cast<uint16_t>(j & 1 ? w >> 16 : w & 0xffff));
    };
    uint8_t order_a[8], order_b[4], order_c[4];
    const auto find = [&](uint32_t base, int count, int cols, void (*console)(int, int, int&, int&), uint8_t* order) {
        for (int e = 0; e < count; e++) {
            int found = -1;
            for (int t = 0; t < 32; t++) {
                int r, c;
                console(t, e, r, c);
                int j = 0;
                while (j < count && dev_value(base, count / 2, t, j) != r * cols + c) j++;
                if (j == count || (found >= 0 && j != found)) return false;
                found = j;
            }
            order[e] = static_cast<uint8_t>(found);
        }
        return true;
    };
    if (!find(256, 8, 16, console_a, order_a) || !find(384, 4, 8, console_b, order_b) || !find(448, 4, 8, console_c, order_c)) {
        return 0;
    }
    std::memcpy(host->mma_order_a, order_a, 8);
    std::memcpy(host->mma_order_b, order_b, 4);
    std::memcpy(host->mma_order_c, order_c, 4);
    host->mma_order_given = 1;
    return 1;
}
