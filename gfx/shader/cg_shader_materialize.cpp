// SPDX-License-Identifier: GPL-3.0-or-later
#include "cg_shader_int.h"

#include <cstring>
#include <spirv/unified1/spirv.hpp11>

namespace cg_shader {
namespace {

using spv::Capability;
using spv::ExecutionMode;
using spv::Op;

constexpr unsigned flush = 1, preserve = 2, signed_zero = 4;

unsigned mode_bit(uint32_t mode) {
    switch (static_cast<ExecutionMode>(mode)) {
    case ExecutionMode::DenormFlushToZero: return flush;
    case ExecutionMode::DenormPreserve: return preserve;
    case ExecutionMode::SignedZeroInfNanPreserve: return signed_zero;
    default: return 0;
    }
}

unsigned capability_bit(uint32_t cap) {
    switch (static_cast<Capability>(cap)) {
    case Capability::DenormFlushToZero: return flush;
    case Capability::DenormPreserve: return preserve;
    case Capability::SignedZeroInfNanPreserve: return signed_zero;
    default: return 0;
    }
}

bool remove_mode(const CgShaderHost &host, unsigned bit, uint32_t width) {
    if (bit == flush) return width == 32 && host.no_denorm_flush32;
    if (bit == preserve) return width == 32 && host.no_denorm_preserve32;
    if (bit == signed_zero)
        return (width == 16 && host.no_signed_zero16) || (width == 32 && host.no_signed_zero32);
    return false;
}

} // namespace

bool materialize(std::vector<uint32_t> &spirv, const CgShaderHost &host) {
    if (spirv.size() < 5 || spirv[0] != spv::MagicNumber) return false;
    unsigned kept_modes = 0, removed_modes = 0;
    for (size_t i = 5; i < spirv.size();) {
        const uint32_t len = spirv[i] >> 16;
        if (!len || len > spirv.size() - i) return false;
        if (static_cast<Op>(spirv[i] & 0xffff) == Op::OpExecutionMode && len >= 3) {
            const unsigned bit = mode_bit(spirv[i + 2]);
            if (bit) {
                if (len != 4) return false;
                if (remove_mode(host, bit, spirv[i + 3])) removed_modes |= bit;
                else kept_modes |= bit;
            }
        }
        i += len;
    }

    size_t out = 5;
    for (size_t i = 5; i < spirv.size();) {
        const uint32_t len = spirv[i] >> 16;
        const auto op = static_cast<Op>(spirv[i] & 0xffff);
        bool omit = false;
        if (op == Op::OpExecutionMode && len == 4)
            omit = remove_mode(host, mode_bit(spirv[i + 2]), spirv[i + 3]);
        else if (op == Op::OpCapability && len == 2)
            omit = (removed_modes & ~kept_modes & capability_bit(spirv[i + 1])) != 0;
        else if (op == Op::OpDecorate && len == 3)
            omit = !host.position_invariant && spirv[i + 2] == uint32_t(spv::Decoration::Invariant);
        if (!omit) {
            if (out != i) std::memmove(spirv.data() + out, spirv.data() + i, len * sizeof(uint32_t));
            out += len;
        }
        i += len;
    }
    spirv.resize(out);
    return true;
}

} // namespace cg_shader
