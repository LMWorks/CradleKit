// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere's uniform datapath as IR variables of their own: the 63 uniform registers (URZ reads zero) and
// the 7 uniform predicates (UPT reads true). The native Ampere front end (frontend/ampere) reads and writes them with
// GetUniformRegister / SetUniformRegister / GetUniformPred / SetUniformPred, which the SSA rewrite replaces as it does
// GPRs and predicates; nothing after it sees them. They are a variable class, not a mapping onto spare GPRs: a pass
// may rely on a value that came from one being warp-uniform where the native code computed it on the uniform datapath.
#pragma once

#include <fmt/ranges.h>

#include "common/common_types.h"

namespace Shader::IR {

enum class UReg : u64 {};
enum class UPred : u64 {};

constexpr size_t NUM_UREGS = 64;   // UR0-UR62 and URZ (63)
constexpr size_t NUM_UPREDS = 8;   // UP0-UP6 and UPT (7)
constexpr UReg URZ{63};
constexpr UPred UPT{7};

[[nodiscard]] constexpr size_t URegIndex(UReg reg) noexcept {
    return static_cast<size_t>(reg);
}

[[nodiscard]] constexpr size_t UPredIndex(UPred pred) noexcept {
    return static_cast<size_t>(pred);
}

} // namespace Shader::IR

template <>
struct fmt::formatter<Shader::IR::UReg> {
    constexpr auto parse(format_parse_context& ctx) {
        return ctx.begin();
    }
    template <typename FormatContext>
    auto format(const Shader::IR::UReg& reg, FormatContext& ctx) const {
        if (reg == Shader::IR::URZ) return fmt::format_to(ctx.out(), "URZ");
        return fmt::format_to(ctx.out(), "UR{}", static_cast<int>(reg));
    }
};

template <>
struct fmt::formatter<Shader::IR::UPred> {
    constexpr auto parse(format_parse_context& ctx) {
        return ctx.begin();
    }
    template <typename FormatContext>
    auto format(const Shader::IR::UPred& pred, FormatContext& ctx) const {
        if (pred == Shader::IR::UPT) return fmt::format_to(ctx.out(), "UPT");
        return fmt::format_to(ctx.out(), "UP{}", static_cast<int>(pred));
    }
};
