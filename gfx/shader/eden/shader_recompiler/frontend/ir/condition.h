// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <string>
#include <tuple>

#include <fmt/ranges.h>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ir/flow_test.h"
#include "shader_recompiler/frontend/ir/pred.h"

namespace Shader::IR {

class Condition {
public:
    Condition() noexcept = default;

    explicit Condition(FlowTest flow_test_, Pred pred_, bool pred_negated_ = false) noexcept
        : flow_test{static_cast<u8>(flow_test_)}, pred{static_cast<u8>(pred_)},
          pred_negated{pred_negated_ ? u8{1} : u8{0}} {}

    explicit Condition(Pred pred_, bool pred_negated_ = false) noexcept
        : Condition(FlowTest::T, pred_, pred_negated_) {}

    explicit Condition(bool value) : Condition(Pred::PT, !value) {}

    // (cradlekit) a test of an Ampere uniform predicate (UPn, numbered as the Pred): the native front end's guards
    static Condition Uniform(Pred pred_, bool pred_negated_ = false) noexcept {
        Condition c{pred_, pred_negated_};
        if (pred_ != Pred::PT) c.pred_negated |= 2;
        return c;
    }

    // (cradlekit) this condition and another predicate test (a lane or uniform predicate, no flow test): an Ampere
    // branch's guard and its own condition predicate (BRA, EXIT, KILL: bits 87-90)
    [[nodiscard]] Condition And(Condition other) const noexcept {
        Condition c{*this};
        const auto [p, n]{other.GetPred()};
        if (p == Pred::PT && !n) return c;   // (and true)
        if (pred == static_cast<u8>(Pred::PT) && (pred_negated & 1) == 0 && second == NO_SECOND) {
            c = other;   // (true and other)
            c.flow_test = flow_test;
            return c;
        }
        c.second = static_cast<u8>(static_cast<u8>(p) | (n ? 8 : 0) | (other.IsUniform() ? 16 : 0));
        return c;
    }

    [[nodiscard]] bool HasSecond() const noexcept {
        return second != NO_SECOND;
    }
    // The second predicate: index, negated, uniform
    [[nodiscard]] std::tuple<IR::Pred, bool, bool> GetSecond() const noexcept {
        return {static_cast<IR::Pred>(second & 7), (second & 8) != 0, (second & 16) != 0};
    }

    auto operator<=>(const Condition&) const noexcept = default;

    [[nodiscard]] IR::FlowTest GetFlowTest() const noexcept {
        return static_cast<IR::FlowTest>(flow_test);
    }

    [[nodiscard]] std::pair<IR::Pred, bool> GetPred() const noexcept {
        return {static_cast<IR::Pred>(pred), (pred_negated & 1) != 0};
    }

    [[nodiscard]] bool IsUniform() const noexcept {
        return (pred_negated & 2) != 0;
    }

private:
    static constexpr u8 NO_SECOND = 0xff;
    u8 flow_test;
    u8 second{NO_SECOND};   // (cradlekit) And's second predicate
    u8 pred;
    u8 pred_negated;        // (bit 0 negated, bit 1 (cradlekit) uniform)
};

std::string NameOf(Condition condition);

} // namespace Shader::IR

template <>
struct fmt::formatter<Shader::IR::Condition> {
    constexpr auto parse(format_parse_context& ctx) {
        return ctx.begin();
    }
    template <typename FormatContext>
    auto format(const Shader::IR::Condition& cond, FormatContext& ctx) const {
        return fmt::format_to(ctx.out(), "{}", Shader::IR::NameOf(cond));
    }
};
