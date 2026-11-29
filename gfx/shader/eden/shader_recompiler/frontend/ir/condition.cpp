// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <string>

#include <fmt/ranges.h>

#include "shader_recompiler/frontend/ir/condition.h"

namespace Shader::IR {

std::string NameOf(Condition condition) {
    std::string ret;
    if (condition.GetFlowTest() != FlowTest::T) {
        ret = fmt::to_string(condition.GetFlowTest());
    }
    const auto [pred, negated]{condition.GetPred()};
    if (!ret.empty()) {
        ret += '&';
    }
    if (negated) {
        ret += '!';
    }
    if (condition.IsUniform()) {
        ret += 'U';   // (cradlekit) UPn
    }
    ret += fmt::to_string(pred);
    if (condition.HasSecond()) {   // (cradlekit)
        const auto [p2, n2, u2]{condition.GetSecond()};
        ret += fmt::format("&{}{}{}", n2 ? "!" : "", u2 ? "U" : "", p2);
    }
    return ret;
}

} // namespace Shader::IR
