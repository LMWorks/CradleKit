// SPDX-License-Identifier: GPL-3.0-or-later
// The Vulkan back end of the core: not yet.
#include "core_int.h"

namespace cg {
Backend *vk_backend_new(const CgCoreConfig *cfg, const CgCoreHost *host, const char **why) {
    (void)cfg, (void)host;
    if (why) *why = "the Vulkan back end is not built yet";
    return nullptr;
}
}   // namespace cg
