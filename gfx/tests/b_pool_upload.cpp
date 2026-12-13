// SPDX-License-Identifier: GPL-3.0-or-later
// Alternate individual and grouped MIRROR registrations on the same Vulkan device.
#include <cstdio>
#include <vector>

#include "core/vk/vk_int.h"
#include "core_window_stubs.h"

int main() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_MIRROR;
    cfg.guest_pages = 1;
    const char *why = "";
    auto *be = cg::vk_backend_new(&cfg, nullptr, &why);
    if (!be) {
        printf("b_pool_upload: skipped (%s)\n", why);
        return 0;
    }
    auto *v = static_cast<cg::Vk *>(be->self);
    v->lazy_pools = false;
    v->defer_pool_retire = false;   // Release destinations between trials, outside the timed interval.
    v->group_pool_upload = true;
    constexpr unsigned bytes = 16 << 20;
    std::vector<uint8_t> data(bytes + 4096, 0x35);
    const uint64_t base = ((uintptr_t)data.data() + 4095) & ~4095ull;
    printf("b_pool_upload: %s\n", v->props.deviceName);
    puts("pools,round,individual_ms,group_ms");
    for (unsigned n : {2u, 4u, 8u, 16u, 32u}) {
        std::vector<CgRange> ranges;
        for (unsigned i = 0; i < n; ++i) ranges.push_back({base + i * (bytes / n), bytes / n});
        for (unsigned r = 0; r < 22; ++r) {
            double ms[2]{};
            for (unsigned step = 0; step < 2; ++step) {
                unsigned group = (step + r) % 2;
                const auto start = plat_now_ns();
                if (group) {
                    if (cg::vk_mem_pool_add_group(v, ranges.data(), n, CG_POOL_CPU_VISIBLE) != n) return 1;
                } else {
                    for (auto range : ranges) be->pool_add(v, range.addr, range.size, CG_POOL_CPU_VISIBLE, nullptr);
                }
                ms[group] = (plat_now_ns() - start) / 1e6;
                for (auto range : ranges) {
                    const auto *p = cg::vk_mem_find(v, range.addr, range.size);
                    if (!p || !p->buf) return 1;
                    be->pool_remove(v, range.addr, 0);
                }
                if (cg::vk_submit_terminal(v)) return 1;
            }
            if (r >= 2) printf("%u,%u,%.4f,%.4f\n", n, r - 1, ms[0], ms[1]);
        }
    }
    be->destroy(v);
    return 0;
}
