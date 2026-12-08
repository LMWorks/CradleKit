// SPDX-License-Identifier: GPL-3.0-or-later
#include "vk_snapshot.h"
#include "vk_int.h"
#include <algorithm>
#include <cstdlib>

namespace cg {

bool GuestSnapshot::plan(std::vector<CgRange> &ranges, size_t budget) {
    std::sort(ranges.begin(), ranges.end(), [](const CgRange &a, const CgRange &b) { return a.addr < b.addr; });
    spans.clear();
    for (const CgRange &r : ranges) {
        if (!r.size) continue;
        if (r.size > UINT64_MAX - r.addr) return false;
        if (!spans.empty() && r.addr <= spans.back().end)
            spans.back().end = std::max(spans.back().end, r.addr + r.size);
        else
            spans.push_back({r.addr, r.addr + r.size, 0});
    }
    size_t size = 0;
    for (Span &s : spans) {
        if (s.end - s.addr > budget - size) return false;
        s.offset = size;
        size += s.end - s.addr;
    }
    bytes.resize(size);
    return true;
}

bool GuestSnapshot::capture() {
    for (const Span &s : spans)
        if (!plat_mem_read(s.addr, bytes.data() + s.offset, s.end - s.addr)) return false;
    return true;
}

const uint8_t *GuestSnapshot::find(uint64_t addr, uint64_t size) const {
    auto it = std::upper_bound(spans.begin(), spans.end(), addr, [](uint64_t a, const Span &s) { return a < s.addr; });
    if (it == spans.begin()) return nullptr;
    const Span &s = *--it;
    return addr < s.end && size <= s.end - addr ? bytes.data() + s.offset + (addr - s.addr) : nullptr;
}

bool GuestSnapshot::overlaps(uint64_t addr, uint64_t size) const {
    if (!size) return false;
    auto it = std::upper_bound(spans.begin(), spans.end(), addr, [](uint64_t a, const Span &s) { return a < s.end; });
    return it != spans.end() && (it->addr <= addr || it->addr - addr < size);
}

const uint8_t *vk_encode_bytes(Vk *v, uint64_t addr, uint64_t size, const PoolBuf *pool) {
    if (!v->encode_bytes)
        return vk_mem_import_cpu(v, vk_mem_import_writer(v, addr, size, pool), IMPORT_WAIT_SNAPSHOT) && vk_mem_readback_cpu(v, addr, size) ? (const uint8_t *)(uintptr_t)addr : nullptr;
    if (const uint8_t *p = v->encode_words->find(addr, size)) return p;
    if (const uint8_t *p = v->encode_bytes->find(addr, size)) return p;
    vk_log(v, "core: missing encode snapshot at %#llx (%llu bytes)", (unsigned long long)addr, (unsigned long long)size);
    std::abort();
}

}
