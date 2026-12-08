// SPDX-License-Identifier: GPL-3.0-or-later
#include "vk_mirror_hash.h"

#define XXH_INLINE_ALL
#define XXH_NO_STREAM
#include "../../../third_party/xxhash/xxhash.h"

namespace cg {

uint64_t vk_mirror_page_hash(const void *bytes, size_t size) {
    return XXH3_64bits(bytes, size);
}

}
