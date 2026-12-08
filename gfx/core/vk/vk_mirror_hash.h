// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace cg {

constexpr uint64_t MIRROR_HASH_PAGE = 4096;
uint64_t vk_mirror_page_hash(const void *bytes, size_t size);

}
