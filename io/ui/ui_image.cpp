// SPDX-License-Identifier: GPL-3.0-or-later
// PNG and JPEG decoding (cio_ui.h) with the vendored stb_image (ui_vendor.cpp has its implementation).
#include "core/cio_internal.h"
#include "cradleio/cio_ui.h"
#include "stb/stb_image.h"

extern "C" uint8_t *cio_image_decode(const void *data, size_t n, int *w, int *h) {
    *w = *h = 0;
    if (!data || n < 8 || n > (64u << 20)) return NULL;
    int comp = 0;
    uint8_t *p = stbi_load_from_memory((const stbi_uc *)data, (int)n, w, h, &comp, 4);
    if (!p) *w = *h = 0;
    return p;
}

extern "C" void cio_image_free(uint8_t *rgba) { stbi_image_free(rgba); }

extern "C" int cio_inflate_raw(const void *in, size_t n, void *out, size_t cap) {
    if (n > (64u << 20) || cap > (64u << 20)) return -1;
    return stbi_zlib_decode_noheader_buffer((char *)out, (int)cap, (const char *)in, (int)n);
}
