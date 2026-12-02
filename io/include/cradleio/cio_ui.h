// SPDX-License-Identifier: GPL-3.0-or-later
// Small user interface pieces of the host (io/ui/): image decoding (PNG and JPEG: the game's icon) and raw deflate.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- images
// A PNG or JPEG file's pixels as RGBA8 rows (w x h), NULL when it is neither or broken. Free with cio_image_free.
uint8_t *cio_image_decode(const void *data, size_t n, int *w, int *h);
void cio_image_free(uint8_t *rgba);
// Raw deflate (no zlib header) into out: the bytes written, -1 when the data is broken or does not fit.
int cio_inflate_raw(const void *in, size_t n, void *out, size_t cap);

#ifdef __cplusplus
}
#endif
