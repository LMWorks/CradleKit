// SPDX-License-Identifier: GPL-3.0-or-later
// The SDK's movie library (subsdk0, NintendoSDK_movie): movie::Decoder wraps Android's MediaCodec over NVIDIA's
// hardware decoder. TEMPORARY, until a host H.264 + AAC decoder exists (nxnative dm/host/hle_movie.c has the
// protocol): the host has no decoder, so a Decoder is made without its implementation object, as the SDK leaves it
// when it cannot make one, and every method then answers with the SDK's own "no implementation" status (Configure
// 0x100c, Start 0x2002, the rest 0x1000: each is `ldr x0, [x0, #8]; cbz x0, <status>`). The game sees the movie
// fail and goes on without it.
// Without this, the decoder's ACodec thread allocates its OMX component, finds no nvdrv device and writes through a
// null object (android::RefBase at 0x28, Raging Loop's opening movie, right after the first present).
// The object is {vtable, DecoderImpl *} in every SDK this was read in (7.3.2's subsdk0+0x20da0).
#include <stdint.h>

#include "host.h"

static uint64_t decoder_vtable;   // _ZTVN5movie7DecoderE + 16, the address the SDK's constructor stores
static int told;

// movie::Decoder::Decoder(DecoderType, DecoderOutputFormat, DecoderMode[, int priority]) without its DecoderImpl
static void ov_decoder_ctor(Cpu *c) {
    uint64_t *self = (uint64_t *)arg_p(c, 0);
    uint64_t vt = __atomic_load_n(&decoder_vtable, __ATOMIC_RELAXED);
    if (!vt) {
        uint64_t sym = ldr_symbol("_ZTVN5movie7DecoderE");
        if (!sym) rt_fatal("movie: no movie::Decoder vtable to make a decoder without a host implementation");
        vt = sym + 16;
        __atomic_store_n(&decoder_vtable, vt, __ATOMIC_RELAXED);
    }
    self[0] = vt;
    self[1] = 0;   // no DecoderImpl: every method answers "not available"
    if (!__atomic_fetch_add(&told, 1, __ATOMIC_RELAXED))
        rt_log("movie: no host decoder yet (temporary); decoders are made without an implementation, movies are "
               "skipped (type %u, output format %u)", (unsigned)arg_x(c, 1), (unsigned)arg_x(c, 2));
}

HOST_OVERRIDE("_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi", ov_decoder_ctor);
HOST_OVERRIDE("_ZN5movie7DecoderC2ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi", ov_decoder_ctor);
HOST_OVERRIDE("_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeE", ov_decoder_ctor);
HOST_OVERRIDE("_ZN5movie7DecoderC2ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeE", ov_decoder_ctor);
HOST_OVERRIDE("_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatE", ov_decoder_ctor);
HOST_OVERRIDE("_ZN5movie7DecoderC2ENS_11DecoderTypeENS_19DecoderOutputFormatE", ov_decoder_ctor);
