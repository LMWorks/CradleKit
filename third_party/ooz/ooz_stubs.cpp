// SPDX-License-Identifier: GPL-3.0-or-later
// Stubs for the LZNA and Bitknit decoders referenced by kraken.cpp. Upstream lzna.cpp and bitknit.cpp carry no
// license notice, so they are omitted and streams of those two formats fail instead of decoding.
#include "ooz_compat.h"

struct LznaState;
struct BitknitState;

int LZNA_DecodeQuantum(byte *, byte *, byte *, const byte *, const byte *, LznaState *) { return -1; }
void LZNA_InitLookup(LznaState *) {}
void BitknitState_Init(BitknitState *) {}
size_t Bitknit_Decode(const byte *, const byte *, byte *, byte *, byte *, BitknitState *) { return (size_t)-1; }
