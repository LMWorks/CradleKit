// What kraken.cpp (ooz, GPL-3.0-or-later) took from "stdafx.h" and the Windows headers, for the compilers the
// runtime uses: llvm-mingw (Windows builds, <intrin.h> has the MSVC intrinsics) and clang/gcc on Linux, where the
// intrinsics kraken.cpp calls by their MSVC names are defined here with builtins. Written for this project; ooz's own
// stdafx.h is not used.
#pragma once

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned char byte;
typedef unsigned char uint8;
typedef unsigned int uint32;
typedef uint64_t uint64;
typedef int64_t int64;
typedef signed int int32;
typedef unsigned short uint16;
typedef signed short int16;
typedef unsigned int uint;

#if defined(_WIN32)
#include <intrin.h>
#else
#if defined(__x86_64__) || defined(__i386__)
#include <emmintrin.h>
#elif defined(__aarch64__)
// The SSE2 intrinsics kraken.cpp calls, on NEON (AArch64: Linux and macOS): one 16-byte vector type stands for
// __m128i and __m128 (kraken.cpp casts between them only to store a half), __m64 for a stored half.
#include <arm_neon.h>
typedef uint8x16_t __m128i;
typedef uint8x16_t __m128;
typedef uint64_t __m64;
#define _MM_HINT_T0 0
#define _mm_prefetch(p, hint) __builtin_prefetch((p))
#define _mm_castsi128_ps(v) (v)
static inline __m128i _mm_loadu_si128(const __m128i *p) { return vld1q_u8((const uint8_t *)p); }
static inline void _mm_storeu_si128(__m128i *p, __m128i v) { vst1q_u8((uint8_t *)p, v); }
static inline __m128i _mm_loadl_epi64(const __m128i *p) { return vcombine_u8(vld1_u8((const uint8_t *)p), vdup_n_u8(0)); }
static inline void _mm_storel_epi64(__m128i *p, __m128i v) { vst1_u8((uint8_t *)p, vget_low_u8(v)); }
static inline void _mm_storeh_pi(__m64 *p, __m128 v) { vst1_u8((uint8_t *)p, vget_high_u8(v)); }
static inline __m128i _mm_set1_epi8(char x) { return vdupq_n_u8((uint8_t)x); }
static inline __m128i _mm_set1_epi32(int x) { return vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)x)); }
static inline __m128i _mm_add_epi8(__m128i a, __m128i b) { return vaddq_u8(a, b); }
static inline __m128i _mm_sub_epi8(__m128i a, __m128i b) { return vsubq_u8(a, b); }
static inline __m128i _mm_and_si128(__m128i a, __m128i b) { return vandq_u8(a, b); }
static inline __m128i _mm_xor_si128(__m128i a, __m128i b) { return veorq_u8(a, b); }
static inline __m128i _mm_max_epu8(__m128i a, __m128i b) { return vmaxq_u8(a, b); }
static inline __m128i _mm_cmpeq_epi8(__m128i a, __m128i b) { return vceqq_u8(a, b); }
static inline __m128i _mm_unpacklo_epi8(__m128i a, __m128i b) { return vzip1q_u8(a, b); }
static inline __m128i _mm_unpackhi_epi8(__m128i a, __m128i b) { return vzip2q_u8(a, b); }
static inline __m128i _mm_srli_epi16(__m128i v, unsigned n) {   // a logical shift: a negative count shifts right
    return n > 15 ? vdupq_n_u8(0) : vreinterpretq_u8_u16(vshlq_u16(vreinterpretq_u16_u8(v), vdupq_n_s16(-(int16_t)n)));
}
// The whole vector n bytes towards the higher addresses, zeros shifted in (n a constant, as SSE2's)
#define _mm_slli_si128(v, n) vextq_u8(vdupq_n_u8(0), (v), 16 - (n))
static inline __m128i _mm_shuffle_epi32(__m128i v, int imm) {
    uint32_t t[4], r[4];
    vst1q_u32(t, vreinterpretq_u32_u8(v));
    for (int i = 0; i < 4; i++) r[i] = t[(imm >> (2 * i)) & 3];
    return vreinterpretq_u8_u32(vld1q_u32(r));
}
static inline int _mm_movemask_epi8(__m128i v) {   // the top bit of each byte, byte i to bit i
    static const uint8_t w[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t b = vmulq_u8(vshrq_n_u8(v, 7), vld1q_u8(w));
    return (int)vaddv_u8(vget_low_u8(b)) | (int)vaddv_u8(vget_high_u8(b)) << 8;
}
#else
#error "ooz_compat.h: no SSE2 or NEON"
#endif

// MSVC's unsigned long is 32 bits, Linux's is 64: the mask stays 32 bits, the index is stored as unsigned long
static inline unsigned char _BitScanReverse(unsigned long *index, uint32_t mask) {
    if (!mask) return 0;
    *index = 31 - __builtin_clz(mask);
    return 1;
}
static inline unsigned char _BitScanForward(unsigned long *index, uint32_t mask) {
    if (!mask) return 0;
    *index = __builtin_ctz(mask);
    return 1;
}
static inline uint32_t _rotl(uint32_t v, int n) { return (v << (n & 31)) | (v >> ((32 - n) & 31)); }
static inline unsigned short _byteswap_ushort(unsigned short v) { return __builtin_bswap16(v); }
#define _byteswap_ulong(v) ((uint32_t)__builtin_bswap32((uint32_t)(v)))
#define _byteswap_uint64(v) ((uint64_t)__builtin_bswap64((uint64_t)(v)))
#define __forceinline inline __attribute__((always_inline))
#endif
