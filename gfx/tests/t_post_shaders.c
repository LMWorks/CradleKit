// SPDX-License-Identifier: GPL-3.0-or-later
// The SPIR-V headers are what their sources give: for every shader of gfx/post/spv/manifest.h, the SHA-256 of its
// sources (relative path, NUL, bytes, NUL each, then -D<define> NUL each; gfx/tools/build_shaders.py digest) computed
// now from gfx/post/shaders/ must be the one the manifest and the header's "sources-sha256" line name. A source edited
// without `python3 gfx/tools/build_shaders.py` fails here, on any machine, without the compiler. (Whether the compiler
// gives the same words is `build_shaders.py --check`'s job: it needs the same glslc.)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "post/spv/manifest.h"
#include "t.h"

// ---- SHA-256 (FIPS 180-4)

typedef struct {
    uint32_t h[8];
    uint8_t buf[64];
    uint64_t len;
    size_t n;
} Sha;

static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROR(x, n) ((x) >> (n) | (x) << (32 - (n)))

static void sha_block(Sha *s, const uint8_t *p) {
    uint32_t w[64], a[8];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    memcpy(a, s->h, sizeof a);
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR(a[4], 6) ^ ROR(a[4], 11) ^ ROR(a[4], 25), ch = (a[4] & a[5]) ^ (~a[4] & a[6]);
        uint32_t t1 = a[7] + S1 + ch + K[i] + w[i];
        uint32_t S0 = ROR(a[0], 2) ^ ROR(a[0], 13) ^ ROR(a[0], 22), mj = (a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]);
        memmove(a + 1, a, 7 * sizeof a[0]);
        a[4] += t1;
        a[0] = t1 + S0 + mj;
    }
    for (int i = 0; i < 8; i++) s->h[i] += a[i];
}

static void sha_init(Sha *s) {
    static const uint32_t H[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(s->h, H, sizeof H);
    s->len = 0, s->n = 0;
}

static void sha_add(Sha *s, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    s->len += len;
    while (len) {
        size_t k = 64 - s->n < len ? 64 - s->n : len;
        memcpy(s->buf + s->n, p, k);
        s->n += k, p += k, len -= k;
        if (s->n == 64) sha_block(s, s->buf), s->n = 0;
    }
}

static void sha_hex(Sha *s, char out[65]) {
    uint64_t bits = s->len * 8;
    uint8_t pad = 0x80, zero = 0, lenb[8];
    sha_add(s, &pad, 1);
    while (s->n != 56) sha_add(s, &zero, 1);
    for (int i = 0; i < 8; i++) lenb[i] = (uint8_t)(bits >> (56 - 8 * i));
    sha_add(s, lenb, 8);
    for (int i = 0; i < 8; i++) sprintf(out + 8 * i, "%08x", s->h[i]);
}

// ---- the check

static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = (char *)malloc((size_t)n + 1);
    *len = fread(b, 1, (size_t)n, f);
    b[*len] = 0;
    fclose(f);
    return b;
}

int main(void) {
    // gfx/tests/<this file> -> gfx/post/
    char root[1024];
    snprintf(root, sizeof root, "%s", __FILE__);
    char *slash = strrchr(root, '/');
    if (!slash) slash = strrchr(root, '\\');
    if (!slash) {
        printf("t_post_shaders: skipped: compiled without a path in __FILE__\n");
        return 0;
    }
    strcpy(slash, "/../post/");
    char path[1200];
    snprintf(path, sizeof path, "%sshaders/%s", root, "fsr_easu.comp");
    FILE *probe = fopen(path, "rb");
    if (!probe) {   // (run away from the source tree, e.g. on another machine: nothing to compare)
        printf("t_post_shaders: skipped: no sources at %s\n", path);
        return 0;
    }
    fclose(probe);
    int stale = 0;
    const size_t n = sizeof cg_shader_manifest / sizeof cg_shader_manifest[0];
    for (size_t i = 0; i < n; i++) {
        const CgShaderManifest *m = &cg_shader_manifest[i];
        Sha s;
        sha_init(&s);
        char list[2048];
        snprintf(list, sizeof list, "%s", m->sources);
        int missing = 0;
        for (char *tok = strtok(list, ";"); tok; tok = strtok(NULL, ";")) {
            snprintf(path, sizeof path, "%sshaders/%s", root, tok);
            size_t len;
            char *b = slurp(path, &len);
            if (!b) {
                missing = 1;
                break;
            }
            sha_add(&s, tok, strlen(tok) + 1);
            sha_add(&s, b, len);
            sha_add(&s, "", 1);
            free(b);
        }
        char defs[256];
        snprintf(defs, sizeof defs, "%s", m->defines);
        for (char *tok = strtok(defs, ";"); tok; tok = strtok(NULL, ";")) {
            sha_add(&s, "-D", 2);
            sha_add(&s, tok, strlen(tok) + 1);
        }
        char hex[65];
        sha_hex(&s, hex);
        // the header names the same digest
        snprintf(path, sizeof path, "%sspv/%s_spv.h", root, m->name);
        size_t len;
        char *h = slurp(path, &len);
        char want[80];
        snprintf(want, sizeof want, "// sources-sha256: %s\n", m->sha256);
        int header_ok = h && strstr(h, want);
        free(h);
        if (missing || strcmp(hex, m->sha256) || !header_ok) {
            fprintf(stderr, "t_post_shaders: %s is stale (%s): run python3 gfx/tools/build_shaders.py\n", m->name,
                    missing ? "a source is missing" : !header_ok ? "its header names another digest" : "its sources changed");
            stale++;
        }
        T_CHECK(!missing && !strcmp(hex, m->sha256) && header_ok);
    }
    // the digest itself: FIPS 180-2's "abc"
    Sha s;
    char hex[65];
    sha_init(&s);
    sha_add(&s, "abc", 3);
    sha_hex(&s, hex);
    T_CHECK(!strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    printf("t_post_shaders: %zu SPIR-V headers, %d stale\n", n, stale);
    return T_DONE();
}
