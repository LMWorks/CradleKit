// SPDX-License-Identifier: GPL-3.0-or-later
// Host ranges and counters owned by the sampler, with no guest-side locks.
#include "hot_sample.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

static int by_host(const void *lhs, const void *rhs) {
    uintptr_t a = ((const HotRange *)lhs)->begin, b = ((const HotRange *)rhs)->begin;
    return (a > b) - (a < b);
}

int hot_map_init(HotSample *s, const RtModule *mods, int count, uintptr_t (*end_of)(uintptr_t)) {
    size_t n = 0;
    for (int i = 0; i < count; i++) {
        if (mods[i].count > SIZE_MAX / sizeof(HotRange) - n) return 0;
        n += (size_t)mods[i].count;
    }
    if (!n || !(s->ranges = calloc(n, sizeof *s->ranges))) return 0;
    s->entries = n;
    n = 0;
    for (int i = 0; i < count; i++)
        for (uint64_t j = 0; j < mods[i].count; j++)
            s->ranges[n++] = (HotRange){.begin = (uintptr_t)mods[i].fns[j], .guest = mods[i].addrs[j], .mod = &mods[i]};
    qsort(s->ranges, n, sizeof *s->ranges, by_host);
    for (size_t i = 0; i < n;) {
        HotRange r = s->ranges[i++];
        if (i < n && r.begin == s->ranges[i].begin) {
            // Identical code folding makes every alias at this address ambiguous. Keep a boundary for its neighbours.
            s->aliases++;
            while (i < n && r.begin == s->ranges[i].begin) i++, s->aliases++;
            r.mod = NULL;
        }
        uintptr_t end = r.mod ? end_of(r.begin) : 0;
        if (i < n && end > s->ranges[i].begin) end = s->ranges[i].begin;
        if (end > r.begin) s->with_extent++;
        r.end = end > r.begin ? end : r.begin + 1;
        s->ranges[s->count++] = r;
    }
    return 1;
}

static HotRange *lookup(const HotSample *s, uintptr_t pc) {
    size_t lo = 0, hi = s->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (pc < s->ranges[mid].begin) hi = mid;
        else lo = mid + 1;
    }
    if (!lo) return NULL;
    HotRange *r = &s->ranges[lo - 1];
    return r->mod && pc < r->end ? r : NULL;
}

void hot_record(HotSample *s, int role, const uintptr_t *pcs, size_t n, int category) {
    HotRange *seen[HOT_DEPTH];
    size_t used = 0;
    if (category != HOT_WAIT && n && n <= HOT_DEPTH) {
        for (size_t i = 0; i < n; i++) {
            HotRange *r = lookup(s, pcs[i]);
            if (!r) continue;
            if (i == 0) {
                category = HOT_LIFTED;
                r->exclusive[role]++;
            }
            size_t j = 0;
            while (j < used && seen[j] != r) j++;
            if (j == used) {
                seen[used++] = r;
                r->inclusive[role]++;
            }
        }
    }
    s->samples[role][category]++;
}

enum { TOP = 30 };
typedef struct { const HotRange *range; uint64_t count; } HotRank;

static void rank(FILE *out, const HotSample *s, int role, int inclusive) {
    HotRank top[TOP] = {0};
    for (size_t i = 0; i < s->count; i++) {
        const HotRange *r = &s->ranges[i];
        uint64_t n = inclusive ? r->inclusive[role] : r->exclusive[role];
        if (!n || n <= top[TOP - 1].count) continue;
        int j = TOP - 1;
        while (j && n > top[j - 1].count) {
            top[j] = top[j - 1];
            j--;
        }
        top[j] = (HotRank){r, n};
    }
    fprintf(out, "  %s top %d (samples, guest address, module offset)\n", inclusive ? "inclusive" : "exclusive", TOP);
    for (int i = 0; i < TOP && top[i].count; i++) {
        const HotRange *r = top[i].range;
        fprintf(out, "  %8" PRIu64 "  0x%" PRIx64 "  %s+0x%" PRIx64 "\n", top[i].count, r->guest, r->mod->name,
                r->guest - r->mod->base);
    }
}

int hot_report(FILE *out, const HotSample *s, const char *reason) {
    static const char *roles[] = {"game", "render/submit", "audio", "workers"};
    static const char *classes[] = {"lifted", "runtime/image-unmapped", "wait", "other image/unknown"};
    fprintf(out, "CradleKit hot samples v1 (%s)\n", reason);
    fprintf(out, "from_frame=%" PRIu64 " first_frame=%" PRIu64 " last_frame=%" PRIu64 " seconds=%" PRIu64
            " interval_us=%" PRIu64 "\n", s->from_frame, s->first_frame, s->last_frame, s->seconds, s->interval_us);
    fprintf(out, "rounds=%" PRIu64 " elapsed_ms=%.3f suspend_attempt_ms=%.3f max_suspend_attempt_us=%.3f"
            " failed=%" PRIu64 " already_suspended=%" PRIu64 " registration_failures=%" PRIu64 "\n",
            s->rounds, s->elapsed_ns / 1e6, s->stop_ns / 1e6, s->max_stop_ns / 1e3, s->failures, s->pre_suspended,
            s->targets_dropped);
    uint64_t attempts = s->failures + s->pre_suspended;
    for (int r = 0; r < HOT_ROLES; r++)
        for (int k = 0; k < HOT_CLASSES; k++) attempts += s->samples[r][k];
    fprintf(out, "attempts=%" PRIu64 " rounds_per_second=%.1f mean_suspend_attempt_us=%.3f\n", attempts,
            s->elapsed_ns ? 1e9 * s->rounds / s->elapsed_ns : 0.0, attempts ? s->stop_ns / (1e3 * attempts) : 0.0);
    fprintf(out, "lifted_entries=%zu with_unwind_extent=%zu ambiguous_entries=%zu\n", s->entries, s->with_extent, s->aliases);
    fputs("Shares use successful observations, including waits. Waits are excluded from rankings.\n"
          "Inclusive counts each guest function at most once per stack. SIMD inlines are charged to their caller.\n"
          "Out-of-line SIMD and lifted code without a known range may be in runtime/image-unmapped.\n", out);
    for (int r = 0; r < HOT_ROLES; r++) {
        uint64_t total = 0;
        for (int k = 0; k < HOT_CLASSES; k++) total += s->samples[r][k];
        fprintf(out, "\n%s  total=%" PRIu64 "\n", roles[r], total);
        for (int k = 0; k < HOT_CLASSES; k++)
            fprintf(out, "  %s  %" PRIu64 " (%.2f%%)\n", classes[k], s->samples[r][k],
                    total ? 100.0 * s->samples[r][k] / total : 0.0);
        rank(out, s, r, 0);
        rank(out, s, r, 1);
    }
    fputs("\nObserved lifted functions (module offset, exclusive samples, inclusive samples)\n", out);
    for (size_t i = 0; i < s->count; i++) {
        const HotRange *r = &s->ranges[i];
        uint64_t exclusive = 0, inclusive = 0;
        for (int role = 0; role < HOT_ROLES; role++) {
            exclusive += r->exclusive[role];
            inclusive += r->inclusive[role];
        }
        if (inclusive)
            fprintf(out, "%s+0x%" PRIx64 " %" PRIu64 " %" PRIu64 "\n",
                    r->mod->name, r->guest - r->mod->base, exclusive, inclusive);
    }
    return !ferror(out);
}

char *hot_coverage_text(const RtModule *mods, const char *const *build_ids, int nmods, const uint64_t *counts,
                        uint64_t dropped, size_t *size, size_t *functions) {
    size_t cap = 128, slot = 0;
    *functions = 0;
    for (int i = 0; i < nmods; i++) {
        const size_t name = strlen(mods[i].name);
        cap += name + 78;   // build ID header, name and 64 hex digits
        for (uint64_t j = 0; j < mods[i].count; j++, slot++) {
            if (!counts[slot]) continue;
            if (name + 41 > SIZE_MAX - cap) return NULL;
            cap += name + 41;   // +0x, offset, space, count, newline
            (*functions)++;
        }
    }
    char *out = malloc(cap);
    if (!out) return NULL;
    *size = snprintf(out, cap, "# CradleKit MIRROR coverage v2\n# unmapped=%" PRIu64 " dropped=%" PRIu64 "\n",
                     counts[slot], dropped);
    for (int i = 0; i < nmods; i++)
        *size += snprintf(out + *size, cap - *size, "# build-id %s %s\n", mods[i].name, build_ids[i]);
    slot = 0;
    for (int i = 0; i < nmods; i++)
        for (uint64_t j = 0; j < mods[i].count; j++, slot++)
            if (counts[slot])
                *size += snprintf(out + *size, cap - *size, "%s+0x%" PRIx64 " %" PRIu64 "\n",
                                  mods[i].name, mods[i].addrs[j] - mods[i].base, counts[slot]);
    return out;
}
