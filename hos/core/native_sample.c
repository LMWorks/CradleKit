// SPDX-License-Identifier: GPL-3.0-or-later
#include "native_sample.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

enum { TOP_FUNCTIONS = 20, TOP_STACKS = 24 };

typedef struct { uintptr_t pc; unsigned self; } Hit;
typedef struct { uintptr_t pc; size_t self, inclusive; } Function;
typedef struct { const NativeStack *stack; size_t count; } StackCount;

static int by_pc(const void *a, const void *b) {
    const Hit *x = a, *y = b;
    return (x->pc > y->pc) - (x->pc < y->pc);
}

static int by_stack(const void *a, const void *b) {
    const NativeStack *x = *(const NativeStack *const *)a, *y = *(const NativeStack *const *)b;
    if (x->depth != y->depth) return (int)x->depth - (int)y->depth;
    return memcmp(x->pcs, y->pcs, x->depth * sizeof *x->pcs);
}

static void functions(FILE *out, const NativeStack *const *rows, size_t n, Hit *hits,
                      void (*print)(FILE *, uintptr_t)) {
    size_t used = 0;
    for (size_t i = 0; i < n; i++) {
        const NativeStack *row = rows[i];
        for (unsigned j = 0; j < row->depth; j++) {
            // Recursion contributes once per function to inclusive counts.
            unsigned k = 0;
            while (k < j && row->pcs[k] != row->pcs[j]) k++;
            if (k == j) hits[used++] = (Hit){row->pcs[j], j == 0};
        }
    }
    qsort(hits, used, sizeof *hits, by_pc);
    Function top[2][TOP_FUNCTIONS] = {0};
    for (size_t i = 0; i < used;) {
        size_t start = i, self = 0;
        uintptr_t pc = hits[i].pc;
        do { self += hits[i++].self; } while (i < used && hits[i].pc == pc);
        Function f = {pc, self, i - start};
        for (unsigned table = 0; table < 2; table++) {
            size_t value = table ? f.inclusive : f.self;
            for (unsigned j = 0; j < TOP_FUNCTIONS; j++) {
                Function other = top[table][j];
                if (value <= (table ? other.inclusive : other.self)) continue;
                memmove(&top[table][j + 1], &top[table][j], (TOP_FUNCTIONS - j - 1) * sizeof f);
                top[table][j] = f;
                break;
            }
        }
    }
    for (unsigned t = 0; t < 2; t++) {
        fprintf(out, "Top %s functions (samples, share of non-wait samples, function)\n",
                t ? "inclusive" : "self");
        for (unsigned j = 0; j < TOP_FUNCTIONS; j++) {
            Function f = top[t][j];
            size_t value = t ? f.inclusive : f.self;
            if (!value) break;
            fprintf(out, "  %7zu %6.2f%%  ", value, 100.0 * value / n);
            print(out, f.pc);
            fputc('\n', out);
        }
    }
}

static void top_stacks(FILE *out, const NativeStack **rows, size_t n, void (*print)(FILE *, uintptr_t)) {
    qsort(rows, n, sizeof *rows, by_stack);
    StackCount top[TOP_STACKS] = {0};
    for (size_t i = 0; i < n;) {
        size_t start = i++;
        while (i < n && !by_stack(rows + start, rows + i)) i++;
        StackCount f = {rows[start], i - start};
        for (unsigned j = 0; j < TOP_STACKS; j++) {
            if (f.count <= top[j].count) continue;
            memmove(&top[j + 1], &top[j], (TOP_STACKS - j - 1) * sizeof f);
            top[j] = f;
            break;
        }
    }
    fputs("Top stacks (leaf -> root)\n", out);
    for (unsigned j = 0; j < TOP_STACKS && top[j].count; j++) {
        fprintf(out, "  %7zu %6.2f%%  ", top[j].count, 100.0 * top[j].count / n);
        const NativeStack *s = top[j].stack;
        for (unsigned k = 0; k < s->depth; k++) {
            if (k) fputs(" <- ", out);
            print(out, s->pcs[k]);
        }
        fputc('\n', out);
    }
}

static void section(FILE *out, const NativeStack *s, size_t count, const NativeStack **rows, Hit *hits,
                    unsigned role, void (*print)(FILE *, uintptr_t)) {
    size_t n = 0, waits = 0, single = 0, capped = 0;
    for (size_t i = 0; i < count; i++) {
        if (s[i].role != role) continue;
        if (s[i].wait) waits++;
        else {
            rows[n++] = s + i;
            single += s[i].depth == 1;
            capped += s[i].depth == NATIVE_DEPTH;
        }
    }
    static const char *roles[] = {"core submit caller", "Vulkan recorder", "present caller"};
    fprintf(out, "\n%s: %zu non-wait, %zu known wait, %zu leaf-only, %zu depth-limit\n",
            roles[role], n, waits, single, capped);
    if (n) {
        functions(out, rows, n, hits, print);
        top_stacks(out, rows, n, print);
    }
}

int native_report(FILE *out, NativeStack *s, size_t count, uint64_t from, uint64_t window,
                  uintptr_t (*resolve)(uintptr_t), void (*print)(FILE *, uintptr_t)) {
    if (!count) return fputs("No native stacks captured.\n", out) >= 0;
    const NativeStack **rows = malloc(count * sizeof *rows);
    size_t frames = 0;
    unsigned roles = 0;
    for (size_t i = 0; i < count; i++) {
        roles |= 1u << s[i].role;
        if (s[i].wait) continue;
        frames += s[i].depth;
        for (unsigned j = 0; j < s[i].depth; j++) s[i].pcs[j] = resolve(s[i].pcs[j]);
    }
    Hit *hits = malloc((frames ? frames : 1) * sizeof *hits);
    if (!rows || !hits) {
        fputs("Insufficient memory to rank native stacks.\n", out);
        free(hits);
        free(rows);
        return 0;
    }
    fprintf(out, "\nAll sampled frames %" PRIu64 "-%" PRIu64 "\n", s[0].frame, s[count - 1].frame);
    for (unsigned role = 0; role < NATIVE_ROLES; role++)
        if (roles & (1u << role)) section(out, s, count, rows, hits, role, print);
    if (window && (s[0].frame - from) / window != (s[count - 1].frame - from) / window) {
        for (size_t i = 0; i < count;) {
            size_t start = i++;
            uint64_t bucket = (s[start].frame - from) / window;
            while (i < count && (s[i].frame - from) / window == bucket) i++;
            fprintf(out, "\nFrame window %" PRIu64 " (observed %" PRIu64 "-%" PRIu64 ")\n",
                    from + bucket * window, s[start].frame, s[i - 1].frame);
            for (unsigned role = 0; role < NATIVE_ROLES; role++)
                if (roles & (1u << role)) section(out, s + start, i - start, rows, hits, role, print);
        }
    }
    free(hits);
    free(rows);
    return !ferror(out);
}
