// SPDX-License-Identifier: GPL-3.0-or-later
#include "native_sample.h"

#include <stdio.h>
#include <string.h>

static uintptr_t resolve(uintptr_t pc) { return pc & ~(uintptr_t)15; }
static void label(FILE *out, uintptr_t pc) { fprintf(out, "fn%zu", (size_t)pc); }

int main(void) {
    NativeStack rows[] = {
        {.frame = 7081, .pcs = {17, 33, 19}, .depth = 3, .role = NATIVE_CORE},
        {.frame = 7082, .pcs = {22, 39, 20}, .depth = 3, .role = NATIVE_CORE},
        {.frame = 7082, .pcs = {90}, .depth = 1, .role = NATIVE_CORE, .wait = 1},
        {.frame = 7201, .pcs = {52}, .depth = 1, .role = NATIVE_PRESENT},
    };
    FILE *out = tmpfile();
    if (!out || !native_report(out, rows, sizeof rows / sizeof *rows, 7081, 120, resolve, label))
        return 1;
    rewind(out);
    char report[8192] = {};
    fread(report, 1, sizeof report - 1, out);
    fclose(out);
    if (!strstr(report, "core submit caller: 2 non-wait, 1 known wait") ||
        !strstr(report, "present caller: 1 non-wait, 0 known wait") ||
        !strstr(report, "Frame window 7201") || !strstr(report, "2 100.00%  fn16 <- fn32 <- fn16") ||
        !strstr(report, "2 100.00%  fn32") || strstr(report, "3 150.00%") || strstr(report, "fn80")) {
        fputs(report, stderr);
        return 1;
    }
    return 0;
}
