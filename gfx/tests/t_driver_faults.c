// SPDX-License-Identifier: GPL-3.0-or-later
// The driver fault list: its lines written and read back, Grapnel's lines read, other builds' lines left out,
// malformed lines counted, the gate (serial and not), the thread's current key, and a file appended to and loaded.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "t.h"
#include "cradlegfx/driver.h"

static void quiet(const char *line) { (void)line; }

int main(void) {
    cg_driver_log_hook(quiet);
    CgDriverId radv = {.vendor = 0x1002, .driver = 0x6800002, .has_build = 1};
    for (int i = 0; i < 16; i++) radv.build[i] = (uint8_t)(0xa0 + i);
    CgDriverId other = radv;
    other.build[15] ^= 1;
    CgDriverId nobuild = radv;
    nobuild.has_build = 0;

    // A line, and the same read back.
    char line[256];
    size_t n = cg_faults_line(&radv, "C0DD5749aa", CG_FAULT_CRASH, "segfault in aco", line, sizeof line);
    T_CHECK(n == strlen(line));
    T_CHECK(!strcmp(line, "1002 06800002 a0a1a2a3a4a5a6a7a8a9aaabacadaeaf crash c0dd5749aa segfault in aco\n"));
    cg_faults_line(&nobuild, "k1", CG_FAULT_SKIP, NULL, line, sizeof line);
    T_CHECK(!strcmp(line, "1002 06800002 * skip k1\n"));
    T_EQ_U64(cg_faults_line(&radv, "has space", CG_FAULT_CRASH, NULL, line, sizeof line), 0);
    T_EQ_U64(cg_faults_line(&radv, "k", CG_FAULT_NONE, NULL, line, sizeof line), 0);
    T_EQ_U64(cg_faults_line(&radv, "k", CG_FAULT_HANG, "two\nlines", line, sizeof line), 0);
    T_CHECK(!strcmp(cg_fault_kind_name(CG_FAULT_TIMEOUT), "timeout") && !*cg_fault_kind_name(CG_FAULT_NONE));

    const char text[] =
        "# a comment\n"
        "\n"
        "1002 06800002 a0a1a2a3a4a5a6a7a8a9aaabacadaeaf crash C0DD5749AA segfault in aco\n"   // this build
        "1002 06800002 a0a1a2a3a4a5a6a7a8a9aaabacadaeae crash 1111 another build\n"          // another build
        "1002 06800002 * hang 2222\n"                                                         // any build of the version
        "1002 06800003 * crash 3333\n"                                                        // another version
        "10de 06800002 * crash 4444\n"                                                        // another vendor
        "1002 06800002 6eaa646d07ea4e43\n"                                                    // Grapnel's line
        "1002 06800002 0\n"                                                                   // Grapnel's, key 0: bad
        "1002 06800002 * melt 5555\n"                                                         // unknown kind: bad
        "1002 06800002 a0a1 crash 6666\n"                                                     // short UUID: bad
        "1002 06800002 * crash\n"                                                             // four tokens: bad
        "  1002\t06800002\t*\ttimeout\t7777  slow  \r\n";                                     // tabs, CRLF
    CgFaultList *l = cg_faults_new(&radv, 1);
    int bad = -1;
    T_EQ_U64(cg_faults_parse(l, text, sizeof text - 1, &bad), 4);
    T_EQ_U64(bad, 4);
    T_EQ_U64(cg_faults_find(l, "c0dd5749aa"), CG_FAULT_CRASH);
    T_EQ_U64(cg_faults_find(l, "C0DD5749AA"), CG_FAULT_CRASH);   // keys compare without case
    T_EQ_U64(cg_faults_find(l, "2222"), CG_FAULT_HANG);
    T_EQ_U64(cg_faults_find(l, "6EAA646D07EA4E43"), CG_FAULT_CRASH);
    T_EQ_U64(cg_faults_find(l, "7777"), CG_FAULT_TIMEOUT);
    T_EQ_U64(cg_faults_find(l, "1111"), CG_FAULT_NONE);
    T_EQ_U64(cg_faults_find(l, "3333"), CG_FAULT_NONE);
    T_EQ_U64(cg_faults_find(l, "4444"), CG_FAULT_NONE);
    T_EQ_U64(cg_faults_count(l), 4);
    // Parsing again adds nothing.
    T_EQ_U64(cg_faults_parse(l, text, sizeof text - 1, NULL), 0);

    // A list without a build UUID takes only the "*" lines (and Grapnel's).
    CgFaultList *nb = cg_faults_new(&nobuild, 0);
    T_EQ_U64(cg_faults_parse(nb, text, sizeof text - 1, NULL), 3);
    T_EQ_U64(cg_faults_find(nb, "c0dd5749aa"), CG_FAULT_NONE);
    cg_faults_free(nb);
    // Nor does another build's list take this build's line.
    CgFaultList *ob = cg_faults_new(&other, 0);
    cg_faults_parse(ob, text, sizeof text - 1, NULL);
    T_EQ_U64(cg_faults_find(ob, "c0dd5749aa"), CG_FAULT_NONE);
    T_EQ_U64(cg_faults_find(ob, "1111"), CG_FAULT_CRASH);
    cg_faults_free(ob);

    // The gate, serial: a program in the driver is BUSY to a second build that will not wait; its fault keeps it out.
    T_CHECK(cg_faults_current() == NULL);
    T_EQ_U64(cg_faults_begin(l, "abcd", 1), CG_GATE_GO);
    T_CHECK(cg_faults_current() && !strcmp(cg_faults_current(), "abcd"));
    T_EQ_U64(cg_faults_begin(l, "ABCD", 0), CG_GATE_BUSY);
    T_EQ_U64(cg_faults_end(l, "abcd", CG_FAULT_CRASH), 1);
    T_CHECK(cg_faults_current() == NULL);
    T_EQ_U64(cg_faults_begin(l, "abcd", 1), CG_GATE_FAULTED);
    T_EQ_U64(cg_faults_begin(l, "c0dd5749aa", 1), CG_GATE_FAULTED);
    T_EQ_U64(cg_faults_begin(l, "beef", 1), CG_GATE_GO);
    T_EQ_U64(cg_faults_end(l, "beef", CG_FAULT_NONE), 0);
    T_EQ_U64(cg_faults_begin(l, "beef", 0), CG_GATE_GO);   // ended well: free again
    cg_faults_end(l, "beef", CG_FAULT_NONE);
    T_EQ_U64(cg_faults_add(l, "abcd", CG_FAULT_HANG), 0);
    T_EQ_U64(cg_faults_add(l, "new1", CG_FAULT_SKIP), 1);
    T_EQ_U64(cg_faults_find(l, "new1"), CG_FAULT_SKIP);
    cg_faults_free(l);

    // Not serial: builds of one program never wait nor are BUSY; the list still keeps faults out.
    CgFaultList *ns = cg_faults_new(&radv, 0);
    T_EQ_U64(cg_faults_begin(ns, "k", 0), CG_GATE_GO);
    T_EQ_U64(cg_faults_begin(ns, "k", 0), CG_GATE_GO);
    cg_faults_end(ns, "k", CG_FAULT_TIMEOUT);
    T_EQ_U64(cg_faults_begin(ns, "k", 0), CG_GATE_FAULTED);
    cg_faults_free(ns);

    // A file: appended to (the header first), loaded back by a fresh list.
    char path[512];
    const char *tmp = getenv("TMPDIR");
    snprintf(path, sizeof path, "%s/cg_t_driver_faults_%u.txt", tmp && *tmp ? tmp : "/tmp", (unsigned)plat_process_id());
    plat_fs_unlink(path);
    cg_faults_line(&radv, "f00d", CG_FAULT_CRASH, "first", line, sizeof line);
    T_CHECK(cg_faults_append(path, line));
    cg_faults_line(&nobuild, "cafe", CG_FAULT_HANG, NULL, line, sizeof line);
    T_CHECK(cg_faults_append(path, line));
    uint64_t sz = 0;
    uint8_t *data = plat_file_read(path, &sz);
    T_CHECK(data && !strncmp((const char *)data, "# cradlegfx driver fault list v1", 32));
    free(data);
    CgFaultList *f = cg_faults_new(&radv, 1);
    T_EQ_U64(cg_faults_load(f, path), 2);
    T_EQ_U64(cg_faults_find(f, "f00d"), CG_FAULT_CRASH);
    T_EQ_U64(cg_faults_find(f, "cafe"), CG_FAULT_HANG);
    plat_fs_unlink(path);
    T_EQ_U64(cg_faults_load(f, path), 0);   // a missing file is no fault
    cg_faults_free(f);
    return T_DONE();
}
