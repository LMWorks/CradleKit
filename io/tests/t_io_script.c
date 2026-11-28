// SPDX-License-Identifier: GPL-3.0-or-later
// The script parser and scheduler (cio_input.h): lines, players, the two clocks, wait lines, the summary.
#include <string.h>

#include "cradleio/cio_input.h"
#include "t.h"

static int parse(const char *text, CioScriptEv *e) {
    char line[128], err[64];
    strcpy(line, text);
    return cio_script_parse_line(line, e, err, sizeof err);
}

int main(void) {
    CioScriptEv e;
    T_CHECK(parse("120 A 8", &e) == 1 && e.at == 120 && e.hold == 8 && e.bit == CIO_B_A && !e.timed && e.player == 0);
    T_CHECK(parse("p2 30 ZR", &e) == 1 && e.player == 1 && e.hold == 4 && !strcmp(e.text, "p2 ZR"));
    T_CHECK(parse("@1500.5 LSTICK 100 -200 250", &e) == 1 && e.timed && e.at == 1500500 && e.hold == 250000 &&
            e.stick == 1 && e.x == 100 && e.y == -200);
    T_CHECK(parse("# a comment", &e) == 0 && parse("   ", &e) == 0);
    T_CHECK(parse("10 NOPE", &e) == -1);
    T_CHECK(parse("10 RSTICK 5", &e) == -1);
    T_CHECK(parse("60 wait file Stage/Map 2000", &e) == 1 && e.wait == CIO_SCRIPT_WAIT_FILE && !strcmp(e.arg, "Stage/Map") &&
            e.hold == 120);
    T_CHECK(parse("wait world", &e) == 1 && e.wait == CIO_SCRIPT_WAIT_WORLD && e.at == 0 && e.hold == 3600);
    T_CHECK(cio_script_button("PLUS") == CIO_B_PLUS && !strcmp(cio_script_button_name(CIO_B_DOWN), "DOWN"));

    // untimed lines on ticks: applied from at for hold ticks, first poll logs
    CioScriptEv a;
    parse("10 B 3", &a);
    T_CHECK(cio_script_due(&a, 9, -1, 0) == 0);
    T_CHECK(cio_script_due(&a, 10, -1, 0) == 2);
    T_CHECK(cio_script_due(&a, 12, -1, 0) == 1);
    T_CHECK(cio_script_due(&a, 13, -1, 0) == 0);
    // a timed event shorter than a clock step still applies once
    parse("@5 A 1", &a);
    T_CHECK(cio_script_due(&a, 0, -1, 1) == 0);          // before the world clock
    T_CHECK(cio_script_due(&a, 0, 9000, 1) == 2);        // the clock stepped past its whole hold: applied once
    T_CHECK(cio_script_due(&a, 0, 9500, 1) == 0);
    // in a mixed script the untimed lines end where the world clock starts
    parse("100 A 1000", &a);
    T_CHECK(cio_script_due(&a, 150, 0, 1) == 0);

    // a wait line: the lines after it run on clocks shifted to its time when it held
    CioScriptEv ev[3];
    parse("10 wait file X 100", &ev[0]);
    parse("12 A 2", &ev[1]);
    parse("@50 B 10", &ev[2]);
    cio_script_link(ev, 3);
    T_CHECK(ev[1].seg == 0 && ev[2].seg == 0);
    uint64_t t = 30;
    int64_t w = -1;
    T_CHECK(cio_script_clock(ev, 1, &t, &w) == 0);                 // the wait has not held: the line cannot apply
    T_CHECK(cio_script_wait(ev, 0, 12, -1, 0) == 0);               // not met, its 6-tick timeout not reached
    T_CHECK(cio_script_wait(ev, 0, 14, 5000, 1) == 1);             // met at tick 14: the clocks shift by 4 ticks
    t = 16, w = 5000;
    T_CHECK(cio_script_clock(ev, 1, &t, &w) == 1 && t == 12);
    T_CHECK(cio_script_due(&ev[1], t, -1, 0) == 2);
    CioScriptSummary s = cio_script_summary(ev, 3, 16, 5000, 1);
    T_CHECK(s.total == 2 && s.waits == 1 && s.timeouts == 0 && s.landed == 1 && s.pending == 1);
    // a timeout: a bare wait times out from when it was reached
    CioScriptEv tw[1];
    parse("wait file Never 100", &tw[0]);   // 100 ms = 6 ticks
    cio_script_link(tw, 1);
    T_CHECK(cio_script_wait(tw, 0, 50, -1, 0) == 0);
    T_CHECK(cio_script_wait(tw, 0, 55, -1, 0) == 0);
    T_CHECK(cio_script_wait(tw, 0, 56, -1, 0) == 2);
    return T_DONE();
}
