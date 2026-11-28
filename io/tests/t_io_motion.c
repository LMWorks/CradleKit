// SPDX-License-Identifier: GPL-3.0-or-later
// The six-axis fusion (cio_input.h): orientation at rest, integration of a known turn, the gravity pull, restart and
// staleness, the SDL axis conversion, and the Switch HD rumble bytes.
#include <math.h>
#include <string.h>

#include "cradleio/cio_input.h"
#include "t.h"

static int near(double a, double b, double eps) { return fabs(a - b) <= eps; }

int main(void) {
    CioMotion *m = cio_motion_new();
    CioSixAxis s[4];
    const double flat[3] = {0, 0, -1}, still[3] = {0, 0, 0};   // lying face up: gravity reads -1 G on z
    uint64_t t = 1000000000ull;
    T_CHECK(cio_motion_read(m, s, 4, t) == 0);
    cio_motion_feed(m, flat, still, t);
    T_CHECK(cio_motion_read(m, s, 4, t) == 1);
    // the controller's z (dir[6..8]) is the reference's up, x its x
    T_CHECK(near(s[0].dir[8], 1, 1e-6) && near(s[0].dir[0], 1, 1e-6) && s[0].attributes == 1 && s[0].sampling == 1);
    // a turn about z at 1 revolution per second for 0.5 s (125 samples of 4 ms): the angle reads 0.5 revolutions and
    // the controller's x points backwards in the reference frame (half a turn)
    const double spin[3] = {0, 0, 2 * 3.14159265358979323846};
    for (int i = 1; i <= 125; i++) cio_motion_feed(m, flat, spin, t + (uint64_t)i * 4000000ull);
    t += 125 * 4000000ull;
    T_CHECK(cio_motion_read(m, s, 4, t) == 4);
    T_CHECK(near(s[0].gyro[2], 1.0, 1e-6) && near(s[0].angle[2], 0.5, 1e-3) && s[0].sampling == 126);
    T_CHECK(near(s[0].dir[0], -1, 1e-3) && near(s[0].dir[8], 1, 1e-3));
    T_CHECK(s[0].sampling == s[1].sampling + 1);   // newest first
    // stale after 200 ms without a sample
    T_CHECK(cio_motion_read(m, s, 4, t + 250000000ull) == 0);
    // the gravity pull: tilted 90 degrees about x (the top edge up) with no rotation, the estimate converges to it
    const double upright[3] = {0, -1, 0};
    for (int i = 1; i <= 2500; i++) cio_motion_feed(m, upright, still, t + (uint64_t)i * 4000000ull);   // 10 s
    t += 2500 * 4000000ull;
    cio_motion_read(m, s, 1, t);
    T_CHECK(near(s[0].dir[5], 1, 0.02));   // the controller's y is up now
    // a restart drops the samples before it; sampling numbers go on
    int64_t before = s[0].sampling;
    cio_motion_restart(m);
    T_CHECK(cio_motion_read(m, s, 4, t) == 0);
    cio_motion_feed(m, flat, still, t + 4000000ull);
    T_CHECK(cio_motion_read(m, s, 4, t + 4000000ull) == 1 && s[0].sampling == before + 1 && near(s[0].angle[2], 0, 1e-9));
    cio_motion_free(m);

    // SDL axes: flat face up the accelerometer reads +9.81 on y (a push): the Switch's -1 G on z
    float a[3] = {0, 9.80665f, 0}, g[3] = {0.1f, 0.2f, 0.3f};
    double acc[3], gyro[3];
    cio_motion_axes_sdl(a, g, acc, gyro);
    T_CHECK(near(acc[2], -1, 1e-6) && near(acc[0], 0, 1e-9) && near(gyro[0], 0.1, 1e-6) && near(gyro[1], -0.3, 1e-6) &&
            near(gyro[2], 0.2, 1e-6));

    // Switch HD rumble: zero amplitudes are SDL's neutral value; a full low band at 160 Hz
    uint8_t out[4], pkt[10];
    const float zero[4] = {0, 160, 0, 320}, low[4] = {1, 160, 0, 320};
    cio_switch_rumble_encode(zero, out);
    T_CHECK(out[0] == 0x00 && out[1] == 0x01 && out[2] == 0x40 && out[3] == 0x40);
    cio_switch_rumble_encode(low, out);
    // high band 320 Hz: code round(log2(32) * 32) = 160 -> (160 - 0x60) * 4 = 0x100; low 160 Hz: 128 - 0x40 = 0x40;
    // low amplitude 1.0 -> 0x0072
    T_CHECK(out[0] == 0x00 && out[1] == 0x01 && out[2] == 0x40 && out[3] == 0x72);
    const float both[2][4] = {{1, 160, 0, 320}, {0, 160, 0, 320}};
    cio_switch_rumble_packet(both, pkt);
    T_CHECK(pkt[0] == 0x10 && pkt[5] == 0x72 && pkt[6] == 0 && pkt[9] == 0x40);
    return T_DONE();
}
