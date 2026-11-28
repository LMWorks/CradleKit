// SPDX-License-Identifier: GPL-3.0-or-later
// Six-axis sensor states (nn::hid::SixAxisSensorState) from gyro and accelerometer samples (cio_input.h).
// Adapted from MacNativeGames games/totk/runtime/motion_fusion.c @ b75be8cf (MIT, Copyright (c) 2026 MacNativeGames
// contributors) through DKB Recomp runtime/motion_fusion.c @ 465a0f1 (its restart semantics) and Orbitals (one
// instance per player). The gravity gain is a parameter now (0.5/s as before).
//
// Input per sample, in the Switch controller frame (x right, y toward the top edge, z out of the face): acceleration
// in G as gravity reads (lying face up z = -1 G) and rotation in rad/s. Output: acceleration in G, angular velocity in
// revolutions per second, angle = integrated revolutions per axis, direction = the controller's axes in a reference
// frame whose z is up. The orientation is integrated from the gyro and, while |a| is within 15 % of 1 G, pulled toward
// the measured gravity (Mahony); yaw drifts with the gyro's bias. The newest RING samples are kept, read newest first.
// A restart drops the samples before it; sampling numbers go on. The feeder writes, readers read, under the lock.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "core/cio_internal.h"
#include "cradleio/cio_input.h"

namespace {
enum { RING = 64 };
const uint64_t STALE_NS = 200000000ull;   // no sample for 200 ms: no motion
}

struct CioMotion {
    PlatMutex lock;
    CioSixAxis ring[RING];
    uint64_t produced, last_ns;
    uint64_t first;     // produced at the last restart: older samples are not read
    double R[3][3];     // controller -> reference; row i = reference axis i in controller coordinates
    double angle[3];
    double gain;
    int restart;
};

extern "C" CioMotion *cio_motion_new(void) {
    CioMotion *m = (CioMotion *)calloc(1, sizeof *m);
    if (!m) cio::fatal("motion: out of memory");
    plat_mutex_init(&m->lock);
    m->restart = 1;
    m->gain = 0.5;
    return m;
}

extern "C" void cio_motion_free(CioMotion *m) { free(m); }

extern "C" void cio_motion_set_gain(CioMotion *m, double gain) {
    cio::Lock l(&m->lock);
    m->gain = gain;
}

static double norm3(const double v[3]) { return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
static void cross3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}
// Rows, from the up row (the one the gravity correction keeps right).
static void orthonormalize(double R[3][3]) {
    double n = norm3(R[2]);
    for (int j = 0; j < 3; j++) R[2][j] /= n;
    double d = R[0][0] * R[2][0] + R[0][1] * R[2][1] + R[0][2] * R[2][2];
    for (int j = 0; j < 3; j++) R[0][j] -= d * R[2][j];
    n = norm3(R[0]);
    for (int j = 0; j < 3; j++) R[0][j] /= n;
    cross3(R[2], R[0], R[1]);
}
// A fresh orientation: z up against the measured gravity, x as close to the controller's x as that allows.
static void align_to(double R[3][3], const double acc[3]) {
    double n = norm3(acc), up[3] = {0, 0, 1}, x[3] = {1, 0, 0};
    if (n > 0.5)
        for (int j = 0; j < 3; j++) up[j] = -acc[j] / n;
    if (fabs(up[0]) > 0.9) x[0] = 0, x[1] = 1;
    memcpy(R[2], up, sizeof up);
    memcpy(R[0], x, sizeof x);
    orthonormalize(R);
}
// Body-frame rate: R = R * exp([w] dt), the rate plus the gravity pull.
static void integrate(double R[3][3], const double gyro[3], const double acc[3], double dt, double kp) {
    double w[3] = {gyro[0], gyro[1], gyro[2]}, n = norm3(acc);
    if (fabs(n - 1) < 0.15) {   // not being accelerated: turn the estimated down toward the measured one
        double measured[3] = {acc[0] / n, acc[1] / n, acc[2] / n}, estimated[3] = {-R[2][0], -R[2][1], -R[2][2]}, e[3];
        cross3(measured, estimated, e);
        for (int j = 0; j < 3; j++) w[j] += kp * e[j];
    }
    double rate = norm3(w), theta = rate * dt;
    if (theta < 1e-12) return;
    double k[3] = {w[0] / rate, w[1] / rate, w[2] / rate}, s = sin(theta), c = 1 - cos(theta);
    double K[3][3] = {{0, -k[2], k[1]}, {k[2], 0, -k[0]}, {-k[1], k[0], 0}}, E[3][3], out[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double kk = 0;
            for (int q = 0; q < 3; q++) kk += K[i][q] * K[q][j];
            E[i][j] = (i == j) + s * K[i][j] + c * kk;
        }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double v = 0;
            for (int q = 0; q < 3; q++) v += R[i][q] * E[q][j];
            out[i][j] = v;
        }
    memcpy(R, out, sizeof out);
    orthonormalize(R);
}

extern "C" void cio_motion_feed(CioMotion *m, const double acc[3], const double gyro[3], uint64_t now) {
    cio::Lock l(&m->lock);
    double dt = m->last_ns && now > m->last_ns ? (double)(now - m->last_ns) / 1e9 : 0.004;
    if (dt > 0.05) dt = 0.004;   // a gap (no controller, sensors were off): no integration across it
    m->last_ns = now;
    if (m->restart) {
        align_to(m->R, acc);
        memset(m->angle, 0, sizeof m->angle);
        m->restart = 0;
    } else integrate(m->R, gyro, acc, dt, m->gain);
    CioSixAxis *s = &m->ring[m->produced % RING];
    *s = CioSixAxis{};
    s->delta_ns = (int64_t)(dt * 1e9), s->sampling = (int64_t)m->produced + 1, s->attributes = 1;
    for (int i = 0; i < 3; i++) {
        double rps = gyro[i] / (2 * 3.14159265358979323846);
        m->angle[i] += rps * dt;
        s->acc[i] = (float)acc[i];
        s->gyro[i] = (float)rps;
        s->angle[i] = (float)m->angle[i];
        for (int j = 0; j < 3; j++) s->dir[i * 3 + j] = (float)m->R[j][i];   // direction i = controller axis i
    }
    m->produced++;
}

extern "C" int cio_motion_read(CioMotion *m, CioSixAxis *out, int max, uint64_t now) {
    if (max <= 0) return 0;
    int n = 0;
    plat_mutex_lock_shared(&m->lock);
    if (m->produced > m->first && (now < m->last_ns || now - m->last_ns < STALE_NS)) {
        uint64_t have = m->produced - m->first < RING ? m->produced - m->first : RING;
        n = (int)(have < (uint64_t)max ? have : (uint64_t)max);
        for (int i = 0; i < n; i++) out[i] = m->ring[(m->produced - 1 - (uint64_t)i) % RING];
    }
    plat_mutex_unlock_shared(&m->lock);
    return n;
}

extern "C" void cio_motion_restart(CioMotion *m) {
    cio::Lock l(&m->lock);
    m->restart = 1;
    m->first = m->produced;
    m->last_ns = 0;   // the first sample after the restart integrates nothing across the stop
    memset(m->angle, 0, sizeof m->angle);
}

// SDL gamepad sensor axes (a gamepad held in front of you): x right, y up out of the face, z toward the player; the
// accelerometer reads the push against gravity in m/s^2, the gyro rad/s counter-clockwise. Switch: x right, y toward
// the top edge, z out of the face, acceleration as gravity reads. So Switch x = SDL x, y = -SDL z, z = SDL y (a
// rotation, the gyro keeps its sense), and the acceleration is negated and scaled to G.
extern "C" void cio_motion_axes_sdl(const float a[3], const float g[3], double acc[3], double gyro[3]) {
    const double G = 9.80665;   // SDL_STANDARD_GRAVITY
    acc[0] = -a[0] / G;
    acc[1] = a[2] / G;
    acc[2] = -a[1] / G;
    gyro[0] = g[0];
    gyro[1] = -g[2];
    gyro[2] = g[1];
}
