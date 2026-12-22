// SPDX-License-Identifier: GPL-3.0-or-later
// Verify that devices declaring DeviceDesc.system_slot are ordered by system slot
// regardless of connection order, compression when a lower slot is absent, and
// promotion/restoration across disconnect/reconnect.
#include <stdio.h>
#include <string.h>

#include "cradleio/cio_input.h"
#include "input/input_dev.h"
#include "t.h"

using namespace cio::input;

struct TestPad {
    uint8_t south;
    int alive;
};

static int tp_open(void *) { return 1; }
static void tp_close(void *) {}
static int tp_read(void *ctx, RawPad *out) {
    TestPad *p = (TestPad *)ctx;
    if (!p->alive) return 0;
    *out = RawPad{};
    out->down[CIO_PAD_SOUTH] = p->south;
    return 1;
}
static const DeviceOps tp_ops = {tp_open, tp_close, tp_read};

static uint32_t add_slot(TestPad *pad, const char *key, const char *name, int slot) {
    DeviceDesc d = {};
    d.ops = &tp_ops;
    d.ctx = pad;
    d.system_slot = slot;
    snprintf(d.info.name, sizeof d.info.name, "%s", name);
    snprintf(d.info.key, sizeof d.info.key, "%s", key);
    d.info.type = CIO_PAD_TYPE_PS5;
    static const int labels[4] = {CIO_PAD_LABEL_CROSS, CIO_PAD_LABEL_CIRCLE, CIO_PAD_LABEL_SQUARE, CIO_PAD_LABEL_TRIANGLE};
    memcpy(d.labels, labels, sizeof labels);
    return dev_add(d, 1);
}

static uint64_t bit(int b) { return 1ull << b; }

static CioPoll poll_p(int p) {
    CioPoll out = {};
    cio_input_poll(p, 0, &out);
    return out;
}

int main(void) {
    CioInputConfig c = {};
    c.backends = 0;
    c.max_players = 2;
    c.player1_hot_swap = 1;
    c.player1_keep = 1;
    cio_input_start(&c);
    CioInputOptions o = {};
    cio_input_options_default(&o);
    cio_input_set_options(&o);

    TestPad pad1 = {1, 1};   // system slot 1 (south held)
    TestPad pad2 = {0, 1};   // system slot 2 (nothing held)

    // Slot 2 arrives first: compresses to player 0.
    uint32_t id2 = add_slot(&pad2, "sys:2", "Pad 2", 2);
    T_CHECK(id2 != 0);
    T_CHECK(poll_p(0).buttons == 0);
    T_CHECK(cio_input_player_mask() == 1);

    // Slot 1 arrives second: takes player 0, slot 2 moves to player 1.
    uint32_t id1 = add_slot(&pad1, "sys:1", "Pad 1", 1);
    T_CHECK(id1 != 0);
    T_CHECK(poll_p(0).buttons == bit(CIO_B_A));
    T_CHECK(poll_p(1).buttons == 0);
    T_CHECK(cio_input_player_mask() == 3);

    // Slot 1 disconnects: slot 2 promotes to player 0.
    pad2.south = 1;
    dev_gone(id1, 1);
    T_CHECK(poll_p(0).buttons == bit(CIO_B_A));
    T_CHECK(cio_input_player_mask() == 1);

    // Slot 1 reconnects: slot 1 returns to player 0, slot 2 returns to player 1.
    pad1.south = 0;
    pad2.south = 1;
    uint32_t id1b = add_slot(&pad1, "sys:1", "Pad 1", 1);
    T_CHECK(id1b != 0);
    T_CHECK(poll_p(0).buttons == 0);
    T_CHECK(poll_p(1).buttons == bit(CIO_B_A));
    T_CHECK(cio_input_player_mask() == 3);

    cio_input_shutdown();
    return T_DONE();
}
