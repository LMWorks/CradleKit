// SPDX-License-Identifier: GPL-3.0-or-later
// gfx_fx.c against a model of the graphics core's memory: guest memory the CPU writes, the GPU's copy of it (gfx/core's
// mirror), and the upload at each batch's start of the bytes the CPU changed since the last one. Two batches write the
// same uniform bytes (and the first other bytes too); the GPU finishes the first only after the second was submitted.
// The guest must see neither batch's bytes before the GPU is done with it, the GPU's copy must keep the second batch's
// bytes, and the first batch's other bytes and its event come when the GPU is done with it. supersede 0 (the switch
// off) shows the hazard: the first batch's late write goes up over the second's.
#include <stdio.h>
#include <string.h>

#include "t.h"
#include "gfx_fx.h"
#include "nvn_api.h"

static uint8_t guest[256], shadow[256], gpu[256];   // shadow: the guest bytes at the last upload

static void *addr_of(uint64_t a, uint64_t n) { return a + n <= sizeof guest ? guest + a : NULL; }
static void no_report(uint64_t t, uint64_t a) { (void)t, (void)a; }
static void upload(void) {   // a batch's start: the bytes the CPU changed go up (gfx/core: the written pages)
    for (size_t i = 0; i < sizeof guest; i++)
        if (guest[i] != shadow[i]) gpu[i] = guest[i], shadow[i] = guest[i];
}
static void update(uint64_t dst, uint8_t v) {   // a batch's uniform update: recorded, and run on the GPU
    p_update_ub u = {dst, 8};
    uint8_t data[8];
    memset(data, v, sizeof data);
    fx_record(OP_UPDATE_UB, &u, sizeof u, data, 8);
    memset(gpu + dst, v, 8);
}

static void run(int sup) {
    memset(guest, 0, sizeof guest), memset(shadow, 0, sizeof shadow), memset(gpu, 0, sizeof gpu);
    FxHost h = {addr_of, no_report};
    fx_setup(&h, 1, sup);
    fx_reset();
    volatile uint32_t ev = 0;
    p_signal_event e = {&ev, NVN_EVENT_SIGNAL_MODE_WRITE, 7};
    upload();                    // batch 1
    update(64, 1);
    update(128, 5);
    fx_record(OP_SIGNAL_EVENT, &e, sizeof e, NULL, 0);
    fx_submitted(1);
    T_EQ_U64(ev, 0);             // the GPU has not done batch 1 yet
    T_EQ_U64(guest[64], 0);      // nor its writes
    upload();                    // batch 2
    update(60, 2);               // over batch 1's bytes at 64..67 and before them
    fx_submitted(2);
    fx_drain(1);                 // the GPU is done with batch 1 only now
    T_EQ_U64(ev, 7);
    T_EQ_U64(guest[128], 5);     // batch 1's bytes no later batch writes
    upload();                    // batch 3: its start takes what the CPU wrote
    if (sup) {
        T_EQ_U64(gpu[64], 2);    // the newer bytes stay on the GPU
        T_EQ_U64(gpu[70], 1);    // batch 1's bytes past batch 2's went up
        fx_drain(2);
        T_EQ_U64(guest[64], 2);
        T_EQ_U64(guest[71], 1);
    } else {
        T_EQ_U64(gpu[64], 1);    // (the hazard: batch 1's late write went up over batch 2's)
        fx_drain(2);
    }
}

int main(void) {
    run(0);
    run(1);
    return T_DONE();
}
