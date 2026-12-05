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
static void no_report(uint64_t t, uint64_t a, uint64_t f, uint32_t nth) { (void)t, (void)a, (void)f, (void)nth; }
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
    FxHost h = {.cpu_addr = addr_of, .report = no_report};
    fx_setup(&h, 1, sup);
    fx_cpu_transfers(1);         // (no GPU: CORE_DEVICE=none, the transfers' guest writes are gfx_fx's)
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

// With a GPU the core brings a transfer's bytes into the guest pages itself (readbacks, or the pages are the GPU's):
// gfx_fx drops the transfers (a late copy would overwrite what the CPU stored since) and keeps the signals. With none
// (CORE_DEVICE=none) it makes them: an update, a copy and a fill reach guest memory once the batch is done.
static void transfers(int cpu) {
    memset(guest, 0, sizeof guest);
    for (int i = 0; i < 8; i++) guest[200 + i] = (uint8_t)(0x10 + i);
    FxHost h = {.cpu_addr = addr_of, .report = no_report};
    fx_setup(&h, 1, 1);
    fx_cpu_transfers(cpu);
    fx_reset();
    volatile uint32_t ev = 0;
    p_signal_event e = {&ev, NVN_EVENT_SIGNAL_MODE_WRITE, 3};
    p_update_ub u = {16, 4};
    const uint8_t data[4] = {1, 2, 3, 4};
    fx_record(OP_UPDATE_UB, &u, sizeof u, data, 4);
    p_copy_b2b k = {200, 32, 8};
    fx_record(OP_COPY_B2B, &k, sizeof k, NULL, 0);
    p_clear_buf f = {48, 8, 0xa1b2c3d4u, 0};
    fx_record(OP_CLEAR_BUF, &f, sizeof f, NULL, 0);
    fx_record(OP_SIGNAL_EVENT, &e, sizeof e, NULL, 0);
    fx_submitted(10);
    T_EQ_U64(guest[16], 0);      // (not before the batch is done)
    fx_drain(10);
    T_EQ_U64(ev, 3);             // the signal either way
    T_EQ_U64(guest[16], cpu ? 1 : 0);
    T_EQ_U64(guest[19], cpu ? 4 : 0);
    T_EQ_U64(guest[32], cpu ? 0x10 : 0);
    T_EQ_U64(guest[39], cpu ? 0x17 : 0);
    T_EQ_U64(guest[48], cpu ? 0xd4 : 0);
    T_EQ_U64(guest[55], cpu ? 0xa1 : 0);
}

// A counter report reaches the host with its batch's fence (0 at submit, without gpu_order) and the uint32_t recorded
// after its payload (its place among the batch's samples-passed reports; UINT32_MAX when none was recorded)
static uint64_t rep_type, rep_addr, rep_fence;
static uint32_t rep_nth;
static int reps;
static void take_report(uint64_t t, uint64_t a, uint64_t f, uint32_t nth) { rep_type = t, rep_addr = a, rep_fence = f, rep_nth = nth, reps++; }
static void reports(void) {
    FxHost h = {.cpu_addr = addr_of, .report = take_report};
    p_report_counter r = {NVN_COUNTER_TYPE_SAMPLES_PASSED, 0x40};
    uint32_t nth = 3;
    fx_setup(&h, 1, 1);
    fx_reset();
    reps = 0;
    fx_record(OP_REPORT_COUNTER, &r, sizeof r, &nth, sizeof nth);
    fx_submitted(9);
    T_EQ_U64(reps, 0);
    fx_drain(9);
    T_EQ_U64(reps, 1);
    T_EQ_U64(rep_type, NVN_COUNTER_TYPE_SAMPLES_PASSED);
    T_EQ_U64(rep_addr, 0x40);
    T_EQ_U64(rep_fence, 9);
    T_EQ_U64(rep_nth, 3);
    fx_setup(&h, 0, 1);   // (effects at submit: no fence, no extra)
    fx_record(OP_REPORT_COUNTER, &r, sizeof r, NULL, 0);
    fx_submitted(10);
    T_EQ_U64(reps, 2);
    T_EQ_U64(rep_fence, 0);
    T_EQ_U64(rep_nth, UINT32_MAX);
}

static void failed_effects(void) {
    FxHost h = {.cpu_addr = addr_of, .report = no_report};
    fx_setup(&h, 1, 0);
    volatile uint32_t event = 0;
    p_signal_event e = {&event, NVN_EVENT_SIGNAL_MODE_WRITE, 1};
    sync_t failed = {0}, later = {0}, inline_failed = {0};
    p_fence_sync f = {&failed}, l = {&later}, i = {&inline_failed};
    fx_reset();
    fx_record(OP_FENCE_SYNC, &i, sizeof i, NULL, 0);
    fx_fail_recorded();
    T_EQ_U64(inline_failed.fenced, SYNC_FAILED);

    fx_record(OP_SIGNAL_EVENT, &e, sizeof e, NULL, 0);
    T_CHECK(fx_submitted(21));
    e.value = 2;
    fx_record(OP_SIGNAL_EVENT, &e, sizeof e, NULL, 0);
    fx_record(OP_FENCE_SYNC, &f, sizeof f, NULL, 0);
    T_CHECK(fx_submitted(22));
    e.value = 3;
    fx_record(OP_SIGNAL_EVENT, &e, sizeof e, NULL, 0);
    fx_record(OP_FENCE_SYNC, &l, sizeof l, NULL, 0);
    T_CHECK(fx_submitted(23));

    fx_drain(21);
    T_EQ_U64(event, 1);
    fx_fail_head();
    T_EQ_U64(failed.fenced, SYNC_FAILED);
    T_EQ_U64(event, 1);
    T_EQ_U64(fx_head_fence(), 23);
    fx_drain(23);
    T_EQ_U64(event, 3);
    T_EQ_U64(later.fenced, SYNC_SIGNALED);
    T_EQ_U64(fx_head_fence(), 0);
}

int main(void) {
    failed_effects();
    reports();
    run(0);
    run(1);
    transfers(0);
    transfers(1);
    return T_DONE();
}
