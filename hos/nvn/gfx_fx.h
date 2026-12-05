// SPDX-License-Identifier: GPL-3.0-or-later
// The CPU side of a batch's GPU work (gfx_fx.c): what the guest sees in its memory of a batch's uniform updates, buffer
// copies and fills, and its events and counter reports. Pure logic over host callbacks, so it is tested without a GPU
// (hos/tests/t_hos_fx.c); the graphics core's back end (gfx_core.c) owns the locking and the completion thread.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct FxHost {
    void *(*cpu_addr)(uint64_t addr, uint64_t size);   // guest bytes the CPU sees, NULL: none
    // a counter report's write (NVNcounterType) of the batch of fence (0: at submit, not done), nth: the uint32_t
    // recorded after its payload (UINT32_MAX: none)
    void (*report)(uint64_t type, uint64_t addr, uint64_t fence, uint32_t nth);
    void (*sync_signaled)(const void *sync, uint64_t fence);   // optional completion observer
} FxHost;

typedef struct FxStats {
    uint64_t batches, effects, transfers;   // batches queued for the GPU's completion, effects applied, of them transfers
    uint64_t superseded;                    // transfer bytes not written: a later batch, already submitted, writes them
} FxStats;

// gpu_order: every effect waits for the GPU's completion of its batch (fx_drain); else all happen at submit (the null
// back end's way). A transfer's guest write is the GPU's result as the guest may read it after the batch's fence (the
// guest must not see it earlier: AI: The Somnium Files crashed at its first menu with them written at submit).
// supersede: bytes a later batch, submitted already, writes too are left to that batch, since gfx/core uploads what
// the CPU wrote since the last batch, and this batch's older bytes would go up over the newer ones the GPU has (on the
// route to Somnium's first investigation, 342 of 1082 transfers met a later one); 0 for the A/B and the test.
void fx_setup(const FxHost *h, int gpu_order, int supersede);
// cpu: the transfers' guest writes are made here (fx_record keeps them). 0 (the default): fx_record drops them, as
// the graphics core puts a transfer's GPU write into the guest pages itself (MIRROR: its readbacks; IMPORT: the pages
// are the GPU's memory); a late CPU copy of the same bytes would only overwrite what the CPU stored since. 1 with no
// GPU (CORE_DEVICE=none), where nothing else makes them.
void fx_cpu_transfers(int cpu);
// The batch being recorded: its effects in command order (op: OP_UPDATE_UB / OP_COPY_B2B / OP_CLEAR_BUF, the
// transfers; OP_SIGNAL_EVENT / OP_REPORT_COUNTER, the signals); fx_reset starts the recording over
void fx_record(uint32_t op, const void *payload, size_t n, const void *extra, size_t extra_n);
void fx_reset(void);
// After the batch's submit (its fence): its effects queued for the fence (or applied now without gpu_order). 1 when
// something was queued.
int fx_submitted(uint64_t fence);
void fx_fail_recorded(void);   // drop the recording and fail its syncs
void fx_fail_head(void);       // drop only the oldest queued batch and fail its syncs
void fx_discard(void);         // fail all remaining queued batches
void fx_drain(uint64_t done);   // the queued effects of every batch up to done, in order
uint64_t fx_head_fence(void);   // the oldest queued batch's fence, 0: none
FxStats fx_stats(void);
