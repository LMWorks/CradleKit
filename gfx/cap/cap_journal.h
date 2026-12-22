// SPDX-License-Identifier: GPL-3.0-or-later
// The recorder's journal (cap_journal.cpp): from start-up, every call that changes the state of an NVN object, kept
// as long as it can still matter, so that a capture starting at frame N can open with the calls that rebuild the
// objects alive at N (README "Journal"). Not thread-safe: the recorder's lock is held around every call.
#pragma once
#include <vector>

#include "cap_int.h"

struct CapJEntry {
    uint64_t seq, parent, ret;
    uint32_t sig;
    uint16_t tid;
    uint8_t depth, dead;
    CgCapRegs regs;
    std::vector<CapInput> in;        // bytes point into data
    std::vector<uint8_t> data;
    std::vector<uint32_t> refs;      // epochs this entry reads (objects passed as arguments, command handles)
    uint32_t epoch;
    uint8_t running;                 // the call has not returned (cap_journal_ret): its caller holds this pointer
    uint64_t key;                    // replace key (0: none): a later entry with the same key ends this one
};

typedef struct CapJournal CapJournal;
CapJournal *cap_journal_new(int journal_cmd, uint32_t keep_frames);
void cap_journal_free(CapJournal *j);
// A call before it runs (journaled classes only; the others return at once). in: the inputs read for it.
CapJEntry *cap_journal_call(CapJournal *j, uint32_t sig, const CgCapRegs *r, const CapInput *in, int nin, uint64_t seq,
                            uint16_t tid, uint8_t depth, uint64_t parent);
// After it ran: its result (EndRecording's handle). Required for every entry cap_journal_call returned, which stays
// allocated until then even when a call of another thread ends it.
void cap_journal_ret(CapJournal *j, CapJEntry *e, uint32_t sig, const CgCapRegs *before, uint64_t x0);
// Command handles a submit or CallCommands uses: their recordings stay.
void cap_journal_used(CapJournal *j, const uint64_t *handles, uint64_t n);
void cap_journal_frame(CapJournal *j);   // after each present: recordings unused for keep_frames go
// The live entries, oldest first.
void cap_journal_each(CapJournal *j, void (*fn)(void *, const CapJEntry *), void *user);
uint64_t cap_journal_live(const CapJournal *j);
uint64_t cap_journal_total(const CapJournal *j);
