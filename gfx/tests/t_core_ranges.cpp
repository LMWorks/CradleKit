// SPDX-License-Identifier: GPL-3.0-or-later
// The pass builder's byte-range set (gfx/core/blocklinear.cpp RangeSet): merges, the capacity rule, and the same
// intervals as the plain linear set it replaced (kept here as the reference) over random adds. No GPU.
#include "t.h"
#include "core/core_int.h"

#include <vector>

using namespace cg;

namespace {

// The reference: the linear-scan set the core had before (same rules, O(n) an add)
struct RefSet {
    static const int CAP = RangeSet::CAP;
    uint64_t lo[CAP], hi[CAP];
    int n = 0;
    uint64_t merges = 0;
    void add(uint64_t a, uint64_t b) {
        if (a >= b) return;
        int i = 0;
        while (i < n && hi[i] < a) i++;
        if (i < n && lo[i] <= b) {
            uint64_t nl = lo[i] < a ? lo[i] : a, nh = hi[i] > b ? hi[i] : b;
            int j = i + 1;
            while (j < n && lo[j] <= nh) {
                if (hi[j] > nh) nh = hi[j];
                j++;
            }
            lo[i] = nl, hi[i] = nh;
            int gone = j - i - 1;
            if (gone) {
                memmove(&lo[i + 1], &lo[j], (size_t)(n - j) * 8);
                memmove(&hi[i + 1], &hi[j], (size_t)(n - j) * 8);
                n -= gone;
            }
            return;
        }
        if (n == CAP) {
            int best = 0;
            uint64_t gap = UINT64_MAX;
            for (int k = 0; k + 1 < n; k++)
                if (lo[k + 1] - hi[k] < gap) gap = lo[k + 1] - hi[k], best = k;
            hi[best] = hi[best + 1];
            memmove(&lo[best + 1], &lo[best + 2], (size_t)(n - best - 2) * 8);
            memmove(&hi[best + 1], &hi[best + 2], (size_t)(n - best - 2) * 8);
            n--;
            merges++;
            add(a, b);
            return;
        }
        memmove(&lo[i + 1], &lo[i], (size_t)(n - i) * 8);
        memmove(&hi[i + 1], &hi[i], (size_t)(n - i) * 8);
        lo[i] = a, hi[i] = b;
        n++;
    }
    int overlaps(uint64_t a, uint64_t b) const {
        if (a >= b) return 0;
        for (int i = 0; i < n; i++)
            if (lo[i] < b && a < hi[i]) return 1;
        return 0;
    }
};

RangeSet r;
RefSet ref;

int same() {
    if (r.n != ref.n || r.merges != ref.merges) return 0;
    for (int i = 0; i < r.n; i++)
        if (r.lo[i] != ref.lo[i] || r.hi[i] != ref.hi[i]) return 0;
    return 1;
}

uint64_t rng = 0x9e3779b97f4a7c15ull;
uint64_t next() {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return rng;
}

// Merges: touching joins, an add spanning several joins them all, covered adds change nothing
void merges() {
    r.clear();
    r.add(100, 200), r.add(300, 400), r.add(200, 250);
    T_EQ_U64(r.n, 2);
    T_CHECK(r.lo[0] == 100 && r.hi[0] == 250);
    r.add(90, 100);   // touches from below
    T_CHECK(r.n == 2 && r.lo[0] == 90);
    r.add(400, 410);  // touches from above
    T_CHECK(r.n == 2 && r.hi[1] == 410);
    r.add(120, 130), r.add(90, 250), r.add(300, 410);   // covered
    T_CHECK(r.n == 2 && r.lo[0] == 90 && r.hi[0] == 250 && r.lo[1] == 300 && r.hi[1] == 410);
    r.add(500, 600), r.add(700, 800), r.add(900, 1000);
    T_EQ_U64(r.n, 5);
    r.add(240, 950);  // reaches four intervals: one
    T_CHECK(r.n == 1 && r.lo[0] == 90 && r.hi[0] == 1000);
    r.add(5, 5), r.add(7, 6);   // empty
    T_EQ_U64(r.n, 1);
    // overlap queries: half-open
    T_CHECK(r.overlaps(999, 1000) && !r.overlaps(1000, 2000) && !r.overlaps(0, 90) && r.overlaps(0, 91));
    T_CHECK(!r.overlaps(500, 500));
    r.clear();
    T_CHECK(r.n == 0 && !r.overlaps(0, UINT64_MAX));
}

// Full: the two closest neighbours join (the first pair when gaps tie), never everything
void capacity() {
    r.clear(), r.merges = 0;   // (clear keeps the count: the builder takes it per pass)
    for (int i = 0; i < RangeSet::CAP; i++) r.add((uint64_t)i * 100, (uint64_t)i * 100 + 10);
    T_EQ_U64(r.n, RangeSet::CAP);
    T_EQ_U64(r.merges, 0);
    r.add(1000000, 1000010);   // all gaps tie (90): the first pair joins
    T_EQ_U64(r.n, RangeSet::CAP);
    T_EQ_U64(r.merges, 1);
    T_CHECK(r.lo[0] == 0 && r.hi[0] == 110 && r.lo[1] == 200);
    T_CHECK(r.overlaps(50, 60));   // the gap that joined
    r.add(1000015, 1000020);   // 5 bytes past the last one: still all set gaps tie, the first pair joins again
    T_EQ_U64(r.merges, 2);
    T_CHECK(r.lo[0] == 0 && r.hi[0] == 210 && r.lo[1] == 300);
    r.add(2000000, 2000010);   // the smallest gap (5, at the end) joins first
    T_EQ_U64(r.merges, 3);
    T_EQ_U64(r.n, RangeSet::CAP);
    T_CHECK(r.lo[r.n - 2] == 1000000 && r.hi[r.n - 2] == 1000020 && r.lo[r.n - 1] == 2000000);
    T_CHECK(r.lo[0] == 0 && r.hi[0] == 210);
    // the old test: CAP + 10 disjoint adds leave CAP intervals and 10 merges, the first and last bytes kept
    r.clear(), r.merges = 0;
    for (int i = 0; i < RangeSet::CAP + 10; i++) r.add((uint64_t)i * 100, (uint64_t)i * 100 + 10);
    T_CHECK(r.n <= RangeSet::CAP);
    T_EQ_U64(r.merges, 10);
    T_CHECK(!r.overlaps(0, 0) && r.overlaps(5, 6) && r.lo[0] == 0);
    T_CHECK(r.hi[r.n - 1] == (uint64_t)(RangeSet::CAP + 9) * 100 + 10);
    // an add inside the gap that the full rule joins is covered afterwards: no second merge
    r.clear(), r.merges = 0;
    for (int i = 0; i < RangeSet::CAP; i++) r.add((uint64_t)i * 100, (uint64_t)i * 100 + (i == 7 ? 95 : 10));
    r.add(796, 798);   // the closest gap is after interval 7 (5 bytes): joined, and this add falls inside
    T_EQ_U64(r.merges, 1);
    T_EQ_U64(r.n, RangeSet::CAP - 1);
    T_CHECK(r.lo[7] == 700 && r.hi[7] == 810);
}

// Random adds against the reference: the same intervals and merges after every add, the same overlap answers
void random_vs_ref(uint64_t span, uint64_t maxlen, int adds, int clears) {
    r.clear();
    ref.n = 0, ref.merges = 0;
    r.merges = 0;
    int ok = 1;
    for (int k = 0; k < adds && ok; k++) {
        if (clears && next() % (uint64_t)clears == 0) {
            r.clear(), ref.n = 0;
            continue;
        }
        uint64_t a = next() % span, len = next() % (maxlen + 1);
        if (next() % 4 == 0 && ref.n) {   // near an interval already there: touching, inside, spanning
            int i = (int)(next() % (uint64_t)ref.n);
            uint64_t base = next() % 2 ? ref.lo[i] : ref.hi[i];
            a = base >= 8 ? base - next() % 8 : base;
        }
        r.add(a, a + len), ref.add(a, a + len);
        ok = same();
        for (int q = 0; q < 4 && ok; q++) {
            uint64_t qa = next() % span, ql = next() % (maxlen + 1);
            ok = !r.overlaps(qa, qa + ql) == !ref.overlaps(qa, qa + ql);
        }
    }
    T_CHECK(ok);
}

}   // namespace

int main(void) {
    RangeSet gap;
    gap.add(10, 20);
    gap.add(30, 40);
    uint64_t lo = 0, hi = 0;
    T_CHECK(gap.clean_gap(20, 24, lo, hi));
    T_EQ_U64(lo, 20);
    T_EQ_U64(hi, 30);
    T_CHECK(gap.clean_gap(26, 30, lo, hi));
    T_CHECK(!gap.clean_gap(19, 23, lo, hi));
    T_CHECK(!gap.clean_gap(27, 31, lo, hi));
    T_CHECK(gap.clean_gap(40, 44, lo, hi));
    T_EQ_U64(lo, 40);
    T_EQ_U64(hi, UINT64_MAX);
    merges();
    capacity();
    random_vs_ref(1 << 16, 64, 20000, 0);          // sparse and dense: merges and splits, never full
    random_vs_ref(1ull << 40, 1 << 12, 30000, 0);  // far apart: full most of the time
    random_vs_ref(1 << 20, 256, 60000, 5000);      // mixed, with clears
    random_vs_ref(1ull << 24, 16, 60000, 0);       // full, many tiny gaps (the heap's stale entries)
    return T_DONE();
}
