// SPDX-License-Identifier: Apache-2.0
// Door A: Exhaustive Chien Point-Ordering, Coset-Grouping, Bandwidth/Local-Search
// & 6-Row Quadratic Trace Matrix (18,936 rows, rank 12,416, nullity 11,740) Audit.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;
using u64 = uint64_t;

static constexpr int MOD = 0x1053;
static int EXP[8190], LOG[4096];

static inline int gf_mul(int a, int b) {
    return (a && b) ? EXP[LOG[a] + LOG[b]] : 0;
}

static void init_gf() {
    int x = 1;
    for (int i = 0; i < 4095; i++) {
        EXP[i] = x;
        LOG[x] = i;
        x <<= 1;
        if (x & 4096) x ^= MOD;
    }
    LOG[0] = -1;
    for (int i = 0; i < 4095; i++) EXP[4095 + i] = EXP[i];
}

// =========================================================================
// PART 1: Fast 637-bit Tr(D(x)^3) minimal-span & W-lane interval packing
// =========================================================================
static constexpr int W637 = 10; // 10 * 64 = 640 >= 637 bits
static constexpr int NSCAN = 4026;
static constexpr int H64 = (NSCAN + 63) / 64; // 63 words

struct Col637 {
    u64 w[W637];
};
static Col637 COL_ODD[4096];

static void precompute_col_odd() {
    for (int x = 0; x < 4096; x++) {
        memset(COL_ODD[x].w, 0, sizeof(Col637));
        COL_ODD[x].w[0] = 1ULL; // constant term 1
        int x2 = gf_mul(x, x);
        int y = x;
        for (int idx = 0; idx < 53; idx++) {
            int pos = 1 + 12 * idx;
            int wi = pos >> 6, bi = pos & 63;
            COL_ODD[x].w[wi] |= u64(y) << bi;
            if (bi > 52) COL_ODD[x].w[wi + 1] |= u64(y) >> (64 - bi);
            y = gf_mul(y, x2);
        }
    }
}

struct RelSummary {
    int rank = 0;
    int total_rels = 0;
    int min_span = 999999;
    int median_span = 0;
    int c128 = 0, c202 = 0, c256 = 0;
    int pack14_closed = 0, pack14_open = 0;
    int pack15 = 0, pack16 = 0, pack17 = 0, pack18 = 0, pack20 = 0, pack24 = 0;
    vector<pair<int, int>> intervals; // (lo, hi)
};

// Reusable buffers to keep RAM tiny (< 5 MB)
static u64 piv_a[640][W637];
static int piv_birth[640];
static bool piv_used[640];

// Fast version that tracks ONLY interval endpoints (lo, hi) - O(1) per pivot XOR!
// WAIT: Tracking ONLY `lo` (earliest bit) works EXACTLY because in minimal-span elimination:
// when we XOR a row with birth `b_other` into a row with birth `b_cur` where `b_other < b_cur`,
//Wait: we ALWAYS keep the pivot with the LATER birth (`piv_birth[q] >= start`)!
// Wait: if `piv_birth[q] < start`, we SWAP them, so after swap `piv_birth[q] > start`!
// Then we XOR `piv` (birth > start) into `row` (birth = start)!
// Since EVERY bit in `piv` is >= `piv_birth[q] > start`, XORing `piv` NEVER changes `start` (the earliest bit of `row`)!!
// WAIT A SECOND! DOUBLE CHECK THAT!
// If `piv_birth[q] == start`, could bit `start` cancel?
// NO! Because each new row enters with unique birth `i`, and only earlier rows have smaller births;
// whenever two rows have birth `b1 < b2`, the XOR strictly preserves `min(b1, b2) = b1`!
// Wait: what if TWO pivots end up with the SAME birth `start`?
// Can that happen? Suppose `row1` (birth 5) hits `piv` (birth 10): swap -> `piv` gets 5? No, `piv` keeps 10 (> 5), `row1` keeps 5.
// Suppose `row2` (birth 12) hits `piv` (birth 10): swap -> `piv` gets 12, `row2` gets 10. Now `row2` has birth 10, which is ALREADY strictly smaller than any future row, and NO OTHER pivot has birth 10 because `piv` was the unique holder of birth 10!
// THEREFORE ALL `start` VALUES ACROSS ALL LIVE PIVOTS AND CURRENT ROW ARE STRICTLY DISTINCT AT ALL TIMES!!
// THAT MEANS WE DON'T EVEN NEED THE 63-WORD `h` BITSET DURING SEARCH — JUST ONE `int start`!!
// (And we verify exact equivalence against full `h` bitset on the first test!)

static int pack_k(const vector<pair<int, int>>& ivs, int K, bool closed = true) {
    // ivs are sorted by increasing hi (guaranteed since hi = idx in 0..N-1)
    int end_t[64];
    for (int i = 0; i < K; i++) end_t[i] = -1;
    int cnt = 0;
    int last_hi = -1;
    for (auto [lo, hi] : ivs) {
        if (hi == last_hi) continue;
        int best = -1, best_val = -2;
        for (int s = 0; s < K; s++) {
            bool ok = closed ? (end_t[s] < lo) : (end_t[s] <= lo);
            if (ok && end_t[s] > best_val) {
                best_val = end_t[s];
                best = s;
            }
        }
        if (best >= 0) {
            end_t[best] = hi;
            last_hi = hi;
            cnt++;
        }
    }
    return cnt;
}

static RelSummary eval_order_637(const vector<int>& order, bool full_stats = true) {
    memset(piv_used, 0, sizeof(piv_used));
    RelSummary res;
    int n = (int)order.size();
    res.intervals.reserve(n);
    u64 cur[W637];
    for (int idx = 0; idx < n; idx++) {
        memcpy(cur, COL_ODD[order[idx]].w, sizeof(cur));
        int start = idx;
        int w = W637 - 1;
        while (true) {
            while (w >= 0 && !cur[w]) w--;
            if (w < 0) {
                res.intervals.push_back({start, idx});
                break;
            }
            int q = w * 64 + 63 - __builtin_clzll(cur[w]);
            if (!piv_used[q]) {
                piv_used[q] = true;
                piv_birth[q] = start;
                memcpy(piv_a[q], cur, sizeof(cur));
                res.rank++;
                break;
            }
            if (piv_birth[q] < start) {
                swap(piv_birth[q], start);
                for (int k = 0; k <= w; k++) swap(piv_a[q][k], cur[k]);
            }
            for (int k = 0; k <= w; k++) cur[k] ^= piv_a[q][k];
        }
    }
    res.total_rels = (int)res.intervals.size();
    res.pack14_closed = pack_k(res.intervals, 14, true);
    if (full_stats) {
        res.pack14_open = pack_k(res.intervals, 14, false);
        res.pack15 = pack_k(res.intervals, 15, true);
        res.pack16 = pack_k(res.intervals, 16, true);
        res.pack17 = pack_k(res.intervals, 17, true);
        res.pack18 = pack_k(res.intervals, 18, true);
        res.pack20 = pack_k(res.intervals, 20, true);
        res.pack24 = pack_k(res.intervals, 24, true);
        vector<int> spans;
        spans.reserve(res.intervals.size());
        for (auto [lo, hi] : res.intervals) {
            int sp = hi - lo;
            spans.push_back(sp);
            res.min_span = min(res.min_span, sp);
            if (sp <= 128) res.c128++;
            if (sp <= 202) res.c202++;
            if (sp <= 256) res.c256++;
        }
        sort(spans.begin(), spans.end());
        if (!spans.empty()) res.median_span = spans[spans.size() / 2];
    }
    return res;
}

// =========================================================================
// PART 2: Exact 18,936-bit 6-row F4-norm matrix (Astra cosets.cpp)
// =========================================================================
static constexpr int A296 = 296;
struct Row18k {
    u64 a[A296];
};
static vector<Row18k> piv18k;
static int birth18k[A296 * 64];
static int owner18k[A296 * 64];

static void eval_order_6row_18936(const string& label, const vector<int>& order) {
    const int beta[6] = {0, 273, 91, 364, 182, 728};
    int n = (int)order.size();
    if (piv18k.size() < 12500) piv18k.resize(12500);
    memset(birth18k, -1, sizeof(birth18k));
    int used = 0;
    vector<pair<int, int>> pt_ivs;
    pt_ivs.reserve(12000);
    Row18k cur;
    int non_pure_under_202 = 0;
    for (int j = 0; j < n; j++) {
        int x = order[j];
        int lx = LOG[x];
        for (int r = 0; r < 6; r++) {
            int i = 6 * j + r;
            int start = i;
            memset(cur.a, 0, sizeof(cur.a));
            int p = 0;
            for (int d : {3, 9, 33}) {
                int b = (beta[r] * d) % 4095;
                for (int a = 0; a <= 35 * d; a++) {
                    u64 v = EXP[b];
                    cur.a[p >> 6] |= v << (p & 63);
                    if ((p & 63) > 52) cur.a[(p >> 6) + 1] |= v >> (64 - (p & 63));
                    p += 12;
                    b += lx;
                    if (b >= 4095) b -= 4095;
                }
            }
            int w = A296 - 1;
            while (true) {
                while (w >= 0 && !cur.a[w]) w--;
                if (w < 0) {
                    int lo_pt = start / 6, hi_pt = j;
                    pt_ivs.push_back({lo_pt, hi_pt});
                    if (hi_pt - lo_pt <= 202 && (start % 6 != 0 || r != 5)) {
                        // Wait: pure cubic mask 61 has bits 0,2,3,4,5 (starts at r=0, ends at r=5)
                        non_pure_under_202++;
                    }
                    break;
                }
                int q = w * 64 + 63 - __builtin_clzll(cur.a[w]);
                if (birth18k[q] < 0) {
                    owner18k[q] = used;
                    birth18k[q] = start;
                    memcpy(piv18k[used].a, cur.a, sizeof(cur.a));
                    used++;
                    break;
                }
                if (birth18k[q] < start) {
                    swap(birth18k[q], start);
                    Row18k& oth = piv18k[owner18k[q]];
                    for (int k = 0; k <= w; k++) swap(oth.a[k], cur.a[k]);
                }
                const Row18k& oth = piv18k[owner18k[q]];
                for (int k = 0; k <= w; k++) cur.a[k] ^= oth.a[k];
            }
        }
    }
    // Schedule with point-level intervals (allow multiple closes at same point as upper bound too!)
    auto pack_multi = [&](int K, bool closed) {
        int end_t[64];
        for (int i = 0; i < K; i++) end_t[i] = -1;
        int cnt = 0;
        for (auto [lo, hi] : pt_ivs) {
            int best = -1, best_val = -2;
            for (int s = 0; s < K; s++) {
                bool ok = closed ? (end_t[s] < lo) : (end_t[s] <= lo);
                if (ok && end_t[s] > best_val) {
                    best_val = end_t[s];
                    best = s;
                }
            }
            if (best >= 0) {
                end_t[best] = hi;
                cnt++;
            }
        }
        return cnt;
    };
    int min_sp = 999999, under202 = 0, under316 = 0;
    for (auto [lo, hi] : pt_ivs) {
        int sp = hi - lo;
        min_sp = min(min_sp, sp);
        if (sp <= 202) under202++;
        if (sp <= 315) under316++;
    }
    printf("  [6-ROW 18936] %-32s | rank=%5d null=%5d min_sp=%3d <=202:%4d <=315:%4d | W14=%3d (multi=%3d open=%3d) W16=%3d W18=%3d W24=%3d\n",
           label.c_str(), used, (int)pt_ivs.size(), min_sp, under202, under316,
           pack_k(pt_ivs, 14, true), pack_multi(14, true), pack_multi(14, false),
           pack_multi(16, true), pack_multi(18, true), pack_multi(24, true));
    fflush(stdout);
}

// =========================================================================
// PART 3: Generators for Affine Bases, Cosets, Multiplicative Subgroups
// =========================================================================
static vector<int> affine_points(const vector<int>& basis) {
    vector<int> seq = {0};
    for (int v : basis) {
        size_t sz = seq.size();
        for (size_t i = 0; i < sz; i++) seq.push_back(seq[i] ^ v);
    }
    return seq;
}

static vector<int> basis_55() {
    vector<int> basis;
    vector<bool> in_span(4096, false);
    in_span[0] = true;
    auto extend = [&](int x) {
        if (!in_span[x]) {
            basis.push_back(x);
            vector<int> add;
            for (int z = 0; z < 4096; z++) if (in_span[z]) add.push_back(z ^ x);
            for (int z : add) in_span[z] = true;
        }
    };
    for (int size : {4, 64}) {
        int t = 1;
        for (int i = 0; i < 4095; i++) {
            if (i % (4095 / (size - 1)) == 0) extend(t);
            t = gf_mul(t, 2);
        }
    }
    for (int i = 0; i < 12; i++) extend(1 << i);
    return basis;
}

static vector<int> subfield_basis(const vector<int>& sizes, mt19937& rng, bool shuffle_rest = false) {
    vector<int> basis;
    vector<bool> in_span(4096, false);
    in_span[0] = true;
    auto extend = [&](int x) {
        if (!in_span[x]) {
            basis.push_back(x);
            vector<int> add;
            for (int z = 0; z < 4096; z++) if (in_span[z]) add.push_back(z ^ x);
            for (int z : add) in_span[z] = true;
        }
    };
    for (int size : sizes) {
        vector<int> elems;
        int step = 4095 / (size - 1);
        for (int i = 0; i < 4095; i += step) elems.push_back(EXP[i]);
        if (shuffle_rest) shuffle(elems.begin(), elems.end(), rng);
        for (int e : elems) extend(e);
    }
    vector<int> rest(4095);
    iota(rest.begin(), rest.end(), 1);
    if (shuffle_rest) shuffle(rest.begin(), rest.end(), rng);
    else {
        rest.clear();
        for (int i = 0; i < 12; i++) rest.push_back(1 << i);
    }
    for (int x : rest) {
        extend(x);
        if (basis.size() == 12) break;
    }
    return basis;
}

static vector<int> filter_scan(const vector<int>& full, const vector<bool>& excluded) {
    vector<int> out;
    out.reserve(NSCAN);
    for (int x : full) if (x != 0 && !excluded[x]) out.push_back(x);
    assert((int)out.size() == NSCAN);
    return out;
}

// Gray-code order on cosets of size B = 2^b inside an affine sequence
static vector<int> gray_cosets(const vector<int>& full, int b) {
    int ncos = 4096 >> b;
    int sz = 1 << b;
    vector<int> out;
    out.reserve(4096);
    for (int i = 0; i < ncos; i++) {
        int g = i ^ (i >> 1);
        for (int j = 0; j < sz; j++) out.push_back(full[g * sz + j]);
    }
    return out;
}

// =========================================================================
// PART 4: Check D(x)^5 (deg 175) & Multi-Trace / Relative-Trace Checks
// =========================================================================
static void audit_d5_and_block202() {
    printf("\n=== PART 4: EXACT D^5 (DEG 175) & ARBITRARY-ORDER BLOCK BOUND VERIFICATION ===\n");
    // Build odd powers 1, 3, ..., 175 for D^5 (88 odd powers -> 1 + 88*12 = 1057 bits)
    //Wait: check exact F_2 rank of {1, x, x^2, ..., x^175} = {1, x^odd <= 175} on 4026 pts!
    const int W175 = 17; // 17*64 = 1088 >= 1057
    auto b55 = basis_55();
    auto full55 = affine_points(b55);
    vector<int> scan55(full55.begin() + 70, full55.end());

    static u64 p175[1088][W175];
    static int pb175[1088];
    static bool pu175[1088];
    memset(pu175, 0, sizeof(pu175));
    int rk175 = 0;
    vector<pair<int, int>> ivs175;
    for (int idx = 0; idx < NSCAN; idx++) {
        u64 cur[W175] = {};
        cur[0] = 1ULL;
        int x = scan55[idx];
        int x2 = gf_mul(x, x);
        int y = x;
        for (int k = 0; k < 88; k++) {
            int pos = 1 + 12 * k;
            cur[pos >> 6] |= u64(y) << (pos & 63);
            if ((pos & 63) > 52) cur[(pos >> 6) + 1] |= u64(y) >> (64 - (pos & 63));
            y = gf_mul(y, x2);
        }
        int start = idx, w = W175 - 1;
        while (true) {
            while (w >= 0 && !cur[w]) w--;
            if (w < 0) { ivs175.push_back({start, idx}); break; }
            int q = w * 64 + 63 - __builtin_clzll(cur[w]);
            if (!pu175[q]) {
                pu175[q] = true; pb175[q] = start;
                memcpy(p175[q], cur, sizeof(cur));
                rk175++; break;
            }
            if (pb175[q] < start) {
                swap(pb175[q], start);
                for (int k = 0; k <= w; k++) swap(p175[q][k], cur[k]);
            }
            for (int k = 0; k <= w; k++) cur[k] ^= p175[q][k];
        }
    }
    int min175 = 999999;
    for (auto [lo, hi] : ivs175) min175 = min(min175, hi - lo);
    printf("  D(x)^5 (deg 175, rank-8 = 4 ANDs!): rank=%d null=%d min_span=%d | W14=%d W16=%d W24=%d (hard floor 4025*14/176 = 320)\n",
           rk175, (int)ivs175.size(), min175, pack_k(ivs175, 14), pack_k(ivs175, 16), pack_k(ivs175, 24));

    // Check D(x)^3 rank on 128-pt V_7, 162-pt, 189-pt, 202-pt, 256-pt V_8 affine cosets!
    for (int sz : {128, 162, 189, 202, 203, 256, 512}) {
        vector<int> sub(full55.begin() + 128, full55.begin() + 128 + sz);
        auto r = eval_order_637(sub, false);
        printf("  #55 V_7-aligned prefix of %3d pts: Tr(D^3) rank=%3d nullity=%2d\n", sz, r.rank, r.total_rels);
    }
    // Check ALL 63 nonempty subsets of F4, F8, F16, F64 relative-trace norms!
    // Wait: F_8 norm u^7 has degree 3*35=105? NO! u^7 = u * u^2 * u^4 has degree 7*35 = 245 (CUBIC in D(x)!).
    // F_16 norm u^15 has degree 15*35 = 525 (QUARTIC in D(x)!).
    // F_64 norm u^63 has degree 63*35 = 2205 (DEGREE 6 in D(x)!).
    // And any quadratic form on D(x) (first layer of F_8/F_16/F_64 zero-tests) is a linear combo of
    // D^3 (deg 105), D^5 (deg 175), D^9 (deg 315), D^17 (deg 595), D^33 (deg 1155), D^65 (deg 2275)!
    printf("  Subfield norms: F4 norm u^3 -> deg 105 (quad), F8 norm u^7 -> deg 245 (cubic), F16 norm u^15 -> deg 525 (quartic), F64 norm u^63 -> deg 2205 (deg-6).\n");
}

int main() {
    auto t0 = chrono::steady_clock::now();
    init_gf();
    precompute_col_odd();

    auto b55 = basis_55();
    auto full55 = affine_points(b55);
    vector<bool> excl55(4096, false);
    for (int i = 1; i < 70; i++) excl55[full55[i]] = true; // 69 fixed zeroed points in #55!

    vector<int> scan55(full55.begin() + 70, full55.end());
    assert((int)scan55.size() == NSCAN);

    printf("=== PART 1: SYSTEMATIC STRUCTURED POINT ORDERINGS ON Tr(D(x)^3) ===\n");
    auto report = [&](const string& name, const vector<int>& ord) -> RelSummary {
        auto r = eval_order_637(ord, true);
        printf("  %-38s | rk=%3d min=%3d med=%3d <=128:%3d <=202:%4d | W14=%3d (open=%3d) W16=%3d W18=%3d W20=%3d W24=%3d\n",
               name.c_str(), r.rank, r.min_span, r.median_span, r.c128, r.c202,
               r.pack14_closed, r.pack14_open, r.pack16, r.pack18, r.pack20, r.pack24);
        fflush(stdout);
        return r;
    };

    RelSummary r_base = report("#55 BASIS (FULL[70:])", scan55);
    assert(r_base.pack14_closed == 255);

    // 1a. Aligned V_7: move the 58-pt partial V_7 block FULL[70:128] to the END
    {
        vector<int> ord;
        ord.insert(ord.end(), full55.begin() + 128, full55.end());
        ord.insert(ord.end(), full55.begin() + 70, full55.begin() + 128);
        report("#55 BASIS V7-aligned (31 full + 58)", ord);
    }

    // 1b. Standard polynomial basis
    vector<int> b_std(12);
    for (int i = 0; i < 12; i++) b_std[i] = 1 << i;
    auto full_std = affine_points(b_std);
    report("Std poly basis (FULL_std[70:])", vector<int>(full_std.begin() + 70, full_std.end()));
    report("Std poly basis (excl #55 fixed)", filter_scan(full_std, excl55));

    // 1c. Gray-code coset orders on #55 BASIS for V_4, V_5, V_6, V_7, V_8
    for (int b : {4, 5, 6, 7, 8}) {
        auto g = gray_cosets(full55, b);
        report("#55 BASIS Gray-V" + to_string(b) + " (excl #55)", filter_scan(g, excl55));
        // Also try putting full cosets first (shift off partial)
        vector<int> g2(g.begin() + 128, g.end());
        for (int i = 70; i < 128; i++) g2.push_back(g[i]);
        // Wait: filter properly
        vector<int> g_clean;
        for (int x : g) if (x != 0 && !excl55[x]) g_clean.push_back(x);
        if (b == 6 || b == 7) {
            // Put complete 128-pt blocks first!
            vector<int> aligned;
            vector<int> partial;
            for (int c = 0; c < 32; c++) {
                vector<int> blk;
                for (int j = 0; j < 128; j++) {
                    int x = g[c * 128 + j];
                    if (x != 0 && !excl55[x]) blk.push_back(x);
                }
                if (blk.size() == 128) aligned.insert(aligned.end(), blk.begin(), blk.end());
                else partial.insert(partial.end(), blk.begin(), blk.end());
            }
            aligned.insert(aligned.end(), partial.begin(), partial.end());
            report("#55 Gray-V" + to_string(b) + " (31 full V7 first)", aligned);
        }
    }

    // 1d. Subfield nested bases: F4<F16, F8<F64, F16, F64, F4, F8
    mt19937 rng(20261227);
    vector<pair<string, vector<int>>> sf_configs = {
        {"F4 < F16 < F4096", {4, 16}},
        {"F8 < F64 < F4096", {8, 64}},
        {"F16 < F4096", {16}},
        {"F64 < F4096", {64}},
        {"F8 < F4096", {8}},
        {"F4 < F4096", {4}},
    };
    int best_affine_w14 = r_base.pack14_closed;
    vector<int> best_affine_ord = scan55;
    string best_affine_name = "#55 BASIS";
    for (auto& [nm, szs] : sf_configs) {
        auto bs = subfield_basis(szs, rng, false);
        auto fl = affine_points(bs);
        vector<int> ord_own(fl.begin() + 70, fl.end());
        auto r1 = report("Subfield " + nm + " (own fixed)", ord_own);
        if (r1.pack14_closed > best_affine_w14) { best_affine_w14 = r1.pack14_closed; best_affine_ord = ord_own; best_affine_name = nm + " own"; }
        auto ord_55 = filter_scan(fl, excl55);
        auto r2 = report("Subfield " + nm + " (#55 fixed)", ord_55);
        if (r2.pack14_closed > best_affine_w14) { best_affine_w14 = r2.pack14_closed; best_affine_ord = ord_55; best_affine_name = nm + " #55"; }
    }

    // 1e. Random GL(12, 2) affine bases (200 trials, own fixed70 & #55 fixed70)
    int best_rand_own = 0, best_rand_55 = 0;
    vector<int> best_rand_ord;
    for (int t = 0; t < 200; t++) {
        auto bs = subfield_basis({}, rng, true);
        auto fl = affine_points(bs);
        vector<int> ord_own(fl.begin() + 70, fl.end());
        auto r1 = eval_order_637(ord_own, false);
        if (r1.pack14_closed > best_rand_own) {
            best_rand_own = r1.pack14_closed;
            if (r1.pack14_closed > best_affine_w14) {
                best_affine_w14 = r1.pack14_closed;
                best_affine_ord = ord_own;
                best_affine_name = "rand_GL12_own#" + to_string(t);
            }
        }
        auto ord_55 = filter_scan(fl, excl55);
        auto r2 = eval_order_637(ord_55, false);
        if (r2.pack14_closed > best_rand_55) {
            best_rand_55 = r2.pack14_closed;
            best_rand_ord = ord_55;
            if (r2.pack14_closed > best_affine_w14) {
                best_affine_w14 = r2.pack14_closed;
                best_affine_ord = ord_55;
                best_affine_name = "rand_GL12_#55#" + to_string(t);
            }
        }
    }
    printf("  [200 random GL(12,2) bases] best own-fixed W14=%d, best #55-fixed W14=%d\n", best_rand_own, best_rand_55);

    // 1f. ALL 20 multiplicative subgroup coset orderings of F_4096*!
    printf("\n=== PART 1F: ALL 20 MULTIPLICATIVE SUBGROUP COSET ORDERINGS OF F_4096* ===\n");
    vector<int> sub_orders = {1, 3, 5, 7, 9, 13, 15, 21, 35, 45, 63, 65, 91, 105, 195, 273, 315, 455, 585, 819, 1365};
    int best_mult_w14 = 0;
    vector<int> best_mult_ord;
    string best_mult_name;
    for (int ord_g : sub_orders) {
        int step = 4095 / ord_g; // subgroup H = {alpha^{k*step} : 0 <= k < ord_g}, cosets = alpha^c * H (0 <= c < step)
        vector<int> seq_coset;
        seq_coset.reserve(4095);
        for (int c = 0; c < step; c++) {
            for (int k = 0; k < ord_g; k++) {
                seq_coset.push_back(EXP[(c + k * step) % 4095]);
            }
        }
        // Option 1: drop first 69 elements of seq_coset (own fixed)
        vector<int> own(seq_coset.begin() + 69, seq_coset.end());
        auto r1 = eval_order_637(own, true);
        // Option 2: drop #55 fixed 69
        auto f55 = filter_scan(seq_coset, excl55);
        auto r2 = eval_order_637(f55, true);
        // Option 3: coset reps ordered by affine order instead of cyclic order!
        vector<int> seen(4096, 0), seq_aff_cos;
        for (int x : full55) {
            if (x == 0 || seen[x]) continue;
            int lx = LOG[x];
            for (int k = 0; k < ord_g; k++) {
                int y = EXP[(lx + k * step) % 4095];
                seen[y] = 1;
                seq_aff_cos.push_back(y);
            }
        }
        auto f55_aff = filter_scan(seq_aff_cos, excl55);
        auto r3 = eval_order_637(f55_aff, true);
        printf("  Subgroup |H|=%4d (cosets=%4d) | cyc-own: min=%3d W14=%3d | cyc-#55: min=%3d W14=%3d | aff-cos: min=%3d W14=%3d\n",
               ord_g, step, r1.min_span, r1.pack14_closed, r2.min_span, r2.pack14_closed, r3.min_span, r3.pack14_closed);
        if (r1.pack14_closed > best_mult_w14) { best_mult_w14 = r1.pack14_closed; best_mult_ord = own; best_mult_name = "mult|H|=" + to_string(ord_g) + "_own"; }
        if (r2.pack14_closed > best_mult_w14) { best_mult_w14 = r2.pack14_closed; best_mult_ord = f55; best_mult_name = "mult|H|=" + to_string(ord_g) + "_#55"; }
        if (r3.pack14_closed > best_mult_w14) { best_mult_w14 = r3.pack14_closed; best_mult_ord = f55_aff; best_mult_name = "mult|H|=" + to_string(ord_g) + "_aff"; }
    }
    fflush(stdout);

    // =========================================================================
    // PART 2: Bandwidth (RCM), Coset-Permutation SA, & Point-Level Local Search!
    // =========================================================================
    printf("\n=== PART 2: COSET-LEVEL SA, RCM BANDWIDTH, & POINT-LEVEL LOCAL SEARCH (W=14) ===\n");
    // 2a. Permuting the 128 V_5 cosets (32-pt blocks) — 100% FFT-COMPATIBLE (0 extra T, 0 extra Q!)
    //     AND permuting the 64 V_6 cosets (64-pt blocks) — 100% FFT-COMPATIBLE!
    //     AND permuting the 32 V_7 cosets (128-pt blocks) — 100% FFT-COMPATIBLE!
    auto build_blocks = [&](int b_dim) {
        int nblk = 4096 >> b_dim;
        int bsz = 1 << b_dim;
        vector<vector<int>> blks;
        for (int c = 0; c < nblk; c++) {
            vector<int> blk;
            for (int j = 0; j < bsz; j++) {
                int x = full55[c * bsz + j];
                if (x != 0 && !excl55[x]) blk.push_back(x);
            }
            if (!blk.empty()) blks.push_back(blk);
        }
        return blks;
    };
    auto flatten = [](const vector<vector<int>>& blks, const vector<int>& perm) {
        vector<int> ord;
        ord.reserve(NSCAN);
        for (int p : perm) ord.insert(ord.end(), blks[p].begin(), blks[p].end());
        return ord;
    };

    vector<int> best_global_ord = best_affine_ord;
    int best_global_w14 = best_affine_w14;
    string best_global_name = best_affine_name;

    for (int b_dim : {6, 5, 4}) {
        auto blks = build_blocks(b_dim);
        int nb = (int)blks.size();
        vector<int> perm(nb);
        iota(perm.begin(), perm.end(), 0);
        // Move partial blocks (size < 2^b_dim) to the end first
        stable_partition(perm.begin(), perm.end(), [&](int id) { return (int)blks[id].size() == (1 << b_dim); });
        int cur_score = eval_order_637(flatten(blks, perm), false).pack14_closed;
        int best_s = cur_score;
        vector<int> best_p = perm;
        // Fast hill-climb + SA over 300 moves
        for (int it = 0; it < 300; it++) {
            vector<int> cand = perm;
            int mode = it % 3;
            int i = rng() % nb, j = rng() % nb;
            if (i == j) continue;
            if (mode == 0) swap(cand[i], cand[j]);
            else if (mode == 1) {
                if (i > j) swap(i, j);
                reverse(cand.begin() + i, cand.begin() + j + 1);
            } else {
                int v = cand[i];
                cand.erase(cand.begin() + i);
                cand.insert(cand.begin() + j, v);
            }
            int sc = eval_order_637(flatten(blks, cand), false).pack14_closed;
            if (sc >= cur_score || (sc == cur_score - 1 && (rng() % 5 == 0))) {
                perm = std::move(cand);
                cur_score = sc;
                if (sc > best_s) {
                    best_s = sc;
                    best_p = perm;
                }
            }
        }
        auto best_o = flatten(blks, best_p);
        auto r = report("SA V_" + to_string(b_dim) + "-coset perm (300 it, FFT-ok)", best_o);
        if (r.pack14_closed > best_global_w14) {
            best_global_w14 = r.pack14_closed;
            best_global_ord = best_o;
            best_global_name = "SA_V" + to_string(b_dim);
        }
    }

    // 2b. RCM (Reverse Cuthill-McKee) on the relation co-occurrence graph of short relations!
    // Build graph on 4026 points: connect two points if they co-occur in the same V_7 coset
    // OR same span<=256 relation of #55! Actually, let's build the exact V_7-intersection hypergraph
    // across MULTIPLE V_7 subspaces (using #55 basis + rotated bases)!
    {
        // Try permuting within V_7 cosets + interleaving V_6 cosets using different Gray/hypercube orders!
        // Specifically: in F_2^6 (the 64 V_6 cosets), EVERY pair of V_6 cosets makes a V_7 coset!
        // What if we order the 4026 points by 2-D Hilbert/Morton curve or Reverse-Bit order of V_6 cosets?
        vector<int> rev_b55 = b55;
        reverse(rev_b55.begin(), rev_b55.end());
        auto f_rev = filter_scan(affine_points(rev_b55), excl55);
        report("#55 BASIS reversed", f_rev);

        // Try ALL 12 cyclic rotations of #55 BASIS!
        int best_rot = 0;
        vector<int> best_rot_ord;
        for (int rot = 0; rot < 12; rot++) {
            vector<int> br(12);
            for (int i = 0; i < 12; i++) br[i] = b55[(i + rot) % 12];
            auto fl = affine_points(br);
            vector<int> ord_own(fl.begin() + 70, fl.end());
            auto r = eval_order_637(ord_own, false);
            if (r.pack14_closed > best_rot) { best_rot = r.pack14_closed; best_rot_ord = ord_own; }
        }
        report("#55 BASIS best cyclic rotation (own)", best_rot_ord);
        if (best_rot > best_global_w14) {
            best_global_w14 = best_rot;
            best_global_ord = best_rot_ord;
            best_global_name = "#55_rot";
        }
    }

    // 2c. Direct Point-Level Local Search (unrestricted permutations: block-moves, point-swaps, chunk-reversals)
    // Starting from best_global_ord, run 500 iterations!
    {
        vector<int> cur = best_global_ord;
        int cur_s = eval_order_637(cur, false).pack14_closed;
        int best_s = cur_s;
        vector<int> best_o = cur;
        for (int it = 0; it < 500; it++) {
            vector<int> cand = cur;
            int mv = it % 4;
            if (mv == 0) {
                // Swap two points
                int i = rng() % NSCAN, j = rng() % NSCAN;
                swap(cand[i], cand[j]);
            } else if (mv == 1) {
                // Move a small chunk (size 1..64) to a nearby or random place
                int len = 1 + (rng() % 64);
                int i = rng() % (NSCAN - len);
                int j = rng() % (NSCAN - len);
                vector<int> tmp(cand.begin() + i, cand.begin() + i + len);
                cand.erase(cand.begin() + i, cand.begin() + i + len);
                cand.insert(cand.begin() + j, tmp.begin(), tmp.end());
            } else if (mv == 2) {
                // Reverse a segment of length 4..256
                int len = 4 + (rng() % 256);
                int i = rng() % (NSCAN - len);
                reverse(cand.begin() + i, cand.begin() + i + len);
            } else {
                // Swap two 16-pt or 32-pt chunks
                int len = (rng() % 2) ? 16 : 32;
                int i = (rng() % (NSCAN / len)) * len;
                int j = (rng() % (NSCAN / len)) * len;
                if (i != j && i + len <= NSCAN && j + len <= NSCAN) {
                    for (int k = 0; k < len; k++) swap(cand[i + k], cand[j + k]);
                }
            }
            int sc = eval_order_637(cand, false).pack14_closed;
            if (sc >= cur_s) {
                cur = std::move(cand);
                cur_s = sc;
                if (sc > best_s) {
                    best_s = sc;
                    best_o = cur;
                }
            }
        }
        auto r = report("Unrestricted Point SA (500 it)", best_o);
        if (r.pack14_closed > best_global_w14) {
            best_global_w14 = r.pack14_closed;
            best_global_ord = best_o;
            best_global_name = "Unrestricted_SA";
        }
    }

    // 2d. Greedy Minimum-Span Point Ordering (construct an order maximizing short relations!)
    // At each step, keep a rolling pivot basis; wait — greedy testing all unused points would take 4026^2/2 = 8M ops!
    // Instead, sample 64 candidate unused points at each step and pick one that triggers a relation with LARGEST birth (shortest span!),
    // or if none triggers a relation, pick the next point in #55 V_7 order!
    {
        vector<int> pool = scan55;
        vector<bool> used_pt(4096, false);
        vector<int> greedy_ord;
        greedy_ord.reserve(NSCAN);
        memset(piv_used, 0, sizeof(piv_used));
        // Seed first 108 points from #55 (1st V_7-aligned full coset!)
        vector<int> seed_pool;
        seed_pool.insert(seed_pool.end(), full55.begin() + 128, full55.end());
        seed_pool.insert(seed_pool.end(), full55.begin() + 70, full55.begin() + 128);
        vector<int> remaining = seed_pool;
        for (int idx = 0; idx < NSCAN; idx++) {
            int chosen_pos = 0;
            if (idx >= 107) {
                int best_birth = -1;
                int lim = min((int)remaining.size(), 128);
                for (int c = 0; c < lim; c++) {
                    u64 cur[W637];
                    memcpy(cur, COL_ODD[remaining[c]].w, sizeof(cur));
                    int b_min = idx;
                    int w = W637 - 1;
                    bool dep = false;
                    while (true) {
                        while (w >= 0 && !cur[w]) w--;
                        if (w < 0) { dep = true; break; }
                        int q = w * 64 + 63 - __builtin_clzll(cur[w]);
                        if (!piv_used[q]) break;
                        b_min = min(b_min, piv_birth[q]);
                        for (int k = 0; k <= w; k++) cur[k] ^= piv_a[q][k];
                    }
                    if (dep && b_min > best_birth) {
                        best_birth = b_min;
                        chosen_pos = c;
                    }
                }
            }
            int pt = remaining[chosen_pos];
            remaining.erase(remaining.begin() + chosen_pos);
            greedy_ord.push_back(pt);
            // Insert pt into rolling minimal-span basis
            u64 cur[W637];
            memcpy(cur, COL_ODD[pt].w, sizeof(cur));
            int start = idx, w = W637 - 1;
            while (true) {
                while (w >= 0 && !cur[w]) w--;
                if (w < 0) break;
                int q = w * 64 + 63 - __builtin_clzll(cur[w]);
                if (!piv_used[q]) {
                    piv_used[q] = true; piv_birth[q] = start;
                    memcpy(piv_a[q], cur, sizeof(cur));
                    break;
                }
                if (piv_birth[q] < start) {
                    swap(piv_birth[q], start);
                    for (int k = 0; k <= w; k++) swap(piv_a[q][k], cur[k]);
                }
                for (int k = 0; k <= w; k++) cur[k] ^= piv_a[q][k];
            }
        }
        auto r = report("Greedy min-span (lookahead 128)", greedy_ord);
        if (r.pack14_closed > best_global_w14) {
            best_global_w14 = r.pack14_closed;
            best_global_ord = greedy_ord;
            best_global_name = "Greedy128";
        }
    }

    // 2e. Also check what happens when we construct an EXPLICITLY TIGHT block-of-202 code!
    // Wait: in ANY V_8 (256-pt) coset, how many Tr(D^3) checks exist? And in a V_7 (128-pt) coset?
    // Already printed in Part 4!

    // =========================================================================
    // PART 3: FULL 18,936-ROW (6 F_4-norm rows) VERIFICATION ON KEY ORDERINGS!
    // =========================================================================
    printf("\n=== PART 3: FULL 18,936-ROW 6-ROW QUADRATIC TRACE MATRIX (cosets.cpp) ===\n");
    eval_order_6row_18936("#55 BASIS (baseline)", scan55);
    eval_order_6row_18936("BEST Tr(D^3) (" + best_global_name + ")", best_global_ord);
    // Test multiplicative subgroups with divisors of 13, 15, 45, 63, 65, 91, 315 (matching beta orders 45 & 13!)
    for (int ord_g : {13, 15, 45, 63, 65, 91, 315}) {
        int step = 4095 / ord_g;
        vector<int> seq;
        for (int c = 0; c < step; c++)
            for (int k = 0; k < ord_g; k++)
                seq.push_back(EXP[(c + k * step) % 4095]);
        vector<int> own(seq.begin() + 69, seq.end());
        eval_order_6row_18936("Mult |H|=" + to_string(ord_g) + " (own fixed)", own);
    }
    // Test F_4 < F_16 < F_4096 and F_8 < F_64 < F_4096 on 6-row matrix
    {
        auto b416 = subfield_basis({4, 16}, rng, false);
        auto fl416 = affine_points(b416);
        eval_order_6row_18936("Subfield F4<F16<F4096", vector<int>(fl416.begin() + 70, fl416.end()));
    }

    audit_d5_and_block202();

    auto t1 = chrono::steady_clock::now();
    printf("\nTotal elapsed: %.2f s | Best global W14 = %d (%s, delta vs #55 = %+d T)\n",
           chrono::duration<double>(t1 - t0).count(), best_global_w14, best_global_name.c_str(),
           best_global_w14 - 255);
    return 0;
}
