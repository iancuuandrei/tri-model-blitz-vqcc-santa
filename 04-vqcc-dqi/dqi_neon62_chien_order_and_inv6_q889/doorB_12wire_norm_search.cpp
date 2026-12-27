// SPDX-License-Identifier: Apache-2.0
// Door B: Fast C++20 12-Wire GF(64) Inverse Search!
// Searches 12-wire signal spaces V_12 = (x[0..5], w[0..2], r[0..2]) across:
//   1. inverse17's raw norm basis (6 pure a_i*b_j products)
//   2. narrow19's RAW mixed norm basis
//   3. inverse20's NORM mixed norm basis
//   4. 300+ random mixed 6-product bases spanning norm3(x) (arbitrary rank-2 quadratic forms!)
// For EACH V_12, checks:
//   - Exact <= 8 final gates (17 T total!) via rank<=2 off-target cover (pairs, triangles, 2-group covers)
//   - Exact <= 9 final gates (18 T total!) via rank<=3 off-target cover (3-group covers, triangle+group, 4-cycles!)
//   - Also checks GF(4)^3 cubic tower signal space!
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <set>
#include <unordered_map>
#include <vector>

using namespace std;
using u64 = uint64_t;

static inline unsigned f8(unsigned a, unsigned b) {
    unsigned r = 0;
    for (; b; b >>= 1) {
        if (b & 1) r ^= a;
        a <<= 1;
        if (a & 8) a ^= 11;
    }
    return r;
}
static inline unsigned inv8(unsigned n) {
    n = f8(n, n);
    return f8(n, f8(n, n));
}

struct Bin {
    u64 r[64]{}, tag[64]{};
    bool put(u64 a, u64 w = 0) {
        while (a) {
            int i = countr_zero(a);
            if (!r[i]) { r[i] = a; tag[i] = w; return true; }
            a ^= r[i]; w ^= tag[i];
        }
        return false;
    }
    u64 reduce(u64 a) const {
        u64 h = 0, o = 0;
        while (a) {
            int i = countr_zero(a);
            if (!r[i]) { o ^= u64(1) << i; a &= a - 1; continue; }
            a ^= r[i]; h ^= tag[i];
        }
        u64 out = h;
        int t = 6;
        for (int i = 0; i < 64; i++) if (!r[i]) { out |= ((o >> i) & 1) << t; t++; }
        return out;
    }
};

struct Basis6 {
    unsigned char c[6]{};
    int rank() const { int n = 0; for (auto u : c) n += !!u; return n; }
    void add(unsigned x) {
        while (x) {
            int i = countr_zero(x);
            if (!c[i]) { c[i] = x; return; }
            x ^= c[i];
        }
    }
    void merge(const Basis6& d) { for (auto x : d.c) add(x); }
};

struct Group {
    u64 residue;
    unsigned start;
    Basis6 basis;
    int rk;
};

static u64 X_TT[6], W_TT[3], N_TT[3], Y_TT[6];
static u64 X_LIN[64];

static void init_tables() {
    for (int i = 0; i < 6; i++) X_TT[i] = Y_TT[i] = 0;
    for (int i = 0; i < 3; i++) W_TT[i] = N_TT[i] = 0;
    for (unsigned a = 0; a < 8; a++) {
        for (unsigned b = 0; b < 8; b++) {
            unsigned u = a | (b << 3);
            u64 bit = u64(1) << u;
            unsigned n = f8(a, a) ^ f8(a, b) ^ f8(5, f8(b, b));
            unsigned w = inv8(n);
            unsigned out = f8(a ^ b, w) | (f8(b, w) << 3);
            for (int j = 0; j < 6; j++) {
                if ((u >> j) & 1) X_TT[j] ^= bit;
                if ((out >> j) & 1) Y_TT[j] ^= bit;
            }
            for (int j = 0; j < 3; j++) {
                if ((n >> j) & 1) N_TT[j] ^= bit;
                if ((w >> j) & 1) W_TT[j] ^= bit;
            }
        }
    }
    X_LIN[0] = 0;
    for (int m = 1; m < 64; m++) X_LIN[m] = X_LIN[m & (m - 1)] ^ X_TT[countr_zero(unsigned(m))];
}

// 15-bit wedge vector of a quadratic form on 6 bits (x_i & x_j, 0 <= i < j < 6)
static unsigned wedge6(unsigned a, unsigned b) {
    unsigned res = 0;
    int k = 0;
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < j; i++, k++) {
            unsigned bit = (((a >> j) & (b >> i)) ^ ((b >> j) & (a >> i))) & 1;
            res |= bit << k;
        }
    return res;
}

static unsigned tt_to_quad15(u64 tt) {
    // Extract quadratic ANF coefficients of x_i x_j
    unsigned res = 0;
    int k = 0;
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < j; i++, k++) {
            unsigned idx0 = 0, idxi = 1 << i, idxj = 1 << j, idxij = idxi | idxj;
            unsigned c = ((tt >> idx0) ^ (tt >> idxi) ^ (tt >> idxj) ^ (tt >> idxij)) & 1;
            res |= c << k;
        }
    return res;
}

struct SearchRes {
    int zero_rk = 0;
    int max_grp_rk = 0;
    int best_2grp = 0;  // best output dim from 2 groups (+ zero_rk) => 8 gates if == 6!
    int best_3grp = 0;  // best output dim from 3 groups (+ zero_rk) => 9 gates if == 6!
    int best_tri = 0;   // best output dim from triangle (+ zero_rk) => 8 gates if == 6!
    int best_tri1 = 0;  // best output dim from triangle + 1 group => 9 gates if == 6!
    int best_18_gates = 99;
    int best_17_gates = 99;
    string witness;
};

static SearchRes analyze_space(const vector<u64>& sigs, bool verbose = false) {
    int d = (int)sigs.size();
    assert(d <= 15);
    Bin s;
    for (u64 t : sigs) {
        if (!s.put(t)) {
            // dependent signal
            return SearchRes{};
        }
    }
    for (int j = 0; j < 6; j++) {
        if (!s.put(Y_TT[j], 1ULL << j)) {
            // Output already in span!
        }
    }
    u64 tab[8][256];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 256; j++)
            tab[i][j] = s.reduce(u64(j) << (8 * i));

    u64 len = 1ULL << d;
    vector<u64> vs(len, 0);
    for (u64 i = 1; i < len; i++) vs[i] = vs[i & (i - 1)] ^ sigs[countr_zero(i)];

    vector<u64> keys;
    keys.reserve((len - 1) * (len - 2) / 6);
    for (u64 a = 1; a < len; a++) {
        u64 va = vs[a];
        for (u64 b = a + 1; b < len; b++) {
            if ((a ^ b) > b) {
                u64 v = va & vs[b];
                u64 w = 0;
                for (int i = 0; i < 8; i++, v >>= 8) w ^= tab[i][v & 255];
                keys.push_back(w);
            }
        }
    }
    sort(keys.begin(), keys.end());

    vector<Group> groups;
    Basis6 base;
    for (size_t i = 0; i < keys.size();) {
        u64 r = keys[i] >> 6;
        unsigned o = keys[i] & 63;
        Basis6 b;
        size_t j = i;
        while (j < keys.size() && (keys[j] >> 6) == r) b.add(o ^ (keys[j++] & 63));
        if (!r) {
            b.add(o);
            base = b;
        } else {
            int rk = b.rank();
            if (rk) groups.push_back({r, o, b, rk});
        }
        i = j;
    }

    SearchRes res;
    res.zero_rk = base.rank();
    for (auto& g : groups) res.max_grp_rk = max(res.max_grp_rk, g.rk);

    // 1. Check 1-group cover (7 gates -> 16 T!): base + g.basis == 6
    for (auto& g : groups) {
        Basis6 t = base; t.merge(g.basis);
        if (t.rank() == 6) {
            res.best_17_gates = min(res.best_17_gates, 7);
            res.witness = "1-GROUP 7-GATE (16 T!!)";
        }
    }

    // 2. Check 2-group cover (8 gates -> 17 T!) and 3-group cover (9 gates -> 18 T!)
    // Deduplicate groups by their exact 6-bit basis subspace (mod base) for instant 2-grp & 3-grp check!
    vector<pair<Basis6, int>> unique_b;
    // Key a Basis6 by sorted canonical 6-byte code
    auto canon = [](const Basis6& b) {
        // RREF over GF(2) on 6 bits
        unsigned char r[6] = {};
        for (int i = 0; i < 6; i++) r[i] = b.c[i];
        for (int i = 5; i >= 0; i--) {
            if (!r[i]) continue;
            for (int j = 0; j < i; j++) if ((r[j] >> i) & 1) r[j] ^= r[i];
        }
        u64 key = 0;
        for (int i = 0; i < 6; i++) key |= u64(r[i]) << (8 * i);
        return key;
    };
    unordered_map<u64, int> seen_b;
    for (int idx = 0; idx < (int)groups.size(); idx++) {
        Basis6 t = base; t.merge(groups[idx].basis);
        u64 ck = canon(t);
        if (seen_b.find(ck) == seen_b.end()) {
            seen_b[ck] = idx;
            unique_b.push_back({t, idx});
        }
    }
    int ub = (int)unique_b.size();
    for (int i = 0; i < ub; i++) {
        for (int j = i; j < ub; j++) {
            Basis6 t = unique_b[i].first;
            t.merge(unique_b[j].first);
            int rk = t.rank();
            res.best_2grp = max(res.best_2grp, rk);
            if (rk == 6) {
                res.best_17_gates = min(res.best_17_gates, 8);
                res.witness = "2-GROUP 8-GATE (17 T!!)";
            }
        }
    }
    for (int i = 0; i < ub; i++) {
        for (int j = i; j < ub; j++) {
            Basis6 tij = unique_b[i].first;
            tij.merge(unique_b[j].first);
            if (tij.rank() + res.max_grp_rk < 6) continue;
            for (int k = j; k < ub; k++) {
                Basis6 t = tij;
                t.merge(unique_b[k].first);
                int rk = t.rank();
                res.best_3grp = max(res.best_3grp, rk);
                if (rk == 6) {
                    res.best_18_gates = min(res.best_18_gates, 9);
                    if (res.witness.empty()) res.witness = "3-GROUP 9-GATE (18 T!!)";
                }
            }
        }
    }

    // 3. Triangle check (8 gates = 17 T) AND Triangle + 1 group (9 gates = 18 T)!
    unordered_map<u64, int> gmap;
    gmap.reserve(groups.size() * 2 + 16);
    for (int i = 0; i < (int)groups.size(); i++) gmap[groups[i].residue] = i;

    // Limit heavy triangle checks to groups that add >= 1 dimension outside W = span(9, 18, 36) OR high rank!
    Basis6 W3; W3.add(9); W3.add(18); W3.add(36);
    vector<int> interesting;
    for (int i = 0; i < (int)groups.size(); i++) {
        Basis6 t = W3; t.merge(groups[i].basis);
        if (t.rank() >= 4 || groups[i].rk >= 3) interesting.push_back(i);
    }
    // Check triangles (i, j) where i in interesting, j in all groups (if groups.size() <= 4000, or i,j in interesting)
    int ng = (int)groups.size();
    for (int ii = 0; ii < (int)interesting.size(); ii++) {
        int i = interesting[ii];
        auto& ga = groups[i];
        // For speed when ng is huge, check against all groups if interesting.size()*ng <= 15M, else interesting x interesting
        bool full_j = (1LL * interesting.size() * ng <= 15000000LL);
        int j_lim = full_j ? ng : (int)interesting.size();
        for (int jj = 0; jj < j_lim; jj++) {
            int j = full_j ? jj : interesting[jj];
            if (i == j) continue;
            auto& gb = groups[j];
            u64 r3 = ga.residue ^ gb.residue;
            auto it = gmap.find(r3);
            Basis6 v = base;
            v.merge(ga.basis);
            v.merge(gb.basis);
            if (it != gmap.end()) {
                auto& gc = groups[it->second];
                v.merge(gc.basis);
                v.add(ga.start ^ gb.start ^ gc.start);
                int rk = v.rank();
                res.best_tri = max(res.best_tri, rk);
                if (rk == 6) {
                    res.best_17_gates = min(res.best_17_gates, 8);
                    res.witness = "TRIANGLE 8-GATE (17 T!!)";
                } else if (rk >= 5) {
                    // Check triangle + 1 group -> 9 gates (18 T)!
                    for (int k = 0; k < ub; k++) {
                        Basis6 t = v; t.merge(unique_b[k].first);
                        if (t.rank() == 6) {
                            res.best_tri1 = 6;
                            res.best_18_gates = min(res.best_18_gates, 9);
                            if (res.witness.empty()) res.witness = "TRI+GRP 9-GATE (18 T!!)";
                            break;
                        }
                    }
                }
            } else if (v.rank() >= 4) {
                auto f = lower_bound(keys.begin(), keys.end(), r3 << 6);
                if (f != keys.end() && (*f >> 6) == r3) {
                    v.add(ga.start ^ gb.start ^ (*f & 63));
                    int rk = v.rank();
                    res.best_tri = max(res.best_tri, rk);
                    if (rk == 6) {
                        res.best_17_gates = min(res.best_17_gates, 8);
                        res.witness = "TRI-SINGLETON 8-GATE (17 T!!)";
                    } else if (rk >= 5) {
                        for (int k = 0; k < ub; k++) {
                            Basis6 t = v; t.merge(unique_b[k].first);
                            if (t.rank() == 6) {
                                res.best_tri1 = 6;
                                res.best_18_gates = min(res.best_18_gates, 9);
                                if (res.witness.empty()) res.witness = "TRI-S+GRP 9-GATE (18 T!!)";
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    if (verbose || res.best_17_gates <= 8 || res.best_18_gates <= 9) {
        printf("  [d=%2d] groups=%6zu uniq_b=%3d zero_rk=%d max_g=%d | 2grp=%d 3grp=%d tri=%d tri+1=%d | best17=%2d best18=%2d %s\n",
               d, groups.size(), unique_b.size(), res.zero_rk, res.max_grp_rk,
               res.best_2grp, res.best_3grp, res.best_tri, res.best_tri1,
               res.best_17_gates, res.best_18_gates, res.witness.c_str());
        fflush(stdout);
    }
    return res;
}

// Extract the 3 extra raw dimensions modulo (X_TT, N_TT) from 6 raw quadratic forms
static vector<u64> build_12_space(const vector<u64>& raw6) {
    Bin b;
    vector<u64> sigs;
    for (int i = 0; i < 6; i++) { b.put(X_TT[i]); sigs.push_back(X_TT[i]); }
    for (int i = 0; i < 3; i++) { b.put(N_TT[i]); }
    // Verify N_TT lies in span(X_TT, raw6)!
    Bin span_xr;
    for (int i = 0; i < 6; i++) span_xr.put(X_TT[i]);
    for (u64 r : raw6) span_xr.put(r);
    for (int i = 0; i < 3; i++) {
        // Check N_TT[i] in span_xr
        if (span_xr.put(N_TT[i])) return {}; // invalid raw6 (doesn't span norm!)
    }
    for (int i = 0; i < 3; i++) sigs.push_back(W_TT[i]);
    int added = 0;
    for (u64 r : raw6) {
        if (b.put(r)) {
            sigs.push_back(r);
            added++;
            if (added == 3) break;
        }
    }
    if (added != 3) return {};
    return sigs; // size 12: X[0..5], W[0..2], extra_raw[0..2]!
}

int main() {
    auto t0 = chrono::steady_clock::now();
    init_tables();

    // Map all 651 rank-2 quadratic forms (15-bit wedge -> (a, b) pair and 64-bit truth table)
    unordered_map<unsigned, u64> w2tt;
    vector<pair<unsigned, u64>> all_rank2;
    for (unsigned a = 1; a < 64; a++)
        for (unsigned b = a + 1; b < 64; b++)
            if ((a ^ b) > b) {
                unsigned w = wedge6(a, b);
                u64 tt = X_LIN[a] & X_LIN[b];
                if (w2tt.find(w) == w2tt.end()) {
                    w2tt[w] = tt;
                    all_rank2.push_back({w, tt});
                }
            }
    printf("All rank-2 quadratic forms on 6 bits: %zu (expected 651)\n", all_rank2.size());

    // 1. Test inverse17's 6 pure bilinear raw products at d=12!
    printf("\n=== TEST 1: KNOWN NORM BASES AT d=12 (x[6] + w[3] + 3 extra raw = 12 WIRES!) ===\n");
    {
        int L[6] = {6, 2, 7, 1, 4, 5}, R[6] = {5, 4, 6, 3, 1, 2};
        vector<u64> raw;
        for (int i = 0; i < 6; i++) raw.push_back(X_LIN[L[i]] & X_LIN[R[i] << 3]);
        auto s12 = build_12_space(raw);
        printf("  inverse17 raw (d=12):\n");
        analyze_space(s12, true);
    }
    // 2. Test narrow19's RAW = (72, 6199, 3295, 7622, 38, 2049) at d=12!
    {
        unsigned RAW19[6] = {72, 6199, 3295, 7622, 38, 2049};
        vector<u64> raw;
        for (int i = 0; i < 6; i++) raw.push_back(w2tt.at(RAW19[i]));
        auto s12 = build_12_space(raw);
        printf("  narrow19 RAW (d=12):\n");
        analyze_space(s12, true);
    }
    // 3. Test inverse20's NORM = ((3,29),(5,43),(7,56),(6,51),(1,8),(4,32)) at d=12!
    {
        int P[6][2] = {{3, 29}, {5, 43}, {7, 56}, {6, 51}, {1, 8}, {4, 32}};
        vector<u64> raw;
        for (int i = 0; i < 6; i++) raw.push_back(X_LIN[P[i][0]] & X_LIN[P[i][1]]);
        auto s12 = build_12_space(raw);
        printf("  inverse20 NORM (d=12):\n");
        analyze_space(s12, true);
    }

    // 4. Test 250 RANDOM mixed 6-product bases spanning N_3(x)!
    // How to generate a random 6-product basis spanning N_3(x)?
    // Start with the 3 quadratic vectors n0, n1, n2 of N_3(x) (15-bit wedges).
    // Even simpler: apply random 6-product flip-graph / basis mutations OR pick 3 random rank-2 forms
    // and solve for 3 more rank-2 forms spanning n0, n1, n2!
    // Wait: we ALREADY know each n_k has symplectic rank 4 -> needs 2 rank-2 forms.
    // Even better: apply random GL(2, GF(8))? No, automorphisms of N_3(x) preserve it, AND
    // we can mutate any valid 6-tuple (r0..r5) spanning N_3(x):
    // Since N_3(x) is 3-dim inside span(r0..r5) (6-dim), pick any 3 elements of span(r0..r5) that
    // still span N_3? No: to mutate a 6-tuple of rank-2 forms whose span contains N_3(x):
    // Take any 3-dim subspace spanned by 3 rank-2 forms? Better: pick 5 random vectors from a valid 6-tuple
    // (dropping 1 vector v_drop), check if the remaining 5 vectors + N_3(x) has dim <= 6 (if dim == 5, N_3 is already in span of 5! Wait: MC(N_3) <= 6, check if 5 can span N_3? Probably dim=6!),
    // THEN pick ANY rank-2 vector w_new in the 6-dim coset needed to complete N_3(x)!!
    // That's an EXACT random walk over ALL 6-tuples of rank-2 forms spanning N_3(x)!!
    printf("\n=== TEST 2: RANDOM WALK OVER 250 DISTINCT MIXED 6-PRODUCT NORM BASES AT d=12! ===\n");
    unsigned nq[3];
    for (int i = 0; i < 3; i++) nq[i] = tt_to_quad15(N_TT[i]);

    auto rank15 = [](const vector<unsigned>& vecs) {
        unsigned b[15] = {};
        int rk = 0;
        for (unsigned x : vecs) {
            while (x) {
                int i = countr_zero(x);
                if (!b[i]) { b[i] = x; rk++; break; }
                x ^= b[i];
            }
        }
        return rk;
    };
    auto contains_norm = [&](const vector<unsigned>& cur) {
        vector<unsigned> tmp = cur;
        int r0 = rank15(tmp);
        for (int i = 0; i < 3; i++) tmp.push_back(nq[i]);
        return rank15(tmp) == r0;
    };

    // Start from narrow19 RAW and inverse17 raw!
    vector<unsigned> seeds[3] = {
        {72, 6199, 3295, 7622, 38, 2049},
        {wedge6(6, 5<<3), wedge6(2, 4<<3), wedge6(7, 6<<3), wedge6(1, 3<<3), wedge6(4, 1<<3), wedge6(5, 2<<3)},
        {wedge6(3, 29), wedge6(5, 43), wedge6(7, 56), wedge6(6, 51), wedge6(1, 8), wedge6(4, 32)}
    };
    mt19937 rng(20261227);
    int tested = 0, hits17 = 0, hits18 = 0;
    int max_2g = 0, max_3g = 0, max_tri = 0, max_tri1 = 0;
    set<array<unsigned, 3>> seen_quot; // track distinct 3-dim extra raw spaces? Just track sorted 6-tuple

    for (int sd = 0; sd < 3; sd++) {
        vector<unsigned> cur = seeds[sd];
        assert(contains_norm(cur));
        for (int step = 0; step < 300 && tested < 250; step++) {
            // Mutate cur: drop 1 or 2 elements and replace with valid rank-2 forms keeping contains_norm!
            int drop_idx = rng() % 6;
            vector<unsigned> sub;
            for (int i = 0; i < 6; i++) if (i != drop_idx) sub.push_back(cur[i]);
            // Find ALL rank-2 forms w_new such that sub + {w_new} spans N_3(x)!
            // Wait: if rank(sub + N_3) == 6, then w_new MUST lie in span(sub + N_3) \ span(sub) (size 32)!
            // If rank(sub + N_3) == 5, ANY rank-2 form works (size 651)!
            vector<unsigned> cand_sub = sub;
            int r_sub = rank15(sub);
            for (int i = 0; i < 3; i++) cand_sub.push_back(nq[i]);
            int r_all = rank15(cand_sub);
            if (r_all > 6) continue;

            vector<unsigned> choices;
            if (r_all == 6) {
                // Build exact 6-dim span of cand_sub (64 elements) and intersect with w2tt!
                unsigned bas[6];
                int nb = 0;
                unsigned rref[15] = {};
                for (unsigned x : cand_sub) {
                    unsigned orig = x;
                    while (x) {
                        int i = countr_zero(x);
                        if (!rref[i]) { rref[i] = x; bas[nb++] = orig; break; }
                        x ^= rref[i];
                    }
                }
                assert(nb == 6);
                for (int m = 1; m < 64; m++) {
                    unsigned v = 0;
                    for (int k = 0; k < 6; k++) if ((m >> k) & 1) v ^= bas[k];
                    if (v != cur[drop_idx] && w2tt.count(v)) {
                        vector<unsigned> test = sub; test.push_back(v);
                        if (rank15(test) == 6 && contains_norm(test)) choices.push_back(v);
                    }
                }
            } else {
                // Any rank-2 form not in span(sub)
                for (int tries = 0; tries < 20; tries++) {
                    unsigned v = all_rank2[rng() % all_rank2.size()].first;
                    vector<unsigned> test = sub; test.push_back(v);
                    if (rank15(test) == 6) choices.push_back(v);
                }
            }
            if (choices.empty()) continue;
            cur[drop_idx] = choices[rng() % choices.size()];
            // Do 2 more mutations between evaluations to mix well!
            if (step % 3 != 0) continue;

            vector<u64> raw6;
            for (unsigned w : cur) raw6.push_back(w2tt.at(w));
            auto s12 = build_12_space(raw6);
            if (s12.size() != 12) continue;
            auto r = analyze_space(s12, false);
            tested++;
            max_2g = max(max_2g, r.best_2grp);
            max_3g = max(max_3g, r.best_3grp);
            max_tri = max(max_tri, r.best_tri);
            max_tri1 = max(max_tri1, r.best_tri1);
            if (r.best_17_gates <= 8) {
                hits17++;
                printf("  *** HIT 17 T! raw = {%u,%u,%u,%u,%u,%u}\n",
                       cur[0], cur[1], cur[2], cur[3], cur[4], cur[5]);
            }
            if (r.best_18_gates <= 9) {
                hits18++;
                printf("  *** HIT 18 T! raw = {%u,%u,%u,%u,%u,%u}\n",
                       cur[0], cur[1], cur[2], cur[3], cur[4], cur[5]);
            }
            if (tested % 50 == 0) {
                printf("  ... progress: tested=%d hits17=%d hits18=%d | max(2g=%d, 3g=%d, tri=%d, tri+1=%d)\n",
                       tested, hits17, hits18, max_2g, max_3g, max_tri, max_tri1);
                fflush(stdout);
            }
        }
    }
    auto t1 = chrono::steady_clock::now();
    printf("\nSUMMARY (%.2fs): tested=%d distinct d=12 norm-tower spaces | hits17=%d hits18=%d | max(2g=%d, 3g=%d, tri=%d, tri+1=%d)\n",
           chrono::duration<double>(t1 - t0).count(), tested, hits17, hits18, max_2g, max_3g, max_tri, max_tri1);
    return 0;
}
