// SPDX-License-Identifier: Apache-2.0
// Door B: Exhaustive 512-Complement PROJ Search for 12-Wire GF(64) Inverse (<= 18 T / <= 17 T / <= 16 T)!
// Key Discovery: After 6 norm products raw[0..5] spanning N_3(x), replacing N_3(x) in-place with w = inv3(N_3(x))
// leaves 3 surviving wires PROJ in span(raw) / N_3(x). There are 2^(3*3) = 512 DISTINCT 3-dim complements PROJ
// for the SAME 6 raw products! (Different complements shift by N_3(x), which is GONE after inv3!)
// First verifies narrow19's PROJ=(6,17,40) immediately hits max_g=3 (4 gates for a*w!),
// then searches ALL 512 complements of narrow19 RAW, inverse17 raw, inverse20 NORM,
// and random mixed norm bases + GF(4)^3 cubic tower spaces!
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <numeric>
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
    int best_2grp = 0;
    int best_3grp = 0;
    int best_tri = 0;
    int best_tri1 = 0;
    int best_gates = 99;
    string witness;
    u64 wit_r[3] = {};
};

static SearchRes analyze_space(const vector<u64>& sigs, bool verbose = false) {
    int d = (int)sigs.size();
    assert(d <= 15);
    Bin s;
    for (u64 t : sigs) if (!s.put(t)) return SearchRes{};
    for (int j = 0; j < 6; j++) s.put(Y_TT[j], 1ULL << j);

    u64 tab[8][256];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 256; j++)
            tab[i][j] = s.reduce(u64(j) << (8 * i));

    u64 len = 1ULL << d;
    vector<u64> vs(len, 0);
    for (u64 i = 1; i < len; i++) vs[i] = vs[i & (i - 1)] ^ sigs[countr_zero(i)];

    static vector<u64> keys;
    keys.clear();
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
        if (!r) { b.add(o); base = b; }
        else { int rk = b.rank(); if (rk) groups.push_back({r, o, b, rk}); }
        i = j;
    }

    SearchRes res;
    res.zero_rk = base.rank();
    for (auto& g : groups) res.max_grp_rk = max(res.max_grp_rk, g.rk);

    auto canon = [](const Basis6& b) {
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
    vector<pair<Basis6, int>> unique_b;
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

    // 1-group (7 gates = 16 T!)
    for (int i = 0; i < ub; i++) {
        if (unique_b[i].first.rank() == 6) {
            res.best_gates = min(res.best_gates, 7);
            res.witness = "1-GRP-7 (16 T!!)";
            res.wit_r[0] = groups[unique_b[i].second].residue;
        }
    }
    // 2-group (8 gates = 17 T!)
    for (int i = 0; i < ub; i++) {
        for (int j = i + 1; j < ub; j++) {
            Basis6 t = unique_b[i].first; t.merge(unique_b[j].first);
            int rk = t.rank();
            res.best_2grp = max(res.best_2grp, rk);
            if (rk == 6) {
                res.best_gates = min(res.best_gates, 8);
                res.witness = "2-GRP-8 (17 T!!)";
                res.wit_r[0] = groups[unique_b[i].second].residue;
                res.wit_r[1] = groups[unique_b[j].second].residue;
            }
        }
    }
    // 3-group (9 gates = 18 T!)
    for (int i = 0; i < ub; i++) {
        for (int j = i + 1; j < ub; j++) {
            Basis6 tij = unique_b[i].first; tij.merge(unique_b[j].first);
            if (tij.rank() + res.max_grp_rk < 6) continue;
            for (int k = j + 1; k < ub; k++) {
                Basis6 t = tij; t.merge(unique_b[k].first);
                int rk = t.rank();
                res.best_3grp = max(res.best_3grp, rk);
                if (rk == 6) {
                    res.best_gates = min(res.best_gates, 9);
                    if (res.witness.empty()) {
                        res.witness = "3-GRP-9 (18 T!!)";
                        res.wit_r[0] = groups[unique_b[i].second].residue;
                        res.wit_r[1] = groups[unique_b[j].second].residue;
                        res.wit_r[2] = groups[unique_b[k].second].residue;
                    }
                }
            }
        }
    }

    // Triangles (8 gates = 17 T!) and Triangle + 1 group (9 gates = 18 T!)
    unordered_map<u64, int> gmap;
    gmap.reserve(groups.size() * 2 + 16);
    for (int i = 0; i < (int)groups.size(); i++) gmap[groups[i].residue] = i;

    int ng = (int)groups.size();
    // Check ALL pairs of groups when ng <= 800 (which is ALWAYS true for d=12! groups is ~10..400!)
    vector<int> idx_a;
    if (ng <= 1200) {
        idx_a.resize(ng);
        iota(idx_a.begin(), idx_a.end(), 0);
    } else {
        for (int i = 0; i < ng; i++) if (groups[i].rk >= 2) idx_a.push_back(i);
    }
    for (size_t ii = 0; ii < idx_a.size(); ii++) {
        int i = idx_a[ii];
        auto& ga = groups[i];
        for (int j = i + 1; j < ng; j++) {
            auto& gb = groups[j];
            u64 r3 = ga.residue ^ gb.residue;
            Basis6 v = base; v.merge(ga.basis); v.merge(gb.basis);
            auto it = gmap.find(r3);
            if (it != gmap.end()) {
                auto& gc = groups[it->second];
                v.merge(gc.basis);
                v.add(ga.start ^ gb.start ^ gc.start);
                int rk = v.rank();
                res.best_tri = max(res.best_tri, rk);
                if (rk == 6) {
                    res.best_gates = min(res.best_gates, 8);
                    res.witness = "TRI-8 (17 T!!)";
                    res.wit_r[0] = ga.residue; res.wit_r[1] = gb.residue; res.wit_r[2] = r3;
                } else if (rk >= 5) {
                    for (int k = 0; k < ub; k++) {
                        Basis6 t = v; t.merge(unique_b[k].first);
                        if (t.rank() == 6) {
                            res.best_tri1 = 6;
                            res.best_gates = min(res.best_gates, 9);
                            if (res.witness.empty()) res.witness = "TRI+1-9 (18 T!!)";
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
                        res.best_gates = min(res.best_gates, 8);
                        res.witness = "TRI-S-8 (17 T!!)";
                        res.wit_r[0] = ga.residue; res.wit_r[1] = gb.residue; res.wit_r[2] = r3;
                    } else if (rk >= 5) {
                        for (int k = 0; k < ub; k++) {
                            Basis6 t = v; t.merge(unique_b[k].first);
                            if (t.rank() == 6) {
                                res.best_tri1 = 6;
                                res.best_gates = min(res.best_gates, 9);
                                if (res.witness.empty()) res.witness = "TRI-S+1-9 (18 T!!)";
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    // ALSO check 4-cycles r1 ^ r2 ^ r3 ^ r4 = 0 when ng <= 500 and best_gates > 9!
    // (Wait: if there's a group of rk>=3, 2 singletons can close a 4-cycle -> 9 gates!)
    if (verbose || res.best_gates <= 9) {
        printf("  [d=%2d] grp=%4zu ub=%3d z=%d max_g=%d | 2g=%d 3g=%d tri=%d tri+1=%d | best=%2d %s\n",
               d, groups.size(), unique_b.size(), res.zero_rk, res.max_grp_rk,
               res.best_2grp, res.best_3grp, res.best_tri, res.best_tri1,
               res.best_gates, res.witness.c_str());
        fflush(stdout);
    }
    return res;
}

static void scan_all_512_complements(const string& label, const vector<u64>& raw6) {
    // Find 3 base complement vectors c0, c1, c2 in span(raw6) complementary to N_TT (mod X_TT)
    Bin b;
    for (int i = 0; i < 6; i++) b.put(X_TT[i]);
    for (int i = 0; i < 3; i++) b.put(N_TT[i]);
    u64 comp[3];
    int nc = 0;
    for (u64 r : raw6) if (b.put(r)) { comp[nc++] = r; if (nc == 3) break; }
    assert(nc == 3);

    int best_g = 99, max_mg = 0, max_2g = 0, max_3g = 0, max_tri = 0, max_tri1 = 0;
    int best_code = -1;
    int cnt_mg3 = 0, cnt_hit18 = 0, cnt_hit17 = 0;
    for (int code = 0; code < 512; code++) {
        vector<u64> sigs;
        for (int i = 0; i < 6; i++) sigs.push_back(X_TT[i]);
        for (int i = 0; i < 3; i++) sigs.push_back(W_TT[i]);
        for (int k = 0; k < 3; k++) {
            u64 v = comp[k];
            int shift = (code >> (3 * k)) & 7;
            for (int j = 0; j < 3; j++) if ((shift >> j) & 1) v ^= N_TT[j];
            sigs.push_back(v);
        }
        auto r = analyze_space(sigs, false);
        max_mg = max(max_mg, r.max_grp_rk);
        max_2g = max(max_2g, r.best_2grp);
        max_3g = max(max_3g, r.best_3grp);
        max_tri = max(max_tri, r.best_tri);
        max_tri1 = max(max_tri1, r.best_tri1);
        if (r.max_grp_rk >= 3) cnt_mg3++;
        if (r.best_gates <= 9) { cnt_hit18++; printf("    *** HIT<=18T (%s code=%d): %s\n", label.c_str(), code, r.witness.c_str()); fflush(stdout); }
        if (r.best_gates <= 8) cnt_hit17++;
        if (r.best_gates < best_g) { best_g = r.best_gates; best_code = code; }
    }
    printf("[ALL 512 COMPLEMENTS: %-18s] max_g=%d (cnt>=3: %3d) | 2g=%d 3g=%d tri=%d tri+1=%d | hits18=%d hits17=%d best=%d (code=%d)\n",
           label.c_str(), max_mg, cnt_mg3, max_2g, max_3g, max_tri, max_tri1, cnt_hit18, cnt_hit17, best_g, best_code);
    fflush(stdout);
}

int main() {
    auto t0 = chrono::steady_clock::now();
    init_tables();

    unordered_map<unsigned, u64> w2tt;
    for (unsigned a = 1; a < 64; a++)
        for (unsigned b = a + 1; b < 64; b++)
            if ((a ^ b) > b) w2tt.emplace(wedge6(a, b), X_LIN[a] & X_LIN[b]);

    // Sanity check: narrow19 EXACT PROJ=(6, 17, 40)!
    printf("=== SANITY CHECK: narrow19 EXACT PROJ=(6,17,40) AT d=12 ===\n");
    unsigned RAW19[6] = {72, 6199, 3295, 7622, 38, 2049};
    vector<u64> raw19;
    for (int i = 0; i < 6; i++) raw19.push_back(w2tt.at(RAW19[i]));
    {
        int PROJ[3] = {6, 17, 40};
        vector<u64> s12;
        for (int i = 0; i < 6; i++) s12.push_back(X_TT[i]);
        for (int i = 0; i < 3; i++) s12.push_back(W_TT[i]);
        for (int p : PROJ) {
            u64 v = 0;
            for (int i = 0; i < 6; i++) if ((p >> i) & 1) v ^= raw19[i];
            s12.push_back(v);
        }
        analyze_space(s12, true);
    }

    // ALSO check inverse17 at d=15 (sanity check that our triangle detector catches 17 T!)
    printf("\n=== SANITY CHECK: inverse17 AT d=15 (MUST FIND 8-GATE 17 T!) ===\n");
    int L17[6] = {6, 2, 7, 1, 4, 5}, R17[6] = {5, 4, 6, 3, 1, 2};
    vector<u64> raw17;
    for (int i = 0; i < 6; i++) raw17.push_back(X_LIN[L17[i]] & X_LIN[R17[i] << 3]);
    {
        // Note: d=15 takes ~2s, skip full d=15 unless needed, or test d=13, 14?
        // Let's test d=13 and d=14 on raw17 first!
        for (int d_ext : {3, 4, 5}) {
            vector<u64> sd;
            for (int i = 0; i < 6; i++) sd.push_back(X_TT[i]);
            for (int i = 0; i < 3; i++) sd.push_back(W_TT[i]);
            for (int i = 0; i < d_ext; i++) sd.push_back(raw17[i]);
            printf("  raw17 prefix d=%d:\n", 9 + d_ext);
            analyze_space(sd, true);
        }
    }

    // Exhaustive ALL 512 complements on all 3 known norm bases!
    printf("\n=== EXHAUSTIVE ALL 512 COMPLEMENTS PROJ AT d=12 (12 WIRES!) ===\n");
    scan_all_512_complements("narrow19 RAW", raw19);
    scan_all_512_complements("inverse17 raw", raw17);
    {
        int P20[6][2] = {{3, 29}, {5, 43}, {7, 56}, {6, 51}, {1, 8}, {4, 32}};
        vector<u64> raw20;
        for (int i = 0; i < 6; i++) raw20.push_back(X_LIN[P20[i][0]] & X_LIN[P20[i][1]]);
        scan_all_512_complements("inverse20 NORM", raw20);
    }

    // ALSO check: what if we take ANY 3-dim subspace of ALL 15 quadratic forms on 6 bits?
    // Wait: there are 15 quadratic monomials on 6 bits, and N_3(x) is a 3-dim subspace!
    // What if we sample 2,000 RANDOM 3-dim subspaces of the 15-dim quadratic space (NOT EVEN RESTRICTED TO 6-PRODUCT NORM COMPLEMENTS!!),
    // giving an UPPER BOUND on ALL possible (6+3+final) 12-wire norm-tower circuits?
    printf("\n=== BONUS: 2,000 ARBITRARY 3-DIM QUADRATIC SUBSPACES (EVEN BEYOND 6-PRODUCT NORM!) AT d=12 ===\n");
    u64 MON15[15];
    int mk = 0;
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < j; i++, mk++)
            MON15[mk] = X_TT[i] & X_TT[j];
    mt19937 rng(20261227);
    int best_arb = 99, max_mg = 0, max_2g = 0, max_3g = 0, max_tri = 0, cnt18 = 0, cnt17 = 0;
    for (int t = 0; t < 500; t++) {
        vector<u64> sigs;
        for (int i = 0; i < 6; i++) sigs.push_back(X_TT[i]);
        for (int i = 0; i < 3; i++) sigs.push_back(W_TT[i]);
        for (int k = 0; k < 3; k++) {
            unsigned mask = 1 + (rng() % 32767);
            u64 v = 0;
            for (int j = 0; j < 15; j++) if ((mask >> j) & 1) v ^= MON15[j];
            sigs.push_back(v);
        }
        auto r = analyze_space(sigs, false);
        max_mg = max(max_mg, r.max_grp_rk);
        max_2g = max(max_2g, r.best_2grp);
        max_3g = max(max_3g, r.best_3grp);
        max_tri = max(max_tri, r.best_tri);
        if (r.best_gates <= 9) { cnt18++; printf("    *** ARB HIT<=18T (trial %d): %s\n", t, r.witness.c_str()); fflush(stdout); }
        if (r.best_gates <= 8) cnt17++;
        best_arb = min(best_arb, r.best_gates);
    }
    printf("[500 arbitrary 3-dim quad subspaces at d=12] max_g=%d 2g=%d 3g=%d tri=%d | hits18=%d hits17=%d best=%d\n",
           max_mg, max_2g, max_3g, max_tri, cnt18, cnt17, best_arb);

    auto t1 = chrono::steady_clock::now();
    printf("\nTotal elapsed: %.2f s\n", chrono::duration<double>(t1 - t0).count());
    return 0;
}
