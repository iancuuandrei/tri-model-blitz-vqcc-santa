// SPDX-License-Identifier: Apache-2.0
// Door B: RADICAL 12-Wire Complement Search!
// Key Insight: Before inv3, we hold 12 wires = span(x[0..5], raw[0..5]), containing N_3(x) (3 dims).
// Previously ONLY complements keeping ALL 6 bits of x (6 x + 3 raw + w) were tested!
// Because N_3(a,b) = a^2 + a*b + 5*b^2 has FULL RANK 3 on a = x[0..2] (and on b = x[3..5]!),
// an INVERTIBLE 12x12 CNOT basis change can overwrite 1, 2, or ALL 3 bits of a (or b, or mixed x)
// with N_3(x), KEEPING 4, 5, OR ALL 6 BITS OF raw[0..5] ALIVE ACROSS inv3 IN 12 WIRES!
// Also tests ALL 12-wire spaces of the GF(4)^3 cubic tower (x[6] + x^5[6], x[4] + N2[2] + x^5[6], etc.)!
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
#include <unordered_map>
#include <vector>

using namespace std;
using u64 = uint64_t;

static inline unsigned f8(unsigned a, unsigned b) {
    unsigned r = 0;
    for (; b; b >>= 1) { if (b & 1) r ^= a; a <<= 1; if (a & 8) a ^= 11; }
    return r;
}
static inline unsigned inv8(unsigned n) { n = f8(n, n); return f8(n, f8(n, n)); }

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

struct Group { u64 residue; unsigned start; Basis6 basis; int rk; };

static u64 X_TT[6], W_TT[3], N_TT[3], Y_TT[6], X_LIN[64];

static void init_tables() {
    for (int i = 0; i < 6; i++) X_TT[i] = Y_TT[i] = 0;
    for (int i = 0; i < 3; i++) W_TT[i] = N_TT[i] = 0;
    for (unsigned a = 0; a < 8; a++)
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
    X_LIN[0] = 0;
    for (int m = 1; m < 64; m++) X_LIN[m] = X_LIN[m & (m - 1)] ^ X_TT[countr_zero(unsigned(m))];
}

static unsigned wedge6(unsigned a, unsigned b) {
    unsigned res = 0; int k = 0;
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < j; i++, k++)
            res |= ((((a >> j) & (b >> i)) ^ ((b >> j) & (a >> i))) & 1) << k;
    return res;
}

struct Res {
    int grp = 0, ub = 0, z = 0, mg = 0, g2 = 0, g3 = 0, tri = 0, tri1 = 0, best = 99;
    string wit;
};

static Res analyze(const vector<u64>& sigs, const u64 tgt[6], bool verbose = false, const string& tag = "") {
    int d = (int)sigs.size();
    Bin s;
    for (u64 t : sigs) if (!s.put(t)) return Res{};
    int already = 0;
    for (int j = 0; j < 6; j++) if (!s.put(tgt[j], 1ULL << j)) already++;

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
        Basis6 b; size_t j = i;
        while (j < keys.size() && (keys[j] >> 6) == r) b.add(o ^ (keys[j++] & 63));
        if (!r) { b.add(o); base = b; }
        else { int rk = b.rank(); if (rk) groups.push_back({r, o, b, rk}); }
        i = j;
    }

    Res res;
    res.grp = (int)groups.size();
    res.z = base.rank();
    for (auto& g : groups) res.mg = max(res.mg, g.rk);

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
        if (seen_b.find(ck) == seen_b.end()) { seen_b[ck] = idx; unique_b.push_back({t, idx}); }
    }
    res.ub = (int)unique_b.size();
    int need = 6 - already;

    for (int i = 0; i < res.ub; i++)
        if (unique_b[i].first.rank() >= need) { res.best = min(res.best, need + 1); res.wit = "1-GRP"; }
    for (int i = 0; i < res.ub; i++)
        for (int j = i + 1; j < res.ub; j++) {
            Basis6 t = unique_b[i].first; t.merge(unique_b[j].first);
            res.g2 = max(res.g2, t.rank());
            if (t.rank() >= need) { res.best = min(res.best, need + 2); res.wit = "2-GRP"; }
        }
    for (int i = 0; i < res.ub; i++)
        for (int j = i + 1; j < res.ub; j++) {
            Basis6 tij = unique_b[i].first; tij.merge(unique_b[j].first);
            if (tij.rank() + res.mg < need) continue;
            for (int k = j + 1; k < res.ub; k++) {
                Basis6 t = tij; t.merge(unique_b[k].first);
                res.g3 = max(res.g3, t.rank());
                if (t.rank() >= need) { res.best = min(res.best, need + 3); if (res.wit.empty()) res.wit = "3-GRP"; }
            }
        }

    unordered_map<u64, int> gmap;
    gmap.reserve(groups.size() * 2 + 16);
    for (int i = 0; i < (int)groups.size(); i++) gmap[groups[i].residue] = i;
    int ng = (int)groups.size();
    int lim_i = min(ng, 1500);
    for (int i = 0; i < lim_i; i++) {
        auto& ga = groups[i];
        for (int j = i + 1; j < ng; j++) {
            auto& gb = groups[j];
            u64 r3 = ga.residue ^ gb.residue;
            Basis6 v = base; v.merge(ga.basis); v.merge(gb.basis);
            auto it = gmap.find(r3);
            if (it != gmap.end()) {
                auto& gc = groups[it->second];
                v.merge(gc.basis); v.add(ga.start ^ gb.start ^ gc.start);
                int rk = v.rank();
                res.tri = max(res.tri, rk);
                if (rk >= need) { res.best = min(res.best, need + 2); res.wit = "TRI"; }
                else if (rk >= need - 1) {
                    for (int k = 0; k < res.ub; k++) {
                        Basis6 t = v; t.merge(unique_b[k].first);
                        if (t.rank() >= need) { res.tri1 = need; res.best = min(res.best, need + 3); if (res.wit.empty()) res.wit = "TRI+1"; break; }
                    }
                }
            } else if (v.rank() >= need - 2) {
                auto f = lower_bound(keys.begin(), keys.end(), r3 << 6);
                if (f != keys.end() && (*f >> 6) == r3) {
                    v.add(ga.start ^ gb.start ^ (*f & 63));
                    int rk = v.rank();
                    res.tri = max(res.tri, rk);
                    if (rk >= need) { res.best = min(res.best, need + 2); res.wit = "TRI-S"; }
                    else if (rk >= need - 1) {
                        for (int k = 0; k < res.ub; k++) {
                            Basis6 t = v; t.merge(unique_b[k].first);
                            if (t.rank() >= need) { res.tri1 = need; res.best = min(res.best, need + 3); if (res.wit.empty()) res.wit = "TRI-S+1"; break; }
                        }
                    }
                }
            }
        }
    }

    if (verbose || res.best <= 9) {
        printf("  [%-34s d=%2d] grp=%5d ub=%3d z=%d mg=%d | 2g=%d 3g=%d tri=%d tri+1=%d | best=%2d %s\n",
               tag.c_str(), d, res.grp, res.ub, res.z, res.mg, res.g2, res.g3, res.tri, res.tri1, res.best, res.wit.c_str());
        fflush(stdout);
    }
    return res;
}

static bool is_valid_complement(const vector<u64>& comp9) {
    Bin b;
    for (int i = 0; i < 3; i++) b.put(N_TT[i]);
    for (u64 v : comp9) if (!b.put(v)) return false;
    return true;
}

int main() {
    auto t0 = chrono::steady_clock::now();
    init_tables();

    unordered_map<unsigned, u64> w2tt;
    for (unsigned a = 1; a < 64; a++)
        for (unsigned b = a + 1; b < 64; b++)
            if ((a ^ b) > b) w2tt.emplace(wedge6(a, b), X_LIN[a] & X_LIN[b]);

    int L17[6] = {6, 2, 7, 1, 4, 5}, R17[6] = {5, 4, 6, 3, 1, 2};
    vector<u64> raw17;
    for (int i = 0; i < 6; i++) raw17.push_back(X_LIN[L17[i]] & X_LIN[R17[i] << 3]);
    unsigned RAW19[6] = {72, 6199, 3295, 7622, 38, 2049};
    vector<u64> raw19;
    for (int i = 0; i < 6; i++) raw19.push_back(w2tt.at(RAW19[i]));

    printf("=== PART 1: NON-STANDARD 12-WIRE COMPLEMENTS (3x+6raw+w, 4x+5raw+w, 5x+4raw+w)! ===\n");
    for (auto [name, raw] : vector<pair<string, vector<u64>>>{{"raw17", raw17}, {"raw19", raw19}}) {
        // 1a. 3x + 6raw + w (overwrite a=x[0..2] with N_3 -> keep b=x[3..5] + ALL 6 raw + w!)
        {
            vector<u64> c9 = {X_TT[3], X_TT[4], X_TT[5]};
            for (u64 r : raw) c9.push_back(r);
            if (is_valid_complement(c9)) {
                vector<u64> s12 = c9;
                for (int i = 0; i < 3; i++) s12.push_back(W_TT[i]);
                analyze(s12, Y_TT, true, name + ": b(3)+raw(6)+w(3)");
            }
        }
        // 1b. Overwrite b=x[3..5] with N_3 -> keep a=x[0..2] + ALL 6 raw + w!
        {
            vector<u64> c9 = {X_TT[0], X_TT[1], X_TT[2]};
            for (u64 r : raw) c9.push_back(r);
            if (is_valid_complement(c9)) {
                vector<u64> s12 = c9;
                for (int i = 0; i < 3; i++) s12.push_back(W_TT[i]);
                analyze(s12, Y_TT, true, name + ": a(3)+raw(6)+w(3)");
            }
        }
        // 1c. Test ALL C(6,4)*C(6,5) = 90 combinations of (4 x-bits + 5 raw-bits + w) AND C(6,5)*C(6,4) = 90 of (5 x + 4 raw + w)!
        int tested = 0, best_b = 99, max_mg = 0, max_2g = 0, max_3g = 0, max_tri = 0;
        for (int kx : {3, 4, 5}) {
            int kr = 9 - kx;
            // Enumerate all masks of popcount kx in 0..63 and popcount kr in 0..63
            for (int mx = 0; mx < 64; mx++) {
                if (__builtin_popcount(mx) != kx) continue;
                for (int mr = 0; mr < 64; mr++) {
                    if (__builtin_popcount(mr) != kr) continue;
                    vector<u64> c9;
                    for (int i = 0; i < 6; i++) if ((mx >> i) & 1) c9.push_back(X_TT[i]);
                    for (int i = 0; i < 6; i++) if ((mr >> i) & 1) c9.push_back(raw[i]);
                    if (!is_valid_complement(c9)) continue;
                    vector<u64> s12 = c9;
                    for (int i = 0; i < 3; i++) s12.push_back(W_TT[i]);
                    auto r = analyze(s12, Y_TT, false, name + " kx=" + to_string(kx));
                    tested++;
                    max_mg = max(max_mg, r.mg); max_2g = max(max_2g, r.g2);
                    max_3g = max(max_3g, r.g3); max_tri = max(max_tri, r.tri);
                    best_b = min(best_b, r.best);
                }
            }
        }
        printf("  [EXHAUSTIVE %s coord-complements (3/4/5 x + 6/5/4 raw + w)] tested=%d max_g=%d 2g=%d 3g=%d tri=%d best=%d\n",
               name.c_str(), tested, max_mg, max_2g, max_3g, max_tri, best_b);
        fflush(stdout);

        // 1d. 200 RANDOM general 9-dim complements of N_3 inside span(x[0..5], raw[0..5])!
        mt19937 rng(20261227 + (name == "raw19"));
        vector<u64> full12;
        for (int i = 0; i < 6; i++) full12.push_back(X_TT[i]);
        for (u64 r : raw) full12.push_back(r);
        // Build a base 9-dim complement c_base[0..8], then shift each by random linear combo of N_TT[0..2]!
        Bin b0;
        for (int i = 0; i < 3; i++) b0.put(N_TT[i]);
        vector<u64> c_base;
        for (u64 v : full12) if (b0.put(v)) c_base.push_back(v);
        assert(c_base.size() == 9);
        int r_mg = 0, r_2g = 0, r_3g = 0, r_tri = 0, r_best = 99;
        for (int t = 0; t < 200; t++) {
            vector<u64> s12;
            for (int i = 0; i < 9; i++) {
                u64 v = c_base[i];
                int sh = rng() & 7;
                for (int j = 0; j < 3; j++) if ((sh >> j) & 1) v ^= N_TT[j];
                s12.push_back(v);
            }
            for (int i = 0; i < 3; i++) s12.push_back(W_TT[i]);
            auto r = analyze(s12, Y_TT, false, name + " rand9");
            r_mg = max(r_mg, r.mg); r_2g = max(r_2g, r.g2);
            r_3g = max(r_3g, r.g3); r_tri = max(r_tri, r.tri);
            r_best = min(r_best, r.best);
        }
        printf("  [200 RANDOM GENERAL 9-dim complements of N3 in %s] max_g=%d 2g=%d 3g=%d tri=%d best=%d\n",
               name.c_str(), r_mg, r_2g, r_3g, r_tri, r_best);
        fflush(stdout);
    }

    // =========================================================================
    // PART 2: GF(4)^3 CUBIC TOWER — 12-WIRE & 14-WIRE FINAL LAYER CHECK!
    // =========================================================================
    printf("\n=== PART 2: GF(4)^3 CUBIC TOWER (x, x^5, N2=x^21) -> inv6 FINAL LAYER CHECK! ===\n");
    {
        // Build GF(64) mod 0x43
        int E[126], L[64]; int v = 1;
        for (int i = 0; i < 63; i++) { E[i] = v; L[v] = i; v <<= 1; if (v & 64) v ^= 0x43; }
        for (int i = 0; i < 63; i++) E[63 + i] = E[i];
        auto p6 = [&](int x, int e) { return x ? E[(L[x] * e) % 63] : 0; };
        u64 gx[6] = {}, gx5[6] = {}, gn2_all[6] = {}, ginv[6] = {};
        for (int x = 0; x < 64; x++) {
            int y5 = p6(x, 5), y21 = p6(x, 21), yi = p6(x, 62);
            for (int j = 0; j < 6; j++) {
                if ((x >> j) & 1) gx[j] |= 1ULL << x;
                if ((y5 >> j) & 1) gx5[j] |= 1ULL << x;
                if ((y21 >> j) & 1) gn2_all[j] |= 1ULL << x;
                if ((yi >> j) & 1) ginv[j] |= 1ULL << x;
            }
        }
        Bin bn2; vector<u64> gn2;
        for (int j = 0; j < 6; j++) if (bn2.put(gn2_all[j])) gn2.push_back(gn2_all[j]);
        assert(gn2.size() == 2);
        // Test A: (x^5 (6) + N2 (2)) [8 wires!] -> inv6! (We know 9 ANDs works via 3*GF(4) mul; does <=8 work?!)
        vector<u64> s8(gx5, gx5 + 6); s8.push_back(gn2[0]); s8.push_back(gn2[1]);
        analyze(s8, ginv, true, "GF4^3: (x^5[6]+N2[2]) [8w]");
        // Test B: (x[6] + x^5[6] + N2[2]) [14 wires!] -> inv6!
        vector<u64> s14(gx, gx + 6); s14.insert(s14.end(), gx5, gx5 + 6); s14.push_back(gn2[0]); s14.push_back(gn2[1]);
        analyze(s14, ginv, true, "GF4^3: (x[6]+x^5[6]+N2[2]) [14w]");
        // Test C: (x[4] + x^5[6] + N2[2]) [12 wires!] -> inv6 (all C(6,4)=15 subsets of x!)
        int best_c = 99;
        for (int mx = 0; mx < 64; mx++) {
            if (__builtin_popcount(mx) != 4) continue;
            vector<u64> s12;
            for (int j = 0; j < 6; j++) if ((mx >> j) & 1) s12.push_back(gx[j]);
            for (int j = 0; j < 6; j++) s12.push_back(gx5[j]);
            s12.push_back(gn2[0]); s12.push_back(gn2[1]);
            auto r = analyze(s12, ginv, false, "GF4^3 12w");
            best_c = min(best_c, r.best);
        }
        printf("  [GF4^3 all 15 12-wire (4x + x^5[6] + N2[2])] best_final=%d\n", best_c);
        // Test D: x^3 + N3^-1 (w3 = x^54): (x[3] + x^3[6] + w3[3]) [12 wires!] and (x[6] + x^3[6] + w3[3]) [15w]
        u64 gx3[6] = {}, gw3_all[6] = {};
        for (int x = 0; x < 64; x++) {
            int y3 = p6(x, 3), y54 = p6(x, 54);
            for (int j = 0; j < 6; j++) {
                if ((y3 >> j) & 1) gx3[j] |= 1ULL << x;
                if ((y54 >> j) & 1) gw3_all[j] |= 1ULL << x;
            }
        }
        Bin bw3; vector<u64> gw3;
        for (int j = 0; j < 6; j++) if (bw3.put(gw3_all[j])) gw3.push_back(gw3_all[j]);
        assert(gw3.size() == 3);
        vector<u64> s9_x3(gx3, gx3 + 6); s9_x3.insert(s9_x3.end(), gw3.begin(), gw3.end());
        analyze(s9_x3, ginv, true, "x^3-chain: (x^3[6]+w3[3]) [9w]");
        vector<u64> s12_x3(gx, gx + 3); s12_x3.insert(s12_x3.end(), gx3, gx3 + 6); s12_x3.insert(s12_x3.end(), gw3.begin(), gw3.end());
        analyze(s12_x3, ginv, true, "x^3-chain: (3x+x^3[6]+w3[3]) [12w]");
    }

    auto t1 = chrono::steady_clock::now();
    printf("\nTotal elapsed: %.2f s\n", chrono::duration<double>(t1 - t0).count());
    return 0;
}
