// SPDX-License-Identifier: Apache-2.0
// Door B4: Exact GF(4)^3 Cubic Tower (x^5 [8 ANDs!] -> N_2=x^21 [? ANDs] -> inv6 [? ANDs])
//          AND x^3 [8 ANDs!] -> x^7 [order-9, 0-T inverse!] -> inv6 Audit!
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

using namespace std;
using u64 = uint64_t;

static int E6[126], L6[64];
static void init_gf64() {
    int v = 1;
    for (int i = 0; i < 63; i++) { E6[i] = v; L6[v] = i; v <<= 1; if (v & 64) v ^= 0x43; }
    for (int i = 0; i < 63; i++) E6[63 + i] = E6[i];
}
static inline int pow6(int x, int e) { return x ? E6[(L6[x] * e) % 63] : 0; }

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

static u64 X_TT[6], X_LIN[64];

static unsigned wedge6(unsigned a, unsigned b) {
    unsigned r = 0; int k = 0;
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < j; i++, k++)
            r |= ((((a >> j) & (b >> i)) ^ ((b >> j) & (a >> i))) & 1) << k;
    return r;
}

static unsigned tt_to_quad15(u64 tt) {
    unsigned r = 0; int k = 0;
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < j; i++, k++) {
            unsigned c = ((tt >> 0) ^ (tt >> (1 << i)) ^ (tt >> (1 << j)) ^ (tt >> ((1 << i) | (1 << j)))) & 1;
            r |= c << k;
        }
    return r;
}

// Find an explicit 8-AND circuit for quadratic map x^exp_val (returns the 8 truth tables and the 2 extra off-target q0, q1!)
static vector<u64> find_8and_quad(int exp_val, vector<u64>& out_tts, vector<u64>& extra2) {
    out_tts.clear(); extra2.clear();
    unsigned piv[15] = {}, tag[15] = {};
    vector<unsigned> T;
    for (int bit = 0; bit < 6; bit++) {
        u64 tt = 0;
        for (int x = 0; x < 64; x++) if ((pow6(x, exp_val) >> bit) & 1) tt |= 1ULL << x;
        out_tts.push_back(tt);
        unsigned q = tt_to_quad15(tt), x = q;
        while (x) {
            int i = countr_zero(x);
            if (!piv[i]) { piv[i] = x; tag[i] = 1u << T.size(); T.push_back(q); break; }
            x ^= piv[i];
        }
    }
    assert(T.size() == 6);
    auto reduce = [&](unsigned x) -> pair<unsigned, unsigned> {
        unsigned h = 0, o = 0;
        while (x) {
            int i = countr_zero(x);
            if (piv[i]) { x ^= piv[i]; h ^= tag[i]; }
            else { o |= 1u << i; x &= x - 1; }
        }
        return {o, h};
    };
    struct Item { unsigned h; u64 tt; unsigned a, b; };
    unordered_map<unsigned, vector<Item>> by_res;
    for (unsigned a = 1; a < 64; a++)
        for (unsigned b = a + 1; b < 64; b++)
            if ((a ^ b) > b) {
                auto [res, h] = reduce(wedge6(a, b));
                by_res[res].push_back({h, X_LIN[a] & X_LIN[b], a, b});
            }
    // Search triangles r1 ^ r2 = r3 or 2 groups spanning all 6 bits
    vector<unsigned> all_res;
    for (auto& [r, _] : by_res) if (r) all_res.push_back(r);
    for (size_t i = 0; i < all_res.size(); i++) {
        unsigned r1 = all_res[i];
        auto& v1 = by_res[r1];
        for (size_t j = i + 1; j < all_res.size(); j++) {
            unsigned r2 = all_res[j];
            unsigned r3 = r1 ^ r2;
            if (r3 <= r2 || !by_res.count(r3)) continue;
            auto& v2 = by_res[r2]; auto& v3 = by_res[r3];
            // Check combined basis rank
            Basis6 bas;
            vector<u64> chosen;
            chosen.push_back(v1[0].tt);
            for (size_t k = 1; k < v1.size(); k++) {
                Basis6 tmp = bas; tmp.add(v1[0].h ^ v1[k].h);
                if (tmp.rank() > bas.rank()) { bas = tmp; chosen.push_back(v1[k].tt); }
            }
            chosen.push_back(v2[0].tt);
            for (size_t k = 1; k < v2.size(); k++) {
                Basis6 tmp = bas; tmp.add(v2[0].h ^ v2[k].h);
                if (tmp.rank() > bas.rank()) { bas = tmp; chosen.push_back(v2[k].tt); }
            }
            chosen.push_back(v3[0].tt);
            {
                Basis6 tmp = bas; tmp.add(v1[0].h ^ v2[0].h ^ v3[0].h);
                if (tmp.rank() > bas.rank()) { bas = tmp; }
            }
            for (size_t k = 1; k < v3.size(); k++) {
                Basis6 tmp = bas; tmp.add(v3[0].h ^ v3[k].h);
                if (tmp.rank() > bas.rank()) { bas = tmp; chosen.push_back(v3[k].tt); }
            }
            if (bas.rank() == 6 && chosen.size() == 8) {
                // Verify chosen + X_TT spans out_tts and extract 2 extra vectors!
                Bin b;
                for (int k = 0; k < 6; k++) b.put(X_TT[k]);
                for (u64 t : out_tts) b.put(t);
                for (u64 t : chosen) if (b.put(t)) extra2.push_back(t);
                assert(extra2.size() == 2);
                return chosen;
            }
        }
    }
    assert(false && "Expected 8-AND solution!");
    return {};
}

// Check depth-1 MC of target_tts (dim m) from sigs (dim d <= 14)!
static void check_depth1_from(const char* label, const vector<u64>& sigs, const vector<u64>& tgts) {
    int d = (int)sigs.size(), m = (int)tgts.size();
    Bin s;
    for (u64 t : sigs) s.put(t);
    int need = 0;
    for (int j = 0; j < m; j++) if (s.put(tgts[j], 1ULL << j)) need++;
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
        for (u64 b = a + 1; b < len; b++)
            if ((a ^ b) > b) {
                u64 v = va & vs[b], w = 0;
                for (int i = 0; i < 8; i++, v >>= 8) w ^= tab[i][v & 255];
                keys.push_back(w);
            }
    }
    sort(keys.begin(), keys.end());
    struct G { u64 r; unsigned h0; Basis6 b; int rk; };
    vector<G> grps;
    Basis6 base;
    for (size_t i = 0; i < keys.size();) {
        u64 r = keys[i] >> 6; unsigned o = keys[i] & 63;
        Basis6 b; size_t j = i;
        while (j < keys.size() && (keys[j] >> 6) == r) b.add(o ^ (keys[j++] & 63));
        if (!r) { b.add(o); base = b; }
        else if (b.rank()) grps.push_back({r, o, b, b.rank()});
        i = j;
    }
    int z = base.rank(), mg = 0, g2 = 0, g3 = 0, tri = 0, best = 99;
    for (auto& g : grps) mg = max(mg, g.rk);
    if (z >= need) best = need;
    for (auto& g : grps) { Basis6 t = base; t.merge(g.b); if (t.rank() >= need) best = min(best, need + 1); }
    // Deduplicate basis
    unordered_map<u64, int> sb; vector<pair<Basis6, int>> ub;
    auto canon = [](const Basis6& b) {
        unsigned char r[6] = {}; for (int i = 0; i < 6; i++) r[i] = b.c[i];
        for (int i = 5; i >= 0; i--) if (r[i]) for (int j = 0; j < i; j++) if ((r[j] >> i) & 1) r[j] ^= r[i];
        u64 k = 0; for (int i = 0; i < 6; i++) k |= u64(r[i]) << (8 * i); return k;
    };
    for (int i = 0; i < (int)grps.size(); i++) {
        Basis6 t = base; t.merge(grps[i].b); u64 ck = canon(t);
        if (!sb.count(ck)) { sb[ck] = i; ub.push_back({t, i}); }
    }
    for (size_t i = 0; i < ub.size(); i++)
        for (size_t j = i + 1; j < ub.size(); j++) {
            Basis6 t = ub[i].first; t.merge(ub[j].first); g2 = max(g2, t.rank());
            if (t.rank() >= need) best = min(best, need + 2);
            for (size_t k = j + 1; k < ub.size(); k++) {
                Basis6 t3 = t; t3.merge(ub[k].first); g3 = max(g3, t3.rank());
                if (t3.rank() >= need) best = min(best, need + 3);
            }
        }
    unordered_map<u64, int> gm; gm.reserve(grps.size() * 2 + 16);
    for (int i = 0; i < (int)grps.size(); i++) gm[grps[i].r] = i;
    int lim = min((int)grps.size(), 1500);
    for (int i = 0; i < lim; i++)
        for (int j = i + 1; j < (int)grps.size(); j++) {
            u64 r3 = grps[i].r ^ grps[j].r;
            Basis6 v = base; v.merge(grps[i].b); v.merge(grps[j].b);
            auto it = gm.find(r3);
            if (it != gm.end()) {
                v.merge(grps[it->second].b); v.add(grps[i].h0 ^ grps[j].h0 ^ grps[it->second].h0);
                tri = max(tri, v.rank());
                if (v.rank() >= need) best = min(best, need + 2);
            } else if (v.rank() >= need - 2) {
                auto f = lower_bound(keys.begin(), keys.end(), r3 << 6);
                if (f != keys.end() && (*f >> 6) == r3) {
                    v.add(grps[i].h0 ^ grps[j].h0 ^ (*f & 63));
                    tri = max(tri, v.rank());
                    if (v.rank() >= need) best = min(best, need + 2);
                }
            }
        }
    printf("  [%-38s d=%2d need=%d] grp=%5zu z=%d mg=%d 2g=%d 3g=%d tri=%d | best_M=%2d\n",
           label, d, need, grps.size(), z, mg, g2, g3, tri, best);
    fflush(stdout);
}

int main() {
    init_gf64();
    for (int j = 0; j < 6; j++) {
        X_TT[j] = 0;
        for (int x = 0; x < 64; x++) if ((x >> j) & 1) X_TT[j] |= 1ULL << x;
    }
    X_LIN[0] = 0;
    for (int m = 1; m < 64; m++) X_LIN[m] = X_LIN[m & (m - 1)] ^ X_TT[countr_zero(unsigned(m))];

    vector<u64> x5_tts, x5_ext2, x3_tts, x3_ext2;
    find_8and_quad(5, x5_tts, x5_ext2);
    find_8and_quad(3, x3_tts, x3_ext2);
    printf("Extracted explicit 8-AND circuits for x^5 and x^3 (each with 2 extra quad wires)!\n");

    vector<u64> n2_all, n2_bas, x7_tts, inv_tts;
    for (int j = 0; j < 6; j++) {
        u64 t21 = 0, t7 = 0, ti = 0;
        for (int x = 0; x < 64; x++) {
            if ((pow6(x, 21) >> j) & 1) t21 |= 1ULL << x;
            if ((pow6(x, 7) >> j) & 1) t7 |= 1ULL << x;
            if ((pow6(x, 62) >> j) & 1) ti |= 1ULL << x;
        }
        n2_all.push_back(t21); x7_tts.push_back(t7); inv_tts.push_back(ti);
    }
    { Bin b; for (u64 t : n2_all) if (b.put(t)) n2_bas.push_back(t); assert(n2_bas.size() == 2); }

    printf("\n=== 1. GF(4)^3 CUBIC TOWER: EXACT COST OF N_2 = x^21 AND FINAL inv6 ===\n");
    {
        vector<u64> s12(X_TT, X_TT + 6); s12.insert(s12.end(), x5_tts.begin(), x5_tts.end());
        check_depth1_from("N2 from (x, x^5) [12w]", s12, n2_bas);
        vector<u64> s14 = s12; s14.insert(s14.end(), x5_ext2.begin(), x5_ext2.end());
        check_depth1_from("N2 from (x, x^5, ext2) [14w]", s14, n2_bas);
        // Now check inv6 from (x^5, N2, ext2) [10w!!] and (2x, x^5, N2, ext2) [12w!!] and (4x, x^5, N2, ext2) [14w!!]!
        vector<u64> s10 = x5_tts; s10.insert(s10.end(), n2_bas.begin(), n2_bas.end()); s10.insert(s10.end(), x5_ext2.begin(), x5_ext2.end());
        check_depth1_from("inv6 from (x^5, N2, ext2) [10w]", s10, inv_tts);
        vector<u64> s12b = s10; s12b.push_back(X_TT[0]); s12b.push_back(X_TT[1]);
        check_depth1_from("inv6 from (x0..1, x^5, N2, ext2) [12w]", s12b, inv_tts);
        vector<u64> s14b = s12b; s14b.push_back(X_TT[2]); s14b.push_back(X_TT[3]);
        check_depth1_from("inv6 from (x0..3, x^5, N2, ext2) [14w]", s14b, inv_tts);
    }

    printf("\n=== 2. ORDER-9 x^7 TOWER (0-T INVERSE (x^7)^8!): EXACT COST OF x^7 AND inv6 ===\n");
    {
        vector<u64> s12(X_TT, X_TT + 6); s12.insert(s12.end(), x3_tts.begin(), x3_tts.end());
        check_depth1_from("x^7 from (x, x^3) [12w]", s12, x7_tts);
        vector<u64> s14 = s12; s14.insert(s14.end(), x3_ext2.begin(), x3_ext2.end());
        check_depth1_from("x^7 from (x, x^3, ext2) [14w]", s14, x7_tts);
        vector<u64> s12_fin = x3_tts; s12_fin.insert(s12_fin.end(), x7_tts.begin(), x7_tts.end());
        check_depth1_from("inv6 from (x^3, x^7) [12w]", s12_fin, inv_tts);
    }
    return 0;
}
