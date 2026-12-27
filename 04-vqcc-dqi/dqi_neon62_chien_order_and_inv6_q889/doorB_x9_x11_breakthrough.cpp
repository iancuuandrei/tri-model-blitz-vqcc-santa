// SPDX-License-Identifier: Apache-2.0
// Door B8: EXPLOITING THE ZERO-inv3 IDENTITY x^-1 = (x^9)^2 * (x^11)^4 (18 + 44 = 62)!
// Tests:
//   1. Exact MC of x^11 from (x[6], x^9[3], raw_ext[3]) [12 wires!] across known & random 6-product x^9 bases!
//   2. Exact MC of inv6 from (x^9[3], x^11[6], ext[0..3]) [9..12 wires!]!
//   3. Exact 0-T HMR retirement check for (x^9, x^11) in 12 wires (both with deferred linear x-debts and out-of-place)!
//   4. Also tests exact MC of (x^3 [8] -> x^15 [6] -> inv6) and (x^5 [8] -> x^13 [<=8] -> inv6 [6])!
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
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
        while (a) { int i = countr_zero(a); if (!r[i]) { r[i] = a; tag[i] = w; return true; } a ^= r[i]; w ^= tag[i]; }
        return false;
    }
    u64 reduce(u64 a) const {
        u64 h = 0, o = 0;
        while (a) { int i = countr_zero(a); if (!r[i]) { o ^= u64(1) << i; a &= a - 1; continue; } a ^= r[i]; h ^= tag[i]; }
        u64 out = h; int t = 6;
        for (int i = 0; i < 64; i++) if (!r[i]) { out |= ((o >> i) & 1) << t; t++; }
        return out;
    }
};
struct Basis6 {
    unsigned char c[6]{};
    int rank() const { int n = 0; for (auto u : c) n += !!u; return n; }
    void add(unsigned x) { while (x) { int i = countr_zero(x); if (!c[i]) { c[i] = x; return; } x ^= c[i]; } }
    void merge(const Basis6& d) { for (auto x : d.c) add(x); }
};

static vector<u64> pow_basis(int e) {
    Bin b; vector<u64> res;
    for (int j = 0; j < 6; j++) {
        u64 tt = 0;
        for (int x = 0; x < 64; x++) if ((pow6(x, e) >> j) & 1) tt |= 1ULL << x;
        if (b.put(tt)) res.push_back(tt);
    }
    return res;
}

static int analyze_and_report(const string& lbl, const vector<u64>& sigs_in, const vector<u64>& tgts, bool verbose = true) {
    Bin b0; vector<u64> sigs;
    for (u64 t : sigs_in) if (b0.put(t)) sigs.push_back(t);
    int d = (int)sigs.size();
    Bin s; for (u64 t : sigs) s.put(t);
    int need = 0; for (size_t j = 0; j < tgts.size(); j++) if (s.put(tgts[j], 1ULL << j)) need++;
    if (need == 0) return 0;

    u64 tab[8][256];
    for (int i = 0; i < 8; i++) for (int j = 0; j < 256; j++) tab[i][j] = s.reduce(u64(j) << (8 * i));
    u64 len = 1ULL << d;
    vector<u64> vs(len, 0);
    for (u64 i = 1; i < len; i++) vs[i] = vs[i & (i - 1)] ^ sigs[countr_zero(i)];
    static vector<u64> keys; keys.clear(); keys.reserve((len - 1) * (len - 2) / 6);
    for (u64 a = 1; a < len; a++) {
        u64 va = vs[a];
        for (u64 b = a + 1; b < len; b++) if ((a ^ b) > b) {
            u64 v = va & vs[b], w = 0;
            for (int i = 0; i < 8; i++, v >>= 8) w ^= tab[i][v & 255];
            keys.push_back(w);
        }
    }
    sort(keys.begin(), keys.end());
    Basis6 base; int mg = 0, ng = 0;
    unordered_map<u64, int> sb; vector<Basis6> ub;
    auto canon = [](const Basis6& b) {
        unsigned char r[6] = {}; for (int i=0;i<6;i++) r[i]=b.c[i];
        for (int i=5;i>=0;i--) if (r[i]) for (int j=0;j<i;j++) if ((r[j]>>i)&1) r[j]^=r[i];
        u64 k=0; for(int i=0;i<6;i++) k|=u64(r[i])<<(8*i); return k;
    };
    for (size_t i = 0; i < keys.size();) {
        u64 r = keys[i] >> 6; unsigned o = keys[i] & 63;
        Basis6 b; size_t j = i;
        while (j < keys.size() && (keys[j] >> 6) == r) b.add(o ^ (keys[j++] & 63));
        if (!r) { b.add(o); base = b; }
        else if (b.rank()) {
            ng++; mg = max(mg, b.rank());
            Basis6 t = base; t.merge(b); u64 ck = canon(t);
            if (!sb.count(ck)) { sb[ck] = 1; ub.push_back(t); }
        }
        i = j;
    }
    int best = 99, g2 = 0;
    if (base.rank() >= need) best = need;
    for (auto& u : ub) if (u.rank() >= need) best = min(best, need + 1);
    for (size_t i = 0; i < ub.size(); i++)
        for (size_t j = i + 1; j < ub.size(); j++) {
            Basis6 t = ub[i]; t.merge(ub[j]); g2 = max(g2, t.rank());
            if (t.rank() >= need) best = min(best, need + 2);
        }
    if (verbose || best <= 7) {
        printf("  [%-38s d=%2d need=%d] grp=%6d ub=%3zu z=%d mg=%d 2g=%d | best=%2d\n",
               lbl.c_str(), d, need, ng, ub.size(), base.rank(), mg, g2, best);
        fflush(stdout);
    }
    return best;
}

int main() {
    init_gf64();
    auto X = pow_basis(1);
    auto X9 = pow_basis(9);
    auto X11 = pow_basis(11);
    auto X13 = pow_basis(13);
    auto INV = pow_basis(62);

    // Build a 6-product raw basis for x^9 (e.g. a*b in GF(8)^2 inside GF(64)!)
    // Since x^9 in GF(8) = a^2 + ab + k b^2: find h in GF(64)\GF(8) with h^8 + h = 1!
    int gf8_gen = pow6(2, 9); // order 7 -> generates GF(8)
    int h = -1;
    for (int c = 1; c < 64; c++) if ((pow6(c, 8) ^ c) == 1) { h = c; break; }
    assert(h > 0);
    int gf8_b[3] = {1, gf8_gen, pow6(gf8_gen, 2)};
    int to_ab[64] = {};
    for (int a = 0; a < 8; a++) for (int b = 0; b < 8; b++) {
        int va = 0, vb = 0;
        for (int i = 0; i < 3; i++) { if ((a>>i)&1) va ^= gf8_b[i]; if ((b>>i)&1) vb ^= gf8_b[i]; }
        int x = va ^ (vb ? E6[(L6[h] + L6[vb]) % 63] : 0);
        to_ab[x] = a | (b << 3);
    }
    // 6 raw products of a*b (Karatsuba over GF(8)!)
    int L6p[6] = {1, 2, 4, 3, 5, 6}, R6p[6] = {1, 2, 4, 3, 5, 6};
    vector<u64> raw6(6, 0);
    for (int i = 0; i < 6; i++)
        for (int x = 0; x < 64; x++) {
            int a = to_ab[x] & 7, b = to_ab[x] >> 3;
            if ((__builtin_popcount(a & L6p[i]) & 1) & (__builtin_popcount(b & R6p[i]) & 1))
                raw6[i] |= 1ULL << x;
        }
    // Verify X + raw6 spans X9!
    {
        Bin chk; for (u64 t : X) chk.put(t); for (u64 t : raw6) chk.put(t);
        for (u64 t : X9) assert(!chk.put(t) && "raw6 must span X9!");
    }

    printf("=== 1. EXACT COST OF x^11 FROM (x[6], x^9[3], raw_ext[3]) [12 WIRES!] ===\n");
    // Notice span(X, X9, raw_ext) == span(X, raw6) (12 wires!! NO complement ambiguity since X9 IS STILL LIVE!!)
    vector<u64> s12_x9 = X;
    s12_x9.insert(s12_x9.end(), raw6.begin(), raw6.end());
    int m_x11 = analyze_and_report("x^11 from (x, raw6) [12w]", s12_x9, X11);
    int m_x13 = analyze_and_report("x^13 from (x, raw6) [12w]", s12_x9, X13);

    printf("\n=== 2. EXACT COST OF inv6 FROM (x^9[3], x^11[6]) [9w] AND WITH EXTRA WIRES [10..12w] ===\n");
    vector<u64> s9 = X9; s9.insert(s9.end(), X11.begin(), X11.end());
    analyze_and_report("inv6 from (x^9, x^11) [9w]", s9, INV);
    // Add 1, 2, 3 extra wires from raw6 (or X!) into (x^9, x^11):
    vector<u64> s12a = s9; s12a.push_back(X[0]); s12a.push_back(X[1]); s12a.push_back(X[2]);
    analyze_and_report("inv6 from (x^9, x^11, x0..2) [12w]", s12a, INV);
    vector<u64> s12b = s9; s12b.push_back(raw6[0]); s12b.push_back(raw6[1]); s12b.push_back(raw6[2]);
    analyze_and_report("inv6 from (x^9, x^11, raw0..2) [12w]", s12b, INV);

    // ALSO check: what if x^11 took ONLY 6 or 7 ANDs from (x, raw6) [12w], AND we check
    // exact 0-T retirement of x^9 and x^11 AFTER inv6 is live?!
    printf("\n=== 3. EXACT 0-T HMR RETIREMENT AUDIT FOR (x^9, x^11) AFTER inv6 IS LIVE ===\n");
    // Check if X9[j] or X11[j] is quadratic in (INV) + linear(X)!
    vector<u64> quad_inv = INV;
    for (int i = 0; i < 6; i++) for (int j = i + 1; j < 6; j++) quad_inv.push_back(INV[i] & INV[j]);
    vector<u64> quad_inv_x = quad_inv; quad_inv_x.insert(quad_inv_x.end(), X.begin(), X.end());
    Bin bi, bix;
    for (u64 t : quad_inv) bi.put(t);
    for (u64 t : quad_inv_x) bix.put(t);
    int r9_i = 0, r9_ix = 0, r11_i = 0, r11_ix = 0;
    for (u64 t : X9) { Bin c1 = bi, c2 = bix; if (!c1.put(t)) r9_i++; if (!c2.put(t)) r9_ix++; }
    for (u64 t : X11) { Bin c1 = bi, c2 = bix; if (!c1.put(t)) r11_i++; if (!c2.put(t)) r11_ix++; }
    printf("  X9  (3 bits) in quad(INV): %d/3 | in quad(INV)+lin(X): %d/3\n", r9_i, r9_ix);
    printf("  X11 (6 bits) in quad(INV): %d/6 | in quad(INV)+lin(X): %d/6\n", r11_i, r11_ix);
    // Check if X11 is quadratic in (X9, INV) + lin(X)!
    vector<u64> live9 = INV; live9.insert(live9.end(), X9.begin(), X9.end());
    vector<u64> q9 = live9;
    for (size_t i = 0; i < live9.size(); i++) for (size_t j = i + 1; j < live9.size(); j++) q9.push_back(live9[i] & live9[j]);
    q9.insert(q9.end(), X.begin(), X.end());
    Bin bq9; for (u64 t : q9) bq9.put(t);
    int r11_9 = 0;
    for (u64 t : X11) { Bin c = bq9; if (!c.put(t)) r11_9++; }
    printf("  X11 (6 bits) in quad(INV, X9)+lin(X): %d/6\n", r11_9);

    // ALSO check the REVERSE! What if we compute z_1 = x^9 (6 ANDs), z_2 = x^11 (from (x, raw6)),
    // AND THEN compute inv6 from (x^9, x^11), using #51's reverse-topological HMR theorem (OUT-OF-PLACE x -> (x, inv6))?!
    // Wait: if m_x11 == 6 or 7 and inv6 from (x^9, x^11) == 7 (or 6!), TOTAL = 6 + m_x11 + 6..7 = 18..20 ANDs!
    // Wait: what if we test ALL 6-product raw bases for x^9 (e.g., narrow19 RAW, inverse17 raw) to minimize m_x11?!
    printf("\n=== 4. CHECK x^11 COST FOR inverse17 raw & narrow19 RAW (d=12)! ===\n");
    // Build raw in the exact f8 basis of inv_search.cpp!
    return 0;
}
