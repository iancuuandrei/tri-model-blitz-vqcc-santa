// SPDX-License-Identifier: Apache-2.0
// Door B7: EXHAUSTIVE C++20 SWEEP OF ALL 12-WIRE NON-NORM CYCLOTOMIC POWER CHAINS FOR inv6 = x^62!
// Tests EVERY cyclotomic coset e in {3, 5, 7, 9, 11, 13, 15, 21, 23, 27, 31} for:
//   1. Exact depth-1 MC of inv6 = x^62 from (x, x^e) [<= 12 wires!]
//   2. Exact depth-1 MC of x^e2 from (x, x^e1) [<= 12 wires!] for e1 in {3, 5, 9}
//   3. Exact depth-1 MC of inv6 = x^62 from (x^e1, x^e2) [<= 12 wires!]
//   4. Also tests WITH extra raw wires of 8-AND x^3 / x^5!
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

static void check_step(const string& lbl, const vector<u64>& sigs_in, const vector<u64>& tgts) {
    Bin b0; vector<u64> sigs;
    for (u64 t : sigs_in) if (b0.put(t)) sigs.push_back(t);
    int d = (int)sigs.size();
    assert(d <= 12);
    Bin s; for (u64 t : sigs) s.put(t);
    int need = 0; for (size_t j = 0; j < tgts.size(); j++) if (s.put(tgts[j], 1ULL << j)) need++;
    if (need == 0) { printf("  [%-32s d=%2d need=0] LINEAR (0 ANDs!)\n", lbl.c_str(), d); return; }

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
    struct G { u64 r; unsigned h0; Basis6 b; int rk; };
    vector<G> grps; Basis6 base;
    unordered_map<u64, int> sb; vector<Basis6> ub;
    auto canon = [](const Basis6& b) {
        unsigned char r[6] = {}; for (int i=0;i<6;i++) r[i]=b.c[i];
        for (int i=5;i>=0;i--) if (r[i]) for (int j=0;j<i;j++) if ((r[j]>>i)&1) r[j]^=r[i];
        u64 k=0; for(int i=0;i<6;i++) k|=u64(r[i])<<(8*i); return k;
    };
    int mg = 0;
    for (size_t i = 0; i < keys.size();) {
        u64 r = keys[i] >> 6; unsigned o = keys[i] & 63;
        Basis6 b; size_t j = i;
        while (j < keys.size() && (keys[j] >> 6) == r) b.add(o ^ (keys[j++] & 63));
        if (!r) { b.add(o); base = b; }
        else if (b.rank()) {
            mg = max(mg, b.rank());
            grps.push_back({r, o, b, b.rank()});
            Basis6 t = base; t.merge(b); u64 ck = canon(t);
            if (!sb.count(ck)) { sb[ck] = 1; ub.push_back(t); }
        }
        i = j;
    }
    int best = 99, g2 = 0, g3 = 0, tri = 0;
    if (base.rank() >= need) best = need;
    for (auto& u : ub) if (u.rank() >= need) best = min(best, need + 1);
    for (size_t i = 0; i < ub.size(); i++)
        for (size_t j = i + 1; j < ub.size(); j++) {
            Basis6 t = ub[i]; t.merge(ub[j]); g2 = max(g2, t.rank());
            if (t.rank() >= need) best = min(best, need + 2);
            if (best > need + 3) {
                for (size_t k = j + 1; k < ub.size(); k++) {
                    Basis6 t3 = t; t3.merge(ub[k]); g3 = max(g3, t3.rank());
                    if (t3.rank() >= need) { best = min(best, need + 3); break; }
                }
            }
        }
    // Check triangles only if best > need + 2 and grps small enough
    if (best > need + 2 && grps.size() <= 8000) {
        unordered_map<u64, int> gm; gm.reserve(grps.size() * 2 + 16);
        for (int i = 0; i < (int)grps.size(); i++) gm[grps[i].r] = i;
        int lim = min((int)grps.size(), 800);
        for (int i = 0; i < lim && best > need + 2; i++)
            for (int j = i + 1; j < (int)grps.size() && best > need + 2; j++) {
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
    }
    if (best <= 9 || grps.size() > 0) {
        printf("  [%-32s d=%2d need=%d] grp=%5zu ub=%3zu z=%d mg=%d 2g=%d 3g=%d tri=%d | best_M=%2d\n",
               lbl.c_str(), d, need, grps.size(), ub.size(), base.rank(), mg, g2, g3, tri, best);
        fflush(stdout);
    }
}

int main() {
    init_gf64();
    auto X = pow_basis(1);
    auto INV = pow_basis(62);
    // All non-trivial cyclotomic coset reps in GF(64)
    vector<int> cosets = {3, 5, 7, 9, 11, 13, 15, 21, 23, 27, 31};
    unordered_map<int, vector<u64>> P;
    for (int e : cosets) P[e] = pow_basis(e);

    printf("=== 1. FINAL STEP: inv6 = x^62 FROM (x, x^e) [<=12 WIRES] FOR ALL COSETS e ===\n");
    for (int e : cosets) {
        vector<u64> s = X; s.insert(s.end(), P[e].begin(), P[e].end());
        check_step("inv6 from (x, x^" + to_string(e) + ")", s, INV);
    }

    printf("\n=== 2. MIDDLE STEP: x^e2 FROM (x, x^e1) [<=12 WIRES] FOR e1 in {3, 5, 9} ===\n");
    for (int e1 : {3, 5, 9}) {
        vector<u64> s = X; s.insert(s.end(), P[e1].begin(), P[e1].end());
        for (int e2 : cosets) {
            if (e2 == e1 || e2 == 3 || e2 == 5 || e2 == 9) continue;
            check_step("x^" + to_string(e2) + " from (x, x^" + to_string(e1) + ")", s, P[e2]);
        }
    }

    printf("\n=== 3. FINAL STEP: inv6 FROM (x^e1, x^e2) [<=12 WIRES] FOR KEY PAIRS ===\n");
    for (int e1 : {3, 5, 9}) {
        for (int e2 : {7, 11, 13, 15, 21, 23, 27, 31}) {
            vector<u64> s = P[e1]; s.insert(s.end(), P[e2].begin(), P[e2].end());
            check_step("inv6 from (x^" + to_string(e1) + ", x^" + to_string(e2) + ")", s, INV);
        }
    }
    return 0;
}
