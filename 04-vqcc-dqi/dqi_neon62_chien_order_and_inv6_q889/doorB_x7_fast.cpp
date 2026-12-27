// SPDX-License-Identifier: Apache-2.0
// Fast check of x^7 from (x, x^3, ext2) [14w] and inv6 from (x^3, x^7) [12w] (using deduplicated ub)!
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
static u64 X_TT[6], X_LIN[64];
static unsigned wedge6(unsigned a, unsigned b) {
    unsigned r = 0; int k = 0;
    for (int j = 0; j < 6; j++) for (int i = 0; i < j; i++, k++)
        r |= ((((a >> j) & (b >> i)) ^ ((b >> j) & (a >> i))) & 1) << k;
    return r;
}
static unsigned tt_to_quad15(u64 tt) {
    unsigned r = 0; int k = 0;
    for (int j = 0; j < 6; j++) for (int i = 0; i < j; i++, k++)
        r |= (((tt >> 0) ^ (tt >> (1 << i)) ^ (tt >> (1 << j)) ^ (tt >> ((1 << i) | (1 << j)))) & 1) << k;
    return r;
}
static void check_fast(const char* lbl, const vector<u64>& sigs, const vector<u64>& tgts) {
    int d = (int)sigs.size(), m = (int)tgts.size();
    Bin s; for (u64 t : sigs) s.put(t);
    int need = 0; for (int j = 0; j < m; j++) if (s.put(tgts[j], 1ULL << j)) need++;
    u64 tab[8][256];
    for (int i = 0; i < 8; i++) for (int j = 0; j < 256; j++) tab[i][j] = s.reduce(u64(j) << (8 * i));
    u64 len = 1ULL << d;
    vector<u64> vs(len, 0);
    for (u64 i = 1; i < len; i++) vs[i] = vs[i & (i - 1)] ^ sigs[countr_zero(i)];
    vector<u64> keys; keys.reserve((len - 1) * (len - 2) / 6);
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
    int g2 = 0, g3 = 0;
    for (size_t i = 0; i < ub.size(); i++)
        for (size_t j = i + 1; j < ub.size(); j++) {
            Basis6 t = ub[i]; t.merge(ub[j]); g2 = max(g2, t.rank());
            for (size_t k = j + 1; k < ub.size(); k++) { Basis6 t3 = t; t3.merge(ub[k]); g3 = max(g3, t3.rank()); }
        }
    printf("  [%-34s d=%2d need=%d] grp=%6d ub=%3zu z=%d mg=%d 2g=%d 3g=%d\n",
           lbl, d, need, ng, ub.size(), base.rank(), mg, g2, g3);
}
int main() {
    init_gf64();
    for (int j = 0; j < 6; j++) { X_TT[j] = 0; for (int x = 0; x < 64; x++) if ((x >> j) & 1) X_TT[j] |= 1ULL << x; }
    X_LIN[0] = 0;
    for (int m = 1; m < 64; m++) X_LIN[m] = X_LIN[m & (m - 1)] ^ X_TT[countr_zero(unsigned(m))];
    vector<u64> x3(6, 0), x7(6, 0), inv(6, 0);
    for (int j = 0; j < 6; j++) for (int x = 0; x < 64; x++) {
        if ((pow6(x, 3) >> j) & 1) x3[j] |= 1ULL << x;
        if ((pow6(x, 7) >> j) & 1) x7[j] |= 1ULL << x;
        if ((pow6(x, 62) >> j) & 1) inv[j] |= 1ULL << x;
    }
    vector<u64> s12(x3.begin(), x3.end()); s12.insert(s12.end(), x7.begin(), x7.end());
    check_fast("inv6 from (x^3, x^7) [12w]", s12, inv);
    // Also check y^11 from (y, y^3) [12w] (since y^11 = y^3 * y^8!)
    vector<u64> x11(6, 0);
    for (int j = 0; j < 6; j++) for (int x = 0; x < 64; x++) if ((pow6(x, 11) >> j) & 1) x11[j] |= 1ULL << x;
    vector<u64> sy12(X_TT, X_TT + 6); sy12.insert(sy12.end(), x3.begin(), x3.end());
    check_fast("y^11 from (y, y^3) [12w]", sy12, x11);
    return 0;
}
