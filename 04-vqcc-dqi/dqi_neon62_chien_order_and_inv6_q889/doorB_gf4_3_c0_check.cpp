// SPDX-License-Identifier: Apache-2.0
// Door B4b:
//   1. Exact proof whether N_2 = x^21 (mod deg<=2) has ANY rank-1 cubic bit (divisible by a linear form L(x))!
//      (If NONE, then computing N_2 requires >= 3 cubic ANDs over ANY quadratic basis!)
//   2. Extract explicit 3-AND N_2 circuit -> get extra cubic wire c_0 -> check if
//      inv6 from (x^5, N_2, c_0, ext2) [11w] or (x0, x^5, N_2, c_0, ext2) [12w] drops below 9 ANDs!
//   3. Check ALL 20 deg-3 monomials of N_2 = x^21 and exact lower bound on GF(4)^3!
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

static u64 X_TT[6], X_LIN[64];

static u64 mobius(u64 tt) {
    u64 a = tt;
    for (int b = 0; b < 6; b++) {
        u64 step = 1ULL << b;
        u64 na = a;
        for (int i = 0; i < 64; i++) if (i & step) na ^= ((a >> (i ^ step)) & 1ULL) << i;
        a = na;
    }
    return a;
}

static unsigned deg3_vec20(u64 tt) {
    u64 anf = mobius(tt);
    unsigned out = 0; int k = 0;
    for (int i = 0; i < 64; i++) if (__builtin_popcount(i) == 3) {
        if ((anf >> i) & 1) out |= 1u << k;
        k++;
    }
    assert(k == 20);
    return out;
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

int main() {
    init_gf64();
    for (int j = 0; j < 6; j++) {
        X_TT[j] = 0;
        for (int x = 0; x < 64; x++) if ((x >> j) & 1) X_TT[j] |= 1ULL << x;
    }
    X_LIN[0] = 0;
    for (int m = 1; m < 64; m++) X_LIN[m] = X_LIN[m & (m - 1)] ^ X_TT[countr_zero(unsigned(m))];

    // 1. Check if ANY nonzero linear combination of N_2 = x^21 is divisible by ANY linear form L(x) mod deg<=2!
    vector<u64> n2_bas;
    {
        Bin b;
        for (int j = 0; j < 6; j++) {
            u64 t = 0;
            for (int x = 0; x < 64; x++) if ((pow6(x, 21) >> j) & 1) t |= 1ULL << x;
            if (b.put(t)) n2_bas.push_back(t);
        }
    }
    assert(n2_bas.size() == 2);
    printf("=== 1. EXACT CUBIC RANK / DIVISIBILITY TEST FOR N_2 = x^21 (MOD DEG <= 2) ===\n");
    // A degree-3 polynomial f is divisible by linear form L(x) mod deg<=2 iff f restricted to {L(x)=0} has deg <= 2!
    // Equivalently, L(x) * Q(x) has deg3 part in span({deg3(L & x_i & x_j) : 0 <= i < j < 6})!
    unsigned n2_d3[3] = {deg3_vec20(n2_bas[0]), deg3_vec20(n2_bas[1]), deg3_vec20(n2_bas[0] ^ n2_bas[1])};
    int div_hits = 0;
    for (int lm = 1; lm < 64; lm++) {
        u64 L = X_LIN[lm];
        // Build basis of deg3(L & x_i & x_j) (15 generators, actually dim 10!)
        unsigned piv[20] = {};
        for (int i = 0; i < 6; i++)
            for (int j = i + 1; j < 6; j++) {
                unsigned v = deg3_vec20(L & X_TT[i] & X_TT[j]);
                while (v) {
                    int b = countr_zero(v);
                    if (!piv[b]) { piv[b] = v; break; }
                    v ^= piv[b];
                }
            }
        for (int c = 0; c < 3; c++) {
            unsigned v = n2_d3[c];
            while (v) {
                int b = countr_zero(v);
                if (!piv[b]) break;
                v ^= piv[b];
            }
            if (v == 0) { div_hits++; printf("  DIVISIBLE! c=%d L=%d\n", c, lm); }
        }
    }
    printf("  Nonzero N_2 bits divisible by ANY linear form L(x) mod deg<=2: %d / 189!\n", div_hits);
    if (div_hits == 0) {
        printf("  THEOREM: NO nonzero bit of N_2 = x^21 is L(x)*Q(x) mod deg<=2! Therefore N_2 requires >= 3 cubic ANDs over ANY quadratic basis (2 cubic ANDs IMPOSSIBLE)!\n");
    }

    // 2. Check inv6 from (x^5 [6], N_2 [2], c_0 [1], ext2 [2], x0 [1]) = 12 wires!
    // First compute explicit 8-AND x^5 and 3-AND N_2 from (x, x^5, ext2)!
    printf("\n=== 2. EXTRACT 3-AND N_2 EXTRA CUBIC WIRE c_0 & CHECK inv6 AT 11w/12w ===\n");
    // Build x^5 and inv6
    vector<u64> x5(6, 0), inv_tts(6, 0);
    for (int j = 0; j < 6; j++)
        for (int x = 0; x < 64; x++) {
            if ((pow6(x, 5) >> j) & 1) x5[j] |= 1ULL << x;
            if ((pow6(x, 62) >> j) & 1) inv_tts[j] |= 1ULL << x;
        }
    // Use normal basis of GF(64)/GF(4) directly to construct exact 3-AND N_2 = (a*b)*c + quad!
    // Wait: find ANY 3-AND N_2 from (x, x^5, ext2) — or even simpler: in normal basis over GF(4),
    // x = (a, b, c) in GF(4)^3, so ab, bc, ca are linear in (x, x^5), and N_2 = (ab)*c + quad!
    // The 3 ANDs of (ab)*c in GF(4) are: g0 = (ab)_0 & c_0, g1 = (ab)_1 & c_1, g2 = ((ab)_0^(ab)_1) & (c_0^c_1)!
    // So the extra cubic wire c_0 is simply (ab)_0 & c_0!
    // Let's find a normal basis (th, th^4, th^16) of GF(64)/GF(4)!
    int omega = pow6(2, 21); // primitive cube root of unity in GF(4)
    assert(pow6(omega, 3) == 1 && omega != 1);
    int th = -1;
    for (int cand = 1; cand < 64; cand++) {
        // Check {cand, omega*cand, cand^4, omega*cand^4, cand^16, omega*cand^16} has rank 6!
        int b6[6] = {cand, E6[(L6[cand]+L6[omega])%63], pow6(cand, 4), E6[(L6[pow6(cand,4)]+L6[omega])%63], pow6(cand, 16), E6[(L6[pow6(cand,16)]+L6[omega])%63]};
        int rows[6]; for (int i=0;i<6;i++) rows[i]=b6[i];
        int rk=0;
        for (int c=0;c<6;c++){
            int p=-1; for (int r=rk;r<6;r++) if ((rows[r]>>c)&1){p=r;break;}
            if (p>=0){swap(rows[rk],rows[p]); for(int r=0;r<6;r++) if(r!=rk&&((rows[r]>>c)&1)) rows[r]^=rows[rk]; rk++;}
        }
        if (rk==6) { th = cand; break; }
    }
    assert(th > 0);
    // Map each x in 0..63 to (a, b, c) in GF(4)^3 (each 2 bits: 0,1,2,3 where 2=omega, 3=omega^2)
    int b6[6] = {th, E6[(L6[th]+L6[omega])%63], pow6(th, 4), E6[(L6[pow6(th,4)]+L6[omega])%63], pow6(th, 16), E6[(L6[pow6(th,16)]+L6[omega])%63]};
    int to_abc[64] = {};
    for (int m = 0; m < 64; m++) {
        int val = 0;
        for (int i = 0; i < 6; i++) if ((m >> i) & 1) val ^= b6[i];
        to_abc[val] = m;
    }
    auto gf4_mul = [](int u, int v) {
        int u0 = u & 1, u1 = (u >> 1) & 1, v0 = v & 1, v1 = (v >> 1) & 1;
        return ((u0 & v0) ^ (u1 & v1)) | (((u0 & v1) ^ (u1 & v0) ^ (u1 & v1)) << 1);
    };
    u64 c0_tt = 0, c1_tt = 0, c2_tt = 0;
    for (int x = 0; x < 64; x++) {
        int m = to_abc[x];
        int a = m & 3, b = (m >> 2) & 3, c = (m >> 4) & 3;
        int ab = gf4_mul(a, b);
        if ((ab & 1) & (c & 1)) c0_tt |= 1ULL << x;
        if (((ab >> 1) & 1) & ((c >> 1) & 1)) c1_tt |= 1ULL << x;
        if ((((ab & 1) ^ ((ab >> 1) & 1)) & ((c & 1) ^ ((c >> 1) & 1)))) c2_tt |= 1ULL << x;
    }
    // Check inv6 from (x^5[6], N_2[2], c0_tt, c1_tt) [10w] AND (x0..2, x^5[6], N_2[2], c0_tt) [12w]!
    auto test_fin = [&](const char* lbl, const vector<u64>& sigs) {
        int d = (int)sigs.size();
        Bin s; for (u64 t : sigs) if (!s.put(t)) { printf("  [%s] dep!\n", lbl); return; }
        for (int j = 0; j < 6; j++) s.put(inv_tts[j], 1ULL << j);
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
        struct G { u64 r; unsigned h0; Basis6 b; int rk; };
        vector<G> grps; Basis6 base;
        for (size_t i = 0; i < keys.size();) {
            u64 r = keys[i] >> 6; unsigned o = keys[i] & 63;
            Basis6 b; size_t j = i;
            while (j < keys.size() && (keys[j] >> 6) == r) b.add(o ^ (keys[j++] & 63));
            if (!r) { b.add(o); base = b; }
            else if (b.rank()) grps.push_back({r, o, b, b.rank()});
            i = j;
        }
        int mg = 0, g2 = 0, tri = 0, best = 99;
        for (auto& g : grps) mg = max(mg, g.rk);
        unordered_map<u64, int> sb; vector<Basis6> ub;
        auto canon = [](const Basis6& b) {
            unsigned char r[6] = {}; for (int i=0;i<6;i++) r[i]=b.c[i];
            for (int i=5;i>=0;i--) if (r[i]) for (int j=0;j<i;j++) if ((r[j]>>i)&1) r[j]^=r[i];
            u64 k=0; for(int i=0;i<6;i++) k|=u64(r[i])<<(8*i); return k;
        };
        for (auto& g : grps) { Basis6 t=base; t.merge(g.b); u64 ck=canon(t); if (!sb.count(ck)){sb[ck]=1; ub.push_back(t);} }
        for (size_t i=0;i<ub.size();i++) for (size_t j=i+1;j<ub.size();j++){
            Basis6 t=ub[i]; t.merge(ub[j]); g2=max(g2,t.rank()); if(t.rank()==6) best=min(best,8);
        }
        unordered_map<u64,int> gm; for(int i=0;i<(int)grps.size();i++) gm[grps[i].r]=i;
        int lim = min((int)grps.size(), 1000);
        for (int i=0;i<lim;i++) for (int j=i+1;j<(int)grps.size();j++){
            u64 r3=grps[i].r^grps[j].r; Basis6 v=base; v.merge(grps[i].b); v.merge(grps[j].b);
            auto it=gm.find(r3);
            if (it!=gm.end()){ v.merge(grps[it->second].b); v.add(grps[i].h0^grps[j].h0^grps[it->second].h0); tri=max(tri,v.rank()); if(v.rank()==6) best=min(best,8); }
            else if (v.rank()>=4){ auto f=lower_bound(keys.begin(),keys.end(),r3<<6); if(f!=keys.end()&&(*f>>6)==r3){ v.add(grps[i].h0^grps[j].h0^(*f&63)); tri=max(tri,v.rank()); if(v.rank()==6) best=min(best,8); } }
        }
        printf("  [%-36s d=%2d] grp=%5zu ub=%3zu z=%d mg=%d 2g=%d tri=%d | best<=8:%d\n",
               lbl, d, grps.size(), ub.size(), base.rank(), mg, g2, tri, best);
    };
    vector<u64> s9 = x5; s9.push_back(n2_bas[0]); s9.push_back(n2_bas[1]); s9.push_back(c0_tt);
    test_fin("inv6 from (x^5, N2, c0) [9w]", s9);
    vector<u64> s12 = s9; s12.push_back(X_TT[0]); s12.push_back(X_TT[1]); s12.push_back(X_TT[2]);
    test_fin("inv6 from (x0..2, x^5, N2, c0) [12w]", s12);
    return 0;
}
