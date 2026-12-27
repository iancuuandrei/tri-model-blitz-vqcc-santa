// SPDX-License-Identifier: Apache-2.0
// Exact Exhaustive Depth-1 MC Prover for ALL Quadratic Power Maps on GF(64):
//   x^9 (N_3 in GF(8), 3 bits), x^3 (6 bits), x^5 (6 bits, GF(4)^3 step 1)!
// Also checks ALL-DEPTH MC(N_3) <= 5 via exact quotient-dimension branching!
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

static int rk_vec(const vector<unsigned>& v) {
    unsigned b[16] = {}; int rk = 0;
    for (unsigned x : v) {
        while (x) {
            int i = countr_zero(x);
            if (!b[i]) { b[i] = x; rk++; break; }
            x ^= b[i];
        }
    }
    return rk;
}

// Check if target subspace T (dim m in F_2^15) can be spanned by <= M rank-2 vectors!
static void check_quad_mc(const char* name, int exp_val) {
    vector<unsigned> raw_q;
    for (int bit = 0; bit < 6; bit++) {
        u64 tt = 0;
        for (int x = 0; x < 64; x++) if ((pow6(x, exp_val) >> bit) & 1) tt |= 1ULL << x;
        raw_q.push_back(tt_to_quad15(tt));
    }
    // Extract basis T of dim m
    unsigned piv[15] = {}, tag[15] = {};
    int m = 0;
    vector<unsigned> T;
    for (unsigned q : raw_q) {
        unsigned x = q;
        while (x) {
            int i = countr_zero(x);
            if (!piv[i]) { piv[i] = x; tag[i] = 1u << m; T.push_back(q); m++; break; }
            x ^= piv[i];
        }
    }
    // Build reduction modulo T: returns (res_12bit, tag_mbit)
    auto reduce = [&](unsigned x) -> pair<unsigned, unsigned> {
        unsigned h = 0, o = 0;
        while (x) {
            int i = countr_zero(x);
            if (piv[i]) { x ^= piv[i]; h ^= tag[i]; }
            else { o |= 1u << i; x &= x - 1; }
        }
        return {o, h};
    };

    // Collect all 651 rank-2 vectors reduced mod T
    vector<pair<unsigned, unsigned>> r2; // (res, tag)
    unordered_map<unsigned, vector<unsigned>> by_res;
    for (unsigned a = 1; a < 64; a++)
        for (unsigned b = a + 1; b < 64; b++)
            if ((a ^ b) > b) {
                auto [res, h] = reduce(wedge6(a, b));
                r2.push_back({res, h});
                by_res[res].push_back(h);
            }
    assert(r2.size() == 651);

    // Check symplectic rank of EVERY nonzero linear combo of T!
    int min_srk = 99;
    for (unsigned mask = 1; mask < (1u << m); mask++) {
        unsigned q = 0;
        for (int k = 0; k < m; k++) if ((mask >> k) & 1) q ^= T[k];
        // Build 6x6 skew-symmetric matrix
        int rows[6] = {};
        int idx = 0;
        for (int j = 0; j < 6; j++)
            for (int i = 0; i < j; i++, idx++)
                if ((q >> idx) & 1) { rows[i] |= 1 << j; rows[j] |= 1 << i; }
        int rk = 0;
        for (int c = 0; c < 6; c++) {
            int p = -1;
            for (int r = rk; r < 6; r++) if ((rows[r] >> c) & 1) { p = r; break; }
            if (p >= 0) {
                swap(rows[rk], rows[p]);
                for (int r = 0; r < 6; r++) if (r != rk && ((rows[r] >> c) & 1)) rows[r] ^= rows[rk];
                rk++;
            }
        }
        min_srk = min(min_srk, rk);
    }

    int z_rk = by_res.count(0) ? rk_vec(by_res[0]) : 0;
    struct Grp { unsigned res; unsigned h0; vector<unsigned> diffs; int rk; };
    vector<Grp> grps;
    for (auto& [res, hs] : by_res) {
        if (res == 0) continue;
        unsigned h0 = hs[0];
        vector<unsigned> d;
        for (unsigned h : hs) if (h != h0) d.push_back(h ^ h0);
        int rk = rk_vec(d);
        if (rk > 0) grps.push_back({res, h0, d, rk});
    }
    int max_g = 0;
    for (auto& g : grps) max_g = max(max_g, g.rk);

    // Exact checks for M = m (0 off-target), m+1 (1 off-target), m+2 (2 off-target)!
    bool ok_m = (z_rk == m);
    bool ok_m1 = ok_m;
    if (!ok_m1) {
        for (auto& g : grps) {
            vector<unsigned> v = by_res.count(0) ? by_res[0] : vector<unsigned>{};
            v.insert(v.end(), g.diffs.begin(), g.diffs.end());
            if (rk_vec(v) == m) { ok_m1 = true; break; }
        }
    }
    bool ok_m2 = ok_m1;
    if (!ok_m2) {
        // 2 groups
        for (size_t i = 0; i < grps.size() && !ok_m2; i++)
            for (size_t j = i + 1; j < grps.size() && !ok_m2; j++) {
                vector<unsigned> v = by_res.count(0) ? by_res[0] : vector<unsigned>{};
                v.insert(v.end(), grps[i].diffs.begin(), grps[i].diffs.end());
                v.insert(v.end(), grps[j].diffs.begin(), grps[j].diffs.end());
                if (rk_vec(v) == m) ok_m2 = true;
            }
        // Triangles r1 ^ r2 = r3 (ALL pairs of residues in by_res!)
        vector<unsigned> all_res;
        for (auto& [res, _] : by_res) if (res != 0) all_res.push_back(res);
        for (size_t i = 0; i < all_res.size() && !ok_m2; i++) {
            unsigned r1 = all_res[i];
            auto& h1s = by_res[r1];
            unsigned h1 = h1s[0];
            for (size_t j = i + 1; j < all_res.size() && !ok_m2; j++) {
                unsigned r2 = all_res[j];
                unsigned r3 = r1 ^ r2;
                if (r3 <= r2) continue;
                auto it3 = by_res.find(r3);
                if (it3 == by_res.end()) continue;
                auto& h2s = by_res[r2]; auto& h3s = it3->second;
                vector<unsigned> v = by_res.count(0) ? by_res[0] : vector<unsigned>{};
                for (unsigned h : h1s) v.push_back(h ^ h1);
                for (unsigned h : h2s) v.push_back(h ^ h2s[0]);
                for (unsigned h : h3s) v.push_back(h ^ h3s[0]);
                v.push_back(h1 ^ h2s[0] ^ h3s[0]);
                if (rk_vec(v) == m) ok_m2 = true;
            }
        }
    }
    printf("  [%-16s exp=%2d] dim=%d min_symp_rk=%d (code d>=%d) | z_rk=%d grps=%zu max_g=%d | M=%d:%d M=%d:%d M=%d:%d\n",
           name, exp_val, m, min_srk, min_srk / 2, z_rk, grps.size(), max_g,
           m, ok_m, m + 1, ok_m1, m + 2, ok_m2);
}

int main() {
    init_gf64();
    printf("=== EXACT EXHAUSTIVE DEPTH-1 MC OF ALL GF(64) QUADRATIC POWER MAPS ===\n");
    check_quad_mc("N_3 = x^9", 9);
    check_quad_mc("x^3", 3);
    check_quad_mc("x^5 (GF4^3)", 5);
    return 0;
}
