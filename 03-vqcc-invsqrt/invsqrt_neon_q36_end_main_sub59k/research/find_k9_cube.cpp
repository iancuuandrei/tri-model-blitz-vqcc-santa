// SPDX-License-Identifier: Apache-2.0
// Ultra-fast C++ finder for exact 3-mask cube L9a & L9b & L9c == [k==9] on post (30b) or pre (25b)!
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>

struct B256 { uint64_t w[4]; };
inline int pop256(const B256& a) {
    return __builtin_popcountll(a.w[0]) + __builtin_popcountll(a.w[1])
         + __builtin_popcountll(a.w[2]) + __builtin_popcountll(a.w[3]);
}
inline B256 band(const B256& a, const B256& b) {
    return {{a.w[0]&b.w[0], a.w[1]&b.w[1], a.w[2]&b.w[2], a.w[3]&b.w[3]}};
}
inline void bxor(B256& a, const B256& b) {
    a.w[0]^=b.w[0]; a.w[1]^=b.w[1]; a.w[2]^=b.w[2]; a.w[3]^=b.w[3];
}
inline int msb256(const B256& a) {
    if (a.w[3]) return 192 + (63 - __builtin_clzll(a.w[3]));
    if (a.w[2]) return 128 + (63 - __builtin_clzll(a.w[2]));
    if (a.w[1]) return  64 + (63 - __builtin_clzll(a.w[1]));
    if (a.w[0]) return       (63 - __builtin_clzll(a.w[0]));
    return -1;
}

int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r");
    if (!f) return 1;
    int nvars = atoi(argv[2]);
    int ncol = nvars + 1;
    B256 C[32]; memset(C, 0, sizeof(C));
    char buf[512];
    for (int j = 0; j < 31; ++j) {
        if (!fgets(buf, sizeof(buf), f)) return 2;
        if (j < ncol) {
            for (int i = 0; i < 255; ++i)
                if (buf[i] == '1') C[j].w[i>>6] |= (1ULL << (i&63));
        }
    }
    if (!fgets(buf, sizeof(buf), f)) return 3;
    fclose(f);
    // k==9 is x=4..15 -> indices 3..14 (12 rows)! Wait: check from buf (we'll pass target==[k==9]!)
    std::vector<int> ones, zeros;
    for (int i = 0; i < 255; ++i) {
        if (buf[i] == '1') ones.push_back(i);
        else zeros.push_back(i);
    }
    int n1 = ones.size(), n0 = zeros.size();
    uint32_t C1[32];
    for (int j = 0; j < ncol; ++j) {
        uint32_t v = 0;
        for (int r = 0; r < n1; ++r)
            if ((C[j].w[ones[r]>>6] >> (ones[r]&63)) & 1ULL) v |= (1U << r);
        C1[j] = v;
    }
    // Nullspace of C1 (linear masks == 0 on all ones)
    uint32_t pw[32]={0}, pm[32]={0};
    std::vector<uint32_t> nulls;
    for (int j = 0; j < ncol; ++j) {
        uint32_t w = C1[j], m = 1U << j;
        while (w) {
            int p = 31 - __builtin_clz(w);
            if (!pw[p]) { pw[p] = w; pm[p] = m; break; }
            w ^= pw[p]; m ^= pm[p];
        }
        if (!w) nulls.push_back(m);
    }
    int d = nulls.size();
    B256 C0[32]; memset(C0, 0, sizeof(C0));
    for (int j = 0; j < ncol; ++j)
        for (int r = 0; r < n0; ++r)
            if ((C[j].w[zeros[r]>>6] >> (zeros[r]&63)) & 1ULL) C0[j].w[r>>6] |= (1ULL << (r&63));
    std::vector<B256> nv(d);
    for (int k = 0; k < d; ++k) {
        memset(&nv[k], 0, sizeof(B256));
        for (int j = 0; j < ncol; ++j) if ((nulls[k] >> j) & 1) bxor(nv[k], C0[j]);
    }
    B256 all0; memset(&all0, 0, sizeof(all0));
    for (int r = 0; r < n0; ++r) all0.w[r>>6] |= (1ULL << (r&63));

    // Enumerate ALL 2^d masks (d<=19 -> 524,288) via Gray code, keep best 4000!
    struct Cand { int bc; uint32_t m; B256 v; };
    std::vector<Cand> cands;
    cands.reserve(20000);
    int thresh = (d >= 18) ? 103 : 108;
    uint32_t cur_m = 1; B256 cur_v = all0;
    int best_s = 999;
    uint32_t tot = 1U << d;
    for (uint32_t g = 0; g < tot; ++g) {
        int bc = pop256(cur_v);
        if (bc < best_s) best_s = bc;
        if (bc <= thresh) cands.push_back({bc, cur_m, cur_v});
        if (g + 1 < tot) {
            int bit = __builtin_ctz(g + 1);
            cur_m ^= nulls[bit];
            bxor(cur_v, nv[bit]);
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b){ return a.bc < b.bc; });
    if (cands.size() > 3500) cands.resize(3500);
    printf("nvars=%d n1=%d d=%d best_single=%d pool=%zu\n", nvars, n1, d, best_s, cands.size());

    auto can_kill = [&](const B256& S, uint32_t& mc_out) -> bool {
        B256 piv[256]; uint32_t pm2[256]; bool has[256]={0};
        for (int k = 0; k < d; ++k) {
            B256 w = band(nv[k], S);
            uint32_t m = 1U << k;
            while (true) {
                int p = msb256(w);
                if (p < 0) break;
                if (!has[p]) { has[p]=true; piv[p]=w; pm2[p]=m; break; }
                bxor(w, piv[p]); m ^= pm2[p];
            }
        }
        B256 z = S; uint32_t sol = 0;
        while (true) {
            int p = msb256(z);
            if (p < 0) break;
            if (!has[p]) return false;
            bxor(z, piv[p]); sol ^= pm2[p];
        }
        uint32_t mc = 1;
        for (int k = 0; k < d; ++k) if ((sol >> k) & 1) mc ^= nulls[k];
        mc_out = mc;
        return true;
    };

    int best_pair = 999;
    for (size_t i = 0; i < cands.size(); ++i) {
        for (size_t j = i + 1; j < cands.size(); ++j) {
            B256 S = band(cands[i].v, cands[j].v);
            int bc = pop256(S);
            if (bc < best_pair) best_pair = bc;
            if (bc <= d) {
                uint32_t mc = 0;
                if (can_kill(S, mc)) {
                    printf(">>> JACKPOT 3-MASK CUBE [k==9] (pair_z=%d): L9 = (%u, %u, %u)\n",
                           bc, cands[i].m, cands[j].m, mc);
                    return 0;
                }
            }
        }
    }
    printf("No 3-mask cube found in top %zu (best_pair=%d vs d=%d)\n", cands.size(), best_pair, d);
    return 0;
}
