// SPDX-License-Identifier: Apache-2.0
// Test if pre_h1_102 (102 rows, 25 vars) has a 2-AND representation L0 ^ (w2 & (L1 ^ A&B))!
// Step 1: SA on L0 to minimize errors |{i : L0(x_i) != y_i}|.
// Step 2: Whenever |E_bad| <= 26 and solvable for w2==1 on E_bad, minimize |{w2==1}| and test rank-1 on {w2==1}!
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>

struct B128 { uint64_t lo, hi; };
inline int pop128(B128 a) { return __builtin_popcountll(a.lo) + __builtin_popcountll(a.hi); }
inline B128 bxor(B128 a, B128 b) { return {a.lo ^ b.lo, a.hi ^ b.hi}; }
inline B128 band(B128 a, B128 b) { return {a.lo & b.lo, a.hi & b.hi}; }

int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r");
    if (!f) return 1;
    int nvars = atoi(argv[2]);
    double limit_sec = (argc > 3) ? atof(argv[3]) : 8.0;
    int ncol = nvars + 1;
    B128 C[32] = {{0,0}};
    char buf[512];
    int nrows = 0;
    for (int j = 0; j < 31; ++j) {
        if (!fgets(buf, sizeof(buf), f)) return 2;
        if (j == 0) { for (int i = 0; buf[i]=='0'||buf[i]=='1'; ++i) nrows++; }
        if (j < ncol) {
            for (int i = 0; i < nrows; ++i)
                if (buf[i] == '1') {
                    if (i < 64) C[j].lo |= (1ULL << i);
                    else C[j].hi |= (1ULL << (i - 64));
                }
        }
    }
    B128 y = {0, 0};
    if (!fgets(buf, sizeof(buf), f)) return 3;
    for (int i = 0; i < nrows; ++i)
        if (buf[i] == '1') {
            if (i < 64) y.lo |= (1ULL << i);
            else y.hi |= (1ULL << (i - 64));
        }
    fclose(f);
    printf("Loaded nrows=%d nvars=%d\n", nrows, nvars);

    // Check minimum Hamming distance of linear L0 to y via fast-restart SA!
    std::mt19937_64 rng(123456789);
    auto t0 = std::chrono::steady_clock::now();
    uint32_t mask_all = (1U << ncol) - 1U;
    int best_err = 999;
    uint32_t best_L0 = 0;
    int good_hits = 0;
    // Also test direct rank-1 on S1 whenever |E_bad| <= 25!
    auto check_L0 = [&](uint32_t mL0, B128 diff) {
        std::vector<int> bad;
        for (int i = 0; i < nrows; ++i) {
            int bit = (i < 64) ? ((diff.lo >> i) & 1) : ((diff.hi >> (i - 64)) & 1);
            if (bit) bad.push_back(i);
        }
        int nb = bad.size();
        if (nb > ncol) return;
        // Solve X[bad] * w2 = 1 over GF(2)
        uint64_t pw[64]={0}, pm[64]={0};
        std::vector<uint32_t> nulls;
        for (int j = 0; j < ncol; ++j) {
            uint64_t w = 0;
            for (int r = 0; r < nb; ++r) {
                int idx = bad[r];
                int b = (idx < 64) ? ((C[j].lo >> idx) & 1) : ((C[j].hi >> (idx - 64)) & 1);
                if (b) w |= (1ULL << r);
            }
            uint64_t m = 1ULL << j;
            while (w) {
                int p = 63 - __builtin_clzll(w);
                if (!pw[p]) { pw[p]=w; pm[p]=m; break; }
                w ^= pw[p]; m ^= pm[p];
            }
            if (!w) nulls.push_back((uint32_t)m);
        }
        uint64_t z = (1ULL << nb) - 1ULL, sol = 0;
        while (z) {
            int p = 63 - __builtin_clzll(z);
            if (!pw[p]) return;
            z ^= pw[p]; sol ^= pm[p];
        }
        good_hits++;
        // Find w2 in sol ^ span(nulls) minimizing popcount of w2 on all nrows!
        B128 sv = {0,0};
        for (int j = 0; j < ncol; ++j) if ((sol >> j) & 1) sv = bxor(sv, C[j]);
        std::vector<B128> nv(nulls.size());
        for (size_t k = 0; k < nulls.size(); ++k) {
            B128 v = {0,0};
            for (int j = 0; j < ncol; ++j) if ((nulls[k] >> j) & 1) v = bxor(v, C[j]);
            nv[k] = v;
        }
        int d = std::min((int)nulls.size(), 10);
        int best_s1 = 999; uint32_t best_w2 = (uint32_t)sol;
        B128 cur = sv; uint32_t cm = (uint32_t)sol;
        for (int g = 0; g < (1 << d); ++g) {
            int pc = pop128(cur);
            if (pc < best_s1) { best_s1 = pc; best_w2 = cm; }
            if (g + 1 < (1 << d)) {
                int bit = __builtin_ctz(g + 1);
                cur = bxor(cur, nv[bit]);
                cm ^= nulls[bit];
            }
        }
        if (best_s1 <= 65) {
            printf("  >>> STUMP CANDIDATE! |E_bad|=%d, |S1|=%d, L0=%u, w2=%u\n", nb, best_s1, mL0, best_w2);
            fflush(stdout);
        }
    };

    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= limit_sec) break;
        uint32_t m = (uint32_t)(rng() & mask_all);
        B128 v = {0, 0};
        for (int j = 0; j < ncol; ++j) if ((m >> j) & 1) v = bxor(v, C[j]);
        B128 diff = bxor(v, y);
        int cur = pop128(diff);
        for (int st = 0; st < 200; ++st) {
            int bit = rng() % ncol;
            B128 nd = bxor(diff, C[bit]);
            int ne = pop128(nd);
            double T = 1.5 * pow(0.1, (double)st / 200.0);
            if (ne <= cur || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < exp((cur - ne) / T)) {
                cur = ne; diff = nd; m ^= (1U << bit);
                if (cur < best_err) {
                    best_err = cur; best_L0 = m;
                    double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    printf("t=%.2fs BEST |E_bad|=%d L0=%u\n", el2, best_err, best_L0);
                    fflush(stdout);
                }
                if (cur <= ncol) check_L0(m, diff);
            }
        }
    }
    printf("DONE best_err=%d good_hits=%d\n", best_err, good_hits);
    return 0;
}
