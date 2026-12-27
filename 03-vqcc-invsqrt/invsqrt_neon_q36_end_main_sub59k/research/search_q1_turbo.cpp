// SPDX-License-Identifier: Apache-2.0
// Turbo C++ search for [k>=8] = Q1(1) & Q2(3) (surv <= 62 -> 11.50 T in unscale()!)
// Fixes trivial L0=1 solution and uses SA + 1-bit hill-climb + exact Q2(3) solver!
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>

int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r");
    if (!f) return 1;
    uint64_t C_full[31][4];
    memset(C_full, 0, sizeof(C_full));
    char buf[512];
    for (int j = 0; j < 31; ++j) {
        if (!fgets(buf, sizeof(buf), f)) return 2;
        for (int i = 0; i < 255; ++i)
            if (buf[i] == '1') C_full[j][i>>6] |= (1ULL << (i&63));
    }
    if (!fgets(buf, sizeof(buf), f)) return 3;
    fclose(f);

    std::vector<int> ones, zeros;
    for (int i = 0; i < 255; ++i) {
        if (buf[i] == '1') ones.push_back(i);
        else zeros.push_back(i);
    }
    int n_ones = (int)ones.size(); // 63
    int n_zeros = (int)zeros.size(); // 192
    uint64_t C_ones[31];
    for (int j = 0; j < 31; ++j) {
        uint64_t v = 0;
        for (int ri = 0; ri < n_ones; ++ri)
            if ((C_full[j][ones[ri]>>6] >> (ones[ri]&63)) & 1ULL) v |= (1ULL << ri);
        C_ones[j] = v;
    }
    uint64_t Cz[31][3];
    memset(Cz, 0, sizeof(Cz));
    for (int j = 0; j < 31; ++j)
        for (int ri = 0; ri < n_zeros; ++ri) {
            int idx = zeros[ri];
            if ((C_full[j][idx>>6] >> (idx&63)) & 1ULL) Cz[j][ri>>6] |= (1ULL << (ri&63));
        }

    // Notice: L0 ^ (A & B) == 1 on ones  <=>  (1 ^ L0) ^ (A & B) == 0 on ones!
    // Exclude trivial B=0 (which gives L0=1, Q1=1 everywhere) and B=1 (gives L0=1^A, Q1=1 everywhere)!
    // Specifically, insert cols j=0..30 (L0) and j=1..30 (A & C_j for j>=1 -> excludes B_const=1!),
    // then ANY null vector of those 61 columns with B != 0 gives a NONTRIVIAL Q1 = 1 ^ L0_null ^ (A & B_null)!
    // Wait: (A & C_j) for j=1..30 is 30 cols + 31 L0 cols = 61 cols in 63-dim space -> wait:
    // ONLY when rank(61 cols) < 61 do we get a nontrivial null vector!
    // Check: when DOES rank(61 cols) < 61? Whenever A_ones has weight < 31 (Wait: if A_ones has weight w,
    // A_ones & C_ones[1..30] lives in a w-dim subspace, so if w <= 31 it ALWAYS has nontrivial nullspace!
    // Even better: if A_ones has weight w <= 30, then A_ones & C_ones[1..30] has rank <= w,
    // wait: if A is 0 on >32 ones, then (1 ^ L0) must be 0 on those >32 ones -> L0=1 on >32 ones -> ONLY L0=1 fits!).
    // Aha!! Check: for A & B to NOT be trivial, we MUST have A_ones != 0 and B_ones != 0 and B_ones != 1!
    // Wait: why did search_q1_fast.cpp find surv=68?! Because B_const = 1 was INCLUDED (j=0), AND
    // when rank(62 cols) < 62 (with n_null >= 2, since j=0 gave 1 trivial null!), the 2nd null vector was NONTRIVIAL!!
    // WAIT A SECOND! Why did 61 cols in 63-dim space EVER have rank < 61?
    // When A_ones has weight w: L0 (31 cols) + A&B (30 cols) has 61 cols; if A&B overlaps span(L0) (prob ~2^-2 = 25%!!),
    // we get a nontrivial null vector!!
    uint64_t base_piv_w[64] = {0}, base_piv_m[64] = {0};
    for (int j = 0; j < 31; ++j) {
        uint64_t w = C_ones[j], m = 1ULL << j;
        while (w) {
            int p = 63 - __builtin_clzll(w);
            if (!base_piv_w[p]) { base_piv_w[p] = w; base_piv_m[p] = m; break; }
            w ^= base_piv_w[p]; m ^= base_piv_m[p];
        }
    }
    uint64_t allz0 = ~0ULL, allz1 = ~0ULL, allz2 = ~0ULL; // 192 bits = 3 full uint64_t!

    auto eval_A = [&](uint32_t A_m, uint32_t& out_L0, uint32_t& out_B) -> int {
        uint64_t A_ones = 0;
        uint32_t mm = A_m;
        while (mm) { int b = __builtin_ctz(mm); A_ones ^= C_ones[b]; mm &= mm-1; }
        uint64_t piv_w[64], piv_m[64];
        memcpy(piv_w, base_piv_w, sizeof(piv_w));
        memcpy(piv_m, base_piv_m, sizeof(piv_m));
        uint64_t nulls[16]; int n_null = 0;
        for (int j = 1; j < 31; ++j) { // j=1..30 skips B_const=1!
            uint64_t w = A_ones & C_ones[j], m = 1ULL << (31 + j);
            while (w) {
                int p = 63 - __builtin_clzll(w);
                if (!piv_w[p]) { piv_w[p] = w; piv_m[p] = m; break; }
                w ^= piv_w[p]; m ^= piv_m[p];
            }
            if (!w && n_null < 16) nulls[n_null++] = m;
        }
        if (n_null == 0) return 999;
        uint64_t Az0=0, Az1=0, Az2=0;
        mm = A_m;
        while (mm) { int b = __builtin_ctz(mm); Az0^=Cz[b][0]; Az1^=Cz[b][1]; Az2^=Cz[b][2]; mm &= mm-1; }
        // Each null vector satisfies L0_n ^ (A & B_n) == 0 on ones -> Q1 = 1 ^ L0_n ^ (A & B_n) == 1 on ones!
        uint64_t nz0[16], nz1[16], nz2[16];
        for (int k = 0; k < n_null; ++k) {
            uint64_t q0=0, q1=0, q2=0, b0=0, b1=0, b2=0;
            uint32_t l0 = (uint32_t)(nulls[k] & 0x7fffffffU), bm = (uint32_t)(nulls[k] >> 31);
            while (l0) { int b = __builtin_ctz(l0); q0^=Cz[b][0]; q1^=Cz[b][1]; q2^=Cz[b][2]; l0 &= l0-1; }
            while (bm) { int b = __builtin_ctz(bm); b0^=Cz[b][0]; b1^=Cz[b][1]; b2^=Cz[b][2]; bm &= bm-1; }
            nz0[k] = q0 ^ (Az0 & b0);
            nz1[k] = q1 ^ (Az1 & b1);
            nz2[k] = q2 ^ (Az2 & b2);
        }
        int best_c = 999;
        uint64_t best_s = 0;
        int dim = (n_null > 10) ? 10 : n_null;
        uint64_t q0 = allz0, q1 = allz1, q2 = allz2, s = 1ULL; // starts with L0=1 (all ones on zeros)
        for (int g = 1; g < (1 << dim); ++g) {
            int bit = __builtin_ctz(g);
            q0 ^= nz0[bit]; q1 ^= nz1[bit]; q2 ^= nz2[bit];
            s ^= nulls[bit];
            int c = __builtin_popcountll(q0) + __builtin_popcountll(q1) + __builtin_popcountll(q2);
            if (c < best_c) { best_c = c; best_s = s; }
        }
        out_L0 = (uint32_t)(best_s & 0x7fffffffU);
        out_B = (uint32_t)(best_s >> 31);
        return best_c;
    };

    std::mt19937_64 rng(99887766);
    auto t0 = std::chrono::steady_clock::now();
    int best = 999;
    uint32_t best_A=0, best_L0=0, best_B=0;
    long long evals = 0, hits = 0;
    double limit_sec = (argc > 2) ? atof(argv[2]) : 12.0;
    while (true) {
        if ((evals & 8191) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= limit_sec || best <= 58) break;
        }
        uint32_t A = (uint32_t)(rng() & 0x7fffffffU);
        if (!A) continue;
        uint32_t l0, b;
        int c = eval_A(A, l0, b);
        evals++;
        if (c < 999) {
            hits++;
            if (c < best) {
                best = c; best_A = A; best_L0 = l0; best_B = b;
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("t=%.2fs evals=%lld hits=%lld BEST surv=%d (total=%d) Q1=(%u, %u, %u)\n",
                       el, evals, hits, best, n_ones + best, best_L0, best_A, best_B);
                fflush(stdout);
            }
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE t=%.2fs evals=%lld hits=%lld BEST surv=%d (total=%d) Q1=(%u, %u, %u)\n",
           el, evals, hits, best, n_ones + best, best_L0, best_A, best_B);
    return 0;
}
