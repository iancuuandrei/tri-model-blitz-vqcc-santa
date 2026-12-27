// SPDX-License-Identifier: Apache-2.0
// SA / Hill-Climb on A to find rank-1 POST_Q1 (1 on all 63 k>=8 rows) with minimum surviving zeros z <= 48!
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
    int nvars = atoi(argv[2]);
    double limit_sec = (argc > 3) ? atof(argv[3]) : 10.0;
    int ncol = nvars + 1;
    uint64_t C_full[32][4]; memset(C_full, 0, sizeof(C_full));
    char buf[512];
    for (int j = 0; j < 31; ++j) {
        if (!fgets(buf, sizeof(buf), f)) return 2;
        if (j < ncol)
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
    int n1 = ones.size(), n0 = zeros.size();
    uint64_t C1[32];
    for (int j = 0; j < ncol; ++j) {
        uint64_t v = 0;
        for (int ri = 0; ri < n1; ++ri)
            if ((C_full[j][ones[ri]>>6] >> (ones[ri]&63)) & 1ULL) v |= (1ULL << ri);
        C1[j] = v;
    }
    uint64_t Cz[32][4]; memset(Cz, 0, sizeof(Cz));
    for (int j = 0; j < ncol; ++j)
        for (int ri = 0; ri < n0; ++ri) {
            int idx = zeros[ri];
            if ((C_full[j][idx>>6] >> (idx&63)) & 1ULL) Cz[j][ri>>6] |= (1ULL << (ri&63));
        }

    uint64_t base_w[64] = {0}, base_m[64] = {0};
    for (int j = 0; j < ncol; ++j) {
        uint64_t w = C1[j], m = 1ULL << j;
        while (w) {
            int p = 63 - __builtin_clzll(w);
            if (!base_w[p]) { base_w[p] = w; base_m[p] = m; break; }
            w ^= base_w[p]; m ^= base_m[p];
        }
    }
    uint32_t mask_all = (ncol == 32) ? ~0U : ((1U << ncol) - 1U);

    // Evaluate an A mask: find minimum z over all nontrivial nullspace vectors of [C1, A1 & C1]
    // Wait: L0 ^ (A & B) == 1 on ones  <==>  (1 ^ L0) ^ (A & B) == 0 on ones!
    // Every null vector (l_hat, B) of [C1, A1 & C1] gives L0 = 1 ^ l_hat, so Q1 = 1 ^ (l_hat ^ (A & B))!
    // We want MINIMUM popcount of Q1 on zeros = MAXIMUM popcount of (l_hat ^ (A & B)) on zeros!
    auto eval_A = [&](uint32_t A, uint32_t& out_l0, uint32_t& out_bm) -> int {
        uint64_t A1 = 0; uint32_t mm = A;
        while (mm) { int b = __builtin_ctz(mm); A1 ^= C1[b]; mm &= mm-1; }
        uint64_t pw[64], pm[64];
        memcpy(pw, base_w, sizeof(pw)); memcpy(pm, base_m, sizeof(pm));
        uint64_t nulls[16]; int nnull = 0;
        for (int j = 1; j < ncol; ++j) {
            uint64_t w = A1 & C1[j], m = 1ULL << (ncol + j);
            while (w) {
                int p = 63 - __builtin_clzll(w);
                if (!pw[p]) { pw[p] = w; pm[p] = m; break; }
                w ^= pw[p]; m ^= pm[p];
            }
            if (!w && nnull < 10) {
                // Skip trivial B == A (where (A ^ A&A) == 0 everywhere!)
                uint32_t bm = (uint32_t)(m >> ncol);
                if (bm != (A & ~1U)) nulls[nnull++] = m;
            }
        }
        if (nnull == 0) return 192;
        // Precompute zero-vectors for each null vector!
        uint64_t a0=0,a1=0,a2=0;
        mm = A; while (mm) { int b=__builtin_ctz(mm); a0^=Cz[b][0]; a1^=Cz[b][1]; a2^=Cz[b][2]; mm&=mm-1; }
        uint64_t nv[10][3];
        for (int k = 0; k < nnull; ++k) {
            uint32_t lh = (uint32_t)(nulls[k] & mask_all), bm = (uint32_t)(nulls[k] >> ncol);
            uint64_t q0=0,q1=0,q2=0, b0=0,b1=0,b2=0;
            mm = lh; while (mm) { int b=__builtin_ctz(mm); q0^=Cz[b][0]; q1^=Cz[b][1]; q2^=Cz[b][2]; mm&=mm-1; }
            mm = bm; while (mm) { int b=__builtin_ctz(mm); b0^=Cz[b][0]; b1^=Cz[b][1]; b2^=Cz[b][2]; mm&=mm-1; }
            nv[k][0] = q0 ^ (a0 & b0); nv[k][1] = q1 ^ (a1 & b1); nv[k][2] = q2 ^ (a2 & b2);
        }
        int best = 192; uint64_t best_m = 0;
        int lim = 1 << nnull;
        uint64_t cur0=0, cur1=0, cur2=0, cm=0;
        for (int g = 1; g < lim; ++g) {
            int bit = __builtin_ctz(g);
            cur0 ^= nv[bit][0]; cur1 ^= nv[bit][1]; cur2 ^= nv[bit][2];
            cm ^= nulls[bit];
            int killed = __builtin_popcountll(cur0) + __builtin_popcountll(cur1) + __builtin_popcountll(cur2);
            int surv = n0 - killed;
            if (surv < best) { best = surv; best_m = cm; }
        }
        out_l0 = (uint32_t)(best_m & mask_all) ^ 1U;
        out_bm = (uint32_t)(best_m >> ncol);
        return best;
    };

    // Wait: A1 & C1 has nontrivial nullspace IFF A1 has weight <= n1 - something OR linear relation!
    // In fact, on 63 rows with 31+30=61 cols, almost EVERY A with weight(A1) <= 30 has a HUGE nullspace!
    // WHOA!! READ THAT AGAIN!!
    // If A1 is 1 on ONLY w <= 30 of the 63 ones, then A1 & C1 lives in a w-dim subspace, so 30 cols on w rows
    // has a (30 - w)-DIMENSIONAL NULLSPACE!!
    // Let's bias SA to ALSO search low-weight A1 on the 63 ones!!
    std::mt19937_64 rng(2026122799ULL);
    auto t0 = std::chrono::steady_clock::now();
    int global_best = 192;
    long long evals = 0;
    // Start with SA minimizing (surviving zeros) with weight(A1) bias when surv==192!
    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= limit_sec) break;
        uint32_t A = (uint32_t)(rng() & mask_all);
        if (!A) A = 1;
        uint32_t l0=0, bm=0;
        int cur = eval_A(A, l0, bm);
        evals++;
        auto wtA = [&](uint32_t m) -> int {
            uint64_t v = 0; while (m) { int b = __builtin_ctz(m); v ^= C1[b]; m &= m-1; }
            return __builtin_popcountll(v);
        };
        int cur_w = wtA(A);
        if (cur < global_best) {
            global_best = cur;
            printf("t=%.2fs evals=%lld BEST z=%d (rows=%d, wtA=%d) Q1=(%u, %u, %u)\n",
                   el, evals, cur, n1+cur, cur_w, l0, A, bm);
            fflush(stdout);
        }
        // Hill-climb A for 120 steps minimizing (cur < 192 ? cur : 100 + min(wtA, 63-wtA))!
        int cur_sc = (cur < 192) ? cur : (100 + std::min(cur_w, n1 - cur_w));
        for (int step = 0; step < 120; ++step) {
            int bit = rng() % ncol;
            uint32_t nA = A ^ (1U << bit);
            if (!nA) continue;
            uint32_t nl0=0, nbm=0;
            int nv = eval_A(nA, nl0, nbm);
            evals++;
            int nw = wtA(nA);
            int nsc = (nv < 192) ? nv : (100 + std::min(nw, n1 - nw));
            if (nv < global_best) {
                global_best = nv;
                double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("t=%.2fs evals=%lld BEST z=%d (rows=%d, wtA=%d) Q1=(%u, %u, %u)\n",
                       el2, evals, nv, n1+nv, nw, nl0, nA, nbm);
                fflush(stdout);
            }
            double T = 3.0 * pow(0.15, (double)step / 120.0);
            if (nsc <= cur_sc || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < exp((cur_sc - nsc) / T)) {
                A = nA; cur = nv; cur_w = nw; cur_sc = nsc;
            }
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE t=%.2fs evals=%lld BEST z=%d (rows=%d)\n", el, evals, global_best, n1 + global_best);
    return 0;
}
