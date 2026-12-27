// SPDX-License-Identifier: Apache-2.0
// Ultra-fast C++ search for rank-1 Q1 = L0 ^ (A & B) == 1 on all target==1 rows, minimizing surviving target==0 rows!
// Works for both post (30 vars, 63 ones -> 192 zeros) and pre (25 vars, 63 ones -> 192 zeros).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>

int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r");
    if (!f) return 1;
    int nvars = atoi(argv[2]); // 30 for post, 25 for pre
    double limit_sec = (argc > 3) ? atof(argv[3]) : 8.0;
    int ncol = nvars + 1;
    uint64_t C_full[32][4]; memset(C_full, 0, sizeof(C_full));
    char buf[512];
    for (int j = 0; j < 31; ++j) {
        if (!fgets(buf, sizeof(buf), f)) return 2;
        if (j < ncol) {
            for (int i = 0; i < 255; ++i)
                if (buf[i] == '1') C_full[j][i>>6] |= (1ULL << (i&63));
        }
    }
    if (!fgets(buf, sizeof(buf), f)) return 3;
    fclose(f);

    std::vector<int> ones, zeros;
    for (int i = 0; i < 255; ++i) {
        if (buf[i] == '1') ones.push_back(i);
        else zeros.push_back(i);
    }
    int n1 = (int)ones.size(), n0 = (int)zeros.size();
    uint64_t C1[32];
    for (int j = 0; j < ncol; ++j) {
        uint64_t v = 0;
        for (int ri = 0; ri < n1; ++ri)
            if ((C_full[j][ones[ri]>>6] >> (ones[ri]&63)) & 1ULL) v |= (1ULL << ri);
        C1[j] = v;
    }
    uint64_t t1 = (n1 == 64) ? ~0ULL : ((1ULL << n1) - 1ULL);
    uint64_t Cz[32][4]; memset(Cz, 0, sizeof(Cz));
    for (int j = 0; j < ncol; ++j)
        for (int ri = 0; ri < n0; ++ri) {
            int idx = zeros[ri];
            if ((C_full[j][idx>>6] >> (idx&63)) & 1ULL) Cz[j][ri>>6] |= (1ULL << (ri&63));
        }

    // Precompute base basis for C1[0..ncol-1]
    uint64_t base_w[64] = {0}, base_m[64] = {0};
    for (int j = 0; j < ncol; ++j) {
        uint64_t w = C1[j], m = 1ULL << j;
        while (w) {
            int p = 63 - __builtin_clzll(w);
            if (!base_w[p]) { base_w[p] = w; base_m[p] = m; break; }
            w ^= base_w[p]; m ^= base_m[p];
        }
    }

    std::mt19937_64 rng(20261227ULL + nvars * 99991ULL);
    auto t0 = std::chrono::steady_clock::now();
    uint32_t mask_all = (ncol == 32) ? ~0U : ((1U << ncol) - 1U);
    int best_z = 999;
    long long evals = 0, hits = 0;
    while (true) {
        if ((evals & 8191) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= limit_sec) break;
        }
        uint32_t A = (uint32_t)(rng() & mask_all);
        if (!A) continue;
        evals++;
        uint64_t A1 = 0; uint32_t mm = A;
        while (mm) { int b = __builtin_ctz(mm); A1 ^= C1[b]; mm &= mm-1; }
        uint64_t pw[64], pm[64];
        memcpy(pw, base_w, sizeof(pw)); memcpy(pm, base_m, sizeof(pm));
        // Also collect nullspace vectors (up to 4) so we can try all 2^k null combos!
        uint64_t nulls[8]; int nnull = 0;
        for (int j = 1; j < ncol; ++j) {
            uint64_t w = A1 & C1[j], m = 1ULL << (ncol + j);
            while (w) {
                int p = 63 - __builtin_clzll(w);
                if (!pw[p]) { pw[p] = w; pm[p] = m; break; }
                w ^= pw[p]; m ^= pm[p];
            }
            if (!w && nnull < 6) nulls[nnull++] = m;
        }
        uint64_t z = t1, sol = 0; bool ok = true;
        while (z) {
            int p = 63 - __builtin_clzll(z);
            if (!pw[p]) { ok = false; break; }
            z ^= pw[p]; sol ^= pm[p];
        }
        if (!ok) continue;
        hits++;
        // Evaluate A on zeros once
        uint64_t a0=0,a1=0,a2=0,a3=0;
        mm = A; while (mm) { int b=__builtin_ctz(mm); a0^=Cz[b][0]; a1^=Cz[b][1]; a2^=Cz[b][2]; a3^=Cz[b][3]; mm&=mm-1; }
        int ntry = 1 << (nnull < 4 ? nnull : 4);
        for (int cm = 0; cm < ntry; ++cm) {
            uint64_t s = sol;
            for (int ni = 0; ni < nnull && ni < 4; ++ni) if ((cm >> ni) & 1) s ^= nulls[ni];
            uint32_t l0 = (uint32_t)(s & mask_all), bm = (uint32_t)(s >> ncol);
            if (!bm) continue;
            uint64_t q0=0,q1=0,q2=0,q3=0, b0=0,b1=0,b2=0,b3=0;
            mm = l0; while (mm) { int b=__builtin_ctz(mm); q0^=Cz[b][0]; q1^=Cz[b][1]; q2^=Cz[b][2]; q3^=Cz[b][3]; mm&=mm-1; }
            mm = bm; while (mm) { int b=__builtin_ctz(mm); b0^=Cz[b][0]; b1^=Cz[b][1]; b2^=Cz[b][2]; b3^=Cz[b][3]; mm&=mm-1; }
            q0 ^= (a0 & b0); q1 ^= (a1 & b1); q2 ^= (a2 & b2); q3 ^= (a3 & b3);
            int zc = __builtin_popcountll(q0) + __builtin_popcountll(q1) + __builtin_popcountll(q2) + __builtin_popcountll(q3);
            if (zc < best_z) {
                best_z = zc;
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("t=%.2fs evals=%lld hits=%lld BEST z=%d (rows=%d) Q1=(%u, %u, %u)\n",
                       el, evals, hits, best_z, n1 + best_z, l0, A, bm);
                fflush(stdout);
            }
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE nvars=%d t=%.2fs evals=%lld hits=%lld BEST z=%d (rows=%d)\n", nvars, el, evals, hits, best_z, n1 + best_z);
    return 0;
}
