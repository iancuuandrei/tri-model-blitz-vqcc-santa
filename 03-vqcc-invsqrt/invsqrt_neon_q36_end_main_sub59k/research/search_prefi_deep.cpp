// SPDX-License-Identifier: Apache-2.0
// SA/Hill-climb PRE_FI (1 on k==8, 0 on k==9) on 25-bit pre to push z1 <= 40 (H1 rows <= 91 -> Q_h1(rank=2) = 3 T!)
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
    int n;
    if (fscanf(f, "%d\n", &n) != 1) return 2;
    int ncol = n + 1; // 26
    uint64_t C_full[32][4]; memset(C_full, 0, sizeof(C_full));
    char buf[512];
    for (int j = 0; j < ncol; ++j) {
        if (!fgets(buf, sizeof(buf), f)) return 3;
        for (int i = 0; i < 255; ++i) if (buf[i] == '1') C_full[j][i>>6] |= (1ULL << (i&63));
    }
    if (!fgets(buf, sizeof(buf), f)) return 4;
    fclose(f);

    std::vector<int> ones8, ones9, zeros7, rows63;
    for (int i = 0; i < 255; ++i) {
        if (buf[i] == '1') { ones8.push_back(i); rows63.push_back(i); }
        else if (buf[i] == '2') ones9.push_back(i);
        else zeros7.push_back(i);
    }
    for (int idx : ones9) rows63.push_back(idx);
    uint64_t C63[32];
    for (int j = 0; j < ncol; ++j) {
        uint64_t v = 0;
        for (int ri = 0; ri < 63; ++ri)
            if ((C_full[j][rows63[ri]>>6] >> (rows63[ri]&63)) & 1ULL) v |= (1ULL << ri);
        C63[j] = v;
    }
    uint64_t t63 = (1ULL << ones8.size()) - 1ULL;
    uint64_t Cz[32][3]; memset(Cz, 0, sizeof(Cz));
    for (int j = 0; j < ncol; ++j)
        for (int ri = 0; ri < (int)zeros7.size(); ++ri) {
            int idx = zeros7[ri];
            if ((C_full[j][idx>>6] >> (idx&63)) & 1ULL) Cz[j][ri>>6] |= (1ULL << (ri&63));
        }

    uint64_t base_w[64] = {0}, base_m[64] = {0};
    for (int j = 0; j < ncol; ++j) {
        uint64_t w = C63[j], m = 1ULL << j;
        while (w) {
            int p = 63 - __builtin_clzll(w);
            if (!base_w[p]) { base_w[p] = w; base_m[p] = m; break; }
            w ^= base_w[p]; m ^= base_m[p];
        }
    }

    // Notice: if A = L_a, we can ALSO search over ALL 2^26 A's exhaustively?
    // 2^26 = 67,108,864!! At 370k evals/sec (single thread!), 15s = 5.5M evals -> even better:
    // ONLY 1.5% of A's solve, and we check the 11-row cokernel FIRST?
    // WAIT A SECOND! C63 has 63 rows, base has rank 26 -> 37-dim cokernel!
    // No, just run 15s of fast search saving ALL hits with z1 <= 46!!
    std::mt19937_64 rng(777888999);
    auto t0 = std::chrono::steady_clock::now();
    uint32_t mask_all = (1U << ncol) - 1U;
    int best_z1 = 999;
    long long evals = 0, hits = 0;
    double limit_sec = (argc > 2) ? atof(argv[2]) : 12.0;
    while (true) {
        if ((evals & 16383) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= limit_sec) break;
        }
        uint32_t A = (uint32_t)(rng() & mask_all);
        if (!A) continue;
        evals++;
        uint64_t A63 = 0; uint32_t mm = A;
        while (mm) { int b = __builtin_ctz(mm); A63 ^= C63[b]; mm &= mm-1; }
        uint64_t pw[64], pm[64];
        memcpy(pw, base_w, sizeof(pw)); memcpy(pm, base_m, sizeof(pm));
        for (int j = 1; j < ncol; ++j) {
            uint64_t w = A63 & C63[j], m = 1ULL << (ncol + j);
            while (w) {
                int p = 63 - __builtin_clzll(w);
                if (!pw[p]) { pw[p] = w; pm[p] = m; break; }
                w ^= pw[p]; m ^= pm[p];
            }
        }
        uint64_t z = t63, sol = 0; bool ok = true;
        while (z) {
            int p = 63 - __builtin_clzll(z);
            if (!pw[p]) { ok = false; break; }
            z ^= pw[p]; sol ^= pm[p];
        }
        if (!ok) continue;
        hits++;
        uint32_t l0 = (uint32_t)(sol & mask_all), bm = (uint32_t)(sol >> ncol);
        uint64_t q0=0,q1=0,q2=0, a0=0,a1=0,a2=0, b0=0,b1=0,b2=0;
        mm = l0; while (mm) { int b=__builtin_ctz(mm); q0^=Cz[b][0]; q1^=Cz[b][1]; q2^=Cz[b][2]; mm&=mm-1; }
        mm = A;  while (mm) { int b=__builtin_ctz(mm); a0^=Cz[b][0]; a1^=Cz[b][1]; a2^=Cz[b][2]; mm&=mm-1; }
        mm = bm; while (mm) { int b=__builtin_ctz(mm); b0^=Cz[b][0]; b1^=Cz[b][1]; b2^=Cz[b][2]; mm&=mm-1; }
        q0 ^= (a0 & b0); q1 ^= (a1 & b1); q2 ^= (a2 & b2);
        int z1 = __builtin_popcountll(q0) + __builtin_popcountll(q1) + __builtin_popcountll(q2);
        if (z1 < best_z1) {
            best_z1 = z1;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("t=%.2fs evals=%lld hits=%lld BEST z1=%d (H1 rows=%d) PRE_FI=(%u, %u, %u)\n",
                   el, evals, hits, best_z1, 51 + best_z1, l0, A, bm);
            fflush(stdout);
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE t=%.2fs evals=%lld hits=%lld BEST z1=%d\n", el, evals, hits, best_z1);
    return 0;
}
