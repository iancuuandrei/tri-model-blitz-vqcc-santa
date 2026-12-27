// SPDX-License-Identifier: Apache-2.0
// Fast C++ search for [k>=8] = Q1(1) & Q2(3) (11.50 T, -1.50 T in unscale!)
// Searches random + SA over A in GF(2)^31 solving L0 ^ (A & B) == 1 on 63 ones,
// minimizing surviving zeros out of 192 (target <= 60 -> Q2(3) solves in 1 trial!).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <array>
#include <random>
#include <chrono>

struct Bits256 {
    uint64_t w[4];
    inline void zero() { w[0]=w[1]=w[2]=w[3]=0; }
    inline void set(int i) { w[i>>6] |= (1ULL << (i&63)); }
    inline int popcnt() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1])
             + __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
    }
};
inline Bits256 operator^(const Bits256& a, const Bits256& b) {
    return {{a.w[0]^b.w[0], a.w[1]^b.w[1], a.w[2]^b.w[2], a.w[3]^b.w[3]}};
}
inline Bits256 operator&(const Bits256& a, const Bits256& b) {
    return {{a.w[0]&b.w[0], a.w[1]&b.w[1], a.w[2]&b.w[2], a.w[3]&b.w[3]}};
}

int main(int argc, char** argv) {
    // Read post_k8.txt: 31 lines of 255 '0'/'1' chars, then 1 line of ones mask (63 ones, 192 zeros)
    FILE* f = fopen(argv[1], "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    Bits256 C_full[31];
    char buf[512];
    for (int j = 0; j < 31; ++j) {
        if (!fgets(buf, sizeof(buf), f)) return 2;
        C_full[j].zero();
        for (int i = 0; i < 255; ++i) if (buf[i] == '1') C_full[j].set(i);
    }
    if (!fgets(buf, sizeof(buf), f)) return 3;
    fclose(f);

    std::vector<int> ones, zeros;
    Bits256 ones_m, zeros_m; ones_m.zero(); zeros_m.zero();
    for (int i = 0; i < 255; ++i) {
        if (buf[i] == '1') { ones.push_back(i); ones_m.set(i); }
        else { zeros.push_back(i); zeros_m.set(i); }
    }
    int n_ones = (int)ones.size(); // 63
    uint64_t C_ones[31];
    for (int j = 0; j < 31; ++j) {
        uint64_t v = 0;
        for (int ri = 0; ri < n_ones; ++ri)
            if ((C_full[j].w[ones[ri]>>6] >> (ones[ri]&63)) & 1ULL) v |= (1ULL << ri);
        C_ones[j] = v;
    }
    uint64_t t_ones = (n_ones == 64) ? ~0ULL : ((1ULL << n_ones) - 1ULL);

    // Pre-reduce base 31 cols (L0) on ones!
    uint64_t base_piv_w[64] = {0}, base_piv_m[64] = {0};
    for (int j = 0; j < 31; ++j) {
        uint64_t w = C_ones[j], m = 1ULL << j;
        while (w) {
            int p = 63 - __builtin_clzll(w);
            if (!base_piv_w[p]) { base_piv_w[p] = w; base_piv_m[p] = m; break; }
            w ^= base_piv_w[p]; m ^= base_piv_m[p];
        }
    }

    // Also precompute 192-bit zero projections as 3x uint64_t!
    uint64_t Cz[31][3];
    for (int j = 0; j < 31; ++j) {
        Cz[j][0]=Cz[j][1]=Cz[j][2]=0;
        for (int ri = 0; ri < (int)zeros.size(); ++ri) {
            int idx = zeros[ri];
            if ((C_full[j].w[idx>>6] >> (idx&63)) & 1ULL) Cz[j][ri>>6] |= (1ULL << (ri&63));
        }
    }

    auto eval_A = [&](uint32_t A_m, uint32_t& out_L0, uint32_t& out_B) -> int {
        uint64_t A_ones = 0;
        uint32_t mm = A_m;
        while (mm) {
            int b = __builtin_ctz(mm);
            A_ones ^= C_ones[b];
            mm &= mm - 1;
        }
        uint64_t piv_w[64], piv_m[64];
        memcpy(piv_w, base_piv_w, sizeof(piv_w));
        memcpy(piv_m, base_piv_m, sizeof(piv_m));
        uint64_t nulls[8]; int n_null = 0;
        for (int j = 0; j < 31; ++j) {
            uint64_t w = A_ones & C_ones[j], m = 1ULL << (31 + j);
            while (w) {
                int p = 63 - __builtin_clzll(w);
                if (!piv_w[p]) { piv_w[p] = w; piv_m[p] = m; break; }
                w ^= piv_w[p]; m ^= piv_m[p];
            }
            if (!w && n_null < 8) nulls[n_null++] = m;
        }
        uint64_t z = t_ones, sol = 0;
        while (z) {
            int p = 63 - __builtin_clzll(z);
            if (!piv_w[p]) return 999;
            z ^= piv_w[p]; sol ^= piv_m[p];
        }
        uint64_t Az0=0, Az1=0, Az2=0;
        mm = A_m;
        while (mm) { int b = __builtin_ctz(mm); Az0^=Cz[b][0]; Az1^=Cz[b][1]; Az2^=Cz[b][2]; mm &= mm-1; }
        auto eval_z = [&](uint64_t s) -> int {
            uint64_t q0=0, q1=0, q2=0, b0=0, b1=0, b2=0;
            uint32_t l0 = (uint32_t)(s & 0x7fffffffU), bm = (uint32_t)(s >> 31);
            while (l0) { int b = __builtin_ctz(l0); q0^=Cz[b][0]; q1^=Cz[b][1]; q2^=Cz[b][2]; l0 &= l0-1; }
            while (bm) { int b = __builtin_ctz(bm); b0^=Cz[b][0]; b1^=Cz[b][1]; b2^=Cz[b][2]; bm &= bm-1; }
            q0 ^= (Az0 & b0); q1 ^= (Az1 & b1); q2 ^= (Az2 & b2);
            return __builtin_popcountll(q0) + __builtin_popcountll(q1) + __builtin_popcountll(q2);
        };
        int best_c = eval_z(sol);
        uint64_t best_s = sol;
        int lim = 1 << (n_null > 5 ? 5 : n_null);
        for (int mask = 1; mask < lim; ++mask) {
            uint64_t s2 = sol;
            for (int k = 0; k < n_null && k < 5; ++k) if ((mask >> k) & 1) s2 ^= nulls[k];
            int c = eval_z(s2);
            if (c < best_c) { best_c = c; best_s = s2; }
        }
        out_L0 = (uint32_t)(best_s & 0x7fffffffU);
        out_B = (uint32_t)(best_s >> 31);
        return best_c;
    };

    std::mt19937_64 rng(20261226);
    auto t0 = std::chrono::steady_clock::now();
    int best = 999;
    uint32_t best_A=0, best_L0=0, best_B=0;
    long long evals = 0, sols = 0;
    double limit_sec = (argc > 2) ? atof(argv[2]) : 10.0;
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
            sols++;
            if (c < best) {
                best = c; best_A = A; best_L0 = l0; best_B = b;
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("t=%.2fs evals=%lld sols=%lld BEST surv=%d (total=%d) Q1=(%u, %u, %u)\n",
                       el, evals, sols, best, n_ones + best, best_L0, best_A, best_B);
                fflush(stdout);
            }
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE t=%.2fs evals=%lld sols=%lld BEST surv=%d (total=%d) Q1=(%u, %u, %u)\n",
           el, evals, sols, best, n_ones + best, best_L0, best_A, best_B);
    return 0;
}
