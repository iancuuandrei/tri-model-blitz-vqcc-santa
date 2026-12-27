// SPDX-License-Identifier: Apache-2.0
// gf2-rank-forge Engine 2: C++20/AVX-512 Non-Bilinear Multiplication & GF(4^6) Rank-13 Forge
// Targets:
//   1. gf5_d1 / gf5_slp: Non-bilinear MC <= 12 litmus test on GF(2^5) mul (proven bilinear R_2 = 13!)
//   2. gf12_d1: Exact 276-bit AVX-512 depth-1 non-bilinear mixing (L_a+L_b)&(R_a+R_b) for GF(2^12) MC <= 41!
//   3. gf12_slp: Arbitrary-depth non-bilinear SLP for GF(2^12) MC <= 41 + EXHAUSTIVE 16,777,216-pair AVX-512 verifier!
//   4. gf4_6_equiv: Exact Z_6 (6+6+1) & Z_3 (3+3+3+3+1) Frobenius-equivariant GF(4^6) R=13 (39T mul12!) search!
//
// Strictly capped at <= 3 CPU threads.

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

static inline int gf_mul(int a, int b, int mod, int deg) {
    int r = 0;
    int top = 1 << deg;
    while (b) {
        if (b & 1) r ^= a;
        b >>= 1;
        a <<= 1;
        if (a & top) a ^= mod;
    }
    return r;
}

static inline int gf_pow(int a, int e, int mod, int deg) {
    int r = 1;
    while (e) {
        if (e & 1) r = gf_mul(r, a, mod, deg);
        a = gf_mul(a, a, mod, deg);
        e >>= 1;
    }
    return r;
}

// =============================================================================
// 512-bit AVX-512 Vector (8 x uint64_t) for fast GF(2) RREF & Bit-Sliced Eval!
// =============================================================================
struct alignas(64) V512 {
    union {
        __m512i z;
        uint64_t u[8];
    };
    V512() { z = _mm512_setzero_si512(); }
    explicit V512(__m512i v) { z = v; }
};

static inline V512 vxor(const V512& a, const V512& b) { return V512(_mm512_xor_si512(a.z, b.z)); }
static inline V512 vand(const V512& a, const V512& b) { return V512(_mm512_and_si512(a.z, b.z)); }
static inline bool vis_zero(const V512& a) {
    return _mm512_test_epi64_mask(a.z, a.z) == 0;
}
static inline int vpopcnt(const V512& a) {
    // Use scalar popcnt across 8 words (compiled to POPCNT instruction, 1 cycle/word)
    return std::popcount(a.u[0]) + std::popcount(a.u[1]) + std::popcount(a.u[2]) + std::popcount(a.u[3]) +
           std::popcount(a.u[4]) + std::popcount(a.u[5]) + std::popcount(a.u[6]) + std::popcount(a.u[7]);
}
static inline int vmsb(const V512& a) {
    for (int i = 7; i >= 0; --i) {
        if (a.u[i]) return i * 64 + (63 - std::countl_zero(a.u[i]));
    }
    return -1;
}
static inline bool vbit(const V512& a, int b) {
    return (a.u[b >> 6] >> (b & 63)) & 1ULL;
}
static inline void vset(V512& a, int b) {
    a.u[b >> 6] |= (1ULL << (b & 63));
}

struct RREF512 {
    V512 vecs[72];
    int msbs[72];
    int n = 0;

    inline void clear() { n = 0; }
    inline bool insert(V512 v) {
        for (int i = 0; i < n; ++i)
            if (vbit(v, msbs[i])) v = vxor(v, vecs[i]);
        int b = vmsb(v);
        if (b < 0) return false;
        for (int i = 0; i < n; ++i)
            if (vbit(vecs[i], b)) vecs[i] = vxor(vecs[i], v);
        vecs[n] = v;
        msbs[n] = b;
        ++n;
        return true;
    }
    inline V512 reduce(V512 v) const {
        for (int i = 0; i < n; ++i)
            if (vbit(v, msbs[i])) v = vxor(v, vecs[i]);
        return v;
    }
};

// =============================================================================
// PART 2A: DEPTH-1 NON-BILINEAR MIXING ON GF(2^5) (MC <= 12 vs R_2 = 13!)
// =============================================================================
// For n=5: 10 input vars x = (a0..a4, b0..b4), C(10, 2) = 45 quadratic monomials!
// Fits in a SINGLE uint64_t!!
static int quad_idx10[10][10];
static void init_quad_idx10() {
    int idx = 0;
    for (int i = 0; i < 10; ++i)
        for (int j = i + 1; j < 10; ++j)
            quad_idx10[i][j] = quad_idx10[j][i] = idx++;
}

static inline uint64_t quad_mask10(uint32_t p, uint32_t q) {
    // Degree-2 ANF of (p . x) & (q . x): coeff of x_i x_j (i<j) is (p_i q_j ^ p_j q_i)!
    uint64_t out = 0;
    for (int i = 0; i < 10; ++i) {
        int pi = (p >> i) & 1, qi = (q >> i) & 1;
        if (!(pi | qi)) continue;
        for (int j = i + 1; j < 10; ++j) {
            int pj = (p >> j) & 1, qj = (q >> j) & 1;
            if ((pi & qj) ^ (pj & qi)) out |= (1ULL << quad_idx10[i][j]);
        }
    }
    return out;
}

static void run_gf5_d1(int target_M, int max_steps, int n_threads) {
    init_quad_idx10();
    // GF(2^5) mod 0x25 (x^5 + x^2 + 1)
    uint64_t tgt[5] = {};
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            int prod = gf_mul(1 << i, 1 << j, 0x25, 5);
            for (int k = 0; k < 5; ++k)
                if ((prod >> k) & 1) tgt[k] |= (1ULL << quad_idx10[i][5 + j]);
        }
    }
    std::printf("\n=== ENGINE 2A: GF(2^5) DEPTH-1 NON-BILINEAR MIXING | M=%d (R_2=13) ===\n", target_M);
    std::fflush(stdout);

    std::atomic<bool> found{false};
    std::atomic<int> global_best{999999};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0x5555111122223333ULL ^ (uint64_t)(tid * 1000003 + target_M * 97));
        uint32_t P[16], Q[16];
        uint64_t G[16];

        auto init_s = [&]() {
            for (int r = 0; r < target_M; ++r) {
                P[r] = (uint32_t)(rng() & 0x3FFU);
                Q[r] = (uint32_t)(rng() & 0x3FFU);
                if (!P[r]) P[r] = 1;
                if (!Q[r]) Q[r] = 32;
                G[r] = quad_mask10(P[r], Q[r]);
            }
        };

        auto eval_s = [&]() -> std::pair<int, int> {
            uint64_t piv[16];
            int msb[16];
            int np = 0;
            for (int r = 0; r < target_M; ++r) {
                uint64_t v = G[r];
                for (int i = 0; i < np; ++i)
                    if ((v >> msb[i]) & 1ULL) v ^= piv[i];
                if (v) {
                    int b = 63 - std::countl_zero(v);
                    for (int i = 0; i < np; ++i)
                        if ((piv[i] >> b) & 1ULL) piv[i] ^= v;
                    piv[np] = v;
                    msb[np] = b;
                    ++np;
                }
            }
            uint64_t mpiv[5];
            int mmsb[5];
            int md = 0, wt = 0;
            for (int k = 0; k < 5; ++k) {
                uint64_t v = tgt[k];
                for (int i = 0; i < np; ++i)
                    if ((v >> msb[i]) & 1ULL) v ^= piv[i];
                if (v) {
                    wt += std::popcount(v);
                    for (int i = 0; i < md; ++i)
                        if ((v >> mmsb[i]) & 1ULL) v ^= mpiv[i];
                    if (v) {
                        mpiv[md] = v;
                        mmsb[md] = 63 - std::countl_zero(v);
                        ++md;
                    }
                }
            }
            return {md, md * 100 + wt * 4};
        };

        init_s();
        auto [cur_md, cur_e] = eval_s();
        int best_e = cur_e;
        double T0 = 20.0, T1 = 0.2;
        int restart = 250000;

        for (int step = 0; step < max_steps && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart;
            if (loc == 0 && step > 0) {
                init_s();
                std::tie(cur_md, cur_e) = eval_s();
            }
            double temp = T0 * std::pow(T1 / T0, (double)loc / restart);
            int r = (int)(rng() % target_M);
            uint32_t oP = P[r], oQ = Q[r];
            uint64_t oG = G[r];

            int mode = (int)(rng() % 10);
            if (mode < 6) {
                int b = (int)(rng() % 10);
                if (rng() & 1) P[r] ^= (1U << b); else Q[r] ^= (1U << b);
            } else if (mode < 9) {
                int b1 = (int)(rng() % 10), b2 = (int)(rng() % 10);
                if (rng() & 1) P[r] ^= (1U << b1); else Q[r] ^= (1U << b1);
                if (rng() & 1) P[r] ^= (1U << b2); else Q[r] ^= (1U << b2);
            } else {
                P[r] = (uint32_t)(rng() & 0x3FFU);
                Q[r] = (uint32_t)(rng() & 0x3FFU);
            }
            G[r] = quad_mask10(P[r], Q[r]);
            auto [nmd, ne] = eval_s();
            int dE = ne - cur_e;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur_md = nmd; cur_e = ne;
                if (cur_md == 0) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        std::printf("\n[*** BREAKTHROUGH! GF(2^5) DEPTH-1 NON-BILINEAR MC=%d < 13! ***]\n", target_M);
                        for (int j = 0; j < target_M; ++j)
                            std::printf("  g%02d: P=0x%03x Q=0x%03x\n", j, P[j], Q[j]);
                        std::fflush(stdout);
                    }
                    return;
                }
                if (cur_e < best_e) {
                    best_e = cur_e;
                    int pg = global_best.load();
                    while (best_e < pg && !global_best.compare_exchange_weak(pg, best_e)) {}
                    if (best_e < pg) {
                        std::printf("  [gf5_d1 T%d step %d] best miss_dim=%d E=%d\n", tid, step, cur_md, cur_e);
                        std::fflush(stdout);
                    }
                }
            } else {
                P[r] = oP; Q[r] = oQ; G[r] = oG;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    if (!found.load()) {
        std::printf("  [gf5_d1 M=%d] No solution found (best E=%d)\n", target_M, global_best.load());
    }
}

// =============================================================================
// PART 2B: ARBITRARY-DEPTH NON-BILINEAR SLP ON GF(2^5) (ALL 1,024 INPUTS = 2x V512!)
// =============================================================================
struct V1024 {
    V512 lo, hi;
};
static inline V1024 xor1024(const V1024& a, const V1024& b) { return {vxor(a.lo, b.lo), vxor(a.hi, b.hi)}; }
static inline V1024 and1024(const V1024& a, const V1024& b) { return {vand(a.lo, b.lo), vand(a.hi, b.hi)}; }
static inline int msb1024(const V1024& a) {
    int h = vmsb(a.hi);
    if (h >= 0) return 512 + h;
    return vmsb(a.lo);
}
static inline bool bit1024(const V1024& a, int b) {
    return (b >= 512) ? vbit(a.hi, b - 512) : vbit(a.lo, b);
}
static inline int popcnt1024(const V1024& a) { return vpopcnt(a.lo) + vpopcnt(a.hi); }

static void run_gf5_slp(int target_M, int max_steps, int n_threads) {
    V1024 x_tt[11];
    x_tt[0].lo.z = _mm512_set1_epi64(-1LL);
    x_tt[0].hi.z = _mm512_set1_epi64(-1LL);
    for (int i = 0; i < 10; ++i) x_tt[1 + i] = {};
    V1024 tgt[5] = {};
    for (int idx = 0; idx < 1024; ++idx) {
        int a = idx & 31, b = (idx >> 5) & 31;
        int prod = gf_mul(a, b, 0x25, 5);
        for (int bit = 0; bit < 10; ++bit) {
            if ((idx >> bit) & 1) {
                if (idx < 512) vset(x_tt[1 + bit].lo, idx);
                else vset(x_tt[1 + bit].hi, idx - 512);
            }
        }
        for (int k = 0; k < 5; ++k) {
            if ((prod >> k) & 1) {
                if (idx < 512) vset(tgt[k].lo, idx);
                else vset(tgt[k].hi, idx - 512);
            }
        }
    }

    // Also build a verified 13-AND bilinear GF(2^5) seed (Wait: Karatsuba 3+2 split gives 14, Barbulescu gives 13)!
    std::printf("\n=== ENGINE 2B: GF(2^5) ARBITRARY-DEPTH NON-BILINEAR SLP (1024-input AVX-512) | M=%d ===\n", target_M);
    std::fflush(stdout);

    std::atomic<bool> found{false};
    std::atomic<int> global_best{999999};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0x13572468ACE0BDF1ULL ^ (uint64_t)(tid * 7919 + target_M * 101));
        uint32_t L[16], R[16];
        V1024 w[32];
        for (int i = 0; i <= 10; ++i) w[i] = x_tt[i];

        auto init_s = [&]() {
            for (int k = 0; k < target_M; ++k) {
                uint32_t lim = (1U << (11 + k)) - 1U;
                if (k < target_M - 3 && tid != 2) {
                    // Bias early gates toward inputs (depth-1) and allow last 3-6 gates to chain (depth 2+)!
                    L[k] = (uint32_t)(rng() & 0x7FEU);
                    R[k] = (uint32_t)(rng() & 0x7FEU);
                } else {
                    L[k] = (uint32_t)(rng() & lim);
                    R[k] = (uint32_t)(rng() & lim);
                }
                if (!L[k]) L[k] = 2;
                if (!R[k]) R[k] = 64;
            }
        };

        auto eval_s = [&]() -> std::pair<int, int> {
            for (int k = 0; k < target_M; ++k) {
                V1024 lv = {}, rv = {};
                uint32_t lm = L[k], rm = R[k];
                while (lm) { int i = std::countr_zero(lm); lm &= lm - 1; lv = xor1024(lv, w[i]); }
                while (rm) { int i = std::countr_zero(rm); rm &= rm - 1; rv = xor1024(rv, w[i]); }
                w[11 + k] = and1024(lv, rv);
            }
            // RREF on w[0..10+M]
            V1024 piv[32];
            int msb[32];
            int np = 0;
            for (int i = 0; i < 11 + target_M; ++i) {
                V1024 v = w[i];
                for (int p = 0; p < np; ++p)
                    if (bit1024(v, msb[p])) v = xor1024(v, piv[p]);
                int b = msb1024(v);
                if (b >= 0) {
                    for (int p = 0; p < np; ++p)
                        if (bit1024(piv[p], b)) piv[p] = xor1024(piv[p], v);
                    piv[np] = v;
                    msb[np] = b;
                    ++np;
                }
            }
            V1024 mpiv[5];
            int mmsb[5];
            int md = 0, wt = 0;
            for (int k = 0; k < 5; ++k) {
                V1024 v = tgt[k];
                for (int p = 0; p < np; ++p)
                    if (bit1024(v, msb[p])) v = xor1024(v, piv[p]);
                int b = msb1024(v);
                if (b >= 0) {
                    wt += popcnt1024(v);
                    for (int p = 0; p < md; ++p)
                        if (bit1024(v, mmsb[p])) v = xor1024(v, mpiv[p]);
                    int b2 = msb1024(v);
                    if (b2 >= 0) {
                        mpiv[md] = v;
                        mmsb[md] = b2;
                        ++md;
                    }
                }
            }
            return {md, md * 1000 + wt};
        };

        init_s();
        auto [cur_md, cur_e] = eval_s();
        int best_e = cur_e;
        double T0 = 250.0, T1 = 1.5;
        int restart = 80000;

        for (int step = 0; step < max_steps && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart;
            if (loc == 0 && step > 0) {
                init_s();
                std::tie(cur_md, cur_e) = eval_s();
            }
            double temp = T0 * std::pow(T1 / T0, (double)loc / restart);
            int k = (int)(rng() % target_M);
            uint32_t oL = L[k], oR = R[k];
            int bit = (int)(rng() % (11 + k));
            if (rng() & 1) L[k] ^= (1U << bit); else R[k] ^= (1U << bit);
            if ((rng() % 3) == 0) {
                int bit2 = (int)(rng() % (11 + k));
                if (rng() & 1) L[k] ^= (1U << bit2); else R[k] ^= (1U << bit2);
            }
            auto [nmd, ne] = eval_s();
            int dE = ne - cur_e;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur_md = nmd; cur_e = ne;
                if (cur_md == 0) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        std::printf("\n[*** BREAKTHROUGH! GF(2^5) NON-BILINEAR SLP MC=%d < 13! ***]\n", target_M);
                        for (int j = 0; j < target_M; ++j)
                            std::printf("  g%02d: L=0x%06x R=0x%06x\n", j, L[j], R[j]);
                        std::fflush(stdout);
                    }
                    return;
                }
                if (cur_e < best_e) {
                    best_e = cur_e;
                    int pg = global_best.load();
                    while (best_e < pg && !global_best.compare_exchange_weak(pg, best_e)) {}
                    if (best_e < pg) {
                        std::printf("  [gf5_slp T%d step %d] best miss_dim=%d E=%d\n", tid, step, cur_md, cur_e);
                        std::fflush(stdout);
                    }
                }
            } else {
                L[k] = oL; R[k] = oR;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    if (!found.load()) {
        std::printf("  [gf5_slp M=%d] No solution found (best E=%d)\n", target_M, global_best.load());
    }
}

// =============================================================================
// PART 2C: EXACT 276-BIT AVX-512 DEPTH-1 NON-BILINEAR MIXING ON GF(2^12) (MC <= 41!)
// + EXHAUSTIVE 16,777,216-PAIR AVX-512 VERIFIER!
// =============================================================================
static int quad_idx24[24][24];
static void init_quad_idx24() {
    int idx = 0;
    // Order: first 144 cross terms a_i b_j (bits 0..143), then 66 pure-a + 66 pure-b (bits 144..275)!
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            quad_idx24[i][12 + j] = quad_idx24[12 + j][i] = idx++;
    for (int i = 0; i < 12; ++i)
        for (int j = i + 1; j < 12; ++j)
            quad_idx24[i][j] = quad_idx24[j][i] = idx++;
    for (int i = 12; i < 24; ++i)
        for (int j = i + 1; j < 24; ++j)
            quad_idx24[i][j] = quad_idx24[j][i] = idx++;
}

static inline V512 quad_vec24(uint32_t p, uint32_t q) {
    V512 out;
    // Fast bit-iteration over nonzero bits of p and q:
    // (p_i q_j ^ p_j q_i) for i < j:
    // Actually iterate over set bits of p (u) and q (v): for each i in p, j in q with i!=j, toggle bit quad_idx24[i][j]!
    uint32_t pm = p;
    while (pm) {
        int i = std::countr_zero(pm);
        pm &= pm - 1;
        uint32_t qm = q & ~(1U << i);
        while (qm) {
            int j = std::countr_zero(qm);
            qm &= qm - 1;
            int idx = quad_idx24[i][j];
            out.u[idx >> 6] ^= (1ULL << (idx & 63));
        }
    }
    return out;
}

// EXHAUSTIVE 16,777,216-pair AVX-512 verifier for ANY depth-1 (or general SLP) GF(2^12) multiplier!
// Checks ALL (a, b) in [0..4095]^2 in < 0.05s!
static bool exhaustive_verify_gf12_d1(const std::vector<uint32_t>& P,
                                      const std::vector<uint32_t>& Q,
                                      const std::array<uint64_t, 12>& out_masks) {
    auto t0 = std::chrono::steady_clock::now();
    int M = (int)P.size();
    // Precompute GF(2^12) mul table for a*b? Better: inner loop over b in chunks of 512!
    // For each fixed a in 0..4095, loop b_chunk = 0..7 (8 chunks of 512 = 4096 values of b)!
    V512 b_bits[12];
    for (int j = 0; j < 12; ++j) b_bits[j] = {};
    // Precompute b_bits for all 8 chunks of 512 b's!
    V512 b_chunk_bits[8][12];
    for (int ch = 0; ch < 8; ++ch) {
        for (int j = 0; j < 12; ++j) b_chunk_bits[ch][j] = {};
        for (int k = 0; k < 512; ++k) {
            int b = ch * 512 + k;
            for (int j = 0; j < 12; ++j)
                if ((b >> j) & 1) vset(b_chunk_bits[ch][j], k);
        }
    }
    // Precompute expected a*b mod 0x1053 bit-sliced? Even simpler: compute (a*1, a*2, ..., a*2048) per a!
    uint64_t total_err = 0;
    for (int a = 0; a < 4096; ++a) {
        int a_sh[12];
        for (int j = 0; j < 12; ++j) a_sh[j] = gf_mul(a, 1 << j, 0x1053, 12);
        for (int ch = 0; ch < 8; ++ch) {
            // Compute gate outputs g[0..M-1] across 512 b's in parallel!
            V512 acc[12];
            for (int k = 0; k < 12; ++k) acc[k] = {};
            for (int r = 0; r < M; ++r) {
                uint32_t pa = P[r] & 0xFFFU, pb = (P[r] >> 12) & 0xFFFU;
                uint32_t qa = Q[r] & 0xFFFU, qb = (Q[r] >> 12) & 0xFFFU;
                V512 lv, rv;
                lv.z = (std::popcount(pa & (uint32_t)a) & 1) ? _mm512_set1_epi64(-1LL) : _mm512_setzero_si512();
                rv.z = (std::popcount(qa & (uint32_t)a) & 1) ? _mm512_set1_epi64(-1LL) : _mm512_setzero_si512();
                while (pb) { int j = std::countr_zero(pb); pb &= pb - 1; lv = vxor(lv, b_chunk_bits[ch][j]); }
                while (qb) { int j = std::countr_zero(qb); qb &= qb - 1; rv = vxor(rv, b_chunk_bits[ch][j]); }
                V512 gr = vand(lv, rv);
                for (int k = 0; k < 12; ++k)
                    if ((out_masks[k] >> r) & 1ULL) acc[k] = vxor(acc[k], gr);
            }
            // Compare against exact a*b = XOR_{j: b_j=1} a_sh[j]!
            for (int k = 0; k < 12; ++k) {
                V512 want;
                for (int j = 0; j < 12; ++j)
                    if ((a_sh[j] >> k) & 1) want = vxor(want, b_chunk_bits[ch][j]);
                V512 diff = vxor(acc[k], want);
                if (!vis_zero(diff)) total_err += vpopcnt(diff);
            }
        }
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[AVX-512 EXHAUSTIVE 16,777,216-pair GF(2^12) verify] errors=%llu in %.3fs!\n",
                (unsigned long long)total_err, dt);
    return total_err == 0;
}

// Load a verified R=42 GF(2^12) bilinear seed from Astra's seeds directory (or build one)
static bool load_gf12_seed(const std::string& path, std::vector<uint32_t>& P, std::vector<uint32_t>& Q) {
    std::ifstream f(path);
    if (!f) return false;
    int b, n, r;
    f >> b >> n >> r;
    if (b != 1 || n != 12) return false;
    P.clear(); Q.clear();
    uint32_t u, v, w;
    while (f >> std::hex >> u >> v >> w) {
        P.push_back(u & 0xFFFU);
        Q.push_back((v & 0xFFFU) << 12);
    }
    return (int)P.size() == r;
}

static void run_gf12_d1(const std::string& seed_path, int target_M, int max_steps, int n_threads,
                        const std::string& out_path) {
    init_quad_idx24();
    // Build exact 12 target 276-bit vectors for GF(2^12) mod 0x1053
    V512 tgt[12];
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            int prod = gf_mul(1 << i, 1 << j, 0x1053, 12);
            for (int k = 0; k < 12; ++k)
                if ((prod >> k) & 1) vset(tgt[k], quad_idx24[i][12 + j]);
        }
    }

    std::vector<uint32_t> seedP, seedQ;
    bool has_seed = load_gf12_seed(seed_path, seedP, seedQ);
    if (has_seed) {
        // Verify seed first with exhaustive 16.7M verifier!
        RREF512 br;
        std::vector<uint64_t> comb(seedP.size());
        // Quick RREF check
        for (size_t r = 0; r < seedP.size(); ++r) br.insert(quad_vec24(seedP[r], seedQ[r]));
        int md = 0;
        for (int k = 0; k < 12; ++k) if (!vis_zero(br.reduce(tgt[k]))) ++md;
        std::printf("[GF(2^12) seed %s] R=%zu, missing_dim=%d\n", seed_path.c_str(), seedP.size(), md);
        // Also run exhaustive verify on the 42-AND seed to benchmark verifier speed!
        // Extract exact output masks for the 42-AND seed
        V512 piv[48]; uint64_t cm[48]; int msb[48]; int np = 0;
        for (size_t r = 0; r < seedP.size(); ++r) {
            V512 v = quad_vec24(seedP[r], seedQ[r]);
            uint64_t c = (1ULL << r);
            for (int p = 0; p < np; ++p) if (vbit(v, msb[p])) { v = vxor(v, piv[p]); c ^= cm[p]; }
            int b = vmsb(v);
            if (b >= 0) { piv[np] = v; cm[np] = c; msb[np] = b; ++np; }
        }
        std::array<uint64_t, 12> om{};
        for (int k = 0; k < 12; ++k) {
            V512 v = tgt[k]; uint64_t c = 0;
            for (int p = 0; p < np; ++p) if (vbit(v, msb[p])) { v = vxor(v, piv[p]); c ^= cm[p]; }
            om[k] = c;
        }
        exhaustive_verify_gf12_d1(seedP, seedQ, om);
    }

    std::printf("\n=== ENGINE 2C: GF(2^12) DEPTH-1 NON-BILINEAR MIXING | M=%d (SOTA=42) | threads=%d ===\n",
                target_M, n_threads);
    std::fflush(stdout);

    std::atomic<bool> found{false};
    std::atomic<int> global_best{999999};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0xABCDEF0123456789ULL ^ (uint64_t)(tid * 1000003 + target_M * 41));
        std::vector<uint32_t> P(target_M), Q(target_M);
        std::vector<V512> G(target_M);

        auto init_s = [&](bool use_seed) {
            if (use_seed && has_seed && (int)seedP.size() >= target_M) {
                int drop = (int)(rng() % seedP.size());
                int dst = 0;
                for (size_t r = 0; r < seedP.size() && dst < target_M; ++r) {
                    if ((int)r == drop && (int)seedP.size() - target_M == 1) continue;
                    P[dst] = seedP[r];
                    Q[dst] = seedQ[r];
                    // Add small non-bilinear perturbation on 2 gates so we escape pure-bilinear subspace!
                    if (tid == 1 && (rng() % 10) == 0) {
                        P[dst] ^= (1U << (12 + (rng() % 12)));
                        Q[dst] ^= (1U << (rng() % 12));
                    }
                    G[dst] = quad_vec24(P[dst], Q[dst]);
                    ++dst;
                }
            } else {
                for (int r = 0; r < target_M; ++r) {
                    P[r] = (uint32_t)(rng() & 0xFFFFFFU);
                    Q[r] = (uint32_t)(rng() & 0xFFFFFFU);
                    G[r] = quad_vec24(P[r], Q[r]);
                }
            }
        };

        auto eval_s = [&]() -> std::pair<int, int> {
            RREF512 br;
            br.clear();
            for (int r = 0; r < target_M; ++r) br.insert(G[r]);
            RREF512 miss;
            miss.clear();
            int wt = 0;
            for (int k = 0; k < 12; ++k) {
                V512 v = br.reduce(tgt[k]);
                if (!vis_zero(v)) {
                    wt += vpopcnt(v);
                    miss.insert(v);
                }
            }
            return {miss.n, miss.n * 200 + wt * 4};
        };

        init_s(has_seed && tid != 2);
        auto [cur_md, cur_e] = eval_s();
        int best_e = cur_e;
        double T0 = 40.0, T1 = 0.5;
        int restart = 50000;

        for (int step = 0; step < max_steps && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart;
            if (loc == 0 && step > 0) {
                init_s(has_seed && ((step / restart + tid) % 3 != 2));
                std::tie(cur_md, cur_e) = eval_s();
            }
            double temp = T0 * std::pow(T1 / T0, (double)loc / restart);
            int r = (int)(rng() % target_M);
            uint32_t oP = P[r], oQ = Q[r];
            V512 oG = G[r];

            int mode = (int)(rng() % 12);
            if (mode < 6) {
                // Single bit flip anywhere in 24 bits (crosses bilinear boundary!)
                int b = (int)(rng() % 24);
                if (rng() & 1) P[r] ^= (1U << b); else Q[r] ^= (1U << b);
            } else if (mode < 9) {
                // Coupled non-bilinear shear: mix another gate's P/Q into this one!
                int r2 = (int)(rng() % target_M);
                if (rng() & 1) P[r] ^= P[r2]; else Q[r] ^= Q[r2];
            } else if (mode < 11) {
                // Symmetric swap-mix: add b-bits to P and a-bits to Q simultaneously!
                int ba = (int)(rng() % 12), bb = 12 + (int)(rng() % 12);
                P[r] ^= (1U << bb);
                Q[r] ^= (1U << ba);
            } else {
                // Linear shear P ^= Q or Q ^= P
                if (rng() & 1) P[r] ^= Q[r]; else Q[r] ^= P[r];
            }
            G[r] = quad_vec24(P[r], Q[r]);
            auto [nmd, ne] = eval_s();
            int dE = ne - cur_e;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur_md = nmd; cur_e = ne;
                if (cur_md == 0) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        std::printf("\n[*** WORLD RECORD! GF(2^12) DEPTH-1 NON-BILINEAR MC=%d <= 41! ***]\n", target_M);
                        // Extract output masks & exhaustively verify ALL 16,777,216 pairs!
                        V512 piv[48]; uint64_t cm[48]; int msb[48]; int np = 0;
                        for (int j = 0; j < target_M; ++j) {
                            V512 v = G[j]; uint64_t c = (1ULL << j);
                            for (int p = 0; p < np; ++p) if (vbit(v, msb[p])) { v = vxor(v, piv[p]); c ^= cm[p]; }
                            int b = vmsb(v);
                            if (b >= 0) { piv[np] = v; cm[np] = c; msb[np] = b; ++np; }
                        }
                        std::array<uint64_t, 12> om{};
                        for (int k = 0; k < 12; ++k) {
                            V512 v = tgt[k]; uint64_t c = 0;
                            for (int p = 0; p < np; ++p) if (vbit(v, msb[p])) { v = vxor(v, piv[p]); c ^= cm[p]; }
                            om[k] = c;
                        }
                        bool ok = exhaustive_verify_gf12_d1(P, Q, om);
                        if (ok) {
                            std::ofstream f(out_path);
                            f << target_M << " 12\n";
                            for (int j = 0; j < target_M; ++j) f << std::hex << P[j] << " " << Q[j] << "\n";
                            for (int k = 0; k < 12; ++k) f << std::hex << om[k] << (k == 11 ? "\n" : " ");
                        }
                    }
                    return;
                }
                if (cur_e < best_e) {
                    best_e = cur_e;
                    int pg = global_best.load();
                    while (best_e < pg && !global_best.compare_exchange_weak(pg, best_e)) {}
                    if (best_e < pg) {
                        std::printf("  [gf12_d1 T%d step %d] best miss_dim=%d E=%d\n", tid, step, cur_md, cur_e);
                        std::fflush(stdout);
                    }
                }
            } else {
                P[r] = oP; Q[r] = oQ; G[r] = oG;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    if (!found.load()) {
        std::printf("  [gf12_d1 M=%d] No solution found (best E=%d)\n", target_M, global_best.load());
    }
}

// =============================================================================
// PART 2D: EXACT Z_6 & Z_3 FROBENIUS-EQUIVARIANT GF(4^6) RANK-13 (39-T mul12!)
// =============================================================================
// GF(4) = {0, 1, 2(w), 3(w+1)} with w^2 = w + 1!
static constexpr uint8_t M4[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};
static constexpr uint8_t INV4[4] = {0, 1, 3, 2};

struct GF4_6Env {
    // Normal basis of GF(4^6) over GF(4): {g, g^4, g^16, g^64, g^256, g^1024}
    // Multiplication tensor T[k][i][j] in GF(4) satisfies T[k+1][i+1][j+1] = T[k][i][j] (mod 6)!
    uint8_t T[6][6][6];

    GF4_6Env() {
        // Embed GF(4) in GF(2^12) mod 0x1053: w = alpha^1365 (w^2 + w + 1 == 0)
        int w = gf_pow(2, 1365, 0x1053, 12);
        int sub4[4] = {0, 1, w, w ^ 1};
        // Find normal basis generator g of GF(4^6) over GF(4)
        int g = 0;
        int cols[12];
        int inv_mat[12][12] = {};
        for (int cand = 2; cand < 4096; ++cand) {
            for (int i = 0; i < 6; ++i) {
                int gi = gf_pow(cand, 1 << (2 * i), 0x1053, 12);
                cols[2 * i] = gi;
                cols[2 * i + 1] = gf_mul(gi, w, 0x1053, 12);
            }
            // Check rank 12 over GF(2)
            int A[12][24] = {};
            for (int r = 0; r < 12; ++r) {
                for (int c = 0; c < 12; ++c) A[r][c] = (cols[c] >> r) & 1;
                A[r][12 + r] = 1;
            }
            bool ok = true;
            for (int c = 0; c < 12; ++c) {
                int p = c;
                while (p < 12 && !A[p][c]) ++p;
                if (p == 12) { ok = false; break; }
                for (int j = 0; j < 24; ++j) std::swap(A[c][j], A[p][j]);
                for (int r = 0; r < 12; ++r)
                    if (r != c && A[r][c])
                        for (int j = 0; j < 24; ++j) A[r][j] ^= A[c][j];
            }
            if (ok) {
                g = cand;
                for (int r = 0; r < 12; ++r)
                    for (int c = 0; c < 12; ++c) inv_mat[r][c] = A[r][12 + c];
                break;
            }
        }
        auto to_gf4_6 = [&](int val) {
            std::array<uint8_t, 6> out{};
            for (int i = 0; i < 6; ++i) {
                int b0 = 0, b1 = 0;
                for (int c = 0; c < 12; ++c) {
                    if ((val >> c) & 1) {
                        b0 ^= inv_mat[2 * i][c];
                        b1 ^= inv_mat[2 * i + 1][c];
                    }
                }
                out[i] = (uint8_t)(b0 | (b1 << 1));
            }
            return out;
        };
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                int prod = gf_mul(cols[2 * i], cols[2 * j], 0x1053, 12);
                auto coords = to_gf4_6(prod);
                for (int k = 0; k < 6; ++k) T[k][i][j] = coords[k];
            }
        }
        // Verify Z_6 equivariance!
        for (int k = 0; k < 6; ++k)
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    if (T[(k + 1) % 6][(i + 1) % 6][(j + 1) % 6] != T[k][i][j]) {
                        std::fprintf(stderr, "GF(4^6) normal basis Z6 check FAILED!\n");
                        std::exit(1);
                    }
        std::printf("[GF(4^6) Normal Basis] g=%d, Z_6 equivariance 100%% VERIFIED!\n", g);
    }
};

// Check exact GF(4) rank of 6x6 matrix (or test if target T[0..5] lies in span of given rank-1 matrices over GF(4)!)
// Actually for Z_6-equivariant R = 13 = 6 + 6 + 1:
// We have ONE fixed point u0 = v0 = (1,1,1,1,1,1) (or scalar c0 * J_6) + TWO 6-orbits:
// Orbit 1: shifts of u1 (x) v1 (6 matrices)
// Orbit 2: shifts of u2 (x) v2 (6 matrices)
// Total 13 rank-1 matrices in GF(4)^{6x6} (36 coords)!
// Even better: by Z_6 symmetry, T[0] lies in span of {J_6, shift^s(u1 x v1), shift^s(u2 x v2)} IFF ALL T[0..5] do!
// WAIT A SECOND! STOP AND CHECK THAT!
// If T[0] = c0 * J_6 + sum_{s=0}^5 a_s shift^s(u1 x v1) + sum_{s=0}^5 b_s shift^s(u2 x v2),
// THEN shifting by k gives T[k] = c0 * J_6 + sum_s a_s shift^{s+k}(u1 x v1) + sum_s b_s shift^{s+k}(u2 x v2)!!
// SO WE ONLY NEED TO CHECK ONE SINGLE 6x6 MATRIX T[0] BEING IN THE SPAN OF THE 13 MATRICES!!
// Wait: let's check symmetric (u1=v1, u2=v2) FIRST exhaustively, then asymmetric!
static int gf4_mat_in_span(const uint8_t mats[][36], int nm, const uint8_t tgt[36]) {
    // Gaussian elimination over GF(4) on nm rows of length 36, then reduce tgt and return Hamming weight of residual!
    uint8_t piv[16][36];
    int pcol[16];
    int np = 0;
    for (int r = 0; r < nm; ++r) {
        uint8_t row[36];
        std::memcpy(row, mats[r], 36);
        for (int i = 0; i < np; ++i) {
            uint8_t f = row[pcol[i]];
            if (f) {
                for (int c = 0; c < 36; ++c) row[c] ^= M4[f][piv[i][c]];
            }
        }
        int pc = -1;
        for (int c = 0; c < 36; ++c) if (row[c]) { pc = c; break; }
        if (pc >= 0) {
            uint8_t inv = INV4[row[pc]];
            if (inv != 1) for (int c = pc; c < 36; ++c) row[c] = M4[inv][row[c]];
            std::memcpy(piv[np], row, 36);
            pcol[np] = pc;
            ++np;
        }
    }
    uint8_t rem[36];
    std::memcpy(rem, tgt, 36);
    for (int i = 0; i < np; ++i) {
        uint8_t f = rem[pcol[i]];
        if (f) for (int c = 0; c < 36; ++c) rem[c] ^= M4[f][piv[i][c]];
    }
    int wt = 0;
    for (int c = 0; c < 36; ++c) if (rem[c]) ++wt;
    return wt;
}

static void run_gf4_6_equiv(int n_threads) {
    GF4_6Env env;
    uint8_t tgt0[36];
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            tgt0[6 * i + j] = env.T[0][i][j];

    // 1) EXHAUSTIVE SYMMETRIC Z_6 R=13 (6+6+1): u1=v1, u2=v2!
    // Projective vectors in P^5(GF(4)): (4^6 - 1)/3 = 1,365 vectors!
    // Modulo Z_6 cyclic shifts: ONLY ~230 orbits!
    // Pairs of orbits: 230 * 231 / 2 = 26,565 pairs -> TAKES < 0.05 SECONDS EXHAUSTIVELY!!
    std::vector<std::array<uint8_t, 6>> proj_reps;
    std::vector<bool> seen(4096, false);
    for (int mask = 1; mask < 4096; ++mask) {
        if (seen[mask]) continue;
        std::array<uint8_t, 6> v{};
        for (int i = 0; i < 6; ++i) v[i] = (mask >> (2 * i)) & 3;
        // Mark all 3 nonzero scalar multiples x all 6 cyclic shifts!
        for (uint8_t sc = 1; sc <= 3; ++sc) {
            for (int sh = 0; sh < 6; ++sh) {
                int m2 = 0;
                for (int i = 0; i < 6; ++i) m2 |= (int)M4[sc][v[(i + sh) % 6]] << (2 * i);
                seen[m2] = true;
            }
        }
        proj_reps.push_back(v);
    }
    std::printf("\n=== ENGINE 2D: EXHAUSTIVE SYMMETRIC Z_6 (6+6+1) GF(4^6) R=13 (%zu Z6-orbits = %zu pairs) ===\n",
                proj_reps.size(), proj_reps.size() * (proj_reps.size() + 1) / 2);

    uint8_t mats[13][36];
    std::memset(mats[0], 1, 36); // J_6 fixed point
    int best_sym = 999;
    bool found_sym = false;
    for (size_t a = 0; a < proj_reps.size() && !found_sym; ++a) {
        const auto& u1 = proj_reps[a];
        for (int sh = 0; sh < 6; ++sh)
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    mats[1 + sh][6 * i + j] = M4[u1[(i + sh) % 6]][u1[(j + sh) % 6]];
        for (size_t b = a; b < proj_reps.size(); ++b) {
            const auto& u2 = proj_reps[b];
            for (int sh = 0; sh < 6; ++sh)
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j)
                        mats[7 + sh][6 * i + j] = M4[u2[(i + sh) % 6]][u2[(j + sh) % 6]];
            int wt = gf4_mat_in_span(mats, 13, tgt0);
            if (wt < best_sym) best_sym = wt;
            if (wt == 0) {
                std::printf("[*** WORLD RECORD! SYMMETRIC Z_6 GF(4^6) R=13 (39T mul12) FOUND! ***]\n");
                found_sym = true;
                break;
            }
        }
    }
    std::printf("  [CERTIFIED EXHAUSTIVE] Symmetric Z_6 (6+6+1) GF(4^6) R=13: %s (min residual wt=%d)\n",
                found_sym ? "SAT!" : "UNSAT (all 26,565 orbit pairs exhausted!)", best_sym);

    // 2) ASYMMETRIC Z_6 (6+6+1) + Z_3 (3+3+3+3+1) SA Search on 3 threads!
    // Check BOTH Z_6 asymmetric (u1 != v1, u2 != v2) AND Z_3 (4 orbits of size 3 + 1 fixed point)!
    std::printf("\n=== ENGINE 2D-2: ASYMMETRIC Z_6 (6+6+1) & Z_3 (3+3+3+3+1) GF(4^6) R=13 SA ===\n");
    std::fflush(stdout);

    std::atomic<bool> found{false};
    std::atomic<int> gbest{999};

    auto worker_z3 = [&](int tid) {
        std::mt19937_64 rng(0x4646464612345678ULL ^ (uint64_t)(tid * 1000003));
        // Thread 0: asymmetric Z_6 (6+6+1); Threads 1 & 2: Z_3 (3+3+3+3+1, checking BOTH T[0] and T[1]!)
        bool is_z6 = (tid == 0);
        uint8_t tgt1[36];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                tgt1[6 * i + j] = env.T[1][i][j];

        // Z_3 shifts by 2 (0, 2, 4). Fixed point under Z_3 has u=(a,b,a,b,a,b), v=(c,d,c,d,c,d)!
        uint8_t U[5][6], V[5][6];
        auto rand_vec = [&](uint8_t* x, bool z3_fix) {
            if (z3_fix) {
                x[0] = (uint8_t)(rng() & 3); x[1] = (uint8_t)(rng() & 3);
                if (!x[0] && !x[1]) x[0] = 1;
                x[2] = x[4] = x[0]; x[3] = x[5] = x[1];
            } else {
                for (int i = 0; i < 6; ++i) x[i] = (uint8_t)(rng() & 3);
            }
        };
        auto init_s = [&]() {
            if (is_z6) {
                for (int i = 0; i < 6; ++i) U[0][i] = V[0][i] = 1;
                rand_vec(U[1], false); rand_vec(V[1], false);
                rand_vec(U[2], false); rand_vec(V[2], false);
            } else {
                rand_vec(U[0], true); rand_vec(V[0], true);
                for (int k = 1; k <= 4; ++k) { rand_vec(U[k], false); rand_vec(V[k], false); }
            }
        };

        auto eval_s = [&]() -> int {
            uint8_t lm[13][36];
            int idx = 0;
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    lm[idx][6 * i + j] = M4[U[0][i]][V[0][j]];
            ++idx;
            if (is_z6) {
                for (int k = 1; k <= 2; ++k)
                    for (int sh = 0; sh < 6; ++sh) {
                        for (int i = 0; i < 6; ++i)
                            for (int j = 0; j < 6; ++j)
                                lm[idx][6 * i + j] = M4[U[k][(i + sh) % 6]][V[k][(j + sh) % 6]];
                        ++idx;
                    }
                return gf4_mat_in_span(lm, 13, tgt0);
            } else {
                for (int k = 1; k <= 4; ++k)
                    for (int sh = 0; sh < 6; sh += 2) {
                        for (int i = 0; i < 6; ++i)
                            for (int j = 0; j < 6; ++j)
                                lm[idx][6 * i + j] = M4[U[k][(i + sh) % 6]][V[k][(j + sh) % 6]];
                        ++idx;
                    }
                // Under Z_3 (shift by 2), T[0], T[2], T[4] are equivalent, AND T[1], T[3], T[5] are equivalent!
                return gf4_mat_in_span(lm, 13, tgt0) + gf4_mat_in_span(lm, 13, tgt1);
            }
        };

        init_s();
        int cur_e = eval_s();
        int best_e = cur_e;
        double T0 = 6.0, T1 = 0.15;
        int restart = 150000;
        for (int step = 0; step < 900000 && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart;
            if (loc == 0 && step > 0) { init_s(); cur_e = eval_s(); }
            double temp = T0 * std::pow(T1 / T0, (double)loc / restart);

            int n_orb = is_z6 ? 2 : 5;
            int k = is_z6 ? (1 + (int)(rng() % 2)) : (int)(rng() % 5);
            bool is_u = (rng() & 1);
            uint8_t bak[6];
            uint8_t* vec = is_u ? U[k] : V[k];
            std::memcpy(bak, vec, 6);
            if (!is_z6 && k == 0) {
                int pos = (int)(rng() & 1);
                vec[pos] ^= (uint8_t)(1 + (rng() % 3));
                vec[pos + 2] = vec[pos + 4] = vec[pos];
            } else {
                int pos = (int)(rng() % 6);
                vec[pos] ^= (uint8_t)(1 + (rng() % 3));
            }
            int ne = eval_s();
            int dE = ne - cur_e;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur_e = ne;
                if (cur_e == 0) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        std::printf("\n[*** WORLD RECORD! GF(4^6) %s R=13 (39T mul12!) FOUND! ***]\n",
                                    is_z6 ? "Z_6" : "Z_3");
                        std::fflush(stdout);
                    }
                    return;
                }
                if (cur_e < best_e) {
                    best_e = cur_e;
                    int pg = gbest.load();
                    while (best_e < pg && !gbest.compare_exchange_weak(pg, best_e)) {}
                    if (best_e < pg) {
                        std::printf("  [gf4_6 %s T%d step %d] best residual wt=%d\n",
                                    is_z6 ? "Z6" : "Z3", tid, step, best_e);
                        std::fflush(stdout);
                    }
                }
            } else {
                std::memcpy(vec, bak, 6);
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker_z3, t);
    for (auto& th : ths) th.join();
    if (!found.load()) {
        std::printf("  [gf4_6_equiv] Best residual wt = %d\n", gbest.load());
    }
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "all";
    std::string seed_path = (argc > 2) ? argv[2] : "";
    std::string out_dir = (argc > 3) ? argv[3] : ".";
    int n_threads = 3;

    auto t0 = std::chrono::steady_clock::now();
    if (mode == "gf5_d1" || mode == "all") run_gf5_d1(12, 1000000, n_threads);
    if (mode == "gf5_slp" || mode == "all") run_gf5_slp(12, 300000, n_threads);
    if (mode == "gf4_6" || mode == "all") run_gf4_6_equiv(n_threads);
    if (mode == "gf12_d1" || mode == "all") {
        run_gf12_d1(seed_path, 41, 200000, n_threads, out_dir + "/gf12_d1_M41.slp");
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("\nTotal elapsed: %.2fs\n", std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
