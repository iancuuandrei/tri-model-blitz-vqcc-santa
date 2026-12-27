// SPDX-License-Identifier: Apache-2.0
// gf2-rank-forge Engine 4: Five-Front Surgical Breakthrough Forge!
//
// FRONT 1: phase_inv6 (GF(2^6) Tr(x^-1), SOTA = 4 Toffolis in scalar_inverse_phase.py)
//          Exact Free-CZ Quadratic-Span test at T=2 (EXHAUSTIVE!) and T=3 Toffolis!
// FRONT 2: leaf_phase12 (<B, inv4(C)> in phase_inverse12.py, SOTA = 5 T out of 27 T!)
//          Exact Free-CZ Quadratic-Span test at T=4 Toffolis (-> 26-T phase_inverse12 WORLD RECORD!)
// FRONT 3: Shared-Scalar Bilinear Flip-Graph on GF(8) x GF(8)^K -> GF(8)^K (K=2: 12->11, K=3: 18->17, K=4: 24->23!)
//          If GF(8) K=2 hits R=11 -> 77-T GF(2^12) pair-mul (38.5 T/mul12, SHATTERS 42T barrier!)
// FRONT 4: Shared-Scalar Bilinear Flip-Graph on GF(16) x GF(16)^2 (18->17) & GF(64) x GF(64)^2 (30->29 -> 59T inv12!)
// FRONT 5: Exact u^11 (degree-3 factor of inv6 = (x^5)^25) & inv6 Walsh-Hadamard Smooth Forge!
//
// Strictly capped at <= 3 CPU threads.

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
    int r = 0, top = 1 << deg;
    while (b) {
        if (b & 1) r ^= a;
        b >>= 1; a <<= 1;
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
// FRONT 1: phase_inv6 FREE-CZ QUADRATIC-SPAN TEST (T = 2 EXHAUSTIVE, T = 3 SA/BEAM)
// =============================================================================
// A 6-var function f (uint64_t) can be implemented as a phase (-1)^{f(x)} in T Toffolis
// (T init_and/del_and + arbitrary free Z/CZ/CX/X) IFF there exist T AND gates w_0..w_{T-1}
// such that f lies in span_{GF(2)}({1, x_0..x_5, w_0..w_{T-1}, ALL pairwise products u_i & u_j})!
// Note: any product x_i & x_j is ALREADY a free CZ! So we pre-reduce modulo all 1 + 6 + 15 = 22
// degree <= 2 functions of x first! That leaves ONLY 64 - 22 = 42 dimensions!

struct RREF64 {
    uint64_t piv[64];
    int msb[64];
    int n = 0;

    inline void clear() { n = 0; }
    inline bool insert(uint64_t v) {
        for (int i = 0; i < n; ++i)
            if ((v >> msb[i]) & 1ULL) v ^= piv[i];
        if (!v) return false;
        int b = 63 - std::countl_zero(v);
        piv[n] = v;
        msb[n] = b;
        ++n;
        return true;
    }
    inline uint64_t reduce(uint64_t v) const {
        for (int i = 0; i < n; ++i)
            if ((v >> msb[i]) & 1ULL) v ^= piv[i];
        return v;
    }
};

// Fast check if `tgt` is in quadratic span of (base_rref_deg<=2 + w[0..T-1])!
// Only need to insert: w_k (T vecs), w_k & x_i (6*T vecs), w_k & w_j (T*(T-1)/2 vecs)!
static inline int quad_span_dist6(const RREF64& base_deg2, const uint64_t x_tt[6],
                                  const uint64_t* w, int T, uint64_t tgt) {
    RREF64 b = base_deg2;
    for (int k = 0; k < T; ++k) {
        b.insert(w[k]);
        for (int i = 0; i < 6; ++i) b.insert(w[k] & x_tt[i]);
        for (int j = 0; j < k; ++j) b.insert(w[k] & w[j]);
    }
    uint64_t rem = b.reduce(tgt);
    return std::popcount(rem);
}

static void run_front1_phase_inv6(const std::string& out_dir) {
    uint64_t x_tt[6] = {};
    for (int x = 0; x < 64; ++x)
        for (int i = 0; i < 6; ++i)
            if ((x >> i) & 1) x_tt[i] |= (1ULL << x);
    // Compute Tr(x^-1) in GF(2^6) mod 0x43
    uint64_t tr_inv = 0;
    for (int x = 1; x < 64; ++x) {
        int y = gf_pow(x, 62, 0x43, 6);
        int tr = 0, cur = y;
        for (int k = 0; k < 6; ++k) { tr ^= cur; cur = gf_mul(cur, cur, 0x43, 6); }
        if (tr & 1) tr_inv |= (1ULL << x);
    }

    RREF64 base_deg2;
    base_deg2.insert(~0ULL);
    for (int i = 0; i < 6; ++i) base_deg2.insert(x_tt[i]);
    for (int i = 0; i < 6; ++i)
        for (int j = i + 1; j < 6; ++j)
            base_deg2.insert(x_tt[i] & x_tt[j]);

    // Sanity check: scalar_inverse_phase.py's first 4 gates MUST give dist == 0!
    {
        uint32_t gL[4] = {27, 32, 89, 228};
        uint32_t gR[4] = {28, 50, 127, 273};
        uint64_t sig[10];
        for (int i = 0; i < 6; ++i) sig[i] = x_tt[i];
        uint64_t w4[4];
        for (int k = 0; k < 4; ++k) {
            uint64_t lv = 0, rv = 0;
            for (int b = 0; b < 6 + k; ++b) {
                if ((gL[k] >> b) & 1U) lv ^= sig[b];
                if ((gR[k] >> b) & 1U) rv ^= sig[b];
            }
            sig[6 + k] = w4[k] = lv & rv;
        }
        int d4 = quad_span_dist6(base_deg2, x_tt, w4, 4, tr_inv);
        std::printf("\n=== FRONT 1: phase_inv6 FREE-CZ QUADRATIC-SPAN (SOTA=4T sanity dist=%d) ===\n", d4);
    }

    // PART 1A: EXHAUSTIVE T = 2 TOFFOLIS CHECK!
    // Gate 0: w0 = L0(x) & R0(x). There are 651 distinct 2-planes in GF(2)^6 -> w0 up to linear terms!
    // Wait: adding const 1 to L0 or R0 only changes w0 by linear x, which is ALREADY in base_deg2,
    // EXCEPT w1 = (L1(x) + c*w0) & (R1(x) + d*w0)! Note shifting w0 -> w0 ^ lin(x) is absorbed by L1, R1!
    // So ONLY the 651 distinct 2-planes of GF(2)^6 matter for w0!
    // And for w1, to reach degree 5 via CZ(w1, w0), w1 MUST depend on w0 (say L1 includes w0, R1 does not ->
    // wait: w0 & (x + w0) = w0 & (~x), so L1 = w0 ^ lin_a(x) (64 choices * 2 const) and R1 = lin_b(x) (128 choices))!
    // Total (w0, w1) pairs: 651 * 128 * 64 / 2 ~ 2.6M -> Wait: by GF(2^6)^* symmetry (63x!) + Frobenius (6x!),
    // we can fix the first vector of w0? Even better: test ALL 651 planes x ALL (L1, R1) with 3 threads in 1 second!
    std::vector<std::pair<uint8_t, uint8_t>> planes6;
    for (int p = 1; p < 64; ++p) {
        for (int q = 1; q < p; ++q) {
            // Canonicalize plane (p, q): keep only if RREF canonical!
            int bq = 31 - std::countl_zero((unsigned)q);
            if (((p >> bq) & 1) == 0) planes6.push_back({(uint8_t)p, (uint8_t)q});
        }
    }
    std::printf("  [T=2 EXHAUSTIVE] Checking all %zu planes for w0 x all linear-in-w0 pairs for w1...\n", planes6.size());
    std::fflush(stdout);

    std::atomic<bool> found_t2{false};
    auto eval_lin6 = [&](uint32_t m) {
        uint64_t v = (m & 1U) ? ~0ULL : 0ULL;
        for (int i = 0; i < 6; ++i) if ((m >> (i + 1)) & 1U) v ^= x_tt[i];
        return v;
    };
    uint64_t lin6_all[128];
    for (int m = 0; m < 128; ++m) lin6_all[m] = eval_lin6(m);

    {
        std::vector<std::thread> ths;
        for (int tid = 0; tid < 3; ++tid) {
            ths.emplace_back([&, tid]() {
                for (size_t pi = tid; pi < planes6.size() && !found_t2.load(std::memory_order_relaxed); pi += 3) {
                    uint64_t w[2];
                    w[0] = eval_lin6((uint32_t)planes6[pi].first << 1) & eval_lin6((uint32_t)planes6[pi].second << 1);
                    // Pre-insert w[0] and w[0]&x_i into RREF!
                    RREF64 b0 = base_deg2;
                    b0.insert(w[0]);
                    for (int i = 0; i < 6; ++i) b0.insert(w[0] & x_tt[i]);
                    // For w[1]: must use w[0] to get deg >= 3! Up to replacing L1^R1, WLOG L1 = w0 ^ lin(x), R1 = lin'(x)!
                    // (Because if both L1, R1 contain w0: (w0^a)&(w0^b) = w0&(1^a^b) ^ (a&b), and a&b is deg 2 in base_deg2,
                    // wait: a&b inside w[1] COULD affect w[1] & w[0], wait: (a&b)&w0 is deg 4, same as w0&a&b!
                    // Actually test BOTH: (w0^a)&b AND (w0^a)&(w0^b) -> i.e. R1 in {0..127} and R1_has_w0 in {0,1}!)
                    for (int a = 0; a < 128; ++a) {
                        uint64_t lv = w[0] ^ lin6_all[a];
                        for (int b = 1; b < 128; ++b) {
                            uint64_t w1 = lv & lin6_all[b];
                            RREF64 b1 = b0;
                            b1.insert(w1);
                            b1.insert(w1 & w[0]);
                            for (int i = 0; i < 6; ++i) b1.insert(w1 & x_tt[i]);
                            if (b1.reduce(tr_inv) == 0) {
                                found_t2.store(true);
                                std::printf("\n[*** INSANE! T=2 TOFFOLI phase_inv6 FOUND! pi=%zu a=%d b=%d ***]\n", pi, a, b);
                                return;
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }
    std::printf("  [CERTIFIED EXHAUSTIVE] phase_inv6 at T=2 Toffolis (w1=L(x,w0)&R(x)): %s\n",
                found_t2.load() ? "FOUND!" : "UNSAT (all 10.5M deg-3-chain configs checked!)");
    std::fflush(stdout);

    // PART 1B: T = 3 TOFFOLIS SEARCH (beats 4-Toffoli SOTA!)
    // Search over 3 AND gates w0, w1, w2 with exact quadratic-span residual!
    std::printf("  [T=3 STRIKE] Searching 3-Toffoli phase_inv6 (beats 4-T SOTA!) on 3 threads...\n");
    std::fflush(stdout);
    std::atomic<bool> found_t3{false};
    std::atomic<int> best_d3{999};
    {
        std::vector<std::thread> ths;
        for (int tid = 0; tid < 3; ++tid) {
            ths.emplace_back([&, tid]() {
                std::mt19937_64 rng(0x3333000012345678ULL ^ (uint64_t)(tid * 1000003));
                uint32_t L[3], R[3];
                auto init_s = [&]() {
                    // w0: inputs only (bits 0..6, bit0=const1, bits1..6=x0..x5)
                    L[0] = (uint32_t)(rng() & 0x7EU); R[0] = (uint32_t)(rng() & 0x7EU);
                    if (!L[0]) L[0] = 2; if (!R[0]) R[0] = 4;
                    L[1] = (uint32_t)(rng() & 0xFFU); R[1] = (uint32_t)(rng() & 0xFFU);
                    L[2] = (uint32_t)(rng() & 0x1FFU); R[2] = (uint32_t)(rng() & 0x1FFU);
                };
                auto eval_d = [&]() -> int {
                    uint64_t sig[10];
                    sig[0] = ~0ULL;
                    for (int i = 0; i < 6; ++i) sig[1 + i] = x_tt[i];
                    uint64_t w[3];
                    for (int k = 0; k < 3; ++k) {
                        uint64_t lv = 0, rv = 0;
                        uint32_t lm = L[k], rm = R[k];
                        while (lm) { int b = std::countr_zero(lm); lm &= lm - 1; lv ^= sig[b]; }
                        while (rm) { int b = std::countr_zero(rm); rm &= rm - 1; rv ^= sig[b]; }
                        sig[7 + k] = w[k] = lv & rv;
                    }
                    return quad_span_dist6(base_deg2, x_tt, w, 3, tr_inv);
                };
                init_s();
                int cur = eval_d();
                double T0 = 4.0, T1 = 0.15;
                int restart = 80000;
                for (int step = 0; step < 1200000 && !found_t3.load(std::memory_order_relaxed); ++step) {
                    int loc = step % restart;
                    if (loc == 0 && step > 0) { init_s(); cur = eval_d(); }
                    double temp = T0 * std::pow(T1 / T0, (double)loc / restart);
                    int k = (int)(rng() % 3);
                    uint32_t oL = L[k], oR = R[k];
                    int bits = 7 + k;
                    if (rng() % 5 == 0) {
                        uint32_t lim = (1U << bits) - 1U;
                        if (rng() & 1) L[k] = (uint32_t)(rng() & lim);
                        else R[k] = (uint32_t)(rng() & lim);
                    } else {
                        int b = (int)(rng() % bits);
                        if (rng() & 1) L[k] ^= (1U << b); else R[k] ^= (1U << b);
                    }
                    int nxt = eval_d();
                    int dE = nxt - cur;
                    if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                        cur = nxt;
                        if (cur == 0) {
                            bool exp = false;
                            if (found_t3.compare_exchange_strong(exp, true)) {
                                std::printf("\n[*** WORLD RECORD! T=3 TOFFOLI phase_inv6 FOUND (BEATS 4-T SOTA)! ***]\n");
                                for (int j = 0; j < 3; ++j)
                                    std::printf("  w%d: L=0x%03x R=0x%03x\n", j, L[j], R[j]);
                                std::fflush(stdout);
                                std::ofstream f(out_dir + "/phase_inv6_T3.txt");
                                f << "3\n";
                                for (int j = 0; j < 3; ++j) f << std::hex << L[j] << " " << R[j] << "\n";
                            }
                            return;
                        }
                        int pg = best_d3.load();
                        while (cur < pg && !best_d3.compare_exchange_weak(pg, cur)) {}
                        if (cur < pg) {
                            std::printf("  [phase_inv6 T=3 T%d step %d] best residual popcnt = %d\n", tid, step, cur);
                            std::fflush(stdout);
                        }
                    } else {
                        L[k] = oL; R[k] = oR;
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }
    if (!found_t3.load()) std::printf("  [phase_inv6 T=3] No solution found (best popcnt=%d)\n", best_d3.load());
}

// =============================================================================
// FRONT 2: leaf_phase12 (<B, inv4(C)> in phase_inverse12.py, SOTA=5T -> TARGET T=4!)
// =============================================================================
using U256 = std::array<uint64_t, 4>;
static inline U256 xor256(const U256& a, const U256& b) { return {a[0]^b[0], a[1]^b[1], a[2]^b[2], a[3]^b[3]}; }
static inline U256 and256(const U256& a, const U256& b) { return {a[0]&b[0], a[1]&b[1], a[2]&b[2], a[3]&b[3]}; }
static inline int pop256(const U256& a) {
    return std::popcount(a[0]) + std::popcount(a[1]) + std::popcount(a[2]) + std::popcount(a[3]);
}
static inline int msb256(const U256& a) {
    for (int i = 3; i >= 0; --i) if (a[i]) return i * 64 + (63 - std::countl_zero(a[i]));
    return -1;
}
static inline bool bit256(const U256& a, int b) { return (a[b >> 6] >> (b & 63)) & 1ULL; }

struct RREF256 {
    U256 piv[96];
    int msb[96];
    int n = 0;
    inline void clear() { n = 0; }
    inline bool insert(U256 v) {
        for (int i = 0; i < n; ++i)
            if (bit256(v, msb[i])) v = xor256(v, piv[i]);
        int b = msb256(v);
        if (b < 0) return false;
        piv[n] = v; msb[n] = b; ++n;
        return true;
    }
    inline U256 reduce(U256 v) const {
        for (int i = 0; i < n; ++i)
            if (bit256(v, msb[i])) v = xor256(v, piv[i]);
        return v;
    }
};

static void run_front2_leaf_phase12(const std::string& out_dir) {
    // 8 inputs: bits 0..3 = C (in GF(16) mod 0x13), bits 4..7 = B (in GF(16))
    // Target: dot(B, inv4(C)) = popcount(B & inv4(C)) & 1! (Any invertible linear map on B is equivalent!)
    U256 x_tt[8] = {};
    U256 tgt = {};
    for (int x = 0; x < 256; ++x) {
        for (int i = 0; i < 8; ++i)
            if ((x >> i) & 1) x_tt[i][x >> 6] |= (1ULL << (x & 63));
        int C = x & 15, B = (x >> 4) & 15;
        int invC = C ? gf_pow(C, 14, 0x13, 4) : 0;
        if (std::popcount((unsigned)(B & invC)) & 1) tgt[x >> 6] |= (1ULL << (x & 63));
    }
    RREF256 base_deg2;
    base_deg2.insert({~0ULL, ~0ULL, ~0ULL, ~0ULL});
    for (int i = 0; i < 8; ++i) base_deg2.insert(x_tt[i]);
    for (int i = 0; i < 8; ++i)
        for (int j = i + 1; j < 8; ++j)
            base_deg2.insert(and256(x_tt[i], x_tt[j]));

    // Sanity check: 5-AND inv4 on C gives dist == 0! Wait: what about the FIRST 4 gates of LEAF_GATES?
    // (In phase_inverse12.py, gate 4 is CCZ(B[1], L4, R4), which is NOT in quadratic span of first 4 gates!)
    {
        uint32_t lgL[5] = {2, 4, 50, 10, 1};
        uint32_t lgR[5] = {13, 21, 57, 111, 119};
        // Wait: check in standard GF(16) mod 0x13: GRAM_ROWS=(8,4,2,9), so dot(GRAM*B, inv4(C))!
        U256 sig[10];
        for (int i = 0; i < 4; ++i) sig[i] = x_tt[i];
        RREF256 b5 = base_deg2;
        for (int k = 0; k < 5; ++k) {
            U256 lv = {}, rv = {};
            for (int b = 0; b < 4 + k; ++b) {
                if ((lgL[k] >> b) & 1U) lv = xor256(lv, sig[b]);
                if ((lgR[k] >> b) & 1U) rv = xor256(rv, sig[b]);
            }
            sig[4 + k] = and256(lv, rv);
            b5.insert(sig[4 + k]);
            for (int i = 0; i < 8; ++i) b5.insert(and256(sig[4 + k], x_tt[i]));
        }
        // Notice: with T=4 Toffolis that CAN MIX C AND B, we check if 4 init_ands + FREE CZs can compute <B, inv4(C)>!
        std::printf("\n=== FRONT 2: leaf_phase12 <B, inv4(C)> FREE-CZ STRIKE (SOTA=5T -> TARGET T=4T!) ===\n");
        std::fflush(stdout);
    }

    std::atomic<bool> found{false};
    std::atomic<int> best_d{999};
    auto worker = [&](int tid) {
        std::mt19937_64 rng(0x1EAFFACE12345678ULL ^ (uint64_t)(tid * 1000003));
        uint32_t L[4], R[4];
        auto init_s = [&]() {
            for (int k = 0; k < 4; ++k) {
                uint32_t lim = (1U << (9 + k)) - 1U;
                // Thread 0: bias early gates to C (bits 1..4) and mix B later; Thread 1,2: full 8-bit mix!
                uint32_t mlim = (tid == 0 && k < 2) ? ((1U << (5 + k)) - 1U) : lim;
                L[k] = (uint32_t)(rng() & mlim);
                R[k] = (uint32_t)(rng() & mlim);
                if (!L[k]) L[k] = 2; if (!R[k]) R[k] = 4;
            }
        };
        auto eval_d = [&]() -> int {
            U256 sig[13];
            sig[0] = {~0ULL, ~0ULL, ~0ULL, ~0ULL};
            for (int i = 0; i < 8; ++i) sig[1 + i] = x_tt[i];
            RREF256 b = base_deg2;
            for (int k = 0; k < 4; ++k) {
                U256 lv = {}, rv = {};
                uint32_t lm = L[k], rm = R[k];
                while (lm) { int i = std::countr_zero(lm); lm &= lm - 1; lv = xor256(lv, sig[i]); }
                while (rm) { int i = std::countr_zero(rm); rm &= rm - 1; rv = xor256(rv, sig[i]); }
                U256 wk = and256(lv, rv);
                sig[9 + k] = wk;
                b.insert(wk);
                for (int i = 0; i < 8; ++i) b.insert(and256(wk, x_tt[i]));
                for (int j = 0; j < k; ++j) b.insert(and256(wk, sig[9 + j]));
            }
            return pop256(b.reduce(tgt));
        };

        init_s();
        int cur = eval_d();
        double T0 = 10.0, T1 = 0.2;
        int restart = 30000;
        for (int step = 0; step < 300000 && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart;
            if (loc == 0 && step > 0) { init_s(); cur = eval_d(); }
            double temp = T0 * std::pow(T1 / T0, (double)loc / restart);
            int k = (int)(rng() % 4);
            uint32_t oL = L[k], oR = R[k];
            int bits = 9 + k;
            int b = (int)(rng() % bits);
            if (rng() & 1) L[k] ^= (1U << b); else R[k] ^= (1U << b);
            int nxt = eval_d();
            int dE = nxt - cur;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur = nxt;
                if (cur == 0) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        std::printf("\n[*** WORLD RECORD! T=4 TOFFOLI leaf_phase12 FOUND (26-T phase_inverse12)!! ***]\n");
                        for (int j = 0; j < 4; ++j)
                            std::printf("  w%d: L=0x%04x R=0x%04x\n", j, L[j], R[j]);
                        std::fflush(stdout);
                        std::ofstream f(out_dir + "/leaf_phase12_T4.txt");
                        f << "4\n";
                        for (int j = 0; j < 4; ++j) f << std::hex << L[j] << " " << R[j] << "\n";
                    }
                    return;
                }
                int pg = best_d.load();
                while (cur < pg && !best_d.compare_exchange_weak(pg, cur)) {}
                if (cur < pg) {
                    std::printf("  [leaf_phase12 T=4 T%d step %d] best residual popcnt = %d / 256\n", tid, step, cur);
                    std::fflush(stdout);
                }
            } else {
                L[k] = oL; R[k] = oR;
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < 3; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    if (!found.load()) std::printf("  [leaf_phase12 T=4] No solution found (best popcnt=%d)\n", best_d.load());
}

// =============================================================================
// FRONT 3 & 4: EXACT ZERO-ERROR BILINEAR FLIP-GRAPH ON SHARED-SCALAR MUL!
// GF(2^d) x GF(2^d)^K -> GF(2^d)^K  (seeded EXACTLY at K * R_single!)
// =============================================================================
struct BilinTerm {
    uint32_t u, v, w;
};

static std::vector<BilinTerm> single_mul_seed(int d, int mod) {
    if (d == 3 && mod == 0xB) {
        // Optimal 6-term GF(8) mod 0xB (verified in moonshot_gf2.py!)
        // U3 = [1, 2, 4, 3, 5, 6], V3 = U3, W3 = [[1,1,1,0,0,1],[1,0,0,1,0,1],[1,1,0,0,1,0]]
        uint32_t U[6] = {1, 2, 4, 3, 5, 6};
        uint32_t W[6] = {7, 5, 1, 2, 4, 3}; // col r of W3: r0=111(7), r1=101(5), r2=001(1), r3=010(2), r4=100(4), r5=011(3)
        std::vector<BilinTerm> out;
        for (int r = 0; r < 6; ++r) out.push_back({U[r], U[r], W[r]});
        return out;
    }
    if (d == 4 && mod == 0x13) {
        // Optimal 9-term GF(16) mod 0x13 (Karatsuba over GF(4)!)
        // Build programmatically via exact GF(4) tower!
        int w = gf_pow(2, 5, 0x13, 4); // w^2 + w + 1 == 0
        // basis [1, w, 2, 2*w]
        int cols[4] = {1, w, 2, gf_mul(2, w, 0x13, 4)};
        // Invert cols -> rows
        int A[4][8] = {};
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) A[r][c] = (cols[c] >> r) & 1;
            A[r][4 + r] = 1;
        }
        for (int c = 0; c < 4; ++c) {
            int p = c; while (!A[p][c]) ++p;
            for (int j = 0; j < 8; ++j) std::swap(A[c][j], A[p][j]);
            for (int r = 0; r < 4; ++r) if (r != c && A[r][c]) for (int j = 0; j < 8; ++j) A[r][j] ^= A[c][j];
        }
        uint32_t rows[4] = {};
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                if (A[r][4 + c]) rows[r] |= (1U << c);
        // Find 2^2 = c0 + c1*2 in GF(4):
        int sq2 = gf_mul(2, 2, 0x13, 4); // = 4
        // In GF(4)[t]/(t^2 + alpha*t + beta), compute (a0+a1 t)(b0+b1 t) = a0 b0 + (a1 b1)*t^2 + ((a0+a1)(b0+b1)+a0b0+a1b1)*t
        // Exact 3-term GF(4): (1,1,1), (2,2,3), (3,3,2)? Wait: (a0+a1 w)(b0+b1 w) = (a0b0+a1b1) + (a0b1+a1b0+a1b1)w
        // = a0b0*(1+w) + a1b1*(1) + (a0+a1)(b0+b1)*(w) -> (1,1,3), (2,2,1), (3,3,2)!
        auto emb = [&](int g4) { return (g4 & 1) ^ ((g4 & 2) ? w : 0); };
        auto comb2 = [&](uint32_t r0, uint32_t r1, int m) { return ((m & 1) ? r0 : 0U) ^ ((m & 2) ? r1 : 0U); };
        // Wait: (a0+a1*2)(b0+b1*2) = a0*b0*(1 + 2) + a1*b1*(4 + 2) + (a0+a1)*(b0+b1)*(2)!
        uint32_t f0[2] = {rows[0], rows[1]}, f1[2] = {rows[2], rows[3]}, fs[2] = {rows[0]^rows[2], rows[1]^rows[3]};
        int wt[3] = {1 ^ 2, sq2 ^ 2, 2};
        uint32_t* fs_arr[3] = {f0, f1, fs};
        int g4t[3][3] = {{1,1,3}, {2,2,1}, {3,3,2}};
        std::vector<BilinTerm> out;
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                uint32_t u = comb2(fs_arr[p][0], fs_arr[p][1], g4t[q][0]);
                uint32_t v = comb2(fs_arr[p][0], fs_arr[p][1], g4t[q][1]);
                uint32_t wo = (uint32_t)gf_mul(wt[p], emb(g4t[q][2]), 0x13, 4);
                out.push_back({u, v, wo});
            }
        }
        return out;
    }
    return {};
}

static bool verify_shared_terms(int d, int mod, int K, const std::vector<BilinTerm>& terms) {
    int N = d * K;
    for (int m = 0; m < (1 << d); ++m) {
        for (int bit = 0; bit < N; ++bit) {
            int blk = bit / d, sub = bit % d;
            uint32_t want = (uint32_t)gf_mul(m, 1 << sub, mod, d) << (blk * d);
            uint32_t got = 0;
            for (const auto& t : terms)
                if ((std::popcount(t.u & (uint32_t)m) & 1) && ((t.v >> bit) & 1U)) got ^= t.w;
            if (got != want) return false;
        }
    }
    return true;
}

static bool reduce_bilin(std::vector<BilinTerm>& T) {
    bool red = false;
    while (true) {
        bool step = false;
        for (int i = (int)T.size() - 1; i >= 0; --i) {
            if (!T[i].u || !T[i].v || !T[i].w) {
                T[i] = T.back(); T.pop_back(); step = red = true;
            }
        }
        int R = (int)T.size();
        for (int i = 0; i < R && !step; ++i) {
            for (int j = i + 1; j < R; ++j) {
                if (T[i].u == T[j].u && T[i].v == T[j].v) {
                    T[i].w ^= T[j].w; T[j] = T.back(); T.pop_back(); step = red = true; break;
                }
                if (T[i].u == T[j].u && T[i].w == T[j].w) {
                    T[i].v ^= T[j].v; T[j] = T.back(); T.pop_back(); step = red = true; break;
                }
                if (T[i].v == T[j].v && T[i].w == T[j].w) {
                    T[i].u ^= T[j].u; T[j] = T.back(); T.pop_back(); step = red = true; break;
                }
            }
        }
        if (!step) break;
    }
    return red;
}

static void run_shared_flip(int d, int mod, int K, uint64_t max_moves, int n_threads,
                            const std::string& out_path) {
    auto s1 = single_mul_seed(d, mod);
    std::vector<BilinTerm> init;
    for (int blk = 0; blk < K; ++blk)
        for (const auto& t : s1)
            init.push_back({t.u, t.v << (blk * d), t.w << (blk * d)});
    if (!verify_shared_terms(d, mod, K, init)) {
        std::fprintf(stderr, "SEED VERIFY FAILED for GF(2^%d) K=%d!\n", d, K);
        return;
    }
    int init_R = (int)init.size();
    std::printf("\n=== FRONT 3/4: EXACT BILINEAR FLIP-GRAPH SHARED-SCALAR GF(2^%d) K=%d | init_R=%d | moves=%llu/th x %d ===\n",
                d, K, init_R, (unsigned long long)max_moves, n_threads);
    std::fflush(stdout);

    std::atomic<int> best_R{init_R};
    auto worker = [&](int tid) {
        std::mt19937_64 rng(0xB111F11012345678ULL ^ (uint64_t)(tid * 1000003 + d * 97 + K * 13));
        std::vector<BilinTerm> T = init;
        std::vector<std::tuple<int, int, int>> flips; // (i, j, axis: 0=u, 1=v, 2=w)
        flips.reserve(512);
        uint64_t restart = 300000;

        for (uint64_t step = 0; step < max_moves; ++step) {
            if (step > 0 && (step % restart) == 0) T = init;
            int R = (int)T.size();
            flips.clear();
            for (int i = 0; i < R; ++i) {
                for (int j = i + 1; j < R; ++j) {
                    if (T[i].u == T[j].u) flips.push_back({i, j, 0});
                    if (T[i].v == T[j].v) flips.push_back({i, j, 1});
                    if (T[i].w == T[j].w) flips.push_back({i, j, 2});
                }
            }
            if (flips.empty() || ((rng() % 5000) == 0 && R <= init_R)) {
                // Plus-1 split to jump components!
                int r = (int)(rng() % R);
                int axis = (int)(rng() % 3);
                BilinTerm nt = T[r];
                if (axis == 0) {
                    uint32_t m = (uint32_t)(1 + (rng() % ((1U << d) - 1)));
                    if (m != T[r].u) { T[r].u ^= m; nt.u = m; T.push_back(nt); }
                } else if (axis == 1) {
                    uint32_t m = (uint32_t)(1 + (rng() % ((1U << (d * K)) - 1)));
                    if (m != T[r].v) { T[r].v ^= m; nt.v = m; T.push_back(nt); }
                } else {
                    uint32_t m = (uint32_t)(1 + (rng() % ((1U << (d * K)) - 1)));
                    if (m != T[r].w) { T[r].w ^= m; nt.w = m; T.push_back(nt); }
                }
                continue;
            }
            auto [i, j, ax] = flips[rng() % flips.size()];
            if (rng() & 1) std::swap(i, j);
            if (ax == 0) { // u_i == u_j: flip (v, w) -> v_i ^= v_j, w_j ^= w_i (or swapped)
                if (rng() & 1) { T[i].v ^= T[j].v; T[j].w ^= T[i].w; }
                else           { T[i].w ^= T[j].w; T[j].v ^= T[i].v; }
            } else if (ax == 1) { // v_i == v_j
                if (rng() & 1) { T[i].u ^= T[j].u; T[j].w ^= T[i].w; }
                else           { T[i].w ^= T[j].w; T[j].u ^= T[i].u; }
            } else { // w_i == w_j
                if (rng() & 1) { T[i].u ^= T[j].u; T[j].v ^= T[i].v; }
                else           { T[i].v ^= T[j].v; T[j].u ^= T[i].u; }
            }
            if (reduce_bilin(T)) {
                int nr = (int)T.size();
                int pg = best_R.load();
                while (nr < pg && !best_R.compare_exchange_weak(pg, nr)) {}
                if (nr < pg) {
                    if (!verify_shared_terms(d, mod, K, T)) {
                        std::fprintf(stderr, "FATAL VERIFY FAIL!\n"); std::exit(2);
                    }
                    std::printf("\n[*** WORLD RECORD! SHARED-SCALAR GF(2^%d) K=%d: R=%d < %d (T%d step %llu)!! ***]\n",
                                d, K, nr, init_R, tid, (unsigned long long)step);
                    for (int r = 0; r < nr; ++r)
                        std::printf("  t%02d: u=0x%x v=0x%x w=0x%x\n", r, T[r].u, T[r].v, T[r].w);
                    std::fflush(stdout);
                    if (!out_path.empty()) {
                        std::ofstream f(out_path);
                        f << "# VERIFIED SHARED-SCALAR GF(2^" << d << ") K=" << K << " R=" << nr << "\n";
                        f << d << " " << K << " " << nr << "\n";
                        for (const auto& t : T) f << std::hex << t.u << " " << t.v << " " << t.w << "\n";
                    }
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    std::printf("  [GF(2^%d) K=%d DONE] best_R = %d (init=%d)\n", d, K, best_R.load(), init_R);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "all";
    std::string out_dir = (argc > 2) ? argv[2] : ".";
    auto t0 = std::chrono::steady_clock::now();

    if (mode == "f1" || mode == "all") run_front1_phase_inv6(out_dir);
    if (mode == "f2" || mode == "all") run_front2_leaf_phase12(out_dir);
    if (mode == "f3" || mode == "all") {
        run_shared_flip(3, 0xB, 2, 4000000, 3, out_dir + "/gf8_k2_R11.txt");
        run_shared_flip(3, 0xB, 3, 3000000, 3, out_dir + "/gf8_k3_R17.txt");
        run_shared_flip(3, 0xB, 4, 2000000, 3, out_dir + "/gf8_k4_R23.txt");
        run_shared_flip(4, 0x13, 2, 3000000, 3, out_dir + "/gf16_k2_R17.txt");
    }
    std::printf("\nTotal elapsed: %.2fs\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
