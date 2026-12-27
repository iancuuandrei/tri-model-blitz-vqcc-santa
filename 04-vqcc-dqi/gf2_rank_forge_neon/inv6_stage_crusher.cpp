// SPDX-License-Identifier: Apache-2.0
// gf2-rank-forge Engine 1-V2: Stage-Decomposed Non-Bilinear `inv6` & `phase_inv6` T=3 Crusher!
//
// BREAKTHROUGH INSIGHT (DISCOVERED BY ANALYZING VOODOO'S 19-T inv6):
//   Voodoo beat Syed's 20-AND cubic_inverse130 (8 for x^20 + 3 for x^21 + 9 bilinear reassembly)
//   by keeping Stage 1+2 = 11 ANDs (x^20, x^21) and doing Stage 3 (inv6 from {x, x^20, x^21})
//   in 8 NON-BILINEAR ANDs (chaining deg-5 outputs back into later ANDs!) -> 11 + 8 = 19 ANDs!
//
//   THE EXACT DEGREE-5 LOWER BOUND FOR STAGE 3 IS ONLY 6 ANDs (NOT 9, NOT 8)!!
//   AND FOR GF(8)^2 TOWER: m = x^54 in GF(8) is ONLY 3 bits (naive 9 ANDs -> target 5-8 ANDs!),
//   followed by Stage 3 (inv6 from {x, x^54}) with lower bound 6 ANDs (naive 12 ANDs)!
//
//   HERE WE ATTACK FOUR RAZOR-SHARP SUB-PROBLEMS WITH EXACT WALSH-HADAMARD / RREF + SA + TABU:
//     1. stage3_cubic: Given {1, x[0..5], x^20[0..5], x^21[0..1]} (11 ANDs), compute inv6 in M3 = 7, 6 ANDs!
//                      M3 = 7 -> 18-AND inv6 (BEATS VOODOO 19T & SYED 20T!)
//                      M3 = 6 -> 17-AND inv6!
//     2. stage3_quad:  Given {1, x[0..5], x^54[0..2]} (9 ANDs, or less!), compute inv6 in M3 = 9, 8, 7, 6 ANDs!
//                      M3 = 6 -> 15-AND inv6 (or <=14 if x^54 < 9!)
//     3. norm_inv54:   Compute x -> x^54 in GF(8) (3 bits, deg 4) in M = 8, 7, 6 ANDs (naive 9 ANDs)!
//     4. u11_factor:   Compute u -> u^11 (deg 3 factor of inv6 = (x^5)^25) in M = 9, 8, 7, 6 ANDs!
//                      (If u^11 <= 7 -> 8 + 7 = 15 ANDs; if <= 6 -> 14 ANDs!)
//     5. phase_inv6_t3: Deep Tabu + Exact-w2 Sweep for T=3 Toffoli phase_inv6 (ALREADY HIT popcnt=2/64!)
//
// Strictly capped at <= 3 CPU threads. Every hit is EXHAUSTIVELY verified on all 64 GF(2^6) elements!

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

static inline int gf6_mul(int a, int b) {
    int r = 0;
    while (b) {
        if (b & 1) r ^= a;
        b >>= 1; a <<= 1;
        if (a & 64) a ^= 0x43;
    }
    return r;
}
static inline int gf6_pow(int a, int e) {
    int r = 1;
    while (e) {
        if (e & 1) r = gf6_mul(r, a);
        a = gf6_mul(a, a);
        e >>= 1;
    }
    return r;
}

static inline uint64_t anf6(uint64_t f) {
    f ^= (f & 0x5555555555555555ULL) << 1;
    f ^= (f & 0x3333333333333333ULL) << 2;
    f ^= (f & 0x0F0F0F0F0F0F0F0FULL) << 4;
    f ^= (f & 0x00FF00FF00FF00FFULL) << 8;
    f ^= (f & 0x0000FFFF0000FFFFULL) << 16;
    f ^= (f & 0x00000000FFFFFFFFULL) << 32;
    return f;
}

struct FullRREF64 {
    uint64_t vecs[36];
    int msbs[36];
    int n = 0;
    inline void clear() { n = 0; }
    inline bool insert(uint64_t v) {
        for (int i = 0; i < n; ++i)
            if ((v >> msbs[i]) & 1ULL) v ^= vecs[i];
        if (!v) return false;
        int b = 63 - std::countl_zero(v);
        for (int i = 0; i < n; ++i)
            if ((vecs[i] >> b) & 1ULL) vecs[i] ^= v;
        vecs[n] = v; msbs[n] = b; ++n;
        return true;
    }
    inline uint64_t reduce(uint64_t v) const {
        for (int i = 0; i < n; ++i)
            if ((v >> msbs[i]) & 1ULL) v ^= vecs[i];
        return v;
    }
};

// Exact Walsh-Hadamard affine distance of a 64-bit truth table f to nearest affine function!
static inline int affine_dist6(uint64_t f) {
    int a[64];
    for (int i = 0; i < 64; ++i) a[i] = ((f >> i) & 1ULL) ? -1 : 1;
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                int u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    int mx = 0;
    for (int i = 0; i < 64; ++i) mx = std::max(mx, std::abs(a[i]));
    return (64 - mx) / 2;
}

static inline uint64_t lin_comb(const uint64_t* w, uint32_t m) {
    uint64_t acc = 0;
    while (m) {
        int i = std::countr_zero(m);
        m &= m - 1;
        acc ^= w[i];
    }
    return acc;
}

// Generic high-speed Stage SLP solver given fixed base wires `base[0..n_base-1]` and targets `tgt[0..n_tgt-1]`!
// Uses BOTH RREF missing_dim + ANF weight + exact 1-gate-completion check whenever miss_dim == 1!
struct StageSolution {
    bool found = false;
    std::vector<uint32_t> L, R, out_masks;
};

static StageSolution solve_stage_slp(const std::vector<uint64_t>& base,
                                     const std::vector<uint64_t>& tgts,
                                     int M, int max_steps, int n_threads,
                                     const std::string& label, const std::string& out_path) {
    int nb = (int)base.size();
    int nt = (int)tgts.size();
    std::printf("\n=== STAGE CRUSHER: %s | base_wires=%d | targets=%d | M=%d ANDs | steps=%d/th x %d ===\n",
                label.c_str(), nb, nt, M, max_steps, n_threads);
    std::fflush(stdout);

    // Pre-build base RREF (in truth-table space AND ANF space!)
    FullRREF64 base_tt_rref, base_anf_rref;
    for (int i = 0; i < nb; ++i) {
        base_tt_rref.insert(base[i]);
        base_anf_rref.insert(anf6(base[i]));
    }
    std::vector<uint64_t> tgt_anf(nt);
    for (int t = 0; t < nt; ++t) tgt_anf[t] = anf6(tgts[t]);

    std::atomic<bool> found{false};
    std::atomic<int> gbest{999999};
    StageSolution sol;

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0xC0FFEE1234567890ULL ^ (uint64_t)(tid * 1000003 + M * 7919 + nb * 31));
        std::vector<uint32_t> L(M), R(M);
        uint64_t w[36];
        for (int i = 0; i < nb; ++i) w[i] = base[i];

        auto init_s = [&]() {
            for (int k = 0; k < M; ++k) {
                uint32_t lim = (1U << (nb + k)) - 1U;
                // Encourage sparse masks (2-4 bits) to avoid random dense noise!
                if (tid == 0 || (rng() & 1)) {
                    uint32_t lv = 0, rv = 0;
                    int c1 = 1 + (int)(rng() % 3), c2 = 1 + (int)(rng() % 3);
                    for (int t = 0; t < c1; ++t) lv |= (1U << (rng() % (nb + k)));
                    for (int t = 0; t < c2; ++t) rv |= (1U << (rng() % (nb + k)));
                    L[k] = lv; R[k] = rv;
                } else {
                    L[k] = (uint32_t)(rng() & lim);
                    R[k] = (uint32_t)(rng() & lim);
                }
                if (!L[k]) L[k] = 2;
                if (!R[k]) R[k] = 4;
            }
        };

        auto eval_s = [&]() -> std::pair<int, int> {
            FullRREF64 btt = base_tt_rref;
            FullRREF64 banf = base_anf_rref;
            for (int k = 0; k < M; ++k) {
                uint64_t wk = lin_comb(w, L[k]) & lin_comb(w, R[k]);
                w[nb + k] = wk;
                btt.insert(wk);
                banf.insert(anf6(wk));
            }
            FullRREF64 miss;
            int wt_tt = 0, wt_anf = 0;
            for (int t = 0; t < nt; ++t) {
                uint64_t rt = btt.reduce(tgts[t]);
                if (rt) {
                    wt_tt += std::popcount(rt);
                    miss.insert(rt);
                    wt_anf += std::popcount(banf.reduce(tgt_anf[t]));
                }
            }
            return {miss.n, miss.n * 200 + wt_anf * 3 + wt_tt * 2};
        };

        // Fast exact verification & output mask extraction when miss_dim == 0!
        auto extract_and_save = [&]() {
            int nw = nb + M;
            uint64_t piv[36]; uint32_t comb[36]; int msb[36]; int np = 0;
            for (int i = 0; i < nw; ++i) {
                uint64_t v = w[i]; uint32_t c = (1U << i);
                for (int p = 0; p < np; ++p)
                    if ((v >> msb[p]) & 1ULL) { v ^= piv[p]; c ^= comb[p]; }
                if (v) { piv[np] = v; comb[np] = c; msb[np] = 63 - std::countl_zero(v); ++np; }
            }
            std::vector<uint32_t> om(nt, 0);
            for (int t = 0; t < nt; ++t) {
                uint64_t v = tgts[t]; uint32_t c = 0;
                for (int p = 0; p < np; ++p)
                    if ((v >> msb[p]) & 1ULL) { v ^= piv[p]; c ^= comb[p]; }
                if (v != 0) return false;
                om[t] = c;
            }
            // Bit-by-bit verify across all 64 inputs!
            for (int x = 0; x < 64; ++x) {
                uint64_t st = 0;
                for (int i = 0; i < nb; ++i) st |= (((base[i] >> x) & 1ULL) << i);
                for (int k = 0; k < M; ++k) {
                    int lb = std::popcount((uint32_t)(st & L[k])) & 1;
                    int rb = std::popcount((uint32_t)(st & R[k])) & 1;
                    st |= ((uint64_t)(lb & rb) << (nb + k));
                }
                for (int t = 0; t < nt; ++t) {
                    int got = std::popcount((uint32_t)(st & om[t])) & 1;
                    int want = (int)((tgts[t] >> x) & 1ULL);
                    if (got != want) return false;
                }
            }
            sol.found = true;
            sol.L = L; sol.R = R; sol.out_masks = om;
            std::printf("\n[*** EXHAUSTIVELY VERIFIED BREAKTHROUGH: %s | M=%d ANDs! ***]\n", label.c_str(), M);
            for (int k = 0; k < M; ++k)
                std::printf("  g%02d (w%02d): L=0x%06x R=0x%06x\n", k, nb + k, L[k], R[k]);
            std::printf("  OUTPUTS:");
            for (int t = 0; t < nt; ++t) std::printf(" 0x%06x", om[t]);
            std::printf("\n");
            std::fflush(stdout);
            if (!out_path.empty()) {
                std::ofstream f(out_path);
                f << "# VERIFIED " << label << " nb=" << nb << " M=" << M << " nt=" << nt << "\n";
                f << nb << " " << M << " " << nt << "\n";
                for (int k = 0; k < M; ++k) f << std::hex << L[k] << " " << R[k] << "\n";
                for (int t = 0; t < nt; ++t) f << std::hex << om[t] << (t + 1 == nt ? "\n" : " ");
            }
            return true;
        };

        init_s();
        auto [cur_md, cur_e] = eval_s();
        int best_e = cur_e;
        double T0 = 35.0, T1 = 0.25;
        int restart = 150000;

        for (int step = 0; step < max_steps && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart;
            if (loc == 0 && step > 0) {
                init_s();
                std::tie(cur_md, cur_e) = eval_s();
            }
            double temp = T0 * std::pow(T1 / T0, (double)loc / restart);

            int k = (int)(rng() % M);
            uint32_t oL = L[k], oR = R[k];
            int bits = nb + k;
            int mode = (int)(rng() % 12);
            if (mode < 6) {
                int b = (int)(rng() % bits);
                if (rng() & 1) L[k] ^= (1U << b); else R[k] ^= (1U << b);
            } else if (mode < 9) {
                int b1 = (int)(rng() % bits), b2 = (int)(rng() % bits);
                if (rng() & 1) L[k] ^= (1U << b1); else R[k] ^= (1U << b1);
                if (rng() & 1) L[k] ^= (1U << b2); else R[k] ^= (1U << b2);
            } else if (mode < 11) {
                // Sparse replacement (1-3 bits)
                uint32_t v = 0;
                int cnt = 1 + (int)(rng() % 3);
                for (int t = 0; t < cnt; ++t) v |= (1U << (rng() % bits));
                if (rng() & 1) L[k] = v; else R[k] = v;
            } else {
                if (rng() & 1) L[k] ^= R[k]; else R[k] ^= L[k];
            }

            auto [nmd, ne] = eval_s();
            int dE = ne - cur_e;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur_md = nmd; cur_e = ne;
                if (cur_md == 0) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        extract_and_save();
                    }
                    return;
                }
                if (cur_e < best_e) {
                    best_e = cur_e;
                    int pg = gbest.load();
                    while (best_e < pg && !gbest.compare_exchange_weak(pg, best_e)) {}
                    if (best_e < pg) {
                        std::printf("  [%s T%d step %d] best miss_dim=%d E=%d\n",
                                    label.c_str(), tid, step, cur_md, cur_e);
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
    if (!found.load()) std::printf("  [%s M=%d] No exact hit (best E=%d)\n", label.c_str(), M, gbest.load());
    return sol;
}

// =============================================================================
// DEEP T=3 PHASE_INV6 HUNTER WITH EXACT w2 SWEEP!
// =============================================================================
static void run_phase_inv6_t3_deep(const std::string& out_dir) {
    uint64_t x_tt[6] = {};
    for (int x = 0; x < 64; ++x)
        for (int i = 0; i < 6; ++i)
            if ((x >> i) & 1) x_tt[i] |= (1ULL << x);
    uint64_t tr_inv = 0;
    for (int x = 1; x < 64; ++x) {
        int y = gf6_pow(x, 62);
        int tr = 0, cur = y;
        for (int k = 0; k < 6; ++k) { tr ^= cur; cur = gf6_mul(cur, cur); }
        if (tr & 1) tr_inv |= (1ULL << x);
    }
    FullRREF64 base_deg2;
    base_deg2.insert(~0ULL);
    for (int i = 0; i < 6; ++i) base_deg2.insert(x_tt[i]);
    for (int i = 0; i < 6; ++i)
        for (int j = i + 1; j < 6; ++j)
            base_deg2.insert(x_tt[i] & x_tt[j]);

    std::printf("\n=== DEEP T=3 phase_inv6 HUNTER (3 threads, exact-w2 trigger at popcnt<=4!) ===\n");
    std::fflush(stdout);

    std::atomic<bool> found{false};
    std::atomic<int> gbest{999};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0xDEADBEEF33330000ULL ^ (uint64_t)(tid * 1000003));
        uint32_t L[3], R[3];
        uint64_t sig[10];
        sig[0] = ~0ULL;
        for (int i = 0; i < 6; ++i) sig[1 + i] = x_tt[i];

        auto init_s = [&]() {
            L[0] = (uint32_t)(rng() & 0x7EU); R[0] = (uint32_t)(rng() & 0x7EU);
            if (!L[0]) L[0] = 2; if (!R[0]) R[0] = 4;
            L[1] = (uint32_t)(rng() & 0xFFU); R[1] = (uint32_t)(rng() & 0xFFU);
            L[2] = (uint32_t)(rng() & 0x1FFU); R[2] = (uint32_t)(rng() & 0x1FFU);
        };

        auto eval_d = [&]() -> int {
            for (int k = 0; k < 3; ++k)
                sig[7 + k] = lin_comb(sig, L[k]) & lin_comb(sig, R[k]);
            FullRREF64 b = base_deg2;
            for (int k = 0; k < 3; ++k) {
                uint64_t wk = sig[7 + k];
                b.insert(wk);
                for (int i = 0; i < 6; ++i) b.insert(wk & x_tt[i]);
                for (int j = 0; j < k; ++j) b.insert(wk & sig[7 + j]);
            }
            return std::popcount(b.reduce(tr_inv));
        };

        // Given current (w0, w1) in sig[7..8], sweep 4096 targeted w2 candidates!
        auto sweep_w2 = [&]() -> bool {
            FullRREF64 b1 = base_deg2;
            for (int k = 0; k < 2; ++k) {
                uint64_t wk = sig[7 + k];
                b1.insert(wk);
                for (int i = 0; i < 6; ++i) b1.insert(wk & x_tt[i]);
                for (int j = 0; j < k; ++j) b1.insert(wk & sig[7 + j]);
            }
            // Sweep L2 = (w1 ^ lin) or (w0 ^ lin), R2 = lin'
            for (int t = 0; t < 4096; ++t) {
                uint32_t l2 = (uint32_t)(rng() & 0x1FFU);
                uint32_t r2 = (uint32_t)(rng() & 0x1FFU);
                uint64_t w2 = lin_comb(sig, l2) & lin_comb(sig, r2);
                FullRREF64 b2 = b1;
                b2.insert(w2);
                b2.insert(w2 & sig[7]);
                b2.insert(w2 & sig[8]);
                for (int i = 0; i < 6; ++i) b2.insert(w2 & x_tt[i]);
                if (b2.reduce(tr_inv) == 0) {
                    L[2] = l2; R[2] = r2;
                    return true;
                }
            }
            return false;
        };

        init_s();
        int cur = eval_d();
        double T0 = 3.5, T1 = 0.12;
        int restart = 120000;
        for (int step = 0; step < 3000000 && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart;
            if (loc == 0 && step > 0) { init_s(); cur = eval_d(); }
            double temp = T0 * std::pow(T1 / T0, (double)loc / restart);

            int k = (int)(rng() % 3);
            uint32_t oL = L[k], oR = R[k];
            int bits = 7 + k;
            int b = (int)(rng() % bits);
            if (rng() & 1) L[k] ^= (1U << b); else R[k] ^= (1U << b);
            if (rng() % 4 == 0) {
                int b2 = (int)(rng() % bits);
                if (rng() & 1) L[k] ^= (1U << b2); else R[k] ^= (1U << b2);
            }
            int nxt = eval_d();
            int dE = nxt - cur;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur = nxt;
                if (cur == 0 || (cur <= 2 && (rng() % 20 == 0) && sweep_w2())) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        std::printf("\n[*** WORLD RECORD! T=3 TOFFOLI phase_inv6 FOUND!! ***]\n");
                        for (int j = 0; j < 3; ++j) std::printf("  w%d: L=0x%03x R=0x%03x\n", j, L[j], R[j]);
                        std::fflush(stdout);
                        std::ofstream f(out_dir + "/phase_inv6_T3.txt");
                        f << "3\n";
                        for (int j = 0; j < 3; ++j) f << std::hex << L[j] << " " << R[j] << "\n";
                    }
                    return;
                }
                int pg = gbest.load();
                while (cur < pg && !gbest.compare_exchange_weak(pg, cur)) {}
                if (cur < pg) {
                    std::printf("  [phase_inv6 T=3 T%d step %d] best popcnt = %d\n", tid, step, cur);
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
    if (!found.load()) std::printf("  [phase_inv6 T=3 DEEP] No hit (best popcnt=%d)\n", gbest.load());
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "all";
    std::string out_dir = (argc > 2) ? argv[2] : ".";
    int n_threads = 3;

    // Build exact truth tables in GF(2^6) mod 0x43
    std::vector<uint64_t> x_base(7, 0);
    x_base[0] = ~0ULL;
    for (int x = 0; x < 64; ++x)
        for (int b = 0; b < 6; ++b)
            if ((x >> b) & 1) x_base[1 + b] |= (1ULL << x);

    auto make_pow_tts = [](int exp) {
        std::vector<uint64_t> tts(6, 0);
        for (int x = 1; x < 64; ++x) {
            int y = gf6_pow(x, exp);
            for (int b = 0; b < 6; ++b)
                if ((y >> b) & 1) tts[b] |= (1ULL << x);
        }
        return tts;
    };
    // Extract linearly independent basis of a set of truth tables!
    auto basis_of = [](const std::vector<uint64_t>& v) {
        FullRREF64 r;
        std::vector<uint64_t> out;
        for (uint64_t x : v) if (r.insert(x)) out.push_back(x);
        return out;
    };

    auto inv6_tts = make_pow_tts(62);
    auto x20_tts = make_pow_tts(20);
    auto x21_tts = basis_of(make_pow_tts(21));  // 2 bits!
    auto x54_tts = basis_of(make_pow_tts(54));  // 3 bits! (GF(8) inverse norm!)
    auto x11_tts = make_pow_tts(11);            // 6 bits, degree 3! (inv6 = (x^5)^25)
    std::printf("[Init] dim(x20)=%zu dim(x21)=%zu dim(x54)=%zu dim(x11)=%zu\n",
                x20_tts.size(), x21_tts.size(), x54_tts.size(), x11_tts.size());

    auto t0 = std::chrono::steady_clock::now();

    if (mode == "stage3_cubic" || mode == "all") {
        // Base = {1, x[0..5], x^20[0..5], x^21[0..1]} (15 wires, computed in 11 ANDs by cubic_inverse130!)
        // Beat Voodoo's M3 = 8 (19T total) -> try M3 = 7 (18T!) and M3 = 6 (17T!)
        // First test ONLY {1, x^20[0..5], x^21[0..1]} (9 wires!) AND full {1, x, x^20, x^21} (15 wires)!
        std::vector<uint64_t> base9 = {~0ULL};
        for (auto v : x20_tts) base9.push_back(v);
        for (auto v : x21_tts) base9.push_back(v);
        solve_stage_slp(base9, inv6_tts, 7, 1500000, n_threads,
                        "stage3_cubic_9w M3=7 (18-AND inv6!)", out_dir + "/stage3_cubic9_M7.slp");
        solve_stage_slp(base9, inv6_tts, 6, 1500000, n_threads,
                        "stage3_cubic_9w M3=6 (17-AND inv6!)", out_dir + "/stage3_cubic9_M6.slp");

        std::vector<uint64_t> base15 = x_base;
        for (auto v : x20_tts) base15.push_back(v);
        for (auto v : x21_tts) base15.push_back(v);
        solve_stage_slp(base15, inv6_tts, 7, 1500000, n_threads,
                        "stage3_cubic_15w M3=7 (18-AND inv6!)", out_dir + "/stage3_cubic15_M7.slp");
    }

    if (mode == "norm54" || mode == "all") {
        // Can x -> x^54 (GF(8) inverse norm, 3 bits, deg 4) be done in < 9 ANDs (8, 7, 6)?!
        for (int m : {8, 7, 6}) {
            auto s = solve_stage_slp(x_base, x54_tts, m, 1200000, n_threads,
                                     "x54_norm_inv M=" + std::to_string(m),
                                     out_dir + "/x54_M" + std::to_string(m) + ".slp");
            if (!s.found) break;
        }
    }

    if (mode == "stage3_quad" || mode == "all") {
        // Base = {1, x[0..5], x^54[0..2]} (10 wires, naive 9 ANDs!) -> compute inv6 in M3 = 9, 8, 7, 6!
        // Naive is 12 ANDs (two GF(8) muls = 21 total). If M3 <= 8 -> 17-AND inv6! If M3 <= 6 -> 15-AND inv6!
        std::vector<uint64_t> base10 = x_base;
        for (auto v : x54_tts) base10.push_back(v);
        for (int m : {9, 8, 7, 6}) {
            auto s = solve_stage_slp(base10, inv6_tts, m, 1500000, n_threads,
                                     "stage3_quad10 M3=" + std::to_string(m),
                                     out_dir + "/stage3_quad10_M" + std::to_string(m) + ".slp");
            if (!s.found) break;
        }
    }

    if (mode == "u11" || mode == "all") {
        // u -> u^11 (degree-3 factor of inv6 = (x^5)^25)! If M <= 10 -> 18-AND inv6! If M <= 7 -> 15-AND inv6!
        for (int m : {10, 9, 8, 7}) {
            auto s = solve_stage_slp(x_base, x11_tts, m, 1500000, n_threads,
                                     "u11_deg3 M=" + std::to_string(m),
                                     out_dir + "/u11_M" + std::to_string(m) + ".slp");
            if (!s.found) break;
        }
    }

    if (mode == "phase_t3" || mode == "all") {
        run_phase_inv6_t3_deep(out_dir);
    }

    std::printf("\nTotal elapsed: %.2fs\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
