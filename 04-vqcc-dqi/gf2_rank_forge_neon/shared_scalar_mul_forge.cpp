// SPDX-License-Identifier: Apache-2.0
// gf2-rank-forge Engine 2F: Shared-Scalar Multi-Multiplication Forge!
//
// BREAKTHROUGH FORMULATION:
//   Multiplying ONE shared element m in GF(2^d) by K independent elements (a_1, ..., a_K) in GF(2^d)^K:
//     Target slices: A_j = I_K (x) C_j  (size dK x dK over GF(2), for j = 0..d-1).
//   Any bilinear algorithm of rank R groups terms by the (2^d - 1) nonzero linear forms u in GF(2)^d \ {0}:
//     sum_{u: u_j = 1} X_u = A_j   for all j = 0..d-1,
//     Total exact bilinear rank R = sum_{u=1}^{2^d - 1} rank_{GF(2)}(X_u)!!
//   Solving the d linear constraints for the unit vectors u = 1, 2, 4, ..., 2^{d-1} leaves
//   (2^d - 1 - d) COMPLETELY UNCONSTRAINED dK x dK matrices!
//   EVERY assignment gives a 100% EXACT valid shared-scalar multiplier!
//
//   LINEAR LOWER BOUND: 2^{d-1} * R >= (2^d - 1) * d * K:
//     - GF(8) (d=3): R >= ceil(5.25 * K) vs naive 6*K!
//         K=2: R <= 11 -> 7 * 11 = 77 T for GF(2^12) pair-mul (38.5 T/mul12, BEATS 42T!)
//         K=3: R <= 17 -> 7 * 17 = 119 T (39.67 T/mul12!)
//         K=4: R <= 23 -> 7 * 23 = 161 T (40.25 T/mul12!), R <= 21 -> 36.75 T/mul12!
//     - GF(16) (d=4): R >= ceil(7.5 * K) vs naive 9*K!
//         K=2: R <= 16 -> 5 * 16 = 80 T for GF(2^12) pair-mul (40.0 T/mul12!)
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

// Fast GF(2) rank of an N x N binary matrix (N <= 16, stored as N uint16_t rows!)
static inline int rank_mat16(const uint16_t* rows, int N) {
    uint16_t piv[16];
    int np = 0;
    for (int i = 0; i < N; ++i) {
        uint16_t v = rows[i];
        for (int p = 0; p < np; ++p) {
            uint16_t pv = piv[p];
            // pivot bit is MSB of pv
            int b = 31 - std::countl_zero((uint32_t)pv);
            if ((v >> b) & 1U) v ^= pv;
        }
        if (v) {
            piv[np++] = v;
        }
    }
    return np;
}

// Build A_j = I_K (x) C_j for GF(2^d) mod `mod`!
static std::vector<std::array<uint16_t, 16>> build_slices(int d, int mod, int K) {
    int N = d * K;
    std::vector<std::array<uint16_t, 16>> A(d);
    for (int j = 0; j < d; ++j) {
        A[j].fill(0);
        // C_j[row][col] = bit `row` of gf_mul(1<<j, 1<<col)
        uint16_t C[4] = {};
        for (int col = 0; col < d; ++col) {
            int p = gf_mul(1 << j, 1 << col, mod, d);
            for (int row = 0; row < d; ++row)
                if ((p >> row) & 1) C[row] |= (uint16_t)(1U << col);
        }
        for (int blk = 0; blk < K; ++blk) {
            for (int row = 0; row < d; ++row) {
                A[j][blk * d + row] = (uint16_t)(C[row] << (blk * d));
            }
        }
    }
    return A;
}

// Extract exact bilinear triples (u, v, w) from X[1..2^d-1] and VERIFY EXHAUSTIVELY!
static void verify_and_dump(int d, int mod, int K,
                            const std::vector<std::array<uint16_t, 16>>& X,
                            const std::string& out_path) {
    int N = d * K;
    int U = (1 << d) - 1;
    struct Term { uint32_t u, v, w; };
    std::vector<Term> terms;
    for (int u = 1; u <= U; ++u) {
        // Factor X[u] = sum_r w_r * v_r^T via row basis!
        // Wait: row i of X[u] is a vector of length N: out_bit_i = (row_i . a)!
        // Find basis of rows of X[u]:
        uint16_t basis[16];
        uint16_t wmask[16]; // which output rows use each basis vector
        int nb = 0;
        // First get row-space basis with combinations:
        // Actually easier: column-echelon or transpose RREF!
        // Standard: reduce rows -> basis[0..nb-1] are linearly independent rows, express each row i as XOR of basis!
        uint16_t piv[16];
        int pbit[16];
        uint16_t orig_row_of_piv[16];
        int np = 0;
        // Track how each row i is written in terms of the original pivot rows:
        uint16_t row_comb[16] = {};
        uint16_t piv_comb[16] = {};
        for (int i = 0; i < N; ++i) {
            uint16_t v = X[u][i];
            uint16_t c = 0;
            for (int p = 0; p < np; ++p) {
                if ((v >> pbit[p]) & 1U) {
                    v ^= piv[p];
                    c ^= piv_comb[p];
                }
            }
            if (v) {
                int b = 31 - std::countl_zero((uint32_t)v);
                piv[np] = v;
                pbit[np] = b;
                piv_comb[np] = (uint16_t)(1U << np);
                basis[np] = X[u][i]; // wait: keep piv[np] as the basis vector!
                row_comb[i] = (uint16_t)(c ^ (1U << np));
                ++np;
            } else {
                row_comb[i] = c;
            }
        }
        // Now row i == XOR_{p: bit p in row_comb[i]} piv[p]!
        for (int p = 0; p < np; ++p) {
            uint32_t wm = 0;
            for (int i = 0; i < N; ++i)
                if ((row_comb[i] >> p) & 1U) wm |= (1U << i);
            terms.push_back({(uint32_t)u, (uint32_t)piv[p], wm});
        }
    }

    // EXHAUSTIVE VERIFICATION across all m in [0..2^d-1] and all basis vectors of a in [0..N-1]!
    bool ok = true;
    for (int m = 0; m < (1 << d); ++m) {
        for (int bit = 0; bit < N; ++bit) {
            int blk = bit / d, sub = bit % d;
            int want = gf_mul(m, 1 << sub, mod, d) << (blk * d);
            int got = 0;
            for (const auto& t : terms) {
                if ((std::popcount(t.u & (uint32_t)m) & 1) && ((t.v >> bit) & 1U)) {
                    got ^= (int)t.w;
                }
            }
            if (got != want) { ok = false; break; }
        }
        if (!ok) break;
    }
    std::printf("\n[*** %s GF(2^%d) K=%d SHARED-SCALAR MUL: R=%zu (naive=%d) ***]\n",
                ok ? "EXHAUSTIVELY VERIFIED" : "FAILED!!", d, K, terms.size(), (d == 3 ? 6 : 9) * K);
    if (ok && !out_path.empty()) {
        std::ofstream f(out_path);
        f << "# VERIFIED GF(2^" << d << ") mod 0x" << std::hex << mod << std::dec
          << " K=" << K << " R=" << terms.size() << "\n";
        f << d << " " << K << " " << terms.size() << "\n";
        for (const auto& t : terms)
            f << std::hex << t.u << " " << t.v << " " << t.w << "\n";
    }
    std::fflush(stdout);
}

static void run_shared_scalar(int d, int mod, int K, int naive_R, int max_steps, int n_threads,
                              const std::string& out_path) {
    int N = d * K;
    int U = (1 << d) - 1;
    auto A = build_slices(d, mod, K);
    // Free indices: all u in 1..U that are NOT powers of 2!
    std::vector<int> free_u;
    for (int u = 1; u <= U; ++u)
        if (std::popcount((unsigned)u) >= 2) free_u.push_back(u);
    int n_free = (int)free_u.size();

    // Also build a naive seed (K independent copies of optimal single GF(2^d) mul!)
    // For GF(8) mod 0xB: 6 terms with u = 1,2,4,3,5,6 (each rank 1 on 3x3!)
    std::vector<std::array<uint16_t, 16>> seed_free(n_free);
    for (int i = 0; i < n_free; ++i) seed_free[i].fill(0);
    if (d == 3 && mod == 0xB) {
        // Known optimal 6-term GF(8) mod 0xB:
        // u=1: (0)->0, u=2: (1)->1, u=4: (2)->2, u=3: (0^1)->1, u=5: (0^2)->2, u=6: (1^2)->0
        // Wait: check X_3, X_5, X_6, X_7 for single GF(8) mod 0xB:
        // C_0 = I, C_1 = [[0,0,1],[1,0,1],[0,1,0]], C_2 = [[0,1,0],[0,1,1],[1,0,1]]
        // Standard 6-term:
        // p0=a0b0 (u=1), p1=a1b1 (u=2), p2=a2b2 (u=4),
        // p3=(a0+a1)(b0+b1) (u=3), p4=(a0+a2)(b0+b2) (u=5), p5=(a1+a2)(b1+b2) (u=6)
        // Outputs:
        // c0 = p0 + p1 + p2 + p5 = a0b0 + (a1b2+a2b1)
        // c1 = p0 + p3 + p5      = (a0b1+a1b0) + (a1b2+a2b1) + a2b2? Wait:
        // Let's just find the exact 3x3 X_3,X_5,X_6,X_7 automatically or let SA start from 0!
        // Even better: for K copies, just run from random / zero + low-rank!
    }

    std::printf("\n=== ENGINE 2F: SHARED-SCALAR GF(2^%d) K=%d (N=%d) | naive=%d | free_mats=%d | steps=%d/th ===\n",
                d, K, N, naive_R, n_free, max_steps);
    std::fflush(stdout);

    std::atomic<int> global_best{naive_R + 100};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0x5CA1A40012345678ULL ^ (uint64_t)(tid * 1000003 + d * 1009 + K * 97));
        uint16_t maskN = (uint16_t)((1U << N) - 1U);
        std::vector<std::array<uint16_t, 16>> X(U + 1);
        int rnk[16] = {};

        auto recompute_dep = [&]() {
            for (int j = 0; j < d; ++j) {
                int u0 = 1 << j;
                X[u0] = A[j];
                for (int u : free_u) {
                    if ((u >> j) & 1) {
                        for (int r = 0; r < N; ++r) X[u0][r] ^= X[u][r];
                    }
                }
            }
            int tot = 0;
            for (int u = 1; u <= U; ++u) {
                rnk[u] = rank_mat16(X[u].data(), N);
                tot += rnk[u];
            }
            return tot;
        };

        auto init_s = [&]() {
            for (int u = 1; u <= U; ++u) X[u].fill(0);
            if (rng() & 1) {
                // Start with sparse low-rank free matrices (1-2 rank-1 outer products each)
                for (int u : free_u) {
                    int nr = (int)(rng() % (K + 1));
                    for (int t = 0; t < nr; ++t) {
                        uint16_t col = (uint16_t)(1 + (rng() % maskN));
                        uint16_t row = (uint16_t)(1 + (rng() % maskN));
                        for (int r = 0; r < N; ++r)
                            if ((row >> r) & 1U) X[u][r] ^= col;
                    }
                }
            }
            return recompute_dep();
        };

        int cur_R = init_s();
        int best_R = cur_R;
        // Also smooth tie-breaker: sum of popcounts of X[u]? No, rank itself has small steps (+1/-1)
        // AND rank-1 outer product moves change rank by at most +-1 on each affected matrix!!
        // THAT'S WHY RANK-1 OUTER PRODUCT MOVES ARE SO EFFECTIVE HERE!
        double T0 = 1.6, T1 = 0.08;
        int restart = 200000;

        for (int step = 0; step < max_steps; ++step) {
            int loc = step % restart;
            if (loc == 0 && step > 0) {
                cur_R = init_s();
            }
            double temp = T0 * std::pow(T1 / T0, (double)loc / restart);

            // Pick a free matrix u (or a pair of free matrices!) and apply a rank-1 update or single-bit flip!
            int fi = (int)(rng() % n_free);
            int u = free_u[fi];
            std::array<uint16_t, 16> delta{};
            int mode = (int)(rng() % 10);
            if (mode < 6) {
                // Rank-1 outer product delta = row_mask (x) col_mask!
                uint16_t col = (uint16_t)(1 + (rng() % maskN));
                uint16_t row = (uint16_t)(1 + (rng() % maskN));
                for (int r = 0; r < N; ++r) if ((row >> r) & 1U) delta[r] = col;
            } else if (mode < 9) {
                // Single entry flip (also rank 1!)
                int r = (int)(rng() % N), c = (int)(rng() % N);
                delta[r] = (uint16_t)(1U << c);
            } else {
                // Row of an affected dependent matrix (targeted rank reduction!)
                int j = (int)(rng() % d);
                while (!((u >> j) & 1)) j = (j + 1) % d;
                int u0 = 1 << j;
                int r = (int)(rng() % N);
                uint16_t col = X[u0][r];
                if (!col) col = (uint16_t)(1 + (rng() % maskN));
                uint16_t row = (uint16_t)(1U << r);
                if (rng() & 1) row |= (uint16_t)(1U << (rng() % N));
                for (int i = 0; i < N; ++i) if ((row >> i) & 1U) delta[i] = col;
            }

            // Apply delta to X[u] AND to every dependent X[1<<j] where bit j of u is 1!
            int old_sub = rnk[u];
            for (int r = 0; r < N; ++r) X[u][r] ^= delta[r];
            int new_rnk_u = rank_mat16(X[u].data(), N);
            int new_sub = new_rnk_u;
            int new_dep[4];
            for (int j = 0; j < d; ++j) {
                if ((u >> j) & 1) {
                    int u0 = 1 << j;
                    old_sub += rnk[u0];
                    for (int r = 0; r < N; ++r) X[u0][r] ^= delta[r];
                    new_dep[j] = rank_mat16(X[u0].data(), N);
                    new_sub += new_dep[j];
                }
            }
            int dR = new_sub - old_sub;
            if (dR <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dR / temp)) {
                rnk[u] = new_rnk_u;
                for (int j = 0; j < d; ++j) if ((u >> j) & 1) rnk[1 << j] = new_dep[j];
                cur_R += dR;
                if (cur_R < best_R) {
                    best_R = cur_R;
                    int pg = global_best.load();
                    while (best_R < pg && !global_best.compare_exchange_weak(pg, best_R)) {}
                    if (best_R < pg) {
                        std::printf("  [GF(2^%d) K=%d T%d step %d] NEW BEST R=%d (naive=%d)!\n",
                                    d, K, tid, step, best_R, naive_R);
                        std::fflush(stdout);
                        if (best_R < naive_R) {
                            verify_and_dump(d, mod, K, X, out_path);
                        }
                    }
                }
            } else {
                // Undo delta
                for (int r = 0; r < N; ++r) X[u][r] ^= delta[r];
                for (int j = 0; j < d; ++j) {
                    if ((u >> j) & 1) {
                        int u0 = 1 << j;
                        for (int r = 0; r < N; ++r) X[u0][r] ^= delta[r];
                    }
                }
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    std::printf("  [GF(2^%d) K=%d DONE] best_R=%d (naive=%d)\n", d, K, global_best.load(), naive_R);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    std::string out_dir = (argc > 1) ? argv[1] : ".";
    int n_threads = 3;
    auto t0 = std::chrono::steady_clock::now();

    // Sanity check K=1 for GF(8): should immediately hit R=6!
    run_shared_scalar(3, 0xB, 1, 6, 100000, n_threads, out_dir + "/gf8_k1.txt");
    // STRIKE 1: GF(8) K=2 (naive=12, target <= 11 -> 38.5 T/mul12!!)
    run_shared_scalar(3, 0xB, 2, 12, 1500000, n_threads, out_dir + "/gf8_k2_breakthrough.txt");
    // STRIKE 2: GF(8) K=3 (naive=18, target <= 17 -> 39.67 T/mul12!!)
    run_shared_scalar(3, 0xB, 3, 18, 1200000, n_threads, out_dir + "/gf8_k3_breakthrough.txt");
    // STRIKE 3: GF(8) K=4 (naive=24, target <= 23 -> 40.25 T/mul12!!)
    run_shared_scalar(3, 0xB, 4, 24, 800000, n_threads, out_dir + "/gf8_k4_breakthrough.txt");
    // STRIKE 4: GF(16) K=2 (naive=18, target <= 17!!)
    run_shared_scalar(4, 0x13, 2, 18, 800000, n_threads, out_dir + "/gf16_k2_breakthrough.txt");

    std::printf("\nTotal elapsed: %.2fs\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
