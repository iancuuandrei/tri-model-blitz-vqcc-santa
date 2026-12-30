// SPDX-License-Identifier: Apache-2.0
// Clean-room C kernels for Seat 1 (#125): General GL(11, 2) per-batch L12 / M16
// exact min-plus XOR DP, zero-cascade Delta-space quad sweeps, and fast screening.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __declspec(dllexport)

static inline double sq(double x) { return x * x; }
static inline int sgn6(int u) { return ((u + 32) & 63) - 32; }
static inline unsigned char u8_from_sgn6(int s) { return (unsigned char)(s & 127); }
static inline int lin_hash(int u, int m) {
    // GF(2)-linear 2-bit (m=4) or 3-bit (m=8) hash matching #114 quad.c
    return (u ^ (u >> 3) ^ ((u >> 5) * 3)) & (m - 1);
}

// Fast exact split-pair min-plus XOR convolution on 1 quad (4 rows) for 1 lane:
// Minimize sum_{i=0..3} cost[i][u_i] subject to u_0 ^ u_1 ^ u_2 ^ u_3 == target_syn.
// Uses two 64x64 convolutions (0^1 and 2^3) + one 64-way combine: 2x faster & 100% exact!
static double solve_quad4(
    const double cost[4][64],
    int target_syn,
    int out_u[4]
) {
    double c01[64], c23[64];
    unsigned char p01[64], p23[64];
    for (int v = 0; v < 64; v++) {
        double b01 = 1e80, b23 = 1e80;
        int u01 = 0, u23 = 0;
        for (int u = 0; u < 64; u++) {
            double f01 = cost[0][v ^ u] + cost[1][u];
            if (f01 < b01) { b01 = f01; u01 = u; }
            double f23 = cost[2][v ^ u] + cost[3][u];
            if (f23 < b23) { b23 = f23; u23 = u; }
        }
        c01[v] = b01; p01[v] = (unsigned char)u01;
        c23[v] = b23; p23[v] = (unsigned char)u23;
    }
    int ts = target_syn & 63;
    double best = 1e80;
    int bv = 0;
    for (int v = 0; v < 64; v++) {
        double tot = c01[v] + c23[ts ^ v];
        if (tot < best) { best = tot; bv = v; }
    }
    int v23 = ts ^ bv;
    out_u[1] = p01[bv];
    out_u[0] = bv ^ out_u[1];
    out_u[3] = p23[v23];
    out_u[2] = v23 ^ out_u[3];
    return best;
}

// Fast upper-bound screening score for a candidate batch quad list (used to screen 1000s of M_k).
// Computes sum over all quads and 5 lanes of min single-row flip quadratic cost.
EXPORT double screen_batch_quads(
    int A,
    int n_quads,
    const int *quads,          // (n_quads, 4)
    const unsigned char *q_k,  // (A, 5)
    const unsigned char *q_p,  // (A, 5) or NULL for k==0
    const double *h_k          // (A, 5)
) {
    double total = 0.0;
    for (int qi = 0; qi < n_quads; qi++) {
        int r0 = quads[4 * qi + 0];
        int r1 = quads[4 * qi + 1];
        int r2 = quads[4 * qi + 2];
        int r3 = quads[4 * qi + 3];
        int rs[4] = {r0, r1, r2, r3};
        for (int l = 0; l < 5; l++) {
            int syn = 0;
            for (int j = 0; j < 4; j++) {
                int idx = rs[j] * 5 + l;
                int dk = q_k[idx] ^ (q_p ? q_p[idx] : 0);
                syn ^= (dk & 63);
            }
            if (syn == 0) continue;
            double best = 1e80;
            for (int j = 0; j < 4; j++) {
                int idx = rs[j] * 5 + l;
                int u0 = q_k[idx] & 63;
                int u1 = u0 ^ syn;
                double c = h_k[idx] * sq((double)(sgn6(u1) - sgn6(u0)));
                if (c < best) best = c;
            }
            total += best;
        }
    }
    return total;
}

// Exact projection of a single batch k (5 lanes) onto L12(M_k) given fixed q_prev (or NULL for k=0).
// If m16 != 0, ALSO enforces rank-16 linear hash constancy on Delta_k within each bank of M_k!
EXPORT double project_single_batch(
    int A,
    int n_banks,
    const int *bank_rows,        // (n_banks, 16) original addr or -1
    const unsigned char *q_prev, // (A, 5) or NULL
    const double *target,        // (A, 5) continuous targets in [-32, 31]
    const double *h_wt,          // (A, 5) curvature weights
    int m16,
    unsigned char *out_batch     // (A, 5)
) {
    static const int LOCKED[3][4] = {
        {0, 1, 8, 9},
        {2, 3, 10, 11},
        {4, 5, 12, 13}
    };
    static const int FREE_L[4] = {6, 7, 14, 15};

    double tot_cost = 0.0;
    for (int hb = 0; hb < n_banks; hb++) {
        const int *b = bank_rows + 16 * hb;
        for (int lane = 0; lane < 5; lane++) {
            int mod_h = m16 ? (lane == 0 ? 4 : 8) : 1;
            int best_coset = 0;
            double best_bank_cost = 1e80;
            unsigned char best_vals[16];

            for (int c_hash = 0; c_hash < mod_h; c_hash++) {
                double bank_cost = 0.0;
                unsigned char cand_vals[16];

                // 1) Free coset {6,7,14,15}: independent best word matching hash(w ^ p) == c_hash
                for (int fi = 0; fi < 4; fi++) {
                    int l = FREE_L[fi];
                    int r = b[l];
                    if (r < 0 || r >= A) continue;
                    int idx = r * 5 + lane;
                    int p = q_prev ? (q_prev[idx] & 63) : 0;
                    double best_c = 1e80;
                    int best_u = 0;
                    for (int u = 0; u < 64; u++) {
                        if (mod_h > 1 && lin_hash(u ^ p, mod_h) != c_hash) continue;
                        double c = h_wt[idx] * sq((double)sgn6(u) - target[idx]);
                        if (c < best_c) {
                            best_c = c;
                            best_u = u;
                        }
                    }
                    cand_vals[l] = u8_from_sgn6(sgn6(best_u));
                    bank_cost += best_c;
                }

                // 2) Three locked quads
                for (int qi = 0; qi < 3; qi++) {
                    int rs[4];
                    int all_legal = 1;
                    for (int j = 0; j < 4; j++) {
                        rs[j] = b[LOCKED[qi][j]];
                        if (rs[j] < 0 || rs[j] >= A) all_legal = 0;
                    }
                    if (!all_legal) {
                        // At least one don't-care slot -> quad parity is automatically satisfied!
                        for (int j = 0; j < 4; j++) {
                            int r = rs[j];
                            if (r < 0 || r >= A) continue;
                            int idx = r * 5 + lane;
                            int p = q_prev ? (q_prev[idx] & 63) : 0;
                            double best_c = 1e80;
                            int best_u = 0;
                            for (int u = 0; u < 64; u++) {
                                if (mod_h > 1 && lin_hash(u ^ p, mod_h) != c_hash) continue;
                                double c = h_wt[idx] * sq((double)sgn6(u) - target[idx]);
                                if (c < best_c) {
                                    best_c = c;
                                    best_u = u;
                                }
                            }
                            cand_vals[LOCKED[qi][j]] = u8_from_sgn6(sgn6(best_u));
                            bank_cost += best_c;
                        }
                    } else {
                        // All 4 slots legal -> exact min-plus XOR DP!
                        double cost[4][64];
                        int target_syn = 0;
                        for (int j = 0; j < 4; j++) {
                            int idx = rs[j] * 5 + lane;
                            int p = q_prev ? (q_prev[idx] & 63) : 0;
                            target_syn ^= p;
                            for (int u = 0; u < 64; u++) {
                                if (mod_h > 1 && lin_hash(u ^ p, mod_h) != c_hash) {
                                    cost[j][u] = 1e80;
                                } else {
                                    cost[j][u] = h_wt[idx] * sq((double)sgn6(u) - target[idx]);
                                }
                            }
                        }
                        int out_u[4];
                        bank_cost += solve_quad4(cost, target_syn, out_u);
                        for (int j = 0; j < 4; j++) {
                            cand_vals[LOCKED[qi][j]] = u8_from_sgn6(sgn6(out_u[j]));
                        }
                    }
                }

                if (bank_cost < best_bank_cost) {
                    best_bank_cost = bank_cost;
                    best_coset = c_hash;
                    memcpy(best_vals, cand_vals, 16);
                }
            }
            (void)best_coset;
            for (int l = 0; l < 16; l++) {
                int r = b[l];
                if (r >= 0 && r < A) {
                    out_batch[r * 5 + lane] = best_vals[l];
                }
            }
            tot_cost += best_bank_cost;
        }
    }
    return tot_cost;
}

// Exact shared-M suffix projection (generalization of #114 quad.c::project to ANY M in GL(11,2)!).
// When all k locked transitions share the SAME bank_rows[n_banks][16], all n=(75-head)/5 adjacent
// word tables share ONE optimal syndrome g per quad (or g=0 if zero==1, i.e. k==15).
EXPORT void project_shared_M(
    int A,
    int n_banks,
    const int *bank_rows,   // (n_banks, 16)
    int head,               // 5 * max(0, 14 - k)
    int zero,               // 1 if k == 15 else 0
    int m16,                // 1 if rank-16 product code else 0
    const double *target,   // (A, 75)
    const double *h_wt,     // (A, 75)
    unsigned char *out      // (A, 75)
) {
    static const int LOCKED[3][4] = {
        {0, 1, 8, 9},
        {2, 3, 10, 11},
        {4, 5, 12, 13}
    };
    int n = (75 - head) / 5;
    for (int hb = 0; hb < n_banks; hb++) {
        const int *b = bank_rows + 16 * hb;
        for (int lane = 0; lane < 5; lane++) {
            int m = m16 ? (lane == 0 ? 4 : 8) : 1;
            double price[16][15][8];
            int a[16] = {0}, bn[15] = {0};
            if (m > 1) {
                for (int l = 0; l < 16; l++) {
                    int r = b[l];
                    for (int k = 0; k < n; k++) {
                        for (int u = 0; u < m; u++) price[l][k][u] = (r >= 0 && r < A) ? 1e80 : 0.0;
                        if (r < 0 || r >= A) continue;
                        int ix = r * 75 + head + 5 * k + lane;
                        for (int w = 0; w < 64; w++) {
                            int u = lin_hash(w, m);
                            double c = h_wt[ix] * sq((double)sgn6(w) - target[ix]);
                            if (c < price[l][k][u]) price[l][k][u] = c;
                        }
                    }
                }
                for (int it = 0; it < 5; it++) {
                    for (int k = 0; k < n; k++) {
                        double best = 1e80;
                        for (int u = 0; u < m; u++) {
                            double c = 0.0;
                            for (int l = 0; l < 16; l++) c += price[l][k][a[l] ^ u];
                            if (c < best) { best = c; bn[k] = u; }
                        }
                    }
                    if (!zero) {
                        for (int l = 0; l < 16; l++) {
                            double best = 1e80;
                            for (int u = 0; u < m; u++) {
                                double c = 0.0;
                                for (int k = 0; k < n; k++) c += price[l][k][bn[k] ^ u];
                                if (c < best) { best = c; a[l] = u; }
                            }
                        }
                    }
                }
            }
            // Initialize all 16 slots independently (covers free coset & don't-care quads)
            for (int l = 0; l < 16; l++) {
                int r = b[l];
                if (r < 0 || r >= A) continue;
                for (int k = 0; k < n; k++) {
                    int ix = r * 75 + head + 5 * k + lane;
                    double best = 1e80;
                    int bu = 0;
                    for (int w = 0; w < 64; w++) {
                        if (m > 1 && lin_hash(w, m) != (a[l] ^ bn[k])) continue;
                        double c = sq((double)sgn6(w) - target[ix]);
                        if (c < best) { best = c; bu = w; }
                    }
                    out[ix] = u8_from_sgn6(sgn6(bu));
                }
            }
            // Solve each full legal locked quad jointly across all n nodes
            for (int qi = 0; qi < 3; qi++) {
                int rs[4];
                int all_legal = 1;
                for (int j = 0; j < 4; j++) {
                    rs[j] = b[LOCKED[qi][j]];
                    if (rs[j] < 0 || rs[j] >= A) all_legal = 0;
                }
                if (!all_legal) continue;
                double total[64];
                for (int u = 0; u < 64; u++) total[u] = 0.0;
                unsigned char path[15][4][64];
                for (int k = 0; k < n; k++) {
                    double old_dp[64], nxt_dp[64];
                    for (int u = 0; u < 64; u++) old_dp[u] = u ? 1e70 : 0.0;
                    for (int j = 0; j < 4; j++) {
                        int l_slot = LOCKED[qi][j];
                        int r = rs[j];
                        int ix = r * 75 + head + 5 * k + lane;
                        for (int u = 0; u < 64; u++) nxt_dp[u] = 1e70;
                        for (int w = 0; w < 64; w++) {
                            if (m > 1 && lin_hash(w, m) != (a[l_slot] ^ bn[k])) continue;
                            double c = h_wt[ix] * sq((double)sgn6(w) - target[ix]);
                            for (int u = 0; u < 64; u++) {
                                double f = old_dp[u ^ w] + c;
                                if (f < nxt_dp[u]) {
                                    nxt_dp[u] = f;
                                    path[k][j][u] = (unsigned char)w;
                                }
                            }
                        }
                        memcpy(old_dp, nxt_dp, sizeof(old_dp));
                    }
                    for (int u = 0; u < 64; u++) total[u] += old_dp[u];
                }
                int g = 0;
                if (!zero) {
                    for (int u = 1; u < 64; u++) {
                        if (total[u] < total[g]) g = u;
                    }
                }
                for (int k = 0; k < n; k++) {
                    int u = g;
                    for (int j = 3; j >= 0; j--) {
                        int r = rs[j];
                        int ix = r * 75 + head + 5 * k + lane;
                        int w = path[k][j][u];
                        out[ix] = u8_from_sgn6(sgn6(w));
                        u ^= w;
                    }
                }
            }
        }
    }
}

// ZERO-CASCADE exact Delta-space quad sweep for ARBITRARY per-batch (M_0, ..., M_14)!
// Modifies q_io[A, 75] IN-PLACE, strictly preserving L12(M_k) (and M16 if m16==1)
// for ALL k in [k_start .. 14].
// When k_start > 0, also optimizes the free boundary layer k_start - 1 (which shifts
// W_{k_start-1}..W_{14} together without changing any locked Delta_k!).
// Notice: freeze_mask[A] (if non-NULL): any row r with freeze_mask[r] != 0 is held fixed (delta=0)!
EXPORT double delta_quad_sweep(
    int A,
    int k_start,               // first locked transition in [0..14]
    const int *n_banks_arr,    // length 15: n_banks for each batch k
    const int *bank_offsets,   // length 15: offset into bank_rows_flat (in units of 16 ints)
    const int *bank_rows_flat, // concatenated (n_banks_k, 16)
    const double *target,      // (A, 75)
    const double *h_wt,        // (A, 75)
    const unsigned char *freeze_row, // (A,) or NULL
    int m16,                   // 0 for L12-only, 1 for L12+M16 (restricts delta to hash(delta)==0!)
    int direction,             // 0 = backward (14 -> k_start), 1 = forward (k_start -> 14)
    unsigned char *q_io        // (A, 75) updated in-place
) {
    static const int LOCKED[3][4] = {
        {0, 1, 8, 9},
        {2, 3, 10, 11},
        {4, 5, 12, 13}
    };
    static const int FREE_L[4] = {6, 7, 14, 15};

    double total_gain = 0.0;
    int first_k = (k_start > 0) ? (k_start - 1) : 0;
    int count_k = 15 - first_k;

    for (int step = 0; step < count_k; step++) {
        int k = (direction == 0) ? (14 - step) : (first_k + step);

        if (k < k_start) {
            // Free boundary batch k = k_start - 1: every row r can take ANY delta in 0..63,
            // shifting W_j[r] for j = k..14 simultaneously!
            for (int r = 0; r < A; r++) {
                if (freeze_row && freeze_row[r]) continue;
                for (int lane = 0; lane < 5; lane++) {
                    double base_c = 0.0;
                    for (int j = k; j < 15; j++) {
                        int ix = r * 75 + 5 * j + lane;
                        base_c += h_wt[ix] * sq((double)sgn6(q_io[ix] & 63) - target[ix]);
                    }
                    double best_c = base_c;
                    int best_d = 0;
                    for (int d = 1; d < 64; d++) {
                        double c = 0.0;
                        for (int j = k; j < 15; j++) {
                            int ix = r * 75 + 5 * j + lane;
                            int u = (q_io[ix] & 63) ^ d;
                            c += h_wt[ix] * sq((double)sgn6(u) - target[ix]);
                        }
                        if (c < best_c) { best_c = c; best_d = d; }
                    }
                    if (best_d != 0) {
                        total_gain += (base_c - best_c);
                        for (int j = k; j < 15; j++) {
                            int ix = r * 75 + 5 * j + lane;
                            q_io[ix] = u8_from_sgn6(sgn6((q_io[ix] & 63) ^ best_d));
                        }
                    }
                }
            }
            continue;
        }

        // Locked batch k >= k_start: optimize Delta_k bank by bank!
        int nb = n_banks_arr[k];
        const int *banks = bank_rows_flat + 16 * bank_offsets[k];
        for (int hb = 0; hb < nb; hb++) {
            const int *b = banks + 16 * hb;
            for (int lane = 0; lane < 5; lane++) {
                int mod_h = m16 ? (lane == 0 ? 4 : 8) : 1;

                // Try shifting bank hash coset by c_shift in [0..mod_h-1] (just 0 if mod_h==1)
                // If mod_h == 1, we just do free rows + 3 quads directly!
                int best_cshift = 0;
                double best_bank_gain = 0.0;
                unsigned char best_delta_slot[16];
                memset(best_delta_slot, 0, 16);

                for (int c_shift = 0; c_shift < mod_h; c_shift++) {
                    double gain = 0.0;
                    unsigned char dslot[16];
                    memset(dslot, 0, 16);

                    // 1) Free coset {6,7,14,15}
                    for (int fi = 0; fi < 4; fi++) {
                        int l = FREE_L[fi];
                        int r = b[l];
                        if (r < 0 || r >= A) continue;
                        int frozen = (freeze_row && freeze_row[r]);
                        double base_c = 0.0;
                        for (int j = k; j < 15; j++) {
                            int ix = r * 75 + 5 * j + lane;
                            base_c += h_wt[ix] * sq((double)sgn6(q_io[ix] & 63) - target[ix]);
                        }
                        double best_c = 1e80;
                        int best_d = 0;
                        for (int d = 0; d < 64; d++) {
                            if (frozen && d != 0) continue;
                            if (mod_h > 1 && lin_hash(d, mod_h) != c_shift) continue;
                            double c = 0.0;
                            for (int j = k; j < 15; j++) {
                                int ix = r * 75 + 5 * j + lane;
                                int u = (q_io[ix] & 63) ^ d;
                                c += h_wt[ix] * sq((double)sgn6(u) - target[ix]);
                            }
                            if (c < best_c) { best_c = c; best_d = d; }
                        }
                        dslot[l] = (unsigned char)best_d;
                        gain += (base_c - best_c);
                    }

                    // 2) Three locked quads
                    for (int qi = 0; qi < 3; qi++) {
                        int rs[4];
                        int all_legal = 1;
                        for (int j = 0; j < 4; j++) {
                            rs[j] = b[LOCKED[qi][j]];
                            if (rs[j] < 0 || rs[j] >= A) all_legal = 0;
                        }
                        if (!all_legal) {
                            for (int j = 0; j < 4; j++) {
                                int l = LOCKED[qi][j];
                                int r = rs[j];
                                if (r < 0 || r >= A) continue;
                                int frozen = (freeze_row && freeze_row[r]);
                                double base_c = 0.0;
                                for (int jj = k; jj < 15; jj++) {
                                    int ix = r * 75 + 5 * jj + lane;
                                    base_c += h_wt[ix] * sq((double)sgn6(q_io[ix] & 63) - target[ix]);
                                }
                                double best_c = 1e80;
                                int best_d = 0;
                                for (int d = 0; d < 64; d++) {
                                    if (frozen && d != 0) continue;
                                    if (mod_h > 1 && lin_hash(d, mod_h) != c_shift) continue;
                                    double c = 0.0;
                                    for (int jj = k; jj < 15; jj++) {
                                        int ix = r * 75 + 5 * jj + lane;
                                        int u = (q_io[ix] & 63) ^ d;
                                        c += h_wt[ix] * sq((double)sgn6(u) - target[ix]);
                                    }
                                    if (c < best_c) { best_c = c; best_d = d; }
                                }
                                dslot[l] = (unsigned char)best_d;
                                gain += (base_c - best_c);
                            }
                        } else {
                            double cost[4][64];
                            double base_c = 0.0;
                            for (int j = 0; j < 4; j++) {
                                int r = rs[j];
                                int frozen = (freeze_row && freeze_row[r]);
                                for (int d = 0; d < 64; d++) {
                                    if ((frozen && d != 0) || (mod_h > 1 && lin_hash(d, mod_h) != c_shift)) {
                                        cost[j][d] = 1e80;
                                        continue;
                                    }
                                    double c = 0.0;
                                    for (int jj = k; jj < 15; jj++) {
                                        int ix = r * 75 + 5 * jj + lane;
                                        int u = (q_io[ix] & 63) ^ d;
                                        c += h_wt[ix] * sq((double)sgn6(u) - target[ix]);
                                    }
                                    cost[j][d] = c;
                                }
                                base_c += cost[j][0];
                            }
                            int out_d[4];
                            double best_q = solve_quad4(cost, 0, out_d);
                            if (best_q < 1e70) {
                                gain += (base_c - best_q);
                                for (int j = 0; j < 4; j++) {
                                    dslot[LOCKED[qi][j]] = (unsigned char)out_d[j];
                                }
                            } else {
                                gain = -1e80;
                            }
                        }
                    }

                    if (gain > best_bank_gain + 1e-18) {
                        best_bank_gain = gain;
                        best_cshift = c_shift;
                        memcpy(best_delta_slot, dslot, 16);
                    }
                }
                (void)best_cshift;
                if (best_bank_gain > 0.0) {
                    total_gain += best_bank_gain;
                    for (int l = 0; l < 16; l++) {
                        int r = b[l];
                        int d = best_delta_slot[l];
                        if (r >= 0 && r < A && d != 0) {
                            for (int j = k; j < 15; j++) {
                                int ix = r * 75 + 5 * j + lane;
                                q_io[ix] = u8_from_sgn6(sgn6((q_io[ix] & 63) ^ d));
                            }
                        }
                    }
                }
            }
        }
    }
    return total_gain;
}

// Fast sector-local swap optimizer generalizing #114 quad.c::swap_rows to ANY shared M in GL(11,2).
static double quad_est_shared(
    int qi, const int *quads, const unsigned char *q, const double *h, int head
) {
    double val = 0.0;
    int r0 = quads[4 * qi + 0], r1 = quads[4 * qi + 1];
    int r2 = quads[4 * qi + 2], r3 = quads[4 * qi + 3];
    int rs[4] = {r0, r1, r2, r3};
    for (int col = head; col < 75; col++) {
        int m = 0;
        for (int j = 0; j < 4; j++) m ^= (q[rs[j] * 75 + col] & 63);
        double best = 1e50;
        for (int j = 0; j < 4; j++) {
            int ix = rs[j] * 75 + col;
            int u0 = q[ix] & 63;
            double v = h[ix] * sq((double)(sgn6(u0 ^ m) - sgn6(u0)));
            if (v < best) best = v;
        }
        val += sqrt(best);
    }
    return val;
}

EXPORT void swap_rows_shared(
    int A, int B, int head, int loops,
    int n_quads,
    const int *quads,      // (n_quads, 4)
    const int *row_quad,   // (A,) quad id or -1 if free
    int *order,            // (A,) in/out
    unsigned char *q,      // (A, 75) in/out
    double *h              // (A, 75) in/out
) {
    double *vals = (double *)malloc((size_t)n_quads * sizeof(double));
    for (int i = 0; i < n_quads; i++) vals[i] = quad_est_shared(i, quads, q, h, head);
    unsigned int seed = 125;
    for (int iter = 0; iter < loops; iter++) {
        seed = 1664525u * seed + 1013904223u;
        int a = (int)(seed % (unsigned int)A);
        int p = (a < 76) ? 0 : (76 + B * ((a - 76) / B));
        int sz = (a < 76) ? 76 : B;
        seed = 1664525u * seed + 1013904223u;
        int b = p + (int)(seed % (unsigned int)sz);
        int x = row_quad[a], y = row_quad[b];
        if (x == y) continue;
        double prev = (x < 0 ? 0.0 : vals[x]) + (y < 0 ? 0.0 : vals[y]);
        for (int rep = 0; rep < 2; rep++) {
            int tmp = order[a]; order[a] = order[b]; order[b] = tmp;
            for (int col = 0; col < 75; col++) {
                int i = a * 75 + col, j = b * 75 + col;
                unsigned char z = q[i]; q[i] = q[j]; q[j] = z;
                double v = h[i]; h[i] = h[j]; h[j] = v;
            }
            if (!rep) {
                double sx = (x < 0 ? 0.0 : quad_est_shared(x, quads, q, h, head));
                double sy = (y < 0 ? 0.0 : quad_est_shared(y, quads, q, h, head));
                if (sx + sy < prev) {
                    if (x >= 0) vals[x] = sx;
                    if (y >= 0) vals[y] = sy;
                    break;
                }
            }
        }
    }
    free(vals);
}

// General multi-batch sector-local swap optimizer for arbitrary per-batch (M_0..M_14)!
// Evaluates exact Delta_k = W_k ^ W_{k-1} quad mismatch across all locked batches k in [k_start..14].
static double quad_est_delta(
    int k, int qi, const int *quads_k, const unsigned char *q, const double *h
) {
    double val = 0.0;
    int rs[4] = {
        quads_k[4 * qi + 0], quads_k[4 * qi + 1],
        quads_k[4 * qi + 2], quads_k[4 * qi + 3]
    };
    for (int lane = 0; lane < 5; lane++) {
        int col = 5 * k + lane;
        int m = 0;
        for (int j = 0; j < 4; j++) {
            int ix = rs[j] * 75 + col;
            int dk = (q[ix] & 63) ^ (k > 0 ? (q[ix - 5] & 63) : 0);
            m ^= dk;
        }
        if (m == 0) continue;
        double best = 1e50;
        for (int j = 0; j < 4; j++) {
            int ix = rs[j] * 75 + col;
            int u0 = q[ix] & 63;
            double v = h[ix] * sq((double)(sgn6(u0 ^ m) - sgn6(u0)));
            if (v < best) best = v;
        }
        val += sqrt(best);
    }
    return val;
}

EXPORT void swap_rows_multi(
    int A, int B, int k_start, int loops,
    const int *n_quads_arr,  // length 15
    const int *q_offsets,    // length 15 (in units of 4 ints)
    const int *quads_flat,   // concatenated (n_quads_k, 4)
    const int *row_quad_all, // (15, A) quad id or -1 for each (k, row)
    int *order,              // (A,) in/out
    unsigned char *q,        // (A, 75) in/out
    double *h                // (A, 75) in/out
) {
    int total_q = 0;
    for (int k = k_start; k < 15; k++) total_q += n_quads_arr[k];
    int val_off[15];
    int off = 0;
    for (int k = 0; k < 15; k++) {
        val_off[k] = off;
        if (k >= k_start) off += n_quads_arr[k];
    }
    double *vals = (double *)malloc((size_t)(total_q + 1) * sizeof(double));
    for (int k = k_start; k < 15; k++) {
        const int *qk = quads_flat + 4 * q_offsets[k];
        for (int qi = 0; qi < n_quads_arr[k]; qi++) {
            vals[val_off[k] + qi] = quad_est_delta(k, qi, qk, q, h);
        }
    }
    unsigned int seed = 12525;
    for (int iter = 0; iter < loops; iter++) {
        seed = 1664525u * seed + 1013904223u;
        int a = (int)(seed % (unsigned int)A);
        int p = (a < 76) ? 0 : (76 + B * ((a - 76) / B));
        int sz = (a < 76) ? 76 : B;
        seed = 1664525u * seed + 1013904223u;
        int b = p + (int)(seed % (unsigned int)sz);
        if (a == b) continue;

        double prev = 0.0;
        for (int k = k_start; k < 15; k++) {
            int qa = row_quad_all[k * A + a];
            int qb = row_quad_all[k * A + b];
            if (qa >= 0) prev += vals[val_off[k] + qa];
            if (qb >= 0 && qb != qa) prev += vals[val_off[k] + qb];
        }
        // Perform swap
        int tmp = order[a]; order[a] = order[b]; order[b] = tmp;
        for (int col = 0; col < 75; col++) {
            int i = a * 75 + col, j = b * 75 + col;
            unsigned char z = q[i]; q[i] = q[j]; q[j] = z;
            double v = h[i]; h[i] = h[j]; h[j] = v;
        }
        double after = 0.0;
        double new_a[15], new_b[15];
        for (int k = k_start; k < 15; k++) {
            int qa = row_quad_all[k * A + a];
            int qb = row_quad_all[k * A + b];
            const int *qk = quads_flat + 4 * q_offsets[k];
            if (qa >= 0) {
                new_a[k] = quad_est_delta(k, qa, qk, q, h);
                after += new_a[k];
            }
            if (qb >= 0 && qb != qa) {
                new_b[k] = quad_est_delta(k, qb, qk, q, h);
                after += new_b[k];
            }
        }
        if (after < prev) {
            for (int k = k_start; k < 15; k++) {
                int qa = row_quad_all[k * A + a];
                int qb = row_quad_all[k * A + b];
                if (qa >= 0) vals[val_off[k] + qa] = new_a[k];
                if (qb >= 0 && qb != qa) vals[val_off[k] + qb] = new_b[k];
            }
        } else {
            // Undo swap
            tmp = order[a]; order[a] = order[b]; order[b] = tmp;
            for (int col = 0; col < 75; col++) {
                int i = a * 75 + col, j = b * 75 + col;
                unsigned char z = q[i]; q[i] = q[j]; q[j] = z;
                double v = h[i]; h[i] = h[j]; h[j] = v;
            }
        }
    }
    free(vals);
}

