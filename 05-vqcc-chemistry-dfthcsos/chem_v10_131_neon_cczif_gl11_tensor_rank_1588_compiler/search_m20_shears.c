// SPDX-License-Identifier: Apache-2.0
// V10-TITAN #131 Track 1B: Bit-packed C search for 0-CCX GL(11,2) block-triangular shears
// on A=1,473 (#129) m=20 L=15 followers (B4, B5, B7, B8: hunting <= 134..132 writes -> <= 224..222 CCX!)
// AND deeper L12 m=16 search (B10, B12, B14: hunting rank(P)+rank(Q) <= 176 -> <= 175 CCX!).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __declspec(dllexport)

typedef struct {
    uint64_t lo;
    uint64_t hi; // bits 0..26 for 91 rows (h = 1..91)
} u128_t;

typedef struct {
    uint64_t b_lo[92];
    uint64_t b_hi[92];
    uint64_t mask_lo;
    uint64_t mask_hi;
    int rank;
} Basis91;

static inline void basis_init(Basis91 *B) {
    B->mask_lo = 0;
    B->mask_hi = 0;
    B->rank = 0;
}

static inline void basis_add(Basis91 *B, uint64_t lo, uint64_t hi) {
    while (hi) {
        int bit = 63 - __builtin_clzll(hi);
        int idx = 64 + bit;
        if ((B->mask_hi >> bit) & 1ULL) {
            lo ^= B->b_lo[idx];
            hi ^= B->b_hi[idx];
        } else {
            B->b_lo[idx] = lo;
            B->b_hi[idx] = hi;
            B->mask_hi |= (1ULL << bit);
            B->rank++;
            return;
        }
    }
    while (lo) {
        int bit = 63 - __builtin_clzll(lo);
        if ((B->mask_lo >> bit) & 1ULL) {
            lo ^= B->b_lo[bit];
        } else {
            B->b_lo[bit] = lo;
            B->b_hi[bit] = 0;
            B->mask_lo |= (1ULL << bit);
            B->rank++;
            return;
        }
    }
}

static inline int gf2_rank_91(const u128_t *cols, int ncols) {
    Basis91 B;
    basis_init(&B);
    for (int i = 0; i < ncols; ++i) {
        basis_add(&B, cols[i].lo, cols[i].hi);
        if (B.rank == 91) return 91;
    }
    return B.rank;
}

static inline uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline int popc(int x) { return __builtin_popcount((unsigned int)x); }

// Compute min possible writes for (rp, rq, rr) in 5+5+5 m=20:
// Each block has 100 columns.
//   even rank r <= 90 -> dt = 100 - r (even) -> r/2 pairs (e.g. 90->45, 88->44, 86->43)
//   odd rank r = 89 -> 44 pairs + 1 singleton! Two odd blocks join -> (89+89)/2 = 89 writes!
//   Note: balanced requires all 3 blocks <= 90 (or two 89s joined + one <= 90 -> 44+44+1+45 = 134!).
//   Also dt <= 12 (r >= 88) is safe for m=20, L=5 (dt_max = 5-2+10 = 13)!
static inline int writes_cost_m20(int rp, int rq, int rr) {
    // Convert ranks to effective write counts using even blocks or 1 joined odd pair!
    int w_even = ((rp + 1) / 2) + ((rq + 1) / 2) + ((rr + 1) / 2);
    // If at least two of (rp, rq, rr) are odd, joining two singletons saves 1 write!
    int n_odd = (rp & 1) + (rq & 1) + (rr & 1);
    if (n_odd >= 2) {
        return (rp + rq + rr - (n_odd == 3 ? 1 : 0)) / 2 + (n_odd == 3 ? 1 : 0);
    }
    return w_even;
}

// Search random 4x7 binary shear matrices C (a0, a1, a2, a3 in [0..127]) for m=20 L=15!
// block_raw: uint8_t[92 * 16 * 20] (row-major h, l, m)
// G555: P={1,2,3,7,11}, Q={4,8,12,13,14}, R={5,6,9,10,15}
// Note: shears on P (1,2 by R) and Q (4,8 by R) decouple completely!
// We search `n_trials` random (a0,a1,a2,a3) shear matrices. Whenever rank(R) <= rr_lim (90),
// we exhaustively scan all 32x32 shifts for P AND all 32x32 shifts for Q!
// Records hits with writes_cost_m20(rp, rq, rr) <= target_writes (e.g., 134)!
// Each hit writes 11 ints: [a0, a1, a2, a3, s1, s2, s4, s8, rp, rq, rr].
EXPORT int search_m20_shears(
    const unsigned char *block_raw, // (92, 16, 20) uint8
    int n_trials,
    uint32_t seed,
    int rr_lim,          // e.g. 90
    int target_writes,   // e.g. 134 (beats 135!)
    int max_hits,
    int *out_hits,       // (max_hits, 11) int32
    int *stats_out       // [n_rr90, n_rr89, n_rr88, best_writes, min_rr]
) {
    static const int P_FIXED[3] = {3, 7, 11};
    static const int Q_FIXED[3] = {12, 13, 14};
    static const int R_IDX[5] = {5, 6, 9, 10, 15};

    // Pre-pack block_raw into uint32_t (20 bits per (h, l))
    uint32_t raw20[92][16];
    for (int h = 0; h < 92; ++h) {
        for (int l = 0; l < 16; ++l) {
            uint32_t v = 0;
            const unsigned char *p = block_raw + (h * 16 + l) * 20;
            for (int m = 0; m < 20; ++m) v |= (uint32_t)(p[m] & 1) << m;
            raw20[h][l] = v;
        }
    }

    int n_hits = 0;
    int n_rr90 = 0, n_rr89 = 0, n_rr88 = 0;
    int best_writes = 150, min_rr = 91;

    for (int tr = 0; tr < n_trials && n_hits < max_hits; ++tr) {
        int a0, a1, a2, a3;
        if (tr == 0) {
            a0 = a1 = a2 = a3 = 0;
        } else {
            uint32_t r = xorshift32(&seed);
            a0 = (int)(r & 127u);
            a1 = (int)((r >> 7) & 127u);
            a2 = (int)((r >> 14) & 127u);
            a3 = (int)((r >> 21) & 127u);
        }

        // Apply shear l -> l ^ sh(h) fixing h=92 (so h^92)
        uint32_t y[92][16];
        for (int h = 0; h < 92; ++h) {
            int hm = h ^ 92;
            int sh = (popc(a0 & hm) & 1)
                   | ((popc(a1 & hm) & 1) << 1)
                   | ((popc(a2 & hm) & 1) << 2)
                   | ((popc(a3 & hm) & 1) << 3);
            for (int l = 0; l < 16; ++l) y[h][l] = raw20[h][l ^ sh];
        }

        // Subtract bank 0 and compute 4-bit ANF on l
        uint32_t y0[16];
        memcpy(y0, y[0], sizeof(y0));
        for (int h = 0; h < 92; ++h) {
            for (int l = 0; l < 16; ++l) y[h][l] ^= y0[l];
            for (int b = 1; b <= 8; b <<= 1) {
                for (int l = 0; l < 16; ++l) {
                    if (l & b) y[h][l] ^= y[h][l ^ b];
                }
            }
        }

        // First pack ONLY R_IDX (5 * 20 = 100 cols) and check rank(R)!
        u128_t rcols[5][20];
        for (int ri = 0; ri < 5; ++ri) {
            int j = R_IDX[ri];
            for (int m = 0; m < 20; ++m) {
                uint64_t lo = 0, hi = 0;
                for (int h = 1; h < 65; ++h) if ((y[h][j] >> m) & 1u) lo |= 1ULL << (h - 1);
                for (int h = 65; h < 92; ++h) if ((y[h][j] >> m) & 1u) hi |= 1ULL << (h - 65);
                rcols[ri][m].lo = lo;
                rcols[ri][m].hi = hi;
            }
        }
        int rr = gf2_rank_91(&rcols[0][0], 100);
        if (rr < min_rr) min_rr = rr;
        if (rr <= 90) ++n_rr90;
        if (rr <= 89) ++n_rr89;
        if (rr <= 88) ++n_rr88;
        if (rr > rr_lim) continue;

        // R passed! Now pack the remaining 10 ANF masks!
        u128_t vcol[16][20];
        for (int j = 1; j < 16; ++j) {
            if (j == 5 || j == 6 || j == 9 || j == 10 || j == 15) continue;
            for (int m = 0; m < 20; ++m) {
                uint64_t lo = 0, hi = 0;
                for (int h = 1; h < 65; ++h) if ((y[h][j] >> m) & 1u) lo |= 1ULL << (h - 1);
                for (int h = 65; h < 92; ++h) if ((y[h][j] >> m) & 1u) hi |= 1ULL << (h - 65);
                vcol[j][m].lo = lo;
                vcol[j][m].hi = hi;
            }
        }

        // Precompute 32 shifted variants for linear masks 1, 2, 4, 8
        u128_t opt[4][32][20];
        int lin_idx[4] = {1, 2, 4, 8};
        for (int li = 0; li < 4; ++li) {
            memcpy(opt[li][0], vcol[lin_idx[li]], 20 * sizeof(u128_t));
            for (int bit = 0; bit < 5; ++bit) {
                int step = 1 << bit;
                for (int s = 0; s < step; ++s) {
                    for (int m = 0; m < 20; ++m) {
                        opt[li][s | step][m].lo = opt[li][s][m].lo ^ rcols[bit][m].lo;
                        opt[li][s | step][m].hi = opt[li][s][m].hi ^ rcols[bit][m].hi;
                    }
                }
            }
        }

        // Find MINIMUM rank(P) over all 32x32 (s1, s2)!
        Basis91 BP0;
        basis_init(&BP0);
        for (int bi = 0; bi < 3; ++bi) {
            for (int m = 0; m < 20; ++m) basis_add(&BP0, vcol[P_FIXED[bi]][m].lo, vcol[P_FIXED[bi]][m].hi);
        }
        int best_rp = 91, best_s1 = 0, best_s2 = 0;
        for (int s1 = 0; s1 < 32; ++s1) {
            Basis91 BP1 = BP0;
            for (int m = 0; m < 20; ++m) basis_add(&BP1, opt[0][s1][m].lo, opt[0][s1][m].hi);
            if (BP1.rank >= best_rp) continue;
            for (int s2 = 0; s2 < 32; ++s2) {
                Basis91 BP2 = BP1;
                for (int m = 0; m < 20; ++m) {
                    basis_add(&BP2, opt[1][s2][m].lo, opt[1][s2][m].hi);
                    if (BP2.rank >= best_rp) break;
                }
                if (BP2.rank < best_rp) {
                    best_rp = BP2.rank;
                    best_s1 = s1;
                    best_s2 = s2;
                }
            }
        }

        // Find MINIMUM rank(Q) over all 32x32 (s4, s8)!
        Basis91 BQ0;
        basis_init(&BQ0);
        for (int bi = 0; bi < 3; ++bi) {
            for (int m = 0; m < 20; ++m) basis_add(&BQ0, vcol[Q_FIXED[bi]][m].lo, vcol[Q_FIXED[bi]][m].hi);
        }
        int best_rq = 91, best_s4 = 0, best_s8 = 0;
        for (int s4 = 0; s4 < 32; ++s4) {
            Basis91 BQ1 = BQ0;
            for (int m = 0; m < 20; ++m) basis_add(&BQ1, opt[2][s4][m].lo, opt[2][s4][m].hi);
            if (BQ1.rank >= best_rq) continue;
            for (int s8 = 0; s8 < 32; ++s8) {
                Basis91 BQ2 = BQ1;
                for (int m = 0; m < 20; ++m) {
                    basis_add(&BQ2, opt[3][s8][m].lo, opt[3][s8][m].hi);
                    if (BQ2.rank >= best_rq) break;
                }
                if (BQ2.rank < best_rq) {
                    best_rq = BQ2.rank;
                    best_s4 = s4;
                    best_s8 = s8;
                }
            }
        }

        int wc = writes_cost_m20(best_rp, best_rq, rr);
        if (wc < best_writes) best_writes = wc;
        if (wc <= target_writes && n_hits < max_hits) {
            int *dst = out_hits + 11 * n_hits;
            dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
            dst[4] = best_s1; dst[5] = best_s2; dst[6] = best_s4; dst[7] = best_s8;
            dst[8] = best_rp; dst[9] = best_rq; dst[10] = rr;
            ++n_hits;
        }
    }
    stats_out[0] = n_rr90;
    stats_out[1] = n_rr89;
    stats_out[2] = n_rr88;
    stats_out[3] = best_writes;
    stats_out[4] = min_rr;
    return n_hits;
}
