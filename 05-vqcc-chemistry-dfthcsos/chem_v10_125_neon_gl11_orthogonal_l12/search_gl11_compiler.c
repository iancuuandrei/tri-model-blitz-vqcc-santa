// SPDX-License-Identifier: Apache-2.0
// Clean-room C bit-packed GF(2) rank & shear search for Track 2 (#125):
// Searches L12-preserving GL(11,2) block-triangular shears on #100 B10/B12/B14
// (and general shears on #100 B4/B5/B7/B8) for rank <= 88 (44 pairs -> 176 CCX!)
// or rank <= 89 (joined singleton -> 176 CCX!).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __declspec(dllexport)

typedef struct {
    uint64_t lo;
    uint64_t hi; // uses bits 0..27 (for 92 rows, row 0 excluded -> 91 bits: bits 0..90)
} u128_t;

// Compute GF(2) rank of `ncols` vectors (each 91 bits in u128_t) using fast basis array.
static inline int gf2_rank_91(const u128_t *cols, int ncols) {
    u128_t basis[92];
    int n_basis = 0;
    // Track pivot bit position for each basis vector (descending)
    // Actually faster: direct indexed table basis_by_bit[92]
    uint64_t b_lo[92], b_hi[92];
    uint64_t mask_lo = 0, mask_hi = 0;
    for (int i = 0; i < ncols; i++) {
        uint64_t lo = cols[i].lo;
        uint64_t hi = cols[i].hi;
        while (hi) {
            int bit = 63 - __builtin_clzll(hi);
            int idx = 64 + bit;
            if ((mask_hi >> bit) & 1ULL) {
                lo ^= b_lo[idx];
                hi ^= b_hi[idx];
            } else {
                b_lo[idx] = lo;
                b_hi[idx] = hi;
                mask_hi |= (1ULL << bit);
                n_basis++;
                goto next_col;
            }
        }
        while (lo) {
            int bit = 63 - __builtin_clzll(lo);
            if ((mask_lo >> bit) & 1ULL) {
                lo ^= b_lo[bit];
            } else {
                b_lo[bit] = lo;
                b_hi[bit] = 0;
                mask_lo |= (1ULL << bit);
                n_basis++;
                goto next_col;
            }
        }
    next_col: ;
    }
    (void)basis;
    return n_basis;
}

// Compute GF(2) rank starting from an existing pre-reduced basis!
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

static inline int popc(int x) { return __builtin_popcount((unsigned int)x); }

// Exhaustive search over all (a0, a3) in [0..127]^2 x flip7 in {0,1} x shifts (s1, s2) in [0..63]^2
// for a single L12 rank-16 batch (92 banks x 16 low x 16 cols) after optional low-basis permutation perm16!
// block_raw: uint8_t[92 * 16 * 16] (row-major: h, l, m)
// Records up to max_hits best hits where (rank_Q <= q_lim && rank_P <= p_lim).
// Each hit writes 6 ints: [a0, a3, flip7, s1, s2, (rank_Q << 8) | rank_P].
EXPORT int search_l12_shears(
    const unsigned char *block_raw, // (92, 16, 16) uint8
    int q_lim,                      // e.g. 90
    int p_lim,                      // e.g. 88 (or 89)
    int max_hits,
    int *out_hits,                  // (max_hits, 6) int32
    int *stats_out                  // [n_q_le90, n_q_le89, n_q_le88, min_q, min_p_when_q_ok]
) {
    static const int Q_IDX[6] = {8, 6, 10, 12, 14, 15};
    static const int P_BASE[4] = {1, 3, 5, 7};

    int n_hits = 0;
    int n_q90 = 0, n_q89 = 0, n_q88 = 0;
    int min_q = 96, min_p = 96;

    // Pre-pack block_raw into uint16_t bitmasks per (h, l) for super-fast ANF!
    uint16_t raw16[92][16];
    for (int h = 0; h < 92; h++) {
        for (int l = 0; l < 16; l++) {
            uint16_t v = 0;
            const unsigned char *p = block_raw + (h * 16 + l) * 16;
            for (int m = 0; m < 16; m++) v |= (uint16_t)(p[m] & 1) << m;
            raw16[h][l] = v;
        }
    }

    for (int a0 = 0; a0 < 128; a0++) {
        for (int a3 = 0; a3 < 128; a3++) {
            // Apply high-controlled low shift: l -> l ^ (bit0(a0&(h^92)) + 8*bit0(a3&(h^92)))
            uint16_t y[92][16];
            for (int h = 0; h < 92; h++) {
                int sh = (popc(a0 & (h ^ 92)) & 1) | ((popc(a3 & (h ^ 92)) & 1) << 3);
                for (int l = 0; l < 16; l++) {
                    y[h][l] = raw16[h][l ^ sh];
                }
            }
            // Subtract bank 0 and compute 4-bit ANF on l
            uint16_t y0[16];
            memcpy(y0, y[0], sizeof(y0));
            for (int h = 0; h < 92; h++) {
                for (int l = 0; l < 16; l++) y[h][l] ^= y0[l];
                // 4-step Mobius transform
                for (int b = 1; b <= 8; b <<= 1) {
                    for (int l = 0; l < 16; l++) {
                        if (l & b) y[h][l] ^= y[h][l ^ b];
                    }
                }
            }
            // Pack columns v[j][m] as 91-bit masks over h = 1..91 (bit h-1)
            u128_t vcol[16][16];
            for (int j = 0; j < 16; j++) {
                for (int m = 0; m < 16; m++) {
                    uint64_t lo = 0, hi = 0;
                    for (int h = 1; h < 65; h++) {
                        if ((y[h][j] >> m) & 1) lo |= (1ULL << (h - 1));
                    }
                    for (int h = 65; h < 92; h++) {
                        if ((y[h][j] >> m) & 1) hi |= (1ULL << (h - 65));
                    }
                    vcol[j][m].lo = lo;
                    vcol[j][m].hi = hi;
                }
            }

            for (int flip7 = 0; flip7 < 2; flip7++) {
                if (flip7) {
                    for (int m = 0; m < 16; m++) {
                        vcol[6][m].lo ^= vcol[7][m].lo;
                        vcol[6][m].hi ^= vcol[7][m].hi;
                    }
                }
                // Check rank of Q block (96 columns)
                u128_t qcols[96];
                for (int qi = 0; qi < 6; qi++) {
                    memcpy(qcols + 16 * qi, vcol[Q_IDX[qi]], 16 * sizeof(u128_t));
                }
                int rq = gf2_rank_91(qcols, 96);
                if (rq < min_q) min_q = rq;
                if (rq <= 90) n_q90++;
                if (rq <= 89) n_q89++;
                if (rq <= 88) n_q88++;

                if (rq > q_lim) continue;

                // Pre-build Basis91 for P_BASE = {1, 3, 5, 7} (64 columns)
                Basis91 B0;
                basis_init(&B0);
                for (int bi = 0; bi < 4; bi++) {
                    int colj = P_BASE[bi];
                    for (int m = 0; m < 16; m++) {
                        basis_add(&B0, vcol[colj][m].lo, vcol[colj][m].hi);
                    }
                }
                // Precompute 64 sheared options for col 2 and col 4
                u128_t opt2[64][16], opt4[64][16];
                memcpy(opt2[0], vcol[2], 16 * sizeof(u128_t));
                memcpy(opt4[0], vcol[4], 16 * sizeof(u128_t));
                for (int bit = 0; bit < 6; bit++) {
                    int step = 1 << bit;
                    const u128_t *qv = vcol[Q_IDX[bit]];
                    for (int s = 0; s < step; s++) {
                        for (int m = 0; m < 16; m++) {
                            opt2[s | step][m].lo = opt2[s][m].lo ^ qv[m].lo;
                            opt2[s | step][m].hi = opt2[s][m].hi ^ qv[m].hi;
                            opt4[s | step][m].lo = opt4[s][m].lo ^ qv[m].lo;
                            opt4[s | step][m].hi = opt4[s][m].hi ^ qv[m].hi;
                        }
                    }
                }
                // Scan all 64 x 64 shifts (s1, s2)!
                for (int s1 = 0; s1 < 64; s1++) {
                    Basis91 B1 = B0;
                    for (int m = 0; m < 16; m++) {
                        basis_add(&B1, opt2[s1][m].lo, opt2[s1][m].hi);
                    }
                    if (B1.rank > p_lim) continue; // Monotonicity pruning! Huge speedup!
                    for (int s2 = 0; s2 < 64; s2++) {
                        Basis91 B2 = B1;
                        for (int m = 0; m < 16; m++) {
                            basis_add(&B2, opt4[s2][m].lo, opt4[s2][m].hi);
                            if (B2.rank > p_lim && B2.rank >= min_p) break;
                        }
                        int rp = B2.rank;
                        if (rp < min_p) min_p = rp;
                        if (rp <= p_lim && n_hits < max_hits) {
                            out_hits[6 * n_hits + 0] = a0;
                            out_hits[6 * n_hits + 1] = a3;
                            out_hits[6 * n_hits + 2] = flip7;
                            out_hits[6 * n_hits + 3] = s1;
                            out_hits[6 * n_hits + 4] = s2;
                            out_hits[6 * n_hits + 5] = (rq << 8) | rp;
                            n_hits++;
                        }
                    }
                }
            }
        }
    }
    stats_out[0] = n_q90;
    stats_out[1] = n_q89;
    stats_out[2] = n_q88;
    stats_out[3] = min_q;
    stats_out[4] = min_p;
    return n_hits;
}
