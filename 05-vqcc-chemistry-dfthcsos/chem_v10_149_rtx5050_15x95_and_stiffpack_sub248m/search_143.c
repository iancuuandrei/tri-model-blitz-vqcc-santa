// SPDX-License-Identifier: Apache-2.0
// V10-TITAN #143 Generalized Bit-Packed GF(2) Shear & Rank Search Kernel (search_143.c)
// Supports ANY H_work <= 128 and ANY m <= 24 for BOTH:
//   1) `search_l12_shears_gen`: exhaustive L12-preserving (a0, a3) in [0..127]^2 x flip7 x (s1, s2) in [0..63]^2
//   2) `search_b555_shears_gen`: fast GL(11,2) bank-preserving shears (c0..c3 in 0..127) + optional M4 in GL(4,2)
//      x (32x32 shifts for P) x (32x32 shifts for Q) for L=15 balanced_555!
// 100% Clean-Room Apache-2.0, single-threaded, < 2 MB RAM!
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __declspec(dllexport)

typedef struct {
    uint64_t lo;
    uint64_t hi; // supports up to 128 rows (H_work - 1 <= 127)
} u128_t;

typedef struct {
    uint64_t b_lo[128];
    uint64_t b_hi[128];
    uint64_t mask_lo;
    uint64_t mask_hi;
    int rank;
} Basis128;

static inline void basis_init(Basis128 *B) {
    B->mask_lo = 0;
    B->mask_hi = 0;
    B->rank = 0;
}

static inline void basis_add(Basis128 *B, uint64_t lo, uint64_t hi) {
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

static inline int gf2_rank_128(const u128_t *cols, int ncols) {
    Basis128 B;
    basis_init(&B);
    for (int i = 0; i < ncols; i++) {
        basis_add(&B, cols[i].lo, cols[i].hi);
    }
    return B.rank;
}

static inline int popc(unsigned int x) { return __builtin_popcount(x); }

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// -----------------------------------------------------------------------------
// 1) Generalized L12-preserving shear search for ANY H_work <= 128, m <= 24!
//    block_raw: (H_work, 16, m) uint8 row-major
//    h_fix: h_last (A // 16) when rem16 != 0, or 0 when rem16 == 0
//    Applies l -> l ^ (popc(a0 & (h ^ h_fix)) & 1) ^ ((popc(a3 & (h ^ h_fix)) & 1) << 3)
//    Note: when h == h_fix, shift == 0 (tail bank fixed!).
//    If rem16 == 0, every bank is full so h_fix=0 is equally valid.
// -----------------------------------------------------------------------------
EXPORT int search_l12_shears_gen(
    const unsigned char *block_raw,
    int H_work,
    int m,
    int h_fix,
    int q_lim,
    int p_lim,
    int max_hits,
    int *out_hits,   // (max_hits, 6) int32: [a0, a3, flip7, s1, s2, (rq << 8) | rp]
    int *stats_out   // [n_q_ok, min_q, min_p]
) {
    static const int Q_IDX[6] = {8, 6, 10, 12, 14, 15};
    static const int P_BASE[4] = {1, 3, 5, 7};
    if (H_work < 2 || H_work > 128 || m < 1 || m > 24) return -1;

    int n_hits = 0, n_q_ok = 0;
    int min_q = 6 * m, min_p = 6 * m;

    uint32_t raw32[128][16];
    for (int h = 0; h < H_work; h++) {
        for (int l = 0; l < 16; l++) {
            uint32_t v = 0;
            const unsigned char *p = block_raw + (h * 16 + l) * m;
            for (int c = 0; c < m; c++) v |= (uint32_t)(p[c] & 1) << c;
            raw32[h][l] = v;
        }
    }

    uint32_t y[128][16];
    u128_t vcol[16][24];
    u128_t qcols[144];
    u128_t opt2[64][24], opt4[64][24];

    for (int a0 = 0; a0 < 128; a0++) {
        for (int a3 = 0; a3 < 128; a3++) {
            if (n_hits >= max_hits) goto done_l12;
            for (int h = 0; h < H_work; h++) {
                int sh = (popc((unsigned)(a0 & (h ^ h_fix))) & 1)
                       | ((popc((unsigned)(a3 & (h ^ h_fix))) & 1) << 3);
                for (int l = 0; l < 16; l++) {
                    y[h][l] = raw32[h][l ^ sh];
                }
            }
            uint32_t y0[16];
            memcpy(y0, y[0], sizeof(y0));
            for (int h = 0; h < H_work; h++) {
                for (int l = 0; l < 16; l++) y[h][l] ^= y0[l];
                for (int b = 1; b <= 8; b <<= 1) {
                    for (int l = 0; l < 16; l++) {
                        if (l & b) y[h][l] ^= y[h][l ^ b];
                    }
                }
            }
            int h_split = H_work < 65 ? H_work : 65;
            for (int j = 0; j < 16; j++) {
                for (int c = 0; c < m; c++) {
                    uint64_t lo = 0, hi = 0;
                    for (int h = 1; h < h_split; h++) {
                        if ((y[h][j] >> c) & 1U) lo |= (1ULL << (h - 1));
                    }
                    for (int h = 65; h < H_work; h++) {
                        if ((y[h][j] >> c) & 1U) hi |= (1ULL << (h - 65));
                    }
                    vcol[j][c].lo = lo;
                    vcol[j][c].hi = hi;
                }
            }

            for (int flip7 = 0; flip7 < 2; flip7++) {
                if (flip7) {
                    for (int c = 0; c < m; c++) {
                        vcol[6][c].lo ^= vcol[7][c].lo;
                        vcol[6][c].hi ^= vcol[7][c].hi;
                    }
                }
                for (int qi = 0; qi < 6; qi++) {
                    memcpy(qcols + m * qi, vcol[Q_IDX[qi]], (size_t)m * sizeof(u128_t));
                }
                int rq = gf2_rank_128(qcols, 6 * m);
                if (rq < min_q) min_q = rq;
                if (rq <= q_lim) n_q_ok++;
                if (rq > q_lim) continue;

                Basis128 B0;
                basis_init(&B0);
                for (int bi = 0; bi < 4; bi++) {
                    int colj = P_BASE[bi];
                    for (int c = 0; c < m; c++) {
                        basis_add(&B0, vcol[colj][c].lo, vcol[colj][c].hi);
                    }
                }
                if (B0.rank > p_lim) continue;

                memcpy(opt2[0], vcol[2], (size_t)m * sizeof(u128_t));
                memcpy(opt4[0], vcol[4], (size_t)m * sizeof(u128_t));
                for (int bit = 0; bit < 6; bit++) {
                    int step = 1 << bit;
                    const u128_t *qv = vcol[Q_IDX[bit]];
                    for (int s = 0; s < step; s++) {
                        for (int c = 0; c < m; c++) {
                            opt2[s | step][c].lo = opt2[s][c].lo ^ qv[c].lo;
                            opt2[s | step][c].hi = opt2[s][c].hi ^ qv[c].hi;
                            opt4[s | step][c].lo = opt4[s][c].lo ^ qv[c].lo;
                            opt4[s | step][c].hi = opt4[s][c].hi ^ qv[c].hi;
                        }
                    }
                }
                for (int s1 = 0; s1 < 64; s1++) {
                    Basis128 B1 = B0;
                    for (int c = 0; c < m; c++) basis_add(&B1, opt2[s1][c].lo, opt2[s1][c].hi);
                    if (B1.rank > p_lim) continue;
                    for (int s2 = 0; s2 < 64; s2++) {
                        Basis128 B2 = B1;
                        for (int c = 0; c < m; c++) {
                            basis_add(&B2, opt4[s2][c].lo, opt4[s2][c].hi);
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
done_l12:
    stats_out[0] = n_q_ok;
    stats_out[1] = min_q;
    stats_out[2] = min_p;
    return n_hits;
}

// -----------------------------------------------------------------------------
// 2) Generalized L=15 balanced_555 shear search for ANY H_work <= 128, m <= 24!
//    Tests `n_trials` bank-preserving shears:
//        l -> M4_inv[l ^ sh(h)]  where sh(h) = bit-vector of (c_k . (h ^ h_fix)) for k=0..3
//    Note: if `allow_m4 != 0` (when rem16 in {0, 1}), samples random M4 in GL(4,2) (plus c0..c3=0
//    pure GL(4,2) axes maps first!); if `allow_m4 == 0`, uses M4 = I_4 and samples c0..c3 in 0..127!
//    Each hit writes 12 ints:
//        [r0, r1, r2, r3, c0, c1, c2, c3, s1, s2, s4, s8]
//    and `out_ranks` writes 3 ints per hit: [rR, rP, rQ].
// -----------------------------------------------------------------------------
static void sample_gl4(uint64_t *rng, int rows4[4]) {
    while (1) {
        int b[4] = {0, 0, 0, 0};
        int ok = 1;
        for (int i = 0; i < 4; i++) {
            int r = (int)(splitmix64(rng) & 15ULL);
            rows4[i] = r;
            int x = r;
            for (int k = 3; k >= 0; k--) {
                if ((x >> k) & 1) {
                    if (b[k]) x ^= b[k];
                    else { b[k] = x; break; }
                }
            }
            if (!x) { ok = 0; break; }
        }
        if (ok) return;
    }
}

EXPORT int search_b555_shears_gen(
    const unsigned char *block_raw, // (H_work, 16, m) uint8
    int H_work,
    int m,
    int h_fix,
    int allow_m4,
    int r_lim,
    int p_lim,
    int q_lim,
    int n_trials,
    uint64_t seed,
    int max_hits,
    int *out_hits,   // (max_hits, 12) int32
    int *out_ranks,  // (max_hits, 3) int32
    int *stats_out   // [n_r_ok, min_r, min_p, min_q]
) {
    static const int R_IDX[5] = {5, 6, 9, 10, 15};
    static const int P_BASE[3] = {3, 7, 11};
    static const int Q_BASE[3] = {12, 13, 14};
    if (H_work < 2 || H_work > 128 || m < 1 || m > 24) return -1;

    uint32_t raw32[128][16];
    for (int h = 0; h < H_work; h++) {
        for (int l = 0; l < 16; l++) {
            uint32_t v = 0;
            const unsigned char *p = block_raw + (h * 16 + l) * m;
            for (int c = 0; c < m; c++) v |= (uint32_t)(p[c] & 1) << c;
            raw32[h][l] = v;
        }
    }

    uint64_t rng = seed ^ 0x243f6a8885a308d3ULL;
    int n_hits = 0, n_r_ok = 0;
    int min_r = 5 * m, min_p = 5 * m, min_q = 5 * m;
    int h_split = H_work < 65 ? H_work : 65;

    uint32_t y[128][16];
    u128_t vcol[16][24];
    u128_t rcols[120];
    u128_t optA[32][24], optB[32][24];

    for (int tr = 0; tr < n_trials && n_hits < max_hits; tr++) {
        int rows4[4] = {1, 2, 4, 8};
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        if (tr > 0) {
            if (allow_m4) {
                sample_gl4(&rng, rows4);
                // First half pure GL(4,2) (c=0 -> ultra-sparse CX bracket!), second half full GL(11,2)!
                if (tr > n_trials / 2) {
                    uint64_t rv = splitmix64(&rng);
                    c0 = (int)(rv & 127ULL);
                    c1 = (int)((rv >> 7) & 127ULL);
                    c2 = (int)((rv >> 14) & 127ULL);
                    c3 = (int)((rv >> 21) & 127ULL);
                }
            } else {
                uint64_t rv = splitmix64(&rng);
                c0 = (int)(rv & 127ULL);
                c1 = (int)((rv >> 7) & 127ULL);
                c2 = (int)((rv >> 14) & 127ULL);
                c3 = (int)((rv >> 21) & 127ULL);
            }
        }
        // Build forward map l' = M4 * l (so inv_m4[l'] = l, and for rotated table: y[h][l'] = raw[h][inv_m4[l' ^ sh(h)]])
        // Specifically: M_gl maps (l, h) -> (M4 * l ^ sh(h), h), so inverse maps (l', h) -> (M4^{-1} (l' ^ sh(h)), h)!
        int inv_m4[16];
        for (int l = 0; l < 16; l++) {
            int lp = 0;
            for (int b = 0; b < 4; b++) {
                if (popc((unsigned)(rows4[b] & l)) & 1) lp |= (1 << b);
            }
            inv_m4[lp] = l;
        }
        for (int h = 0; h < H_work; h++) {
            int hh = h ^ h_fix;
            int sh = (popc((unsigned)(c0 & hh)) & 1)
                   | ((popc((unsigned)(c1 & hh)) & 1) << 1)
                   | ((popc((unsigned)(c2 & hh)) & 1) << 2)
                   | ((popc((unsigned)(c3 & hh)) & 1) << 3);
            for (int lp = 0; lp < 16; lp++) {
                y[h][lp] = raw32[h][inv_m4[lp ^ sh]];
            }
        }
        uint32_t y0[16];
        memcpy(y0, y[0], sizeof(y0));
        for (int h = 0; h < H_work; h++) {
            for (int l = 0; l < 16; l++) y[h][l] ^= y0[l];
            for (int b = 1; b <= 8; b <<= 1) {
                for (int l = 0; l < 16; l++) {
                    if (l & b) y[h][l] ^= y[h][l ^ b];
                }
            }
        }
        // Pack ONLY R_IDX columns first for ultra-fast early reject!
        for (int ri = 0; ri < 5; ri++) {
            int j = R_IDX[ri];
            for (int c = 0; c < m; c++) {
                uint64_t lo = 0, hi = 0;
                for (int h = 1; h < h_split; h++) {
                    if ((y[h][j] >> c) & 1U) lo |= (1ULL << (h - 1));
                }
                for (int h = 65; h < H_work; h++) {
                    if ((y[h][j] >> c) & 1U) hi |= (1ULL << (h - 65));
                }
                vcol[j][c].lo = lo;
                vcol[j][c].hi = hi;
                rcols[m * ri + c] = vcol[j][c];
            }
        }
        int rr = gf2_rank_128(rcols, 5 * m);
        if (rr < min_r) min_r = rr;
        if (rr > r_lim) continue;
        n_r_ok++;

        // Pack remaining 10 columns!
        static const int OTHER[10] = {1, 2, 3, 4, 7, 8, 11, 12, 13, 14};
        for (int oi = 0; oi < 10; oi++) {
            int j = OTHER[oi];
            for (int c = 0; c < m; c++) {
                uint64_t lo = 0, hi = 0;
                for (int h = 1; h < h_split; h++) {
                    if ((y[h][j] >> c) & 1U) lo |= (1ULL << (h - 1));
                }
                for (int h = 65; h < H_work; h++) {
                    if ((y[h][j] >> c) & 1U) hi |= (1ULL << (h - 65));
                }
                vcol[j][c].lo = lo;
                vcol[j][c].hi = hi;
            }
        }

        // Helper macro/lambda for 32x32 shift search on P (1,2) and Q (4,8)
        int best_p = 5 * m, best_s1 = 0, best_s2 = 0;
        {
            Basis128 B0;
            basis_init(&B0);
            for (int bi = 0; bi < 3; bi++)
                for (int c = 0; c < m; c++)
                    basis_add(&B0, vcol[P_BASE[bi]][c].lo, vcol[P_BASE[bi]][c].hi);
            if (B0.rank <= p_lim) {
                memcpy(optA[0], vcol[1], (size_t)m * sizeof(u128_t));
                memcpy(optB[0], vcol[2], (size_t)m * sizeof(u128_t));
                for (int bit = 0; bit < 5; bit++) {
                    int step = 1 << bit;
                    const u128_t *rv = vcol[R_IDX[bit]];
                    for (int s = 0; s < step; s++) {
                        for (int c = 0; c < m; c++) {
                            optA[s | step][c].lo = optA[s][c].lo ^ rv[c].lo;
                            optA[s | step][c].hi = optA[s][c].hi ^ rv[c].hi;
                            optB[s | step][c].lo = optB[s][c].lo ^ rv[c].lo;
                            optB[s | step][c].hi = optB[s][c].hi ^ rv[c].hi;
                        }
                    }
                }
                for (int s1 = 0; s1 < 32; s1++) {
                    Basis128 B1 = B0;
                    for (int c = 0; c < m; c++) basis_add(&B1, optA[s1][c].lo, optA[s1][c].hi);
                    if (B1.rank > p_lim) continue;
                    for (int s2 = 0; s2 < 32; s2++) {
                        Basis128 B2 = B1;
                        for (int c = 0; c < m; c++) {
                            basis_add(&B2, optB[s2][c].lo, optB[s2][c].hi);
                            if (B2.rank > p_lim && B2.rank >= best_p) break;
                        }
                        if (B2.rank < best_p) {
                            best_p = B2.rank;
                            best_s1 = s1;
                            best_s2 = s2;
                        }
                    }
                }
            }
        }
        if (best_p < min_p) min_p = best_p;
        if (best_p > p_lim) continue;

        int best_q = 5 * m, best_s4 = 0, best_s8 = 0;
        {
            Basis128 B0;
            basis_init(&B0);
            for (int bi = 0; bi < 3; bi++)
                for (int c = 0; c < m; c++)
                    basis_add(&B0, vcol[Q_BASE[bi]][c].lo, vcol[Q_BASE[bi]][c].hi);
            if (B0.rank <= q_lim) {
                memcpy(optA[0], vcol[4], (size_t)m * sizeof(u128_t));
                memcpy(optB[0], vcol[8], (size_t)m * sizeof(u128_t));
                for (int bit = 0; bit < 5; bit++) {
                    int step = 1 << bit;
                    const u128_t *rv = vcol[R_IDX[bit]];
                    for (int s = 0; s < step; s++) {
                        for (int c = 0; c < m; c++) {
                            optA[s | step][c].lo = optA[s][c].lo ^ rv[c].lo;
                            optA[s | step][c].hi = optA[s][c].hi ^ rv[c].hi;
                            optB[s | step][c].lo = optB[s][c].lo ^ rv[c].lo;
                            optB[s | step][c].hi = optB[s][c].hi ^ rv[c].hi;
                        }
                    }
                }
                for (int s4 = 0; s4 < 32; s4++) {
                    Basis128 B1 = B0;
                    for (int c = 0; c < m; c++) basis_add(&B1, optA[s4][c].lo, optA[s4][c].hi);
                    if (B1.rank > q_lim) continue;
                    for (int s8 = 0; s8 < 32; s8++) {
                        Basis128 B2 = B1;
                        for (int c = 0; c < m; c++) {
                            basis_add(&B2, optB[s8][c].lo, optB[s8][c].hi);
                            if (B2.rank > q_lim && B2.rank >= best_q) break;
                        }
                        if (B2.rank < best_q) {
                            best_q = B2.rank;
                            best_s4 = s4;
                            best_s8 = s8;
                        }
                    }
                }
            }
        }
        if (best_q < min_q) min_q = best_q;
        if (best_q <= q_lim && n_hits < max_hits) {
            int *h = out_hits + 12 * n_hits;
            h[0] = rows4[0]; h[1] = rows4[1]; h[2] = rows4[2]; h[3] = rows4[3];
            h[4] = c0; h[5] = c1; h[6] = c2; h[7] = c3;
            h[8] = best_s1; h[9] = best_s2; h[10] = best_s4; h[11] = best_s8;
            out_ranks[3 * n_hits + 0] = rr;
            out_ranks[3 * n_hits + 1] = best_p;
            out_ranks[3 * n_hits + 2] = best_q;
            n_hits++;
        }
    }
    stats_out[0] = n_r_ok;
    stats_out[1] = min_r;
    stats_out[2] = min_p;
    stats_out[3] = min_q;
    return n_hits;
}
