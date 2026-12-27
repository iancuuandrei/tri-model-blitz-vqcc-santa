/* Clean-room Apache-2.0 C/AVX2 engine for Reachable-State Involution Compilation
 * on FeMoCo76o113e (VQCC Task 3).
 *
 * Implements:
 *   1. solve_paired_block      : FWHT-scored dual-subspace search & paired-plane drawing
 *                                supporting iterative multi-constraint FWHT dropping (d <= 32).
 *   2. find_witnesses_gray     : Gray-code quadratic witness finder for D_h(x) = L_h x ^ Q(x)
 *                                over k_mix <= 30 bits across all 76 high rows simultaneously.
 *   3. find_free_R_basis       : Fast Gray-code Free-R basis finder for dual-slice mixed-high
 *                                peeling (solves G'_r * F'_r = r*Z mod W0 with F'_r|_{S_2} = r*X_2).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

typedef unsigned __int128 u128;

static inline int ctz128(u128 a) {
    uint64_t lo = (uint64_t)a;
    if (lo) return __builtin_ctzll(lo);
    return 64 + __builtin_ctzll((uint64_t)(a >> 64));
}

static inline int parity128(u128 a) {
    return __builtin_parityll((uint64_t)a) ^ __builtin_parityll((uint64_t)(a >> 64));
}

static inline u128 load128(const uint64_t *p) {
    return ((u128)p[1] << 64) | (u128)p[0];
}

static inline void store128(uint64_t *p, u128 v) {
    p[0] = (uint64_t)v;
    p[1] = (uint64_t)(v >> 64);
}

typedef struct {
    u128 piv[128];
    u128 tag[128];
} Mat128;

static int mat_push(Mat128 *m, u128 a, u128 t) {
    while (a) {
        int j = ctz128(a);
        if (!m->piv[j]) {
            m->piv[j] = a;
            m->tag[j] = t;
            return j;
        }
        a ^= m->piv[j];
        t ^= m->tag[j];
    }
    return -1;
}

static u128 mat_solve(const Mat128 *m, u128 a) {
    u128 t = 0;
    while (a) {
        int j = ctz128(a);
        if (!m->piv[j]) return (u128)-1;
        a ^= m->piv[j];
        t ^= m->tag[j];
    }
    return t;
}

static int mat_nullspace(const Mat128 *m, int n, uint32_t *out) {
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        if (!m->piv[i]) {
            u128 x = ((u128)1) << i;
            for (int j = i - 1; j >= 0; j--) {
                if (m->piv[j] && parity128(x & m->piv[j])) {
                    x ^= ((u128)1) << j;
                }
            }
            out[cnt++] = (uint32_t)x;
        }
    }
    return cnt;
}

static inline uint32_t contract_low(u128 v, int L, uint32_t s) {
    uint32_t x = 0;
    uint32_t mask = (1u << L) - 1u;
    while (s) {
        int bit = __builtin_ctz(s);
        s &= s - 1u;
        x ^= (uint32_t)(v >> (bit * L));
    }
    return x & mask;
}

typedef struct {
    uint32_t s;
    u128 fan;
    int ng;
    uint32_t G[16];
} Fiber;

typedef struct {
    uint32_t s, y, z;
} PairRes;

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

/* Compute FWHT scores for dropping 1 constraint from phi[0..d-1] (d <= 20).
 * mode == 0: exact odd-nullity gain (final drop step).
 * mode == 1: general progress score (weights odd nullity 3x, even nullity 1x for intermediate drops).
 */
static void compute_fwht_scores(const u128 *phi, int d, int L, int b, int mode, int32_t *scores) {
    int sz = 1 << d;
    memset(scores, 0, (size_t)sz * sizeof(int32_t));
    uint32_t dep[24];
    for (uint32_t s = 1; s < (1u << b); s++) {
        Mat128 m;
        memset(&m, 0, sizeof(m));
        int ndep = 0;
        for (int i = 0; i < d; i++) {
            u128 r = (u128)contract_low(phi[i], L, s);
            u128 c = ((u128)1) << i;
            if (mat_push(&m, r, c) < 0) {
                dep[ndep++] = (uint32_t)(c ^ mat_solve(&m, r));
            }
        }
        int nullity = L - (d - ndep);
        if (nullity < 0) continue;
        int mult = 0;
        if (mode == 0) {
            if ((nullity & 1) == 0) continue;
            mult = 1;
        } else {
            if (nullity >= L) continue;
            mult = (nullity & 1) ? 3 : 1;
        }
        int base_w = (ndep <= 18) ? (1 << (18 - ndep)) : 1;
        int weight = base_w * mult;
        uint32_t g = 0;
        int lim = 1 << ndep;
        for (int i = 0; i < lim; i++) {
            if (i) g ^= dep[__builtin_ctz((uint32_t)i)];
            scores[g] += weight;
        }
    }
    /* Fast Walsh-Hadamard Transform */
    for (int h = 1; h < sz; h <<= 1) {
        for (int j = 0; j < sz; j += (h << 1)) {
            for (int i = j; i < j + h; i++) {
                int32_t x = scores[i];
                int32_t y = scores[i + h];
                scores[i] = x + y;
                scores[i + h] = x - y;
            }
        }
    }
    scores[0] = -1;
}

static void drop_constraint_inplace(u128 *Q, int *nQ, int x) {
    int d = *nQ;
    int k = __builtin_ctz((uint32_t)x);
    for (int j = k + 1; j < d; j++) {
        if ((x >> j) & 1) Q[j] ^= Q[k];
    }
    for (int j = k; j < d - 1; j++) Q[j] = Q[j + 1];
    *nQ = d - 1;
}

static int build_fibers(const u128 *Q, int nQ, int L, int b, Fiber *fibers) {
    int nf = 0;
    for (uint32_t s = 1; s < (1u << b); s++) {
        Mat128 m;
        memset(&m, 0, sizeof(m));
        for (int i = 0; i < nQ; i++) {
            mat_push(&m, (u128)contract_low(Q[i], L, s), 0);
        }
        uint32_t G[16];
        int ng = mat_nullspace(&m, L, G);
        if (ng < 2) continue;
        u128 fan = 0;
        uint32_t tmp = s;
        while (tmp) {
            int bit = __builtin_ctz(tmp);
            tmp &= tmp - 1u;
            fan |= ((u128)1) << (bit * L);
        }
        fibers[nf].s = s;
        fibers[nf].fan = fan;
        fibers[nf].ng = ng;
        for (int j = 0; j < ng; j++) fibers[nf].G[j] = G[j];
        nf++;
    }
    return nf;
}

static int draw_pairs_aligned(Fiber *fibers, int nf, int target_rank, uint64_t *rng, uint32_t align_v, PairRes *out_pairs) {
    for (int i = nf - 1; i > 0; i--) {
        int j = (int)(xorshift64(rng) % (uint64_t)(i + 1));
        Fiber tmp = fibers[i]; fibers[i] = fibers[j]; fibers[j] = tmp;
    }
    Mat128 m;
    memset(&m, 0, sizeof(m));
    int np = 0;
    int need_pairs = target_rank / 2;
    for (int fi = 0; fi < nf && np < need_pairs; fi++) {
        Fiber *f = &fibers[fi];
        uint32_t B[16];
        int ng = f->ng;
        for (int i = 0; i < ng; i++) B[i] = f->G[i];
        for (int i = ng - 1; i > 0; i--) {
            int j = (int)(xorshift64(rng) % (uint64_t)(i + 1));
            uint32_t t = B[i]; B[i] = B[j]; B[j] = t;
        }
        for (int i = 1; i < ng; i++) {
            if (xorshift64(rng) & 1) B[i] ^= B[xorshift64(rng) % (uint64_t)i];
        }
        /* If align_v != 0, ensure at least one element of every pair has odd(vec & align_v) == 1
         * by mixing an odd basis element into even basis elements if one exists in this fiber! */
        if (align_v) {
            int odd_idx = -1;
            for (int i = 0; i < ng; i++) {
                if (__builtin_parity(B[i] & align_v)) { odd_idx = i; break; }
            }
            if (odd_idx >= 0) {
                uint32_t ov = B[odd_idx];
                if (odd_idx != 0) { B[odd_idx] = B[0]; B[0] = ov; }
                for (int i = 1; i < ng; i++) {
                    if (!__builtin_parity(B[i] & align_v)) B[i] ^= ov;
                }
            }
        }
        uint32_t prev = 0;
        int last = -1;
        for (int i = 0; i < ng; i++) {
            int piv = mat_push(&m, f->fan * (u128)B[i], 0);
            if (piv < 0) continue;
            if (last < 0) {
                last = piv;
                prev = B[i];
            } else {
                out_pairs[np].s = f->s;
                out_pairs[np].y = prev;
                out_pairs[np].z = B[i];
                np++;
                last = -1;
                if (np == need_pairs) break;
            }
        }
        if (last >= 0) m.piv[last] = 0;
    }
    if (2 * np < target_rank && target_rank - 2 * np == 1) {
        for (int fi = 0; fi < nf; fi++) {
            Fiber *f = &fibers[fi];
            for (int i = 0; i < f->ng; i++) {
                if (mat_push(&m, f->fan * (u128)f->G[i], 0) >= 0) {
                    out_pairs[np].s = f->s;
                    out_pairs[np].y = f->G[i];
                    out_pairs[np].z = f->G[(i + 1) % f->ng];
                    return np + 1;
                }
            }
        }
        return -1;
    }
    return (2 * np >= target_rank) ? np : -1;
}

static int try_solve_Q(
    const u128 *Q, int nQ, int L, int b, int n_rows, int rank, int need_pairs,
    const uint64_t *rows_u128, Fiber *fibers, uint64_t *rng, uint32_t align_v,
    int check_need, u128 c_mask, uint32_t need_mask,
    uint64_t *out_buf, int *found, int max_sols
) {
    int nf = build_fibers(Q, nQ, L, b, fibers);
    int cap = 0;
    Mat128 all_m;
    memset(&all_m, 0, sizeof(all_m));
    int dim = 0;
    for (int i = 0; i < nf; i++) {
        cap += fibers[i].ng / 2;
        for (int j = 0; j < fibers[i].ng; j++) {
            if (mat_push(&all_m, fibers[i].fan * (u128)fibers[i].G[j], 0) >= 0) dim++;
        }
    }
    if (cap * 2 < rank || dim < rank) return 0;

    PairRes pairs[72];
    int got = 0;
    int max_reps = 128;
    if (check_need) {
        max_reps = 256 * (1 << (b > 5 ? (b - 5) : 0));
        if (max_reps > 4096) max_reps = 4096;
    }
    for (int rep = 0; rep < max_reps && *found < max_sols; rep++) {
        int np = draw_pairs_aligned(fibers, nf, rank, rng, align_v, pairs);
        if (np != need_pairs) continue;

        Mat128 M;
        memset(&M, 0, sizeof(M));
        int ok_m = 1;
        for (int j = 0; j < np; j++) {
            u128 fan = 0;
            uint32_t tmp = pairs[j].s;
            while (tmp) {
                int bit = __builtin_ctz(tmp);
                tmp &= tmp - 1u;
                fan |= ((u128)1) << (bit * L);
            }
            mat_push(&M, fan * (u128)pairs[j].y, ((u128)1) << (2 * j));
            mat_push(&M, fan * (u128)pairs[j].z, ((u128)1) << (2 * j + 1));
        }
        u128 Hvec[144];
        memset(Hvec, 0, sizeof(Hvec));
        for (int r = 0; r < n_rows; r++) {
            u128 sol = mat_solve(&M, load128(rows_u128 + 2 * r));
            if (sol == (u128)-1) { ok_m = 0; break; }
            while (sol) {
                int idx = ctz128(sol);
                Hvec[idx] |= ((u128)1) << r;
                sol &= sol - 1;
            }
        }
        if (!ok_m) continue;
        if (check_need) {
            uint32_t m_par = 0;
            for (int j = 0; j < np; j++) {
                u128 f_v = Hvec[2 * j];
                u128 g_v = Hvec[2 * j + 1];
                int f76 = parity128(f_v & c_mask);
                int g76 = parity128(g_v & c_mask);
                int c_fg = parity128((f_v & g_v) & c_mask);
                if ((f76 & g76) ^ c_fg) {
                    m_par ^= pairs[j].s;
                }
            }
            if (m_par != need_mask) continue;
        }
        uint64_t *dst = out_buf + (size_t)(*found) * 512;
        for (int j = 0; j < np; j++) {
            dst[0] = pairs[j].s;
            dst[1] = pairs[j].y;
            dst[2] = pairs[j].z;
            store128(dst + 3, Hvec[2 * j]);
            store128(dst + 5, Hvec[2 * j + 1]);
            dst += 7;
        }
        (*found)++;
        got++;
    }
    return got;
}

static int pick_top_k(const int32_t *scores, int sz, int k, int *order) {
    int top_k = (sz - 1 < k) ? (sz - 1) : k;
    int32_t *top_sc = (int32_t *)malloc((size_t)top_k * sizeof(int32_t));
    for (int i = 0; i < top_k; i++) { order[i] = -1; top_sc[i] = -1; }
    for (int x = 1; x < sz; x++) {
        int32_t sc = scores[x];
        if (sc <= top_sc[top_k - 1]) continue;
        int pos = top_k - 1;
        while (pos > 0 && sc > top_sc[pos - 1]) {
            top_sc[pos] = top_sc[pos - 1];
            order[pos] = order[pos - 1];
            pos--;
        }
        top_sc[pos] = sc;
        order[pos] = x;
    }
    int cnt = 0;
    for (int i = 0; i < top_k; i++) if (order[i] > 0) cnt++;
    free(top_sc);
    return cnt;
}

/* Main paired-block entry point.
 * `n_drop` can be 0, 1, or >= 2 (iterative FWHT dropping!).
 * Supports d <= 36 (if d > 19, first randomly drops to min(19, d) in outer trials,
 * then runs greedy iterative FWHT dropping down to d - n_drop!).
 */
API int solve_paired_block_full(
    int L,
    int b,
    int n_rows,
    const uint64_t *rows_u128,
    const uint64_t *phi0_u128,
    int d,
    int n_drop,
    uint64_t seed,
    uint32_t align_v,
    int check_need,
    uint64_t c_lo,
    uint64_t c_hi,
    uint32_t need_mask,
    uint64_t *out_buf,
    int max_sols,
    int *out_npairs
) {
    if (L * b > 126 || b > 10 || L > 15 || d > 60 || n_drop < 0 || n_drop > d) return 0;
    uint64_t rng = seed ? seed : 0x243f6a8885a308d3ULL;
    u128 P_orig[64];
    for (int i = 0; i < d; i++) P_orig[i] = load128(phi0_u128 + 2 * i);
    u128 c_mask = (((u128)c_hi) << 64) | (u128)c_lo;

    int d_target = d - n_drop;
    int rank = L * b - d_target;
    int need_pairs = (rank + 1) / 2;
    *out_npairs = need_pairs;

    Fiber *fibers = (Fiber *)malloc((size_t)(1 << b) * sizeof(Fiber));
    int found = 0;

    if (n_drop == 0) {
        try_solve_Q(P_orig, d, L, b, n_rows, rank, need_pairs, rows_u128, fibers, &rng, align_v, check_need, c_mask, need_mask, out_buf, &found, max_sols);
        free(fibers);
        return found;
    }

    int max_fwht_d = (d <= 19) ? d : 19;
    if (d_target >= max_fwht_d) {
        for (int tr = 0; tr < 48 && found < max_sols; tr++) {
            u128 Q[64];
            int nQ = d;
            for (int i = 0; i < d; i++) Q[i] = P_orig[i];
            while (nQ > d_target) {
                uint64_t mask = 0;
                int wlim = (nQ > 60) ? 60 : nQ;
                while (mask == 0) mask = xorshift64(&rng) & ((1ULL << wlim) - 1ULL);
                int k = __builtin_ctzll(mask);
                for (int j = k + 1; j < nQ; j++) {
                    if ((mask >> j) & 1ULL) Q[j] ^= Q[k];
                }
                for (int j = k; j < nQ - 1; j++) Q[j] = Q[j + 1];
                nQ--;
            }
            try_solve_Q(Q, nQ, L, b, n_rows, rank, need_pairs, rows_u128, fibers, &rng, align_v, check_need, c_mask, need_mask, out_buf, &found, max_sols);
        }
        free(fibers);
        return found;
    }

    int32_t *scores = (int32_t *)malloc((size_t)(1 << max_fwht_d) * sizeof(int32_t));
    int order[128];

    if (n_drop == 1 && d <= 19) {
        compute_fwht_scores(P_orig, d, L, b, 0, scores);
        int nc = pick_top_k(scores, 1 << d, 96, order);
        for (int ci = 0; ci < nc && found < max_sols; ci++) {
            u128 Q[32];
            int nQ = d;
            for (int i = 0; i < d; i++) Q[i] = P_orig[i];
            drop_constraint_inplace(Q, &nQ, order[ci]);
            try_solve_Q(Q, nQ, L, b, n_rows, rank, need_pairs, rows_u128, fibers, &rng, align_v, check_need, c_mask, need_mask, out_buf, &found, max_sols);
        }
    } else {
        int n_paths = (d > 19) ? 18 : 10;
        for (int path = 0; path < n_paths && found < max_sols; path++) {
            u128 Q[64];
            int nQ = d;
            for (int i = 0; i < d; i++) Q[i] = P_orig[i];

            while (nQ > 18) {
                uint64_t mask = 0;
                int wlim = (nQ > 60) ? 60 : nQ;
                while (mask == 0) mask = xorshift64(&rng) & ((1ULL << wlim) - 1ULL);
                int k = __builtin_ctzll(mask);
                for (int j = k + 1; j < nQ; j++) {
                    if ((mask >> j) & 1ULL) Q[j] ^= Q[k];
                }
                for (int j = k; j < nQ - 1; j++) Q[j] = Q[j + 1];
                nQ--;
            }

            while (nQ > d_target + 1) {
                compute_fwht_scores(Q, nQ, L, b, 1, scores);
                int nc = pick_top_k(scores, 1 << nQ, 12, order);
                if (nc == 0) break;
                int pick = (path == 0) ? 0 : (int)(xorshift64(&rng) % (uint64_t)nc);
                drop_constraint_inplace(Q, &nQ, order[pick]);
            }

            if (nQ == d_target + 1) {
                compute_fwht_scores(Q, nQ, L, b, 0, scores);
                int nc = pick_top_k(scores, 1 << nQ, 24, order);
                for (int ci = 0; ci < nc && found < max_sols; ci++) {
                    u128 Q2[32];
                    int nQ2 = nQ;
                    for (int i = 0; i < nQ; i++) Q2[i] = Q[i];
                    drop_constraint_inplace(Q2, &nQ2, order[ci]);
                    try_solve_Q(Q2, nQ2, L, b, n_rows, rank, need_pairs, rows_u128, fibers, &rng, align_v, check_need, c_mask, need_mask, out_buf, &found, max_sols);
                }
            } else if (nQ == d_target) {
                try_solve_Q(Q, nQ, L, b, n_rows, rank, need_pairs, rows_u128, fibers, &rng, align_v, check_need, c_mask, need_mask, out_buf, &found, max_sols);
            }
        }
    }

    free(scores);
    free(fibers);
    return found;
}

API int solve_paired_block_aligned(
    int L, int b, int n_rows,
    const uint64_t *rows_u128, const uint64_t *phi0_u128,
    int d, int n_drop, uint64_t seed, uint32_t align_v,
    uint64_t *out_buf, int max_sols, int *out_npairs
) {
    return solve_paired_block_full(L, b, n_rows, rows_u128, phi0_u128, d, n_drop, seed, align_v, 0, 0ULL, 0ULL, 0u, out_buf, max_sols, out_npairs);
}

API int solve_paired_block(
    int L, int b, int n_rows,
    const uint64_t *rows_u128, const uint64_t *phi0_u128,
    int d, int n_drop, uint64_t seed,
    uint64_t *out_buf, int max_sols, int *out_npairs
) {
    return solve_paired_block_full(L, b, n_rows, rows_u128, phi0_u128, d, n_drop, seed, 0u, 0, 0ULL, 0ULL, 0u, out_buf, max_sols, out_npairs);
}

/* Fast Gray-code quadratic witness search for D_h(x) = L_h x ^ Q(x) == target[h]
 * across all n_rows (<= 160) high rows simultaneously!
 * Supports k_mix <= 30.
 */
API int find_witnesses_gray(
    int k_mix,
    int n_rows,
    const uint32_t *L_cols,
    const uint32_t *Q_pairs,
    const uint32_t *targets,
    uint64_t max_steps,
    uint8_t *out_found,
    uint32_t *out_x
) {
    if (k_mix <= 0 || k_mix > 30 || n_rows <= 0 || n_rows > 160) return 0;
    uint32_t cur_L[160];
    int rem_idx[160];
    int n_rem = 0;
    uint32_t cur_Q = 0;
    uint32_t x = 0;

    memset(out_found, 0, (size_t)n_rows);
    memset(out_x, 0, (size_t)n_rows * sizeof(uint32_t));
    for (int h = 0; h < n_rows; h++) {
        cur_L[h] = targets[h];
        if (cur_L[h] == 0) {
            out_found[h] = 1;
            out_x[h] = 0;
        } else {
            rem_idx[n_rem++] = h;
        }
    }
    int found_cnt = n_rows - n_rem;
    if (n_rem == 0) return found_cnt;

    uint32_t Q_mat[32][32];
    for (int a = 0; a < k_mix; a++) {
        for (int b = 0; b < k_mix; b++) {
            Q_mat[a][b] = Q_pairs[a * k_mix + b];
        }
    }

    uint64_t limit = (1ULL << k_mix);
    if (max_steps < limit) limit = max_steps;

    for (uint64_t step = 1; step < limit && n_rem > 0; step++) {
        int bit = __builtin_ctzll(step);
        uint32_t dq = Q_mat[bit][bit];
        uint32_t xm = x & ~(1u << bit);
        const uint32_t *qrow = Q_mat[bit];
        while (xm) {
            int j = __builtin_ctz(xm);
            xm &= xm - 1u;
            dq ^= qrow[j];
        }
        cur_Q ^= dq;
        x ^= (1u << bit);

        const uint32_t *L_col_bit = L_cols + (size_t)bit * n_rows;
        int w_pos = 0;
        for (int ri = 0; ri < n_rem; ri++) {
            int h = rem_idx[ri];
            uint32_t v = cur_L[h] ^ L_col_bit[h];
            cur_L[h] = v;
            if (v == cur_Q) {
                out_found[h] = 1;
                out_x[h] = x;
                found_cnt++;
            } else {
                rem_idx[w_pos++] = h;
            }
        }
        n_rem = w_pos;
    }
    return found_cnt;
}

/* Masked Gray-code quadratic witness finder: checks ((L_h x ^ Q(x) ^ targets[h]) & live_masks[h]) == 0!
 * Respects zero-parent dead-cell don't-cares on peeled slices -> unlocks H_0=54..55 and 4-selector builds!
 */
API int find_witnesses_gray_masked(
    int k_mix,
    int n_rows,
    const uint32_t *L_cols,
    const uint32_t *Q_pairs,
    const uint32_t *targets,
    const uint32_t *live_masks,
    uint64_t max_steps,
    uint8_t *out_found,
    uint32_t *out_x
) {
    if (k_mix <= 0 || k_mix > 30 || n_rows <= 0 || n_rows > 160) return 0;
    uint32_t cur_L[160];
    int rem_idx[160];
    int n_rem = 0;
    uint32_t cur_Q = 0;
    uint32_t x = 0;

    memset(out_found, 0, (size_t)n_rows);
    memset(out_x, 0, (size_t)n_rows * sizeof(uint32_t));
    for (int h = 0; h < n_rows; h++) {
        cur_L[h] = targets[h];
        if ((cur_L[h] & live_masks[h]) == 0) {
            out_found[h] = 1;
            out_x[h] = 0;
        } else {
            rem_idx[n_rem++] = h;
        }
    }
    int found_cnt = n_rows - n_rem;
    if (n_rem == 0) return found_cnt;

    uint32_t Q_mat[32][32];
    for (int a = 0; a < k_mix; a++) {
        for (int b = 0; b < k_mix; b++) {
            Q_mat[a][b] = Q_pairs[a * k_mix + b];
        }
    }

    uint64_t limit = (1ULL << k_mix);
    if (max_steps < limit) limit = max_steps;

    for (uint64_t step = 1; step < limit && n_rem > 0; step++) {
        int bit = __builtin_ctzll(step);
        uint32_t dq = Q_mat[bit][bit];
        uint32_t xm = x & ~(1u << bit);
        const uint32_t *qrow = Q_mat[bit];
        while (xm) {
            int j = __builtin_ctz(xm);
            xm &= xm - 1u;
            dq ^= qrow[j];
        }
        cur_Q ^= dq;
        x ^= (1u << bit);

        const uint32_t *L_col_bit = L_cols + (size_t)bit * n_rows;
        int w_pos = 0;
        for (int ri = 0; ri < n_rem; ri++) {
            int h = rem_idx[ri];
            uint32_t v = cur_L[h] ^ L_col_bit[h];
            cur_L[h] = v;
            if (((v ^ cur_Q) & live_masks[h]) == 0) {
                out_found[h] = 1;
                out_x[h] = x;
                found_cnt++;
            } else {
                rem_idx[w_pos++] = h;
            }
        }
        n_rem = w_pos;
    }
    return found_cnt;
}

/* Fast Gray-code Free-R basis solver for dual-slice mixed-high peeling!
 * Searches r in F_2^{k_mix} for `k_mix` linearly independent vectors r such that
 *   rhs(r) = L(r) ^ Q(r)  lies in  span( M_0(r), ..., M_{d_K-1}(r) )
 * where each M_u(r) = XOR_{j: r_j=1} A[j * d_K + u] is a k_mix-bit uint32_t!
 *
 * Parameters:
 *   k_mix    : dimension of r and rhs (<= 30)
 *   d_K      : dimension of kernel K_2 = {f in W_0 : f|_{S_2} = 0} (<= 24)
 *   A_mat    : uint32_t[k_mix * d_K] — A_mat[j * d_K + u]
 *   L_vec    : uint32_t[k_mix]       — linear part of rhs(r)
 *   Q_pairs  : uint32_t[k_mix*k_mix] — symmetric quadratic part of rhs(r)
 *   max_steps: Gray-code search limit (up to 1 << k_mix)
 *   out_r    : uint32_t[k_mix]       — linearly independent solutions r found
 *   out_c    : uint32_t[k_mix]       — corresponding d_K-bit kernel coeffs c for each out_r
 * Returns number of linearly independent r vectors found (up to k_mix).
 */
API int find_free_R_basis(
    int k_mix,
    int d_K,
    const uint32_t *A_mat,
    const uint32_t *L_vec,
    const uint32_t *Q_pairs,
    uint64_t max_steps,
    uint32_t *out_r,
    uint32_t *out_c
) {
    if (k_mix <= 0 || k_mix > 30 || d_K < 0 || d_K > 24) return 0;

    uint32_t M_cur[24];
    memset(M_cur, 0, sizeof(M_cur));
    uint32_t Q_mat[32][32];
    for (int a = 0; a < k_mix; a++) {
        for (int b = 0; b < k_mix; b++) {
            Q_mat[a][b] = Q_pairs[a * k_mix + b];
        }
    }

    uint32_t R_piv[32];
    memset(R_piv, 0, sizeof(R_piv));
    int n_found = 0;

    uint32_t r = 0;
    uint32_t cur_L = 0;
    uint32_t cur_Q = 0;

    uint64_t limit = (1ULL << k_mix);
    if (max_steps < limit) limit = max_steps;

    for (uint64_t step = 1; step < limit && n_found < k_mix; step++) {
        int bit = __builtin_ctzll(step);
        const uint32_t *arow = A_mat + (size_t)bit * d_K;
        for (int u = 0; u < d_K; u++) {
            M_cur[u] ^= arow[u];
        }
        cur_L ^= L_vec[bit];
        uint32_t dq = Q_mat[bit][bit];
        uint32_t rm = r & ~(1u << bit);
        const uint32_t *qrow = Q_mat[bit];
        while (rm) {
            int j = __builtin_ctz(rm);
            rm &= rm - 1u;
            dq ^= qrow[j];
        }
        cur_Q ^= dq;
        r ^= (1u << bit);

        uint32_t rhs = cur_L ^ cur_Q;
        /* Check if rhs in span(M_cur[0..d_K-1]) using tiny inline pivot elimination! */
        uint32_t piv_v[24];
        int piv_b[24];
        uint32_t piv_c[24];
        int np = 0;
        uint32_t c_sol = 0;
        if (rhs != 0) {
            for (int u = 0; u < d_K; u++) {
                uint32_t v = M_cur[u];
                if (!v) continue;
                uint32_t cm = (1u << u);
                for (int p = 0; p < np; p++) {
                    if ((v >> piv_b[p]) & 1u) {
                        v ^= piv_v[p];
                        cm ^= piv_c[p];
                    }
                }
                if (v) {
                    int pb = __builtin_ctz(v);
                    piv_v[np] = v;
                    piv_b[np] = pb;
                    piv_c[np] = cm;
                    np++;
                    if ((rhs >> pb) & 1u) {
                        rhs ^= v;
                        c_sol ^= cm;
                        if (rhs == 0) break;
                    }
                }
            }
        }
        if (rhs == 0) {
            /* Valid r! Check if linearly independent of R_piv! */
            uint32_t rv = r;
            int added = 0;
            while (rv) {
                int pb = __builtin_ctz(rv);
                if (!R_piv[pb]) {
                    R_piv[pb] = rv;
                    added = 1;
                    break;
                }
                rv ^= R_piv[pb];
            }
            if (added) {
                out_r[n_found] = r;
                out_c[n_found] = c_sol;
                n_found++;
            }
        }
    }
    return n_found;
}

/* Bit-sliced exact degree-4 witness finder across all 76 rows simultaneously
 * for Tier-1 mixed-high products p^{(1)}_0..p^{(1)}_{k1-1} feeding Tier-2 p^{(2)}_0..p^{(2)}_{k2-1}
 * and W output writes q_0..q_{W-1}!
 *
 * Uses random xorshift64 sampling of x in F_2^{k1} (up to max_trials) and checks all 76 rows
 * in parallel using 128-bit bitmasks (2 uint64_t ops per gate!).
 * Respects per-output live_mask (dead cells treated as don't-cares!).
 */
API int find_tier1_witnesses_bitsliced(
    int k1,
    int k2,
    int W_cnt,
    int m,
    const uint32_t *gamma2,       /* k2 masks in F_2^{k1} */
    const uint32_t *delta2,       /* k2 masks in F_2^{k1} */
    const uint64_t *G2_u128,      /* 2*k2 uint64_t (76-bit masks) */
    const uint64_t *F2_u128,      /* 2*k2 uint64_t */
    const uint32_t *a1_w,         /* W_cnt masks in F_2^{k1} */
    const uint32_t *b1_w,         /* W_cnt masks in F_2^{k1} */
    const uint32_t *a2_w,         /* W_cnt masks in F_2^{k2} */
    const uint32_t *b2_w,         /* W_cnt masks in F_2^{k2} */
    const uint64_t *Gw_u128,      /* 2*W_cnt uint64_t */
    const uint64_t *Fw_u128,      /* 2*W_cnt uint64_t */
    const uint32_t *Sw_u32,       /* W_cnt m-bit masks */
    const uint64_t *targ_u128,    /* 2*m uint64_t (target per output across 76 rows) */
    const uint64_t *live_u128,    /* 2*m uint64_t (1 = live, 0 = dead don't-care) */
    uint64_t max_trials,
    int stop_at_rows,
    uint64_t seed,
    uint8_t *out_found,           /* 76 bytes */
    uint32_t *out_x               /* 76 uint32_t */
) {
    if (k1 <= 0 || k1 > 30 || k2 <= 0 || k2 > 30 || W_cnt <= 0 || W_cnt > 256 || m <= 0 || m > 32) return 0;
    const u128 ALL76 = (((u128)1) << 76) - 1;
    u128 G2[32], F2[32], Gw[256], Fw[256], targ[32], live[32];
    for (int t = 0; t < k2; t++) {
        G2[t] = load128(G2_u128 + 2 * t) & ALL76;
        F2[t] = load128(F2_u128 + 2 * t) & ALL76;
    }
    for (int i = 0; i < W_cnt; i++) {
        Gw[i] = load128(Gw_u128 + 2 * i) & ALL76;
        Fw[i] = load128(Fw_u128 + 2 * i) & ALL76;
    }
    for (int o = 0; o < m; o++) {
        targ[o] = load128(targ_u128 + 2 * o) & ALL76;
        live[o] = load128(live_u128 + 2 * o) & ALL76;
    }

    /* Precompute per-output write index lists? Or loop writes and XOR into out[o]!
     * Even faster: precompute for each write i the list of set bits in a2_w[i], b2_w[i], Sw_u32[i]
     * OR just use __builtin_ctz loops (very fast in -O3!).
     */
    memset(out_found, 0, 76);
    memset(out_x, 0, 76 * sizeof(uint32_t));
    u128 rem_mask = ALL76;
    int found_cnt = 0;

    /* Check x = 0 first */
    {
        u128 hit = rem_mask;
        for (int o = 0; o < m; o++) hit &= ~(targ[o] & live[o]);
        while (hit) {
            int h = ctz128(hit);
            hit &= hit - 1;
            out_found[h] = 1;
            out_x[h] = 0;
            rem_mask &= ~(((u128)1) << h);
            found_cnt++;
        }
    }

    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    uint32_t xmask = (k1 == 32) ? 0xFFFFFFFFu : ((1u << k1) - 1u);
    u128 dy2[32];
    u128 out_bits[32];

    for (uint64_t tr = 0; tr < max_trials && rem_mask && found_cnt < stop_at_rows; tr++) {
        uint32_t x = (uint32_t)(xorshift64(&rng)) & xmask;
        if (x == 0) continue;

        /* Compute Tier-2 shifts dy2[t] across all 76 rows */
        for (int t = 0; t < k2; t++) {
            int gs = __builtin_parity(gamma2[t] & x);
            int fs = __builtin_parity(delta2[t] & x);
            u128 v = 0;
            if (fs) v ^= G2[t];
            if (gs) v ^= F2[t];
            if (gs & fs) v ^= ALL76;
            dy2[t] = v;
        }

        for (int o = 0; o < m; o++) out_bits[o] = 0;

        /* Accumulate all W_cnt writes */
        for (int i = 0; i < W_cnt; i++) {
            u128 dG = __builtin_parity(a1_w[i] & x) ? ALL76 : 0;
            uint32_t m2 = a2_w[i];
            while (m2) {
                int t = __builtin_ctz(m2);
                m2 &= m2 - 1u;
                dG ^= dy2[t];
            }
            u128 dF = __builtin_parity(b1_w[i] & x) ? ALL76 : 0;
            m2 = b2_w[i];
            while (m2) {
                int t = __builtin_ctz(m2);
                m2 &= m2 - 1u;
                dF ^= dy2[t];
            }
            u128 dq = (Gw[i] & dF) ^ (Fw[i] & dG) ^ (dG & dF);
            if (!dq) continue;
            uint32_t sm = Sw_u32[i];
            while (sm) {
                int o = __builtin_ctz(sm);
                sm &= sm - 1u;
                out_bits[o] ^= dq;
            }
        }

        /* Check match against targ across all remaining rows at once! */
        u128 hit = rem_mask;
        for (int o = 0; o < m; o++) {
            hit &= ~((out_bits[o] ^ targ[o]) & live[o]);
            if (!hit) break;
        }
        while (hit) {
            int h = ctz128(hit);
            hit &= hit - 1;
            out_found[h] = 1;
            out_x[h] = x;
            rem_mask &= ~(((u128)1) << h);
            found_cnt++;
        }
    }
    return found_cnt;
}

/* =========================================================================
 * Fast Clean-Room 3+8 Paired-Plane Solver (L=7, m <= 32, target 95-96 pairs!)
 * Enumerates all 2,667 2D subspaces (y, z) of F_2^7, grows Q of dim d_target
 * inside phi0 (dim d_phi <= 80) by greedy pair-survival maximization, and draws
 * an exact full-rank paired cover of rank = 7*m - d_target!
 * ========================================================================= */
typedef struct {
    uint64_t w[4];
} u256;

static inline int u256_is_zero(u256 a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0;
}

static inline int u256_ctz(u256 a) {
    if (a.w[0]) return __builtin_ctzll(a.w[0]);
    if (a.w[1]) return 64 + __builtin_ctzll(a.w[1]);
    if (a.w[2]) return 128 + __builtin_ctzll(a.w[2]);
    return 192 + __builtin_ctzll(a.w[3]);
}

static inline u256 u256_xor(u256 a, u256 b) {
    u256 r;
    r.w[0] = a.w[0] ^ b.w[0]; r.w[1] = a.w[1] ^ b.w[1];
    r.w[2] = a.w[2] ^ b.w[2]; r.w[3] = a.w[3] ^ b.w[3];
    return r;
}

static inline u256 make_tensor_38(uint32_t s, uint8_t y, int m) {
    u256 r = {{0, 0, 0, 0}};
    for (int l = 0; l < 7; l++) {
        if (!((y >> l) & 1)) continue;
        int bit0 = l * m;
        int wi = bit0 >> 6;
        int sh = bit0 & 63;
        r.w[wi] ^= ((uint64_t)s) << sh;
        if (sh + m > 64) {
            r.w[wi + 1] ^= ((uint64_t)s) >> (64 - sh);
        }
    }
    return r;
}

typedef struct {
    u256 piv[256];
    int has[256];
} Mat256;

static int mat256_push(Mat256 *mat, u256 a) {
    while (!u256_is_zero(a)) {
        int j = u256_ctz(a);
        if (!mat->has[j]) {
            mat->piv[j] = a;
            mat->has[j] = 1;
            return j;
        }
        a = u256_xor(a, mat->piv[j]);
    }
    return -1;
}

typedef struct {
    uint32_t s;
    uint8_t y, z;
} Pair38;

/* Find nullspace vectors of k_eq m-bit rows (m <= 32). Returns number of basis vectors (<= 8). */
static int nullspace_u32(const uint32_t *rows, int k_eq, int m, uint32_t *out_ns, int max_ns) {
    uint32_t piv[32];
    memset(piv, 0, sizeof(piv));
    for (int i = 0; i < k_eq; i++) {
        uint32_t v = rows[i];
        while (v) {
            int j = __builtin_ctz(v);
            if (!piv[j]) { piv[j] = v; break; }
            v ^= piv[j];
        }
    }
    /* Back-substitute pivots */
    for (int j = m - 1; j >= 0; j--) {
        if (!piv[j]) continue;
        for (int i = 0; i < j; i++) {
            if (piv[i] && ((piv[i] >> j) & 1u)) piv[i] ^= piv[j];
        }
    }
    int cnt = 0;
    for (int f = 0; f < m && cnt < max_ns; f++) {
        if (!piv[f]) {
            uint32_t x = 1u << f;
            for (int j = 0; j < m; j++) {
                if (piv[j] && ((piv[j] >> f) & 1u)) x |= (1u << j);
            }
            out_ns[cnt++] = x;
        }
    }
    return cnt;
}

static void expand_q7(const uint32_t q[7], uint32_t qy[128]) {
    qy[0] = 0;
    for (int y = 1; y < 128; y++) {
        int l = __builtin_ctz(y);
        qy[y] = qy[y ^ (1 << l)] ^ q[l];
    }
}

static void fwht_i32(int32_t *a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                int32_t u = a[i + j];
                int32_t v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
}

API int solve_38_pairs(
    int m,
    int d_phi,
    int d_target,
    const uint32_t *phi_7, /* d_phi * 7 uint32_t */
    uint64_t seed,
    int n_restarts,
    uint32_t *out_s,       /* capacity 128 */
    uint32_t *out_y,
    uint32_t *out_z,
    int *out_npairs
) {
    if (m <= 0 || m > 32 || d_phi <= 0 || d_phi > 96 || d_target < 0 || d_target > d_phi || d_target > 40) return 0;
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    int target_rank = 7 * m - d_target;
    int need_pairs = (target_rank + 1) / 2;
    *out_npairs = need_pairs;

    /* Precompute all 2,667 canonical 2D subspaces of F_2^7 */
    uint8_t pl_y[2700], pl_z[2700];
    int n_planes = 0;
    for (int y = 1; y < 128; y++) {
        for (int z = y + 1; z < 128; z++) {
            int yz = y ^ z;
            if (yz > z) {
                pl_y[n_planes] = (uint8_t)y;
                pl_z[n_planes] = (uint8_t)z;
                n_planes++;
            }
        }
    }

    const int MAX_POOL = 524288;
    Pair38 *pool = (Pair38 *)malloc((size_t)MAX_POOL * sizeof(Pair38));
    Pair38 *pool2 = (Pair38 *)malloc((size_t)MAX_POOL * sizeof(Pair38));
    const int FWHT_MAX_K = 18;
    int32_t *hist = (int32_t *)malloc((size_t)(1 << FWHT_MAX_K) * sizeof(int32_t));

    /* Plane pivot states for exact plane-rank scored Q growth from d=0 up to d_init! */
    uint32_t *pl_piv = (uint32_t *)malloc((size_t)n_planes * 32 * sizeof(uint32_t));
    int *pl_rk = (int *)malloc((size_t)n_planes * sizeof(int));

    int d_init = (m - 6) / 2;
    if (d_init < 1) d_init = 1;
    if (d_init > d_target) d_init = d_target;

    for (int rst = 0; rst < n_restarts; rst++) {
        uint32_t Q[44][7];
        uint32_t Qy[44][128];
        Mat256 q_ind;
        memset(&q_ind, 0, sizeof(q_ind));
        memset(pl_piv, 0, (size_t)n_planes * 32 * sizeof(uint32_t));
        memset(pl_rk, 0, (size_t)n_planes * sizeof(int));
        int cur_d = 0;

        /* Build Q from 0 -> d_init using exact plane-rank scoring (especially for cur_d >= d_init - 4)! */
        while (cur_d < d_init) {
            int n_cand = (cur_d >= d_init - 4) ? 256 : ((cur_d >= d_init - 6) ? 64 : 1);
            double best_sc = -1.0;
            uint32_t best_q[7] = {0};
            u256 best_qvec = {{0,0,0,0}};
            uint32_t cand_qy[128];

            for (int ci = 0; ci < n_cand; ci++) {
                uint32_t q[7] = {0,0,0,0,0,0,0};
                u256 qvec = {{0,0,0,0}};
                int ok_ind = 0;
                for (int tries = 0; tries < 16; tries++) {
                    memset(q, 0, sizeof(q));
                    for (int i = 0; i < d_phi; i++) {
                        if (xorshift64(&rng) & 1ULL) {
                            for (int l = 0; l < 7; l++) q[l] ^= phi_7[i * 7 + l];
                        }
                    }
                    qvec.w[0] = qvec.w[1] = qvec.w[2] = qvec.w[3] = 0;
                    for (int l = 0; l < 7; l++) qvec = u256_xor(qvec, make_tensor_38(q[l], (uint8_t)(1 << l), m));
                    Mat256 tmp = q_ind;
                    if (mat256_push(&tmp, qvec) >= 0) { ok_ind = 1; break; }
                }
                if (!ok_ind) continue;
                if (n_cand == 1) {
                    memcpy(best_q, q, sizeof(best_q));
                    best_qvec = qvec;
                    best_sc = 1.0;
                    break;
                }
                expand_q7(q, cand_qy);
                double sc = 0.0;
                for (int pi = 0; pi < n_planes; pi++) {
                    const uint32_t *pv = pl_piv + (size_t)pi * 32;
                    int rk = pl_rk[pi];
                    uint32_t v1 = cand_qy[pl_y[pi]];
                    uint32_t v2 = cand_qy[pl_z[pi]];
                    while (v1) {
                        int b = __builtin_ctz(v1);
                        if (pv[b]) v1 ^= pv[b]; else break;
                    }
                    int add = 0;
                    int b1 = -1;
                    if (v1) { add = 1; b1 = __builtin_ctz(v1); }
                    while (v2) {
                        int b = __builtin_ctz(v2);
                        if (pv[b]) v2 ^= pv[b];
                        else if (b == b1) v2 ^= v1;
                        else break;
                    }
                    if (v2) add++;
                    int k_rem = m - (rk + add);
                    if (k_rem > 0) sc += (double)(1ULL << (k_rem > 20 ? 20 : k_rem));
                }
                if (sc > best_sc) {
                    best_sc = sc;
                    memcpy(best_q, q, sizeof(best_q));
                    best_qvec = qvec;
                }
            }
            mat256_push(&q_ind, best_qvec);
            memcpy(Q[cur_d], best_q, 7 * sizeof(uint32_t));
            expand_q7(best_q, Qy[cur_d]);
            for (int pi = 0; pi < n_planes; pi++) {
                uint32_t *pv = pl_piv + (size_t)pi * 32;
                uint32_t vs[2] = { Qy[cur_d][pl_y[pi]], Qy[cur_d][pl_z[pi]] };
                for (int t = 0; t < 2; t++) {
                    uint32_t v = vs[t];
                    while (v) {
                        int b = __builtin_ctz(v);
                        if (!pv[b]) { pv[b] = v; pl_rk[pi]++; break; }
                        v ^= pv[b];
                    }
                }
            }
            cur_d++;
        }

        /* Enumerate all surviving (s, y, z) pairs at d_init */
        int npool = 0;
        uint32_t eqs[88];
        uint32_t ns[10];
        for (int pi = 0; pi < n_planes && npool < MAX_POOL - 64; pi++) {
            uint8_t y = pl_y[pi], z = pl_z[pi];
            for (int i = 0; i < cur_d; i++) {
                eqs[2 * i]     = Qy[i][y];
                eqs[2 * i + 1] = Qy[i][z];
            }
            int k_ns = nullspace_u32(eqs, 2 * cur_d, m, ns, 8);
            if (k_ns == 0) continue;
            int lim = 1 << (k_ns > 6 ? 6 : k_ns);
            for (int cm = 1; cm < lim && npool < MAX_POOL; cm++) {
                uint32_t sv = 0;
                for (int b = 0; b < 6; b++) if ((cm >> b) & 1) sv ^= ns[b];
                pool[npool].s = sv;
                pool[npool].y = y;
                pool[npool].z = z;
                npool++;
            }
        }

        /* FWHT-guided greedy growth of Q from d_init up to d_target! */
        int ok_grow = 1;
        while (cur_d < d_target) {
            if (npool < need_pairs) { ok_grow = 0; break; }
            int rem_dim = d_phi - cur_d;
            int K = rem_dim < FWHT_MAX_K ? rem_dim : FWHT_MAX_K;
            int n_proj = (cur_d >= d_target - 5) ? 10 : 4;
            int best_cnt = -1;
            uint32_t best_q[7] = {0};
            u256 best_qvec = {{0,0,0,0}};

            for (int pr = 0; pr < n_proj; pr++) {
                /* Draw K basis vectors linearly independent of Q (and each other) */
                uint32_t Bq[18][7];
                uint32_t Bqy[18][128];
                Mat256 tmp_ind = q_ind;
                int got = 0;
                while (got < K) {
                    uint32_t q[7] = {0,0,0,0,0,0,0};
                    u256 qvec = {{0,0,0,0}};
                    for (int i = 0; i < d_phi; i++) {
                        if (xorshift64(&rng) & 1ULL) {
                            for (int l = 0; l < 7; l++) q[l] ^= phi_7[i * 7 + l];
                        }
                    }
                    for (int l = 0; l < 7; l++) qvec = u256_xor(qvec, make_tensor_38(q[l], (uint8_t)(1 << l), m));
                    if (mat256_push(&tmp_ind, qvec) >= 0) {
                        memcpy(Bq[got], q, 7 * sizeof(uint32_t));
                        expand_q7(q, Bqy[got]);
                        got++;
                    }
                }

                int N_h = 1 << K;
                memset(hist, 0, (size_t)N_h * sizeof(int32_t));
                for (int p = 0; p < npool; p++) {
                    uint32_t s = pool[p].s;
                    uint8_t y = pool[p].y, z = pool[p].z;
                    uint32_t u = 0, v = 0;
                    for (int bi = 0; bi < K; bi++) {
                        u |= ((uint32_t)__builtin_parity(Bqy[bi][y] & s)) << bi;
                        v |= ((uint32_t)__builtin_parity(Bqy[bi][z] & s)) << bi;
                    }
                    hist[0]++;
                    hist[u]++;
                    hist[v]++;
                    hist[u ^ v]++;
                }
                fwht_i32(hist, N_h);

                int best_alpha = -1;
                int32_t best_h = -1;
                for (int a = 1; a < N_h; a++) {
                    if (hist[a] > best_h) {
                        best_h = hist[a];
                        best_alpha = a;
                    }
                }
                int cnt_a = (int)(best_h >> 2);
                if (cnt_a > best_cnt && best_alpha > 0) {
                    best_cnt = cnt_a;
                    memset(best_q, 0, sizeof(best_q));
                    for (int bi = 0; bi < K; bi++) {
                        if ((best_alpha >> bi) & 1) {
                            for (int l = 0; l < 7; l++) best_q[l] ^= Bq[bi][l];
                        }
                    }
                    u256 qv = {{0,0,0,0}};
                    for (int l = 0; l < 7; l++) qv = u256_xor(qv, make_tensor_38(best_q[l], (uint8_t)(1 << l), m));
                    best_qvec = qv;
                }
            }

            if (best_cnt < need_pairs) { ok_grow = 0; break; }
            mat256_push(&q_ind, best_qvec);
            memcpy(Q[cur_d], best_q, 7 * sizeof(uint32_t));
            expand_q7(best_q, Qy[cur_d]);
            int np2 = 0;
            for (int p = 0; p < npool; p++) {
                uint32_t s = pool[p].s;
                if (!__builtin_parity(Qy[cur_d][pool[p].y] & s) && !__builtin_parity(Qy[cur_d][pool[p].z] & s)) {
                    pool2[np2++] = pool[p];
                }
            }
            Pair38 *sw = pool; pool = pool2; pool2 = sw;
            npool = np2;
            cur_d++;
        }
        if (!ok_grow || npool < need_pairs) continue;

        /* Try drawing need_pairs independent pairs covering target_rank dimensions! */
        for (int rep = 0; rep < 48; rep++) {
            for (int i = npool - 1; i > 0; i--) {
                int j = (int)(xorshift64(&rng) % (uint64_t)(i + 1));
                Pair38 t = pool[i]; pool[i] = pool[j]; pool[j] = t;
            }
            Mat256 cov;
            memset(&cov, 0, sizeof(cov));
            int np = 0;
            int rank_cov = 0;
            for (int p = 0; p < npool && rank_cov < target_rank; p++) {
                u256 vy = make_tensor_38(pool[p].s, pool[p].y, m);
                u256 vz = make_tensor_38(pool[p].s, pool[p].z, m);
                Mat256 backup = cov;
                int p1 = mat256_push(&cov, vy);
                int p2 = mat256_push(&cov, vz);
                if (p1 >= 0 && p2 >= 0) {
                    out_s[np] = pool[p].s;
                    out_y[np] = pool[p].y;
                    out_z[np] = pool[p].z;
                    np++;
                    rank_cov += 2;
                } else if (rank_cov == target_rank - 1 && (p1 >= 0 || p2 >= 0)) {
                    out_s[np] = pool[p].s;
                    out_y[np] = pool[p].y;
                    out_z[np] = pool[p].z;
                    np++;
                    rank_cov += 1;
                } else {
                    cov = backup;
                }
            }
            if (rank_cov == target_rank && np == need_pairs) {
                free(pool); free(pool2); free(hist); free(pl_piv); free(pl_rk);
                return 1;
            }
        }
    }
    free(pool); free(pool2); free(hist); free(pl_piv); free(pl_rk);
    return 0;
}
