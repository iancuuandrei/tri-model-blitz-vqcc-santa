/* Fast GF(2) bit-packed linear algebra & Walsh dual-constraint search for VQCC Task 3.
 * Apache-2.0 License. Clean-room implementation.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static inline int ctz32(uint32_t x) {
    return __builtin_ctz(x);
}

/* Given K_s_masks[nK * num_s] (each uint32_t holds L bits of the matrix M_s row for basis vec k in 0..nK-1),
 * and an RNG seed, greedily select a linearly independent subspace D of K of max dimension c_dual
 * that keeps >= min_alive values of s having rank(M_s) <= L - 2.
 * Outputs chosen coefficient rows into out_coeffs[out_dim * nK] (uint8_t) and returns out_dim.
 */
API int greedy_dual_subspace(
    const uint32_t *K_s_masks,
    int nK,
    int num_s,
    int L,
    int max_steps,
    int n_cands,
    uint64_t seed,
    uint8_t *out_coeffs
) {
    if (nK <= 0 || num_s <= 0 || L < 2) return 0;
    uint32_t *s_basis = (uint32_t *)calloc((size_t)num_s * L, sizeof(uint32_t));
    int32_t *s_rank = (int32_t *)calloc((size_t)num_s, sizeof(int32_t));
    uint32_t *vm = (uint32_t *)malloc((size_t)num_s * sizeof(uint32_t));
    uint32_t *best_vred = (uint32_t *)malloc((size_t)num_s * sizeof(uint32_t));
    uint8_t *piv_rows = (uint8_t *)calloc((size_t)nK * nK, sizeof(uint8_t));
    int *piv_present = (int *)calloc((size_t)nK, sizeof(int));
    uint8_t *cand = (uint8_t *)malloc((size_t)nK);
    uint8_t *cc = (uint8_t *)malloc((size_t)nK);
    uint8_t *best_c = (uint8_t *)malloc((size_t)nK);
    uint8_t *best_cc = (uint8_t *)malloc((size_t)nK);

    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    #define NEXT_U64() (rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17, rng)

    int chosen = 0;
    if (max_steps > nK) max_steps = nK;

    for (int step = 0; step < max_steps; step++) {
        int64_t best_sc = -1;
        int best_alive = 0;
        int best_piv = -1;

        int total_tries = n_cands + (step == 0 ? nK : 0);
        for (int t = 0; t < total_tries; t++) {
            int any = 0;
            if (step == 0 && t < nK) {
                memset(cand, 0, nK);
                cand[t] = 1;
                any = 1;
            } else {
                /* Mix sparse (wt 2-4) and dense random combinations */
                memset(cand, 0, nK);
                if ((t & 3) == 0 && nK >= 2) {
                    int w = 1 + (int)(NEXT_U64() % 4);
                    for (int j = 0; j < w; j++) {
                        int idx = (int)(NEXT_U64() % (uint64_t)nK);
                        cand[idx] ^= 1;
                    }
                    for (int j = 0; j < nK; j++) if (cand[j]) { any = 1; break; }
                } else {
                    for (int j = 0; j < nK; j++) {
                        cand[j] = (uint8_t)(NEXT_U64() & 1);
                        any |= cand[j];
                    }
                }
            }
            if (!any) continue;

            memcpy(cc, cand, nK);
            for (int p = 0; p < nK; p++) {
                if (piv_present[p] && cc[p]) {
                    const uint8_t *pr = piv_rows + (size_t)p * nK;
                    for (int j = p; j < nK; j++) cc[j] ^= pr[j];
                }
            }
            int piv = -1;
            for (int j = 0; j < nK; j++) {
                if (cc[j]) { piv = j; break; }
            }
            if (piv < 0) continue;

            /* Compute vm[s] = XOR_{k: cand[k]} K_s_masks[k * num_s + s] */
            memset(vm, 0, (size_t)num_s * sizeof(uint32_t));
            for (int k = 0; k < nK; k++) {
                if (cand[k]) {
                    const uint32_t *row = K_s_masks + (size_t)k * num_s;
                    for (int s = 0; s < num_s; s++) vm[s] ^= row[s];
                }
            }

            /* Reduce vm[s] against s_basis[s*L ..] and score */
            int64_t sc = 0;
            int alive = 0;
            for (int s = 0; s < num_s; s++) {
                int r = s_rank[s];
                if (r > L - 2) {
                    vm[s] = 0; /* already dead, don't care */
                    continue;
                }
                uint32_t v = vm[s];
                const uint32_t *sb = s_basis + (size_t)s * L;
                while (v) {
                    int b = ctz32(v);
                    uint32_t pivv = sb[b];
                    if (pivv) {
                        v ^= pivv;
                    } else {
                        break;
                    }
                }
                vm[s] = v;
                int nr = r + (v != 0 ? 1 : 0);
                if (nr <= L - 2) {
                    alive++;
                    int slack = (L - 1 - nr);
                    sc += (int64_t)slack * slack;
                }
            }
            if (sc > best_sc) {
                best_sc = sc;
                best_alive = alive;
                best_piv = piv;
                memcpy(best_c, cand, nK);
                memcpy(best_cc, cc, nK);
                memcpy(best_vred, vm, (size_t)num_s * sizeof(uint32_t));
            }
        }
        if (best_piv < 0 || best_alive == 0) break;

        piv_present[best_piv] = 1;
        memcpy(piv_rows + (size_t)best_piv * nK, best_cc, nK);
        memcpy(out_coeffs + (size_t)chosen * nK, best_c, nK);
        chosen++;

        for (int s = 0; s < num_s; s++) {
            uint32_t v = best_vred[s];
            if (v && s_rank[s] <= L - 2) {
                int b = ctz32(v);
                s_basis[(size_t)s * L + b] = v;
                s_rank[s]++;
            }
        }
    }

    free(s_basis); free(s_rank); free(vm); free(best_vred);
    free(piv_rows); free(piv_present); free(cand); free(cc);
    free(best_c); free(best_cc);
    return chosen;
}

/* Fast GF(2) rank of a bit-packed matrix of shape (rows, words * 64).
 * Input M is modified in place (copies internally? No, caller passes scratch).
 */
API int gf2_rank_packed(uint64_t *M, int rows, int words) {
    int piv_row = 0;
    for (int w = 0; w < words && piv_row < rows; w++) {
        for (int b = 0; b < 64 && piv_row < rows; b++) {
            uint64_t mask = 1ULL << b;
            int found = -1;
            for (int r = piv_row; r < rows; r++) {
                if (M[(size_t)r * words + w] & mask) { found = r; break; }
            }
            if (found < 0) continue;
            if (found != piv_row) {
                uint64_t *r1 = M + (size_t)piv_row * words;
                uint64_t *r2 = M + (size_t)found * words;
                for (int k = w; k < words; k++) {
                    uint64_t tmp = r1[k]; r1[k] = r2[k]; r2[k] = tmp;
                }
            }
            const uint64_t *pr = M + (size_t)piv_row * words;
            for (int r = piv_row + 1; r < rows; r++) {
                if (M[(size_t)r * words + w] & mask) {
                    uint64_t *rr = M + (size_t)r * words;
                    for (int k = w; k < words; k++) rr[k] ^= pr[k];
                }
            }
            piv_row++;
        }
    }
    return piv_row;
}
