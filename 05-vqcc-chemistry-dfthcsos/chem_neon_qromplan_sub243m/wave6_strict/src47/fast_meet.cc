// SPDX-License-Identifier: Apache-2.0
// Ultra-fast exact hash-table Meet-in-the-Middle for C-4 Narrow(V) row-killing.
// Given two n_cols-column matrices X0, Y0 over GF(2)^d (d <= 26, n_cols <= 15)
// plus nx free basis matrices FX[0..nx-1] and ny free basis matrices FY[0..ny-1],
// finds masks (ax, ay) such that rank(X(ax) | Y(ay)) <= d - missing (missing in {1, 2}).
// Uses exact canonical RREF keys of 1-dim or 2-dim left nullspaces in O((2^nx + 2^ny) * C(2^k, m)).
#include <cstdint>
#include <vector>
#include <cstring>
#include <algorithm>

using u32 = uint32_t;
using u64 = uint64_t;

static inline u64 canon2(u32 u, u32 v) {
    if (u < v) std::swap(u, v);
    int p1 = 31 - __builtin_clz(u);
    if ((v >> p1) & 1u) v ^= u;
    int p2 = 31 - __builtin_clz(v);
    if ((u >> p2) & 1u) u ^= v;
    return (u64(u) << 32) | u64(v);
}

static inline int left_nullspace(const u32 *cols, int n_cols, int d, u32 *basis_out) {
    // Compute basis of {w in GF(2)^d : <w, cols[c]> = 0 for all c < n_cols}.
    // Build d rows of n_cols bits (each fits in u32) augmented with a d-bit comb.
    u32 piv_val[16] = {};
    u32 piv_comb[16] = {};
    int nk = 0;
    for (int r = 0; r < d; r++) {
        u32 val = 0;
        for (int c = 0; c < n_cols; c++) {
            val |= ((cols[c] >> r) & 1u) << c;
        }
        u32 comb = 1u << r;
        while (val) {
            int p = __builtin_ctz(val);
            if (!piv_val[p]) {
                piv_val[p] = val;
                piv_comb[p] = comb;
                goto next_row;
            }
            val ^= piv_val[p];
            comb ^= piv_comb[p];
        }
        basis_out[nk++] = comb;
    next_row:;
    }
    return nk;
}

static inline u64 hash64(u64 x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

extern "C" int hash_pairsearch(
    const u32 *x0, const u32 *fx, int nx,
    const u32 *y0, const u32 *fy, int ny,
    int n_cols, int d, int missing,
    int *ax_out, int *ay_out
) {
    if (d <= 0 || d > 26 || n_cols <= 0 || n_cols > 15 || (missing != 1 && missing != 2)) return -1;
    if (nx > 14) nx = 14;
    if (ny > 14) ny = 14;
    const int cx = 1 << nx;
    const int cy = 1 << ny;

    // Estimate max entries from X side to size power-of-2 open hash table
    int k_est = std::max(0, d - n_cols) + 1;
    u64 per_x = (missing == 1) ? ((1ULL << std::min(k_est, 10)) - 1)
                               : (((1ULL << std::min(k_est, 8)) * ((1ULL << std::min(k_est, 8)) - 1)) / 6 + 4);
    u64 need = u64(cx) * per_x * 2 + 64;
    size_t cap = 256;
    while (cap < need && cap < (1ULL << 23)) cap <<= 1;
    const size_t mask_ht = cap - 1;
    std::vector<u64> ht_key(cap, 0);
    std::vector<int> ht_val(cap, -1);

    auto ht_insert = [&](u64 key, int val) {
        size_t idx = size_t(hash64(key)) & mask_ht;
        for (int probe = 0; probe < 64; probe++) {
            if (ht_key[idx] == 0) {
                ht_key[idx] = key;
                ht_val[idx] = val;
                return;
            }
            if (ht_key[idx] == key) return;
            idx = (idx + 1) & mask_ht;
        }
    };
    auto ht_find = [&](u64 key) -> int {
        size_t idx = size_t(hash64(key)) & mask_ht;
        for (int probe = 0; probe < 64; probe++) {
            if (ht_key[idx] == 0) return -1;
            if (ht_key[idx] == key) return ht_val[idx];
            idx = (idx + 1) & mask_ht;
        }
        return -1;
    };

    // Gray-code enumerate X(ax)
    u32 cur[16];
    std::memcpy(cur, x0, sizeof(u32) * n_cols);
    int g = 0;
    u32 nb[32], vecs[1024];
    for (int step = 0; step < cx; step++) {
        if (step) {
            int bit = __builtin_ctz(step);
            g ^= (1 << bit);
            const u32 *f = fx + bit * n_cols;
            for (int c = 0; c < n_cols; c++) cur[c] ^= f[c];
        }
        int nk = left_nullspace(cur, n_cols, d, nb);
        if (nk < missing) continue;
        int lim = (nk > 9) ? 9 : nk;
        int nv = 1 << lim;
        vecs[0] = 0;
        for (int m = 1; m < nv; m++) {
            int b = __builtin_ctz(m);
            vecs[m] = vecs[m & (m - 1)] ^ nb[b];
        }
        if (missing == 1) {
            for (int m = 1; m < nv; m++) ht_insert(u64(vecs[m]), g);
        } else {
            int lim2 = (nk > 7) ? 7 : nk;
            int nv2 = 1 << lim2;
            for (int i = 1; i < nv2; i++) {
                u32 vi = vecs[i];
                for (int j = i + 1; j < nv2; j++) {
                    if ((i ^ j) > j) {
                        ht_insert(canon2(vi, vecs[j]), g);
                    }
                }
            }
        }
    }

    // Gray-code enumerate Y(ay) and probe hash table
    std::memcpy(cur, y0, sizeof(u32) * n_cols);
    g = 0;
    for (int step = 0; step < cy; step++) {
        if (step) {
            int bit = __builtin_ctz(step);
            g ^= (1 << bit);
            const u32 *f = fy + bit * n_cols;
            for (int c = 0; c < n_cols; c++) cur[c] ^= f[c];
        }
        int nk = left_nullspace(cur, n_cols, d, nb);
        if (nk < missing) continue;
        int lim = (nk > 9) ? 9 : nk;
        int nv = 1 << lim;
        vecs[0] = 0;
        for (int m = 1; m < nv; m++) {
            int b = __builtin_ctz(m);
            vecs[m] = vecs[m & (m - 1)] ^ nb[b];
        }
        if (missing == 1) {
            for (int m = 1; m < nv; m++) {
                int ax = ht_find(u64(vecs[m]));
                if (ax >= 0) { *ax_out = ax; *ay_out = g; return 1; }
            }
        } else {
            int lim2 = (nk > 7) ? 7 : nk;
            int nv2 = 1 << lim2;
            for (int i = 1; i < nv2; i++) {
                u32 vi = vecs[i];
                for (int j = i + 1; j < nv2; j++) {
                    if ((i ^ j) > j) {
                        int ax = ht_find(canon2(vi, vecs[j]));
                        if (ax >= 0) { *ax_out = ax; *ay_out = g; return 1; }
                    }
                }
            }
        }
    }
    return 0;
}
