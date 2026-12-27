// SPDX-License-Identifier: Apache-2.0
// Ultra-fast exact hash-table Meet-in-the-Middle v2 for C-4 Narrow(V) row-killing!
// Supports missing in {1, 2, 3} with EXACT canonical RREF keys (zero false positives) and nx, ny <= 16!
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

struct Key3 {
    u64 h1, h2;
    bool operator==(const Key3 &o) const { return h1 == o.h1 && h2 == o.h2; }
};

static inline Key3 canon3(u32 a, u32 b, u32 c) {
    if (a < b) std::swap(a, b);
    if (b < c) std::swap(b, c);
    if (a < b) std::swap(a, b);
    int p0 = 31 - __builtin_clz(a);
    if ((b >> p0) & 1u) b ^= a;
    if ((c >> p0) & 1u) c ^= a;
    if (b < c) std::swap(b, c);
    int p1 = 31 - __builtin_clz(b);
    if ((a >> p1) & 1u) a ^= b;
    if ((c >> p1) & 1u) c ^= b;
    int p2 = 31 - __builtin_clz(c);
    if ((a >> p2) & 1u) a ^= c;
    if ((b >> p2) & 1u) b ^= c;
    return {(u64(a) << 32) | u64(b), u64(c) | (1ULL << 63)};
}

static inline int left_nullspace(const u32 *cols, int n_cols, int d, u32 *basis_out) {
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
    if (d <= 0 || d > 26 || n_cols <= 0 || n_cols > 15 || (missing < 1 || missing > 3)) return -1;
    if (nx > 16) nx = 16;
    if (ny > 16) ny = 16;
    const int cx = 1 << nx;
    const int cy = 1 << ny;

    if (missing == 3) {
        int k_est = std::max(3, d - n_cols);
        // C_2(k, 3) subspaces
        u64 per_x = (k_est <= 3) ? 1 : (k_est == 4 ? 15 : (k_est == 5 ? 155 : 1395));
        u64 need = u64(cx) * per_x * 2 + 128;
        size_t cap = 256;
        while (cap < need && cap < (1ULL << 23)) cap <<= 1;
        const size_t mask_ht = cap - 1;
        std::vector<u64> ht_k1(cap, 0), ht_k2(cap, 0);
        std::vector<int> ht_val(cap, -1);

        auto ins3 = [&](Key3 k, int val) {
            size_t idx = size_t(hash64(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ULL))) & mask_ht;
            for (int pr = 0; pr < 64; pr++) {
                if (ht_k2[idx] == 0) { ht_k1[idx] = k.h1; ht_k2[idx] = k.h2; ht_val[idx] = val; return; }
                if (ht_k1[idx] == k.h1 && ht_k2[idx] == k.h2) return;
                idx = (idx + 1) & mask_ht;
            }
        };
        auto find3 = [&](Key3 k) -> int {
            size_t idx = size_t(hash64(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ULL))) & mask_ht;
            for (int pr = 0; pr < 64; pr++) {
                if (ht_k2[idx] == 0) return -1;
                if (ht_k1[idx] == k.h1 && ht_k2[idx] == k.h2) return ht_val[idx];
                idx = (idx + 1) & mask_ht;
            }
            return -1;
        };

        // Enumerate 3-dim subspaces of an nk-dim space cleanly via canonical basis triples:
        // Wait: to avoid duplicates, iterate over RREF 3x(nk) binary matrices!
        // A 3-dim subspace of GF(2)^k has a UNIQUE 3 x k RREF matrix with pivots p0 > p1 > p2!
        auto enum_3sub = [&](int nk, const u32 *nb, auto &&fn) {
            int lim = (nk > 6) ? 6 : nk;
            for (int p0 = 2; p0 < lim; p0++) {
                for (int p1 = 1; p1 < p0; p1++) {
                    for (int p2 = 0; p2 < p1; p2++) {
                        // Free columns: < p2 (count p2), between p2..p1 (count p1-p2-1), between p1..p0 (count p0-p1-1)
                        // For row 0 (pivot p0): free bits in [0..p0-1] \ {p1, p2}
                        // For row 1 (pivot p1): free bits in [0..p1-1] \ {p2}
                        // For row 2 (pivot p2): free bits in [0..p2-1]
                        int f0[6], n0 = 0, f1[6], n1 = 0, f2[6], n2 = 0;
                        for (int c = 0; c < p0; c++) if (c != p1 && c != p2) f0[n0++] = c;
                        for (int c = 0; c < p1; c++) if (c != p2) f1[n1++] = c;
                        for (int c = 0; c < p2; c++) f2[n2++] = c;
                        for (int m0 = 0; m0 < (1 << n0); m0++) {
                            u32 v0 = nb[p0];
                            for (int i = 0; i < n0; i++) if ((m0 >> i) & 1) v0 ^= nb[f0[i]];
                            for (int m1 = 0; m1 < (1 << n1); m1++) {
                                u32 v1 = nb[p1];
                                for (int i = 0; i < n1; i++) if ((m1 >> i) & 1) v1 ^= nb[f1[i]];
                                for (int m2 = 0; m2 < (1 << n2); m2++) {
                                    u32 v2 = nb[p2];
                                    for (int i = 0; i < n2; i++) if ((m2 >> i) & 1) v2 ^= nb[f2[i]];
                                    if (fn(canon3(v0, v1, v2))) return true;
                                }
                            }
                        }
                    }
                }
            }
            return false;
        };

        u32 cur[16], nb[32];
        std::memcpy(cur, x0, sizeof(u32) * n_cols);
        int g = 0;
        for (int step = 0; step < cx; step++) {
            if (step) {
                int bit = __builtin_ctz(step);
                g ^= (1 << bit);
                const u32 *f = fx + bit * n_cols;
                for (int c = 0; c < n_cols; c++) cur[c] ^= f[c];
            }
            int nk = left_nullspace(cur, n_cols, d, nb);
            if (nk < 3) continue;
            enum_3sub(nk, nb, [&](Key3 k) { ins3(k, g); return false; });
        }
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
            if (nk < 3) continue;
            int found_ax = -1;
            enum_3sub(nk, nb, [&](Key3 k) {
                int ax = find3(k);
                if (ax >= 0) { found_ax = ax; return true; }
                return false;
            });
            if (found_ax >= 0) { *ax_out = found_ax; *ay_out = g; return 1; }
        }
        return 0;
    }

    // missing == 1 or 2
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
            if (ht_key[idx] == 0) { ht_key[idx] = key; ht_val[idx] = val; return; }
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

    u32 cur[16], nb[32], vecs[1024];
    std::memcpy(cur, x0, sizeof(u32) * n_cols);
    int g = 0;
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
        for (int m = 1; m < nv; m++) { int b = __builtin_ctz(m); vecs[m] = vecs[m & (m - 1)] ^ nb[b]; }
        if (missing == 1) {
            for (int m = 1; m < nv; m++) ht_insert(u64(vecs[m]), g);
        } else {
            int lim2 = (nk > 7) ? 7 : nk;
            int nv2 = 1 << lim2;
            for (int i = 1; i < nv2; i++) {
                u32 vi = vecs[i];
                for (int j = i + 1; j < nv2; j++) {
                    if ((i ^ j) > j) ht_insert(canon2(vi, vecs[j]), g);
                }
            }
        }
    }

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
        for (int m = 1; m < nv; m++) { int b = __builtin_ctz(m); vecs[m] = vecs[m & (m - 1)] ^ nb[b]; }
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
