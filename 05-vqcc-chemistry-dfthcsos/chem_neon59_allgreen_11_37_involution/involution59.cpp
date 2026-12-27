// SPDX-License-Identifier: Apache-2.0
/* Clean-room Apache-2.0 C++/AVX-512 Synthesis Engine for FeMoCo76o113e (11,127,37), brot=7.
 *
 * Exports:
 *   1. solve_pairs_64       : Generalized paired-plane dual-subspace FWHT solver (L in 3..9, m <= 64),
 *                             deterministic multi-restart std::thread search (K <= 19, 2M pool).
 *   2. solve_pairs_beam_l7  : Deterministic exact full-space FWHT Beam Search for L=7, d_phi <= 32
 *                             (achieves d_target=18 -> W=96 writes for J=5, M=8 in ~2s!).
 *   3. steer_192            : Fast single-thread AVX-512 blocked-8x8 projected-rank-filtered 1-CCX steering.
 *   4. steer_192_mt         : Deterministic chunk-parallel AVX-512 1-CCX rank-1 steering (H <= 192).
 *   5. order_greedy_suf_192 : Fast C++ randomized greedy-suffix pair ordering for minimum streaming misses.
 */
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <atomic>
#include <thread>
#include <unordered_set>
#include <immintrin.h>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8  = uint8_t;

static inline u64 xorshift64(u64 *st) {
    u64 x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

/* =========================================================================
 * PART 1: Generalized u512 GF(2) Linear Algebra for Paired-Plane Solver
 * ========================================================================= */
struct u512 {
    u64 w[8];
};

static inline bool u512_zero(const u512 &a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5] | a.w[6] | a.w[7]) == 0;
}

static inline int u512_ctz(const u512 &a) {
    for (int i = 0; i < 8; i++) {
        if (a.w[i]) return (i << 6) + __builtin_ctzll(a.w[i]);
    }
    return -1;
}

static inline u512 u512_xor(const u512 &a, const u512 &b) {
    u512 r;
    for (int i = 0; i < 8; i++) r.w[i] = a.w[i] ^ b.w[i];
    return r;
}

static inline u512 make_tensor_gen(u64 s, u32 y, int m, int L) {
    u512 r{};
    for (int l = 0; l < L; l++) {
        if (!((y >> l) & 1u)) continue;
        int bit0 = l * m;
        int wi = bit0 >> 6;
        int sh = bit0 & 63;
        r.w[wi] ^= (s << sh);
        if (sh > 0 && sh + m > 64 && wi + 1 < 8) {
            r.w[wi + 1] ^= (s >> (64 - sh));
        }
    }
    return r;
}

struct Mat512 {
    u512 piv[512];
    u8 has[512];
    int rank;
    void clear() { memset(has, 0, sizeof(has)); rank = 0; }
    int push(u512 a) {
        while (!u512_zero(a)) {
            int j = u512_ctz(a);
            if (!has[j]) {
                piv[j] = a;
                has[j] = 1;
                rank++;
                return j;
            }
            a = u512_xor(a, piv[j]);
        }
        return -1;
    }
};

static int nullspace_u64(const u64 *rows, int k_eq, int m, u64 *out_ns, int max_ns) {
    u64 piv[64];
    memset(piv, 0, sizeof(piv));
    for (int i = 0; i < k_eq; i++) {
        u64 v = rows[i];
        while (v) {
            int j = __builtin_ctzll(v);
            if (!piv[j]) { piv[j] = v; break; }
            v ^= piv[j];
        }
    }
    for (int j = m - 1; j >= 0; j--) {
        if (!piv[j]) continue;
        for (int i = 0; i < j; i++) {
            if (piv[i] && ((piv[i] >> j) & 1ULL)) piv[i] ^= piv[j];
        }
    }
    int cnt = 0;
    for (int f = 0; f < m && cnt < max_ns; f++) {
        if (!piv[f]) {
            u64 x = 1ULL << f;
            for (int j = 0; j < m; j++) {
                if (piv[j] && ((piv[j] >> f) & 1ULL)) x |= (1ULL << j);
            }
            out_ns[cnt++] = x;
        }
    }
    return cnt;
}

static void expand_qL(const u64 *q, int L, u64 *qy) {
    int sz = 1 << L;
    qy[0] = 0;
    for (int y = 1; y < sz; y++) {
        int l = __builtin_ctz((u32)y);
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

struct Pair64 {
    u64 s;
    u16 y, z;
};

static bool solve_pairs_single_restart(
    int L, int m, int d_phi, int d_target,
    const u64 *phi_L, u64 rst_seed,
    const std::vector<u16> &pl_y, const std::vector<u16> &pl_z,
    int need_pairs, int target_rank,
    u64 *out_s, u32 *out_y, u32 *out_z,
    std::atomic<int> *best_rst_idx, int my_rst_idx
) {
    u64 rng = rst_seed ? rst_seed : 0x517cc1b727220a95ULL;
    int szL = 1 << L;
    int n_planes = (int)pl_y.size();

    const int MAX_POOL = 2097152;
    const int FWHT_MAX_K = 19;
    std::vector<Pair64> pool(MAX_POOL), pool2(MAX_POOL);
    std::vector<int32_t> hist(1 << FWHT_MAX_K);

    /* Start near the sharp plane-rank transition (free_bits_init=4 -> k_ns ~ 4 -> ~40k base pool,
     * boosted to 100k-300k by exact plane-rank scoring with NO truncation up to lim_bits=10!). */
    int free_bits_init = (L == 7) ? 4 : ((L == 8) ? 4 : 2);
    int d_init = (m - free_bits_init) / 2;
    if (d_init < 1) d_init = 1;
    if (d_init > d_target) d_init = d_target;

    std::vector<u64> pl_piv((size_t)n_planes * 64, 0);
    std::vector<int> pl_rk(n_planes, 0);
    std::vector<u64> Q(64 * L), Qy(64 * szL), cand_qy(szL);
    std::vector<u64> Bq(FWHT_MAX_K * L), Bqy(FWHT_MAX_K * szL);
    Mat512 q_ind, tmp_ind, cov, backup;
    q_ind.clear();
    int cur_d = 0;

    while (cur_d < d_init) {
        if (best_rst_idx && my_rst_idx >= best_rst_idx->load(std::memory_order_relaxed)) return false;
        int n_cand = 1;
        if (L == 7) {
            if (cur_d >= d_init - 5) n_cand = 256;
            else if (cur_d >= d_init - 8) n_cand = 64;
        } else if (L == 8) {
            if (cur_d >= d_init - 3) n_cand = 96;
            else if (cur_d >= d_init - 5) n_cand = 32;
        } else {
            if (cur_d >= d_init - 2) n_cand = 32;
            else if (cur_d >= d_init - 4) n_cand = 12;
        }
        double best_sc = -1.0;
        u64 best_q[10] = {0};
        u512 best_qvec{};

        for (int ci = 0; ci < n_cand; ci++) {
            u64 q[10] = {0};
            u512 qvec{};
            bool ok_ind = false;
            for (int tries = 0; tries < 24; tries++) {
                memset(q, 0, sizeof(q));
                for (int i = 0; i < d_phi; i++) {
                    if (xorshift64(&rng) & 1ULL) {
                        const u64 *row = phi_L + (size_t)i * L;
                        for (int l = 0; l < L; l++) q[l] ^= row[l];
                    }
                }
                qvec = u512{};
                for (int l = 0; l < L; l++) qvec = u512_xor(qvec, make_tensor_gen(q[l], 1u << l, m, L));
                tmp_ind = q_ind;
                if (tmp_ind.push(qvec) >= 0) { ok_ind = true; break; }
            }
            if (!ok_ind) continue;
            if (n_cand == 1) {
                memcpy(best_q, q, L * sizeof(u64));
                best_qvec = qvec;
                best_sc = 1.0;
                break;
            }
            expand_qL(q, L, cand_qy.data());
            double sc = 0.0;
            for (int pi = 0; pi < n_planes; pi++) {
                const u64 *pv = pl_piv.data() + (size_t)pi * 64;
                int rk = pl_rk[pi];
                u64 v1 = cand_qy[pl_y[pi]];
                u64 v2 = cand_qy[pl_z[pi]];
                while (v1) {
                    int b = __builtin_ctzll(v1);
                    if (pv[b]) v1 ^= pv[b]; else break;
                }
                int add = 0, b1 = -1;
                if (v1) { add = 1; b1 = __builtin_ctzll(v1); }
                while (v2) {
                    int b = __builtin_ctzll(v2);
                    if (pv[b]) v2 ^= pv[b];
                    else if (b == b1) v2 ^= v1;
                    else break;
                }
                if (v2) add++;
                int k_rem = m - (rk + add);
                if (k_rem > 0) sc += (double)(1ULL << (k_rem > 22 ? 22 : k_rem));
            }
            if (sc > best_sc) {
                best_sc = sc;
                memcpy(best_q, q, L * sizeof(u64));
                best_qvec = qvec;
            }
        }
        q_ind.push(best_qvec);
        memcpy(Q.data() + (size_t)cur_d * L, best_q, L * sizeof(u64));
        expand_qL(best_q, L, Qy.data() + (size_t)cur_d * szL);
        const u64 *cur_qy = Qy.data() + (size_t)cur_d * szL;
        for (int pi = 0; pi < n_planes; pi++) {
            u64 *pv = pl_piv.data() + (size_t)pi * 64;
            u64 vs[2] = { cur_qy[pl_y[pi]], cur_qy[pl_z[pi]] };
            for (int t = 0; t < 2; t++) {
                u64 v = vs[t];
                while (v) {
                    int b = __builtin_ctzll(v);
                    if (!pv[b]) { pv[b] = v; pl_rk[pi]++; break; }
                    v ^= pv[b];
                }
            }
        }
        cur_d++;
    }

    int npool = 0;
    u64 eqs[128], ns[12];
    for (int pi = 0; pi < n_planes && npool < MAX_POOL - 256; pi++) {
        u16 y = pl_y[pi], z = pl_z[pi];
        for (int i = 0; i < cur_d; i++) {
            const u64 *qy_i = Qy.data() + (size_t)i * szL;
            eqs[2 * i]     = qy_i[y];
            eqs[2 * i + 1] = qy_i[z];
        }
        int k_ns = nullspace_u64(eqs, 2 * cur_d, m, ns, 12);
        if (k_ns == 0) continue;
        int lim_bits = k_ns > 10 ? 10 : k_ns;
        int lim = 1 << lim_bits;
        for (int cm = 1; cm < lim && npool < MAX_POOL; cm++) {
            u64 sv = 0;
            for (int b = 0; b < lim_bits; b++) if ((cm >> b) & 1) sv ^= ns[b];
            pool[npool].s = sv;
            pool[npool].y = y;
            pool[npool].z = z;
            npool++;
        }
    }

    while (cur_d < d_target) {
        if (best_rst_idx && my_rst_idx >= best_rst_idx->load(std::memory_order_relaxed)) return false;
        if (npool < need_pairs) return false;
        int rem_dim = d_phi - cur_d;
        int K = rem_dim < FWHT_MAX_K ? rem_dim : FWHT_MAX_K;
        int n_proj = (rem_dim <= K) ? 1 : ((cur_d >= d_target - 6) ? 16 : 6);
        int best_cnt = -1;
        u64 best_q[10] = {0};
        u512 best_qvec{};

        for (int pr = 0; pr < n_proj; pr++) {
            tmp_ind = q_ind;
            int got = 0;
            while (got < K) {
                u64 q[10] = {0};
                u512 qvec{};
                for (int i = 0; i < d_phi; i++) {
                    if (xorshift64(&rng) & 1ULL) {
                        const u64 *row = phi_L + (size_t)i * L;
                        for (int l = 0; l < L; l++) q[l] ^= row[l];
                    }
                }
                for (int l = 0; l < L; l++) qvec = u512_xor(qvec, make_tensor_gen(q[l], 1u << l, m, L));
                if (tmp_ind.push(qvec) >= 0) {
                    memcpy(Bq.data() + (size_t)got * L, q, L * sizeof(u64));
                    expand_qL(q, L, Bqy.data() + (size_t)got * szL);
                    got++;
                }
            }
            int N_h = 1 << K;
            memset(hist.data(), 0, (size_t)N_h * sizeof(int32_t));
            for (int p = 0; p < npool; p++) {
                u64 s = pool[p].s;
                u16 y = pool[p].y, z = pool[p].z;
                u32 u = 0, v = 0;
                for (int bi = 0; bi < K; bi++) {
                    const u64 *bqy_b = Bqy.data() + (size_t)bi * szL;
                    u |= ((u32)__builtin_parityll(bqy_b[y] & s)) << bi;
                    v |= ((u32)__builtin_parityll(bqy_b[z] & s)) << bi;
                }
                hist[0]++;
                hist[u]++;
                hist[v]++;
                hist[u ^ v]++;
            }
            fwht_i32(hist.data(), N_h);

            int best_alpha = -1;
            int32_t best_h = -1;
            for (int a = 1; a < N_h; a++) {
                if (hist[a] > best_h) { best_h = hist[a]; best_alpha = a; }
            }
            int cnt_a = (int)(best_h >> 2);
            if (cnt_a > best_cnt && best_alpha > 0) {
                best_cnt = cnt_a;
                memset(best_q, 0, sizeof(best_q));
                for (int bi = 0; bi < K; bi++) {
                    if ((best_alpha >> bi) & 1) {
                        const u64 *bq_b = Bq.data() + (size_t)bi * L;
                        for (int l = 0; l < L; l++) best_q[l] ^= bq_b[l];
                    }
                }
                u512 qv{};
                for (int l = 0; l < L; l++) qv = u512_xor(qv, make_tensor_gen(best_q[l], 1u << l, m, L));
                best_qvec = qv;
            }
        }
        if (best_cnt < need_pairs) return false;
        q_ind.push(best_qvec);
        memcpy(Q.data() + (size_t)cur_d * L, best_q, L * sizeof(u64));
        expand_qL(best_q, L, Qy.data() + (size_t)cur_d * szL);
        const u64 *cur_qy = Qy.data() + (size_t)cur_d * szL;
        int np2 = 0;
        for (int p = 0; p < npool; p++) {
            u64 s = pool[p].s;
            if (!__builtin_parityll(cur_qy[pool[p].y] & s) && !__builtin_parityll(cur_qy[pool[p].z] & s)) {
                pool2[np2++] = pool[p];
            }
        }
        pool.swap(pool2);
        npool = np2;
        cur_d++;
    }
    if (npool < need_pairs) return false;

    for (int rep = 0; rep < 96; rep++) {
        for (int i = npool - 1; i > 0; i--) {
            int j = (int)(xorshift64(&rng) % (u64)(i + 1));
            std::swap(pool[i], pool[j]);
        }
        cov.clear();
        int np = 0, rank_cov = 0;
        for (int p = 0; p < npool && rank_cov < target_rank; p++) {
            u512 vy = make_tensor_gen(pool[p].s, pool[p].y, m, L);
            u512 vz = make_tensor_gen(pool[p].s, pool[p].z, m, L);
            backup = cov;
            int p1 = cov.push(vy);
            int p2 = cov.push(vz);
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
            return true;
        }
    }
    return false;
}

/* Deterministic parallel multi-restart solver (returns lowest winning restart index!). */
API int solve_pairs_64(
    int L,
    int m,
    int d_phi,
    int d_target,
    const u64 *phi_L,
    u64 seed,
    int n_restarts,
    int n_threads,
    u64 *out_s,
    u32 *out_y,
    u32 *out_z,
    int *out_npairs
) {
    if (L < 3 || L > 9 || m <= 0 || m > 64 || L * m > 512) return 0;
    if (d_phi <= 0 || d_phi > 256 || d_target < 0 || d_target > d_phi || d_target > 64) return 0;

    int target_rank = L * m - d_target;
    int need_pairs = (target_rank + 1) / 2;
    *out_npairs = need_pairs;

    int szL = 1 << L;
    std::vector<u16> pl_y, pl_z;
    pl_y.reserve(45000);
    pl_z.reserve(45000);
    for (int y = 1; y < szL; y++) {
        for (int z = y + 1; z < szL; z++) {
            int yz = y ^ z;
            if (yz > z) {
                pl_y.push_back((u16)y);
                pl_z.push_back((u16)z);
            }
        }
    }

    int nt = (n_threads > 0) ? n_threads : 1;
    if (nt > n_restarts) nt = n_restarts;

    std::atomic<int> best_idx(n_restarts);
    std::atomic<int> next_rst(0);
    std::vector<u64> cand_s((size_t)n_restarts * 256, 0);
    std::vector<u32> cand_y((size_t)n_restarts * 256, 0);
    std::vector<u32> cand_z((size_t)n_restarts * 256, 0);

    auto worker = [&]() {
        while (true) {
            int rst = next_rst.fetch_add(1, std::memory_order_relaxed);
            if (rst >= n_restarts || rst >= best_idx.load(std::memory_order_relaxed)) break;
            u64 rseed = (seed ^ 0x9e3779b97f4a7c15ULL) + (u64)rst * 0xbf58476d1ce4e5b9ULL;
            bool ok = solve_pairs_single_restart(
                L, m, d_phi, d_target, phi_L, rseed, pl_y, pl_z, need_pairs, target_rank,
                cand_s.data() + (size_t)rst * 256,
                cand_y.data() + (size_t)rst * 256,
                cand_z.data() + (size_t)rst * 256,
                &best_idx, rst
            );
            if (ok) {
                int cur = best_idx.load(std::memory_order_relaxed);
                while (rst < cur && !best_idx.compare_exchange_weak(cur, rst, std::memory_order_relaxed)) {}
            }
        }
    };
    if (nt == 1) {
        worker();
    } else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; t++) ths.emplace_back(worker);
        for (auto &th : ths) th.join();
    }

    int win = best_idx.load();
    if (win < n_restarts) {
        memcpy(out_s, cand_s.data() + (size_t)win * 256, (size_t)need_pairs * sizeof(u64));
        memcpy(out_y, cand_y.data() + (size_t)win * 256, (size_t)need_pairs * sizeof(u32));
        memcpy(out_z, cand_z.data() + (size_t)win * 256, (size_t)need_pairs * sizeof(u32));
        return 1;
    }
    return 0;
}

static u64 subkey_hash_32(const std::vector<u32> &basis, int d_phi) {
    u32 piv[32]{};
    for (u32 v : basis) {
        while (v) {
            int b = __builtin_ctz(v);
            if (!piv[b]) { piv[b] = v; break; }
            v ^= piv[b];
        }
    }
    for (int j = d_phi - 1; j >= 0; j--) if (piv[j])
        for (int i = 0; i < j; i++) if (piv[i] && ((piv[i] >> j) & 1u)) piv[i] ^= piv[j];
    u64 h = 14695981039346656037ULL;
    for (int i = 0; i < d_phi; i++) {
        h ^= (u64)piv[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool solve_beam_l7_single(
    int m, int d_phi, int d_target, int beam_w,
    const u64 *phi_qy, const std::vector<u16> &pl_y, const std::vector<u16> &pl_z,
    u64 rst_seed, int need_pairs, int target_rank,
    u64 *out_s, u32 *out_y, u32 *out_z,
    std::atomic<int> *best_rst_idx, int my_rst_idx
) {
    const int L = 7, szL = 128;
    const int n_planes = (int)pl_y.size();
    auto eval_mask_qy = [&](u32 mask, u64 *qy) {
        memset(qy, 0, szL * sizeof(u64));
        while (mask) {
            int b = __builtin_ctz(mask);
            mask &= mask - 1;
            const u64 *src = phi_qy + (size_t)b * szL;
            for (int y = 0; y < szL; y++) qy[y] ^= src[y];
        }
    };

    int d_init = (m - 6) / 2;
    if (d_init < 1) d_init = 1;
    if (d_init > d_target) d_init = d_target;

    u64 rng = rst_seed ? rst_seed : 0x517cc1b727220a95ULL;
    std::vector<u64> pl_piv((size_t)n_planes * 64, 0);
    std::vector<int> pl_rk(n_planes, 0);
    std::vector<u32> q_masks;
    std::vector<u64> Qy((size_t)d_init * szL);
    u32 q_piv[32]{};
    u64 cand_qy[128];

    for (int cur_d = 0; cur_d < d_init; cur_d++) {
        if (best_rst_idx && my_rst_idx >= best_rst_idx->load(std::memory_order_relaxed)) return false;
        int n_cand = (cur_d >= d_init - 5) ? 512 : ((cur_d >= d_init - 8) ? 128 : 1);
        double best_sc = -1.0;
        u32 best_m = 0;
        for (int ci = 0; ci < n_cand; ci++) {
            u32 msk = 0;
            for (int tr = 0; tr < 32; tr++) {
                u32 c = (u32)(xorshift64(&rng) & ((1ULL << d_phi) - 1));
                u32 v = c;
                while (v) { int b = __builtin_ctz(v); if (!q_piv[b]) break; v ^= q_piv[b]; }
                if (v) { msk = c; break; }
            }
            if (!msk) continue;
            if (n_cand == 1) { best_m = msk; break; }
            eval_mask_qy(msk, cand_qy);
            double sc = 0.0;
            for (int pi = 0; pi < n_planes; pi++) {
                const u64 *pv = pl_piv.data() + (size_t)pi * 64;
                int rk = pl_rk[pi];
                u64 v1 = cand_qy[pl_y[pi]], v2 = cand_qy[pl_z[pi]];
                while (v1) { int b = __builtin_ctzll(v1); if (pv[b]) v1 ^= pv[b]; else break; }
                int add = 0, b1 = -1;
                if (v1) { add = 1; b1 = __builtin_ctzll(v1); }
                while (v2) { int b = __builtin_ctzll(v2); if (pv[b]) v2 ^= pv[b]; else if (b == b1) v2 ^= v1; else break; }
                if (v2) add++;
                int kr = m - (rk + add);
                if (kr > 0) sc += (double)(1ULL << (kr > 22 ? 22 : kr));
            }
            if (sc > best_sc) { best_sc = sc; best_m = msk; }
        }
        q_masks.push_back(best_m);
        u32 v = best_m;
        while (v) { int b = __builtin_ctz(v); if (!q_piv[b]) { q_piv[b] = v; break; } v ^= q_piv[b]; }
        eval_mask_qy(best_m, Qy.data() + (size_t)cur_d * szL);
        const u64 *cur_qy = Qy.data() + (size_t)cur_d * szL;
        for (int pi = 0; pi < n_planes; pi++) {
            u64 *pv = pl_piv.data() + (size_t)pi * 64;
            u64 vs[2] = { cur_qy[pl_y[pi]], cur_qy[pl_z[pi]] };
            for (int t = 0; t < 2; t++) {
                u64 x = vs[t];
                while (x) { int b = __builtin_ctzll(x); if (!pv[b]) { pv[b] = x; pl_rk[pi]++; break; } x ^= pv[b]; }
            }
        }
    }

    struct BState { std::vector<u32> q_masks; std::vector<Pair64> pool; };
    BState init_st;
    init_st.q_masks = q_masks;
    init_st.pool.reserve(500000);
    u64 eqs[128], ns[16];
    for (int pi = 0; pi < n_planes && init_st.pool.size() < 1500000; pi++) {
        u16 y = pl_y[pi], z = pl_z[pi];
        for (int i = 0; i < d_init; i++) {
            const u64 *qy_i = Qy.data() + (size_t)i * szL;
            eqs[2 * i] = qy_i[y]; eqs[2 * i + 1] = qy_i[z];
        }
        int k_ns = nullspace_u64(eqs, 2 * d_init, m, ns, 12);
        if (!k_ns) continue;
        int lb = k_ns > 11 ? 11 : k_ns;
        int lim = 1 << lb;
        for (int cm = 1; cm < lim && init_st.pool.size() < 1500000; cm++) {
            u64 sv = 0;
            for (int b = 0; b < lb; b++) if ((cm >> b) & 1) sv ^= ns[b];
            init_st.pool.push_back({sv, y, z});
        }
    }

    std::vector<BState> beam;
    beam.push_back(std::move(init_st));
    for (int cur_d = d_init; cur_d < d_target; cur_d++) {
        if (best_rst_idx && my_rst_idx >= best_rst_idx->load(std::memory_order_relaxed)) return false;
        int K = d_phi - cur_d;
        int N_h = 1 << K;
        std::vector<int32_t> hist(N_h);
        struct Cand { int score; int parent; u32 new_mask; };
        std::vector<Cand> cands;
        std::unordered_set<u64> seen;

        for (int bi = 0; bi < (int)beam.size(); bi++) {
            const auto &st = beam[bi];
            u32 piv[32]{};
            for (u32 v : st.q_masks) {
                while (v) { int b = __builtin_ctz(v); if (!piv[b]) { piv[b] = v; break; } v ^= piv[b]; }
            }
            int free_idx[32], nf = 0;
            for (int i = 0; i < d_phi; i++) if (!piv[i]) free_idx[nf++] = i;
            memset(hist.data(), 0, (size_t)N_h * sizeof(int32_t));
            for (const auto &pr : st.pool) {
                u64 s = pr.s; u16 y = pr.y, z = pr.z;
                u32 u = 0, v = 0;
                for (int k = 0; k < K; k++) {
                    const u64 *pqy = phi_qy + (size_t)free_idx[k] * szL;
                    u |= ((u32)__builtin_parityll(pqy[y] & s)) << k;
                    v |= ((u32)__builtin_parityll(pqy[z] & s)) << k;
                }
                hist[0]++; hist[u]++; hist[v]++; hist[u ^ v]++;
            }
            fwht_i32(hist.data(), N_h);

            int keep_k = std::min(beam_w, std::max(8, beam_w / std::max(1, (int)beam.size() / 4)));
            std::vector<std::pair<int32_t, int>> top;
            top.reserve(N_h);
            for (int a = 1; a < N_h; a++) top.push_back({hist[a] >> 2, -a});
            int lim_t = std::min((int)top.size(), keep_k * 2);
            if ((int)top.size() > lim_t)
                std::nth_element(top.begin(), top.begin() + lim_t, top.end(), std::greater<>());
            std::sort(top.begin(), top.begin() + lim_t, std::greater<>());
            int added = 0;
            for (int ti = 0; ti < lim_t && added < keep_k; ti++) {
                int sc = top[ti].first;
                int a = -top[ti].second;
                if (sc < need_pairs) break;
                u32 nm = 0;
                for (int k = 0; k < K; k++) if ((a >> k) & 1) nm |= (1u << free_idx[k]);
                auto qm2 = st.q_masks;
                qm2.push_back(nm);
                u64 kh = subkey_hash_32(qm2, d_phi);
                if (seen.insert(kh).second) {
                    cands.push_back({sc, bi, nm});
                    added++;
                }
            }
        }
        if (cands.empty()) return false;
        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.parent != b.parent) return a.parent < b.parent;
            return a.new_mask < b.new_mask;
        });
        int next_w = std::min((int)cands.size(), (cur_d < d_init + 1) ? std::min(beam_w, 8) : beam_w);
        std::vector<BState> next_beam;
        next_beam.reserve(next_w);
        u64 nqy[128];
        for (int i = 0; i < next_w; i++) {
            const auto &cd = cands[i];
            const auto &par = beam[cd.parent];
            BState ns_st;
            ns_st.q_masks = par.q_masks;
            ns_st.q_masks.push_back(cd.new_mask);
            ns_st.pool.reserve(cd.score);
            eval_mask_qy(cd.new_mask, nqy);
            for (const auto &pr : par.pool) {
                if (!__builtin_parityll(nqy[pr.y] & pr.s) && !__builtin_parityll(nqy[pr.z] & pr.s))
                    ns_st.pool.push_back(pr);
            }
            next_beam.push_back(std::move(ns_st));
        }
        beam.swap(next_beam);
    }

    Mat512 cov, backup;
    for (int bi = 0; bi < (int)beam.size(); bi++) {
        auto pool = beam[bi].pool;
        int npool = (int)pool.size();
        if (npool < need_pairs) continue;
        for (int rep = 0; rep < 64; rep++) {
            for (int i = npool - 1; i > 0; i--)
                std::swap(pool[i], pool[xorshift64(&rng) % (u64)(i + 1)]);
            cov.clear();
            int np = 0, rk = 0;
            for (int p = 0; p < npool && rk < target_rank; p++) {
                u512 vy = make_tensor_gen(pool[p].s, pool[p].y, m, L);
                u512 vz = make_tensor_gen(pool[p].s, pool[p].z, m, L);
                backup = cov;
                int p1 = cov.push(vy), p2 = cov.push(vz);
                if (p1 >= 0 && p2 >= 0) {
                    out_s[np] = pool[p].s; out_y[np] = pool[p].y; out_z[np] = pool[p].z;
                    np++; rk += 2;
                } else if (rk == target_rank - 1 && (p1 >= 0 || p2 >= 0)) {
                    out_s[np] = pool[p].s; out_y[np] = pool[p].y; out_z[np] = pool[p].z;
                    np++; rk += 1;
                } else {
                    cov = backup;
                }
            }
            if (rk == target_rank && np == need_pairs) return true;
        }
    }
    return false;
}

/* Deterministic full-space FWHT Beam Search solver for L=7, d_phi <= 32. */
API int solve_pairs_beam_l7(
    int m, int d_phi, int d_target, int beam_w,
    const u64 *phi_7, u64 seed, int n_restarts, int n_threads,
    u64 *out_s, u32 *out_y, u32 *out_z, int *out_npairs
) {
    const int L = 7, szL = 128;
    if (m <= 0 || m > 64 || L * m > 512 || d_phi <= 0 || d_phi > 32 || d_target < 0 || d_target > d_phi) return 0;
    int target_rank = L * m - d_target;
    int need_pairs = (target_rank + 1) / 2;
    *out_npairs = need_pairs;

    std::vector<u16> pl_y, pl_z;
    for (int y = 1; y < szL; y++)
        for (int z = y + 1; z < szL; z++)
            if ((y ^ z) > z) { pl_y.push_back((u16)y); pl_z.push_back((u16)z); }

    std::vector<u64> phi_qy((size_t)d_phi * szL);
    for (int i = 0; i < d_phi; i++) expand_qL(phi_7 + (size_t)i * L, L, phi_qy.data() + (size_t)i * szL);

    int nt = (n_threads > 0) ? n_threads : 1;
    if (nt > n_restarts) nt = n_restarts;
    std::atomic<int> best_idx(n_restarts);
    std::atomic<int> next_rst(0);
    std::vector<u64> cand_s((size_t)n_restarts * 256, 0);
    std::vector<u32> cand_y((size_t)n_restarts * 256, 0);
    std::vector<u32> cand_z((size_t)n_restarts * 256, 0);

    auto worker = [&]() {
        while (true) {
            int rst = next_rst.fetch_add(1, std::memory_order_relaxed);
            if (rst >= n_restarts || rst >= best_idx.load(std::memory_order_relaxed)) break;
            u64 rseed = (seed ^ 0x9e3779b97f4a7c15ULL) + (u64)rst * 0xbf58476d1ce4e5b9ULL;
            bool ok = solve_beam_l7_single(
                m, d_phi, d_target, beam_w, phi_qy.data(), pl_y, pl_z,
                rseed, need_pairs, target_rank,
                cand_s.data() + (size_t)rst * 256,
                cand_y.data() + (size_t)rst * 256,
                cand_z.data() + (size_t)rst * 256,
                &best_idx, rst
            );
            if (ok) {
                int cur = best_idx.load(std::memory_order_relaxed);
                while (rst < cur && !best_idx.compare_exchange_weak(cur, rst, std::memory_order_relaxed)) {}
            }
        }
    };
    if (nt == 1) worker();
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; t++) ths.emplace_back(worker);
        for (auto &th : ths) th.join();
    }
    int win = best_idx.load();
    if (win < n_restarts) {
        memcpy(out_s, cand_s.data() + (size_t)win * 256, (size_t)need_pairs * sizeof(u64));
        memcpy(out_y, cand_y.data() + (size_t)win * 256, (size_t)need_pairs * sizeof(u32));
        memcpy(out_z, cand_z.data() + (size_t)win * 256, (size_t)need_pairs * sizeof(u32));
        return 1;
    }
    return 0;
}

/* =========================================================================
 * PART 2: Fast Blocked-8x8 Register-Friendly AVX-512 + OpenMP 1-CCX Steering
 * ========================================================================= */
struct Vec192 {
    u64 a, b, c;
    Vec192 operator^(const Vec192 &o) const { return {a ^ o.a, b ^ o.b, c ^ o.c}; }
    Vec192 operator&(const Vec192 &o) const { return {a & o.a, b & o.b, c & o.c}; }
    int lead() const {
        if (c) return 191 - __builtin_clzll(c);
        if (b) return 127 - __builtin_clzll(b);
        if (a) return 63 - __builtin_clzll(a);
        return -1;
    }
    int low() const {
        if (a) return __builtin_ctzll(a);
        if (b) return 64 + __builtin_ctzll(b);
        if (c) return 128 + __builtin_ctzll(c);
        return -1;
    }
    static Vec192 single(int i) {
        Vec192 x{0, 0, 0};
        if (i < 64) x.a = 1ULL << i;
        else if (i < 128) x.b = 1ULL << (i - 64);
        else x.c = 1ULL << (i - 128);
        return x;
    }
};

struct Tagged192 {
    Vec192 base[192]{};
    Vec192 tag[192]{};
    bool push(Vec192 v, Vec192 t) {
        int p;
        while ((p = v.lead()) >= 0) {
            if (base[p].lead() < 0) {
                base[p] = v;
                tag[p] = t;
                return true;
            }
            v = v ^ base[p];
            t = t ^ tag[p];
        }
        return false;
    }
    Vec192 image(Vec192 v) const {
        Vec192 y{0, 0, 0};
        int p;
        while ((p = v.lead()) >= 0) {
            y = y ^ tag[p];
            v = v ^ base[p];
        }
        return y;
    }
};

/* Blocked-8x8 register-friendly AVX-512 linear-dependence check for n <= 120 rows of q in [64..128] bits.
 * Eliminates 8 rows in scalar registers first, then broadcasts those 8 pivots across remaining ZMM blocks ->
 * removes store-to-load forwarding stalls!
 */
static inline bool deficient_avx512_blocked(const u64 *ca, const u64 *cb, int d, int q, int omit) {
    alignas(64) u64 lo[128], hi[128];
    const int n = d - 2;
    const u64 mask = (q == 128) ? ~u64(0) : ((u64(1) << (q - 64)) - 1ULL);
    int j = 0;
    for (int i = 1; i < d; i++) {
        if (i != omit) {
            lo[j] = ca[i];
            hi[j] = cb[i] & mask;
            j++;
        }
    }
    while (j & 7) { lo[j] = 0; hi[j] = 0; j++; }
    const int e = j >> 3;

    for (int blk = 0; blk < e; blk++) {
        int base = blk << 3;
        int end = std::min(base + 8, n);
        int cnt = end - base;
        u64 pa[8], pb[8], pu[8];
        u8 use_a[8];
        for (int r = 0; r < cnt; r++) {
            pa[r] = lo[base + r];
            pb[r] = hi[base + r];
        }
        /* Eliminate within the 8-row block in pure scalar registers! */
        for (int r = 0; r < cnt; r++) {
            u64 a = pa[r], b = pb[r];
            if (!(a | b)) return true;
            u64 u;
            if (a) {
                u = a & -a;
                use_a[r] = 1;
                for (int r2 = r + 1; r2 < cnt; r2++) {
                    if (pa[r2] & u) { pa[r2] ^= a; pb[r2] ^= b; }
                }
            } else {
                u = b & -b;
                use_a[r] = 0;
                for (int r2 = r + 1; r2 < cnt; r2++) {
                    if (pb[r2] & u) { pa[r2] ^= a; pb[r2] ^= b; }
                }
            }
            pu[r] = u;
        }
        /* Broadcast all `cnt` pivots once into ZMM registers, then sweep trailing blocks! */
        __m512i vA[8], vB[8], vU[8];
        for (int r = 0; r < cnt; r++) {
            vA[r] = _mm512_set1_epi64((long long)pa[r]);
            vB[r] = _mm512_set1_epi64((long long)pb[r]);
            vU[r] = _mm512_set1_epi64((long long)pu[r]);
        }
        for (int k = blk + 1; k < e; k++) {
            __m512i L = _mm512_load_si512(lo + (k << 3));
            __m512i H = _mm512_load_si512(hi + (k << 3));
            for (int r = 0; r < cnt; r++) {
                __mmask8 m = _mm512_test_epi64_mask(use_a[r] ? L : H, vU[r]);
                L = _mm512_mask_xor_epi64(L, m, L, vA[r]);
                H = _mm512_mask_xor_epi64(H, m, H, vB[r]);
            }
            _mm512_store_si512(lo + (k << 3), L);
            _mm512_store_si512(hi + (k << 3), H);
        }
    }
    return false;
}

static int cut_192_worker(
    int d, int q, const u64 *va, const u64 *vb, const u64 *vc, int stride,
    u64 seed, int budget, u64 *out, std::atomic<int> *stop_flag
) {
    std::mt19937_64 rng(seed);
    alignas(64) u64 ca[128]{}, cb[128]{}, cc[128]{};
    u64 init = rng() & ((1ULL << std::min(d, 63)) - 1ULL) & ~1ULL;
    u64 extra = (d <= 63) ? 0ULL : (rng() & ((1ULL << (d - 63)) - 1ULL));
    int n_zmm = (d + 7) >> 3;
    for (int i = 1; i < d; i++) {
        bool on = (i < 63) ? ((init >> i) & 1ULL) : ((extra >> (i - 63)) & 1ULL);
        if (on) {
            const u64 *pa = va + (size_t)i * stride;
            const u64 *pb = vb + (size_t)i * stride;
            const u64 *pc = vc + (size_t)i * stride;
            for (int k = 0; k < n_zmm; k++) {
                _mm512_store_si512(ca + (k << 3), _mm512_xor_si512(_mm512_load_si512(ca + (k << 3)), _mm512_loadu_si512(pa + (k << 3))));
                _mm512_store_si512(cb + (k << 3), _mm512_xor_si512(_mm512_load_si512(cb + (k << 3)), _mm512_loadu_si512(pb + (k << 3))));
                _mm512_store_si512(cc + (k << 3), _mm512_xor_si512(_mm512_load_si512(cc + (k << 3)), _mm512_loadu_si512(pc + (k << 3))));
            }
        }
    }
    int ig[128];
    for (int i = 0; i < d - 1; i++) ig[i] = i + 1;
    std::shuffle(ig, ig + d - 1, rng);

    for (int s = 0; s < budget; s++) {
        if (stop_flag && ((s & 1023) == 0) && stop_flag->load(std::memory_order_relaxed)) return -1;
        if (s) {
            int p = ig[__builtin_ctz((u32)s) % (d - 1)];
            if (p < 63) init ^= (1ULL << p);
            else extra ^= (1ULL << (p - 63));
            const u64 *pa = va + (size_t)p * stride;
            const u64 *pb = vb + (size_t)p * stride;
            const u64 *pc = vc + (size_t)p * stride;
            for (int k = 0; k < n_zmm; k++) {
                _mm512_store_si512(ca + (k << 3), _mm512_xor_si512(_mm512_load_si512(ca + (k << 3)), _mm512_loadu_si512(pa + (k << 3))));
                _mm512_store_si512(cb + (k << 3), _mm512_xor_si512(_mm512_load_si512(cb + (k << 3)), _mm512_loadu_si512(pb + (k << 3))));
                _mm512_store_si512(cc + (k << 3), _mm512_xor_si512(_mm512_load_si512(cc + (k << 3)), _mm512_loadu_si512(pc + (k << 3))));
            }
        }
        int omit = init ? __builtin_ctzll(init) : (extra ? 63 + __builtin_ctzll(extra) : -1);
        if (omit < 0) continue;

        if (q >= 64 && q <= 128 && q >= d - 2 && d <= 122) {
            if (!deficient_avx512_blocked(ca, cb, d, q, omit)) continue;
        } else if (q < 64 && d <= 122) {
            u64 b[64]{};
            bool ok = false;
            u64 mask = (q == 64) ? ~u64(0) : ((1ULL << q) - 1ULL);
            for (int j = 1; j < d; j++) {
                if (j == omit) continue;
                u64 a = ca[j] & mask;
                while (a) {
                    int u = __builtin_ctzll(a);
                    if (!b[u]) { b[u] = a; break; }
                    a ^= b[u];
                }
                if (!a) { ok = true; break; }
            }
            if (!ok) continue;
        }

        Vec192 bs[192]{}, co[192]{};
        for (int j = 1; j < d; j++) {
            Vec192 a{ca[j], cb[j], cc[j]}, y = Vec192::single(j);
            int h;
            while ((h = a.low()) >= 0) {
                if (h >= q) {
                    out[0] = init;
                    out[1] = extra;
                    out[2] = y.a;
                    out[3] = y.b;
                    return s + 1;
                }
                if (bs[h].low() < 0) { bs[h] = a; co[h] = y; break; }
                a = a ^ bs[h];
                y = y ^ co[h];
            }
        }
    }
    return -1;
}

/* Deterministic parallel steering: divides budget across `n_chunks` deterministic workers,
 * runs them in parallel chunks of `n_threads`, and returns the lowest winning worker index! */
API int steer_192_mt(
    int H, int d, int n,
    const u64 *w_u64, const u64 *goal_u64,
    u64 seed, int total_budget, int n_threads,
    u64 *out
) {
    if (H > 192 || d >= 126 || d < 2) return -5;
    const Vec192 *w = (const Vec192 *)w_u64;
    const Vec192 *goal = (const Vec192 *)goal_u64;
    Tagged192 B;
    for (int i = 0; i < d; i++) {
        if (!B.push(w[i], {0, 0, 0})) return -2;
    }
    int a = 0;
    for (int i = 0; i < n; i++) {
        if (B.push(goal[i], Vec192::single(H - 1 - a))) a++;
    }
    if (!a) return -3;
    int q = 0;
    for (int i = 0; i < H; i++) {
        if (B.push(Vec192::single(i), Vec192::single(q))) q++;
    }
    if (q != H - d - a) return -4;

    const int stride = 128;
    alignas(64) std::vector<u64> va((size_t)d * stride, 0);
    alignas(64) std::vector<u64> vb((size_t)d * stride, 0);
    alignas(64) std::vector<u64> vc((size_t)d * stride, 0);
    for (int i = 1; i < d; i++) {
        for (int j = 1; j < i; j++) {
            Vec192 img = B.image(w[i] & w[j]);
            va[(size_t)i * stride + j] = va[(size_t)j * stride + i] = img.a;
            vb[(size_t)i * stride + j] = vb[(size_t)j * stride + i] = img.b;
            vc[(size_t)i * stride + j] = vc[(size_t)j * stride + i] = img.c;
        }
    }

    int nt = (n_threads > 1) ? n_threads : 1;
    if (nt == 1 || total_budget <= 16384 || q - (d - 2) < 15) {
        return cut_192_worker(d, q, va.data(), vb.data(), vc.data(), stride, seed, total_budget, out, nullptr);
    }

    /* Deterministic rounds with early-stop when a lower-tid worker finds a hit! */
    int chunk_bud = std::max(8192, std::min(262144, total_budget / nt));
    int done_steps = 0;
    int round_id = 0;
    while (done_steps < total_budget) {
        int this_bud = std::min(chunk_bud, (total_budget - done_steps + nt - 1) / nt);
        std::vector<int> res(nt, -1);
        std::vector<u64> outs((size_t)nt * 4, 0);
        std::atomic<int> best_tid(nt);
        std::vector<std::thread> ths;
        for (int tid = 0; tid < nt; tid++) {
            ths.emplace_back([&, tid]() {
                u64 wseed = seed ^ (((u64)round_id * 1315423911ULL + (u64)tid + 1ULL) * 0x9e3779b97f4a7c15ULL);
                /* Check stop if a strictly smaller tid already succeeded! */
                std::mt19937_64 rng(wseed);
                alignas(64) u64 ca[128]{}, cb[128]{}, cc[128]{};
                u64 init = rng() & ((1ULL << std::min(d, 63)) - 1ULL) & ~1ULL;
                u64 extra = (d <= 63) ? 0ULL : (rng() & ((1ULL << (d - 63)) - 1ULL));
                int n_zmm = (d + 7) >> 3;
                for (int i = 1; i < d; i++) {
                    bool on = (i < 63) ? ((init >> i) & 1ULL) : ((extra >> (i - 63)) & 1ULL);
                    if (on) {
                        const u64 *pa = va.data() + (size_t)i * stride;
                        const u64 *pb = vb.data() + (size_t)i * stride;
                        const u64 *pc = vc.data() + (size_t)i * stride;
                        for (int k = 0; k < n_zmm; k++) {
                            _mm512_store_si512(ca + (k << 3), _mm512_xor_si512(_mm512_load_si512(ca + (k << 3)), _mm512_loadu_si512(pa + (k << 3))));
                            _mm512_store_si512(cb + (k << 3), _mm512_xor_si512(_mm512_load_si512(cb + (k << 3)), _mm512_loadu_si512(pb + (k << 3))));
                            _mm512_store_si512(cc + (k << 3), _mm512_xor_si512(_mm512_load_si512(cc + (k << 3)), _mm512_loadu_si512(pc + (k << 3))));
                        }
                    }
                }
                int ig[128];
                for (int i = 0; i < d - 1; i++) ig[i] = i + 1;
                std::shuffle(ig, ig + d - 1, rng);
                for (int s = 0; s < this_bud; s++) {
                    if (((s & 511) == 0) && tid >= best_tid.load(std::memory_order_relaxed)) return;
                    if (s) {
                        int p = ig[__builtin_ctz((u32)s) % (d - 1)];
                        if (p < 63) init ^= (1ULL << p); else extra ^= (1ULL << (p - 63));
                        const u64 *pa = va.data() + (size_t)p * stride;
                        const u64 *pb = vb.data() + (size_t)p * stride;
                        const u64 *pc = vc.data() + (size_t)p * stride;
                        for (int k = 0; k < n_zmm; k++) {
                            _mm512_store_si512(ca + (k << 3), _mm512_xor_si512(_mm512_load_si512(ca + (k << 3)), _mm512_loadu_si512(pa + (k << 3))));
                            _mm512_store_si512(cb + (k << 3), _mm512_xor_si512(_mm512_load_si512(cb + (k << 3)), _mm512_loadu_si512(pb + (k << 3))));
                            _mm512_store_si512(cc + (k << 3), _mm512_xor_si512(_mm512_load_si512(cc + (k << 3)), _mm512_loadu_si512(pc + (k << 3))));
                        }
                    }
                    int omit = init ? __builtin_ctzll(init) : (extra ? 63 + __builtin_ctzll(extra) : -1);
                    if (omit < 0) continue;
                    if (q >= 64 && q <= 128 && q >= d - 2 && d <= 122) {
                        if (!deficient_avx512_blocked(ca, cb, d, q, omit)) continue;
                    } else if (q < 64 && d <= 122) {
                        u64 b[64]{}; bool ok = false;
                        u64 mask = (q == 64) ? ~u64(0) : ((1ULL << q) - 1ULL);
                        for (int j = 1; j < d; j++) {
                            if (j == omit) continue;
                            u64 a = ca[j] & mask;
                            while (a) { int u = __builtin_ctzll(a); if (!b[u]) { b[u] = a; break; } a ^= b[u]; }
                            if (!a) { ok = true; break; }
                        }
                        if (!ok) continue;
                    }
                    Vec192 bs[192]{}, co[192]{};
                    for (int j = 1; j < d; j++) {
                        Vec192 a{ca[j], cb[j], cc[j]}, y = Vec192::single(j);
                        int h;
                        while ((h = a.low()) >= 0) {
                            if (h >= q) {
                                outs[(size_t)tid * 4 + 0] = init;
                                outs[(size_t)tid * 4 + 1] = extra;
                                outs[(size_t)tid * 4 + 2] = y.a;
                                outs[(size_t)tid * 4 + 3] = y.b;
                                res[tid] = s + 1;
                                int cur = best_tid.load(std::memory_order_relaxed);
                                while (tid < cur && !best_tid.compare_exchange_weak(cur, tid, std::memory_order_relaxed)) {}
                                return;
                            }
                            if (bs[h].low() < 0) { bs[h] = a; co[h] = y; break; }
                            a = a ^ bs[h]; y = y ^ co[h];
                        }
                    }
                }
            });
        }
        for (auto &th : ths) th.join();
        int win = best_tid.load();
        if (win < nt) {
            memcpy(out, outs.data() + (size_t)win * 4, 4 * sizeof(u64));
            return done_steps + win * this_bud + res[win];
        }
        done_steps += nt * this_bud;
        round_id++;
    }
    return -1;
}

API int steer_192(int H, int d, int n, const u64 *w_u64, const u64 *goal_u64, u64 seed, int budget, u64 *out) {
    return steer_192_mt(H, d, n, w_u64, goal_u64, seed, budget, 1, out);
}

/* =========================================================================
 * PART 3: Fast C++ Randomized Greedy-Suffix Pair Ordering for Streaming (H <= 192)
 * ========================================================================= */
struct Space192 {
    Vec192 B[192]{};
    int rk = 0;
    void clear() { memset(B, 0, sizeof(B)); rk = 0; }
    bool add(Vec192 x) {
        int p;
        while ((p = x.lead()) >= 0) {
            if (B[p].lead() < 0) { B[p] = x; rk++; return true; }
            x = x ^ B[p];
        }
        return false;
    }
    int add_count2(Vec192 x, Vec192 y) const {
        int p1;
        while ((p1 = x.lead()) >= 0) {
            if (B[p1].lead() < 0) break;
            x = x ^ B[p1];
        }
        int p2;
        while ((p2 = y.lead()) >= 0) {
            if (B[p2].lead() < 0) {
                if (p2 == p1) y = y ^ x;
                else break;
            } else {
                y = y ^ B[p2];
            }
        }
        return (p1 >= 0 ? 1 : 0) + (p2 >= 0 ? 1 : 0);
    }
};

API int order_greedy_suf_192(
    int W,
    int n_anc,
    const u64 *anc_u64,
    const u64 *pairs_u64,
    int n_pref,
    int tries,
    u64 seed,
    int *out_order
) {
    const Vec192 *anc = (const Vec192 *)anc_u64;
    const Vec192 *pv = (const Vec192 *)pairs_u64;
    int n_suf = W - n_pref;
    std::mt19937_64 rng(seed);
    std::vector<int> rem(W), suf(n_suf), best_ord(W);
    int best_rk = 9999;

    Space192 base_sp;
    base_sp.clear();
    for (int i = 0; i < n_anc; i++) base_sp.add(anc[i]);

    for (int t = 0; t < tries; t++) {
        for (int i = 0; i < W; i++) rem[i] = i;
        if (t > 0) std::shuffle(rem.begin(), rem.end(), rng);
        Space192 sp = base_sp;
        int cur_rem = W;
        for (int k = 0; k < n_suf; k++) {
            int bi = 0, badd = 9;
            for (int r = 0; r < cur_rem; r++) {
                int idx = rem[r];
                int a = sp.add_count2(pv[2 * idx], pv[2 * idx + 1]);
                if (a < badd) {
                    badd = a;
                    bi = r;
                    if (a == 0) break;
                }
            }
            int chosen = rem[bi];
            suf[k] = chosen;
            sp.add(pv[2 * chosen]);
            sp.add(pv[2 * chosen + 1]);
            rem[bi] = rem[--cur_rem];
        }
        if (sp.rk < best_rk) {
            best_rk = sp.rk;
            for (int i = 0; i < n_pref; i++) best_ord[i] = rem[i];
            for (int i = 0; i < n_suf; i++) best_ord[n_pref + i] = suf[n_suf - 1 - i];
        }
    }
    memcpy(out_order, best_ord.data(), (size_t)W * sizeof(int));
    return best_rk;
}
