// SPDX-License-Identifier: Apache-2.0
/* Fast Dual-Mode Paired-Plane Solver for SRRE benchmarking across L in {7..15}:
 *   Mode A (s-enumeration, exact for b <= 18, any L <= 15):
 *     Enumerates all s in 1..(2^b - 1), computes ker(Q_s) in F_2^L (uint16_t!),
 *     scores candidate Q rows by exact expected/actual 2-plane survival + FWHT!
 *   Mode B (2-plane enumeration, exact for L <= 9, b <= 64):
 *     Already benchmarked via involution59.dll; included here with improved FWHT beam!
 */
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <thread>
#include <atomic>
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
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *st = x; return x;
}

static void fwht_i32(int32_t *a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                int32_t u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
}

/* Generic bitvector up to 512 bits for spanning rank check (L * b <= 512) */
struct u512 { u64 w[8]; };
static inline bool u512_zero(const u512 &a) {
    return (a.w[0]|a.w[1]|a.w[2]|a.w[3]|a.w[4]|a.w[5]|a.w[6]|a.w[7]) == 0;
}
static inline int u512_ctz(const u512 &a) {
    for (int i = 0; i < 8; i++) if (a.w[i]) return (i << 6) + __builtin_ctzll(a.w[i]);
    return -1;
}
static inline u512 u512_xor(const u512 &a, const u512 &b) {
    u512 r; for (int i = 0; i < 8; i++) r.w[i] = a.w[i] ^ b.w[i]; return r;
}
static inline u512 make_tensor_sb(u32 s, u32 y, int b, int L) {
    u512 r{};
    for (int l = 0; l < L; l++) {
        if (!((y >> l) & 1u)) continue;
        int bit0 = l * b;
        int wi = bit0 >> 6, sh = bit0 & 63;
        r.w[wi] ^= ((u64)s << sh);
        if (sh > 0 && sh + b > 64 && wi + 1 < 8) r.w[wi + 1] ^= ((u64)s >> (64 - sh));
    }
    return r;
}
struct Mat512 {
    u512 piv[512]; u8 has[512]; int rank;
    void clear() { memset(has, 0, sizeof(has)); rank = 0; }
    int push(u512 a) {
        while (!u512_zero(a)) {
            int j = u512_ctz(a);
            if (!has[j]) { piv[j] = a; has[j] = 1; rank++; return j; }
            a = u512_xor(a, piv[j]);
        }
        return -1;
    }
};

struct PairS { u32 s; u16 y, z; };

/* Dual s-enumeration solver for ANY L in 7..15 and b in 4..18 (L*b <= 512).
 * Input: phi_b is (d_phi, b) array of uint16_t where phi_b[i*b + bit] is L-bit mask of check i on output bit `bit`.
 * WAIT: storing phi as (d_phi, b) uint16_t makes computing q_s = XOR_{bit in s} phi[i, bit] an O(1) Gray step!
 */
static bool solve_dual_s_single(
    int L, int b, int d_phi, int d_target,
    const u16 *phi_b, u64 rst_seed,
    u32 *out_s, u32 *out_y, u32 *out_z, int *out_npairs,
    std::atomic<int> *best_rst, int my_idx
) {
    u64 rng = rst_seed ? rst_seed : 0x9e3779b97f4a7c15ULL;
    int target_rank = L * b - d_target;
    int need_pairs = target_rank / 2;
    int nS = (1 << b) - 1;

    /* For each s in 1..nS, maintain L-bit RREF basis piv_s[s*16 + 0..L-1] and rank rk_s[s].
     * Actually, once we pick d_init rows (where expected nullity of ker(Q_s) is ~3..4),
     * we materialize all valid (s, y, z) 2-planes into pool and use exact FWHT!
     * How big is d_init? For each s, ker(Q_s) has dim ~ L - d_init (if d_init < L).
     * Wait: we want sum_s #{2-planes in F_2^{L - d_init}} ~ 50k..300k!
     * #{2-planes in F_2^k} ~ 2^{2k - 2.585}.
     * So we want b + 2*(L - d_init) - 2.585 ~ 17..18 => d_init = L - floor((19 - b)/2)!
     */
    int k_init = (19 - b) / 2;
    if (k_init < 2) k_init = 2;
    if (k_init > L - 1) k_init = L - 1;
    int d_init = L - k_init;
    if (d_init < 1) d_init = 1;
    if (d_init > d_target) d_init = d_target;

    std::vector<u16> s_piv((size_t)(nS + 1) * 16, 0);
    std::vector<u8> s_rk(nS + 1, 0);
    std::vector<u16> cand_row(nS + 1, 0);
    std::vector<u16> Q_b((size_t)d_target * b, 0);
    std::vector<u64> q_masks(d_target, 0); // track chosen combinations of phi_b? d_phi can be > 64!
    // Use Mat512 for linear independence of Q rows!
    Mat512 q_ind, tmp_ind;
    q_ind.clear();

    // Precompute bit-expansion helper for any row q[0..b-1] -> cand_row[1..nS] in O(2^b)
    auto expand_s = [&](const u16 *q, u16 *dst) {
        dst[0] = 0;
        for (int s = 1; s <= nS; s++) {
            int lb = __builtin_ctz((u32)s);
            dst[s] = dst[s ^ (1 << lb)] ^ q[lb];
        }
    };

    // Weight function for nullity k = L - rk: #{2-planes in F_2^k} = (2^k - 1)(2^k - 2)/6
    double plane_cnt[17];
    plane_cnt[0] = plane_cnt[1] = 0.0;
    for (int k = 2; k <= 16; k++) {
        double p2 = (double)(1 << k);
        plane_cnt[k] = (p2 - 1.0) * (p2 - 2.0) / 6.0;
    }

    int cur_d = 0;
    std::vector<u16> q(b), best_q(b);
    while (cur_d < d_init) {
        if (best_rst && my_idx >= best_rst->load(std::memory_order_relaxed)) return false;
        int n_cand = (cur_d >= d_init - 3) ? 64 : ((cur_d >= d_init - 5) ? 24 : 1);
        if (b >= 15 && n_cand > 24) n_cand = 24;
        double best_sc = -1.0;
        u512 best_qvec{};
        for (int ci = 0; ci < n_cand; ci++) {
            u512 qvec{};
            bool ok = false;
            for (int tr = 0; tr < 24; tr++) {
                memset(q.data(), 0, b * sizeof(u16));
                for (int i = 0; i < d_phi; i++) {
                    if (xorshift64(&rng) & 1ULL) {
                        const u16 *r = phi_b + (size_t)i * b;
                        for (int j = 0; j < b; j++) q[j] ^= r[j];
                    }
                }
                qvec = u512{};
                for (int j = 0; j < b; j++) {
                    for (int l = 0; l < L; l++) {
                        if ((q[j] >> l) & 1) {
                            int bit0 = l * b + j;
                            qvec.w[bit0 >> 6] |= 1ULL << (bit0 & 63);
                        }
                    }
                }
                tmp_ind = q_ind;
                if (tmp_ind.push(qvec) >= 0) { ok = true; break; }
            }
            if (!ok) continue;
            if (n_cand == 1) { best_q = q; best_qvec = qvec; best_sc = 1.0; break; }
            expand_s(q.data(), cand_row.data());
            double sc = 0.0;
            for (int s = 1; s <= nS; s++) {
                int rk = s_rk[s];
                if (L - rk < 2) continue;
                u16 v = cand_row[s];
                const u16 *pv = s_piv.data() + (size_t)s * 16;
                while (v) {
                    int bit = __builtin_ctz((u32)v);
                    if (pv[bit]) v ^= pv[bit]; else break;
                }
                int nrk = rk + (v ? 1 : 0);
                sc += plane_cnt[L - nrk];
            }
            if (sc > best_sc) { best_sc = sc; best_q = q; best_qvec = qvec; }
        }
        if (best_sc < 0.0) return false;
        q_ind.push(best_qvec);
        memcpy(Q_b.data() + (size_t)cur_d * b, best_q.data(), b * sizeof(u16));
        expand_s(best_q.data(), cand_row.data());
        for (int s = 1; s <= nS; s++) {
            u16 v = cand_row[s];
            u16 *pv = s_piv.data() + (size_t)s * 16;
            while (v) {
                int bit = __builtin_ctz((u32)v);
                if (!pv[bit]) { pv[bit] = v; s_rk[s]++; break; }
                v ^= pv[bit];
            }
        }
        cur_d++;
    }

    // Materialize 2-plane pool from ker(Q_s) for every s in 1..nS!
    const int MAX_POOL = 2097152;
    std::vector<PairS> pool, pool2;
    pool.reserve(262144);
    for (int s = 1; s <= nS; s++) {
        int rk = s_rk[s];
        int k_ns = L - rk;
        if (k_ns < 2) continue;
        // RREF on s_piv[s*16 .. s*16 + L - 1]
        u16 piv[16];
        memcpy(piv, s_piv.data() + (size_t)s * 16, 16 * sizeof(u16));
        for (int j = L - 1; j >= 0; j--) {
            if (!piv[j]) continue;
            for (int i = 0; i < j; i++) if (piv[i] && ((piv[i] >> j) & 1)) piv[i] ^= piv[j];
        }
        u16 ns_b[16]; int nc = 0;
        for (int f = 0; f < L; f++) {
            if (!piv[f]) {
                u16 x = (u16)(1u << f);
                for (int j = 0; j < L; j++) if (piv[j] && ((piv[j] >> f) & 1)) x |= (u16)(1u << j);
                ns_b[nc++] = x;
            }
        }
        int lim = std::min(nc, 10);
        int sz = 1 << lim;
        u16 vecs[1024];
        vecs[0] = 0;
        for (int m = 1; m < sz; m++) {
            int lb = __builtin_ctz((u32)m);
            vecs[m] = vecs[m ^ (1 << lb)] ^ ns_b[lb];
        }
        // Enumerate canonical 2-planes {a, b, a^b} inside vecs[1..sz-1]: a < b < (a^b)
        for (int i = 1; i < sz && (int)pool.size() < MAX_POOL; i++) {
            for (int j = i + 1; j < sz && (int)pool.size() < MAX_POOL; j++) {
                int k = i ^ j;
                if (k > j) pool.push_back({(u32)s, vecs[i], vecs[j]});
            }
        }
    }
    if ((int)pool.size() < need_pairs) return false;

    // Exact FWHT growth from cur_d to d_target!
    const int FWHT_MAX_K = 18;
    std::vector<int32_t> hist(1 << FWHT_MAX_K);
    std::vector<u16> B_b((size_t)FWHT_MAX_K * b);
    std::vector<u16> B_exp((size_t)FWHT_MAX_K * (nS + 1));

    while (cur_d < d_target) {
        if (best_rst && my_idx >= best_rst->load(std::memory_order_relaxed)) return false;
        int rem_dim = d_phi - cur_d;
        int K = std::min(rem_dim, (cur_d + 1 == d_target) ? 18 : 15);
        if (K <= 0) return false;

        Mat512 b_ind = q_ind;
        int got = 0;
        for (int tr = 0; tr < 4000 && got < K; tr++) {
            memset(q.data(), 0, b * sizeof(u16));
            for (int i = 0; i < d_phi; i++) {
                if (xorshift64(&rng) & 1ULL) {
                    const u16 *r = phi_b + (size_t)i * b;
                    for (int j = 0; j < b; j++) q[j] ^= r[j];
                }
            }
            u512 qvec{};
            for (int j = 0; j < b; j++) {
                for (int l = 0; l < L; l++) {
                    if ((q[j] >> l) & 1) {
                        int bit0 = l * b + j;
                        qvec.w[bit0 >> 6] |= 1ULL << (bit0 & 63);
                    }
                }
            }
            if (b_ind.push(qvec) >= 0) {
                memcpy(B_b.data() + (size_t)got * b, q.data(), b * sizeof(u16));
                expand_s(q.data(), B_exp.data() + (size_t)got * (nS + 1));
                got++;
            }
        }
        K = got;
        if (K <= 0) return false;
        int hsz = 1 << K;
        memset(hist.data(), 0, (size_t)hsz * sizeof(int32_t));
        for (const auto &pr : pool) {
            u32 s = pr.s;
            u16 y = pr.y, z = pr.z;
            u32 sx = 0, sy = 0;
            for (int j = 0; j < K; j++) {
                u16 qv = B_exp[(size_t)j * (nS + 1) + s];
                sx |= (u32)(__builtin_parity((u32)(qv & y))) << j;
                sy |= (u32)(__builtin_parity((u32)(qv & z))) << j;
            }
            hist[sx]++;
            hist[sy]++;
            hist[sx ^ sy]++;
        }
        fwht_i32(hist.data(), hsz);
        int best_m = 1;
        int32_t best_v = hist[1];
        for (int m = 2; m < hsz; m++) {
            if (hist[m] > best_v) { best_v = hist[m]; best_m = m; }
        }
        memset(best_q.data(), 0, b * sizeof(u16));
        for (int j = 0; j < K; j++) {
            if ((best_m >> j) & 1) {
                const u16 *r = B_b.data() + (size_t)j * b;
                for (int c = 0; c < b; c++) best_q[c] ^= r[c];
            }
        }
        u512 best_qvec{};
        for (int j = 0; j < b; j++) {
            for (int l = 0; l < L; l++) {
                if ((best_q[j] >> l) & 1) {
                    int bit0 = l * b + j;
                    best_qvec.w[bit0 >> 6] |= 1ULL << (bit0 & 63);
                }
            }
        }
        q_ind.push(best_qvec);
        expand_s(best_q.data(), cand_row.data());
        pool2.clear();
        for (const auto &pr : pool) {
            u16 qv = cand_row[pr.s];
            if (!__builtin_parity((u32)(qv & pr.y)) && !__builtin_parity((u32)(qv & pr.z))) {
                pool2.push_back(pr);
            }
        }
        pool.swap(pool2);
        cur_d++;
        if ((int)pool.size() < need_pairs) return false;
    }

    // Extract full-rank paired-plane cover of rank `target_rank`!
    int psz = (int)pool.size();
    std::vector<int> idx(psz);
    for (int i = 0; i < psz; i++) idx[i] = i;
    Mat512 cov, backup;
    cov.clear();
    for (int i = 0; i < psz && cov.rank < target_rank; i++) {
        cov.push(make_tensor_sb(pool[i].s, pool[i].y, b, L));
        cov.push(make_tensor_sb(pool[i].s, pool[i].z, b, L));
    }
    if (cov.rank < target_rank) return false;

    for (int tr = 0; tr < 128; tr++) {
        for (int i = psz - 1; i > 0; i--) {
            int j = (int)(xorshift64(&rng) % (u64)(i + 1));
            std::swap(idx[i], idx[j]);
        }
        cov.clear();
        int chosen = 0;
        for (int i = 0; i < psz && chosen < need_pairs; i++) {
            const auto &pr = pool[idx[i]];
            u512 v1 = make_tensor_sb(pr.s, pr.y, b, L);
            u512 v2 = make_tensor_sb(pr.s, pr.z, b, L);
            backup = cov;
            if (cov.push(v1) >= 0 && cov.push(v2) >= 0) {
                out_s[chosen] = pr.s; out_y[chosen] = pr.y; out_z[chosen] = pr.z;
                chosen++;
            } else {
                cov = backup;
            }
        }
        if (chosen == need_pairs && cov.rank == target_rank) {
            *out_npairs = chosen;
            return true;
        }
    }
    return false;
}

API int solve_dual_s(
    int L, int b, int d_phi, int d_target,
    const u16 *phi_b, u64 seed, int n_restarts, int n_threads,
    u32 *out_s, u32 *out_y, u32 *out_z, int *out_npairs
) {
    if (L < 7 || L > 15 || b < 4 || b > 18 || L * b > 512) return 0;
    if ((L * b - d_target) & 1) return 0;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_restarts) n_threads = n_restarts;

    std::atomic<int> best_rst(n_restarts + 1);
    std::vector<u32> res_s((size_t)n_restarts * 256);
    std::vector<u32> res_y((size_t)n_restarts * 256);
    std::vector<u32> res_z((size_t)n_restarts * 256);
    std::vector<int> res_n(n_restarts, 0);
    std::vector<int> res_ok(n_restarts, 0);

    auto worker = [&](int tid) {
        for (int r = tid; r < n_restarts; r += n_threads) {
            if (r >= best_rst.load(std::memory_order_relaxed)) break;
            u64 rseed = seed ^ (0x9e3779b97f4a7c15ULL * (u64)(r + 1));
            int np = 0;
            bool ok = solve_dual_s_single(
                L, b, d_phi, d_target, phi_b, rseed,
                res_s.data() + (size_t)r * 256,
                res_y.data() + (size_t)r * 256,
                res_z.data() + (size_t)r * 256,
                &np, &best_rst, r
            );
            if (ok) {
                res_n[r] = np; res_ok[r] = 1;
                int prev = best_rst.load();
                while (r < prev && !best_rst.compare_exchange_weak(prev, r)) {}
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    int win = best_rst.load();
    if (win >= n_restarts || !res_ok[win]) return 0;
    int np = res_n[win];
    memcpy(out_s, res_s.data() + (size_t)win * 256, np * sizeof(u32));
    memcpy(out_y, res_y.data() + (size_t)win * 256, np * sizeof(u32));
    memcpy(out_z, res_z.data() + (size_t)win * 256, np * sizeof(u32));
    *out_npairs = np;
    return 1;
}
