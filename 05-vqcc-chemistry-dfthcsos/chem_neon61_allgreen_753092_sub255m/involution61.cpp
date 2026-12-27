// SPDX-License-Identifier: Apache-2.0
/* Clean-room Apache-2.0 C++/AVX-512 Reachable-State Involution Engine #61
 * for FeMoCo76o113e (11, 127, 37), brot = 7, discussion/753092 word-controlled loaders.
 *
 * Exports:
 *   1. solve_pairs_beam_l7_gen : Generalized deterministic FWHT Beam Search for L=7, m <= 64,
 *                                arbitrary d_phi <= 96 (unlocks Theorem 9 dead-cell nullspace
 *                                expansion to hit d_target=20 -> W=95 and d_target=22 -> W=94!).
 *   2. steer_192_mt            : Deterministic chunk-parallel AVX-512 blocked-8x8 1-CCX steering
 *                                for arbitrary H <= 192.
 *   3. order_greedy_suf_192    : Fast deterministic randomized greedy-suffix pair ordering.
 */
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <thread>
#include <atomic>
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
 * PART 1: u512 GF(2) Linear Algebra + Generalized L=7 FWHT Beam Search
 * ========================================================================= */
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
static inline u512 make_tensor_gen(u64 s, u32 y, int m, int L) {
    u512 r{};
    for (int l = 0; l < L; l++) {
        if (!((y >> l) & 1u)) continue;
        int bit0 = l * m;
        int wi = bit0 >> 6, sh = bit0 & 63;
        r.w[wi] ^= (s << sh);
        if (sh > 0 && sh + m > 64 && wi + 1 < 8) r.w[wi + 1] ^= (s >> (64 - sh));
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

struct u128_mask {
    u64 lo, hi;
    bool zero() const { return (lo | hi) == 0; }
    int ctz() const { return lo ? __builtin_ctzll(lo) : (hi ? 64 + __builtin_ctzll(hi) : -1); }
    u128_mask operator^(const u128_mask &o) const { return {lo ^ o.lo, hi ^ o.hi}; }
    bool bit(int i) const { return i < 64 ? ((lo >> i) & 1ULL) : ((hi >> (i - 64)) & 1ULL); }
    static u128_mask single(int i) { return i < 64 ? u128_mask{1ULL << i, 0} : u128_mask{0, 1ULL << (i - 64)}; }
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
        for (int i = 0; i < j; i++) if (piv[i] && ((piv[i] >> j) & 1ULL)) piv[i] ^= piv[j];
    }
    int cnt = 0;
    for (int f = 0; f < m && cnt < max_ns; f++) {
        if (!piv[f]) {
            u64 x = 1ULL << f;
            for (int j = 0; j < m; j++) if (piv[j] && ((piv[j] >> f) & 1ULL)) x |= (1ULL << j);
            out_ns[cnt++] = x;
        }
    }
    return cnt;
}

static void expand_q7(const u64 *q, u64 *qy) {
    qy[0] = 0;
    for (int y = 1; y < 128; y++) {
        int l = __builtin_ctz((u32)y);
        qy[y] = qy[y ^ (1 << l)] ^ q[l];
    }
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

struct Pair64 { u64 s; u16 y, z; };

struct BeamStateGen {
    int d;
    u128_mask basis[32];  // RREF basis over phi rows (d_phi <= 96)
    u64 hash;
    std::vector<Pair64> pool;
};

static u64 canonicalize_basis_u128(u128_mask *b, int d) {
    u128_mask piv[96]{};
    int pcols[32], np = 0;
    for (int i = 0; i < d; i++) {
        u128_mask v = b[i];
        while (!v.zero()) {
            int j = v.ctz();
            if (piv[j].zero()) { piv[j] = v; pcols[np++] = j; break; }
            v = v ^ piv[j];
        }
    }
    std::sort(pcols, pcols + np);
    for (int a = np - 1; a >= 0; a--) {
        int pa = pcols[a];
        for (int c = 0; c < a; c++) {
            int pc = pcols[c];
            if (piv[pc].bit(pa)) piv[pc] = piv[pc] ^ piv[pa];
        }
    }
    u64 h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < np; i++) {
        b[i] = piv[pcols[i]];
        h ^= b[i].lo; h *= 0x100000001b3ULL;
        h ^= b[i].hi; h *= 0x100000001b3ULL;
    }
    return h;
}

static bool extract_cover_l7(
    const std::vector<Pair64> &pool, int m, int target_rank, int need_pairs, u64 *rng,
    u64 *out_s, u32 *out_y, u32 *out_z, int *out_npairs
) {
    int psz = (int)pool.size();
    if (psz < need_pairs) return false;
    Mat512 cov, backup;
    cov.clear();
    for (int i = 0; i < psz && cov.rank < target_rank; i++) {
        cov.push(make_tensor_gen(pool[i].s, pool[i].y, m, 7));
        cov.push(make_tensor_gen(pool[i].s, pool[i].z, m, 7));
    }
    if (cov.rank < target_rank) return false;
    std::vector<int> idx(psz);
    for (int i = 0; i < psz; i++) idx[i] = i;
    for (int tr = 0; tr < 192; tr++) {
        for (int i = psz - 1; i > 0; i--) {
            int j = (int)(xorshift64(rng) % (u64)(i + 1));
            std::swap(idx[i], idx[j]);
        }
        cov.clear();
        int chosen = 0;
        for (int i = 0; i < psz && chosen < need_pairs; i++) {
            const Pair64 &pr = pool[idx[i]];
            u512 v1 = make_tensor_gen(pr.s, pr.y, m, 7);
            u512 v2 = make_tensor_gen(pr.s, pr.z, m, 7);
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

/* Generalized L=7 FWHT Beam Search for d_phi <= 96, m <= 64!
 * Uses K = min(d_phi - d, 16) at intermediate steps and K = min(d_phi - d, 19) at final steps,
 * canonical RREF deduplication over u128 masks, and also returns the chosen Q basis masks!
 * NOTE: out_Q_masks receives d_target pairs of (lo, hi) uint64_t encoding which phi_7 rows form Q!
 */
static bool solve_beam_l7_gen_single(
    int m, int d_phi, int d_target, int beam_w,
    const u64 *phi_7, u64 rst_seed,
    const std::vector<u16> &pl_y, const std::vector<u16> &pl_z,
    int need_pairs, int target_rank,
    u64 *out_s, u32 *out_y, u32 *out_z, u64 *out_q_lo, u64 *out_q_hi,
    std::atomic<int> *best_rst, int my_idx
) {
    u64 rng = rst_seed ? rst_seed : 0x517cc1b727220a95ULL;
    int n_planes = (int)pl_y.size();
    int d_init = (m - 5) / 2;  // for m=30 -> d_init=12 (~168k pool, lets FWHT optimize step 12->13!)
    if (d_init < 1) d_init = 1;
    if (d_init > d_target) d_init = d_target;

    // Expand every phi row to 128-entry table once: phi_y[i*128 + y]
    std::vector<u64> phi_y((size_t)d_phi * 128);
    for (int i = 0; i < d_phi; i++) expand_q7(phi_7 + (size_t)i * 7, phi_y.data() + (size_t)i * 128);

    // Step 1: Build d_init plane-rank-scored checks
    std::vector<u64> pl_piv((size_t)n_planes * 64, 0);
    std::vector<int> pl_rk(n_planes, 0);
    u128_mask init_basis[32]{};
    u128_mask q_piv[96]{};
    u64 cand_qy[128];

    auto eval_mask_qy = [&](const u128_mask &cm, u64 *dst) {
        memset(dst, 0, 128 * sizeof(u64));
        for (int i = 0; i < d_phi; i++) {
            if (cm.bit(i)) {
                const u64 *src = phi_y.data() + (size_t)i * 128;
                for (int y = 0; y < 128; y++) dst[y] ^= src[y];
            }
        }
    };
    auto rand_indep_mask = [&](u128_mask *piv_arr) -> u128_mask {
        for (int tr = 0; tr < 64; tr++) {
            u128_mask cm{0, 0};
            if (d_phi <= 64) {
                u64 mask = (d_phi == 64) ? ~0ULL : ((1ULL << d_phi) - 1ULL);
                cm.lo = xorshift64(&rng) & mask;
            } else {
                cm.lo = xorshift64(&rng);
                cm.hi = xorshift64(&rng) & ((1ULL << (d_phi - 64)) - 1ULL);
            }
            u128_mask v = cm;
            while (!v.zero()) {
                int j = v.ctz();
                if (piv_arr[j].zero()) return cm;
                v = v ^ piv_arr[j];
            }
        }
        return {0, 0};
    };
    auto insert_mask = [&](u128_mask *piv_arr, u128_mask v) -> bool {
        while (!v.zero()) {
            int j = v.ctz();
            if (piv_arr[j].zero()) { piv_arr[j] = v; return true; }
            v = v ^ piv_arr[j];
        }
        return false;
    };

    for (int cur_d = 0; cur_d < d_init; cur_d++) {
        if (best_rst && my_idx >= best_rst->load(std::memory_order_relaxed)) return false;
        int n_cand = (cur_d >= d_init - 5) ? 256 : ((cur_d >= d_init - 8) ? 64 : 1);
        double best_sc = -1.0;
        u128_mask best_cm{0, 0};
        for (int ci = 0; ci < n_cand; ci++) {
            u128_mask cm = rand_indep_mask(q_piv);
            if (cm.zero()) continue;
            if (n_cand == 1) { best_cm = cm; best_sc = 1.0; break; }
            eval_mask_qy(cm, cand_qy);
            double sc = 0.0;
            for (int pi = 0; pi < n_planes; pi++) {
                const u64 *pv = pl_piv.data() + (size_t)pi * 64;
                int rk = pl_rk[pi];
                u64 v1 = cand_qy[pl_y[pi]], v2 = cand_qy[pl_z[pi]];
                while (v1) { int b = __builtin_ctzll(v1); if (pv[b]) v1 ^= pv[b]; else break; }
                int add = 0, b1 = -1;
                if (v1) { add = 1; b1 = __builtin_ctzll(v1); }
                while (v2) {
                    int b = __builtin_ctzll(v2);
                    if (pv[b]) v2 ^= pv[b]; else if (b == b1) v2 ^= v1; else break;
                }
                if (v2) add++;
                int ns = m - (rk + add);
                if (ns > 0) sc += (double)(1ULL << std::min(ns, 20));
            }
            if (sc > best_sc) { best_sc = sc; best_cm = cm; }
        }
        if (best_sc < 0.0) return false;
        insert_mask(q_piv, best_cm);
        init_basis[cur_d] = best_cm;
        eval_mask_qy(best_cm, cand_qy);
        for (int pi = 0; pi < n_planes; pi++) {
            u64 *pv = pl_piv.data() + (size_t)pi * 64;
            u64 vs[2] = {cand_qy[pl_y[pi]], cand_qy[pl_z[pi]]};
            for (int t = 0; t < 2; t++) {
                u64 v = vs[t];
                while (v) {
                    int b = __builtin_ctzll(v);
                    if (!pv[b]) { pv[b] = v; pl_rk[pi]++; break; }
                    v ^= pv[b];
                }
            }
        }
    }

    // Materialize initial pool
    BeamStateGen st0;
    st0.d = d_init;
    memcpy(st0.basis, init_basis, d_init * sizeof(u128_mask));
    st0.hash = canonicalize_basis_u128(st0.basis, d_init);
    st0.pool.reserve(262144);
    u64 init_qy[32][128];
    for (int i = 0; i < d_init; i++) eval_mask_qy(st0.basis[i], init_qy[i]);
    u64 rows_eq[64], ns_b[64];
    for (int pi = 0; pi < n_planes; pi++) {
        u16 y = pl_y[pi], z = pl_z[pi];
        for (int i = 0; i < d_init; i++) {
            rows_eq[2 * i] = init_qy[i][y];
            rows_eq[2 * i + 1] = init_qy[i][z];
        }
        int k_ns = nullspace_u64(rows_eq, 2 * d_init, m, ns_b, 64);
        if (k_ns <= 0) continue;
        int lim = std::min(k_ns, 10);
        int n_enum = (1 << lim) - 1;
        for (int cm = 1; cm <= n_enum && (int)st0.pool.size() < 2097152; cm++) {
            u64 s = 0; int t = cm;
            while (t) { int j = __builtin_ctz((u32)t); s ^= ns_b[j]; t &= t - 1; }
            st0.pool.push_back({s, y, z});
        }
    }
    if ((int)st0.pool.size() < need_pairs) return false;
    if (d_init == d_target) {
        int np = 0;
        if (extract_cover_l7(st0.pool, m, target_rank, need_pairs, &rng, out_s, out_y, out_z, &np)) {
            for (int i = 0; i < d_target; i++) { out_q_lo[i] = st0.basis[i].lo; out_q_hi[i] = st0.basis[i].hi; }
            return true;
        }
        return false;
    }

    std::vector<BeamStateGen> beam;
    beam.push_back(std::move(st0));
    std::vector<int32_t> hist(1 << 18);
    u64 Bqy[18][128];
    u128_mask B_masks[18];

    struct CandChild {
        int score;
        int parent_idx;
        u128_mask new_mask;
        u64 hash;
        u128_mask new_basis[32];
    };

    for (int step_d = d_init; step_d < d_target; step_d++) {
        if (best_rst && my_idx >= best_rst->load(std::memory_order_relaxed)) return false;
        int rem_dim = d_phi - step_d;
        // Larger FWHT dimension K gives exponentially stronger survival at high d_phi!
        int K_cap = (beam.size() <= 8) ? 18 : ((step_d >= d_target - 3) ? 17 : 15);
        int K = std::min(rem_dim, K_cap);
        if (K <= 0) return false;
        int hsz = 1 << K;
        int keep_per_parent = (step_d == d_init) ? beam_w : ((step_d + 1 == d_target) ? 16 : 20);

        std::vector<CandChild> cands;
        cands.reserve((size_t)beam.size() * keep_per_parent);
        std::unordered_set<u64> seen_h;
        seen_h.reserve((size_t)beam.size() * keep_per_parent * 2);

        for (int bi = 0; bi < (int)beam.size(); bi++) {
            const BeamStateGen &st = beam[bi];
            int psz = (int)st.pool.size();
            if (psz < need_pairs) continue;

            // Sample K linearly independent complement directions outside st.basis!
            u128_mask comp_piv[96]{};
            for (int i = 0; i < step_d; i++) insert_mask(comp_piv, st.basis[i]);
            int got = 0;
            if (rem_dim <= K) {
                // Exact full complement basis!
                for (int i = 0; i < d_phi && got < K; i++) {
                    u128_mask e = u128_mask::single(i);
                    if (insert_mask(comp_piv, e)) {
                        B_masks[got] = e;
                        memcpy(Bqy[got], phi_y.data() + (size_t)i * 128, 128 * sizeof(u64));
                        got++;
                    }
                }
            } else {
                for (int tr = 0; tr < 2000 && got < K; tr++) {
                    u128_mask cm = rand_indep_mask(comp_piv);
                    if (!cm.zero() && insert_mask(comp_piv, cm)) {
                        B_masks[got] = cm;
                        eval_mask_qy(cm, Bqy[got]);
                        got++;
                    }
                }
            }
            int Ku = got;
            if (Ku <= 0) continue;
            int u_hsz = 1 << Ku;
            memset(hist.data(), 0, (size_t)u_hsz * sizeof(int32_t));
            for (int i = 0; i < psz; i++) {
                u64 s = st.pool[i].s; u16 y = st.pool[i].y, z = st.pool[i].z;
                u32 sx = 0, sy = 0;
                for (int j = 0; j < Ku; j++) {
                    sx |= (u32)(__builtin_parityll(Bqy[j][y] & s)) << j;
                    sy |= (u32)(__builtin_parityll(Bqy[j][z] & s)) << j;
                }
                hist[sx]++; hist[sy]++; hist[sx ^ sy]++;
            }
            fwht_i32(hist.data(), u_hsz);
            int min_surv = need_pairs;
            int min_h = 4 * min_surv - psz;
            std::vector<std::pair<int32_t, int>> top;
            top.reserve(256);
            for (int cm = 1; cm < u_hsz; cm++) {
                if (hist[cm] >= min_h) top.push_back({hist[cm], cm});
            }
            if ((int)top.size() > keep_per_parent) {
                std::nth_element(top.begin(), top.begin() + keep_per_parent, top.end(),
                                 [](const auto &a, const auto &b){ return a.first > b.first; });
                top.resize(keep_per_parent);
            }
            for (const auto &kv : top) {
                int surv = (kv.first + psz) >> 2;
                int cm = kv.second;
                u128_mask nm{0, 0};
                for (int j = 0; j < Ku; j++) if ((cm >> j) & 1) nm = nm ^ B_masks[j];
                CandChild ch;
                ch.score = surv;
                ch.parent_idx = bi;
                ch.new_mask = nm;
                memcpy(ch.new_basis, st.basis, step_d * sizeof(u128_mask));
                ch.new_basis[step_d] = nm;
                ch.hash = canonicalize_basis_u128(ch.new_basis, step_d + 1);
                if (seen_h.insert(ch.hash).second) cands.push_back(std::move(ch));
            }
        }
        if (cands.empty()) return false;
        int take = std::min((int)cands.size(), (step_d + 1 == d_target) ? std::max(beam_w, 128) : beam_w);
        if ((int)cands.size() > take) {
            std::nth_element(cands.begin(), cands.begin() + take, cands.end(),
                             [](const CandChild &a, const CandChild &b){ return a.score > b.score; });
            cands.resize(take);
        }
        std::sort(cands.begin(), cands.end(),
                  [](const CandChild &a, const CandChild &b){ return a.score > b.score; });

        std::vector<BeamStateGen> next_beam;
        next_beam.reserve(take);
        for (int ci = 0; ci < take; ci++) {
            const CandChild &ch = cands[ci];
            const BeamStateGen &par = beam[ch.parent_idx];
            eval_mask_qy(ch.new_mask, cand_qy);
            std::vector<Pair64> npool;
            npool.reserve((size_t)ch.score + 8);
            for (const Pair64 &pr : par.pool) {
                if (!__builtin_parityll(cand_qy[pr.y] & pr.s) && !__builtin_parityll(cand_qy[pr.z] & pr.s)) {
                    npool.push_back(pr);
                }
            }
            if ((int)npool.size() < need_pairs) continue;
            if (step_d + 1 == d_target) {
                int np = 0;
                if (extract_cover_l7(npool, m, target_rank, need_pairs, &rng, out_s, out_y, out_z, &np)) {
                    for (int i = 0; i < d_target; i++) {
                        out_q_lo[i] = ch.new_basis[i].lo;
                        out_q_hi[i] = ch.new_basis[i].hi;
                    }
                    return true;
                }
            } else {
                BeamStateGen nst;
                nst.d = step_d + 1;
                memcpy(nst.basis, ch.new_basis, nst.d * sizeof(u128_mask));
                nst.hash = ch.hash;
                nst.pool = std::move(npool);
                next_beam.push_back(std::move(nst));
            }
        }
        if (step_d + 1 == d_target) return false;
        beam.swap(next_beam);
        if (beam.empty()) return false;
    }
    return false;
}

API int solve_pairs_beam_l7_gen(
    int m, int d_phi, int d_target, int beam_w,
    const u64 *phi_7, u64 seed, int n_restarts, int n_threads,
    u64 *out_s, u32 *out_y, u32 *out_z, u64 *out_q_lo, u64 *out_q_hi, int *out_npairs
) {
    if (m < 8 || m > 64 || d_phi <= 0 || d_phi > 96 || d_target < 0 || d_target > d_phi) return 0;
    if ((7 * m - d_target) & 1) return 0;
    int target_rank = 7 * m - d_target;
    int need_pairs = target_rank / 2;
    if (beam_w < 8) beam_w = 8;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_restarts) n_threads = n_restarts;

    std::vector<u16> pl_y, pl_z;
    pl_y.reserve(2667); pl_z.reserve(2667);
    for (u16 y = 1; y < 128; y++)
        for (u16 z = y + 1; z < 128; z++)
            if ((u16)(y ^ z) > z) { pl_y.push_back(y); pl_z.push_back(z); }

    std::atomic<int> best_rst(n_restarts + 1);
    std::vector<u64> res_s((size_t)n_restarts * 256);
    std::vector<u32> res_y((size_t)n_restarts * 256);
    std::vector<u32> res_z((size_t)n_restarts * 256);
    std::vector<u64> res_qlo((size_t)n_restarts * 32);
    std::vector<u64> res_qhi((size_t)n_restarts * 32);
    std::vector<int> res_ok(n_restarts, 0);

    auto worker = [&](int tid) {
        for (int r = tid; r < n_restarts; r += n_threads) {
            if (r >= best_rst.load(std::memory_order_relaxed)) break;
            u64 rseed = seed ^ (0x9e3779b97f4a7c15ULL * (u64)(r + 1));
            bool ok = solve_beam_l7_gen_single(
                m, d_phi, d_target, beam_w, phi_7, rseed, pl_y, pl_z, need_pairs, target_rank,
                res_s.data() + (size_t)r * 256, res_y.data() + (size_t)r * 256, res_z.data() + (size_t)r * 256,
                res_qlo.data() + (size_t)r * 32, res_qhi.data() + (size_t)r * 32, &best_rst, r
            );
            if (ok) {
                res_ok[r] = 1;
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
    memcpy(out_s, res_s.data() + (size_t)win * 256, need_pairs * sizeof(u64));
    memcpy(out_y, res_y.data() + (size_t)win * 256, need_pairs * sizeof(u32));
    memcpy(out_z, res_z.data() + (size_t)win * 256, need_pairs * sizeof(u32));
    memcpy(out_q_lo, res_qlo.data() + (size_t)win * 32, d_target * sizeof(u64));
    memcpy(out_q_hi, res_qhi.data() + (size_t)win * 32, d_target * sizeof(u64));
    *out_npairs = need_pairs;
    return 1;
}

/* =========================================================================
 * PART 2: AVX-512 Blocked-8x8 1-CCX Rank-1 Steering (H <= 192) & Ordering
 * ========================================================================= */
struct Vec192 {
    u64 a, b, c;
    inline Vec192 operator^(const Vec192 &o) const { return {a ^ o.a, b ^ o.b, c ^ o.c}; }
    inline Vec192 operator&(const Vec192 &o) const { return {a & o.a, b & o.b, c & o.c}; }
    inline int lead() const { return c ? 191 - __builtin_clzll(c) : b ? 127 - __builtin_clzll(b) : a ? 63 - __builtin_clzll(a) : -1; }
    inline int low()  const { return a ? __builtin_ctzll(a) : b ? 64 + __builtin_ctzll(b) : c ? 128 + __builtin_ctzll(c) : -1; }
    inline void toggle(int i) { if (i < 64) a ^= 1ULL << i; else if (i < 128) b ^= 1ULL << (i - 64); else c ^= 1ULL << (i - 128); }
    static inline Vec192 single(int i) { Vec192 x{0, 0, 0}; x.toggle(i); return x; }
};

struct Tagged192 {
    Vec192 base[192]{}, tag[192]{};
    bool push(Vec192 v, Vec192 t) {
        for (int p; (p = v.lead()) >= 0; ) {
            if (base[p].lead() < 0) { base[p] = v; tag[p] = t; return true; }
            v = v ^ base[p]; t = t ^ tag[p];
        }
        return false;
    }
    Vec192 image(Vec192 v) const {
        Vec192 y{0, 0, 0};
        for (int p; (p = v.lead()) >= 0; ) { y = y ^ tag[p]; v = v ^ base[p]; }
        return y;
    }
};

static inline bool deficient_192(const Vec192 *cols, int d, int q, int omit) {
    alignas(64) u64 lo[128]{}, hi[128]{};
    const int n = d - 2;
    const u64 mask = (q >= 128) ? ~0ULL : ((1ULL << (q - 64)) - 1ULL);
    for (int i = 1, j = 0; i < d; i++) {
        if (i != omit) { lo[j] = cols[i].a; hi[j++] = cols[i].b & mask; }
    }
    const int e = (n + 7) >> 3;
    for (int i = 0; i < n; i++) {
        const u64 a = lo[i], b = hi[i];
        if (!(a | b)) return true;
        const u64 u = a ? (a & -a) : (b & -b);
#ifdef __AVX512F__
        const __m512i A = _mm512_set1_epi64((long long)a);
        const __m512i B = _mm512_set1_epi64((long long)b);
        const __m512i U = _mm512_set1_epi64((long long)u);
        for (int k = i >> 3; k < e; k++) {
            __m512i L = _mm512_load_si512(lo + 8 * k);
            __m512i H = _mm512_load_si512(hi + 8 * k);
            __mmask8 m = _mm512_test_epi64_mask(a ? L : H, U);
            _mm512_store_si512(lo + 8 * k, _mm512_mask_xor_epi64(L, m, L, A));
            _mm512_store_si512(hi + 8 * k, _mm512_mask_xor_epi64(H, m, H, B));
        }
#else
        for (int k = i; k < n; k++) {
            if ((a ? lo[k] : hi[k]) & u) { lo[k] ^= a; hi[k] ^= b; }
        }
#endif
    }
    return false;
}

static int cut_192_chunk(
    int d, int x_start, int q, const Vec192 *p, u64 seed, int budget,
    u64 *out, std::atomic<int> *best_chunk, int my_chunk
) {
    u64 rng = seed ? seed : 0x243f6a8885a308d3ULL;
    Vec192 cols[128]{};
    u64 lo_mask = (x_start >= 63) ? 0ULL : (((1ULL << std::min(d, 63)) - 1ULL) & ~((1ULL << x_start) - 1ULL));
    u64 hi_mask = (d <= 63) ? 0ULL : (((1ULL << (d - 63)) - 1ULL) & ~((x_start > 63) ? ((1ULL << (x_start - 63)) - 1ULL) : 0ULL));
    u64 init = xorshift64(&rng) & lo_mask;
    u64 extra = xorshift64(&rng) & hi_mask;
    if (!init && !extra) {
        if (x_start < 63) init = 1ULL << x_start;
        else extra = 1ULL << (x_start - 63);
    }
    for (int i = x_start; i < d; i++) {
        if ((i < 63) ? ((init >> i) & 1ULL) : ((extra >> (i - 63)) & 1ULL)) {
            const Vec192 *row = p + i * d;
            for (int j = 1; j < d; j++) cols[j] = cols[j] ^ row[j];
        }
    }
    int nx = d - x_start;
    int ig[128];
    for (int i = 0; i < nx; i++) ig[i] = x_start + i;
    for (int i = nx - 1; i > 0; i--) {
        int j = (int)(xorshift64(&rng) % (u64)(i + 1));
        std::swap(ig[i], ig[j]);
    }
    for (int s = 0; s < budget; s++) {
        if ((s & 4095) == 0 && best_chunk && my_chunk >= best_chunk->load(std::memory_order_relaxed)) return -1;
        if (s) {
            int idx = ig[__builtin_ctz((u32)s) % nx];
            if (idx < 63) init ^= 1ULL << idx; else extra ^= 1ULL << (idx - 63);
            const Vec192 *row = p + idx * d;
            for (int j = 1; j < d; j++) cols[j] = cols[j] ^ row[j];
        }
        int omit = init ? __builtin_ctzll(init) : (extra ? 63 + __builtin_ctzll(extra) : -1);
        if (omit < 0) continue;
        if (q >= 64 && q <= 128 && q >= d - 2 && d <= 120) {
            if (!deficient_192(cols, d, q, omit)) continue;
        } else if (q < 64) {
            u64 b[64]{};
            int missing = 0; bool ok = false;
            u64 qmask = (q == 64) ? ~0ULL : ((1ULL << q) - 1ULL);
            for (int j = 1; j < d; j++) {
                u64 a = cols[j].a & qmask;
                while (a) {
                    int u = __builtin_ctzll(a);
                    if (!b[u]) { b[u] = a; break; }
                    a ^= b[u];
                }
                if (!a && ++missing > 1) { ok = true; break; }
            }
            if (!ok) continue;
        }
        Vec192 bs[192]{}, co[192]{};
        for (int j = 1; j < d; j++) {
            Vec192 a = cols[j], y = Vec192::single(j);
            for (int h; (h = a.low()) >= 0; ) {
                if (h >= q) {
                    out[0] = init; out[1] = extra; out[2] = y.a; out[3] = y.b;
                    return s + 1;
                }
                if (bs[h].low() < 0) { bs[h] = a; co[h] = y; break; }
                a = a ^ bs[h]; y = y ^ co[h];
            }
        }
    }
    return -1;
}

API int steer_subspace_192_mt(
    int H, int d, int x_start, int n_goals, const u64 *w_pack, const u64 *g_pack,
    const u64 *z0_pack, u64 seed, int budget, int n_threads, u64 *out
) {
    if (H > 192 || d >= 127 || d < 2 || x_start < 1 || x_start >= d) return -5;
    Vec192 z0{z0_pack[0], z0_pack[1], z0_pack[2]};
    Tagged192 B;
    std::vector<Vec192> w(d);
    for (int i = 0; i < d; i++) {
        w[i] = {w_pack[3 * i], w_pack[3 * i + 1], w_pack[3 * i + 2]};
        if (!B.push(w[i], {0, 0, 0})) return -2;
    }
    int a = 0;
    for (int i = 0; i < n_goals; i++) {
        Vec192 gv = {g_pack[3 * i], g_pack[3 * i + 1], g_pack[3 * i + 2]};
        if (B.push(gv, Vec192::single(H - 1 - a))) a++;
    }
    if (!a) return -3;
    int q_T = 0;
    for (int i = 0; i < H; i++) {
        bool in_z0 = (i < 64) ? ((z0.a >> i) & 1ULL) : (i < 128) ? ((z0.b >> (i - 64)) & 1ULL) : ((z0.c >> (i - 128)) & 1ULL);
        if (!in_z0 && B.push(Vec192::single(i), Vec192::single(q_T))) q_T++;
    }
    int q_all = q_T;
    for (int i = 0; i < H; i++) {
        bool in_z0 = (i < 64) ? ((z0.a >> i) & 1ULL) : (i < 128) ? ((z0.b >> (i - 64)) & 1ULL) : ((z0.c >> (i - 128)) & 1ULL);
        if (in_z0 && B.push(Vec192::single(i), Vec192::single(q_all))) q_all++;
    }
    if (q_all != H - d - a) return -4;

    std::vector<Vec192> p((size_t)d * d);
    for (int i = x_start; i < d; i++)
        for (int j = 1; j < d; j++)
            if (i != j) p[i * d + j] = B.image(w[i] & w[j]);

    if (n_threads <= 1 || budget <= 4096) {
        return cut_192_chunk(d, x_start, q_T, p.data(), seed, budget, out, nullptr, 0);
    }
    int n_chunks = std::max(n_threads, (budget + 131071) / 131072);
    if (n_chunks > 256) n_chunks = 256;
    int per_chunk = (budget + n_chunks - 1) / n_chunks;
    std::atomic<int> best_chunk(n_chunks + 1);
    std::vector<u64> res_out((size_t)n_chunks * 4, 0);
    std::vector<int> res_st(n_chunks, -1);

    auto worker = [&](int tid) {
        for (int c = tid; c < n_chunks; c += n_threads) {
            if (c >= best_chunk.load(std::memory_order_relaxed)) break;
            u64 cseed = seed ^ (0x9e3779b97f4a7c15ULL * (u64)(c + 1));
            int st = cut_192_chunk(d, x_start, q_T, p.data(), cseed, per_chunk, res_out.data() + (size_t)c * 4, &best_chunk, c);
            if (st > 0) {
                res_st[c] = st;
                int prev = best_chunk.load();
                while (c < prev && !best_chunk.compare_exchange_weak(prev, c)) {}
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    int win = best_chunk.load();
    if (win >= n_chunks || res_st[win] <= 0) return -1;
    memcpy(out, res_out.data() + (size_t)win * 4, 4 * sizeof(u64));
    return res_st[win];
}

API int steer_192_mt(
    int H, int d, int n_goals, const u64 *w_pack, const u64 *g_pack,
    u64 seed, int budget, int n_threads, u64 *out
) {
    u64 z0_zero[3] = {0ULL, 0ULL, 0ULL};
    return steer_subspace_192_mt(H, d, 1, n_goals, w_pack, g_pack, z0_zero, seed, budget, n_threads, out);
}

API int order_greedy_suf_192(
    int W, int n_anc, const u64 *anc_pack, const u64 *pairs_pack,
    int n_pref, int tries, u64 seed, int *out_order
) {
    if (W <= 0 || W > 256) return -1;
    std::vector<Vec192> base_piv(192);
    std::vector<u8> base_has(192, 0);
    int base_rk = 0;
    for (int i = 0; i < n_anc; i++) {
        Vec192 v = {anc_pack[3 * i], anc_pack[3 * i + 1], anc_pack[3 * i + 2]};
        for (int p; (p = v.lead()) >= 0; ) {
            if (!base_has[p]) { base_piv[p] = v; base_has[p] = 1; base_rk++; break; }
            v = v ^ base_piv[p];
        }
    }
    std::vector<Vec192> F(W), G(W);
    for (int i = 0; i < W; i++) {
        F[i] = {pairs_pack[6 * i], pairs_pack[6 * i + 1], pairs_pack[6 * i + 2]};
        G[i] = {pairs_pack[6 * i + 3], pairs_pack[6 * i + 4], pairs_pack[6 * i + 5]};
    }
    int n_suf = W - n_pref;
    if (n_suf < 0) n_suf = 0;
    u64 rng = seed ? seed : 0x123456789abcdefULL;
    int best_rk = 9999;
    std::vector<int> best_ord(W);
    std::vector<int> perm(W);
    for (int i = 0; i < W; i++) perm[i] = i;

    for (int tr = 0; tr < tries; tr++) {
        for (int i = W - 1; i > 0; i--) {
            int j = (int)(xorshift64(&rng) % (u64)(i + 1));
            std::swap(perm[i], perm[j]);
        }
        std::vector<Vec192> piv = base_piv;
        std::vector<u8> has = base_has;
        int rk = base_rk;
        for (int idx = n_pref; idx < W; idx++) {
            int pi = perm[idx];
            Vec192 vs[2] = {F[pi], G[pi]};
            for (int t = 0; t < 2; t++) {
                Vec192 v = vs[t];
                for (int p; (p = v.lead()) >= 0; ) {
                    if (!has[p]) { piv[p] = v; has[p] = 1; rk++; break; }
                    v = v ^ piv[p];
                }
            }
        }
        if (rk < best_rk) {
            best_rk = rk;
            best_ord = perm;
        }
    }
    for (int i = 0; i < W; i++) out_order[i] = best_ord[i];
    return best_rk;
}
