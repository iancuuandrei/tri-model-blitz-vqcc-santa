// SPDX-License-Identifier: Apache-2.0
/* Clean-room Apache-2.0 Hybrid 3+8 + 4+7 Reachable-State Involution Engine (#77)
 * for FeMoCo76o113e (11, 127, 37), A = 1,473, brot = 7, J = 5, Q = 405, width <= 128.
 *
 * Exports:
 *   [3+8 Leader Engine (#61 lineage)]
 *     1. solve_pairs_beam_l7_gen     : Generalized L=7 FWHT Beam Search (m <= 64, d_phi <= 96).
 *     2. steer_subspace_192_mt       : Chunk-parallel AVX-512 blocked-8x8 1-CCX subspace steering (H <= 192).
 *     3. steer_192_mt                : Unconstrained wrapper for steer_subspace_192_mt.
 *     4. order_greedy_suf_192        : Fast deterministic randomized greedy-suffix pair ordering (H <= 192).
 *
 *   [4+7 Follower Engine (#6 lineage generalized to H <= 128 & exact ker(P_k) subspaces)]
 *     5. solve_paired_block_full     : Staged FWHT dual-subspace solver for L <= 15, b <= 10, n_rows <= 128,
 *                                      with exact H_c hyperplane defect parity check.
 *     6. find_witnesses_gray_subspace: Exact Gray-code quadratic witness finder over k_mix <= 30 bits
 *                                      matching D_h(x) = L_h x ^ Q(x) == target[h] (mod T_h), where T_h
 *                                      is an arbitrary GF(2) dead-toggle subspace (e.g. ker(P_k) on dead words)!
 *     7. find_free_R_basis           : Fast Gray-code Free-R basis solver for dual-slice mixed-high peeling
 *                                      enforcing both W_0^perp and exact H_c hyperplane!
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
using u128 = unsigned __int128;

static inline u64 xorshift64(u64 *st) {
    u64 x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static inline int ctz128(u128 a) {
    u64 lo = (u64)a;
    if (lo) return __builtin_ctzll(lo);
    return 64 + __builtin_ctzll((u64)(a >> 64));
}

static inline int parity128(u128 a) {
    return __builtin_parityll((u64)a) ^ __builtin_parityll((u64)(a >> 64));
}

static inline u128 load128(const u64 *p) {
    return ((u128)p[1] << 64) | (u128)p[0];
}

static inline void store128(u64 *p, u128 v) {
    p[0] = (u64)v;
    p[1] = (u64)(v >> 64);
}

/* =========================================================================
 * PART 1: 3+8 Leader Engine — u512 GF(2) + Generalized L=7 FWHT Beam Search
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
    u128_mask basis[32];
    u64 hash;
    std::vector<Pair64> pool;
};

static u64 canonicalize_basis_u128(u128_mask *b, int d) {
    u128_mask piv[128]{};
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

static void expand_qL(const u64 *q, int L, u64 *qy) {
    qy[0] = 0;
    int lim = 1 << L;
    for (int y = 1; y < lim; y++) {
        int l = __builtin_ctz((u32)y);
        qy[y] = qy[y ^ (1 << l)] ^ q[l];
    }
}

static bool extract_cover_genL(
    const std::vector<Pair64> &pool, int m, int L, int target_rank, int need_pairs, u64 *rng,
    u64 *out_s, u32 *out_y, u32 *out_z, int *out_npairs
) {
    int psz = (int)pool.size();
    if (psz < need_pairs) return false;
    Mat512 cov, backup;
    cov.clear();
    for (int i = 0; i < psz && cov.rank < target_rank; i++) {
        cov.push(make_tensor_gen(pool[i].s, pool[i].y, m, L));
        cov.push(make_tensor_gen(pool[i].s, pool[i].z, m, L));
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
            u512 v1 = make_tensor_gen(pr.s, pr.y, m, L);
            u512 v2 = make_tensor_gen(pr.s, pr.z, m, L);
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

static bool solve_beam_l8_gen_single(
    int m, int d_phi, int d_target, int beam_w,
    const u64 *phi_8, u64 rst_seed,
    const std::vector<u16> &pl_y, const std::vector<u16> &pl_z,
    int need_pairs, int target_rank,
    u64 *out_s, u32 *out_y, u32 *out_z, u64 *out_q_lo, u64 *out_q_hi,
    std::atomic<int> *best_rst, int my_idx
) {
    u64 rng = rst_seed ? rst_seed : 0x517cc1b727220a95ULL;
    int n_planes = (int)pl_y.size();
    int d_init = d_target; // #81 fast random duals, no beam expansion
    if (d_init < 1) d_init = 1;
    if (d_init > d_target) d_init = d_target;

    std::vector<u64> phi_y((size_t)d_phi * 256);
    for (int i = 0; i < d_phi; i++) expand_qL(phi_8 + (size_t)i * 8, 8, phi_y.data() + (size_t)i * 256);

    std::vector<u64> pl_piv((size_t)n_planes * 64, 0);
    std::vector<int> pl_rk(n_planes, 0);
    u128_mask init_basis[32]{};
    u128_mask q_piv[128]{};
    u64 cand_qy[256];

    auto eval_mask_qy = [&](const u128_mask &cm, u64 *dst) {
        memset(dst, 0, 256 * sizeof(u64));
        for (int i = 0; i < d_phi; i++) {
            if (cm.bit(i)) {
                const u64 *src = phi_y.data() + (size_t)i * 256;
                for (int y = 0; y < 256; y++) dst[y] ^= src[y];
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
                u64 hmask = (d_phi == 128) ? ~0ULL : ((1ULL << (d_phi - 64)) - 1ULL);
                cm.hi = xorshift64(&rng) & hmask;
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
        int n_cand = 1;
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

    BeamStateGen st0;
    st0.d = d_init;
    memcpy(st0.basis, init_basis, d_init * sizeof(u128_mask));
    st0.hash = canonicalize_basis_u128(st0.basis, d_init);
    st0.pool.reserve(524288);
    u64 init_qy[32][256];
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
        int lim = std::min(k_ns, 9);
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
        if (extract_cover_genL(st0.pool, m, 8, target_rank, need_pairs, &rng, out_s, out_y, out_z, &np)) {
            for (int i = 0; i < d_target; i++) { out_q_lo[i] = st0.basis[i].lo; out_q_hi[i] = st0.basis[i].hi; }
            return true;
        }
        return false;
    }

    std::vector<BeamStateGen> beam;
    beam.push_back(std::move(st0));
    std::vector<int32_t> hist(1 << 18);
    u64 Bqy[18][256];
    u128_mask B_masks[18];

    struct CandChild8 {
        int score;
        int parent_idx;
        u128_mask new_mask;
        u64 hash;
        u128_mask new_basis[32];
    };

    for (int step_d = d_init; step_d < d_target; step_d++) {
        if (best_rst && my_idx >= best_rst->load(std::memory_order_relaxed)) return false;
        int rem_dim = d_phi - step_d;
        int K_cap = (beam.size() <= 8) ? 18 : ((step_d >= d_target - 3) ? 17 : 15);
        int K = std::min(rem_dim, K_cap);
        if (K <= 0) return false;
        int keep_per_parent = (step_d == d_init) ? beam_w : ((step_d + 1 == d_target) ? 16 : 20);

        std::vector<CandChild8> cands;
        cands.reserve((size_t)beam.size() * keep_per_parent);
        std::unordered_set<u64> seen_h;
        seen_h.reserve((size_t)beam.size() * keep_per_parent * 2);

        for (int bi = 0; bi < (int)beam.size(); bi++) {
            const BeamStateGen &st = beam[bi];
            int psz = (int)st.pool.size();
            if (psz < need_pairs) continue;

            u128_mask comp_piv[128]{};
            for (int i = 0; i < step_d; i++) insert_mask(comp_piv, st.basis[i]);
            int got = 0;
            for (int tr = 0; tr < 2000 && got < K; tr++) {
                u128_mask cm = rand_indep_mask(comp_piv);
                if (!cm.zero() && insert_mask(comp_piv, cm)) {
                    B_masks[got] = cm;
                    eval_mask_qy(cm, Bqy[got]);
                    got++;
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
            int min_h = 4 * need_pairs - psz;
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
                CandChild8 ch;
                ch.score = surv; ch.parent_idx = bi; ch.new_mask = nm;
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
                             [](const CandChild8 &a, const CandChild8 &b){ return a.score > b.score; });
            cands.resize(take);
        }
        std::sort(cands.begin(), cands.end(),
                  [](const CandChild8 &a, const CandChild8 &b){ return a.score > b.score; });

        std::vector<BeamStateGen> next_beam;
        next_beam.reserve(take);
        for (int ci = 0; ci < take; ci++) {
            const CandChild8 &ch = cands[ci];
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
                if (extract_cover_genL(npool, m, 8, target_rank, need_pairs, &rng, out_s, out_y, out_z, &np)) {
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

API int solve_pairs_beam_l8_gen(
    int m, int d_phi, int d_target, int beam_w,
    const u64 *phi_8, u64 seed, int n_restarts, int n_threads,
    u64 *out_s, u32 *out_y, u32 *out_z, u64 *out_q_lo, u64 *out_q_hi, int *out_npairs
) {
    if (m < 8 || m > 64 || d_phi <= 0 || d_phi > 128 || d_target < 0 || d_target > d_phi) return 0;
    if ((8 * m - d_target) & 1) return 0;
    int target_rank = 8 * m - d_target;
    int need_pairs = target_rank / 2;
    if (beam_w < 8) beam_w = 8;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_restarts) n_threads = n_restarts;

    std::vector<u16> pl_y, pl_z;
    pl_y.reserve(10795); pl_z.reserve(10795);
    for (u16 y = 1; y < 256; y++)
        for (u16 z = y + 1; z < 256; z++)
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
            bool ok = solve_beam_l8_gen_single(
                m, d_phi, d_target, beam_w, phi_8, rseed, pl_y, pl_z, need_pairs, target_rank,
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
    if(n_threads==1)worker(0); else for (int t = 0; t < n_threads; t++) ths.emplace_back(worker, t);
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
    int d_init = d_target; // #81 fast random duals, no beam expansion
    if (d_init < 1) d_init = 1;
    if (d_init > d_target) d_init = d_target;

    std::vector<u64> phi_y((size_t)d_phi * 128);
    for (int i = 0; i < d_phi; i++) expand_q7(phi_7 + (size_t)i * 7, phi_y.data() + (size_t)i * 128);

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
        int n_cand = 1;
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
        int K_cap = (beam.size() <= 8) ? 18 : ((step_d >= d_target - 3) ? 17 : 15);
        int K = std::min(rem_dim, K_cap);
        if (K <= 0) return false;
        int keep_per_parent = (step_d == d_init) ? beam_w : ((step_d + 1 == d_target) ? 16 : 20);

        std::vector<CandChild> cands;
        cands.reserve((size_t)beam.size() * keep_per_parent);
        std::unordered_set<u64> seen_h;
        seen_h.reserve((size_t)beam.size() * keep_per_parent * 2);

        for (int bi = 0; bi < (int)beam.size(); bi++) {
            const BeamStateGen &st = beam[bi];
            int psz = (int)st.pool.size();
            if (psz < need_pairs) continue;

            u128_mask comp_piv[96]{};
            for (int i = 0; i < step_d; i++) insert_mask(comp_piv, st.basis[i]);
            int got = 0;
            if (rem_dim <= K) {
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
    if(n_threads==1)worker(0); else for (int t = 0; t < n_threads; t++) ths.emplace_back(worker, t);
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


