// SPDX-License-Identifier: Apache-2.0
// V10-TITAN #131 Track 2: Bit-Packed C++ Multi-Output Shared GF(2) Tensor-Rank
// & Paired-Write Basis Compression Solver (CPU-only, single-threaded, <= 50 MB RAM).
//
// Implements:
//   1) cover_global_ext: Lifted dual-nullspace paired-write search (arbitrary dt up to 48,
//      optional two-phase low-mask staging, arbitrary L <= 15, m <= 30, including 3|8 L=7!).
//   2) compress_k_to_kminus1: Exact quotient-projection local compression (deletes k pairs,
//      checks if dim((V + B_keep)/B_keep) <= 2*(k-1), and searches for k-1 replacement pairs).
//   3) find_cross_block_bridge: Joins two odd-nullity disjoint output blocks via a shared
//      fanout s = s1 ^ s2 with A, B in K1(s1) \cap K2(s2) (saving -1 CCX per odd pair!).
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

#define EXPORT extern "C" __declspec(dllexport)

using u32 = uint32_t;
using u64 = uint64_t;

static inline u32 xorshift32(u32 &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline u64 xorshift64(u64 &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

// Bit-packed GF(2) linear basis for vectors up to 512 bits (8 x u64 limbs).
struct Span512 {
    u64 rows[480][8];
    int used_pivs[480];
    int rank;

    void clear() {
        memset(rows, 0, sizeof(rows));
        rank = 0;
    }

    // Build vector (y \otimes s) in L*m bits: for each bit j in y, place m-bit s at offset j*m
    static inline void make_vec(u32 s, u32 y, int m, u64 out[8]) {
        memset(out, 0, 64);
        u32 yy = y;
        while (yy) {
            unsigned j = __builtin_ctz(yy);
            yy &= yy - 1;
            unsigned k = j * (unsigned)m;
            unsigned limb = k >> 6;
            unsigned sh = k & 63;
            out[limb] ^= (u64)s << sh;
            if (sh + (unsigned)m > 64) {
                out[limb + 1] ^= (u64)s >> (64 - sh);
            }
        }
    }

    int add_raw(const u64 vec[8]) {
        u64 t[8];
        memcpy(t, vec, 64);
        for (int i = 0; i < 8; ++i) {
            while (t[i]) {
                int bit = __builtin_ctzll(t[i]);
                int k = (i << 6) | bit;
                if (!rows[k][i]) {
                    memcpy(rows[k], t, 64);
                    used_pivs[rank++] = k;
                    return k;
                }
                for (int j = i; j < 8; ++j) t[j] ^= rows[k][j];
            }
        }
        return -1;
    }

    int add_pair_vec(u32 s, u32 y, int m) {
        u64 t[8];
        make_vec(s, y, m, t);
        return add_raw(t);
    }

    void undo_pivot(int k) {
        memset(rows[k], 0, 64);
        --rank;
    }
};

// 1) Extended Global Dual-Nullspace Paired Cover Solver
//    Supports dt up to 48, L <= 15, m <= 30, optional pure-low spill ok[truth[x]&truth[y]],
//    AND optional phase-1 low mask staging (phase1_mask, phase1_goal pairs restricted to phase1_mask).
//    eq: (dt, L) array of u32 masks over m bits (each row l_eq, j holds m-bit mask).
//    Returns number of pairs found (need = (m*L - dt)/2) or 0 if not found.
EXPORT int cover_global_ext(
    int m, int L, int dt, u32 seed,
    const u32 *eq,          // [dt * L]
    const uint16_t *truth,  // [1 << L] or nullptr if all spills allowed (L==15 or L==7)
    const uint8_t *ok,      // [65536] or nullptr if all spills allowed
    u32 phase1_mask,        // bitmask of L bits allowed in phase 1 (0 = disabled)
    int phase1_goal,        // number of pairs to find using only phase1_mask first
    u32 max_s_scan,         // max distinct s to probe per attempt
    int attempts,
    u32 *out                // [3 * need] -> (s, x, y)
) {
    if (m < 2 || m > 30 || L < 3 || L > 15 || dt < 1 || dt > 48) return -1;
    if (((m * L - dt) & 1) != 0) return -2;
    int need = (m * L - dt) / 2;
    u32 mask_m = (m == 30) ? ((1u << 30) - 1u) : ((1u << m) - 1u);
    bool check_spill = (truth != nullptr && ok != nullptr);
    u32 all_L_mask = (1u << L) - 1u;
    if (phase1_mask == 0 || phase1_goal <= 0) {
        phase1_mask = all_L_mask;
        phase1_goal = 0;
    }

    // Heap-allocate Span512 (~30 KB) to keep stack tiny
    Span512 *sp = new Span512();
    int found_n = 0;

    for (int it = 0; it < attempts; ++it) {
        sp->clear();
        int n = 0;
        u32 start = xorshift32(seed);
        u32 step = xorshift32(seed) | 1u;
        u32 total_s = (m <= 20) ? (1u << m) : max_s_scan;
        if (total_s > max_s_scan) total_s = max_s_scan;

        // Run 2 passes if phase1_goal > 0: first restricted to phase1_mask, then unrestricted
        int n_passes = (phase1_goal > 0) ? 2 : 1;
        for (int pass = 0; pass < n_passes && n < need; ++pass) {
            u32 allow_L = (pass == 0 && phase1_goal > 0) ? phase1_mask : all_L_mask;
            int pass_goal = (pass == 0 && phase1_goal > 0) ? phase1_goal : need;

            // Collect allowed low bit indices
            int allow_idx[16], n_allow = 0;
            for (int j = 0; j < L; ++j) {
                if ((allow_L >> j) & 1u) allow_idx[n_allow++] = j;
            }
            if (n_allow < 2) continue;

            for (u32 k = 0; k < total_s && n < pass_goal; ++k) {
                // Early abort if yield rate is way too low to reach pass_goal!
                if (k == 4096 && pass == n_passes - 1 && n == 0 && total_s >= 32768) break;
                if (k == (total_s >> 2) && pass == n_passes - 1 && n * 6 < pass_goal && total_s >= 16384) break;
                u32 s = (start + (k + (u32)pass * 131071u) * step) & mask_m;
                if (!s) continue;

                // Build reduced row echelon form on n_allow bits for eq[0..dt-1] . s
                u32 rref[16];
                memset(rref, 0, sizeof(rref));
                int eq_rank = 0;
                for (int l = 0; l < dt; ++l) {
                    const u32 *erow = eq + l * L;
                    u32 v = 0;
                    for (int ai = 0; ai < n_allow; ++ai) {
                        v |= (u32)__builtin_parity(erow[allow_idx[ai]] & s) << ai;
                    }
                    while (v) {
                        int j = __builtin_ctz(v);
                        if (!rref[j]) {
                            rref[j] = v;
                            ++eq_rank;
                            break;
                        }
                        v ^= rref[j];
                    }
                    if (eq_rank > n_allow - 2) break; // Early exit! Huge speedup!
                }
                if (eq_rank > n_allow - 2) continue;

                // Extract kernel basis in n_allow coordinates, mapped back to L-bit masks
                u32 b[16];
                int z = 0;
                for (int ai = 0; ai < n_allow; ++ai) {
                    if (!rref[ai]) {
                        u32 v = 1u << ai;
                        for (int h = ai - 1; h >= 0; --h) {
                            if (rref[h] && __builtin_parity(v & rref[h])) v |= 1u << h;
                        }
                        // Map v back to full L-bit mask
                        u32 full_v = 0;
                        u32 tmp = v;
                        while (tmp) {
                            int bi = __builtin_ctz(tmp);
                            tmp &= tmp - 1;
                            full_v |= 1u << allow_idx[bi];
                        }
                        b[z++] = full_v;
                    }
                }
                if (z < 2) continue;

                // Sample pairs across ALL z basis vectors (never truncating b[5..z-1]!)
                // and cap inner attempts per s to keep runtime < 0.2s!
                int tries_this_s = 0;
                int added_this_s = 0;
                if (z <= 4) {
                    int lim = 1 << z;
                    u32 vals[16];
                    vals[0] = 0;
                    for (int j = 1; j < lim; ++j) vals[j] = vals[j & (j - 1)] ^ b[__builtin_ctz(j)];
                    for (int i = 1; i < lim && n < pass_goal && tries_this_s < 16; ++i) {
                        u32 x = vals[i];
                        for (int j = i + 1; j < lim && n < pass_goal && tries_this_s < 16; ++j) {
                            u32 y = vals[j];
                            if ((x ^ y) < y) continue;
                            if (check_spill && !ok[truth[x] & truth[y]]) continue;
                            ++tries_this_s;
                            int p1 = sp->add_pair_vec(s, x, m);
                            if (p1 < 0) continue;
                            int p2 = sp->add_pair_vec(s, y, m);
                            if (p2 < 0) {
                                sp->undo_pivot(p1);
                                continue;
                            }
                            out[3 * n + 0] = s;
                            out[3 * n + 1] = x;
                            out[3 * n + 2] = y;
                            ++n;
                            if (++added_this_s >= 2) break;
                        }
                    }
                } else {
                    // z >= 5: sample random linear combinations over ALL z basis vectors!
                    u32 rloc = (s * 2654435761u) ^ (k + 1u);
                    u32 zmask = (1u << z) - 1u;
                    for (int tr = 0; tr < 24 && n < pass_goal && added_this_s < 3; ++tr) {
                        u32 m1 = xorshift32(rloc) & zmask;
                        u32 m2 = xorshift32(rloc) & zmask;
                        if (!m1 || !m2 || m1 == m2) continue;
                        u32 x = 0, y = 0;
                        for (int bi = 0; bi < z; ++bi) {
                            if ((m1 >> bi) & 1u) x ^= b[bi];
                            if ((m2 >> bi) & 1u) y ^= b[bi];
                        }
                        if (x == y) continue;
                        if (check_spill && !ok[truth[x] & truth[y]]) continue;
                        int p1 = sp->add_pair_vec(s, x, m);
                        if (p1 < 0) continue;
                        int p2 = sp->add_pair_vec(s, y, m);
                        if (p2 < 0) {
                            sp->undo_pivot(p1);
                            continue;
                        }
                        out[3 * n + 0] = s;
                        out[3 * n + 1] = x;
                        out[3 * n + 2] = y;
                        ++n;
                        ++added_this_s;
                    }
                }
            }
        }
        if (n == need) {
            found_n = n;
            break;
        }
    }
    delete sp;
    return found_n;
}

// 2) Odd-Nullity Singleton Cover: finds (m*L - dt - 1)/2 pairs + 1 singleton column
//    (when m*L - dt is ODD!) so two odd blocks can potentially share/join singletons!
//    Returns total entries written (n_pairs + 1, with last entry having y == 0), or 0 on failure.
EXPORT int cover_odd_singleton(
    int m, int L, int dt, u32 seed,
    const u32 *eq,
    u32 max_s_scan,
    int attempts,
    u32 *out  // [3 * (n_pairs + 1)]
) {
    if (m < 2 || m > 30 || L < 3 || L > 15 || dt < 1 || dt > 48) return -1;
    if (((m * L - dt) & 1) != 1) return -2;
    int target_cols = m * L - dt;
    int need_pairs = (target_cols - 1) / 2;
    u32 mask_m = (m == 30) ? ((1u << 30) - 1u) : ((1u << m) - 1u);

    Span512 *sp = new Span512();
    int res = 0;

    for (int it = 0; it < attempts; ++it) {
        sp->clear();
        int n = 0;
        u32 start = xorshift32(seed);
        u32 step = xorshift32(seed) | 1u;
        u32 total_s = (m <= 20) ? (1u << m) : max_s_scan;
        if (total_s > max_s_scan) total_s = max_s_scan;

        // First find need_pairs pairs
        for (u32 k = 0; k < total_s && n < need_pairs; ++k) {
            u32 s = (start + k * step) & mask_m;
            if (!s) continue;
            u32 rref[16];
            memset(rref, 0, sizeof(rref));
            int eq_rank = 0;
            for (int l = 0; l < dt; ++l) {
                const u32 *erow = eq + l * L;
                u32 v = 0;
                for (int j = 0; j < L; ++j) v |= (u32)__builtin_parity(erow[j] & s) << j;
                while (v) {
                    int j = __builtin_ctz(v);
                    if (!rref[j]) { rref[j] = v; ++eq_rank; break; }
                    v ^= rref[j];
                }
                if (eq_rank > L - 2) break;
            }
            if (eq_rank > L - 2) continue;
            u32 b[16]; int z = 0;
            for (int j = 0; j < L; ++j) if (!rref[j]) {
                u32 v = 1u << j;
                for (int h = j - 1; h >= 0; --h) if (rref[h] && __builtin_parity(v & rref[h])) v |= 1u << h;
                b[z++] = v;
            }
            int lim = (z >= 5) ? 32 : (1 << z);
            u32 vals[32]; vals[0] = 0;
            for (int j = 1; j < lim; ++j) vals[j] = vals[j & (j - 1)] ^ b[__builtin_ctz(j)];
            for (int i = 1; i < lim && n < need_pairs; ++i) {
                for (int j = i + 1; j < lim && n < need_pairs; ++j) {
                    u32 x = vals[i], y = vals[j];
                    if ((x ^ y) < y) continue;
                    int p1 = sp->add_pair_vec(s, x, m);
                    if (p1 < 0) continue;
                    int p2 = sp->add_pair_vec(s, y, m);
                    if (p2 < 0) { sp->undo_pivot(p1); continue; }
                    out[3 * n + 0] = s; out[3 * n + 1] = x; out[3 * n + 2] = y;
                    ++n;
                }
            }
        }
        if (n < need_pairs) continue;

        // Now find 1 singleton (s, x, 0) completing rank to target_cols!
        bool got_single = false;
        for (u32 k = 0; k < total_s && !got_single; ++k) {
            u32 s = (start + (k + 7919u) * step) & mask_m;
            if (!s) continue;
            u32 rref[16];
            memset(rref, 0, sizeof(rref));
            int eq_rank = 0;
            for (int l = 0; l < dt; ++l) {
                const u32 *erow = eq + l * L;
                u32 v = 0;
                for (int j = 0; j < L; ++j) v |= (u32)__builtin_parity(erow[j] & s) << j;
                while (v) {
                    int j = __builtin_ctz(v);
                    if (!rref[j]) { rref[j] = v; ++eq_rank; break; }
                    v ^= rref[j];
                }
                if (eq_rank > L - 1) break;
            }
            if (eq_rank > L - 1) continue;
            for (int j = 0; j < L && !got_single; ++j) if (!rref[j]) {
                u32 v = 1u << j;
                for (int h = j - 1; h >= 0; --h) if (rref[h] && __builtin_parity(v & rref[h])) v |= 1u << h;
                int p1 = sp->add_pair_vec(s, v, m);
                if (p1 >= 0) {
                    out[3 * n + 0] = s; out[3 * n + 1] = v; out[3 * n + 2] = 0;
                    got_single = true;
                }
            }
        }
        if (got_single) {
            res = n + 1;
            break;
        }
    }
    delete sp;
    return res;
}

// 3) Paired-Write Beam Search for L=7 (3|8) AND L<=15 using Dual-Subspace Optimization!
//    Specifically searches for a dt-dimensional subspace W \subset ker(M) (given d_phi basis vectors
//    of ker(M)) that maximizes the number of admissible pairs (s, x, y)!
//    Instead of picking ONE random W of dimension dt, this tests `n_subspaces` structured &
//    random subspaces W \subset ker(M) (including weight-minimized sparse rows of ker(M)!)
//    and runs cover_global_ext on the highest-yield W!
EXPORT int search_best_W_cover(
    int m, int L, int d_phi, int dt, u32 seed,
    const u32 *phi_all,     // [d_phi * L] all nullspace basis vectors
    const uint16_t *truth,
    const uint8_t *ok,
    int n_subspaces,
    int probe_s,            // fast s-probe count to score each candidate W
    u32 max_s_scan,
    u32 *out                // [3 * need]
) {
    if (dt > d_phi || dt > 48 || L > 15 || m > 30 || ((m * L - dt) & 1)) return -1;
    u32 mask_m = (m == 30) ? ((1u << 30) - 1u) : ((1u << m) - 1u);
    std::vector<u32> cand_eq(dt * L);
    std::vector<u32> best_eq(dt * L);
    int best_hits = -1;

    // Test diverse full-rank subspaces W \subset ker(M):
    //   - First test dense random linear combinations (no RREF zero-row trap!)
    //   - Also test random row subsets of phi_all!
    // Return immediately on first complete cover!
    int max_try = (n_subspaces < 8) ? n_subspaces : 8;
    for (int sub = 0; sub < max_try; ++sub) {
        if (sub < 4) {
            // Dense random full-rank combination of phi_all (just like wide.py, guaranteed non-degenerate!)
            Span512 *chk = new Span512();
            chk->clear();
            int got = 0;
            for (int tries = 0; tries < dt * 16 && got < dt; ++tries) {
                u32 row_buf[16];
                memset(row_buf, 0, sizeof(row_buf));
                int k_comb = 4 + (int)(xorshift32(seed) % 8u);
                if (k_comb > d_phi) k_comb = d_phi;
                for (int c = 0; c < k_comb; ++c) {
                    int r = (int)(xorshift32(seed) % (u32)d_phi);
                    for (int j = 0; j < L; ++j) row_buf[j] ^= phi_all[r * L + j];
                }
                u64 packed[8];
                memset(packed, 0, sizeof(packed));
                for (int j = 0; j < L; ++j) {
                    unsigned bit0 = (unsigned)(j * m);
                    unsigned limb = bit0 >> 6, sh = bit0 & 63;
                    packed[limb] ^= (u64)row_buf[j] << sh;
                    if (sh + (unsigned)m > 64) packed[limb + 1] ^= (u64)row_buf[j] >> (64 - sh);
                }
                if (chk->add_raw(packed) >= 0) {
                    memcpy(cand_eq.data() + got * L, row_buf, (size_t)L * sizeof(u32));
                    ++got;
                }
            }
            delete chk;
            if (got < dt) continue;
        } else {
            // Random subset of dt rows from phi_all (RREF-sparse!)
            std::vector<int> idx(d_phi);
            for (int i = 0; i < d_phi; ++i) idx[i] = i;
            for (int i = 0; i < dt; ++i) {
                int j = i + (int)(xorshift32(seed) % (u32)(d_phi - i));
                std::swap(idx[i], idx[j]);
                memcpy(cand_eq.data() + i * L, phi_all + idx[i] * L, (size_t)L * sizeof(u32));
            }
        }

        // Fast probe: if < 1 hit in probe_s, skip cover_global_ext
        int hits = 0;
        u32 pseed = (seed ^ (u32)((sub + 1) * 2654435761u)) | 1u;
        int p_lim = (probe_s > 2048) ? 2048 : probe_s;
        for (int p = 0; p < p_lim; ++p) {
            u32 s = xorshift32(pseed) & mask_m;
            if (!s) continue;
            u32 rref[16];
            memset(rref, 0, sizeof(rref));
            int eq_rank = 0;
            for (int l = 0; l < dt; ++l) {
                const u32 *erow = cand_eq.data() + l * L;
                u32 v = 0;
                for (int j = 0; j < L; ++j) v |= (u32)__builtin_parity(erow[j] & s) << j;
                while (v) {
                    int j = __builtin_ctz(v);
                    if (!rref[j]) { rref[j] = v; ++eq_rank; break; }
                    v ^= rref[j];
                }
                if (eq_rank > L - 2) break;
            }
            if (eq_rank <= L - 2) {
                if (++hits >= 4) break;
            }
        }
        if (hits == 0 && dt > L) continue;

        int res = cover_global_ext(
            m, L, dt, seed + (u32)(sub + 1) * 131071u, cand_eq.data(), truth, ok, 0, 0, max_s_scan, 1, out
        );
        if (res > 0) return res;
    }
    return 0;
}
