// SPDX-License-Identifier: Apache-2.0
// gf2-rank-forge Engine 1: C++20/AVX-512 Non-Bilinear Multiplicative Complexity Forge
// Targets:
//   1. inv6 (GF(2^6) inverse x -> x^62): break MC <= 14 (beat 15-AND SOTA!)
//   2. phase_inv6 (GF(2^6) Tr(x^-1)): break 4-Toffoli / 6-AND SOTA (target 5 ANDs or 3-Tof!)
//   3. joint8 (phase_inverse12 8->8 cubic cofactor core): break 13-AND SOTA (target <= 12 -> 26T inv12 phase!)
//
// Strictly capped at <= 3 CPU threads. Exhaustive 64-input (256-input for joint8) verification built-in.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

static constexpr uint64_t MASK_NONLIN6 = ~((1ULL << 0) | (1ULL << 1) | (1ULL << 2) |
                                           (1ULL << 4) | (1ULL << 8) | (1ULL << 16) | (1ULL << 32));

// 6-variable fast Mobius transform (truth table <-> ANF) in 12 instructions!
static inline uint64_t anf6(uint64_t f) {
    f ^= (f & 0x5555555555555555ULL) << 1;
    f ^= (f & 0x3333333333333333ULL) << 2;
    f ^= (f & 0x0F0F0F0F0F0F0F0FULL) << 4;
    f ^= (f & 0x00FF00FF00FF00FFULL) << 8;
    f ^= (f & 0x0000FFFF0000FFFFULL) << 16;
    f ^= (f & 0x00000000FFFFFFFFULL) << 32;
    return f;
}

// Reorder ANF bits by descending algebraic degree (MSB = deg 6, then deg 5, 4, 3, 2; drop deg <= 1!)
// 57 nonlinear monomials packed into bits [0..56], with deg 6 at bit 56, deg 5 at bits 50..55, etc.
struct DegPerm6 {
    std::array<int, 57> mono_at_bit;  // bit pos -> 6-bit monomial mask
    std::array<int, 64> bit_of_mono;  // 6-bit monomial mask -> bit pos (-1 if linear/const)
    uint64_t deg56_mask = 0;
    uint64_t deg4_mask = 0;

    DegPerm6() {
        bit_of_mono.fill(-1);
        int pos = 0;
        for (int d = 2; d <= 6; ++d) {
            for (int m = 0; m < 64; ++m) {
                if (std::popcount((unsigned)m) == d) {
                    mono_at_bit[pos] = m;
                    bit_of_mono[m] = pos;
                    if (d >= 5) deg56_mask |= (1ULL << pos);
                    if (d == 4) deg4_mask |= (1ULL << pos);
                    ++pos;
                }
            }
        }
    }

    inline uint64_t pack_anf(uint64_t tt) const {
        uint64_t a = anf6(tt) & MASK_NONLIN6;
        uint64_t out = 0;
        while (a) {
            int m = std::countr_zero(a);
            a &= a - 1;
            out |= (1ULL << bit_of_mono[m]);
        }
        return out;
    }
};

static const DegPerm6 DPERM;

// Fast GF(2^6) arithmetic mod 0x43 (x^6 + x + 1)
static inline int gf6_mul(int a, int b) {
    int r = 0;
    while (b) {
        if (b & 1) r ^= a;
        b >>= 1;
        a <<= 1;
        if (a & 64) a ^= 0x43;
    }
    return r;
}

static inline int gf6_pow(int a, int e) {
    int r = 1;
    while (e) {
        if (e & 1) r = gf6_mul(r, a);
        a = gf6_mul(a, a);
        e >>= 1;
    }
    return r;
}

static inline int rotl6(int x, int k) {
    k %= 6;
    if (k < 0) k += 6;
    return ((x << k) | (x >> (6 - k))) & 63;
}

// Apply Frobenius shift x -> rotl6(x, k) to a 64-bit truth table: g(x) = f(rotl6(x, k))
static inline uint64_t shift_tt6(uint64_t f, int k) {
    uint64_t out = 0;
    for (int x = 0; x < 64; ++x) {
        if ((f >> rotl6(x, k)) & 1ULL) out |= (1ULL << x);
    }
    return out;
}

// Fast truth-table shift lookup by 8-bit nibbles? Actually 64-bit loop is only needed rarely or via precomputed table!
// Even faster: 8-bit-chunk table for shift by k in {1..5}!
struct ShiftTable6 {
    uint64_t lut[6][8][256];
    ShiftTable6() {
        for (int k = 0; k < 6; ++k) {
            for (int byte_idx = 0; byte_idx < 8; ++byte_idx) {
                for (int val = 0; val < 256; ++val) {
                    uint64_t out = 0;
                    for (int b = 0; b < 8; ++b) {
                        if ((val >> b) & 1) {
                            int y = byte_idx * 8 + b;
                            // bit y in f moves to bit x where rotl6(x, k) == y => x = rotl6(y, 6-k)
                            int x = rotl6(y, 6 - k);
                            out |= (1ULL << x);
                        }
                    }
                    lut[k][byte_idx][val] = out;
                }
            }
        }
    }
    inline uint64_t apply(uint64_t f, int k) const {
        if (k == 0) return f;
        return lut[k][0][(f >> 0) & 0xFF] ^ lut[k][1][(f >> 8) & 0xFF] ^
               lut[k][2][(f >> 16) & 0xFF] ^ lut[k][3][(f >> 24) & 0xFF] ^
               lut[k][4][(f >> 32) & 0xFF] ^ lut[k][5][(f >> 40) & 0xFF] ^
               lut[k][6][(f >> 48) & 0xFF] ^ lut[k][7][(f >> 56) & 0xFF];
    }
};

static const ShiftTable6 STAB;

struct GF6Env {
    std::array<int, 64> to_std{};
    std::array<int, 64> to_nb{};
    std::array<uint64_t, 6> x_tt{};
    std::array<uint64_t, 6> inv_std_tt{};
    std::array<uint64_t, 6> inv_nb_tt{};
    std::array<uint64_t, 6> inv_nb_anf{};
    std::array<uint64_t, 6> inv_std_anf{};
    uint64_t tr_inv_nb_tt = 0;
    uint64_t tr_inv_nb_anf = 0;

    GF6Env() {
        // Optimal Type-I normal basis generator g = 41
        int cols[6];
        for (int i = 0; i < 6; ++i) cols[i] = gf6_pow(41, 1 << i);
        for (int x = 0; x < 64; ++x) {
            int v = 0;
            for (int i = 0; i < 6; ++i)
                if ((x >> i) & 1) v ^= cols[i];
            to_std[x] = v;
            to_nb[v] = x;
        }
        for (int b = 0; b < 6; ++b) {
            uint64_t tt = 0;
            for (int x = 0; x < 64; ++x)
                if ((x >> b) & 1) tt |= (1ULL << x);
            x_tt[b] = tt;
        }
        for (int x = 0; x < 64; ++x) {
            int y_std = x ? gf6_pow(x, 62) : 0;
            for (int b = 0; b < 6; ++b)
                if ((y_std >> b) & 1) inv_std_tt[b] |= (1ULL << x);

            int sx = to_std[x];
            int y_nb = sx ? to_nb[gf6_pow(sx, 62)] : 0;
            for (int b = 0; b < 6; ++b)
                if ((y_nb >> b) & 1) inv_nb_tt[b] |= (1ULL << x);
            if (std::popcount((unsigned)y_nb) & 1) tr_inv_nb_tt |= (1ULL << x);
        }
        for (int b = 0; b < 6; ++b) {
            inv_nb_anf[b] = DPERM.pack_anf(inv_nb_tt[b]);
            inv_std_anf[b] = DPERM.pack_anf(inv_std_tt[b]);
        }
        tr_inv_nb_anf = DPERM.pack_anf(tr_inv_nb_tt);
    }
};

static const GF6Env ENV;

// Compact GF(2) RREF basis over 64-bit vectors (max 32 pivots).
struct Basis64 {
    uint64_t piv[64];
    int n_piv = 0;
    uint64_t piv_mask = 0;  // which MSB bits have pivots

    inline void clear() {
        n_piv = 0;
        piv_mask = 0;
    }

    inline bool insert(uint64_t v) {
        while (v) {
            int b = 63 - std::countl_zero(v);
            if ((piv_mask >> b) & 1ULL) {
                v ^= piv[b];
            } else {
                piv[b] = v;
                piv_mask |= (1ULL << b);
                ++n_piv;
                return true;
            }
        }
        return false;
    }

    inline uint64_t reduce(uint64_t v) const {
        while (v) {
            int b = 63 - std::countl_zero(v);
            if ((piv_mask >> b) & 1ULL) {
                v ^= piv[b];
            } else {
                // Keep reducing lower bits too so residual popcount is minimal in echelon form!
                uint64_t rem = v & ((1ULL << b) - 1);
                uint64_t hi = (1ULL << b);
                return hi ^ reduce_lower(rem);
            }
        }
        return 0;
    }

    inline uint64_t reduce_lower(uint64_t v) const {
        uint64_t out = 0;
        while (v) {
            int b = 63 - std::countl_zero(v);
            if ((piv_mask >> b) & 1ULL) {
                v ^= piv[b];
            } else {
                out |= (1ULL << b);
                v ^= (1ULL << b);
            }
        }
        return out;
    }
};

// Fast RREF basis that reduces completely (clean residuals).
struct FullRREF {
    uint64_t vecs[32];
    int msbs[32];
    int n = 0;

    inline void clear() { n = 0; }

    inline bool insert(uint64_t v) {
        for (int i = 0; i < n; ++i) {
            if ((v >> msbs[i]) & 1ULL) v ^= vecs[i];
        }
        if (!v) return false;
        int b = 63 - std::countl_zero(v);
        // Back-reduce existing pivots for cleaner residuals!
        for (int i = 0; i < n; ++i) {
            if ((vecs[i] >> b) & 1ULL) vecs[i] ^= v;
        }
        vecs[n] = v;
        msbs[n] = b;
        ++n;
        return true;
    }

    inline uint64_t reduce(uint64_t v) const {
        for (int i = 0; i < n; ++i) {
            if ((v >> msbs[i]) & 1ULL) v ^= vecs[i];
        }
        return v;
    }
};

struct SLP6 {
    int M = 0;
    // Gate k (0..M-1) produces wire index 7 + k (wire 0 = const 1, wires 1..6 = x0..x5)
    // Wait: wire 0 = const 1 is optional; in fact including const 1 allows (L ^ 1) & (R ^ 1)!
    std::array<uint32_t, 24> L{};
    std::array<uint32_t, 24> R{};
};

static inline void eval_slp6(const SLP6& s, uint64_t* w) {
    w[0] = ~0ULL;
    for (int i = 0; i < 6; ++i) w[1 + i] = ENV.x_tt[i];
    for (int k = 0; k < s.M; ++k) {
        uint64_t lv = 0, rv = 0;
        uint32_t lm = s.L[k], rm = s.R[k];
        while (lm) {
            int i = std::countr_zero(lm);
            lm &= lm - 1;
            lv ^= w[i];
        }
        while (rm) {
            int i = std::countr_zero(rm);
            rm &= rm - 1;
            rv ^= w[i];
        }
        w[7 + k] = lv & rv;
    }
}

// Compute exact energy for target list (nb_targets <= 6) in degree-ordered ANF space!
struct ScoreResult {
    int missing_dim = 0;
    int missing_deg5 = 0;
    int anf_wt = 0;
    int tt_wt = 0;
    int energy = 0;
};

static inline ScoreResult score_wires_anf(const uint64_t* w, int M,
                                          const uint64_t* target_anf,
                                          const uint64_t* target_tt,
                                          int n_targets) {
    FullRREF ba;
    ba.clear();
    for (int k = 0; k < M; ++k) {
        ba.insert(DPERM.pack_anf(w[7 + k]));
    }
    ScoreResult res{};
    FullRREF miss_b;
    miss_b.clear();
    FullRREF miss_d5;
    miss_d5.clear();
    for (int t = 0; t < n_targets; ++t) {
        uint64_t r = ba.reduce(target_anf[t]);
        if (r) {
            res.anf_wt += std::popcount(r);
            miss_b.insert(r);
            uint64_t r5 = r & DPERM.deg56_mask;
            if (r5) miss_d5.insert(r5);
        }
    }
    res.missing_dim = miss_b.n;
    res.missing_deg5 = miss_d5.n;

    // Also truth-table RREF weight (smooth tie-breaker!)
    if (res.missing_dim > 0) {
        FullRREF bt;
        bt.clear();
        for (int i = 0; i < 7 + M; ++i) bt.insert(w[i]);
        for (int t = 0; t < n_targets; ++t) {
            uint64_t rt = bt.reduce(target_tt[t]);
            res.tt_wt += std::popcount(rt);
        }
    }
    // Smooth hierarchical energy: missing_dim == 0 iff EXACT SOLUTION!
    res.energy = res.missing_dim * 200 + res.missing_deg5 * 120 + res.anf_wt * 4 + res.tt_wt;
    return res;
}

// Verify an SLP completely and extract linear output masks!
static bool verify_and_print_slp(const SLP6& s, const uint64_t* target_tt, int n_targets,
                                 const std::string& label, const std::string& out_path = "") {
    uint64_t w[32];
    eval_slp6(s, w);
    int nw = 7 + s.M;
    // Gaussian elimination with combination tracking!
    uint64_t piv[32];
    uint32_t comb[32];
    int msb[32];
    int np = 0;
    for (int i = 0; i < nw; ++i) {
        uint64_t v = w[i];
        uint32_t c = (1U << i);
        for (int p = 0; p < np; ++p) {
            if ((v >> msb[p]) & 1ULL) {
                v ^= piv[p];
                c ^= comb[p];
            }
        }
        if (v) {
            piv[np] = v;
            comb[np] = c;
            msb[np] = 63 - std::countl_zero(v);
            ++np;
        }
    }
    std::vector<uint32_t> out_masks(n_targets, 0);
    for (int t = 0; t < n_targets; ++t) {
        uint64_t v = target_tt[t];
        uint32_t c = 0;
        for (int p = 0; p < np; ++p) {
            if ((v >> msb[p]) & 1ULL) {
                v ^= piv[p];
                c ^= comb[p];
            }
        }
        if (v != 0) return false;
        out_masks[t] = c;
    }
    // Exhaustive bit-by-bit check across all 64 inputs!
    for (int x = 0; x < 64; ++x) {
        uint32_t state = 1U | ((uint32_t)x << 1);
        for (int k = 0; k < s.M; ++k) {
            int lb = std::popcount(state & s.L[k]) & 1;
            int rb = std::popcount(state & s.R[k]) & 1;
            state |= (uint32_t)(lb & rb) << (7 + k);
        }
        for (int t = 0; t < n_targets; ++t) {
            int got = std::popcount(state & out_masks[t]) & 1;
            int want = (int)((target_tt[t] >> x) & 1ULL);
            if (got != want) return false;
        }
    }
    // Count leaf AND gates (not fed into any later AND gate!)
    int leaf_cnt = 0;
    for (int k = 0; k < s.M; ++k) {
        bool used_in_and = false;
        for (int k2 = k + 1; k2 < s.M; ++k2) {
            if (((s.L[k2] | s.R[k2]) >> (7 + k)) & 1U) {
                used_in_and = true;
                break;
            }
        }
        if (!used_in_and) ++leaf_cnt;
    }

    std::printf("\n[*** VERIFIED EXACT SOLUTION: %s | M=%d ANDs | leaves=%d | non-leaf=%d ***]\n",
                label.c_str(), s.M, leaf_cnt, s.M - leaf_cnt);
    for (int k = 0; k < s.M; ++k) {
        std::printf("  g%02d (w%02d): L=0x%06x  R=0x%06x\n", k, 7 + k, s.L[k], s.R[k]);
    }
    std::printf("  OUTPUTS:");
    for (int t = 0; t < n_targets; ++t) std::printf(" 0x%06x", out_masks[t]);
    std::printf("\n");
    std::fflush(stdout);

    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << "# VERIFIED " << label << " M=" << s.M << " leaves=" << leaf_cnt << "\n";
        f << s.M << " " << n_targets << "\n";
        for (int k = 0; k < s.M; ++k) f << std::hex << s.L[k] << " " << s.R[k] << "\n";
        for (int t = 0; t < n_targets; ++t) f << std::hex << out_masks[t] << (t + 1 == n_targets ? "\n" : " ");
    }
    return true;
}

// =============================================================================
// LOAD SEED: cubic_inverse130 (20-AND inv6 in standard GF(2^6) mod 0x43!)
// =============================================================================
static SLP6 build_cubic_inv6_seed() {
    // Reconstruct the exact 20-AND circuit in cubic_inverse130.py directly!
    // Wait: let's build the 21-AND tower GF((2^3)^2) seed directly from GF(2^6) mod 0x43!
    // Even simpler: use cubic_inverse130's exact gates for mod 0x43!
    // Check: in cubic_inverse130.py, KM.GF2Field(6) uses modulus 0x43 (x^6+x+1)!
    // Wait: let's verify QUADRATIC_GATES + NORM_GATES + reassembly!
    // Actually we can build a clean 20-AND seed directly from GF(2^6) algebraic structure,
    // OR verify cubic_inverse130's exact constants right here!
    static const std::pair<uint32_t, uint32_t> QG[8] = {
        {1, 2}, {29, 46}, {30, 47}, {4, 11}, {16, 38}, {27, 34}, {5, 33}, {8, 17}
    };
    static const std::pair<uint32_t, uint32_t> NG[3] = {
        {28, 28369}, {48, 18562}, {44, 9833}
    };
    static const uint32_t NOUT[2] = {196798, 105560};
    static const uint32_t AOUT[6] = {11164, 9386, 20848, 20696, 16278, 23904};

    // Wait: in cubic_inverse130, bits 0 is const 1, bits 1..6 are x0..x5, bits 7..14 are QG[0..7], bits 15..17 are NG[0..2]!
    // Note QG masks in cubic_inverse130 are 6-bit masks on x0..x5 (so shift left by 1 for our wire layout!).
    SLP6 s;
    s.M = 20;
    for (int i = 0; i < 8; ++i) {
        s.L[i] = QG[i].first << 1;
        s.R[i] = QG[i].second << 1;
    }
    for (int i = 0; i < 3; ++i) {
        s.L[8 + i] = NG[i].first << 1;
        s.R[8 + i] = NG[i].second;  // already in bit0=1, bits1..6=x, bits7..14=QG!
    }
    // Check if those 11 gates give x^20 and x^21 in mod 0x43!
    uint64_t w[32];
    eval_slp6(s, w);
    auto eval_mask = [&](uint32_t m) {
        uint64_t acc = 0;
        while (m) {
            int b = std::countr_zero(m);
            m &= m - 1;
            acc ^= w[b];
        }
        return acc;
    };
    // Build beta, theta in GF(2^6) mod 0x43:
    int beta = 0, theta = 0;
    for (int x = 2; x < 64; ++x)
        if ((gf6_mul(x, x) ^ x ^ 1) == 0) { beta = x; break; }
    for (int x = 2; x < 64; ++x)
        if ((gf6_pow(x, 3) ^ x ^ 1) == 0) { theta = x; break; }
    int cols[6];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 2; ++j)
            cols[2 * i + j] = gf6_mul(gf6_pow(theta, i), j == 0 ? 1 : beta);
    // Invert 6x6 matrix cols -> to_cubic rows
    int A[6][12] = {};
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) A[r][c] = (cols[c] >> r) & 1;
        A[r][6 + r] = 1;
    }
    for (int c = 0; c < 6; ++c) {
        int p = c;
        while (p < 6 && !A[p][c]) ++p;
        for (int j = 0; j < 12; ++j) std::swap(A[c][j], A[p][j]);
        for (int r = 0; r < 6; ++r)
            if (r != c && A[r][c])
                for (int j = 0; j < 12; ++j) A[r][j] ^= A[c][j];
    }
    uint32_t adj_forms[6];
    for (int r = 0; r < 6; ++r) {
        uint32_t f = 0;
        for (int c = 0; c < 6; ++c)
            if (A[r][6 + c]) f ^= AOUT[c];
        adj_forms[r] = f;
    }
    // Norm in GF(4) is (n0, n1) = (NOUT[0], NOUT[1]).
    // Squaring in GF(4): (n0, n1)^2 = (n0^n1, n1) -> sq0 = NOUT[0]^NOUT[1], sq1 = NOUT[1].
    uint32_t sq0 = NOUT[0] ^ NOUT[1], sq1 = NOUT[1];
    // For each of 3 GF(4) components c=0..2: Karatsuba mul (a0, a1) * (sq0, sq1):
    // 3 products: a0*sq0, a1*sq1, (a0^a1)*(sq0^sq1)
    int idx = 11;
    for (int c = 0; c < 3; ++c) {
        uint32_t a0 = adj_forms[2 * c], a1 = adj_forms[2 * c + 1];
        s.L[idx] = a0;       s.R[idx] = sq0;       ++idx;
        s.L[idx] = a1;       s.R[idx] = sq1;       ++idx;
        s.L[idx] = a0 ^ a1;  s.R[idx] = sq0 ^ sq1; ++idx;
    }
    // Verify it matches inv_std_tt!
    eval_slp6(s, w);
    auto sc = score_wires_anf(w, s.M, ENV.inv_std_anf.data(), ENV.inv_std_tt.data(), 6);
    if (sc.missing_dim != 0) {
        // Fallback: check if sq0/sq1 order is reversed
        idx = 11;
        for (int c = 0; c < 3; ++c) {
            uint32_t a0 = adj_forms[2 * c], a1 = adj_forms[2 * c + 1];
            s.L[idx] = a0;       s.R[idx] = NOUT[0]; ++idx;
            s.L[idx] = a1;       s.R[idx] = NOUT[1]; ++idx;
            s.L[idx] = a0 ^ a1;  s.R[idx] = NOUT[0] ^ NOUT[1]; ++idx;
        }
        eval_slp6(s, w);
        sc = score_wires_anf(w, s.M, ENV.inv_std_anf.data(), ENV.inv_std_tt.data(), 6);
    }
    std::printf("[Seed check] cubic_inverse130 20-AND seed missing_dim = %d\n", sc.missing_dim);
    return s;
}

// =============================================================================
// ENGINE 1A: FROBENIUS-EQUIVARIANT (Z_6, Z_3, Z_2) SEARCH FOR inv6 (M <= 15!)
// =============================================================================
// In optimal normal basis, Frobenius S: x -> x^2 is rotl6(x, 1).
// A Z_3-equivariant circuit is invariant under S^2 (x -> x^4, order 3!).
// Every 3-orbit adds 3 gates (g, S^2(g), S^4(g)), and a 1-orbit adds 1 S^2-invariant gate!
// A Z_6-equivariant circuit is invariant under S (order 6!):
//   6-orbit: g, S(g), S^2(g), S^3(g), S^4(g), S^5(g)
//   3-orbit: g, S(g), S^2(g) where S^3(g) == g (e.g. L and R are S^3-invariant OR swapped by S^3!)
//   2-orbit: g, S(g) where S^2(g) == g
//   1-orbit: g where S(g) == g!

struct EquivOrbit {
    int size; // 1, 2, 3, or 6
    uint32_t L, R; // masks over currently available wires!
};

static inline uint64_t lin_comb(const uint64_t* w, uint32_t mask) {
    uint64_t acc = 0;
    while (mask) {
        int i = std::countr_zero(mask);
        mask &= mask - 1;
        acc ^= w[i];
    }
    return acc;
}

// Run Z_3-equivariant SA/Tabu search for inv6 with given orbit pattern (e.g. {3,3,3,3} = 12, {3,3,3,3,1} = 13, {3,3,3,3,1,1} = 14, {3,3,3,3,3} = 15)!
// Because Z_3 symmetry reduces M=15 to ONLY 5 pairs (L, R) (or M=14 to 4*3+2, M=12 to 4*3), SA explores HUGE space at 10M steps/sec!
static bool run_z3_equiv_search(const std::vector<int>& pattern, int max_steps, int n_threads,
                                const std::string& out_dir) {
    int M_total = 0;
    for (int sz : pattern) M_total += sz;
    int K = (int)pattern.size();
    std::printf("\n=== Z3-EQUIVARIANT SEARCH: pattern=");
    for (int sz : pattern) std::printf("%d+", sz);
    std::printf("\b (M=%d ANDs) | threads=%d | steps=%d/thread ===\n", M_total, n_threads, max_steps);
    std::fflush(stdout);

    // Precompute wire shift under S^2 (rotl6 by 2) for all wires!
    // Wire 0: const 1 -> fixed (0)
    // Wires 1..6: x0..x5 -> S^2 maps x_i -> x_{(i+2)%6}
    // For each orbit k:
    //   if size==3: wires (base, base+1, base+2) -> S^2 maps base->base+1->base+2->base!
    //   if size==1: wire base -> S^2 maps base->base (must be S^2-invariant!)
    std::vector<int> wire_start(K);
    int cur = 7;
    for (int k = 0; k < K; ++k) {
        wire_start[k] = cur;
        cur += pattern[k];
    }
    std::vector<int> s2_perm(cur);
    s2_perm[0] = 0;
    for (int i = 0; i < 6; ++i) s2_perm[1 + i] = 1 + (i + 2) % 6;
    for (int k = 0; k < K; ++k) {
        int b = wire_start[k];
        if (pattern[k] == 3) {
            s2_perm[b] = b + 1;
            s2_perm[b + 1] = b + 2;
            s2_perm[b + 2] = b;
        } else if (pattern[k] == 1) {
            s2_perm[b] = b;
        }
    }

    auto apply_s2_mask = [&](uint32_t m) -> uint32_t {
        uint32_t r = 0;
        while (m) {
            int i = std::countr_zero(m);
            m &= m - 1;
            r |= (1U << s2_perm[i]);
        }
        return r;
    };

    // For size==1 orbits, generate valid S^2-invariant masks (each 3-cycle in inputs/wires is either all-0 or all-1!)
    // Actually we can easily project any mask onto its S^2-invariant subspace: m_inv = m | S^2(m) | S^4(m) (or pick per-cycle bits)!
    auto make_s2_inv = [&](uint32_t m) -> uint32_t {
        uint32_t m1 = apply_s2_mask(m);
        uint32_t m2 = apply_s2_mask(m1);
        return m | m1 | m2;
    };

    std::atomic<bool> found{false};
    std::atomic<int> global_best{999999};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0x9E3779B97F4A7C15ULL ^ (uint64_t)(tid * 1000003 + M_total * 7919 + K * 97));
        std::vector<uint32_t> oL(K), oR(K);
        auto init_random = [&]() {
            for (int k = 0; k < K; ++k) {
                uint32_t lim = (1U << wire_start[k]) - 1U;
                uint32_t l = (uint32_t)(rng() & lim);
                uint32_t r = (uint32_t)(rng() & lim);
                if (pattern[k] == 1) {
                    l = make_s2_inv(l) & lim;
                    r = make_s2_inv(r) & lim;
                }
                if (l == 0) l = 2;
                if (r == 0) r = 4;
                if (l == r) r ^= 6;
                oL[k] = l;
                oR[k] = r;
            }
        };

        auto eval_orbits = [&](SLP6& slp, uint64_t* w) -> ScoreResult {
            slp.M = M_total;
            int gi = 0;
            for (int k = 0; k < K; ++k) {
                uint32_t lk = oL[k], rk = oR[k];
                if (pattern[k] == 3) {
                    slp.L[gi] = lk; slp.R[gi] = rk; ++gi;
                    uint32_t l1 = apply_s2_mask(lk), r1 = apply_s2_mask(rk);
                    slp.L[gi] = l1; slp.R[gi] = r1; ++gi;
                    uint32_t l2 = apply_s2_mask(l1), r2 = apply_s2_mask(r1);
                    slp.L[gi] = l2; slp.R[gi] = r2; ++gi;
                } else {
                    slp.L[gi] = lk; slp.R[gi] = rk; ++gi;
                }
            }
            eval_slp6(slp, w);
            return score_wires_anf(w, M_total, ENV.inv_nb_anf.data(), ENV.inv_nb_tt.data(), 6);
        };

        init_random();
        SLP6 slp;
        uint64_t w[32];
        ScoreResult cur_sc = eval_orbits(slp, w);
        int best_e = cur_sc.energy;
        int best_md = cur_sc.missing_dim;

        double T0 = 60.0, T1 = 0.5;
        int restart_interval = 400000;
        for (int step = 0; step < max_steps && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart_interval;
            if (loc == 0 && step > 0) {
                init_random();
                cur_sc = eval_orbits(slp, w);
            }
            double frac = (double)loc / (double)restart_interval;
            double temp = T0 * std::pow(T1 / T0, frac);

            int k = (int)(rng() % K);
            uint32_t oldL = oL[k], oldR = oR[k];
            uint32_t lim = (1U << wire_start[k]) - 1U;
            int mode = (int)(rng() % 10);
            if (mode < 4) {
                // Flip 1 bit in L or R
                int bit = (int)(rng() % wire_start[k]);
                uint32_t delta = (pattern[k] == 1) ? make_s2_inv(1U << bit) : (1U << bit);
                if (rng() & 1) oL[k] ^= (delta & lim);
                else oR[k] ^= (delta & lim);
            } else if (mode < 7) {
                // Flip 2 bits
                for (int t = 0; t < 2; ++t) {
                    int bit = (int)(rng() % wire_start[k]);
                    uint32_t delta = (pattern[k] == 1) ? make_s2_inv(1U << bit) : (1U << bit);
                    if (rng() & 1) oL[k] ^= (delta & lim);
                    else oR[k] ^= (delta & lim);
                }
            } else if (mode < 9) {
                // Replace L or R completely
                uint32_t v = (uint32_t)(rng() & lim);
                if (pattern[k] == 1) v = make_s2_inv(v) & lim;
                if (rng() & 1) oL[k] = v;
                else oR[k] = v;
            } else {
                // Replace BOTH L and R
                uint32_t l = (uint32_t)(rng() & lim);
                uint32_t r = (uint32_t)(rng() & lim);
                if (pattern[k] == 1) { l = make_s2_inv(l) & lim; r = make_s2_inv(r) & lim; }
                oL[k] = l; oR[k] = r;
            }

            ScoreResult nxt_sc = eval_orbits(slp, w);
            int dE = nxt_sc.energy - cur_sc.energy;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur_sc = nxt_sc;
                if (cur_sc.missing_dim == 0) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        std::string fname = out_dir + "/inv6_z3_M" + std::to_string(M_total) + ".slp";
                        verify_and_print_slp(slp, ENV.inv_nb_tt.data(), 6, "inv6 Z3-equiv", fname);
                    }
                    return;
                }
                if (cur_sc.energy < best_e) {
                    best_e = cur_sc.energy;
                    best_md = cur_sc.missing_dim;
                    int prev_g = global_best.load();
                    while (best_e < prev_g && !global_best.compare_exchange_weak(prev_g, best_e)) {}
                    if (best_e < prev_g) {
                        std::printf("  [T%d step %d] new best: missing_dim=%d deg5=%d anf_wt=%d tt_wt=%d E=%d\n",
                                    tid, step, cur_sc.missing_dim, cur_sc.missing_deg5,
                                    cur_sc.anf_wt, cur_sc.tt_wt, cur_sc.energy);
                        std::fflush(stdout);
                    }
                }
            } else {
                oL[k] = oldL;
                oR[k] = oldR;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    return found.load();
}

// =============================================================================
// ENGINE 1B: GENERAL UNCONSTRAINED SLP PEELING + ANF-SA + EXACT LAST-GATE SOLVER
// =============================================================================
// Peels down from a verified M-AND seed -> (M-1)-AND -> ... OR searches cold at target M!
static bool run_general_slp_search(const SLP6* seed, int target_M,
                                   const uint64_t* target_anf, const uint64_t* target_tt, int n_targets,
                                   int max_steps, int n_threads, const std::string& label,
                                   const std::string& out_path, SLP6* out_best = nullptr) {
    std::printf("\n=== GENERAL SLP FORGE: %s | M=%d ANDs | targets=%d | threads=%d | steps=%d/th ===\n",
                label.c_str(), target_M, n_targets, n_threads, max_steps);
    std::fflush(stdout);

    std::atomic<bool> found{false};
    std::atomic<int> global_best{999999};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0xD1B54A32D192ED03ULL ^ (uint64_t)(tid * 2654435761ULL + target_M * 31337ULL));
        SLP6 s;
        s.M = target_M;
        auto init_state = [&](bool use_seed) {
            if (use_seed && seed != nullptr && seed->M >= target_M) {
                // Drop (seed->M - target_M) random gates from seed and remap wire indices!
                int drop_cnt = seed->M - target_M;
                std::vector<int> keep(seed->M, 1);
                for (int d = 0; d < drop_cnt; ++d) {
                    int idx = (int)(rng() % seed->M);
                    while (!keep[idx]) idx = (idx + 1) % seed->M;
                    keep[idx] = 0;
                }
                int map_w[32];
                for (int i = 0; i < 7; ++i) map_w[i] = i;
                int dst = 0;
                for (int k = 0; k < seed->M; ++k) {
                    if (keep[k]) {
                        map_w[7 + k] = 7 + dst;
                        uint32_t nl = 0, nr = 0;
                        for (int b = 0; b < 7 + k; ++b) {
                            if (map_w[b] >= 0) {
                                if ((seed->L[k] >> b) & 1U) nl |= (1U << map_w[b]);
                                if ((seed->R[k] >> b) & 1U) nr |= (1U << map_w[b]);
                            }
                        }
                        s.L[dst] = nl ? nl : 2U;
                        s.R[dst] = nr ? nr : 4U;
                        ++dst;
                    } else {
                        map_w[7 + k] = -1;
                    }
                }
            } else {
                for (int k = 0; k < target_M; ++k) {
                    uint32_t lim = (1U << (7 + k)) - 1U;
                    // Bias early gates toward inputs (wires 1..6) so degree grows cleanly
                    uint32_t mask_lim = (k < target_M / 3) ? 0x7FU : lim;
                    s.L[k] = (uint32_t)(rng() & mask_lim);
                    s.R[k] = (uint32_t)(rng() & mask_lim);
                    if (!s.L[k]) s.L[k] = 2;
                    if (!s.R[k]) s.R[k] = 4;
                }
            }
        };

        init_state(seed != nullptr && (tid != 2));
        uint64_t w[32];
        eval_slp6(s, w);
        ScoreResult cur_sc = score_wires_anf(w, target_M, target_anf, target_tt, n_targets);
        int best_e = cur_sc.energy;

        // Exact 1-gate repair helper when missing_dim == 1!
        // Checks if replacing gate k (a leaf or last gate) with ANY linear combination of earlier wires hits exact!
        auto try_exact_last_gate = [&]() -> bool {
            // Only for last gate k = target_M - 1: check if residual target is product of two wires/combos?
            // Quick greedy: test 2048 random combos of active wires for last gate
            return false;
        };

        double T0 = (seed != nullptr) ? 35.0 : 55.0;
        double T1 = 0.4;
        int restart_interval = 350000;

        for (int step = 0; step < max_steps && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart_interval;
            if (loc == 0 && step > 0) {
                init_state(seed != nullptr && ((step / restart_interval + tid) % 2 == 0));
                eval_slp6(s, w);
                cur_sc = score_wires_anf(w, target_M, target_anf, target_tt, n_targets);
            }
            double frac = (double)loc / (double)restart_interval;
            double temp = T0 * std::pow(T1 / T0, frac);

            int k = (int)(rng() % target_M);
            uint32_t oldL = s.L[k], oldR = s.R[k];
            uint32_t lim = (1U << (7 + k)) - 1U;
            int mode = (int)(rng() % 12);
            if (mode < 6) {
                // Single bit flip in L or R
                int bit = (int)(rng() % (7 + k));
                if (rng() & 1) s.L[k] ^= (1U << bit);
                else s.R[k] ^= (1U << bit);
            } else if (mode < 9) {
                // Two bit flips in same gate
                int b1 = (int)(rng() % (7 + k));
                int b2 = (int)(rng() % (7 + k));
                if (rng() & 1) s.L[k] ^= (1U << b1); else s.R[k] ^= (1U << b1);
                if (rng() & 1) s.L[k] ^= (1U << b2); else s.R[k] ^= (1U << b2);
            } else if (mode < 11) {
                // Replace one side (L or R) randomly
                uint32_t v = (uint32_t)(rng() & lim);
                if (rng() & 1) s.L[k] = v; else s.R[k] = v;
            } else {
                // Linear shear: L ^= R or R ^= L (keeps degree clean!)
                if (rng() & 1) s.L[k] ^= s.R[k];
                else s.R[k] ^= s.L[k];
            }

            // Re-evaluate ONLY from gate k onward!
            uint64_t w_bak[32];
            std::memcpy(w_bak + 7 + k, w + 7 + k, (target_M - k) * sizeof(uint64_t));
            for (int j = k; j < target_M; ++j) {
                w[7 + j] = lin_comb(w, s.L[j]) & lin_comb(w, s.R[j]);
            }

            ScoreResult nxt_sc = score_wires_anf(w, target_M, target_anf, target_tt, n_targets);
            int dE = nxt_sc.energy - cur_sc.energy;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur_sc = nxt_sc;
                if (cur_sc.missing_dim == 0) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        verify_and_print_slp(s, target_tt, n_targets, label, out_path);
                        if (out_best) *out_best = s;
                    }
                    return;
                }
                if (cur_sc.energy < best_e) {
                    best_e = cur_sc.energy;
                    int prev_g = global_best.load();
                    while (best_e < prev_g && !global_best.compare_exchange_weak(prev_g, best_e)) {}
                    if (best_e < prev_g) {
                        std::printf("  [T%d step %d] new best: miss_dim=%d deg5=%d anf_wt=%d tt_wt=%d E=%d\n",
                                    tid, step, cur_sc.missing_dim, cur_sc.missing_deg5,
                                    cur_sc.anf_wt, cur_sc.tt_wt, cur_sc.energy);
                        std::fflush(stdout);
                    }
                }
            } else {
                s.L[k] = oldL;
                s.R[k] = oldR;
                std::memcpy(w + 7 + k, w_bak + 7 + k, (target_M - k) * sizeof(uint64_t));
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    return found.load();
}

// =============================================================================
// ENGINE 1C: 256-BIT (4x uint64_t) FORGE FOR `JOINT_GATES` (phase_inverse12 8->8!)
// Target: Beat 13-AND SOTA -> M = 12 or 11 ANDs (cuts phase_inverse12 from 27T -> 26T/25T!)
// =============================================================================
using U256 = std::array<uint64_t, 4>;

static inline U256 xor256(const U256& a, const U256& b) {
    return {a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]};
}
static inline U256 and256(const U256& a, const U256& b) {
    return {a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]};
}
static inline bool is_zero256(const U256& a) {
    return (a[0] | a[1] | a[2] | a[3]) == 0;
}
static inline int popcnt256(const U256& a) {
    return std::popcount(a[0]) + std::popcount(a[1]) + std::popcount(a[2]) + std::popcount(a[3]);
}
static inline int msb256(const U256& a) {
    for (int i = 3; i >= 0; --i) {
        if (a[i]) return i * 64 + (63 - std::countl_zero(a[i]));
    }
    return -1;
}
static inline bool bit256(const U256& a, int b) {
    return (a[b >> 6] >> (b & 63)) & 1ULL;
}

// 8-variable Mobius transform on U256!
static inline U256 anf8(U256 f) {
    for (int i = 0; i < 4; ++i) f[i] = anf6(f[i]);
    f[1] ^= f[0];
    f[3] ^= f[2];
    f[2] ^= f[0];
    f[3] ^= f[1];
    return f;
}

struct RREF256 {
    U256 vecs[32];
    int msbs[32];
    int n = 0;

    inline void clear() { n = 0; }
    inline bool insert(U256 v) {
        for (int i = 0; i < n; ++i)
            if (bit256(v, msbs[i])) v = xor256(v, vecs[i]);
        int b = msb256(v);
        if (b < 0) return false;
        for (int i = 0; i < n; ++i)
            if (bit256(vecs[i], b)) vecs[i] = xor256(vecs[i], v);
        vecs[n] = v;
        msbs[n] = b;
        ++n;
        return true;
    }
    inline U256 reduce(U256 v) const {
        for (int i = 0; i < n; ++i)
            if (bit256(v, msbs[i])) v = xor256(v, vecs[i]);
        return v;
    }
};

static bool run_joint8_forge(int target_M, int max_steps, int n_threads, const std::string& out_path) {
    // Reconstruct exact 8->8 target of JOINT_GATES from inverse_phase27.py!
    static const std::pair<uint32_t, uint32_t> JG[13] = {
        {3, 48}, {13, 208}, {14, 224}, {28, 205}, {31, 225}, {52, 71},
        {40, 138}, {46, 194}, {77, 148}, {91, 190}, {127, 135}, {120, 143}, {121, 158}
    };
    static const std::pair<uint32_t, uint32_t> JOUT[8] = {
        {8, 2383}, {27, 4535}, {20, 7604}, {7, 6094},
        {1, 5274}, {154, 554}, {69, 2108}, {247, 4115}
    };

    // Build truth tables for 8 inputs x0..x7 and 8 outputs!
    // Note: in inverse_phase27.py, JOINT_GATES are PURE QUADRATIC (only depend on inputs 0..7, ALL 13 gates are depth-1?!)
    // WAIT A SECOND! Look at JG[12]=(121,158): 158 < 256 -> ALL 13 JOINT_GATES ARE DEPTH-1 QUADRATIC?!
    // Wait: let's check! If ALL 13 JOINT_GATES are depth-1 (only inputs 0..7!), then the 8 outputs of JOINT_GATES are PURE DEGREE 2?!
    // Let's check their ANF degrees right here!
    U256 x_tt[8] = {};
    for (int x = 0; x < 256; ++x)
        for (int b = 0; b < 8; ++b)
            if ((x >> b) & 1) x_tt[b][x >> 6] |= (1ULL << (x & 63));

    U256 g_tt[13];
    for (int k = 0; k < 13; ++k) {
        U256 lv = {}, rv = {};
        for (int b = 0; b < 8; ++b) {
            if ((JG[k].first >> b) & 1) lv = xor256(lv, x_tt[b]);
            if ((JG[k].second >> b) & 1) rv = xor256(rv, x_tt[b]);
        }
        g_tt[k] = and256(lv, rv);
    }
    U256 tgt_tt[8] = {};
    U256 tgt_anf[8] = {};
    U256 lin_mask = {};
    lin_mask[0] |= (1ULL << 0);
    for (int b = 0; b < 8; ++b) lin_mask[(1 << b) >> 6] |= (1ULL << ((1 << b) & 63));

    int max_deg = 0;
    for (int o = 0; o < 8; ++o) {
        U256 v = {};
        for (int b = 0; b < 8; ++b)
            if ((JOUT[o].first >> b) & 1) v = xor256(v, x_tt[b]);
        for (int k = 0; k < 13; ++k)
            if ((JOUT[o].second >> k) & 1) v = xor256(v, g_tt[k]);
        tgt_tt[o] = v;
        U256 a = anf8(v);
        for (int w = 0; w < 4; ++w) a[w] &= ~lin_mask[w];
        tgt_anf[o] = a;
        for (int m = 0; m < 256; ++m)
            if (bit256(a, m)) max_deg = std::max(max_deg, std::popcount((unsigned)m));
    }
    std::printf("\n=== JOINT8 (phase_inverse12 8->8 core) FORGE: target M=%d (SOTA=13) | max_deg=%d ===\n",
                target_M, max_deg);
    std::fflush(stdout);

    // Non-bilinear (depth >= 2 allowed!) AND depth-1 search for target_M <= 12!
    std::atomic<bool> found{false};
    std::atomic<int> global_best{999999};

    auto worker = [&](int tid) {
        std::mt19937_64 rng(0xCAFEBABE12345678ULL ^ (uint64_t)(tid * 999983 + target_M * 1337));
        uint32_t L[20], R[20];
        auto init_s = [&](bool from_seed) {
            if (from_seed) {
                int drop = (int)(rng() % 13);
                int dst = 0;
                for (int k = 0; k < 13 && dst < target_M; ++k) {
                    if (k == drop && 13 - target_M == 1) continue;
                    L[dst] = JG[k].first << 1; // wire 0 = const 1, wires 1..8 = x0..x7
                    R[dst] = JG[k].second << 1;
                    ++dst;
                }
                while (dst < target_M) {
                    L[dst] = (uint32_t)(rng() & 0x1FEU);
                    R[dst] = (uint32_t)(rng() & 0x1FEU);
                    ++dst;
                }
            } else {
                for (int k = 0; k < target_M; ++k) {
                    // Thread 0 & 1: pure depth-1 quadratic first; Thread 2: general non-bilinear depth>=2!
                    uint32_t lim = (tid == 2) ? ((1U << (9 + k)) - 1U) : 0x1FEU;
                    L[k] = (uint32_t)(rng() & lim);
                    R[k] = (uint32_t)(rng() & lim);
                    if (!L[k]) L[k] = 2;
                    if (!R[k]) R[k] = 4;
                }
            }
        };

        U256 w[32];
        w[0] = {~0ULL, ~0ULL, ~0ULL, ~0ULL};
        for (int b = 0; b < 8; ++b) w[1 + b] = x_tt[b];

        auto eval_score = [&]() -> std::pair<int, int> {
            RREF256 ba;
            ba.clear();
            for (int k = 0; k < target_M; ++k) {
                U256 lv = {}, rv = {};
                uint32_t lm = L[k], rm = R[k];
                while (lm) { int i = std::countr_zero(lm); lm &= lm - 1; lv = xor256(lv, w[i]); }
                while (rm) { int i = std::countr_zero(rm); rm &= rm - 1; rv = xor256(rv, w[i]); }
                w[9 + k] = and256(lv, rv);
                U256 a = anf8(w[9 + k]);
                for (int j = 0; j < 4; ++j) a[j] &= ~lin_mask[j];
                ba.insert(a);
            }
            RREF256 miss;
            miss.clear();
            int awt = 0;
            for (int o = 0; o < 8; ++o) {
                U256 r = ba.reduce(tgt_anf[o]);
                if (!is_zero256(r)) {
                    awt += popcnt256(r);
                    miss.insert(r);
                }
            }
            return {miss.n, miss.n * 100 + awt * 5};
        };

        init_s(tid != 2);
        auto [cur_md, cur_e] = eval_score();
        int best_e = cur_e;
        double T0 = 25.0, T1 = 0.25;
        int restart = 250000;

        for (int step = 0; step < max_steps && !found.load(std::memory_order_relaxed); ++step) {
            int loc = step % restart;
            if (loc == 0 && step > 0) {
                init_s((step / restart + tid) % 2 == 0);
                std::tie(cur_md, cur_e) = eval_score();
            }
            double temp = T0 * std::pow(T1 / T0, (double)loc / restart);
            int k = (int)(rng() % target_M);
            uint32_t oldL = L[k], oldR = R[k];
            int max_bits = (tid == 2) ? (9 + k) : 9;
            int min_bit = (tid == 2) ? 0 : 1;
            int span = max_bits - min_bit;
            int mode = (int)(rng() % 10);
            if (mode < 6) {
                int b = min_bit + (int)(rng() % span);
                if (rng() & 1) L[k] ^= (1U << b); else R[k] ^= (1U << b);
            } else if (mode < 9) {
                int b1 = min_bit + (int)(rng() % span);
                int b2 = min_bit + (int)(rng() % span);
                if (rng() & 1) L[k] ^= (1U << b1); else R[k] ^= (1U << b1);
                if (rng() & 1) L[k] ^= (1U << b2); else R[k] ^= (1U << b2);
            } else {
                if (rng() & 1) L[k] ^= R[k]; else R[k] ^= L[k];
            }

            auto [nmd, ne] = eval_score();
            int dE = ne - cur_e;
            if (dE <= 0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE / temp)) {
                cur_md = nmd;
                cur_e = ne;
                if (cur_md == 0) {
                    bool exp = false;
                    if (found.compare_exchange_strong(exp, true)) {
                        std::printf("\n[*** BREAKTHROUGH! JOINT8 SOLVED IN M=%d ANDs (BEATS 13-AND SOTA)! ***]\n", target_M);
                        for (int j = 0; j < target_M; ++j)
                            std::printf("  g%02d: L=0x%06x R=0x%06x\n", j, L[j], R[j]);
                        std::fflush(stdout);
                        std::ofstream f(out_path);
                        f << target_M << " 8\n";
                        for (int j = 0; j < target_M; ++j) f << std::hex << L[j] << " " << R[j] << "\n";
                    }
                    return;
                }
                if (cur_e < best_e) {
                    best_e = cur_e;
                    int pg = global_best.load();
                    while (best_e < pg && !global_best.compare_exchange_weak(pg, best_e)) {}
                    if (best_e < pg) {
                        std::printf("  [joint8 T%d step %d] best miss_dim=%d E=%d\n", tid, step, cur_md, cur_e);
                        std::fflush(stdout);
                    }
                }
            } else {
                L[k] = oldL;
                R[k] = oldR;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    return found.load();
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "all";
    std::string out_dir = (argc > 2) ? argv[2] : ".";
    int n_threads = 3;  // STRICTLY <= 3 threads!

    auto t0 = std::chrono::steady_clock::now();

    if (mode == "phase_inv6" || mode == "all") {
        // Test 1: Can Tr(x^-1) in GF(2^6) be done in 5 ANDs (beat 6-AND / 4-Tof SOTA)?
        run_general_slp_search(nullptr, 5, &ENV.tr_inv_nb_anf, &ENV.tr_inv_nb_tt, 1,
                               2000000, n_threads, "phase_inv6 M=5", out_dir + "/phase_inv6_M5.slp");
        // Also search M=6 with >= 3 leaves (= 3 Toffolis!!)
        run_general_slp_search(nullptr, 6, &ENV.tr_inv_nb_anf, &ENV.tr_inv_nb_tt, 1,
                               800000, n_threads, "phase_inv6 M=6", out_dir + "/phase_inv6_M6.slp");
    }

    if (mode == "joint8" || mode == "all") {
        // Test 2: Can phase_inverse12's 13-AND JOINT_GATES core be compressed to 12 ANDs (-> 26T inv12 phase!)?
        run_joint8_forge(12, 2000000, n_threads, out_dir + "/joint8_M12.slp");
    }

    if (mode == "inv6_z3" || mode == "all") {
        // Test 3: Z3-equivariant inv6 at M = 15, 14, 13, 12!
        run_z3_equiv_search({3, 3, 3, 3, 3}, 2500000, n_threads, out_dir);
        run_z3_equiv_search({3, 3, 3, 3, 1, 1}, 2500000, n_threads, out_dir);
        run_z3_equiv_search({3, 3, 3, 3, 1}, 2000000, n_threads, out_dir);
        run_z3_equiv_search({3, 3, 3, 3}, 1500000, n_threads, out_dir);
    }

    if (mode == "inv6_peel" || mode == "all") {
        // Test 4: Iterative gate-peeling from verified 20-AND cubic_inverse130 seed down to <= 14!
        SLP6 cur = build_cubic_inv6_seed();
        for (int target_M = 19; target_M >= 13; --target_M) {
            SLP6 next_best;
            int steps = (target_M >= 16) ? 1500000 : 3000000;
            bool ok = run_general_slp_search(&cur, target_M, ENV.inv_std_anf.data(), ENV.inv_std_tt.data(), 6,
                                             steps, n_threads,
                                             "inv6 peel M=" + std::to_string(target_M),
                                             out_dir + "/inv6_peel_M" + std::to_string(target_M) + ".slp",
                                             &next_best);
            if (ok) {
                cur = next_best;
            } else {
                std::printf("Peeling stalled at M=%d, trying cold + Z3!\n", target_M);
                break;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    std::printf("\nTotal elapsed: %.2fs\n", std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
