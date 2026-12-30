// SPDX-License-Identifier: Apache-2.0
// Meta Flip-Graph + Zero-SAT Algebraic Cascade + Rank-1 Span Exchange Engine (v2)
// Targets: mul12 (12x12x12), wr12 (12x12x24), mul24 (24x24x24)
// Incorporates all P0 & P1 fixes from adversarial review:
//   - Cross-block proposal policy (50% inter-block / 25% guided / 15% bridge / 10% uniform)
//   - Explicit 6-orientation Plus + protected expansion motifs + anti-boomerang flip preview
//   - Reachable persistent Tier-3 countdown + fixed no-hint full_fast_reduce
//   - Exact 65,536-entry 4x4 matrix-pencil LUT + exact 651-subspace 3x3x3 (6->5) Zero-SAT solver
//   - Exact symmetric W-bucket congruence factorization (Albert/Dickson self+hyperbolic)
//   - Dedicated Global/Local Rank-1 Span Completion & Equal-Rank Basis Exchange worker (P1.2)
//   - Rank-stratified elite archive + family-protected lineage strata + lock-outside-reconstruction
//   - Strict loader/saver validation + comprehensive branch-covered --self-test

#include "chair/geometry.hpp"
#include "chair/bounded.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#include <immintrin.h>
#define MFF_HAS_AVX512 1
#else
#define MFF_HAS_AVX512 0
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace fs = std::filesystem;

// ============================================================================
// Fast PRNG (xoshiro256** + splitmix64) & 128-bit Permutation-Invariant Hash
// ============================================================================
static inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed = 0x20261230ULL) noexcept {
        for (int i = 0; i < 4; ++i) {
            seed = splitmix64(seed + 0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1));
            s[i] = seed;
        }
    }
    inline uint64_t next() noexcept {
        const uint64_t res = std::rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = std::rotl(s[3], 45);
        return res;
    }
    inline uint32_t next_u32(uint32_t bound) noexcept {
        return (uint32_t)(((uint64_t)(uint32_t)next() * (uint64_t)bound) >> 32);
    }
};

struct Hash128 {
    uint64_t a = 0;
    uint64_t b = 0;
    bool operator==(const Hash128& o) const noexcept { return a == o.a && b == o.b; }
};

struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
        return (size_t)(h.a ^ splitmix64(h.b));
    }
};

static inline Hash128 hash_term(uint64_t u, uint64_t v, uint64_t w) noexcept {
    uint64_t x1 = splitmix64(u ^ std::rotl(v, 21) ^ std::rotl(w, 43) ^ 0xA5A5A5A55A5A5A5AULL);
    uint64_t x2 = splitmix64((u * 0xD6E8FEB86659FD93ULL) ^ std::rotl(v, 13) ^ (w * 0x9E3779B97F4A7C15ULL));
    return {x1, x2};
}

static double get_peak_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

static void set_low_priority() {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

// ============================================================================
// Global Lookup Tables (4x4 Binary Rank LUT + 651 2D Subspaces of F_2^6)
// ============================================================================
static uint8_t g_rank4x4_lut[65536];
static uint8_t g_subspaces_6_2[651][3];
static bool g_tables_ready = false;

static void init_global_tables() {
    if (g_tables_ready) return;
    // 1. Exact GF(2) rank of every 4x4 binary matrix (rows in nibbles 0..3)
    for (uint32_t m = 0; m < 65536; ++m) {
        uint8_t basis[4] = {};
        int rk = 0;
        for (int i = 0; i < 4; ++i) {
            uint8_t row = (uint8_t)((m >> (4 * i)) & 0xF);
            while (row) {
                int b = std::countr_zero(row);
                if (basis[b]) row ^= basis[b];
                else { basis[b] = row; ++rk; break; }
            }
        }
        g_rank4x4_lut[m] = (uint8_t)rk;
    }
    // 2. All exactly 651 2D subspaces of F_2^6: canonical triples a < b < (a^b)
    int idx = 0;
    for (int a = 1; a < 64; ++a) {
        for (int b = a + 1; b < 64; ++b) {
            int c = a ^ b;
            if (c > b) {
                g_subspaces_6_2[idx][0] = (uint8_t)a;
                g_subspaces_6_2[idx][1] = (uint8_t)b;
                g_subspaces_6_2[idx][2] = (uint8_t)c;
                ++idx;
            }
        }
    }
    if (idx != 651) std::abort();
    g_tables_ready = true;
}

// ============================================================================
// AVX-512 / Scalar Equality Mask Scanner
// ============================================================================
template <typename T, int WORDS>
static inline void scan_eq_mask(const T* arr, int R, T val, int skip_idx, uint64_t out[WORDS]) noexcept {
#if MFF_HAS_AVX512
    if constexpr (sizeof(T) == 2) {
        const __m512i vval = _mm512_set1_epi16((short)val);
        for (int w = 0; w < WORDS; ++w) {
            const int base = w * 64;
            if (base >= R) { out[w] = 0ULL; continue; }
            const __m512i lo = _mm512_load_si512((const void*)(arr + base));
            uint64_t m = (uint64_t)(uint32_t)_mm512_cmpeq_epi16_mask(lo, vval);
            if (base + 32 < R) {
                const __m512i hi = _mm512_load_si512((const void*)(arr + base + 32));
                m |= ((uint64_t)(uint32_t)_mm512_cmpeq_epi16_mask(hi, vval)) << 32;
            }
            if (base + 64 > R) m &= (1ULL << (R - base)) - 1ULL;
            out[w] = m;
        }
    } else if constexpr (sizeof(T) == 4) {
        const __m512i vval = _mm512_set1_epi32((int)val);
        for (int w = 0; w < WORDS; ++w) {
            const int base = w * 64;
            if (base >= R) { out[w] = 0ULL; continue; }
            uint64_t m = (uint64_t)(uint16_t)_mm512_cmpeq_epi32_mask(_mm512_load_si512((const void*)(arr + base)), vval);
            if (base + 16 < R)
                m |= ((uint64_t)(uint16_t)_mm512_cmpeq_epi32_mask(_mm512_load_si512((const void*)(arr + base + 16)), vval)) << 16;
            if (base + 32 < R)
                m |= ((uint64_t)(uint16_t)_mm512_cmpeq_epi32_mask(_mm512_load_si512((const void*)(arr + base + 32)), vval)) << 32;
            if (base + 48 < R)
                m |= ((uint64_t)(uint16_t)_mm512_cmpeq_epi32_mask(_mm512_load_si512((const void*)(arr + base + 48)), vval)) << 48;
            if (base + 64 > R) m &= (1ULL << (R - base)) - 1ULL;
            out[w] = m;
        }
    } else {
        const __m512i vval = _mm512_set1_epi64((long long)val);
        for (int w = 0; w < WORDS; ++w) {
            const int base = w * 64;
            if (base >= R) { out[w] = 0ULL; continue; }
            uint64_t m = 0ULL;
            for (int k = 0; k < 8 && base + k * 8 < R; ++k) {
                uint64_t mm = (uint64_t)(uint8_t)_mm512_cmpeq_epi64_mask(
                    _mm512_load_si512((const void*)(arr + base + k * 8)), vval);
                m |= (mm << (k * 8));
            }
            if (base + 64 > R) m &= (1ULL << (R - base)) - 1ULL;
            out[w] = m;
        }
    }
#else
    for (int w = 0; w < WORDS; ++w) out[w] = 0ULL;
    for (int i = 0; i < R; ++i) {
        if (arr[i] == val) out[i >> 6] |= (1ULL << (i & 63));
    }
#endif
    if (skip_idx >= 0 && skip_idx < R) {
        out[skip_idx >> 6] &= ~(1ULL << (skip_idx & 63));
    }
}

template <typename T, int WORDS>
static inline int count_eq_matches(const T* arr, int R, T val) noexcept {
    uint64_t mask[WORDS];
    scan_eq_mask<T, WORDS>(arr, R, val, -1, mask);
    int cnt = 0;
    for (int w = 0; w < WORDS; ++w) cnt += std::popcount(mask[w]);
    return cnt;
}

// ============================================================================
// Exact Small GF(2) Linear Algebra Helpers
// ============================================================================
struct MatrixDecomp {
    int rank = 0;
    uint64_t col_masks[64];
    uint64_t row_masks[64];
};

static inline MatrixDecomp rref_decompose_u64(const uint64_t* M_orig, int na, int nb) noexcept {
    uint64_t work[64];
    for (int i = 0; i < na; ++i) work[i] = M_orig[i];

    int piv_cols[64];
    int r = 0;
    for (int col = 0; col < nb && r < na; ++col) {
        const uint64_t bit = 1ULL << col;
        int piv = -1;
        for (int i = r; i < na; ++i) {
            if (work[i] & bit) { piv = i; break; }
        }
        if (piv < 0) continue;
        std::swap(work[r], work[piv]);
        for (int i = 0; i < na; ++i) {
            if (i != r && (work[i] & bit)) work[i] ^= work[r];
        }
        piv_cols[r] = col;
        ++r;
    }

    MatrixDecomp res;
    res.rank = r;
    for (int p = 0; p < r; ++p) {
        res.row_masks[p] = work[p];
        uint64_t cm = 0ULL;
        const int c = piv_cols[p];
        for (int i = 0; i < na; ++i) {
            if ((M_orig[i] >> c) & 1ULL) cm |= (1ULL << i);
        }
        res.col_masks[p] = cm;
    }
    return res;
}

static inline bool invert_gf2_small(const uint16_t* rows, int d, uint16_t* inv_rows) noexcept {
    uint32_t aug[16];
    for (int i = 0; i < d; ++i) aug[i] = (uint32_t)rows[i] | (1U << (d + i));
    for (int col = 0; col < d; ++col) {
        int piv = -1;
        for (int r = col; r < d; ++r) {
            if ((aug[r] >> col) & 1U) { piv = r; break; }
        }
        if (piv < 0) return false;
        std::swap(aug[col], aug[piv]);
        for (int r = 0; r < d; ++r) {
            if (r != col && ((aug[r] >> col) & 1U)) aug[r] ^= aug[col];
        }
    }
    for (int i = 0; i < d; ++i) inv_rows[i] = (uint16_t)(aug[i] >> d);
    return true;
}

static inline int extract_basis_u64(const uint64_t* vecs, int k, uint64_t* basis_orig, uint16_t* coords) noexcept {
    uint64_t piv_vec[16];
    uint16_t piv_comb[16];
    int piv_bit[16];
    int dim = 0;
    for (int t = 0; t < k; ++t) {
        uint64_t v = vecs[t];
        uint16_t c = 0;
        for (int p = 0; p < dim; ++p) {
            if ((v >> piv_bit[p]) & 1ULL) {
                v ^= piv_vec[p];
                c ^= piv_comb[p];
            }
        }
        if (v != 0ULL) {
            int b = std::countr_zero(v);
            basis_orig[dim] = vecs[t];
            piv_vec[dim] = v;
            piv_comb[dim] = (uint16_t)(c ^ (1U << dim));
            piv_bit[dim] = b;
            coords[t] = (uint16_t)(1U << dim);
            ++dim;
        } else {
            coords[t] = c;
        }
    }
    return dim;
}

// ============================================================================
// Tier 3: Zero-SAT Exact Sub-Tensor Reducer (k <= 10)
// Branch coverage enum so self-test proves EVERY branch actually executes!
// ============================================================================
enum SolverBranch : int {
    BR_NONE = 0,
    BR_CONCISE_01 = 1,
    BR_RANK1_SCAN = 2,
    BR_RANK2_VOTE = 3,
    BR_PENCIL_EXACT = 4,
    BR_3X3X3_651 = 5
};

struct SubTerm64 { uint64_t u, v, w; };
struct CoreTerm { uint16_t a, b, c; };

struct CoreResult {
    bool found = false;
    int new_r = 0;
    int branch = BR_NONE;
    CoreTerm terms[12];
};

static inline int classify_matrix_rank012(
    const uint16_t* M, int d1,
    uint16_t& c1, uint16_t& r1,
    uint16_t& c2, uint16_t& r2) noexcept
{
    uint16_t rowA = 0, rowB = 0;
    uint16_t mA = 0, mB = 0;
    for (int i = 0; i < d1; ++i) {
        const uint16_t x = M[i];
        if (!x) continue;
        if (!rowA) { rowA = x; mA |= (uint16_t)(1U << i); }
        else if (x == rowA) { mA |= (uint16_t)(1U << i); }
        else if (!rowB) { rowB = x; mB |= (uint16_t)(1U << i); }
        else if (x == rowB) { mB |= (uint16_t)(1U << i); }
        else if (x == (uint16_t)(rowA ^ rowB)) { mA |= (uint16_t)(1U << i); mB |= (uint16_t)(1U << i); }
        else return 3;
    }
    if (!rowA) return 0;
    c1 = mA; r1 = rowA;
    if (!rowB) return 1;
    c2 = mB; r2 = rowB;
    return 2;
}

static inline bool verify_core_decomp(
    const uint16_t slices[10][10], int d1, int d2, int d3,
    const CoreTerm* terms, int r) noexcept
{
    (void)d2;
    uint16_t chk[10][10] = {};
    for (int t = 0; t < r; ++t) {
        uint16_t cm = terms[t].c;
        while (cm) {
            int z = std::countr_zero(cm);
            cm &= (uint16_t)(cm - 1);
            uint16_t am = terms[t].a;
            while (am) {
                int i = std::countr_zero(am);
                am &= (uint16_t)(am - 1);
                chk[z][i] ^= terms[t].b;
            }
        }
    }
    for (int z = 0; z < d3; ++z)
        for (int i = 0; i < d1; ++i)
            if (chk[z][i] != slices[z][i]) return false;
    return true;
}

// Exact 651-subspace 3x3x3 solver: decides if concise 3x3x3 tensor has rank <= 5!
static CoreResult solve_3x3x3_exact_651(const uint16_t slices[10][10], int k_target) noexcept {
    CoreResult res;
    if (k_target <= 5) return res; // rank <= 4 is already covered by Rank-1 / Rank-2 scanners!

    // Pack the 3 slices as 9-bit integers: bit (3*a + b) = (slices[c][a] >> b) & 1
    uint16_t S_orig[3] = {};
    for (int c = 0; c < 3; ++c) {
        uint16_t m9 = 0;
        for (int a = 0; a < 3; ++a) m9 |= (uint16_t)((slices[c][a] & 7U) << (3 * a));
        S_orig[c] = m9;
    }

    // RREF of S in F_2^9 -> 3 pivot cols, 6 non-pivot quotient cols
    uint16_t s_rref[3] = {S_orig[0], S_orig[1], S_orig[2]};
    int piv_col[3];
    int r = 0;
    for (int col = 0; col < 9 && r < 3; ++col) {
        int piv = -1;
        for (int i = r; i < 3; ++i) if ((s_rref[i] >> col) & 1U) { piv = i; break; }
        if (piv < 0) continue;
        std::swap(s_rref[r], s_rref[piv]);
        for (int i = 0; i < 3; ++i) if (i != r && ((s_rref[i] >> col) & 1U)) s_rref[i] ^= s_rref[r];
        piv_col[r++] = col;
    }
    if (r != 3) return res; // Not concise 3x3x3

    int non_piv[6];
    int np = 0;
    for (int col = 0; col < 9; ++col) {
        if (col != piv_col[0] && col != piv_col[1] && col != piv_col[2]) non_piv[np++] = col;
    }

    auto quotient6 = [&](uint16_t m9) noexcept -> uint8_t {
        uint16_t v = m9;
        for (int i = 0; i < 3; ++i) if ((v >> piv_col[i]) & 1U) v ^= s_rref[i];
        uint8_t q = 0;
        for (int k = 0; k < 6; ++k) if ((v >> non_piv[k]) & 1U) q |= (uint8_t)(1U << k);
        return q;
    };

    // Bucket all 49 nonzero 3x3 rank-1 matrices by their 6-bit quotient residue!
    struct R1_3x3 { uint16_t m9; uint8_t a, b; };
    R1_3x3 r1_all[49];
    uint8_t bucket_head[64];
    uint8_t r1_next[49];
    std::memset(bucket_head, 0xFF, sizeof(bucket_head));

    int idx = 0;
    for (uint8_t a = 1; a <= 7; ++a) {
        for (uint8_t b = 1; b <= 7; ++b) {
            uint16_t m9 = 0;
            if (a & 1) m9 |= (uint16_t)b;
            if (a & 2) m9 |= (uint16_t)(b << 3);
            if (a & 4) m9 |= (uint16_t)(b << 6);
            r1_all[idx] = {m9, a, b};
            uint8_t q = quotient6(m9);
            r1_next[idx] = bucket_head[q];
            bucket_head[q] = (uint8_t)idx;
            ++idx;
        }
    }

    // Helper: check if S_orig[0..2] lie inside span of basis[0..dim-1], and solve!
    for (int si = 0; si < 651; ++si) {
        const uint8_t qs[4] = {0, g_subspaces_6_2[si][0], g_subspaces_6_2[si][1], g_subspaces_6_2[si][2]};

        // Quick count: need at least 3 rank-1 matrices in {0, q1, q2, q3} (actually to span 5D or S)
        uint16_t b_piv[6] = {};
        uint8_t b_pbit[6] = {};
        uint8_t b_comb[6] = {};
        uint8_t chosen_idx[6] = {};
        int dim = 0;

        for (int qi = 0; qi < 4 && dim < 5; ++qi) {
            for (uint8_t e = bucket_head[qs[qi]]; e != 0xFF && dim < 5; e = r1_next[e]) {
                uint16_t v = r1_all[e].m9;
                uint8_t c = 0;
                for (int p = 0; p < dim; ++p) {
                    if ((v >> b_pbit[p]) & 1U) {
                        v ^= b_piv[p];
                        c ^= b_comb[p];
                    }
                }
                if (v) {
                    b_piv[dim] = v;
                    b_pbit[dim] = (uint8_t)std::countr_zero(v);
                    b_comb[dim] = (uint8_t)(c ^ (1U << dim));
                    chosen_idx[dim] = e;
                    ++dim;
                }
            }
        }
        if (dim < 3 || dim > 5) continue;

        // Check if ALL 3 slices S_orig[0..2] lie in span of chosen_idx[0..dim-1]!
        uint8_t sol[3] = {};
        bool all_in = true;
        for (int c = 0; c < 3; ++c) {
            uint16_t v = S_orig[c];
            uint8_t cm = 0;
            for (int p = 0; p < dim; ++p) {
                if ((v >> b_pbit[p]) & 1U) {
                    v ^= b_piv[p];
                    cm ^= b_comb[p];
                }
            }
            if (v != 0) { all_in = false; break; }
            sol[c] = cm;
        }
        if (all_in) {
            res.found = true;
            res.branch = BR_3X3X3_651;
            res.new_r = 0;
            for (int p = 0; p < dim; ++p) {
                uint16_t wmask = 0;
                if ((sol[0] >> p) & 1U) wmask |= 1U;
                if ((sol[1] >> p) & 1U) wmask |= 2U;
                if ((sol[2] >> p) & 1U) wmask |= 4U;
                if (wmask) {
                    const auto& r1 = r1_all[chosen_idx[p]];
                    res.terms[res.new_r++] = {r1.a, r1.b, wmask};
                }
            }
            if (res.new_r < k_target) return res;
            res.found = false;
        }
    }
    return res;
}

static CoreResult solve_core_exact(const uint16_t slices[10][10], int d1, int d2, int d3, int k_target) noexcept {
    CoreResult res;
    if (d1 == 0 || d2 == 0 || d3 == 0) {
        res.found = true;
        res.new_r = 0;
        res.branch = BR_CONCISE_01;
        return res;
    }
    if (d3 >= k_target) return res;

    if (d1 == 1) {
        uint64_t M64[16] = {};
        for (int c = 0; c < d3; ++c) {
            uint16_t row = slices[c][0];
            while (row) {
                int b = std::countr_zero(row);
                row &= (uint16_t)(row - 1);
                M64[b] |= (1ULL << c);
            }
        }
        MatrixDecomp md = rref_decompose_u64(M64, d2, d3);
        if (md.rank < k_target) {
            res.found = true;
            res.new_r = md.rank;
            res.branch = BR_CONCISE_01;
            for (int p = 0; p < md.rank; ++p)
                res.terms[p] = {1U, (uint16_t)md.col_masks[p], (uint16_t)md.row_masks[p]};
        }
        return res;
    }

    // ------------------------------------------------------------------------
    // Case A & B: d3 == k_target - 1 (Rank-1 Basis Scanner)
    //             AND d3 == k_target - 2 (Codimension-1 Rank-2 Voting Scanner)
    // ------------------------------------------------------------------------
    if (d3 >= k_target - 2 && d3 <= 9) {
        const bool need_rank2 = (d3 == k_target - 2);
        const int total_masks = 1 << d3;

        uint16_t r1_piv[10] = {}, r1_c[10] = {}, r1_a[10] = {}, r1_b[10] = {};
        int b0 = 0;

        auto try_insert_r1 = [&](uint16_t g, uint16_t a, uint16_t b) noexcept -> bool {
            uint16_t x = g;
            for (int p = 0; p < b0; ++p) {
                int bit = std::countr_zero(r1_piv[p]);
                if ((x >> bit) & 1U) x ^= r1_piv[p];
            }
            if (!x) return false;
            r1_piv[b0] = x; r1_c[b0] = g; r1_a[b0] = a; r1_b[b0] = b;
            ++b0;
            return true;
        };

        struct R2Vote { uint32_t xkey; uint16_t g, pa, pb; };
        R2Vote votes[3100];
        int n_votes = 0;

        uint16_t cur[10] = {};
        uint16_t prev_g = 0;
        for (int step = 1; step < total_masks; ++step) {
            const uint16_t g = (uint16_t)(step ^ (step >> 1));
            const int flip_bit = std::countr_zero((uint16_t)(g ^ prev_g));
            prev_g = g;
            for (int i = 0; i < d1; ++i) cur[i] ^= slices[flip_bit][i];

            uint16_t c1, r1, c2, r2;
            const int rk = classify_matrix_rank012(cur, d1, c1, r1, c2, r2);
            if (rk == 1) {
                try_insert_r1(g, c1, r1);
                if (b0 == d3) {
                    uint16_t D[10];
                    if (invert_gf2_small(r1_c, d3, D)) {
                        res.found = true;
                        res.new_r = d3;
                        res.branch = BR_RANK1_SCAN;
                        for (int r = 0; r < d3; ++r) {
                            uint16_t wmask = 0;
                            for (int z = 0; z < d3; ++z)
                                if ((D[z] >> r) & 1U) wmask |= (uint16_t)(1U << z);
                            res.terms[r] = {r1_a[r], r1_b[r], wmask};
                        }
                        return res;
                    }
                }
            } else if (rk == 2 && need_rank2) {
                const uint16_t c3 = (uint16_t)(c1 ^ c2);
                const uint16_t r3 = (uint16_t)(r1 ^ r2);
                const uint16_t xa[6] = {c1, c2, c1, c2, c3, c3};
                const uint16_t xb[6] = {r1, r2, r3, r3, r1, r2};
                const uint16_t pa[6] = {c2, c1, c3, c3, c2, c1};
                const uint16_t pb[6] = {r2, r1, r2, r1, r3, r3};
                for (int q = 0; q < 6; ++q)
                    votes[n_votes++] = {(((uint32_t)xa[q]) << 10) | (uint32_t)xb[q], g, pa[q], pb[q]};
            }
        }

        if (need_rank2 && n_votes > 0) {
            const int need_extra = d3 - b0;
            std::sort(votes, votes + n_votes, [](const R2Vote& l, const R2Vote& r) { return l.xkey < r.xkey; });
            int idx = 0;
            while (idx < n_votes) {
                int end = idx + 1;
                const uint32_t key = votes[idx].xkey;
                while (end < n_votes && votes[end].xkey == key) ++end;
                if (end - idx >= need_extra) {
                    uint16_t piv[10], cc[10], aa[10], bb[10];
                    uint8_t is_r2[10] = {};
                    int dim = b0;
                    for (int p = 0; p < b0; ++p) { piv[p] = r1_piv[p]; cc[p] = r1_c[p]; aa[p] = r1_a[p]; bb[p] = r1_b[p]; }
                    for (int j = idx; j < end && dim < d3; ++j) {
                        uint16_t x = votes[j].g;
                        for (int p = 0; p < dim; ++p) {
                            int bit = std::countr_zero(piv[p]);
                            if ((x >> bit) & 1U) x ^= piv[p];
                        }
                        if (x) {
                            piv[dim] = x; cc[dim] = votes[j].g; aa[dim] = votes[j].pa; bb[dim] = votes[j].pb;
                            is_r2[dim] = 1;
                            ++dim;
                        }
                    }
                    if (dim == d3) {
                        uint16_t D[10];
                        if (invert_gf2_small(cc, d3, D)) {
                            res.found = true;
                            res.new_r = d3 + 1;
                            res.branch = BR_RANK2_VOTE;
                            uint16_t x_wmask = 0;
                            for (int r = 0; r < d3; ++r) {
                                uint16_t wmask = 0;
                                for (int z = 0; z < d3; ++z)
                                    if ((D[z] >> r) & 1U) wmask |= (uint16_t)(1U << z);
                                res.terms[r] = {aa[r], bb[r], wmask};
                                if (is_r2[r]) x_wmask ^= wmask;
                            }
                            res.terms[d3] = {(uint16_t)(key >> 10), (uint16_t)(key & 0x3FFU), x_wmask};
                            if (x_wmask == 0) res.new_r = d3;
                            return res;
                        }
                    }
                }
                idx = end;
            }
        }
        return res;
    }

    // ------------------------------------------------------------------------
    // Case C: EXACT Matrix-Pencil via 65,536-byte LUT (d1 == 2, d2 <= 4, d3 <= 4)
    // Enumerates ALL 2^(d2*d3) binary matrices Z with exact rank LUT!
    // Solves 2x4x4 (7->6, incl. A=[1,2,4,8], B=[2,3,8,12]), 2x3x4, 2x3x3 completely!
    // ------------------------------------------------------------------------
    if (d1 == 2 && d2 <= 4 && d3 <= 4) {
        uint16_t packA = 0, packB = 0;
        for (int c = 0; c < d3; ++c) {
            for (int b = 0; b < d2; ++b) {
                if ((slices[c][0] >> b) & 1U) packA |= (uint16_t)(1U << (4 * b + c));
                if ((slices[c][1] >> b) & 1U) packB |= (uint16_t)(1U << (4 * b + c));
            }
        }
        const int rA = g_rank4x4_lut[packA];
        const int rB = g_rank4x4_lut[packB];
        const int rAB = g_rank4x4_lut[packA ^ packB];
        // Exact lower bound: rank(A, B) >= ceil((rA + rB + rAB) / 2)
        if ((rA + rB + rAB + 1) / 2 >= k_target) return res;

        int best_tot = k_target;
        uint16_t best_Z = 0;

        if (d2 == 4 && d3 == 4) {
            for (uint32_t Z = 0; Z < 65536U; ++Z) {
                int rz = g_rank4x4_lut[Z];
                if (rz >= best_tot) continue;
                int tot = rz + g_rank4x4_lut[packA ^ Z] + g_rank4x4_lut[packB ^ Z];
                if (tot < best_tot) {
                    best_tot = tot;
                    best_Z = (uint16_t)Z;
                    if (best_tot <= (rA + rB + rAB + 1) / 2) break;
                }
            }
        } else {
            // Enumerate exact sub-domain of d2 x d3 matrices
            const uint32_t nbits = (uint32_t)(d2 * d3);
            const uint32_t lim = 1U << nbits;
            for (uint32_t idx = 0; idx < lim; ++idx) {
                uint16_t Z = 0;
                uint32_t t = idx;
                const uint32_t rowmask = (1U << d3) - 1U;
                for (int b = 0; b < d2; ++b) {
                    Z |= (uint16_t)((t & rowmask) << (4 * b));
                    t >>= d3;
                }
                int tot = g_rank4x4_lut[Z] + g_rank4x4_lut[packA ^ Z] + g_rank4x4_lut[packB ^ Z];
                if (tot < best_tot) {
                    best_tot = tot;
                    best_Z = Z;
                    if (best_tot <= (rA + rB + rAB + 1) / 2) break;
                }
            }
        }

        if (best_tot < k_target) {
            uint64_t mZ[16] = {}, mAZ[16] = {}, mBZ[16] = {};
            const uint16_t packAZ = (uint16_t)(packA ^ best_Z);
            const uint16_t packBZ = (uint16_t)(packB ^ best_Z);
            for (int b = 0; b < d2; ++b) {
                mZ[b] = (best_Z >> (4 * b)) & 0xFU;
                mAZ[b] = (packAZ >> (4 * b)) & 0xFU;
                mBZ[b] = (packBZ >> (4 * b)) & 0xFU;
            }
            MatrixDecomp dZ = rref_decompose_u64(mZ, d2, d3);
            MatrixDecomp dAZ = rref_decompose_u64(mAZ, d2, d3);
            MatrixDecomp dBZ = rref_decompose_u64(mBZ, d2, d3);
            res.found = true;
            res.branch = BR_PENCIL_EXACT;
            res.new_r = dZ.rank + dAZ.rank + dBZ.rank;
            int p = 0;
            for (int i = 0; i < dAZ.rank; ++i)
                res.terms[p++] = {1U, (uint16_t)dAZ.col_masks[i], (uint16_t)dAZ.row_masks[i]};
            for (int i = 0; i < dBZ.rank; ++i)
                res.terms[p++] = {2U, (uint16_t)dBZ.col_masks[i], (uint16_t)dBZ.row_masks[i]};
            for (int i = 0; i < dZ.rank; ++i)
                res.terms[p++] = {3U, (uint16_t)dZ.col_masks[i], (uint16_t)dZ.row_masks[i]};
            return res;
        }
        return res;
    }

    // ------------------------------------------------------------------------
    // Case D: EXACT 651-Subspace 3x3x3 (6 -> <= 5) Zero-SAT Solver
    // Closes the final k <= 6 gap over GF(2) natively without SAT!
    // ------------------------------------------------------------------------
    if (d1 == 3 && d2 == 3 && d3 == 3 && k_target >= 6) {
        return solve_3x3x3_exact_651(slices, k_target);
    }

    return res;
}

static bool try_reduce_subtensor_exact(
    const SubTerm64* in_terms, int k,
    SubTerm64* out_terms, int& out_r,
    int* out_branch = nullptr) noexcept
{
    if (k < 3 || k > 10) return false;
    uint64_t u_in[10], v_in[10], w_in[10];
    for (int t = 0; t < k; ++t) { u_in[t] = in_terms[t].u; v_in[t] = in_terms[t].v; w_in[t] = in_terms[t].w; }

    uint64_t bu[16], bv[16], bw[16];
    uint16_t cu[16], cv[16], cw[16];
    int du = extract_basis_u64(u_in, k, bu, cu);
    int dv = extract_basis_u64(v_in, k, bv, cv);
    int dw = extract_basis_u64(w_in, k, bw, cw);
    if (du == k && dv == k && dw == k) return false;

    uint16_t core[10][10] = {};
    for (int t = 0; t < k; ++t) {
        uint16_t zm = cw[t];
        while (zm) {
            int z = std::countr_zero(zm);
            zm &= (uint16_t)(zm - 1);
            uint16_t xm = cu[t];
            while (xm) {
                int x = std::countr_zero(xm);
                xm &= (uint16_t)(xm - 1);
                core[z][x] ^= cv[t];
            }
        }
    }

    auto compress_slices = [](uint64_t* basis_mode, int& d_mode,
                              const uint64_t* vec_lo, const uint64_t* vec_hi,
                              uint16_t* new_coords) noexcept -> int {
        uint64_t p_lo[16], p_hi[16];
        uint16_t p_comb[16];
        int p_bit[16];
        int dim = 0;
        for (int z = 0; z < d_mode; ++z) {
            uint64_t lo = vec_lo[z], hi = vec_hi[z];
            uint16_t c = 0;
            for (int p = 0; p < dim; ++p) {
                int b = p_bit[p];
                bool set = (b < 64) ? (((lo >> b) & 1ULL) != 0) : (((hi >> (b - 64)) & 1ULL) != 0);
                if (set) { lo ^= p_lo[p]; hi ^= p_hi[p]; c ^= p_comb[p]; }
            }
            if (lo || hi) {
                int b = lo ? std::countr_zero(lo) : (64 + std::countr_zero(hi));
                p_lo[dim] = lo; p_hi[dim] = hi;
                p_comb[dim] = (uint16_t)(c ^ (1U << dim));
                p_bit[dim] = b;
                new_coords[z] = (uint16_t)(1U << dim);
                ++dim;
            } else {
                new_coords[z] = c;
            }
        }
        uint64_t folded[16] = {};
        for (int z = 0; z < d_mode; ++z) {
            uint16_t cm = new_coords[z];
            while (cm) {
                int p = std::countr_zero(cm);
                cm &= (uint16_t)(cm - 1);
                folded[p] ^= basis_mode[z];
            }
        }
        for (int p = 0; p < dim; ++p) basis_mode[p] = folded[p];
        d_mode = dim;
        return dim;
    };

    // Compress Z
    {
        uint64_t vlo[10] = {}, vhi[10] = {};
        uint16_t nc[10] = {};
        int old_dw = dw;
        for (int z = 0; z < old_dw; ++z)
            for (int x = 0; x < du; ++x) {
                int bp = x * dv;
                uint64_t row = core[z][x];
                if (bp < 64) { vlo[z] |= (row << bp); if (bp + dv > 64) vhi[z] |= (row >> (64 - bp)); }
                else vhi[z] |= (row << (bp - 64));
            }
        if (compress_slices(bw, dw, vlo, vhi, nc) < old_dw) {
            uint16_t c2[10][10] = {};
            int kept = 0;
            for (int z = 0; z < old_dw; ++z)
                if (nc[z] == (uint16_t)(1U << kept)) {
                    for (int x = 0; x < du; ++x) c2[kept][x] = core[z][x];
                    ++kept;
                }
            std::memcpy(core, c2, sizeof(core));
        }
    }
    if (dw == 0) { out_r = 0; if (out_branch) *out_branch = BR_CONCISE_01; return true; }

    // Compress X
    {
        uint64_t vlo[10] = {}, vhi[10] = {};
        uint16_t nc[10] = {};
        int old_du = du;
        for (int x = 0; x < old_du; ++x)
            for (int z = 0; z < dw; ++z) {
                int bp = z * dv;
                uint64_t row = core[z][x];
                if (bp < 64) { vlo[x] |= (row << bp); if (bp + dv > 64) vhi[x] |= (row >> (64 - bp)); }
                else vhi[x] |= (row << (bp - 64));
            }
        if (compress_slices(bu, du, vlo, vhi, nc) < old_du) {
            uint16_t c2[10][10] = {};
            int kept = 0;
            for (int x = 0; x < old_du; ++x)
                if (nc[x] == (uint16_t)(1U << kept)) {
                    for (int z = 0; z < dw; ++z) c2[z][kept] = core[z][x];
                    ++kept;
                }
            std::memcpy(core, c2, sizeof(core));
        }
    }
    if (du == 0) { out_r = 0; if (out_branch) *out_branch = BR_CONCISE_01; return true; }

    // Compress Y
    {
        uint64_t vlo[10] = {}, vhi[10] = {};
        uint16_t nc[10] = {};
        int old_dv = dv;
        for (int y = 0; y < old_dv; ++y)
            for (int z = 0; z < dw; ++z)
                for (int x = 0; x < du; ++x)
                    if ((core[z][x] >> y) & 1U) {
                        int bp = z * du + x;
                        if (bp < 64) vlo[y] |= (1ULL << bp);
                        else vhi[y] |= (1ULL << (bp - 64));
                    }
        if (compress_slices(bv, dv, vlo, vhi, nc) < old_dv) {
            uint16_t c2[10][10] = {};
            int kept = 0;
            for (int y = 0; y < old_dv; ++y)
                if (nc[y] == (uint16_t)(1U << kept)) {
                    for (int z = 0; z < dw; ++z)
                        for (int x = 0; x < du; ++x)
                            if ((core[z][x] >> y) & 1U) c2[z][x] |= (uint16_t)(1U << kept);
                    ++kept;
                }
            std::memcpy(core, c2, sizeof(core));
        }
    }
    if (dv == 0) { out_r = 0; if (out_branch) *out_branch = BR_CONCISE_01; return true; }

    int dims[3] = {du, dv, dw};
    int perm[3] = {0, 1, 2};
    if (dims[perm[0]] > dims[perm[1]]) std::swap(perm[0], perm[1]);
    if (dims[perm[1]] > dims[perm[2]]) std::swap(perm[1], perm[2]);
    if (dims[perm[0]] > dims[perm[1]]) std::swap(perm[0], perm[1]);

    const int d1 = dims[perm[0]], d2 = dims[perm[1]], d3 = dims[perm[2]];
    if (d3 >= k) return false;

    uint16_t slices[10][10] = {};
    for (int z = 0; z < dw; ++z)
        for (int x = 0; x < du; ++x) {
            uint16_t ym = core[z][x];
            while (ym) {
                int y = std::countr_zero(ym);
                ym &= (uint16_t)(ym - 1);
                int idx3[3] = {x, y, z};
                slices[idx3[perm[2]]][idx3[perm[0]]] |= (uint16_t)(1U << idx3[perm[1]]);
            }
        }

    CoreResult cres = solve_core_exact(slices, d1, d2, d3, k);
    if (!cres.found || cres.new_r >= k) return false;
    if (!verify_core_decomp(slices, d1, d2, d3, cres.terms, cres.new_r)) return false;

    const uint64_t* bases[3] = {bu, bv, bw};
    auto lift_vec = [](uint16_t mask, const uint64_t* basis) noexcept -> uint64_t {
        uint64_t acc = 0ULL;
        while (mask) {
            int p = std::countr_zero(mask);
            mask &= (uint16_t)(mask - 1);
            acc ^= basis[p];
        }
        return acc;
    };

    out_r = 0;
    for (int t = 0; t < cres.new_r; ++t) {
        uint16_t cm3[3];
        cm3[perm[0]] = cres.terms[t].a;
        cm3[perm[1]] = cres.terms[t].b;
        cm3[perm[2]] = cres.terms[t].c;
        uint64_t uu = lift_vec(cm3[0], bases[0]);
        uint64_t vv = lift_vec(cm3[1], bases[1]);
        uint64_t ww = lift_vec(cm3[2], bases[2]);
        if (uu && vv && ww) out_terms[out_r++] = {uu, vv, ww};
    }
    if (out_branch) *out_branch = cres.branch;
    return (out_r < k);
}

// ============================================================================
// Cache-Line Aligned Per-Worker Telemetry (Zero False Sharing!)
// ============================================================================
struct alignas(64) WorkerStats {
    uint64_t flips = 0;
    uint64_t pluses = 0;
    uint64_t cross_pluses = 0;
    uint64_t boomerang_blocked = 0;
    uint64_t red_t0 = 0;
    uint64_t red_t1 = 0;
    uint64_t red_t2 = 0;
    uint64_t red_t3 = 0;
    uint64_t t3_calls = 0;
    uint64_t bridges[3]={}, joint=0, flat=0, lowered=0, extra_v=0, bad=0;
    uint64_t r1_exchanges = 0;
    uint64_t r1_drops = 0;
    uint64_t sym_moves = 0;
    uint64_t sym_odd_visits = 0;
    uint64_t sym_w_fact = 0;
    uint64_t cross_elites_submitted = 0;
};

// Protected Expansion Motif (anti-boomerang tracking with stable term UIDs)
struct ProtectedMotif {
    Hash128 parent_hash = {0, 0};
    uint32_t uids[3] = {0, 0, 0};
    int ttl = 0;
};

// ============================================================================
// TensorGF2<TU, TV, TW, R_MAX> (SoA + AVX-512 + Block/UID Ancestry)
// ============================================================================
template <typename TU, typename TV, typename TW, int R_MAX>
struct alignas(64) TensorGF2 {
    static_assert(R_MAX % 64 == 0, "R_MAX must be a multiple of 64");
    static constexpr int WORDS = R_MAX / 64;

    alignas(64) TU u[R_MAX] = {};
    alignas(64) TV v[R_MAX] = {};
    alignas(64) TW w[R_MAX] = {};
    uint32_t uid[R_MAX] = {};
    uint16_t blk[R_MAX] = {}; // bitmask / original leaf provenance (low 16 bits of visited leaf classes!)

    uint64_t eq[3][R_MAX][WORDS] = {};
    uint64_t active[3][WORDS] = {};
    uint16_t deg[3][R_MAX] = {};
    uint32_t total_deg[3] = {0, 0, 0};

    int nx = 0, ny = 0, nz = 0;
    int R = 0;
    int fam_id = 0;
    uint32_t next_uid = 1;
    Hash128 h = {0, 0};

    int touched[16] = {};
    int touch_head = 0;
    int touch_count = 0;

    inline void mark_touched(int idx) noexcept {
        touched[touch_head] = idx;
        touch_head = (touch_head + 1) & 15;
        if (touch_count < 16) ++touch_count;
    }

    inline uint64_t get_mode(int m, int idx) const noexcept {
        if (m == 0) return (uint64_t)u[idx];
        if (m == 1) return (uint64_t)v[idx];
        return (uint64_t)w[idx];
    }

    inline void set_mode(int m, int idx, uint64_t val) noexcept {
        if (m == 0) u[idx] = (TU)val;
        else if (m == 1) v[idx] = (TV)val;
        else w[idx] = (TW)val;
    }

    // Auto-detect construction leaves via XOR-closure incidence graph on U/V/W!
    // Assigns each leaf a bit (1 << (comp % 16)) so cross-block mixing shows up as popcount(blk[i]) >= 2!
    void detect_initial_blocks() {
        std::vector<int> parent((size_t)R);
        std::iota(parent.begin(), parent.end(), 0);
        auto find = [&](int x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        auto unite = [&](int a, int b) {
            a = find(a); b = find(b);
            if (a != b) parent[a] = b;
        };

        std::unordered_map<uint64_t, int> umap, vmap, wmap;
        for (int i = 0; i < R; ++i) {
            if (umap.count(u[i])) unite(i, umap[u[i]]); else umap[u[i]] = i;
            if (vmap.count(v[i])) unite(i, vmap[v[i]]); else vmap[v[i]] = i;
            if (wmap.count(w[i])) unite(i, wmap[w[i]]); else wmap[w[i]] = i;
        }
        // Connect pairs whose XOR hits another term in the SAME mode (captures GF(8)/GF(16)/GF(4) leaves!)
        for (int i = 0; i < R; ++i) {
            for (int j = i + 1; j < R; ++j) {
                auto it_u = umap.find((uint64_t)(u[i] ^ u[j]));
                if (it_u != umap.end() && it_u->second != i && it_u->second != j) {
                    auto it_v = vmap.find((uint64_t)(v[i] ^ v[j]));
                    if (it_v != vmap.end() && it_v->second == it_u->second) {
                        unite(i, j);
                        unite(i, it_u->second);
                    }
                }
            }
        }
        std::unordered_map<int, int> comp_id;
        int ncomp = 0;
        for (int i = 0; i < R; ++i) {
            int r = find(i);
            if (!comp_id.count(r)) comp_id[r] = ncomp++;
        }
        if (ncomp < 2) {
            // Fallback: partition into 8 deterministic groups so inter-block policy always has distinct blocks
            for (int i = 0; i < R; ++i) blk[i] = (uint16_t)(1U << ((i * 8) / std::max(1, R)));
        } else {
            for (int i = 0; i < R; ++i) blk[i] = (uint16_t)(1U << (comp_id[find(i)] & 15));
        }
        next_uid = 1;
        for (int i = 0; i < R; ++i) uid[i] = next_uid++;
    }

    inline int count_mixed_terms() const noexcept {
        int c = 0;
        for (int i = 0; i < R; ++i) if (std::popcount(blk[i]) >= 2) ++c;
        return c;
    }

    void rebuild_eq() noexcept {
        for (int m = 0; m < 3; ++m) {
            total_deg[m] = 0;
            for (int wd = 0; wd < WORDS; ++wd) active[m][wd] = 0ULL;
            for (int i = 0; i < R; ++i) {
                if (m == 0) scan_eq_mask<TU, WORDS>(u, R, u[i], i, eq[0][i]);
                else if (m == 1) scan_eq_mask<TV, WORDS>(v, R, v[i], i, eq[1][i]);
                else scan_eq_mask<TW, WORDS>(w, R, w[i], i, eq[2][i]);
                uint32_t d = 0;
                for (int wd = 0; wd < WORDS; ++wd) d += (uint32_t)std::popcount(eq[m][i][wd]);
                deg[m][i] = (uint16_t)d;
                if (d) active[m][i >> 6] |= (1ULL << (i & 63));
                total_deg[m] += d;
            }
        }
        h = {0, 0};
        for (int i = 0; i < R; ++i) {
            Hash128 ht = hash_term(u[i], v[i], w[i]);
            h.a ^= ht.a;
            h.b += ht.b;
        }
        touch_head = 0;
        touch_count = 0;
    }

    inline void unlink_mode(int m, int idx) noexcept {
        const uint64_t bit = 1ULL << (idx & 63);
        const int wi = idx >> 6;
        uint32_t old_d = deg[m][idx];
        if (old_d) {
            for (int wd = 0; wd < WORDS; ++wd) {
                uint64_t mask = eq[m][idx][wd];
                while (mask) {
                    int k = (wd << 6) + std::countr_zero(mask);
                    mask &= mask - 1ULL;
                    eq[m][k][wi] &= ~bit;
                    if (--deg[m][k] == 0) active[m][wd] &= ~(1ULL << (k & 63));
                }
                eq[m][idx][wd] = 0ULL;
            }
            deg[m][idx] = 0;
            active[m][wi] &= ~bit;
            total_deg[m] -= 2U * old_d;
        }
    }

    inline void link_mode(int m, int idx) noexcept {
        uint64_t new_mask[WORDS];
        if (m == 0) scan_eq_mask<TU, WORDS>(u, R, u[idx], idx, new_mask);
        else if (m == 1) scan_eq_mask<TV, WORDS>(v, R, v[idx], idx, new_mask);
        else scan_eq_mask<TW, WORDS>(w, R, w[idx], idx, new_mask);

        const uint64_t bit = 1ULL << (idx & 63);
        const int wi = idx >> 6;
        uint32_t new_d = 0;
        for (int wd = 0; wd < WORDS; ++wd) {
            uint64_t mask = new_mask[wd];
            eq[m][idx][wd] = mask;
            new_d += (uint32_t)std::popcount(mask);
            while (mask) {
                int k = (wd << 6) + std::countr_zero(mask);
                mask &= mask - 1ULL;
                eq[m][k][wi] |= bit;
                if (deg[m][k]++ == 0) active[m][wd] |= (1ULL << (k & 63));
            }
        }
        deg[m][idx] = (uint16_t)new_d;
        if (new_d) active[m][wi] |= bit;
        else active[m][wi] &= ~bit;
        total_deg[m] += 2U * new_d;
    }

    inline void update_single_mode(int m, int idx) noexcept {
        unlink_mode(m, idx);
        link_mode(m, idx);
    }

    inline void hash_remove(int idx) noexcept {
        Hash128 ht = hash_term(u[idx], v[idx], w[idx]);
        h.a ^= ht.a; h.b -= ht.b;
    }
    inline void hash_add(int idx) noexcept {
        Hash128 ht = hash_term(u[idx], v[idx], w[idx]);
        h.a ^= ht.a; h.b += ht.b;
    }

    inline void remove_term(int idx) noexcept {
        hash_remove(idx);
        unlink_mode(0, idx);
        unlink_mode(1, idx);
        unlink_mode(2, idx);
        int last = R - 1;
        if (idx != last) {
            unlink_mode(0, last);
            unlink_mode(1, last);
            unlink_mode(2, last);
            u[idx] = u[last]; v[idx] = v[last]; w[idx] = w[last];
            uid[idx] = uid[last]; blk[idx] = blk[last];
            u[last] = 0; v[last] = 0; w[last] = 0; uid[last] = 0; blk[last] = 0;
            --R;
            link_mode(0, idx);
            link_mode(1, idx);
            link_mode(2, idx);
        } else {
            u[last] = 0; v[last] = 0; w[last] = 0; uid[last] = 0; blk[last] = 0;
            --R;
        }
    }

    inline bool add_term(TU uu, TV vv, TW ww, uint16_t bmask = 1) noexcept {
        if (R >= R_MAX) return false;
        int idx = R;
        u[idx] = uu; v[idx] = vv; w[idx] = ww;
        uid[idx] = next_uid++;
        blk[idx] = bmask;
        for (int m = 0; m < 3; ++m) {
            deg[m][idx] = 0;
            for (int wd = 0; wd < WORDS; ++wd) eq[m][idx][wd] = 0ULL;
        }
        ++R;
        link_mode(0, idx);
        link_mode(1, idx);
        link_mode(2, idx);
        hash_add(idx);
        mark_touched(idx);
        return true;
    }

    std::vector<TW> eval_table() const {
        std::vector<TW> tab((size_t)nx * (size_t)ny, (TW)0);
        for (int i = 0; i < nx; ++i) {
            const TU bi = (TU)(1ULL << i);
            for (int j = 0; j < ny; ++j) {
                const TV bj = (TV)(1ULL << j);
                TW acc = 0;
                for (int t = 0; t < R; ++t)
                    if ((u[t] & bi) && (v[t] & bj)) acc ^= w[t];
                tab[(size_t)i * (size_t)ny + (size_t)j] = acc;
            }
        }
        return tab;
    }

    bool verify_invariants() const noexcept {
        for (int m = 0; m < 3; ++m) {
            uint32_t td = 0;
            for (int i = 0; i < R; ++i) {
                uint32_t d = 0;
                for (int j = 0; j < R; ++j) {
                    bool same = (i != j) && (get_mode(m, i) == get_mode(m, j));
                    bool bit = ((eq[m][i][j >> 6] >> (j & 63)) & 1ULL) != 0;
                    if (same != bit) return false;
                    if (same) ++d;
                }
                for (int j = R; j < R_MAX; ++j)
                    if ((eq[m][i][j >> 6] >> (j & 63)) & 1ULL) return false;
                if (deg[m][i] != d) return false;
                bool act = ((active[m][i >> 6] >> (i & 63)) & 1ULL) != 0;
                if (act != (d > 0)) return false;
                td += d;
            }
            for (int i = R; i < R_MAX; ++i)
                if ((active[m][i >> 6] >> (i & 63)) & 1ULL) return false;
            if (total_deg[m] != td) return false;
        }
        Hash128 chk = {0, 0};
        for (int i = 0; i < R; ++i) {
            Hash128 ht = hash_term(u[i], v[i], w[i]);
            chk.a ^= ht.a; chk.b += ht.b;
        }
        return chk == h;
    }

    // ------------------------------------------------------------------------
    // Dirty-Queue Tier 0: zero factor + 2-mode collinearity (no full restart scan!)
    // ------------------------------------------------------------------------
    inline int reduce_tier0_at_one(int i) noexcept {
        if (i < 0 || i >= R) return 0;
        if (u[i] == 0 || v[i] == 0 || w[i] == 0) {
            remove_term(i);
            return 1 + reduce_tier0();
        }
        if (deg[0][i] && deg[1][i]) {
            for (int wd = 0; wd < WORDS; ++wd) {
                uint64_t both = eq[0][i][wd] & eq[1][i][wd];
                if (both) {
                    int k = (wd << 6) + std::countr_zero(both);
                    hash_remove(i);
                    w[i] ^= w[k];
                    blk[i] |= blk[k];
                    hash_add(i);
                    update_single_mode(2, i);
                    remove_term(k);
                    return 1 + reduce_tier0();
                }
            }
        }
        if (deg[0][i] && deg[2][i]) {
            for (int wd = 0; wd < WORDS; ++wd) {
                uint64_t both = eq[0][i][wd] & eq[2][i][wd];
                if (both) {
                    int k = (wd << 6) + std::countr_zero(both);
                    hash_remove(i);
                    v[i] ^= v[k];
                    blk[i] |= blk[k];
                    hash_add(i);
                    update_single_mode(1, i);
                    remove_term(k);
                    return 1 + reduce_tier0();
                }
            }
        }
        if (deg[1][i] && deg[2][i]) {
            for (int wd = 0; wd < WORDS; ++wd) {
                uint64_t both = eq[1][i][wd] & eq[2][i][wd];
                if (both) {
                    int k = (wd << 6) + std::countr_zero(both);
                    hash_remove(i);
                    u[i] ^= u[k];
                    blk[i] |= blk[k];
                    hash_add(i);
                    update_single_mode(0, i);
                    remove_term(k);
                    return 1 + reduce_tier0();
                }
            }
        }
        return 0;
    }

    int reduce_tier0() noexcept {
        int drops = 0;
        bool changed = true;
        while (changed) {
            changed = false;
            for (int i = 0; i < R; ++i) {
                if (u[i] == 0 || v[i] == 0 || w[i] == 0) {
                    remove_term(i);
                    ++drops;
                    changed = true;
                    break;
                }
                static constexpr int mA[3] = {0, 0, 1};
                static constexpr int mB[3] = {1, 2, 2};
                static constexpr int mC[3] = {2, 1, 0};
                bool merged = false;
                for (int p = 0; p < 3; ++p) {
                    if (!deg[mA[p]][i] || !deg[mB[p]][i]) continue;
                    for (int wd = 0; wd < WORDS; ++wd) {
                        uint64_t both = eq[mA[p]][i][wd] & eq[mB[p]][i][wd];
                        if (both) {
                            int k = (wd << 6) + std::countr_zero(both);
                            int mc = mC[p];
                            hash_remove(i);
                            set_mode(mc, i, get_mode(mc, i) ^ get_mode(mc, k));
                            blk[i] |= blk[k];
                            hash_add(i);
                            update_single_mode(mc, i);
                            remove_term(k);
                            ++drops;
                            changed = true;
                            merged = true;
                            break;
                        }
                    }
                    if (merged) break;
                }
                if (merged) break;
            }
        }
        return drops;
    }

    // ------------------------------------------------------------------------
    // Tier 1: Exact Plus-Inverse 3 -> 2 Chain Reduction
    // ------------------------------------------------------------------------
    int reduce_tier1_at(int center_hint = -1) noexcept {
        int drops = 0;
        static constexpr int perm3[3][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}};

        auto try_middle = [&](int j) noexcept -> bool {
            for (int p = 0; p < 3; ++p) {
                const int m1 = perm3[p][0], m2 = perm3[p][1], m3 = perm3[p][2];
                if (deg[m1][j] == 0 || deg[m2][j] == 0) continue;
                const uint64_t target3 = get_mode(m3, j);
                for (int w1 = 0; w1 < WORDS; ++w1) {
                    uint64_t mask1 = eq[m1][j][w1];
                    while (mask1) {
                        int i = (w1 << 6) + std::countr_zero(mask1);
                        mask1 &= mask1 - 1ULL;
                        const uint64_t need3 = target3 ^ get_mode(m3, i);
                        for (int w2 = 0; w2 < WORDS; ++w2) {
                            uint64_t mask2 = eq[m2][j][w2];
                            while (mask2) {
                                int k = (w2 << 6) + std::countr_zero(mask2);
                                mask2 &= mask2 - 1ULL;
                                if (k == i) continue;
                                if (get_mode(m3, k) == need3) {
                                    uint16_t bmix = (uint16_t)(blk[i] | blk[j] | blk[k]);
                                    const uint64_t new_m2_i = get_mode(m2, i) ^ get_mode(m2, k);
                                    const uint64_t new_m1_k = get_mode(m1, i) ^ get_mode(m1, k);
                                    hash_remove(i);
                                    set_mode(m2, i, new_m2_i);
                                    blk[i] = bmix;
                                    hash_add(i);
                                    update_single_mode(m2, i);

                                    hash_remove(k);
                                    set_mode(m1, k, new_m1_k);
                                    blk[k] = bmix;
                                    hash_add(k);
                                    update_single_mode(m1, k);

                                    remove_term(j);
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            return false;
        };

        if (center_hint >= 0 && center_hint < R) {
            if (try_middle(center_hint)) return 1 + reduce_tier0();
            for (int m = 0; m < 3; ++m) {
                for (int wd = 0; wd < WORDS; ++wd) {
                    uint64_t mask = eq[m][center_hint][wd];
                    while (mask) {
                        int nb = (wd << 6) + std::countr_zero(mask);
                        mask &= mask - 1ULL;
                        if (try_middle(nb)) return 1 + reduce_tier0();
                    }
                }
            }
            return 0;
        }

        bool changed = true;
        while (changed) {
            changed = false;
            for (int j = 0; j < R; ++j) {
                if (try_middle(j)) {
                    ++drops;
                    drops += reduce_tier0();
                    changed = true;
                    break;
                }
            }
        }
        return drops;
    }

    // ------------------------------------------------------------------------
    // Tier 2: Targeted Shared-Slice Matrix-Rank RREF
    // ------------------------------------------------------------------------
    inline int reduce_tier2_bucket(int m, int idx) noexcept {
        if (idx < 0 || idx >= R || deg[m][idx] < 2) return 0;
        const int m1 = (m == 0) ? 1 : 0;
        const int m2 = (m == 2) ? 1 : 2;
        const int dim1 = (m1 == 0) ? nx : ((m1 == 1) ? ny : nz);
        const int dim2 = (m2 == 0) ? nx : ((m2 == 1) ? ny : nz);

        int bucket[R_MAX];
        int bsz = 0;
        uint16_t bmix = blk[idx];
        bucket[bsz++] = idx;
        for (int wd = 0; wd < WORDS; ++wd) {
            uint64_t mask = eq[m][idx][wd];
            while (mask) {
                int k = (wd << 6) + std::countr_zero(mask);
                mask &= mask - 1ULL;
                bucket[bsz++] = k;
                bmix |= blk[k];
            }
        }
        if (bsz < 3) return 0;

        uint64_t M[64] = {};
        for (int s = 0; s < bsz; ++s) {
            uint64_t a = get_mode(m1, bucket[s]);
            uint64_t b = get_mode(m2, bucket[s]);
            while (a) {
                int row = std::countr_zero(a);
                a &= a - 1ULL;
                M[row] ^= b;
            }
        }
        MatrixDecomp md = rref_decompose_u64(M, dim1, dim2);
        if (md.rank < bsz) {
            const uint64_t shared_vec = get_mode(m, idx);
            std::sort(bucket, bucket + bsz, std::greater<int>());
            for (int s = 0; s < bsz; ++s) remove_term(bucket[s]);
            for (int p = 0; p < md.rank; ++p) {
                uint64_t vals[3];
                vals[m] = shared_vec;
                vals[m1] = md.col_masks[p];
                vals[m2] = md.row_masks[p];
                add_term((TU)vals[0], (TV)vals[1], (TW)vals[2], bmix);
            }
            return (bsz - md.rank) + reduce_tier0();
        }
        return 0;
    }

    int reduce_tier2() noexcept {
        int drops = 0;
        bool changed = true;
        while (changed) {
            changed = false;
            for (int m = 0; m < 3 && !changed; ++m) {
                uint64_t visited[WORDS] = {};
                for (int i = 0; i < R; ++i) {
                    if (deg[m][i] < 2) continue;
                    if ((visited[i >> 6] >> (i & 63)) & 1ULL) continue;
                    visited[i >> 6] |= (1ULL << (i & 63));
                    for (int wd = 0; wd < WORDS; ++wd) visited[wd] |= eq[m][i][wd];
                    int d = reduce_tier2_bucket(m, i);
                    if (d > 0) { drops += d; changed = true; break; }
                }
            }
        }
        return drops;
    }

    // ------------------------------------------------------------------------
    // Tier 3: Zero-SAT Exact Sub-Tensor Reducer + Targeted Cluster Selectors
    // ------------------------------------------------------------------------
    int reduce_subset_tier3(const int* subset, int k, int* out_branch = nullptr) noexcept {
        if (k < 3 || k > 10 || k > R) return 0;
        SubTerm64 in_t[10], out_t[10];
        uint16_t bmix = 0;
        for (int s = 0; s < k; ++s) {
            int idx = subset[s];
            in_t[s] = {(uint64_t)u[idx], (uint64_t)v[idx], (uint64_t)w[idx]};
            bmix |= blk[idx];
        }
        int out_r = 0;
        if (!try_reduce_subtensor_exact(in_t, k, out_t, out_r, out_branch)) return 0;

        int sorted_sub[10];
        for (int s = 0; s < k; ++s) sorted_sub[s] = subset[s];
        std::sort(sorted_sub, sorted_sub + k, std::greater<int>());
        for (int s = 0; s < k; ++s) remove_term(sorted_sub[s]);
        for (int s = 0; s < out_r; ++s)
            add_term((TU)out_t[s].u, (TV)out_t[s].v, (TW)out_t[s].w, bmix);
        return (k - out_r) + reduce_tier0();
    }

    // Selector 1: Collision-cluster BFS
    int build_cluster_bfs(int start_idx, int max_k, int* out_sub, Rng& rng) const noexcept {
        if (R == 0 || start_idx < 0 || start_idx >= R) return 0;
        uint64_t seen[WORDS] = {};
        int q[16], qh = 0, qt = 0;
        q[qt++] = start_idx;
        seen[start_idx >> 6] |= (1ULL << (start_idx & 63));
        while (qh < qt && qt < max_k) {
            int cur = q[qh++];
            int m0 = (int)rng.next_u32(3);
            for (int dm = 0; dm < 3 && qt < max_k; ++dm) {
                int m = (m0 + dm) % 3;
                for (int wd = 0; wd < WORDS && qt < max_k; ++wd) {
                    uint64_t mask = eq[m][cur][wd] & ~seen[wd];
                    while (mask && qt < max_k) {
                        int nb = (wd << 6) + std::countr_zero(mask);
                        mask &= mask - 1ULL;
                        seen[wd] |= (1ULL << (nb & 63));
                        q[qt++] = nb;
                    }
                }
            }
        }
        for (int i = 0; i < qt; ++i) out_sub[i] = q[i];
        return qt;
    }

    // Selector 2: Low-dimensional / XOR-circuit & inter-block boundary cluster!
    // Works EVEN when edges == 0! Picks seed pair (i, j) across distinct blocks, then greedily adds
    // terms minimizing new U/V subspace growth (or XOR-circuit hits).
    int build_cluster_subspace(int max_k, int* out_sub, Rng& rng) const noexcept {
        if (R < 4) return 0;
        int i = (int)rng.next_u32((uint32_t)R);
        int j = (int)rng.next_u32((uint32_t)(R - 1));
        if (j >= i) ++j;
        // Prefer cross-block seed pair
        for (int tries = 0; tries < 6 && blk[i] == blk[j]; ++tries) {
            j = (int)rng.next_u32((uint32_t)(R - 1));
            if (j >= i) ++j;
        }
        uint64_t seen[WORDS] = {};
        out_sub[0] = i; out_sub[1] = j;
        seen[i >> 6] |= (1ULL << (i & 63));
        seen[j >> 6] |= (1ULL << (j & 63));
        int k = 2;

        // Track tiny XOR bases on U and V (up to 6 bits)
        uint64_t u_span[16] = {(uint64_t)u[i], (uint64_t)u[j], (uint64_t)(u[i] ^ u[j])};
        uint64_t v_span[16] = {(uint64_t)v[i], (uint64_t)v[j], (uint64_t)(v[i] ^ v[j])};
        int n_sp = 3;

        while (k < max_k && k < R) {
            int best_t = -1;
            int best_sc = -1;
            int sample = std::min(R, 32);
            for (int s = 0; s < sample; ++s) {
                int cand = (sample == R) ? s : (int)rng.next_u32((uint32_t)R);
                if ((seen[cand >> 6] >> (cand & 63)) & 1ULL) continue;
                int sc = 0;
                for (int p = 0; p < n_sp; ++p) {
                    if ((uint64_t)u[cand] == u_span[p]) sc += 6;
                    if ((uint64_t)v[cand] == v_span[p]) sc += 6;
                }
                // Check Hamming proximity to anchor terms
                sc += (16 - std::min(16, (int)std::popcount((uint64_t)(u[cand] ^ u[i]))));
                sc += (16 - std::min(16, (int)std::popcount((uint64_t)(v[cand] ^ v[j]))));
                if (blk[cand] != blk[i]) sc += 2;
                if (sc > best_sc) { best_sc = sc; best_t = cand; }
            }
            if (best_t < 0) break;
            seen[best_t >> 6] |= (1ULL << (best_t & 63));
            out_sub[k++] = best_t;
            if (n_sp < 12) {
                u_span[n_sp] = (uint64_t)u[best_t];
                v_span[n_sp] = (uint64_t)v[best_t];
                ++n_sp;
                if (n_sp < 12) {
                    u_span[n_sp] = (uint64_t)(u[best_t] ^ u[i]);
                    v_span[n_sp] = (uint64_t)(v[best_t] ^ v[j]);
                    ++n_sp;
                }
            }
        }
        return k;
    }

    int run_tier3_pass(Rng& rng, WorkerStats& st, int n_clusters, int max_k) noexcept {
        int total_drops = 0;
        ++st.t3_calls;
        // 1. Touched sliding window
        if (touch_count >= 4) {
            int sub[10];
            int k = 0;
            uint64_t seen[WORDS] = {};
            for (int off = 1; off <= touch_count && k < max_k; ++off) {
                int idx = touched[(touch_head - off) & 15];
                if (idx >= 0 && idx < R && !((seen[idx >> 6] >> (idx & 63)) & 1ULL)) {
                    seen[idx >> 6] |= (1ULL << (idx & 63));
                    sub[k++] = idx;
                }
            }
            if (k >= 4) {
                int d = reduce_subset_tier3(sub, k);
                if (d > 0) return d;
            }
        }
        // 2. Mix of Collision-BFS clusters AND XOR-subspace / boundary clusters!
        for (int c = 0; c < n_clusters && R >= 4; ++c) {
            int sub[10];
            int k = 0;
            if ((c & 1) == 0 && (total_deg[0] + total_deg[1] + total_deg[2]) > 0) {
                // Start from an active node!
                int start = (int)rng.next_u32((uint32_t)R);
                for (int tr = 0; tr < 4 && (deg[0][start] + deg[1][start] + deg[2][start]) == 0; ++tr)
                    start = (int)rng.next_u32((uint32_t)R);
                k = build_cluster_bfs(start, max_k, sub, rng);
            }
            if (k < 4) {
                k = build_cluster_subspace(std::min(max_k, 8), sub, rng);
            }
            if (k >= 4) {
                int d = reduce_subset_tier3(sub, k);
                if (d > 0) { total_drops += d; break; }
            }
        }
        return total_drops;
    }

    // ------------------------------------------------------------------------
    // Preview whether a directed flip (m, i, j) triggers an immediate Tier-0 collapse
    // that boomerangs back into a protected motif or parent state!
    // ------------------------------------------------------------------------
    inline bool would_boomerang_flip(
        int m, int i, int j,
        const ProtectedMotif* motifs, int n_motifs,
        const Hash128* recent_h, int n_recent,
        bool allow_any_record_drop) const noexcept
    {
        if (allow_any_record_drop) return false; // At R <= best, NEVER block a potential record!

        const int m1 = (m + 1) % 3;
        const int m2 = (m + 2) % 3;
        const uint64_t new_m1_i = get_mode(m1, i) ^ get_mode(m1, j);
        const uint64_t new_m2_j = get_mode(m2, j) ^ get_mode(m2, i);

        // 1. Check if i & j both belong to an active protected Plus motif AND the flip causes
        //    an immediate Tier-0 merge with the 3rd term of that motif (restoring parent!).
        for (int mi = 0; mi < n_motifs; ++mi) {
            if (motifs[mi].ttl <= 0) continue;
            const uint32_t ui = uid[i], uj = uid[j];
            bool hi = (ui == motifs[mi].uids[0] || ui == motifs[mi].uids[1] || ui == motifs[mi].uids[2]);
            bool hj = (uj == motifs[mi].uids[0] || uj == motifs[mi].uids[1] || uj == motifs[mi].uids[2]);
            if (hi && hj) {
                // Check if new_m1_i matches any term k that ALREADY shares m2 with i (2-mode match -> T0 undo!),
                // OR new_m2_j matches any term k that ALREADY shares m1 with j!
                if (new_m1_i == 0 || new_m2_j == 0) return true;
                for (int wd = 0; wd < WORDS; ++wd) {
                    uint64_t m_i = eq[m2][i][wd];
                    while (m_i) {
                        int k = (wd << 6) + std::countr_zero(m_i);
                        m_i &= m_i - 1ULL;
                        if (k != j && get_mode(m1, k) == new_m1_i) return true;
                    }
                    uint64_t m_j = eq[m1][j][wd];
                    while (m_j) {
                        int k = (wd << 6) + std::countr_zero(m_j);
                        m_j &= m_j - 1ULL;
                        if (k != i && get_mode(m2, k) == new_m2_j) return true;
                    }
                }
            }
        }

        // 2. Compute exact post-flip hash without mutating and reject recent 2-cycles!
        if (n_recent > 0) {
            uint64_t vals_i[3] = {(uint64_t)u[i], (uint64_t)v[i], (uint64_t)w[i]};
            uint64_t vals_j[3] = {(uint64_t)u[j], (uint64_t)v[j], (uint64_t)w[j]};
            Hash128 old_hi = hash_term(vals_i[0], vals_i[1], vals_i[2]);
            Hash128 old_hj = hash_term(vals_j[0], vals_j[1], vals_j[2]);
            vals_i[m1] = new_m1_i;
            vals_j[m2] = new_m2_j;
            Hash128 new_hi = hash_term(vals_i[0], vals_i[1], vals_i[2]);
            Hash128 new_hj = hash_term(vals_j[0], vals_j[1], vals_j[2]);
            Hash128 next_h = {
                h.a ^ old_hi.a ^ old_hj.a ^ new_hi.a ^ new_hj.a,
                h.b - old_hi.b - old_hj.b + new_hi.b + new_hj.b
            };
            for (int r = 0; r < n_recent; ++r)
                if (next_h == recent_h[r]) return true;
        }
        return false;
    }

    // ------------------------------------------------------------------------
    // Protected Directed Flip Sampler & Executor (Anti-Boomerang + Anti-Cycle)
    // ------------------------------------------------------------------------
    inline bool do_protected_flip(
        Rng& rng,
        const ProtectedMotif* motifs, int n_motifs,
        const Hash128* recent_h, int n_recent,
        bool allow_any_record_drop,
        int mode_bias,
        WorkerStats& st,
        int* out_i = nullptr, int* out_j = nullptr, int* out_m = nullptr) noexcept
    {
        uint32_t tot = total_deg[0] + total_deg[1] + total_deg[2];
        if (tot == 0) return false;

        const int max_attempts = (n_motifs > 0 && !allow_any_record_drop) ? 8 : 3;
        for (int attempt = 0; attempt < max_attempts; ++attempt) {
            int m = 0;
            if (mode_bias >= 0 && total_deg[mode_bias] > 0 && (rng.next() & 1ULL)) {
                m = mode_bias;
            } else {
                uint32_t r = rng.next_u32(tot);
                if (r < total_deg[0]) m = 0;
                else if (r < total_deg[0] + total_deg[1]) m = 1;
                else m = 2;
            }

            uint32_t r = rng.next_u32(total_deg[m]);
            int i = -1;
            for (int wd = 0; wd < WORDS && i < 0; ++wd) {
                uint64_t am = active[m][wd];
                while (am) {
                    int idx = (wd << 6) + std::countr_zero(am);
                    am &= am - 1ULL;
                    uint32_t d = deg[m][idx];
                    if (r < d) { i = idx; break; }
                    r -= d;
                }
            }
            if (i < 0) return false;
            int j = -1;
            for (int wd = 0; wd < WORDS; ++wd) {
                uint64_t mask = eq[m][i][wd];
                uint32_t cnt = (uint32_t)std::popcount(mask);
                if (r < cnt) {
                    while (r--) mask &= mask - 1ULL;
                    j = (wd << 6) + std::countr_zero(mask);
                    break;
                }
                r -= cnt;
            }
            if (j < 0 || j == i) return false;

            if (would_boomerang_flip(m, i, j, motifs, n_motifs, recent_h, n_recent, allow_any_record_drop)) {
                ++st.boomerang_blocked;
                continue;
            }

            const int m1 = (m + 1) % 3;
            const int m2 = (m + 2) % 3;
            uint16_t bmix = (uint16_t)(blk[i] | blk[j]);
            hash_remove(i);
            hash_remove(j);
            set_mode(m1, i, get_mode(m1, i) ^ get_mode(m1, j));
            set_mode(m2, j, get_mode(m2, j) ^ get_mode(m2, i));
            blk[i] = bmix;
            blk[j] = bmix;
            hash_add(i);
            hash_add(j);
            update_single_mode(m1, i);
            update_single_mode(m2, j);
            mark_touched(i);
            mark_touched(j);
            if (out_i) *out_i = i;
            if (out_j) *out_j = j;
            if (out_m) *out_m = m;
            return true;
        }
        return false;
    }

    // ------------------------------------------------------------------------
    // Cross-Block 6-Orientation Smart Plus (P0.2 + P1.1 Fix!)
    // Policy mix: 50% forced inter-block, 25% collision-guided, 15% active-bridge, 10% uniform
    // Returns ProtectedMotif so diffusion phase protects the newly created gadget from boomerang!
    // ------------------------------------------------------------------------
    bool do_smart_plus(Rng& rng, int K, ProtectedMotif& out_motif, bool& was_cross_block) noexcept {
        if (R < 2 || R >= R_MAX) return false;
        out_motif.parent_hash = h;

        int policy = (int)rng.next_u32(100);
        // Collect active nodes if bridge policy
        int act_list[R_MAX];
        int n_act = 0;
        if (policy >= 75 && policy < 90 && (total_deg[0] + total_deg[1] + total_deg[2]) > 0) {
            for (int wd = 0; wd < WORDS; ++wd) {
                uint64_t m = active[0][wd] | active[1][wd] | active[2][wd];
                while (m) {
                    act_list[n_act++] = (wd << 6) + std::countr_zero(m);
                    m &= m - 1ULL;
                }
            }
        }

        int best_i = -1, best_j = -1, best_var = 0;
        int best_score = -100000;

        if (policy >= 90) {
            // 10% unrestricted uniform exploration
            best_i = (int)rng.next_u32((uint32_t)R);
            best_j = (int)rng.next_u32((uint32_t)(R - 1));
            if (best_j >= best_i) ++best_j;
            best_var = (int)rng.next_u32(3);
        } else {
            const bool force_cross = (policy < 50) || (policy >= 75 && policy < 90);
            for (int s = 0; s < K; ++s) {
                int i = (n_act > 0) ? act_list[rng.next_u32((uint32_t)n_act)]
                                    : (int)rng.next_u32((uint32_t)R);
                int j = (int)rng.next_u32((uint32_t)(R - 1));
                if (j >= i) ++j;
                if (u[i] == u[j] || v[i] == v[j] || w[i] == w[j]) continue;

                const bool is_cross = ((blk[i] & blk[j]) == 0) || (blk[i] != blk[j]);
                if (force_cross && !is_cross && s < K - 4) continue;

                const TU du_v = (TU)(u[i] ^ u[j]);
                const TV dv_v = (TV)(v[i] ^ v[j]);
                const TW dw_v = (TW)(w[i] ^ w[j]);

                int cu = count_eq_matches<TU, WORDS>(u, R, du_v);
                int cv = count_eq_matches<TV, WORDS>(v, R, dv_v);
                int cw = count_eq_matches<TW, WORDS>(w, R, dw_v);

                // Penalize intra-leaf-only collisions so we DO NOT get trapped 95.6% inside optimal leaves!
                int sc = (is_cross ? 20 : 0) + (cu + cv + cw) * (is_cross ? 8 : 2)
                       + ((deg[0][i] + deg[1][i] + deg[2][i] > 0) ? 4 : 0)
                       + (int)rng.next_u32(4);
                if (sc > best_score) {
                    best_score = sc;
                    // Randomly flip (i, j) orientation to cover all 6 oriented Plus variants!
                    if (rng.next() & 1ULL) { best_i = j; best_j = i; }
                    else { best_i = i; best_j = j; }
                    if (cv >= cu && cv >= cw) best_var = 0;
                    else if (cw >= cu) best_var = 1;
                    else best_var = 2;
                    if (is_cross && (cu + cv + cw) >= 1 && s >= 6) break;
                }
            }
        }

        if (best_i < 0) {
            best_i = (int)rng.next_u32((uint32_t)R);
            best_j = (int)rng.next_u32((uint32_t)(R - 1));
            if (best_j >= best_i) ++best_j;
            best_var = (int)rng.next_u32(3);
        }

        const int i = best_i, j = best_j;
        was_cross_block = ((blk[i] & blk[j]) == 0) || (blk[i] != blk[j]);
        const uint16_t bmix = (uint16_t)(blk[i] | blk[j]);
        const TU ui = u[i], uj = u[j];
        const TV vi = v[i], vj = v[j];
        const TW wi = w[i], wj = w[j];

        hash_remove(i);
        hash_remove(j);
        TU nu = 0; TV nv = 0; TW nw = 0;

        if (best_var == 0) {
            u[i] = (TU)(ui ^ uj); w[j] = (TW)(wi ^ wj);
            nu = uj; nv = (TV)(vi ^ vj); nw = wi;
            blk[i] = bmix; blk[j] = bmix;
            hash_add(i); hash_add(j);
            update_single_mode(0, i); update_single_mode(2, j);
        } else if (best_var == 1) {
            v[i] = (TV)(vi ^ vj); u[j] = (TU)(ui ^ uj);
            nu = ui; nv = vj; nw = (TW)(wi ^ wj);
            blk[i] = bmix; blk[j] = bmix;
            hash_add(i); hash_add(j);
            update_single_mode(1, i); update_single_mode(0, j);
        } else {
            w[i] = (TW)(wi ^ wj); v[j] = (TV)(vi ^ vj);
            nu = (TU)(ui ^ uj); nv = vi; nw = wj;
            blk[i] = bmix; blk[j] = bmix;
            hash_add(i); hash_add(j);
            update_single_mode(2, i); update_single_mode(1, j);
        }

        mark_touched(i);
        mark_touched(j);
        if (!add_term(nu, nv, nw, bmix)) return false;
        out_motif.uids[0] = uid[i];
        out_motif.uids[1] = uid[j];
        out_motif.uids[2] = uid[R - 1];
        out_motif.ttl = 32;
        return true;
    }

    inline int reduce_after_flip(WorkerStats& st, int i, int j, int m, bool allow_t12) noexcept {
        int tot = 0;
        int d0 = reduce_tier0_at_one(i);
        if (d0) {
            st.red_t0 += (uint64_t)d0;
            tot += d0;
        } else if (j < R) {
            int d0b = reduce_tier0_at_one(j);
            if (d0b) { st.red_t0 += (uint64_t)d0b; tot += d0b; }
        }
        if (!allow_t12) return tot;

        const int m1 = (m + 1) % 3;
        const int m2 = (m + 2) % 3;
        if (i < R && (deg[m1][i] > 0 || (deg[m][i] > 0 && deg[m2][i] > 0))) {
            int d1 = reduce_tier1_at(i);
            if (d1) { st.red_t1 += (uint64_t)d1; tot += d1; }
        }
        if (j < R && (deg[m2][j] > 0 || (deg[m][j] > 0 && deg[m1][j] > 0))) {
            int d1 = reduce_tier1_at(j);
            if (d1) { st.red_t1 += (uint64_t)d1; tot += d1; }
        }
        if (i < R && deg[m1][i] >= 2) { int d2 = reduce_tier2_bucket(m1, i); if (d2) { st.red_t2 += (uint64_t)d2; tot += d2; } }
        if (j < R && deg[m2][j] >= 2) { int d2 = reduce_tier2_bucket(m2, j); if (d2) { st.red_t2 += (uint64_t)d2; tot += d2; } }
        if (i < R && deg[m2][i] >= 2) { int d2 = reduce_tier2_bucket(m2, i); if (d2) { st.red_t2 += (uint64_t)d2; tot += d2; } }
        if (j < R && deg[m1][j] >= 2) { int d2 = reduce_tier2_bucket(m1, j); if (d2) { st.red_t2 += (uint64_t)d2; tot += d2; } }
        return tot;
    }

    // FIXED P0.3: no-hint calls now run full Tier 0 + Tier 1 + Tier 2!
    int full_fast_reduce(WorkerStats& st, int hint1 = -1, int hint2 = -1) noexcept {
        int tot = 0;
        int d0 = reduce_tier0();
        if (d0) { st.red_t0 += (uint64_t)d0; tot += d0; }

        int d1 = 0;
        if (hint1 < 0 && hint2 < 0) {
            d1 = reduce_tier1_at(-1);
        } else {
            if (hint1 >= 0 && hint1 < R) d1 += reduce_tier1_at(hint1);
            if (hint2 >= 0 && hint2 < R) d1 += reduce_tier1_at(hint2);
        }
        if (d1) { st.red_t1 += (uint64_t)d1; tot += d1; }

        int d2 = reduce_tier2();
        if (d2) { st.red_t2 += (uint64_t)d2; tot += d2; }
        return tot;
    }

    int full_deep_reduce(WorkerStats& st, Rng& rng, int n_clusters = 8, int max_k = 9) noexcept {
        int tot = 0;
        bool improved = true;
        while (improved) {
            improved = false;
            int df = full_fast_reduce(st);
            if (df) { tot += df; improved = true; }
            int d3 = run_tier3_pass(rng, st, n_clusters, max_k);
            if (d3) { st.red_t3 += (uint64_t)d3; tot += d3; improved = true; }
        }
        return tot;
    }
};

// ============================================================================
// P1.2: Global Exact Rank-1 Span Completion & Equal-Rank Basis Exchange (12x12)
// For nx=ny=12 (mul12 & wr12):
//   Forms B = span{ u_t v_t^T } subset F_2^144 (exact 3 x uint64_t bitset).
//   Computes orthogonal complement B^perp (<= 144 matrices P_k of size 12x12).
//   Enumerates ALL 4095 nonzero u in F_2^12 in < 0.3ms, solving (u^T P_k) . v = 0!
//   Finds EVERY rank-1 matrix u v^T in B; if a new (u_new, v_new) is found, expresses
//   u_new v_new^T = XOR_{t in supp} u_t v_t^T and swaps out the best term t_out in supp
//   (instant R -> R-1 drop if w[t_out] cancels another term in supp, else equal-rank exchange!).
// ============================================================================
template <typename TW, int R_MAX>
static int rank1_span_exchange_12x12(
    TensorGF2<uint16_t, uint16_t, TW, R_MAX>& T,
    Rng& rng,
    WorkerStats& st,
    bool augment_with_cross_term = false) noexcept
{
    if (T.nx != 12 || T.ny != 12 || T.R < 3) return 0;

    // Two linked rectangles (i,j), (j,k). Include off-diagonal products
    // initially with zero output. They become payable on the first displacement.
    int n_gen=T.R;
    uint16_t gen_u[R_MAX+2], gen_v[R_MAX+2];
    for(int i=0;i<T.R;++i){gen_u[i]=T.u[i];gen_v[i]=T.v[i];}
    if(augment_with_cross_term){
        if(T.R>R_MAX-4 || T.R>124) return 0;
        int n=1+(int)rng.next_u32(2);
        int i=(int)rng.next_u32(T.R);
        for(int p=0;p<n;++p){
            int j=i;
            for(int z=0;z<24;++z){
                int y=(int)rng.next_u32(T.R);
                if(T.u[i]==T.u[y]||T.v[i]==T.v[y]||(z<12&&(T.blk[i]&T.blk[y])))continue;
                bool dup=false;
                for(int l=0;l<n_gen;++l)if(gen_u[l]==T.u[i]&&gen_v[l]==T.v[y])dup=true;
                if(!dup){j=y;break;}
            }
            if(j==i)break;
            gen_u[n_gen]=T.u[i];gen_v[n_gen++]=T.v[j];i=j;
        }
    }

    // Build RREF of B in F_2^144 (each 12x12 matrix packed in 3 uint64_t: bit (12*r + c))
    struct Vec144 { uint64_t w[3]; };
    auto pack_r1 = [](uint16_t uu, uint16_t vv) noexcept -> Vec144 {
        Vec144 res = {{0, 0, 0}};
        for (int r = 0; r < 12; ++r) {
            if ((uu >> r) & 1U) {
                int bp = 12 * r;
                int wd = bp >> 6;
                int sh = bp & 63;
                res.w[wd] |= ((uint64_t)vv << sh);
                if (sh > 52 && wd + 1 < 3) res.w[wd + 1] |= ((uint64_t)vv >> (64 - sh));
            }
        }
        return res;
    };

    // Gaussian elimination with row combinations tracked in uint64_t[2] (supports up to 128 gens)
    Vec144 rref[144];
    uint64_t comb_lo[144], comb_hi[144];
    int piv_col[144];
    int dim = 0;

    for (int t = 0; t < n_gen && dim < 144; ++t) {
        Vec144 v = pack_r1(gen_u[t], gen_v[t]);
        uint64_t clo = (t < 64) ? (1ULL << t) : 0ULL;
        uint64_t chi = (t >= 64) ? (1ULL << (t - 64)) : 0ULL;
        for (int p = 0; p < dim; ++p) {
            int c = piv_col[p];
            if ((v.w[c >> 6] >> (c & 63)) & 1ULL) {
                v.w[0] ^= rref[p].w[0]; v.w[1] ^= rref[p].w[1]; v.w[2] ^= rref[p].w[2];
                clo ^= comb_lo[p]; chi ^= comb_hi[p];
            }
        }
        int bit = -1;
        if (v.w[0]) bit = std::countr_zero(v.w[0]);
        else if (v.w[1]) bit = 64 + std::countr_zero(v.w[1]);
        else if (v.w[2]) bit = 128 + std::countr_zero(v.w[2]);

        if (bit >= 0) {
            // Back-eliminate existing rows so rref is true RREF (fast B^perp extraction!)
            for (int p = 0; p < dim; ++p) {
                if ((rref[p].w[bit >> 6] >> (bit & 63)) & 1ULL) {
                    rref[p].w[0] ^= v.w[0]; rref[p].w[1] ^= v.w[1]; rref[p].w[2] ^= v.w[2];
                    comb_lo[p] ^= clo; comb_hi[p] ^= chi;
                }
            }
            rref[dim] = v;
            comb_lo[dim] = clo;
            comb_hi[dim] = chi;
            piv_col[dim] = bit;
            ++dim;
        } else if (t < T.R) {
            // LINEAR DEPENDENCE AMONG EXISTING UV GENERATORS!!
            // u_t v_t^T == XOR_{s in (clo, chi), s != t} u_s v_s^T -> INSTANT RANK DROP R -> R-1!
            TW wt = T.w[t];
            uint16_t bt = T.blk[t];
            for (int s = 0; s < T.R; ++s) {
                if (s == t) continue;
                bool in_s = (s < 64) ? (((clo >> s) & 1ULL) != 0) : (((chi >> (s - 64)) & 1ULL) != 0);
                if (in_s) {
                    T.hash_remove(s);
                    T.w[s] ^= wt;
                    T.blk[s] |= bt;
                    T.hash_add(s);
                    T.update_single_mode(2, s);
                }
            }
            T.remove_term(t);
            int d0 = T.reduce_tier0();
            st.r1_drops += (uint64_t)(1 + d0);
            return 1 + d0;
        }
    }

    // Build B^perp basis: one 12x12 matrix P_k for each non-pivot column f in 0..143!
    bool is_piv[144] = {};
    for (int p = 0; p < dim; ++p) is_piv[piv_col[p]] = true;

    // Store each P_k as 12 rows (uint16_t P[k][12])
    uint16_t P[144][12];
    int n_perp = 0;
    for (int f = 0; f < 144; ++f) {
        if (is_piv[f]) continue;
        std::memset(P[n_perp], 0, sizeof(P[n_perp]));
        P[n_perp][f / 12] |= (uint16_t)(1U << (f % 12));
        for (int p = 0; p < dim; ++p) {
            if ((rref[p].w[f >> 6] >> (f & 63)) & 1ULL) {
                int pc = piv_col[p];
                P[n_perp][pc / 12] |= (uint16_t)(1U << (pc % 12));
            }
        }
        ++n_perp;
    }

    // Hash existing (u, v) pairs so we only pick NOVEL rank-1 generators!
    std::unordered_set<uint32_t> existing_uv;
    existing_uv.reserve((size_t)T.R * 2);
    for (int i = 0; i < T.R; ++i) existing_uv.insert(((uint32_t)T.u[i] << 12) | T.v[i]);

    struct NovelR1 { uint16_t u, v; };
    std::vector<NovelR1> novel;
    novel.reserve(64);

    // Exhaustive exact sweep over ALL 4095 nonzero u in F_2^12 (zero modulo, 100% complete!)
    // Exact Gray sweep. One source row changes at every step.
    alignas(64) uint16_t trans[12][144]={},equations[144]={};
    for(int k=0;k<n_perp;++k)for(int b=0;b<12;++b)trans[b][k]=P[k][b];
    unsigned emitted=0;
    for(unsigned step=1;step<4096;++step){
        const unsigned delta=std::countr_zero(step);
        const uint16_t uu=(uint16_t)(step^(step>>1));
        for(int k=0;k<144;++k)equations[k]^=trans[delta][k];

        // Solve (u^T P_k) . v = 0 for all k = 0..n_perp-1; early exit once rank == 12!
        uint16_t basis[12] = {};
        int rk = 0;
        for (int k = 0; k < n_perp && rk < 12; ++k) {
            uint16_t row = equations[k];
            while (row) {
                int b = std::countr_zero(row);
                if (basis[b]) row ^= basis[b];
                else { basis[b] = row; ++rk; break; }
            }
        }
        if (rk < 12) {
            // Compute kernel vector(s) v != 0 of basis!
            // Turn basis into RREF on 12 cols
            uint16_t b2[12];
            int pbit[12];
            int nr = 0;
            for (int b = 0; b < 12; ++b) if (basis[b]) { b2[nr] = basis[b]; pbit[nr] = b; ++nr; }
            for (int a = nr - 1; a >= 0; --a)
                for (int c = 0; c < a; ++c)
                    if ((b2[c] >> pbit[a]) & 1U) b2[c] ^= b2[a];
            bool isp[12] = {};
            for (int a = 0; a < nr; ++a) isp[pbit[a]] = true;
            uint16_t freev[12];int nf=0;
            for(int f=0;f<12;++f)if(!isp[f]){
                uint16_t vv=(uint16_t)(1U<<f);
                for(int a=0;a<nr;++a)if((b2[a]>>f)&1U)vv|=(uint16_t)(1U<<pbit[a]);
                freev[nf++]=vv;
            }
            uint16_t vv=0;
            for(unsigned z=1;z<(1U<<nf);++z){
                vv^=freev[std::countr_zero(z)];
                if(existing_uv.count(((uint32_t)uu<<12)|vv))continue;
                if(std::popcount(z^(z>>1))>1)++st.extra_v;
                // Enumerate all. Keep a bounded uniform reservoir only for dense spaces.
                ++emitted;
                if(novel.size()<512)novel.push_back({uu,vv});
                else{unsigned l=rng.next_u32(emitted);if(l<512)novel[l]={uu,vv};}
            }
        }
    }
    if (novel.empty()) return 0;

    if(augment_with_cross_term && n_gen>T.R){
        // H maps the added rank-one columns back to the expanded basis.
        // Add up to two flat relations times independently chosen output words.
        struct Rel {
            uint64_t l,h;
            int idx,m;
            bool has(int j)const{return j<64?((l>>j)&1):((h>>(j-64))&1);}
        };
        std::vector<Rel> rel;rel.reserve(32);
        for(size_t j=0;j<novel.size();++j){
            Vec144 x=pack_r1(novel[j].u,novel[j].v);
            Rel d{0,0,(int)j,0};
            for(int p=0;p<dim;++p){
                int c=piv_col[p];
                if((x.w[c>>6]>>(c&63))&1ULL){
                    for(int e=0;e<3;++e)x.w[e]^=rref[p].w[e];
                    d.l^=comb_lo[p];d.h^=comb_hi[p];
                }
            }
            if(x.w[0]||x.w[1]||x.w[2]){++st.bad;continue;}
            for(int i=T.R;i<n_gen;++i)if(d.has(i))d.m|=1<<(i-T.R);
            if(!d.m||std::popcount(d.l)+std::popcount(d.h)<=std::popcount((unsigned)d.m))continue;
            rel.push_back(d);
        }
        if(!rel.empty()){
            // A sample of relations, all exact choices of cancelling output words
            // for each sampled singleton/pair. Each class sees a, b or a XOR b.
            int lim=std::min(12,(int)rel.size());
            for(int j=0;j<lim;++j)std::swap(rel[j],rel[j+rng.next_u32((uint32_t)rel.size()-j)]);
            bool wide=(n_gen==T.R+2 && rng.next_u32(4)!=0);
            int score=-1000000,ia=-1,ib=-1,expected=-1,paid=0;
            TW alpha=0,beta=0;
            for(int i=0;i<lim;++i)for(int j=-1;j<i;++j){
                const Rel &a=rel[i];const Rel b=j<0?Rel{0,0,-1,0}:rel[j];
                uint8_t c[R_MAX+2]; int active[R_MAX+2],na=0;
                struct Value{TW w;int n;};
                Value hist[4][R_MAX+3]={};int len[4]={};
                for(int l=0;l<n_gen;++l){
                    int g=(int)a.has(l)+2*(int)b.has(l);c[l]=(uint8_t)g;
                    if(!g)continue;
                    active[na++]=l;
                    TW w=l<T.R?T.w[l]:0;
                    int u=0;
                    while(u<len[g]&&hist[g][u].w!=w)++u;
                    if(u==len[g])hist[g][len[g]++]={w,0};
                    ++hist[g][u].n;
                }
                auto test=[&](TW x,TW y){
                    if(!x||(j>=0&&!y))return;
                    TW z[4]={0,x,y,(TW)(x^y)};
                    int cancel=0,aux=0;
                    for(int g=1;g<=3;++g)for(int k=0;k<len[g];++k)if(hist[g][k].w==z[g])cancel+=hist[g][k].n;
                    for(int p=T.R;p<n_gen;++p)aux+=z[c[p]]!=0;
                    int nr=T.R+na-cancel+1+(j>=0);
                    // Active rows replace only the original touched rows.
                    for(int l=0;l<na;++l)if(active[l]<T.R)--nr;
                    if(nr>T.R+2||nr>R_MAX)return;
                    int outside=std::popcount((unsigned)(a.m|b.m));
                    int merit=10000*(T.R-nr)+40*(j>=0)+28*outside+5*na+3*aux+(int)rng.next_u32(90);
                    if(wide && outside==2 && nr==T.R+2)merit+=13000;
                    if(merit>score){score=merit;ia=i;ib=j;alpha=x;beta=y;expected=nr;paid=outside;}
                };
                if(j<0){
                    for(int k=0;k<len[1];++k)test(hist[1][k].w,0);
                }else{
                    for(int x=1;x<4;++x)for(int y=x+1;y<4;++y)
                        for(int l=0;l<len[x];++l)for(int q=0;q<len[y];++q){
                            TW z[4]={};z[x]=hist[x][l].w;z[y]=hist[y][q].w;z[x^y]=z[x]^z[y];
                            test(z[1],z[2]);
                        }
                }
            }
            if(ia>=0){
                auto next=T;
                const Rel a=rel[ia],b=ib<0?Rel{0,0,-1,0}:rel[ib];
                uint16_t mix=0;
                for(int l=0;l<T.R;++l)if(a.has(l)||b.has(l))mix|=T.blk[l];
                auto shift=[&](int l)->TW{return (a.has(l)?alpha:0)^(b.has(l)?beta:0);};
                // Compact all zero words before charging the new columns.
                int wptr=0;
                for(int l=0;l<T.R;++l){
                    TW w=T.w[l]^shift(l);if(!w)continue;
                    next.u[wptr]=T.u[l];next.v[wptr]=T.v[l];next.w[wptr]=w;
                    next.uid[wptr]=T.uid[l];next.blk[wptr]=shift(l)?mix:T.blk[l];++wptr;
                }
                auto push=[&](uint16_t l,uint16_t r,TW w){
                    if(!w||wptr>=R_MAX)return;
                    next.u[wptr]=l;next.v[wptr]=r;next.w[wptr]=w;
                    next.uid[wptr]=next.next_uid++;next.blk[wptr]=mix;++wptr;
                };
                for(int l=T.R;l<n_gen;++l)push(gen_u[l],gen_v[l],shift(l));
                push(novel[a.idx].u,novel[a.idx].v,alpha);
                if(ib>=0)push(novel[b.idx].u,novel[b.idx].v,beta);
                if(wptr!=expected){++st.bad;return 0;}
                next.R=wptr;next.touch_count=next.touch_head=0;
                next.rebuild_eq();
                for(int l=wptr-1;l>=0&&l>=wptr-4;--l)next.mark_touched(l);
                if(!next.verify_invariants()||next.eval_table()!=T.eval_table()){++st.bad;return 0;}
                ++st.bridges[paid];st.joint+=(ib>=0);st.flat+=(expected==T.R);st.lowered+=(expected<T.R);
                int old=T.R;T=next; ++st.r1_exchanges;
                if(old>T.R)st.r1_drops+=(uint64_t)(old-T.R);
                return std::max(0,old-T.R);
            }
        }
    }

    // Evaluate novel rank-1 generators: check if ANY gives an instant rank drop (matching W in support),
    // otherwise pick a novel generator that creates NEW external U/V/W collisions or mixes blocks!
    int best_ni = -1, best_out_t = -1;
    int best_gain = -100000;
    uint64_t best_slo = 0, best_shi = 0;
    bool best_uses_aux = false;

    for (size_t ni = 0; ni < novel.size(); ++ni) {
        Vec144 v = pack_r1(novel[ni].u, novel[ni].v);
        uint64_t slo = 0, shi = 0;
        for (int p = 0; p < dim; ++p) {
            int c = piv_col[p];
            if ((v.w[c >> 6] >> (c & 63)) & 1ULL) {
                v.w[0] ^= rref[p].w[0]; v.w[1] ^= rref[p].w[1]; v.w[2] ^= rref[p].w[2];
                slo ^= comb_lo[p]; shi ^= comb_hi[p];
            }
        }
        if (v.w[0] || v.w[1] || v.w[2]) continue; // Numerical guard

        bool uses_aux = (n_gen > T.R) &&
            ((T.R < 64) ? (((slo >> T.R) & 1ULL) != 0) : (((shi >> (T.R - 64)) & 1ULL) != 0));

        if (!uses_aux) {
            // Exact same-rank basis exchange: novel = XOR_{s in supp} gen[s] (all s < T.R)!
            // Swapping out t_out in supp replaces term t_out by (novel.u, novel.v, w[t_out])
            // and XORs w[t_out] into all other s in supp!
            for (int t_out = 0; t_out < T.R; ++t_out) {
                bool in_s = (t_out < 64) ? (((slo >> t_out) & 1ULL) != 0) : (((shi >> (t_out - 64)) & 1ULL) != 0);
                if (!in_s) continue;
                TW wt = T.w[t_out];
                int cancels = 0;
                int w_colls = 0;
                uint16_t b_union = 0;
                for (int s = 0; s < T.R; ++s) {
                    if (s == t_out) continue;
                    bool is2 = (s < 64) ? (((slo >> s) & 1ULL) != 0) : (((shi >> (s - 64)) & 1ULL) != 0);
                    if (is2) {
                        b_union |= T.blk[s];
                        TW nw = (TW)(T.w[s] ^ wt);
                        if (nw == 0) ++cancels;
                        else if (count_eq_matches<TW, R_MAX / 64>(T.w, T.R, nw) > 0) ++w_colls;
                    }
                }
                int uv_colls = count_eq_matches<uint16_t, R_MAX / 64>(T.u, T.R, novel[ni].u)
                             + count_eq_matches<uint16_t, R_MAX / 64>(T.v, T.R, novel[ni].v);
                int gain = cancels * 1000 + w_colls * 20 + uv_colls * 15
                         + (std::popcount(b_union) >= 2 ? 30 : 0) + (int)rng.next_u32(10);
                if (gain > best_gain) {
                    best_gain = gain;
                    best_ni = (int)ni;
                    best_out_t = t_out;
                    best_slo = slo;
                    best_shi = shi;
                    best_uses_aux = false;
                }
            }
        }
    }

    if (best_ni < 0 || best_out_t < 0 || best_uses_aux) return 0;

    // Execute exact basis exchange!
    const int t_out = best_out_t;
    const TW wt = T.w[t_out];
    uint16_t bmix = T.blk[t_out];
    for (int s = 0; s < T.R; ++s) {
        if (s == t_out) continue;
        bool is2 = (s < 64) ? (((best_slo >> s) & 1ULL) != 0) : (((best_shi >> (s - 64)) & 1ULL) != 0);
        if (is2) {
            bmix |= T.blk[s];
            T.hash_remove(s);
            T.w[s] ^= wt;
            T.blk[s] |= T.blk[t_out];
            T.hash_add(s);
            T.update_single_mode(2, s);
        }
    }
    T.hash_remove(t_out);
    T.u[t_out] = novel[(size_t)best_ni].u;
    T.v[t_out] = novel[(size_t)best_ni].v;
    T.blk[t_out] = bmix;
    T.hash_add(t_out);
    T.update_single_mode(0, t_out);
    T.update_single_mode(1, t_out);
    ++st.r1_exchanges;

    int drops = T.reduce_tier0();
    if (drops > 0) st.r1_drops += (uint64_t)drops;
    return drops;
}

// ============================================================================
// Z2-Swap Symmetric Representation WITH Exact W-Bucket Congruence Factorization!
// ============================================================================
template <typename TU, typename TW, int R_MAX>
struct SymTensorGF2 {
    int seed_family=0;
    struct SelfTerm { TU u; TW w; };
    struct PairTerm { TU a, b; TW w; };

    std::vector<SelfTerm> selfs;
    std::vector<PairTerm> pairs;

    inline int rank() const noexcept { return (int)selfs.size() + 2 * (int)pairs.size(); }

    bool try_from_tensor(const TensorGF2<TU, TU, TW, R_MAX>& T) {
        seed_family=T.fam_id;
        selfs.clear(); pairs.clear();
        std::vector<bool> used((size_t)T.R, false);
        for (int i = 0; i < T.R; ++i) {
            if (used[i]) continue;
            if (T.u[i] == T.v[i]) {
                selfs.push_back({T.u[i], T.w[i]});
                used[i] = true;
            } else {
                int match = -1;
                for (int j = i + 1; j < T.R; ++j)
                    if (!used[j] && T.u[j] == T.v[i] && T.v[j] == T.u[i] && T.w[j] == T.w[i]) { match = j; break; }
                if (match < 0) return false;
                pairs.push_back({std::min(T.u[i], T.v[i]), std::max(T.u[i], T.v[i]), T.w[i]});
                used[i] = true; used[match] = true;
            }
        }
        return true;
    }

    template <typename TTensor>
    bool to_tensor(TTensor& out, int nx, int ny, int nz) const {
        if (rank() > R_MAX) return false;
        out = TTensor{};
        out.fam_id=seed_family;
        out.nx = nx; out.ny = ny; out.nz = nz; out.R = 0;
        for (const auto& s : selfs) {
            out.u[out.R] = s.u; out.v[out.R] = s.u; out.w[out.R] = s.w; ++out.R;
        }
        for (const auto& p : pairs) {
            out.u[out.R] = p.a; out.v[out.R] = p.b; out.w[out.R] = p.w; ++out.R;
            out.u[out.R] = p.b; out.v[out.R] = p.a; out.w[out.R] = p.w; ++out.R;
        }
        out.detect_initial_blocks();
        out.rebuild_eq();
        return true;
    }

    // EXACT GF(2) Symmetric Congruence Elimination on every W-bucket (Albert / Dickson form)!
    // Reduces ANY symmetric or alternating matrix M_w of cost m to exact cost = rank(M_w)!
    int reduce_sym_w_buckets(int nx, WorkerStats* st = nullptr) {
        int total_drops = 0;
        std::unordered_map<TW, std::pair<std::vector<int>, std::vector<int>>> buckets;
        for (int i = 0; i < (int)selfs.size(); ++i) buckets[selfs[i].w].first.push_back(i);
        for (int i = 0; i < (int)pairs.size(); ++i) buckets[pairs[i].w].second.push_back(i);

        bool any_reduced = false;
        std::vector<bool> del_s(selfs.size(), false), del_p(pairs.size(), false);
        std::vector<SelfTerm> add_s;
        std::vector<PairTerm> add_p;

        for (const auto& [ww, idxs] : buckets) {
            const auto& si = idxs.first;
            const auto& pi = idxs.second;
            int old_cost = (int)si.size() + 2 * (int)pi.size();
            if (old_cost < 2) continue;
            if (si.size() + pi.size() < 2) continue;

            // Build symmetric nx x nx binary matrix M_w
            uint32_t M[32] = {};
            for (int idx : si) {
                uint32_t u = (uint32_t)selfs[idx].u;
                uint32_t um = u;
                while (um) { int r = std::countr_zero(um); um &= um - 1U; M[r] ^= u; }
            }
            for (int idx : pi) {
                uint32_t a = (uint32_t)pairs[idx].a, b = (uint32_t)pairs[idx].b;
                uint32_t am = a, bm = b;
                while (am) { int r = std::countr_zero(am); am &= am - 1U; M[r] ^= b; }
                while (bm) { int r = std::countr_zero(bm); bm &= bm - 1U; M[r] ^= a; }
            }

            // Symmetric congruence elimination: exact rank(M_w) self + hyperbolic pairs!
            std::vector<SelfTerm> ns;
            std::vector<PairTerm> np;
            while (true) {
                int diag_p = -1;
                for (int r = 0; r < nx; ++r) {
                    if ((M[r] >> r) & 1U) { diag_p = r; break; }
                }
                if (diag_p >= 0) {
                    uint32_t row = M[diag_p];
                    ns.push_back({(TU)row, ww});
                    uint32_t rm = row;
                    while (rm) { int r = std::countr_zero(rm); rm &= rm - 1U; M[r] ^= row; }
                } else {
                    // Alternating: find first off-diagonal M[p][q] == 1
                    int p = -1, q = -1;
                    for (int r = 0; r < nx && p < 0; ++r) {
                        if (M[r]) { p = r; q = std::countr_zero(M[r]); }
                    }
                    if (p < 0) break;
                    uint32_t rp = M[p], rq = M[q];
                    np.push_back({(TU)std::min(rp, rq), (TU)std::max(rp, rq), ww});
                    uint32_t pm = rp, qm = rq;
                    while (pm) { int r = std::countr_zero(pm); pm &= pm - 1U; M[r] ^= rq; }
                    while (qm) { int r = std::countr_zero(qm); qm &= qm - 1U; M[r] ^= rp; }
                }
            }

            int new_cost = (int)ns.size() + 2 * (int)np.size();
            if (new_cost < old_cost) {
                for (int idx : si) del_s[idx] = true;
                for (int idx : pi) del_p[idx] = true;
                for (const auto& x : ns) add_s.push_back(x);
                for (const auto& x : np) add_p.push_back(x);
                total_drops += (old_cost - new_cost);
                any_reduced = true;
                if (st) st->sym_w_fact += (uint64_t)(old_cost - new_cost);
            }
        }

        if (any_reduced) {
            std::vector<SelfTerm> ns_all;
            ns_all.reserve(selfs.size() + add_s.size());
            for (size_t i = 0; i < selfs.size(); ++i) if (!del_s[i]) ns_all.push_back(selfs[i]);
            for (const auto& x : add_s) ns_all.push_back(x);
            selfs.swap(ns_all);

            std::vector<PairTerm> np_all;
            np_all.reserve(pairs.size() + add_p.size());
            for (size_t i = 0; i < pairs.size(); ++i) if (!del_p[i]) np_all.push_back(pairs[i]);
            for (const auto& x : add_p) np_all.push_back(x);
            pairs.swap(np_all);
        }
        return total_drops;
    }

    int reduce_sym(int nx, WorkerStats* st = nullptr) {
        int drops = 0;
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 0; i < selfs.size(); ) {
                if (selfs[i].u == 0 || selfs[i].w == 0) {
                    selfs[i] = selfs.back(); selfs.pop_back(); ++drops; changed = true;
                } else ++i;
            }
            for (size_t i = 0; i < pairs.size(); ) {
                if (pairs[i].a == 0 || pairs[i].b == 0 || pairs[i].w == 0 || pairs[i].a == pairs[i].b) {
                    pairs[i] = pairs.back(); pairs.pop_back(); drops += 2; changed = true;
                } else {
                    if (pairs[i].a > pairs[i].b) std::swap(pairs[i].a, pairs[i].b);
                    ++i;
                }
            }
            for (size_t i = 0; i < selfs.size() && !changed; ++i)
                for (size_t j = i + 1; j < selfs.size(); ++j)
                    if (selfs[i].u == selfs[j].u) {
                        selfs[i].w ^= selfs[j].w; selfs[j] = selfs.back(); selfs.pop_back();
                        ++drops; changed = true; break;
                    }
            if (changed) continue;
            for (size_t i = 0; i < pairs.size() && !changed; ++i)
                for (size_t j = i + 1; j < pairs.size(); ++j)
                    if (pairs[i].a == pairs[j].a && pairs[i].b == pairs[j].b) {
                        pairs[i].w ^= pairs[j].w; pairs[j] = pairs.back(); pairs.pop_back();
                        drops += 2; changed = true; break;
                    }
            if (changed) continue;
            // Exact general W-bucket congruence factorization (covers 3->2 self->pair, alternating, AND all k->r!)
            int dw = reduce_sym_w_buckets(nx, st);
            if (dw > 0) { drops += dw; changed = true; }
        }
        return drops;
    }

    bool step_sym(Rng& rng, int max_rank) {
        int rtype = (int)rng.next_u32(100);
        const int np = (int)pairs.size();
        const int ns = (int)selfs.size();

        if (rtype < 35 && np >= 2) {
            struct PCand { uint8_t i, e1, j, e2; };
            PCand cands[256];
            int nc = 0;
            for (int i = 0; i < np && nc < 252; ++i)
                for (int j = i + 1; j < np && nc < 252; ++j) {
                    if (pairs[i].a == pairs[j].a) cands[nc++] = {(uint8_t)i, 0, (uint8_t)j, 0};
                    if (pairs[i].a == pairs[j].b) cands[nc++] = {(uint8_t)i, 0, (uint8_t)j, 1};
                    if (pairs[i].b == pairs[j].a) cands[nc++] = {(uint8_t)i, 1, (uint8_t)j, 0};
                    if (pairs[i].b == pairs[j].b) cands[nc++] = {(uint8_t)i, 1, (uint8_t)j, 1};
                }
            if (nc > 0) {
                PCand c = cands[rng.next_u32((uint32_t)nc)];
                int i = c.i, e1 = c.e1, j = c.j, e2 = c.e2;
                if (rng.next() & 1ULL) { std::swap(i, j); std::swap(e1, e2); }
                TU u0 = (e1 == 0) ? pairs[i].a : pairs[i].b;
                TU v1 = (e1 == 0) ? pairs[i].b : pairs[i].a;
                TU v2 = (e2 == 0) ? pairs[j].b : pairs[j].a;
                TW w1 = pairs[i].w, w2 = pairs[j].w;
                TU nv1 = (TU)(v1 ^ v2);
                pairs[i] = {std::min(u0, nv1), std::max(u0, nv1), w1};
                pairs[j] = {std::min(u0, v2), std::max(u0, v2), (TW)(w1 ^ w2)};
                return true;
            }
        }
        if (rtype < 55 && np >= 2) {
            uint16_t cands[256];
            int nc = 0;
            for (int i = 0; i < np && nc < 256; ++i)
                for (int j = i + 1; j < np && nc < 256; ++j)
                    if (pairs[i].w == pairs[j].w) cands[nc++] = (uint16_t)((i << 8) | j);
            if (nc > 0) {
                uint16_t pk = cands[rng.next_u32((uint32_t)nc)];
                int i = pk >> 8, j = pk & 0xFF;
                TU u1 = pairs[i].a, v1 = pairs[i].b, u2 = pairs[j].a, v2 = pairs[j].b;
                if (rng.next() & 1ULL) std::swap(u1, v1);
                if (rng.next() & 1ULL) std::swap(u2, v2);
                TW ww = pairs[i].w;
                TU nu = (TU)(u1 ^ u2), nv = (TU)(v1 ^ v2);
                pairs[i] = {std::min(nu, v1), std::max(nu, v1), ww};
                pairs[j] = {std::min(u2, nv), std::max(u2, nv), ww};
                return true;
            }
        }
        if (rtype < 80 && ns > 0 && np > 0) {
            uint16_t cands[256];
            int nc = 0;
            for (int si = 0; si < ns && nc < 256; ++si)
                for (int pi = 0; pi < np && nc < 256; ++pi)
                    if (pairs[pi].a == selfs[si].u || pairs[pi].b == selfs[si].u)
                        cands[nc++] = (uint16_t)((si << 8) | pi);
            if (nc > 0) {
                uint16_t pk = cands[rng.next_u32((uint32_t)nc)];
                int si = pk >> 8, pi = pk & 0xFF;
                TU u0 = selfs[si].u;
                TU v0 = (pairs[pi].a == u0) ? pairs[pi].b : pairs[pi].a;
                TW w1 = selfs[si].w, w2 = pairs[pi].w;
                selfs[si].w = (TW)(w1 ^ w2);
                pairs[pi] = pairs.back(); pairs.pop_back();
                selfs.push_back({(TU)(u0 ^ v0), w2});
                selfs.push_back({v0, w2});
                return true;
            }
        }
        if (rtype < 90 && ns >= 3) {
            for (int attempt = 0; attempt < 24; ++attempt) {
                int i = (int)rng.next_u32((uint32_t)ns);
                int j = (int)rng.next_u32((uint32_t)ns);
                if (i == j || selfs[i].w != selfs[j].w) continue;
                TU u12 = (TU)(selfs[i].u ^ selfs[j].u);
                for (int k = 0; k < ns; ++k) {
                    if (k == i || k == j) continue;
                    if (selfs[k].u == u12) {
                        TU a = std::min(selfs[i].u, selfs[j].u), b = std::max(selfs[i].u, selfs[j].u);
                        TW w = selfs[i].w;
                        selfs[k].w ^= w;
                        int hi = std::max(i, j), lo = std::min(i, j);
                        selfs.erase(selfs.begin() + hi);
                        selfs.erase(selfs.begin() + lo);
                        pairs.push_back({a, b, w});
                        return true;
                    }
                }
            }
        }
        if (rank() + 1 <= max_rank) {
            if (!pairs.empty() && (rng.next() & 1ULL)) {
                int pi = (int)rng.next_u32((uint32_t)pairs.size());
                TU a = pairs[pi].a, b = pairs[pi].b; TW ww = pairs[pi].w;
                pairs[pi] = pairs.back(); pairs.pop_back();
                selfs.push_back({a, ww}); selfs.push_back({b, ww}); selfs.push_back({(TU)(a ^ b), ww});
                return true;
            }
            if (ns >= 2) {
                for (int attempt = 0; attempt < 16; ++attempt) {
                    int i = (int)rng.next_u32((uint32_t)ns);
                    int j = (int)rng.next_u32((uint32_t)ns);
                    if (i != j && selfs[i].w == selfs[j].w) {
                        TU a = std::min(selfs[i].u, selfs[j].u), b = std::max(selfs[i].u, selfs[j].u);
                        TW ww = selfs[i].w;
                        int hi = std::max(i, j), lo = std::min(i, j);
                        selfs.erase(selfs.begin() + hi); selfs.erase(selfs.begin() + lo);
                        selfs.push_back({(TU)(a ^ b), ww});
                        pairs.push_back({a, b, ww});
                        return true;
                    }
                }
            }
        }
        if (rank() + 2 <= max_rank && ns >= 2) {
            int i = (int)rng.next_u32((uint32_t)ns);
            int j = (int)rng.next_u32((uint32_t)(ns - 1));
            if (j >= i) ++j;
            TU u1 = selfs[i].u, u2 = selfs[j].u; TW w1 = selfs[i].w, w2 = selfs[j].w;
            selfs[i].w = (TW)(w1 ^ w2);
            selfs[j].u = (TU)(u1 ^ u2);
            pairs.push_back({std::min(u1, u2), std::max(u1, u2), w2});
            return true;
        }
        return false;
    }
};

// ============================================================================
// Hardened File I/O (Strict Range, Dimension, and Persistence Checks!)
// ============================================================================
template <typename TU, typename TV, typename TW, int R_MAX>
static bool load_scheme_file(const fs::path& path, TensorGF2<TU, TV, TW, R_MAX>& out, int fam_id = 0) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    int nx = 0, ny = 0, nz = 0, r = 0;
    if (!(ifs >> nx >> ny >> nz >> r)) return false;
    if (nx <= 0 || ny <= 0 || nz <= 0 || r <= 0 || r > R_MAX) return false;
    if (nx > (int)(sizeof(TU) * 8) || ny > (int)(sizeof(TV) * 8) || nz > (int)(sizeof(TW) * 8)) return false;

    const uint64_t max_u = (nx == 64) ? ~0ULL : ((1ULL << nx) - 1ULL);
    const uint64_t max_v = (ny == 64) ? ~0ULL : ((1ULL << ny) - 1ULL);
    const uint64_t max_w = (nz == 64) ? ~0ULL : ((1ULL << nz) - 1ULL);

    out = TensorGF2<TU, TV, TW, R_MAX>{};
    out.nx = nx; out.ny = ny; out.nz = nz; out.R = r; out.fam_id = fam_id;
    for (int i = 0; i < r; ++i) {
        int64_t su = -1, sv = -1, sw = -1;
        if (!(ifs >> su >> sv >> sw)) return false;
        if (su <= 0 || sv <= 0 || sw <= 0) return false;
        uint64_t uu = (uint64_t)su, vv = (uint64_t)sv, ww = (uint64_t)sw;
        if (uu > max_u || vv > max_v || ww > max_w) return false;
        out.u[i] = (TU)uu; out.v[i] = (TV)vv; out.w[i] = (TW)ww;
    }
    out.detect_initial_blocks();
    out.rebuild_eq();
    return true;
}

template <typename TU, typename TV, typename TW, int R_MAX>
static bool save_scheme_file(const fs::path& path, const TensorGF2<TU, TV, TW, R_MAX>& T) {
    fs::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) return false;
        ofs << T.nx << " " << T.ny << " " << T.nz << " " << T.R << "\n";
        for (int i = 0; i < T.R; ++i)
            ofs << (uint64_t)T.u[i] << " " << (uint64_t)T.v[i] << " " << (uint64_t)T.w[i] << "\n";
        ofs.flush();
        if (!ofs.good()) return false;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(path, ec);
        ec.clear();
        fs::rename(tmp, path, ec);
    }
    return !ec;
}

// ============================================================================
// P0.4: Rank-Stratified + Family-Protected Archive (Lock-Outside-Rebuild!)
// ============================================================================
template <typename TU, typename TV, typename TW, int R_MAX>
struct CompactScheme {
    int R = 0;
    int fam_id = 0;
    int mixed_terms = 0;
    uint32_t visits = 0;
    Hash128 h = {0, 0};
    std::vector<TU> u;
    std::vector<TV> v;
    std::vector<TW> w;
    std::vector<uint16_t> blk;

    void from_tensor(const TensorGF2<TU, TV, TW, R_MAX>& T) {
        R = T.R;
        fam_id = T.fam_id;
        mixed_terms = T.count_mixed_terms();
        h = T.h;
        visits = 0;
        u.assign(T.u, T.u + T.R);
        v.assign(T.v, T.v + T.R);
        w.assign(T.w, T.w + T.R);
        blk.assign(T.blk, T.blk + T.R);
    }

    void to_tensor(TensorGF2<TU, TV, TW, R_MAX>& T, int nx, int ny, int nz) const {
        T = TensorGF2<TU, TV, TW, R_MAX>{};
        T.nx = nx; T.ny = ny; T.nz = nz; T.R = R; T.fam_id = fam_id;
        T.next_uid = 1;
        for (int i = 0; i < R; ++i) {
            T.u[i] = u[i]; T.v[i] = v[i]; T.w[i] = w[i];
            T.blk[i] = (i < (int)blk.size()) ? blk[i] : 1U;
            T.uid[i] = T.next_uid++;
        }
        T.rebuild_eq();
    }
};

template <typename TU, typename TV, typename TW, int R_MAX>
struct SearchCoordinator {
    using TensorT = TensorGF2<TU, TV, TW, R_MAX>;
    using CompactT = CompactScheme<TU, TV, TW, R_MAX>;

    std::string target_name;
    fs::path out_dir;
    int nx = 0, ny = 0, nz = 0;
    bool is_symmetric_target = false;
    std::vector<TW> ref_table;

    std::mutex mtx;
    // 5 independent strata:
    //   0: R == best (cap 1536)
    //   1: R == best + 1 (cap 768)
    //   2: R == best + 2 (cap 640)
    //   3: R in [best+3 .. best+8] (cap 640)
    //   4: Family-protected lineages (cap 512, keeps non-baseline seeds alive!)
    std::array<std::vector<CompactT>, 5> strata;
    std::array<size_t, 5> caps = {1536, 768, 640, 640, 512};
    std::vector<CompactT> original_seeds;
    std::vector<CompactT> sym_seeds;
    std::unordered_set<Hash128, Hash128Hasher> seen;

    std::atomic<uint64_t> refreshed{0};
    uint64_t base_qualified=0,base_outside=0,base_deep=0;
    int max_outside=0;
    std::atomic<int> best_rank{999999};
    std::atomic<uint64_t> cross_block_base_elites{0};
    std::atomic<bool> stop_flag{false};
    std::chrono::steady_clock::time_point t_start;

    void set_pool_scale(size_t total_cap) {
        if (total_cap < 512) total_cap = 512;
        caps[0] = (total_cap * 38) / 100;
        caps[1] = (total_cap * 19) / 100;
        caps[2] = (total_cap * 15) / 100;
        caps[3] = (total_cap * 15) / 100;
        caps[4] = total_cap - (caps[0] + caps[1] + caps[2] + caps[3]);
    }

    size_t total_pool_size() {
        std::lock_guard<std::mutex> lk(mtx);
        size_t s = 0;
        for (const auto& v : strata) s += v.size();
        return s;
    }

    bool try_submit(const TensorT& cand, const char* source_tag, bool family_protected = false) {
        const int r = cand.R;
        const int cur_best_fast = best_rank.load(std::memory_order_relaxed);
        if (!family_protected && r > cur_best_fast + 8) return false;

        // Build compact copy OUTSIDE lock!
        CompactT cs;
        cs.from_tensor(cand);
        if constexpr(sizeof(TU)==2 && sizeof(TV)==2){
            if(nx==12 && ny==12)
                cs.mixed_terms=geom37::distance(cand.fam_id,r,cand.u,cand.v);
        }

        // If potential NEW RECORD, exhaustively verify OUTSIDE lock before acquiring lock!
        bool verified_record = false;
        if (r < cur_best_fast) {
            auto tab = cand.eval_table();
            if (tab != ref_table) {
                std::cerr << "[CRITICAL] Rejected corrupted candidate from " << source_tag
                          << " (R=" << r << ")\n";
                return false;
            }
            verified_record = true;
        }

        std::lock_guard<std::mutex> lk(mtx);
        int cur_best = best_rank.load(std::memory_order_relaxed);
        if (r < cur_best) {
            if (!verified_record) {
                auto tab = cand.eval_table();
                if (tab != ref_table) return false;
            }
            fs::path save_path = out_dir / ("best_" + target_name + "_R" + std::to_string(r) + ".txt");
            if (!save_scheme_file(save_path, cand)) {
                std::cerr << "[CRITICAL] Failed to persist new record to " << save_path.string() << "\n";
                return false;
            }
            best_rank.store(r, std::memory_order_relaxed);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::cout << "[NEW RECORD][" << std::fixed << std::setprecision(2) << dt << "s] "
                      << target_name << " R=" << r << " (" << source_tag
                      << ", mixed=" << cs.mixed_terms
                      << ") VERIFIED 100% EXHAUSTIVE -> " << save_path.string() << std::endl;
            // Re-bucket existing strata around new record
            std::array<std::vector<CompactT>, 5> next_s;
            next_s[4] = std::move(strata[4]);
            for (int si = 0; si < 4; ++si) {
                for (auto& e : strata[si]) {
                    int diff = e.R - r;
                    int dst = (diff <= 0) ? 0 : (diff == 1 ? 1 : (diff == 2 ? 2 : (diff <= 8 ? 3 : -1)));
                    if (dst >= 0 && next_s[dst].size() < caps[dst]) next_s[dst].push_back(std::move(e));
                }
            }
            strata = std::move(next_s);
            cur_best = r;
        }

        if (seen.find(cs.h) != seen.end()) return false;
        int diff = r - cur_best;
        int dst = family_protected ? 4 : (diff <= 0 ? 0 : (diff == 1 ? 1 : (diff == 2 ? 2 : (diff <= 8 ? 3 : -1))));
        if (dst < 0) return false;

        auto& bucket = strata[dst];
        bool admitted = false;
        if (bucket.size() < caps[dst]) {
            bucket.push_back(std::move(cs));
            admitted = true;
        } else {
            // Prefer keeping cross-block mixed & least-visited entries!
            size_t victim = 0;
            for (size_t i = 1; i < bucket.size(); ++i) {
                const auto& a = bucket[i];
                const auto& b = bucket[victim];
                if (a.R > b.R ||
                    (a.R == b.R && a.mixed_terms < b.mixed_terms) ||
                    (a.R == b.R && a.mixed_terms == b.mixed_terms && a.visits > b.visits)) {
                    victim = i;
                }
            }
            if (cs.R < bucket[victim].R ||
                (cs.R == bucket[victim].R && cs.mixed_terms > bucket[victim].mixed_terms) ||
                (cs.R == bucket[victim].R && bucket[victim].visits >= 2)) {
                bucket[victim] = std::move(cs);
                admitted = true;
            }
        }

        if (admitted) {
            if (seen.size() > 200000) {
                seen.clear();
                for (const auto& b : strata) for (const auto& e : b) seen.insert(e.h);
            }
            seen.insert(cand.h);
            if(nx==12 && ny==12 && dst==0){
                ++base_qualified;
                if(cs.mixed_terms)++base_outside;
                if(cs.mixed_terms>=2)++base_deep;
                max_outside=std::max(max_outside,cs.mixed_terms);
            }
            if (dst == 0 && cand.count_mixed_terms() >= 4) {
                cross_block_base_elites.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return admitted;
    }

    // Copy ONLY CompactScheme under lock, rebuild TensorT OUTSIDE lock!
    void sample_scheme(TensorT& out, Rng& rng, int preferred_stratum = -1) {
        CompactT picked;
        {
            std::lock_guard<std::mutex> lk(mtx);
            int st_idx = preferred_stratum;
            if (st_idx < 0 || st_idx >= 5 || strata[st_idx].empty()) {
                // Stratified sampling probabilities: 40% Best, 20% +1, 15% +2, 15% +3..8, 10% Family
                int p = (int)rng.next_u32(100);
                if (p < 40) st_idx = 0;
                else if (p < 60) st_idx = 1;
                else if (p < 75) st_idx = 2;
                else if (p < 90) st_idx = 3;
                else st_idx = 4;
            }
            if (strata[st_idx].empty()) {
                st_idx = 0;
                for (int k = 0; k < 5; ++k) if (!strata[k].empty()) { st_idx = k; break; }
            }
            auto& bucket = strata[st_idx];
            if (bucket.empty()) {
                picked = original_seeds[rng.next_u32((uint32_t)original_seeds.size())];
            } else {
                // 3-way tournament favoring cross-block mixed & least-visited (NOT suppressing non-best!)
                size_t best_i = rng.next_u32((uint32_t)bucket.size());
                for (int k = 1; k < 3; ++k) {
                    size_t idx = rng.next_u32((uint32_t)bucket.size());
                    if (bucket[idx].visits < bucket[best_i].visits ||
                        (bucket[idx].visits == bucket[best_i].visits &&
                         bucket[idx].mixed_terms > bucket[best_i].mixed_terms)) {
                        best_i = idx;
                    }
                }
                bucket[best_i].visits++;
                picked = bucket[best_i];
            }
        }
        // Rebuild eq masks completely OUTSIDE mutex!
        picked.to_tensor(out, nx, ny, nz);
        if constexpr(sizeof(TU)==2 && sizeof(TV)==2){
            if(nx==12 && ny==12 && geom37::refresh(out.fam_id,out.R,out.u,out.v,out.blk))
                refreshed.fetch_add(1,std::memory_order_relaxed);
        }
    }

    bool sample_symmetric(SymTensorGF2<TU, TW, R_MAX>& out_sym, Rng& rng) {
        if constexpr (!std::is_same_v<TU, TV>) {
            return false;
        } else {
            CompactT picked;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (sym_seeds.empty()) return false;
                picked = sym_seeds[rng.next_u32((uint32_t)sym_seeds.size())];
            }
            TensorT tmp;
            picked.to_tensor(tmp, nx, ny, nz);
            return out_sym.try_from_tensor(tmp);
        }
    }
};

// ============================================================================
// Worker Thread Portfolio (Corrected State Machine + R1-Span + Symmetric)
// ============================================================================

using Terms37 = std::array<windows37::Term,192>;
using Table37 = std::array<uint64_t,576>;
static Table37 eval37(const Terms37& v,int n){
    Table37 s{};
    for(int r=0;r<n;++r){
        for(uint64_t u=v[r].m[0];u;u&=u-1)
            for(uint64_t y=v[r].m[1];y;y&=y-1)
                s[24*std::countr_zero(u)+std::countr_zero(y)]^=v[r].m[2];
    }
    return s;
}
static std::vector<Terms37> read_lifts37(){
    std::ifstream f("results/universal_bank.dat");
    int n=0;if(!(f>>n)||n!=50)return {};
    std::vector<Terms37> sets(n);
    Table37 ref{};
    for(int i=0;i<n;++i){
        for(int j=0;j<166;++j){
            auto& e=sets[i][j].m;
            if(!(f>>e[0]>>e[1]>>e[2]))return {};
            if(!e[0]||!e[1]||!e[2]||(e[0]>>24)||(e[1]>>24)||(e[2]>>60))return {};
        }
        auto t=eval37(sets[i],166);
        if(i==0)ref=t;
        if(t!=ref)return {};
    }
    return sets;
}
static int try37(Terms37& v,int n,Rng& rng,windows37::Stats& st){
    int idx[16]={};
    int k=10+(int)rng.next_u32(5);
    if(k>n)return n;
    ++st.width[k-10];
    windows37::select(v.data(),n,k,idx,rng.next()|1ULL);
    windows37::Term sub[16],out[16];bool picked[192]={};
    for(int i=0;i<k;++i){
        if(idx[i]<0||idx[i]>=n||picked[idx[i]]){++st.invalid;return n;}
        picked[idx[i]]=true;sub[i]=v[idx[i]];
    }
    auto old_skips=st.skipped;
    int r=windows37::reduce(sub,k,out,st,30000);
    // A wide window often misses the exact solver's dimension budget. Preserve
    // order and try successively shorter prefixes until one fits, down to ten.
    while(r<0 && st.skipped!=old_skips && k>10){
        old_skips=st.skipped;
        picked[idx[--k]]=false;
        ++st.width[k-10];
        r=windows37::reduce(sub,k,out,st,30000);
    }
    if(r<0)return n;
    if(r>=k){++st.invalid;return n;}
    Terms37 next{};
    int p=0;for(int j=0;j<n;++j)if(!picked[j])next[p++]=v[j];
    for(int j=0;j<r;++j)next[p++]=out[j];
    if(eval37(next,p)!=eval37(v,n)){++st.invalid;return n;}
    v=next;return p;
}
// One worker shares the existing ten-worker budget. Do not mix 60-bit lifts into standard archives.
template<typename TU,typename TV,typename TW,int R_MAX>
static void bounded_worker(SearchCoordinator<TU,TV,TW,R_MAX>& coord,Rng& rng,WorkerStats& st){
    auto lifts=read_lifts37();auto& fail=st.bad;
    if(lifts.empty()){++fail;return;}
    const auto ref=eval37(lifts[0],166);
    windows37::Stats a;
    TensorGF2<TU,TV,TW,R_MAX> cur;
    auto emit=[&](){
        std::cout<<"[BOUNDED] trials="<<a.trials<<" local="<<a.local<<" universal="<<a.universal
                 <<" eligible="<<a.eligible<<" nodes="<<a.nodes<<" solved="<<a.solved[0]<<","<<a.solved[1]<<","<<a.solved[2]
                 <<" shorter="<<a.changes<<" lift_shorter="<<a.unisolves<<" excluded="<<a.proved
                 <<" capped="<<a.blocked<<" skipped="<<a.skipped<<" k="<<a.width[0]<<","<<a.width[1]<<","<<a.width[2]<<","<<a.width[3]<<","<<a.width[4]
                 <<" invalid="<<a.invalid<<std::endl;
    };
    auto next=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    while(!coord.stop_flag.load(std::memory_order_relaxed)){
        if(std::chrono::steady_clock::now()>=next){
            emit();next=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        }
        // Try the same quotient selector on a physically transportable 60-bit lift.
        if(rng.next_u32(5)==0){
            ++a.universal;
            auto v=lifts[rng.next_u32((uint32_t)lifts.size())];
            int n=try37(v,166,rng,a);
            if(n<166){
                if(eval37(v,n)!=ref){++a.invalid;break;}
                ++a.unisolves;
                auto dest=coord.out_dir/("lift_R"+std::to_string(n)+".txt");
                if(!fs::exists(dest)){
                    auto tmp=dest;tmp+=".tmp";
                    std::ofstream f(tmp);
                    for(int i=0;i<n;++i)f<<v[i].m[0]<<' '<<v[i].m[1]<<' '<<v[i].m[2]<<'\n';
                    f.close();if(!f){++a.invalid;break;}
                    fs::rename(tmp,dest);
                    std::cout<<"[LIFT] R="<<n<<std::endl;
                }
            }
        }else{
            int tier=rng.next_u32(10)<6?0:-1;
            coord.sample_scheme(cur,rng,tier);
            Terms37 v{};
            for(int j=0;j<cur.R;++j)v[j]={{cur.u[j],cur.v[j],cur.w[j]}};
            ++a.local;
            int n=try37(v,cur.R,rng,a);
            if(n<cur.R){
                for(int j=0;j<n;++j){cur.u[j]=(TU)v[j].m[0];cur.v[j]=(TV)v[j].m[1];cur.w[j]=(TW)v[j].m[2];}
                cur.R=n;cur.touch_count=cur.touch_head=0;
                cur.detect_initial_blocks();cur.rebuild_eq();
                if(cur.eval_table()!=coord.ref_table||!cur.verify_invariants()){++a.invalid;break;}
                ++a.changes;
                coord.try_submit(cur,"coset_window");
            }
        }
        if(a.invalid)break;
    }
    emit();fail+=a.invalid;
}
template <typename TU, typename TV, typename TW, int R_MAX>
static void run_worker(
    int tid,
    SearchCoordinator<TU, TV, TW, R_MAX>& coord,
    uint64_t base_seed,
    WorkerStats& st)
{
    using TensorT = TensorGF2<TU, TV, TW, R_MAX>;
    using CompactT = CompactScheme<TU, TV, TW, R_MAX>;
    set_low_priority();
    Rng rng(base_seed ^ splitmix64((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL));
    if(tid==9){bounded_worker(coord,rng,st);return;}
    const int role=(tid==8 && coord.nx==12)?7:tid%8;

    // ------------------------------------------------------------------------
    // Role 6 (symmetric targets): Dedicated Z2-Swap Symmetric Worker
    //   WITH Exact W-Bucket Congruence Factorization & Odd-Rank Telemetry!
    // ------------------------------------------------------------------------
    if constexpr (std::is_same_v<TU, TV>) {
        if (role == 6 && coord.is_symmetric_target) {
            SymTensorGF2<TU, TW, R_MAX> sym;
            if (coord.sample_symmetric(sym, rng)) {
                TensorT exported;
                while (!coord.stop_flag.load(std::memory_order_relaxed)) {
                    int b = coord.best_rank.load(std::memory_order_relaxed);
                    int max_r = std::min(R_MAX - 4, b + 5);
                    for (int step = 0; step < 6000 && !coord.stop_flag.load(std::memory_order_relaxed); ++step) {
                        if (!sym.step_sym(rng, max_r)) break;
                        ++st.sym_moves;
                        int d = sym.reduce_sym(coord.nx, &st);
                        if (d) st.red_t0 += (uint64_t)d;
                        if (sym.rank() & 1) ++st.sym_odd_visits;
                        if (sym.rank() <= b) {
                            if (sym.to_tensor(exported, coord.nx, coord.ny, coord.nz)) {
                                exported.full_deep_reduce(st, rng, 6, 8);
                                coord.try_submit(exported, "sym_worker");
                                b = coord.best_rank.load(std::memory_order_relaxed);
                                max_r = std::min(R_MAX - 4, b + 5);
                            }
                        }
                    }
                    coord.sample_symmetric(sym, rng);
                }
                return;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Role 7 (12x12 targets: mul12 & wr12): Global Rank-1 Span Completion &
    //   Equal-Rank Basis Exchange Worker (P1.2 — GPT 6.3 Astra Max's #1 addition!)
    // ------------------------------------------------------------------------
    if constexpr (std::is_same_v<TU, uint16_t> && std::is_same_v<TV, uint16_t>) {
        if (role == 7 && coord.nx == 12 && coord.ny == 12) {
            TensorT cur;
            while (!coord.stop_flag.load(std::memory_order_relaxed)) {
                int strat = (rng.next_u32(100) < 60) ? 0 : (1 + (int)rng.next_u32(3));
                coord.sample_scheme(cur, rng, strat);
                // Run bursts of exact 4095-u Rank-1 span exchanges interleaved with cross-block flips!
                ProtectedMotif motifs[4] = {};
                Hash128 recent[4] = {};
                int r_head = 0, r_cnt = 0;

                for (int round = 0; round < 12 && !coord.stop_flag.load(std::memory_order_relaxed); ++round) {
                    int was=cur.R;
                    int drops = rank1_span_exchange_12x12(cur, rng, st, tid==8 && was<coord.best_rank.load()+4);
                    if(cur.R>was) coord.try_submit(cur,"augmented_bridge");
                    if (drops > 0) {
                        cur.full_deep_reduce(st, rng, 8, 9);
                        if (coord.try_submit(cur, "r1_span")) ++st.cross_elites_submitted;
                    } else if (cur.count_mixed_terms() >= 2 &&
                               cur.R <= coord.best_rank.load(std::memory_order_relaxed) + 1) {
                        if (coord.try_submit(cur, "r1_span_ex")) ++st.cross_elites_submitted;
                    }

                    // If no flip edges, apply 1 cross-block Plus to shift the ambient UV span B!
                    if (((cur.total_deg[0] + cur.total_deg[1] + cur.total_deg[2]) >> 1) == 0 &&
                        cur.R < std::min(R_MAX - 2, coord.best_rank.load(std::memory_order_relaxed) + 4)) {
                        ProtectedMotif pm;
                        bool cross = false;
                        if (cur.do_smart_plus(rng, 24, pm, cross)) {
                            ++st.pluses;
                            if (cross) ++st.cross_pluses;
                            motifs[round & 3] = pm;
                        }
                    }

                    // Short protected walk to explore the shifted UV span!
                    for (int f = 0; f < 400; ++f) {
                        int fi = -1, fj = -1, fm = 0;
                        bool at_best = (cur.R <= coord.best_rank.load(std::memory_order_relaxed));
                        if (!cur.do_protected_flip(rng, motifs, 4, recent, r_cnt, at_best, -1, st, &fi, &fj, &fm))
                            break;
                        ++st.flips;
                        recent[r_head] = cur.h; r_head = (r_head + 1) & 3; if (r_cnt < 4) ++r_cnt;
                        for (int m = 0; m < 4; ++m) if (motifs[m].ttl > 0) --motifs[m].ttl;
                        if (cur.reduce_after_flip(st, fi, fj, fm, at_best || ((f & 7) == 0)) > 0) {
                            if (cur.R <= coord.best_rank.load(std::memory_order_relaxed) + 2)
                                coord.try_submit(cur, "r1_span_walk");
                        }
                    }
                    // Final deep Tier-3 check on this shifted UV span
                    int d3 = cur.run_tier3_pass(rng, st, 6, 9);
                    if (d3 > 0) {
                        st.red_t3 += (uint64_t)d3;
                        cur.full_fast_reduce(st);
                        coord.try_submit(cur, "r1_span_t3");
                    }
                }
            }
            return;
        }
    }

    // ------------------------------------------------------------------------
    // General State-Machine Portfolio Workers (Climb -> Diffuse -> Explore -> Descend -> Archive)
    // ------------------------------------------------------------------------
    int max_delta = 4;
    int plus_K = 24;
    int diffuse_steps = 128;
    int explore_steps = 6000;
    int t3_period = 1500;
    int t3_clusters = 6;
    int t3_max_k = 9;
    int mode_bias = -1;
    int preferred_stratum = -1;
    const char* tag = "balanced";

    if (role == 0 || role == 1) {
        max_delta = 3; plus_K = 24; diffuse_steps = 96; explore_steps = 8000; t3_period = 2000; t3_clusters = 6;
        preferred_stratum = 0; tag = "exploit_cross";
    } else if (role == 2 || role == 3) {
        max_delta = 5; plus_K = 28; diffuse_steps = 160; explore_steps = 6000; t3_period = 1200; t3_clusters = 8;
        preferred_stratum = -1; tag = "guided_cross";
    } else if (role == 4 || role == 5) {
        max_delta = 8; plus_K = 28; diffuse_steps = 220; explore_steps = 5000; t3_period = 1000; t3_clusters = 10;
        preferred_stratum = (role == 4 ? 3 : 4); tag = "deep_lineage";
    } else if (role == 6) {
        max_delta = 5; plus_K = 24; diffuse_steps = 140; explore_steps = 6000; t3_period = 1200; t3_clusters = 8;
        mode_bias = 2; preferred_stratum = -1; tag = "w_bias_cross";
    } else {
        // Role 7 on mul24: Heavy Zero-SAT & Boundary Surgery Polisher
        max_delta = 4; plus_K = 24; diffuse_steps = 128; explore_steps = 3000; t3_period = 400; t3_clusters = 14;
        preferred_stratum = 0; tag = "zerosat_surgery";
    }

    TensorT cur;
    // Start round-robin across ALL verified seeds (copy CompactScheme outside lock!)
    {
        CompactT s0;
        {
            std::lock_guard<std::mutex> lk(coord.mtx);
            s0 = coord.original_seeds[(size_t)tid % coord.original_seeds.size()];
        }
        s0.to_tensor(cur, coord.nx, coord.ny, coord.nz);
    }

    // Persistent Tier-3 countdown (FIXED P0.3: survives across epochs & ALWAYS triggers above best rank!)
    int flips_until_t3 = 1 + (int)rng.next_u32((uint32_t)t3_period);
    bool is_lineage_seed = (cur.R > coord.best_rank.load(std::memory_order_relaxed) + 2);
    int local_best = cur.R;

    while (!coord.stop_flag.load(std::memory_order_relaxed)) {
        const int gbest = coord.best_rank.load(std::memory_order_relaxed);
        const int anchor_r = is_lineage_seed ? std::min(local_best, cur.R) : gbest;
        const int ceiling = std::min(R_MAX - 2, anchor_r + max_delta);

        ProtectedMotif motifs[4] = {};
        int motif_head = 0;
        Hash128 recent[4] = {};
        int r_head = 0, r_cnt = 0;

        for (int epoch = 0; epoch < 10 && !coord.stop_flag.load(std::memory_order_relaxed); ++epoch) {
            // === PHASE 1: CLIMB (2..4 linked cross-block Plus moves if low connectivity) ===
            int n_climb = (epoch == 0 && ((cur.total_deg[0] + cur.total_deg[1] + cur.total_deg[2]) >> 1) < 6)
                              ? (2 + (int)rng.next_u32(3))
                              : 1;
            for (int c = 0; c < n_climb && cur.R < ceiling; ++c) {
                ProtectedMotif pm;
                bool cross = false;
                if (!cur.do_smart_plus(rng, plus_K, pm, cross)) break;
                ++st.pluses;
                if (cross) ++st.cross_pluses;
                motifs[motif_head] = pm;
                motif_head = (motif_head + 1) & 3;
                // Only run immediate zero/collinearity cleanup if it doesn't destroy the brand-new motif
                int d0 = cur.reduce_tier0();
                if (d0) st.red_t0 += (uint64_t)d0;
            }

            // === PHASE 2: DIFFUSE (protected anti-boomerang walk to mix across blocks!) ===
            for (int step = 0; step < diffuse_steps; ++step) {
                int fi = -1, fj = -1, fm = 0;
                const int cur_gbest = coord.best_rank.load(std::memory_order_relaxed);
                const bool at_best = (cur.R <= cur_gbest);
                if (!cur.do_protected_flip(rng, motifs, 4, recent, r_cnt, at_best, mode_bias, st, &fi, &fj, &fm))
                    break;
                ++st.flips;
                recent[r_head] = cur.h; r_head = (r_head + 1) & 3; if (r_cnt < 4) ++r_cnt;
                for (int m = 0; m < 4; ++m) if (motifs[m].ttl > 0) --motifs[m].ttl;

                int dropped = cur.reduce_after_flip(st, fi, fj, fm, at_best);
                if (dropped > 0) {
                    if (cur.R < local_best) local_best = cur.R;
                    if (cur.R < cur_gbest) coord.try_submit(cur, tag, false);
                }
            }

            // === PHASE 3: EXPLORE (full walk + reachable persistent Tier-3 countdown!) ===
            int accepted_in_explore = 0;
            for (int step = 0; step < explore_steps; ++step) {
                int fi = -1, fj = -1, fm = 0;
                const int cur_gbest = coord.best_rank.load(std::memory_order_relaxed);
                const bool at_best = (cur.R <= cur_gbest);
                if (!cur.do_protected_flip(rng, motifs, 4, recent, r_cnt, at_best, mode_bias, st, &fi, &fj, &fm))
                    break;
                ++st.flips;
                ++accepted_in_explore;
                recent[r_head] = cur.h; r_head = (r_head + 1) & 3; if (r_cnt < 4) ++r_cnt;
                for (int m = 0; m < 4; ++m) if (motifs[m].ttl > 0) --motifs[m].ttl;

                const bool allow_t12 = at_best || ((step & 3) == 0);
                int dropped = cur.reduce_after_flip(st, fi, fj, fm, allow_t12);
                if (dropped > 0) {
                    if (cur.R < local_best) local_best = cur.R;
                    if (cur.R < cur_gbest || cur.R <= cur_gbest + 8) {
                        if (coord.try_submit(cur, tag, is_lineage_seed && cur.R > cur_gbest + 8))
                            if (cur.count_mixed_terms() >= 4) ++st.cross_elites_submitted;
                    }
                    if (((cur.total_deg[0] + cur.total_deg[1] + cur.total_deg[2]) >> 1) == 0) break;
                }

                // FIXED P0.3: Independent persistent countdown — ALWAYS reachable at ALL ranks!
                if (--flips_until_t3 <= 0) {
                    flips_until_t3 = (t3_period / 2) + (int)rng.next_u32((uint32_t)t3_period);
                    int d3 = cur.run_tier3_pass(rng, st, t3_clusters, t3_max_k);
                    if (d3 > 0) {
                        st.red_t3 += (uint64_t)d3;
                        cur.full_fast_reduce(st);
                        if (cur.R < local_best) local_best = cur.R;
                        coord.try_submit(cur, tag, is_lineage_seed && cur.R > cur_gbest + 8);
                    }
                }
            }

            // === PHASE 4: DESCEND & ARCHIVE (only run heavy full_deep_reduce after a real walk!) ===
            const int cur_gbest = coord.best_rank.load(std::memory_order_relaxed);
            if (accepted_in_explore >= 256) {
                int dd = cur.full_deep_reduce(st, rng, t3_clusters, t3_max_k);
                if (dd > 0 && cur.R < local_best) local_best = cur.R;
                bool admitted = coord.try_submit(cur, tag, is_lineage_seed && cur.R > cur_gbest + 8);
                if (admitted && cur.count_mixed_terms() >= 4) ++st.cross_elites_submitted;
            } else if (cur.R < cur_gbest) {
                coord.try_submit(cur, tag, false);
            }
            if (cur.R <= cur_gbest + 2) is_lineage_seed = false;
            if (cur.R >= ceiling) break;
        }

        // === PHASE 5: STRATIFIED RESTART ===
        coord.sample_scheme(cur, rng, preferred_stratum);
        local_best = cur.R;
        is_lineage_seed = (cur.R > coord.best_rank.load(std::memory_order_relaxed) + 2);
    }
}

// ============================================================================
// Driver
// ============================================================================
template <typename TU, typename TV, typename TW, int R_MAX>
static int run_target_search(
    const std::string& target_name,
    const std::vector<fs::path>& seed_files,
    const fs::path& out_dir,
    int n_threads,
    double seconds,
    size_t pool_cap,
    uint64_t rng_seed)
{
    using TensorT = TensorGF2<TU, TV, TW, R_MAX>;
    using CompactT = CompactScheme<TU, TV, TW, R_MAX>;

    if (seed_files.empty()) {
        std::cerr << "[ERROR] No seed files found for target " << target_name << "\n";
        return 1;
    }

    fs::create_directories(out_dir);
    SearchCoordinator<TU, TV, TW, R_MAX> coord;
    coord.target_name = target_name;
    coord.out_dir = out_dir;
    coord.set_pool_scale(pool_cap);
    coord.t_start = std::chrono::steady_clock::now();

    for (size_t s_idx = 0; s_idx < seed_files.size(); ++s_idx) {
        TensorT T;
        if (!load_scheme_file(seed_files[s_idx], T, (int)s_idx)) {
            std::cerr << "[ERROR] Invalid seed file: " << seed_files[s_idx] << "\n";
            return 2;
        }
        auto tab = T.eval_table();
        if (coord.original_seeds.empty()) {
            coord.nx = T.nx; coord.ny = T.ny; coord.nz = T.nz;
            coord.ref_table = tab;
            bool sym = (T.nx == T.ny);
            if (sym) {
                for (int i = 0; i < T.nx && sym; ++i)
                    for (int j = i + 1; j < T.ny; ++j)
                        if (tab[(size_t)i * T.ny + j] != tab[(size_t)j * T.ny + i]) sym = false;
            }
            coord.is_symmetric_target = sym;
        } else {
            if (T.nx != coord.nx || T.ny != coord.ny || T.nz != coord.nz || tab != coord.ref_table) {
                std::cerr << "[ERROR] Seed tensor mismatch: " << seed_files[s_idx] << "\n";
                return 2;
            }
        }
        CompactT cs;
        cs.from_tensor(T);
        if constexpr(sizeof(TU)==2 && sizeof(TV)==2){
            if(T.nx==12 && T.ny==12){
                geom37::initialize(T.fam_id,T.R,T.u,T.v);
                if(geom37::distance(T.fam_id,T.R,T.u,T.v)!=0)return 21;
                cs.mixed_terms=0;
            }
        }
        coord.original_seeds.push_back(cs);
        if (T.R < coord.best_rank.load()) coord.best_rank.store(T.R);

        // Check if this seed is Z2-symmetric (for dedicated symmetric seed pool!)
        if constexpr (std::is_same_v<TU, TV>) {
            SymTensorGF2<TU, TW, R_MAX> stmp;
            if (stmp.try_from_tensor(T)) coord.sym_seeds.push_back(cs);
        }
    }

    // Populate initial strata cleanly (Stratum 0 = best-rank seeds, Stratum 4 = non-baseline families!)
    int min_r = coord.best_rank.load();
    for (const auto& s : coord.original_seeds) {
        coord.seen.insert(s.h);
        if (s.R == min_r && coord.strata[0].size() < coord.caps[0]) coord.strata[0].push_back(s);
        else if (s.R == min_r + 1 && coord.strata[1].size() < coord.caps[1]) coord.strata[1].push_back(s);
        else if (s.R == min_r + 2 && coord.strata[2].size() < coord.caps[2]) coord.strata[2].push_back(s);
        else if (coord.strata[4].size() < coord.caps[4]) coord.strata[4].push_back(s);
    }

    std::cout << "[START] target=" << target_name
              << " dims=" << coord.nx << "x" << coord.ny << "x" << coord.nz
              << " start_best_R=" << min_r
              << " seeds=" << coord.original_seeds.size()
              << " (sym_seeds=" << coord.sym_seeds.size() << ")"
              << " sym=" << (coord.is_symmetric_target ? "YES" : "NO")
              << " threads=" << n_threads
              << " AVX512=" << MFF_HAS_AVX512
              << " duration=" << seconds << "s\n" << std::flush;

    std::vector<WorkerStats> stats((size_t)n_threads);
    std::vector<std::thread> threads;
    threads.reserve((size_t)n_threads);
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            run_worker<TU, TV, TW, R_MAX>(t, coord, rng_seed, stats[(size_t)t]);
        });
    }

    auto deadline = coord.t_start + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    coord.stop_flag.store(true, std::memory_order_relaxed);
    for (auto& th : threads) th.join();

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - coord.t_start).count();
    WorkerStats tot;
    for (const auto& s : stats) {
        for(int k=0;k<3;++k)tot.bridges[k]+=s.bridges[k];
        tot.joint+=s.joint;tot.flat+=s.flat;tot.lowered+=s.lowered;tot.bad+=s.bad;tot.extra_v+=s.extra_v;
        tot.flips += s.flips; tot.pluses += s.pluses; tot.cross_pluses += s.cross_pluses;
        tot.boomerang_blocked += s.boomerang_blocked;
        tot.red_t0 += s.red_t0; tot.red_t1 += s.red_t1; tot.red_t2 += s.red_t2; tot.red_t3 += s.red_t3;
        tot.t3_calls += s.t3_calls; tot.r1_exchanges += s.r1_exchanges; tot.r1_drops += s.r1_drops;
        tot.sym_moves += s.sym_moves; tot.sym_odd_visits += s.sym_odd_visits; tot.sym_w_fact += s.sym_w_fact;
        tot.cross_elites_submitted += s.cross_elites_submitted;
    }

    double flips_per_sec = (elapsed > 0.0) ? ((double)tot.flips / elapsed) : 0.0;
    double cross_pct = (tot.pluses > 0) ? (100.0 * (double)tot.cross_pluses / (double)tot.pluses) : 0.0;
    if(coord.nx==12)std::cout << "[RELATIVE] refreshed="<<coord.refreshed.load()
        <<" admitted="<<coord.base_qualified<<" outside="<<coord.base_outside<<" deep="<<coord.base_deep
        <<" max_distance="<<coord.max_outside<<std::endl;
    std::cout << "[AUG] one="<<tot.bridges[1]<<" two="<<tot.bridges[2]<<" joint="<<tot.joint
        <<" flat="<<tot.flat<<" lowered="<<tot.lowered<<" extra_v="<<tot.extra_v<<" bad="<<tot.bad<<std::endl;
    if(tot.bad)return 10;
    std::cout << "[DONE] target=" << target_name
              << " best_R=" << coord.best_rank.load()
              << " (start=" << min_r << ")"
              << " elapsed=" << std::fixed << std::setprecision(2) << elapsed << "s"
              << " flips=" << tot.flips << " (" << (flips_per_sec / 1e6) << " M/s)"
              << " pluses=" << tot.pluses << " (cross=" << std::setprecision(1) << cross_pct << "%)"
              << " anti_boom=" << tot.boomerang_blocked
              << " t3_calls=" << tot.t3_calls
              << " red[T0=" << tot.red_t0 << ",T1=" << tot.red_t1
              << ",T2=" << tot.red_t2 << ",T3=" << tot.red_t3 << "]"
              << " r1[ex=" << tot.r1_exchanges << ",drop=" << tot.r1_drops << "]"
              << " sym[mv=" << tot.sym_moves << ",odd=" << tot.sym_odd_visits << ",wf=" << tot.sym_w_fact << "]"
              << " cross_base_elites=" << coord.cross_block_base_elites.load()
              << " strata=[" << coord.strata[0].size() << "," << coord.strata[1].size() << ","
              << coord.strata[2].size() << "," << coord.strata[3].size() << "," << coord.strata[4].size() << "]"
              << " peak_RSS=" << std::setprecision(1) << get_peak_rss_mb() << "MB\n" << std::flush;
    return 0;
}

// ============================================================================
// Strict Branch-Covered Adversarial Regression Self-Test Suite (--self-test)
// ============================================================================
static int run_self_test() {
    std::cout << "[SELF-TEST v2] AVX512=" << MFF_HAS_AVX512 << "\n";
    Rng rng(0xCAFEBABE12345678ULL);

    // 1. GPT 6.3 Astra Max EXACT counterexample for 2x4x4 matrix pencil (7 -> 6):
    //    A = [1, 2, 4, 8], B = [2, 3, 8, 12], witness Z = diag(1, 0, 1, 0)!
    {
        SubTerm64 fix7[7] = {
            {3, 1, 1}, {1, 10, 8}, {1, 6, 4}, {1, 2, 14},
            {2, 4, 11}, {2, 15, 12}, {2, 7, 15}
        };
        SubTerm64 out[10];
        int out_r = 0, branch = 0;
        bool ok = try_reduce_subtensor_exact(fix7, 7, out, out_r, &branch);
        if (!ok || out_r != 6 || branch != BR_PENCIL_EXACT) {
            std::cerr << "[FAIL] 2x4x4 exact pencil counterexample failed (ok=" << ok
                      << " out_r=" << out_r << " branch=" << branch << ")\n";
            return 1;
        }
        TensorGF2<uint16_t, uint16_t, uint16_t, 64> T1, T2;
        T1.nx = 4; T1.ny = 4; T1.nz = 4; T2.nx = 4; T2.ny = 4; T2.nz = 4;
        for (int i = 0; i < 7; ++i) T1.add_term((uint16_t)fix7[i].u, (uint16_t)fix7[i].v, (uint16_t)fix7[i].w);
        for (int i = 0; i < out_r; ++i) T2.add_term((uint16_t)out[i].u, (uint16_t)out[i].v, (uint16_t)out[i].w);
        if (T1.eval_table() != T2.eval_table()) {
            std::cerr << "[FAIL] 2x4x4 exact pencil corrupted tensor!\n";
            return 1;
        }
        std::cout << "  [OK] Regression fixture: GPT 6.3 Astra Max 2x4x4 pencil (7 -> 6 via BR_PENCIL_EXACT)\n";
    }

    // 2. Exact 651-subspace 3x3x3 (6 -> 5) forced branch test!
    //    Build a concise 3x3x3 tensor of TRUE rank 5 (3x3x3 GF(8) multiplication minus 1 term?
    //    Or take 5 generic rank-1 terms in 3x3x3 with dim(U)=dim(V)=dim(W)=3, inflate via Plus to 6!)
    {
        int br_hits = 0;
        for (int tr = 0; tr < 30; ++tr) {
            // 5 terms spanning 3x3x3 with rank 5 (cannot be solved by d3=k-1 or d3=k-2 since d3=3, k=6!)
            SubTerm64 base5[5] = {
                {1, 1, 1}, {2, 2, 2}, {4, 4, 4}, {3, 5, 6}, {6, 3, 5}
            };
            TensorGF2<uint16_t, uint16_t, uint16_t, 64> T;
            T.nx = 3; T.ny = 3; T.nz = 3;
            for (int i = 0; i < 5; ++i) T.add_term((uint16_t)base5[i].u, (uint16_t)base5[i].v, (uint16_t)base5[i].w);
            auto ref = T.eval_table();
            // Inflate 5 -> 6 via exact Plus + random flips
            ProtectedMotif pm; bool cr = false;
            T.do_smart_plus(rng, 10, pm, cr);
            WorkerStats st;
            for (int f = 0; f < 8; ++f) T.do_protected_flip(rng, nullptr, 0, nullptr, 0, true, -1, st);
            if (T.R != 6) continue;
            SubTerm64 in6[10], out6[10];
            for (int i = 0; i < 6; ++i) in6[i] = {T.u[i], T.v[i], T.w[i]};
            int out_r = 0, branch = 0;
            if (try_reduce_subtensor_exact(in6, 6, out6, out_r, &branch)) {
                TensorGF2<uint16_t, uint16_t, uint16_t, 64> T2;
                T2.nx = 3; T2.ny = 3; T2.nz = 3;
                for (int i = 0; i < out_r; ++i) T2.add_term((uint16_t)out6[i].u, (uint16_t)out6[i].v, (uint16_t)out6[i].w);
                if (T2.eval_table() != ref || out_r > 5) {
                    std::cerr << "[FAIL] 3x3x3 651-subspace produced wrong decomposition!\n";
                    return 1;
                }
                if (branch == BR_3X3X3_651) ++br_hits;
            }
        }
        if (br_hits < 15) {
            std::cerr << "[FAIL] BR_3X3X3_651 branch coverage too low (" << br_hits << ")\n";
            return 1;
        }
        std::cout << "  [OK] Regression fixture: 3x3x3 651-subspace solver (6 -> 5 via BR_3X3X3_651: " << br_hits << " hits)\n";
    }

    // 3. Forced branch coverage for BR_RANK1_SCAN and BR_RANK2_VOTE + Negative UNSAT check (GF(8) mul has exact rank 6!)
    {
        // Exact GF(8) multiplication (3x3x3, exact rank 6 -> MUST return UNSAT for 6->5!)
        SubTerm64 gf8[6] = {
            {1, 1, 7}, {2, 2, 5}, {4, 4, 1}, {3, 3, 2}, {5, 5, 4}, {6, 6, 3}
        };
        SubTerm64 out[10]; int out_r = 0, branch = 0;
        if (try_reduce_subtensor_exact(gf8, 6, out, out_r, &branch)) {
            std::cerr << "[FAIL] Negative UNSAT check failed: claimed GF(8) mul has rank < 6!\n";
            return 1;
        }
        std::cout << "  [OK] Negative UNSAT fixture: GF(8) mul (3x3x3, exact rank 6) certified irreducible < 6\n";

        int r1_hits = 0, r2_hits = 0;
        for (int tr = 0; tr < 30; ++tr) {
            // Rank-1 branch: d3 = 4, true rank 4, inflated to k = 5
            TensorGF2<uint16_t, uint16_t, uint16_t, 64> T;
            T.nx = 8; T.ny = 8; T.nz = 8;
            for (int i = 0; i < 4; ++i)
                T.add_term((uint16_t)(1U << i), (uint16_t)(1U << i), (uint16_t)(1U << i));
            auto ref = T.eval_table();
            ProtectedMotif pm; bool cr = false;
            T.do_smart_plus(rng, 8, pm, cr);
            WorkerStats st;
            for (int f = 0; f < 6; ++f) T.do_protected_flip(rng, nullptr, 0, nullptr, 0, true, -1, st);
            SubTerm64 in5[10]; for (int i = 0; i < T.R; ++i) in5[i] = {T.u[i], T.v[i], T.w[i]};
            int br = 0;
            if (try_reduce_subtensor_exact(in5, T.R, out, out_r, &br) && br == BR_RANK1_SCAN) {
                TensorGF2<uint16_t, uint16_t, uint16_t, 64> T2; T2.nx = 8; T2.ny = 8; T2.nz = 8;
                for (int i = 0; i < out_r; ++i) T2.add_term((uint16_t)out[i].u, (uint16_t)out[i].v, (uint16_t)out[i].w);
                if (T2.eval_table() != ref) return 1;
                ++r1_hits;
            }
            // Rank-2 voting branch: 3x3x3 -> 4 terms (2x2x2 + 1 extra) inflated to 5 with d3 = 3, k = 5
            TensorGF2<uint16_t, uint16_t, uint16_t, 64> Tb;
            Tb.nx = 3; Tb.ny = 3; Tb.nz = 3;
            SubTerm64 b4[4] = {{1,1,1}, {2,2,2}, {4,4,4}, {7,7,7}};
            for (int i = 0; i < 4; ++i) Tb.add_term((uint16_t)b4[i].u, (uint16_t)b4[i].v, (uint16_t)b4[i].w);
            auto refb = Tb.eval_table();
            Tb.do_smart_plus(rng, 8, pm, cr);
            for (int f = 0; f < 6; ++f) Tb.do_protected_flip(rng, nullptr, 0, nullptr, 0, true, -1, st);
            for (int i = 0; i < Tb.R; ++i) in5[i] = {Tb.u[i], Tb.v[i], Tb.w[i]};
            br = 0;
            if (try_reduce_subtensor_exact(in5, Tb.R, out, out_r, &br) && br == BR_RANK2_VOTE) {
                TensorGF2<uint16_t, uint16_t, uint16_t, 64> T2; T2.nx = 3; T2.ny = 3; T2.nz = 3;
                for (int i = 0; i < out_r; ++i) T2.add_term((uint16_t)out[i].u, (uint16_t)out[i].v, (uint16_t)out[i].w);
                if (T2.eval_table() != refb) return 1;
                ++r2_hits;
            }
        }
        if (r1_hits < 15 || r2_hits < 15) {
            std::cerr << "[FAIL] Insufficient branch hits: r1=" << r1_hits << " r2=" << r2_hits << "\n";
            return 1;
        }
        std::cout << "  [OK] Forced branch coverage: BR_RANK1_SCAN=" << r1_hits
                  << "/30, BR_RANK2_VOTE=" << r2_hits << "/30\n";
    }

    // 4. Production word-boundary tests (R crossing 63-65, 127-129!) + production reduce_after_flip!
    auto test_boundary = [&]<typename TU, typename TV, typename TW, int R_MAX>(const char* label, int nx, int ny, int nz, int init_r) -> bool {
        TensorGF2<TU, TV, TW, R_MAX> T;
        T.nx = nx; T.ny = ny; T.nz = nz;
        const uint64_t mu = (1ULL << nx) - 1ULL;
        const uint64_t mv = (1ULL << ny) - 1ULL;
        const uint64_t mw = (nz == 64) ? ~0ULL : ((1ULL << nz) - 1ULL);
        for (int i = 0; i < init_r; ++i) {
            TU uu = (TU)(1 + (rng.next() % mu));
            TV vv = (TV)(1 + (rng.next() % mv));
            TW ww = (TW)(1 + (rng.next() % mw));
            if (i > 0 && (i % 4 == 0)) uu = T.u[rng.next_u32((uint32_t)i)];
            T.add_term(uu, vv, ww);
        }
        T.detect_initial_blocks();
        auto ref = T.eval_table();
        if (!T.verify_invariants()) return false;

        WorkerStats st;
        ProtectedMotif motifs[4] = {};
        Hash128 recent[16] = {};
        int r_head = 0, r_cnt = 0;
        for (int step = 0; step < 300; ++step) {
            if ((step % 25) == 0 && T.R < R_MAX - 2) {
                bool cr = false;
                T.do_smart_plus(rng, 12, motifs[step & 3], cr);
            } else {
                int fi = -1, fj = -1, fm = 0;
                if (T.do_protected_flip(rng, motifs, 4, recent, r_cnt, false, -1, st, &fi, &fj, &fm)) {
                    recent[r_head] = T.h; r_head = (r_head + 1) & 15; if (r_cnt < 16) ++r_cnt;
                    T.reduce_after_flip(st, fi, fj, fm, (step & 3) == 0);
                }
            }
            if ((step % 60) == 0) T.run_tier3_pass(rng, st, 4, 8);
            if (!T.verify_invariants()) { std::cerr << "[FAIL] inv at step " << step << " " << label << "\n"; return false; }
        }
        if (T.eval_table() != ref) { std::cerr << "[FAIL] tensor mismatch " << label << "\n"; return false; }
        std::cout << "  [OK] Boundary + reduce_after_flip " << std::setw(18) << std::left << label
                  << " (R=" << init_r << "->" << T.R << ", anti_boom=" << st.boomerang_blocked << ")\n";
        return true;
    };

    if (!test_boundary.template operator()<uint16_t, uint16_t, uint16_t, 64>("mul12 R=56..62", 12, 12, 12, 56)) return 1;
    if (!test_boundary.template operator()<uint16_t, uint16_t, uint32_t, 128>("wr12 R=65 (cross64)", 12, 12, 24, 65)) return 1;
    if (!test_boundary.template operator()<uint32_t, uint32_t, uint32_t, 192>("mul24 R=129 (x128)", 24, 24, 24, 129)) return 1;

    // 5. Exact Symmetric W-Bucket Congruence Factorization + Odd-Rank test!
    {
        SymTensorGF2<uint16_t, uint16_t, 64> sym;
        // Alternating rank-2 matrix on w=7 written with 4 redundant self+pair terms!
        sym.selfs.push_back({1, 7});
        sym.selfs.push_back({2, 7});
        sym.selfs.push_back({3, 7}); // 1^2 + 2^2 + 3^2 = pair(1, 2) -> cost 3 -> 2!
        sym.selfs.push_back({4, 7});
        sym.selfs.push_back({5, 7});
        sym.selfs.push_back({1, 7}); // duplicate 1 cancels! -> total rank drops sharply
        TensorGF2<uint16_t, uint16_t, uint16_t, 64> T0, T1;
        sym.to_tensor(T0, 12, 12, 12);
        auto ref = T0.eval_table();
        WorkerStats st;
        int d = sym.reduce_sym(12, &st);
        sym.to_tensor(T1, 12, 12, 12);
        if (d <= 0 || T1.eval_table() != ref || st.sym_w_fact == 0) {
            std::cerr << "[FAIL] Symmetric W-bucket congruence factorization failed!\n";
            return 1;
        }
        for (int step = 0; step < 300; ++step) { sym.step_sym(rng, 24); sym.reduce_sym(12, &st); }
        sym.to_tensor(T1, 12, 12, 12);
        if (T1.eval_table() != ref) { std::cerr << "[FAIL] Sym steps corrupted tensor!\n"; return 1; }
        std::cout << "  [OK] Symmetric W-bucket congruence factorization (dropped=" << d
                  << ", wf=" << st.sym_w_fact << ", 100% EXACT)\n";
    }

    // 6. Global 4095-u Rank-1 Span Completion & Equal-Rank Basis Exchange test (12x12)!
    {
        // Build a 6-term GF(8) leaf embedded in 12x12 -> has a 7th rank-1 matrix in its span!
        TensorGF2<uint16_t, uint16_t, uint16_t, 64> T;
        T.nx = 12; T.ny = 12; T.nz = 12;
        SubTerm64 gf8[6] = {{1,1,7}, {2,2,5}, {4,4,1}, {3,3,2}, {5,5,4}, {6,6,3}};
        for (int i = 0; i < 6; ++i) T.add_term((uint16_t)gf8[i].u, (uint16_t)gf8[i].v, (uint16_t)gf8[i].w);
        T.detect_initial_blocks();
        auto ref = T.eval_table();
        WorkerStats st;
        rank1_span_exchange_12x12(T, rng, st, false);
        if (st.r1_exchanges != 1 || T.R != 6 || T.eval_table() != ref || !T.verify_invariants()) {
            std::cerr << "[FAIL] Rank-1 span exchange failed on GF(8) leaf!\n";
            return 1;
        }
        std::cout << "  [OK] Global 4095-u Rank-1 Span Completion & Basis Exchange (100% EXACT)\n";
    }

    {
        Rng test_rng(478);
        WorkerStats st;
        TensorGF2<uint16_t,uint16_t,uint16_t,64> row;
        row.nx=row.ny=row.nz=12;
        for(int p=0;p<3;++p)row.add_term(1,1u<<p,1u<<p);
        auto ref=row.eval_table();
        rank1_span_exchange_12x12(row,test_rng,st,false);
        if(st.extra_v!=4||st.r1_exchanges!=1||row.eval_table()!=ref||!row.verify_invariants())return 11;
        for(int trial=0;trial<256;++trial){
            TensorGF2<uint16_t,uint16_t,uint32_t,128> z;
            z.nx=z.ny=12; z.nz=24;
            for(int i=0;i<60+(trial%9);++i)
                z.add_term(1+test_rng.next_u32(4095),1+test_rng.next_u32(4095),
                           trial%4==0?1+test_rng.next_u32(3):1+test_rng.next_u32(16777215));
            z.detect_initial_blocks();
            auto before=z.eval_table();
            rank1_span_exchange_12x12(z,test_rng,st,true);
            if(z.eval_table()!=before||!z.verify_invariants())return 12;
        }
        std::cout<<"  [AUGTEST] kernel=4/4 one="<<st.bridges[1]<<" two="<<st.bridges[2]<<" joint="<<st.joint
            <<" flat="<<st.flat<<" lower="<<st.lowered<<" bad="<<st.bad<<std::endl;
        if(!st.bridges[1]||!st.bridges[2]||!st.joint||st.bad)return 13;
    }

    if(geom37::test())return 19;
    if(windows37::test())return 17;
    auto lifts=read_lifts37();
    if(lifts.size()!=50)return 18;
    std::cout<<"[LIFT_TEST] "<<lifts.size()<<"x576 seed table matches\n";
    std::cout << "[SELF-TEST v2] ALL REGRESSION & BRANCH-COVERAGE CHECKS PASSED 100%!\n";
    return 0;
}

// ============================================================================
// Main CLI
// ============================================================================
int main(int argc, char** argv) {
    init_global_tables();

    std::string target;
    std::string seeds_dir;
    std::string seed_prefix;
    std::string out_dir = ".";
    int n_threads = 8;
    double seconds = 30.0;
    size_t pool_cap = 4096;
    uint64_t rng_seed = 20261230ULL;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") self_test = true;
        else if (a == "--target" && i + 1 < argc) target = argv[++i];
        else if (a == "--seeds-dir" && i + 1 < argc) seeds_dir = argv[++i];
        else if (a == "--prefix" && i + 1 < argc) seed_prefix = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "--pool-cap" && i + 1 < argc) pool_cap = (size_t)std::atoll(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) rng_seed = (uint64_t)std::stoull(argv[++i]);
    }

    if (self_test) return run_self_test();

    if (target.empty() || seeds_dir.empty()) {
        std::cerr << "Usage: meta_flip_forge.exe --self-test | "
                  << "--target <mul12|wr12|mul24> --seeds-dir <dir> [--prefix <pfx>] "
                  << "[--out <dir>] [--threads 8] [--seconds 30] [--pool-cap 4096] [--seed 20261230]\n";
        return 1;
    }

    if (seed_prefix.empty()) seed_prefix = target + "_seed";
    std::vector<fs::path> seed_files;
    for (const auto& entry : fs::directory_iterator(seeds_dir)) {
        if (!entry.is_regular_file()) continue;
        std::string fn = entry.path().filename().string();
        if (fn.rfind(seed_prefix, 0) == 0 && entry.path().extension() == ".txt") {
            seed_files.push_back(entry.path());
        }
    }
    std::sort(seed_files.begin(), seed_files.end());

    if (target == "mul12") {
        return run_target_search<uint16_t, uint16_t, uint16_t, 64>(
            target, seed_files, out_dir, n_threads, seconds, pool_cap, rng_seed);
    } else if (target == "wr12") {
        return run_target_search<uint16_t, uint16_t, uint32_t, 128>(
            target, seed_files, out_dir, n_threads, seconds, pool_cap, rng_seed);
    } else if (target == "mul24") {
        return run_target_search<uint32_t, uint32_t, uint32_t, 192>(
            target, seed_files, out_dir, n_threads, seconds, pool_cap, rng_seed);
    } else {
        std::cerr << "[ERROR] Unknown/excluded target: " << target
                  << " (supported verified targets: mul12, wr12, mul24)\n";
        return 1;
    }
}
