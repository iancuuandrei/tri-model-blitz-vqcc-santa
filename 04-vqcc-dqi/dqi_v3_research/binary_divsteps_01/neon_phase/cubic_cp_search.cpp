// SPDX-License-Identifier: Apache-2.0
// Clean-room deterministic Cubic CP (CCZ / Lambda^3(F_2^N)) search engine v2
// Features:
//   - Canonical RREF 3-planes in Lambda^3(F_2^N) (N <= 64)
//   - Fast O(n log n) vector-bucket adjacency for local 2-for-2 cross-mode flips & merges
//   - Nonlocal Move A: Exact d<=6 Plucker table + d=7 contraction-peel subspace refactor
//   - Nonlocal Move B: Common-vector global Sp(2m, F_2) symplectic cluster refactor
//   - Nonlocal Move C: Hyperplane-cut crossing-slice symplectic refactor (zero shared vector!)
//   - Exact Mod-Norm-Span Absorber + Multi-Slot Norm-Combo Injection for norm-coupled phase oracles
//   - Exact full-tensor cubic + quadratic + linear verification

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using U64 = uint64_t;
using U32 = uint32_t;

struct Rng {
    U64 s[4];
    static inline U64 rotl(U64 x, int k) { return (x << k) | (x >> (64 - k)); }
    static inline U64 sm64(U64& x) {
        U64 z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    explicit Rng(U64 seed) {
        for (int i = 0; i < 4; ++i) s[i] = sm64(seed);
    }
    inline U64 next() {
        const U64 res = rotl(s[1] * 5, 7) * 9;
        const U64 t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline int pick(int n) {
        return static_cast<int>(((__uint128_t)next() * static_cast<U64>(n)) >> 64);
    }
};

static inline int msb(U64 x) { return 63 - std::countl_zero(x); }

struct Plane {
    U64 a = 0, b = 0, c = 0;
    uint8_t pa = 0, pb = 0, pc = 0;

    bool canonicalize() {
        if (a < b) std::swap(a, b);
        if (a < c) std::swap(a, c);
        if (b < c) std::swap(b, c);
        if (!a) return false;
        pa = static_cast<uint8_t>(msb(a));
        if ((b >> pa) & 1ULL) b ^= a;
        if ((c >> pa) & 1ULL) c ^= a;
        if (b < c) std::swap(b, c);
        if (!b) return false;
        pb = static_cast<uint8_t>(msb(b));
        if ((a >> pb) & 1ULL) a ^= b;
        if ((c >> pb) & 1ULL) c ^= b;
        if (!c) return false;
        pc = static_cast<uint8_t>(msb(c));
        if ((a >> pc) & 1ULL) a ^= c;
        if ((b >> pc) & 1ULL) b ^= c;
        return true;
    }

    inline bool contains(U64 x) const {
        if ((x >> pa) & 1ULL) x ^= a;
        if ((x >> pb) & 1ULL) x ^= b;
        if ((x >> pc) & 1ULL) x ^= c;
        return x == 0;
    }

    inline void all7(U64 out[7]) const {
        out[0] = a;
        out[1] = b;
        out[2] = a ^ b;
        out[3] = c;
        out[4] = a ^ c;
        out[5] = b ^ c;
        out[6] = a ^ b ^ c;
    }

    inline void basis_with(U64 u, U64& x, U64& y) const {
        U64 cand[3] = {a, b, c};
        x = 0; y = 0;
        for (int i = 0; i < 3; ++i) {
            U64 v = cand[i];
            if (v == u) continue;
            if (!x) x = v;
            else if (v != (u ^ x)) { y = v; break; }
        }
    }

    inline U64 third_with(U64 u, U64 v) const {
        U64 uv = u ^ v;
        U64 cand[3] = {a, b, c};
        for (int i = 0; i < 3; ++i) {
            if (cand[i] != u && cand[i] != v && cand[i] != uv) return cand[i];
        }
        return 0;
    }

    bool operator==(const Plane& o) const { return a == o.a && b == o.b && c == o.c; }
};

struct FreeSlot {
    U64 l = 0, r = 0, w = 0;
};

struct CubicTensor {
    int N = 0;
    std::vector<U64> rows;

    void init(int n) {
        N = n;
        rows.assign(N * (N - 1) / 2, 0ULL);
    }

    inline void add_plane(U64 a, U64 b, U64 c) {
        int idx = 0;
        for (int i = 0; i < N; ++i) {
            U64 ai = (a >> i) & 1ULL, bi = (b >> i) & 1ULL, ci = (c >> i) & 1ULL;
            for (int j = i + 1; j < N; ++j, ++idx) {
                U64 aj = (a >> j) & 1ULL, bj = (b >> j) & 1ULL, cj = (c >> j) & 1ULL;
                U64 r = 0;
                if ((bi & cj) ^ (ci & bj)) r ^= a;
                if ((ai & cj) ^ (ci & aj)) r ^= b;
                if ((ai & bj) ^ (bi & aj)) r ^= c;
                U64 mask = (j + 1 < 64) ? (~0ULL << (j + 1)) : 0ULL;
                if (N < 64) mask &= (1ULL << N) - 1ULL;
                rows[idx] ^= (r & mask);
            }
        }
    }

    bool operator==(const CubicTensor& o) const { return N == o.N && rows == o.rows; }
};

static inline bool plane_is_semimixed(const Plane& p, U64 target_mask) {
    U64 v[7];
    p.all7(v);
    int zcnt = 0, xycnt = 0;
    for (int i = 0; i < 7; ++i) {
        if ((v[i] & ~target_mask) == 0ULL) zcnt++;
        if ((v[i] & target_mask) == 0ULL) xycnt++;
    }
    return zcnt == 1 && xycnt == 3;
}

static inline bool extract_semimixed_parts(const Plane& p, U64 target_mask, U64& x, U64& y, U64& z) {
    U64 v[7];
    p.all7(v);
    z = 0;
    int zcnt = 0;
    for (int i = 0; i < 7; ++i) {
        if ((v[i] & ~target_mask) == 0ULL) { z = v[i]; zcnt++; }
    }
    if (zcnt != 1) return false;
    U64 xys[3];
    int xycnt = 0;
    for (int i = 0; i < 7; ++i) {
        if ((v[i] & target_mask) == 0ULL) xys[xycnt++] = v[i];
    }
    if (xycnt != 3) return false;
    x = xys[0]; y = xys[1];
    return true;
}

// ============================================================================
// Exact d <= 6 Plucker 3-form lookup table (1,395 3-planes in F_2^6)
// ============================================================================
struct Small6Solver {
    std::vector<U32> codes;
    std::vector<std::array<uint8_t, 3>> bs;
    std::vector<int> code_to_idx;
    int tri_idx[6][6][6];

    void init() {
        std::memset(tri_idx, -1, sizeof(tri_idx));
        int t = 0;
        for (int i = 0; i < 6; ++i)
            for (int j = i + 1; j < 6; ++j)
                for (int k = j + 1; k < 6; ++k)
                    tri_idx[i][j][k] = t++;
        assert(t == 20);
        code_to_idx.assign(1 << 20, -1);
        for (uint8_t a = 1; a < 64; ++a) {
            for (uint8_t b = 1; b < a; ++b) {
                for (uint8_t c = 1; c < b; ++c) {
                    Plane p{a, b, c};
                    if (!p.canonicalize()) continue;
                    if (p.a != a || p.b != b || p.c != c) continue;
                    U32 code = encode(a, b, c);
                    if (code_to_idx[code] == -1) {
                        int id = static_cast<int>(codes.size());
                        codes.push_back(code);
                        bs.push_back({a, b, c});
                        code_to_idx[code] = id;
                    }
                }
            }
        }
        assert(codes.size() == 1395);
    }

    inline U32 encode(uint8_t a, uint8_t b, uint8_t c) const {
        U32 res = 0;
        for (int i = 0; i < 6; ++i) {
            uint8_t ai = (a >> i) & 1, bi = (b >> i) & 1, ci = (c >> i) & 1;
            for (int j = i + 1; j < 6; ++j) {
                uint8_t aj = (a >> j) & 1, bj = (b >> j) & 1, cj = (c >> j) & 1;
                uint8_t row = 0;
                if ((bi & cj) ^ (ci & bj)) row ^= a;
                if ((ai & cj) ^ (ci & aj)) row ^= b;
                if ((ai & bj) ^ (bi & aj)) row ^= c;
                for (int k = j + 1; k < 6; ++k) {
                    if ((row >> k) & 1) res |= (1U << tri_idx[i][j][k]);
                }
            }
        }
        return res;
    }

    int solve(U32 omega, std::vector<std::array<uint8_t, 3>>& out, Rng& rng, bool randomize = true) const {
        out.clear();
        if (omega == 0) return 0;
        int id1 = code_to_idx[omega];
        if (id1 >= 0) { out.push_back(bs[id1]); return 1; }
        int n = static_cast<int>(codes.size());
        int start = randomize ? rng.pick(n) : 0;
        for (int step = 0; step < n; ++step) {
            int i = (start + step) % n;
            int id2 = code_to_idx[omega ^ codes[i]];
            if (id2 >= 0) { out.push_back(bs[i]); out.push_back(bs[id2]); return 2; }
        }
        int start1 = randomize ? rng.pick(n) : 0;
        for (int s1 = 0; s1 < n; ++s1) {
            int i = (start1 + s1) % n;
            U32 rem1 = omega ^ codes[i];
            int start2 = randomize ? rng.pick(n) : 0;
            for (int s2 = 0; s2 < n; ++s2) {
                int j = (start2 + s2) % n;
                if (j == i) continue;
                int id3 = code_to_idx[rem1 ^ codes[j]];
                if (id3 >= 0) {
                    out.push_back(bs[i]); out.push_back(bs[j]); out.push_back(bs[id3]);
                    return 3;
                }
            }
        }
        assert(false);
        return -1;
    }
};

// ============================================================================
// Exact Symplectic Alternating 2-Form Decomposition in F_2^N
// ============================================================================
struct Symplectic2 {
    static int factorize(const std::vector<std::pair<U64, U64>>& pairs,
                         U64 mod_u,
                         std::vector<std::pair<U64, U64>>& out,
                         Rng& rng,
                         bool randomize) {
        std::vector<U64> basis, piv_vec;
        std::vector<int> piv_bit;
        auto add_basis = [&](U64 v) {
            if (mod_u && ((v >> msb(mod_u)) & 1ULL)) v ^= mod_u;
            U64 orig = v;
            for (size_t i = 0; i < piv_vec.size(); ++i)
                if ((v >> piv_bit[i]) & 1ULL) v ^= piv_vec[i];
            if (v) { piv_vec.push_back(v); piv_bit.push_back(msb(v)); basis.push_back(orig); }
        };
        for (auto [a, b] : pairs) { add_basis(a); add_basis(b); }
        int d = static_cast<int>(basis.size());
        if (d < 2) { out.clear(); return 0; }
        assert(d <= 64);

        std::vector<U64> pv(d), pc(d);
        std::vector<int> pb(d);
        for (int i = 0; i < d; ++i) {
            U64 v = basis[i], c = (1ULL << i);
            for (int j = 0; j < i; ++j) if ((v >> pb[j]) & 1ULL) { v ^= pv[j]; c ^= pc[j]; }
            pv[i] = v; pc[i] = c; pb[i] = msb(v);
        }
        auto to_coord = [&](U64 v) -> U64 {
            if (mod_u && ((v >> msb(mod_u)) & 1ULL)) v ^= mod_u;
            U64 c = 0;
            for (int i = 0; i < d; ++i) if ((v >> pb[i]) & 1ULL) { v ^= pv[i]; c ^= pc[i]; }
            assert(v == 0);
            return c;
        };
        std::vector<U64> A(d, 0ULL);
        for (auto [a, b] : pairs) {
            U64 ca = to_coord(a), cb = to_coord(b);
            for (int i = 0; i < d; ++i) {
                U64 row = 0;
                if ((ca >> i) & 1ULL) row ^= cb;
                if ((cb >> i) & 1ULL) row ^= ca;
                A[i] ^= row;
            }
        }
        for (int i = 0; i < d; ++i) A[i] &= ~(1ULL << i);

        std::vector<int> perm(d);
        std::iota(perm.begin(), perm.end(), 0);
        if (randomize) {
            for (int i = d - 1; i > 0; --i) std::swap(perm[i], perm[rng.pick(i + 1)]);
        }
        auto from_coord = [&](U64 c) -> U64 {
            U64 v = 0;
            while (c) { int i = std::countr_zero(c); v ^= basis[i]; c &= c - 1; }
            return v;
        };

        out.clear();
        while (true) {
            int pi = -1, pj = -1;
            for (int ii = 0; ii < d && pi < 0; ++ii) {
                int i = perm[ii];
                if (!A[i]) continue;
                pi = i;
                if (randomize) {
                    int cnt = std::popcount(A[i]);
                    int pick_k = rng.pick(cnt);
                    U64 m = A[i];
                    while (pick_k--) m &= m - 1;
                    pj = std::countr_zero(m);
                } else {
                    pj = std::countr_zero(A[i]);
                }
            }
            if (pi < 0) break;
            U64 x = A[pj], y = A[pi];
            out.push_back({from_coord(x), from_coord(y)});
            for (int p = 0; p < d; ++p) {
                U64 delta = 0;
                if ((x >> p) & 1ULL) delta ^= y;
                if ((y >> p) & 1ULL) delta ^= x;
                A[p] ^= delta;
            }
        }
        return static_cast<int>(out.size());
    }
};

// ============================================================================
// Exact Mod-Norm-Span Absorber for Norm-Coupled Phase Oracles (R_free > 0)
// ============================================================================
struct NormSpan {
    bool active = false;
    U64 ab_mask = 0;
    int d_ab = 0;
    std::vector<int> ab_bits;
    int bit_to_local[64];
    int n_pairs = 0;
    int n_words = 0;
    // RREF basis of span{l_t ^ r_t} in Lambda^2(U_ab)
    std::vector<std::vector<U64>> piv_vec;
    std::vector<int> piv_pos;
    std::vector<U64> piv_slots; // bitmask of free slots t (supports up to 64 free slots!)

    void init(const std::vector<FreeSlot>& F) {
        if (F.empty()) { active = false; return; }
        assert(F.size() <= 64);
        active = true;
        ab_mask = 0;
        for (const auto& f : F) ab_mask |= f.l | f.r;
        std::memset(bit_to_local, -1, sizeof(bit_to_local));
        ab_bits.clear();
        for (int b = 0; b < 64; ++b) {
            if ((ab_mask >> b) & 1ULL) {
                bit_to_local[b] = static_cast<int>(ab_bits.size());
                ab_bits.push_back(b);
            }
        }
        d_ab = static_cast<int>(ab_bits.size());
        n_pairs = d_ab * (d_ab - 1) / 2;
        n_words = (n_pairs + 63) / 64;
        piv_vec.clear(); piv_pos.clear(); piv_slots.clear();

        for (size_t t = 0; t < F.size(); ++t) {
            std::vector<U64> v = encode_wedge(F[t].l, F[t].r);
            U64 sm = (1ULL << t);
            for (size_t i = 0; i < piv_vec.size(); ++i) {
                int p = piv_pos[i];
                if ((v[p >> 6] >> (p & 63)) & 1ULL) {
                    for (int w = 0; w < n_words; ++w) v[w] ^= piv_vec[i][w];
                    sm ^= piv_slots[i];
                }
            }
            int lead = leading_bit(v);
            if (lead >= 0) {
                piv_vec.push_back(std::move(v));
                piv_pos.push_back(lead);
                piv_slots.push_back(sm);
            }
        }
    }

    inline int pair_index(int i, int j) const {
        // 0 <= i < j < d_ab
        return i * (2 * d_ab - i - 1) / 2 + (j - i - 1);
    }

    std::vector<U64> encode_wedge(U64 a, U64 b) const {
        std::vector<U64> v(n_words, 0ULL);
        U64 la = 0, lb = 0;
        for (int k = 0; k < d_ab; ++k) {
            if ((a >> ab_bits[k]) & 1ULL) la |= (1ULL << k);
            if ((b >> ab_bits[k]) & 1ULL) lb |= (1ULL << k);
        }
        int idx = 0;
        for (int i = 0; i < d_ab; ++i) {
            int ai = (la >> i) & 1, bi = (lb >> i) & 1;
            for (int j = i + 1; j < d_ab; ++j, ++idx) {
                int aj = (la >> j) & 1, bj = (lb >> j) & 1;
                if ((ai & bj) ^ (bi & aj)) v[idx >> 6] |= (1ULL << (idx & 63));
            }
        }
        return v;
    }

    static int leading_bit(const std::vector<U64>& v) {
        for (int w = static_cast<int>(v.size()) - 1; w >= 0; --w) {
            if (v[w]) return (w << 6) + msb(v[w]);
        }
        return -1;
    }

    // Reduce v modulo span(F), returning used free-slot mask; v is modified to remainder.
    U64 reduce(std::vector<U64>& v) const {
        U64 sm = 0;
        for (size_t i = 0; i < piv_vec.size(); ++i) {
            int p = piv_pos[i];
            if ((v[p >> 6] >> (p & 63)) & 1ULL) {
                for (int w = 0; w < n_words; ++w) v[w] ^= piv_vec[i][w];
                sm ^= piv_slots[i];
            }
        }
        return sm;
    }

    // Exact Mod-Norm-Span absorption over ALL planes in Z that lie in Lambda^2(U_ab) x S*!
    bool absorb(std::vector<Plane>& Z, std::vector<FreeSlot>& F, U64 target_mask,
                Rng& rng, long long& absorbed) const {
        if (!active) return false;
        // 1. Fast single-plane direct check (if any plane's 2-form lies completely in span(F))
        bool any = false;
        for (int i = 0; i < static_cast<int>(Z.size()); ++i) {
            U64 x, y, z;
            if (!extract_semimixed_parts(Z[i], target_mask, x, y, z)) continue;
            if (((x | y) & ~ab_mask) != 0ULL) continue;
            auto v = encode_wedge(x, y);
            U64 sm = reduce(v);
            if (leading_bit(v) < 0) {
                // Entire plane absorbed into free slots!
                for (size_t t = 0; t < F.size(); ++t) {
                    if ((sm >> t) & 1ULL) F[t].w ^= z;
                }
                Z[i] = Z.back(); Z.pop_back(); --i;
                absorbed++; any = true;
            }
        }
        // 2. Multi-plane collective absorption for all remaining planes in Lambda^2(U_ab) x S*
        std::vector<int> ab_idxs;
        for (int i = 0; i < static_cast<int>(Z.size()); ++i) {
            U64 x, y, z;
            if (extract_semimixed_parts(Z[i], target_mask, x, y, z) && (((x | y) & ~ab_mask) == 0ULL)) {
                ab_idxs.push_back(i);
            }
        }
        if (ab_idxs.size() >= 2) {
            // Group by output bits in target_mask
            std::vector<int> s_bits;
            for (int b = 0; b < 64; ++b) if ((target_mask >> b) & 1ULL) s_bits.push_back(b);
            std::vector<std::vector<U64>> slice_v(s_bits.size(), std::vector<U64>(n_words, 0ULL));
            for (int idx : ab_idxs) {
                U64 x, y, z;
                extract_semimixed_parts(Z[idx], target_mask, x, y, z);
                auto v = encode_wedge(x, y);
                for (size_t si = 0; si < s_bits.size(); ++si) {
                    if ((z >> s_bits[si]) & 1ULL) {
                        for (int w = 0; w < n_words; ++w) slice_v[si][w] ^= v[w];
                    }
                }
            }
            // Reduce every slice modulo span(F)
            std::vector<U64> delta_slots(s_bits.size(), 0ULL);
            bool all_zero = true;
            for (size_t si = 0; si < s_bits.size(); ++si) {
                delta_slots[si] = reduce(slice_v[si]);
                if (leading_bit(slice_v[si]) >= 0) all_zero = false;
            }
            if (all_zero) {
                // ENTIRE cluster of ab_idxs collapses into F for ZERO CCZ!
                for (size_t si = 0; si < s_bits.size(); ++si) {
                    U64 sm = delta_slots[si];
                    U64 sb = (1ULL << s_bits[si]);
                    for (size_t t = 0; t < F.size(); ++t) {
                        if ((sm >> t) & 1ULL) F[t].w ^= sb;
                    }
                }
                std::sort(ab_idxs.rbegin(), ab_idxs.rend());
                for (int idx : ab_idxs) { Z[idx] = Z.back(); Z.pop_back(); }
                absorbed += static_cast<long long>(ab_idxs.size());
                any = true;
            } else {
                // Check if factoring the reduced nonzero slices gives strictly fewer planes!
                // Deduplicate identical nonzero slice_v vectors to share outputs!
                std::vector<std::pair<std::vector<U64>, U64>> uniq;
                for (size_t si = 0; si < s_bits.size(); ++si) {
                    if (leading_bit(slice_v[si]) < 0) continue;
                    U64 sb = (1ULL << s_bits[si]);
                    bool found = false;
                    for (auto& [uv, uw] : uniq) {
                        if (uv == slice_v[si]) { uw |= sb; found = true; break; }
                    }
                    if (!found) uniq.push_back({slice_v[si], sb});
                }
                std::vector<Plane> repl;
                for (auto& [uv, uw] : uniq) {
                    // Decode uv back to raw pairs and run Symplectic2::factorize
                    std::vector<std::pair<U64, U64>> raw_p;
                    int idx = 0;
                    for (int i = 0; i < d_ab; ++i) {
                        for (int j = i + 1; j < d_ab; ++j, ++idx) {
                            if ((uv[idx >> 6] >> (idx & 63)) & 1ULL) {
                                raw_p.push_back({1ULL << ab_bits[i], 1ULL << ab_bits[j]});
                            }
                        }
                    }
                    std::vector<std::pair<U64, U64>> fac;
                    Symplectic2::factorize(raw_p, 0ULL, fac, rng, false);
                    for (auto [fx, fy] : fac) {
                        Plane p{fx, fy, uw};
                        if (p.canonicalize()) repl.push_back(p);
                    }
                }
                if (repl.size() < ab_idxs.size()) {
                    for (size_t si = 0; si < s_bits.size(); ++si) {
                        U64 sm = delta_slots[si];
                        U64 sb = (1ULL << s_bits[si]);
                        for (size_t t = 0; t < F.size(); ++t) {
                            if ((sm >> t) & 1ULL) F[t].w ^= sb;
                        }
                    }
                    int dropped = static_cast<int>(ab_idxs.size() - repl.size());
                    std::sort(ab_idxs.rbegin(), ab_idxs.rend());
                    for (int idx : ab_idxs) { Z[idx] = Z.back(); Z.pop_back(); }
                    for (const auto& p : repl) Z.push_back(p);
                    absorbed += dropped;
                    any = true;
                }
            }
        }
        return any;
    }
};

// ============================================================================
// Fast Vector-Bucket Reduction & Flip-Pair Finder (O(n log n)!)
// ============================================================================
struct VecEntry {
    U64 vec;
    int idx;
    bool operator<(const VecEntry& o) const {
        return (vec != o.vec) ? (vec < o.vec) : (idx < o.idx);
    }
};

static bool reduce_planes_fast(std::vector<Plane>& Z, U64 target_mask, bool semimixed_only,
                               long long& merges, long long& cancels) {
    bool any = false;
    bool changed = true;
    std::vector<VecEntry> entries;
    while (changed) {
        changed = false;
        for (int i = 0; i < static_cast<int>(Z.size()); ++i) {
            if (!Z[i].canonicalize()) {
                Z[i] = Z.back(); Z.pop_back(); --i;
                cancels++; changed = true; any = true;
            }
        }
        int n = static_cast<int>(Z.size());
        if (n < 2) break;

        entries.clear();
        entries.reserve(n * 7);
        for (int i = 0; i < n; ++i) {
            U64 v[7]; Z[i].all7(v);
            for (int k = 0; k < 7; ++k) entries.push_back({v[k], i});
        }
        std::sort(entries.begin(), entries.end());

        // Find any pair (j < i) sharing >= 2 distinct vectors (i.e. dim >= 2 or exact duplicate!)
        // Wait: if two planes share >= 2 vectors, they appear together in at least 3 equal-vec runs!
        // We check adjacent pairs inside each equal-vec run using a small pair test on Z[j], Z[i]!
        for (size_t s = 0; s < entries.size() && !changed; ) {
            size_t e = s + 1;
            while (e < entries.size() && entries[e].vec == entries[s].vec) ++e;
            if (e - s >= 2) {
                for (size_t a = s; a < e && !changed; ++a) {
                    int ia = entries[a].idx;
                    U64 va[7]; Z[ia].all7(va);
                    for (size_t b = a + 1; b < e; ++b) {
                        int ib = entries[b].idx;
                        if (ia == ib) continue;
                        int hi = std::max(ia, ib), lo = std::min(ia, ib);
                        U64 hits[7]; int hc = 0;
                        for (int k = 0; k < 7; ++k) if (Z[ib].contains(va[k])) hits[hc++] = va[k];
                        if (hc == 7) {
                            Z[hi] = Z.back(); Z.pop_back();
                            Z[lo] = Z.back(); Z.pop_back();
                            cancels += 2; changed = true; any = true; break;
                        }
                        if (hc == 3) {
                            U64 u = hits[0], v = hits[1];
                            Plane m{u, v, Z[hi].third_with(u, v) ^ Z[lo].third_with(u, v)};
                            if (!m.canonicalize()) {
                                Z[hi] = Z.back(); Z.pop_back();
                                Z[lo] = Z.back(); Z.pop_back();
                                cancels += 2; changed = true; any = true; break;
                            }
                            if (!semimixed_only || plane_is_semimixed(m, target_mask)) {
                                Z[lo] = m;
                                Z[hi] = Z.back(); Z.pop_back();
                                merges++; changed = true; any = true; break;
                            }
                        }
                    }
                }
            }
            s = e;
        }
    }
    return any;
}

// Nonlocal Move A: Exact d<=6 + d=7 Subspace Refactorization
static bool try_nonlocal_subspace_refactor(std::vector<Plane>& Z, const Small6Solver& s6,
                                           U64 target_mask, bool semimixed_only, Rng& rng,
                                           long long& nl_attempts, long long& nl_hits,
                                           long long& nl_drops) {
    int n = static_cast<int>(Z.size());
    if (n < 3) return false;
    int seed_idx = rng.pick(n);
    std::vector<int> cluster = {seed_idx};
    std::vector<uint8_t> used(n, 0);
    used[seed_idx] = 1;

    U64 pv[64], basis[64];
    int pb[64];
    int d = 0;
    auto add_vec = [&](U64 v) {
        U64 orig = v;
        for (int i = 0; i < d; ++i) if ((v >> pb[i]) & 1ULL) v ^= pv[i];
        if (v) { pv[d] = v; pb[d] = msb(v); basis[d] = orig; d++; }
    };
    auto extra_dim = [&](const Plane& p) -> int {
        U64 tpv[3]; int tpb[3]; int ex = 0;
        U64 vs[3] = {p.a, p.b, p.c};
        for (int k = 0; k < 3; ++k) {
            U64 v = vs[k];
            for (int i = 0; i < d; ++i) if ((v >> pb[i]) & 1ULL) v ^= pv[i];
            for (int i = 0; i < ex; ++i) if ((v >> tpb[i]) & 1ULL) v ^= tpv[i];
            if (v) { tpv[ex] = v; tpb[ex] = msb(v); ex++; }
        }
        return ex;
    };

    add_vec(Z[seed_idx].a); add_vec(Z[seed_idx].b); add_vec(Z[seed_idx].c);
    int max_dim = rng.pick(3) == 0 ? 7 : 6;
    while (true) {
        int best_j = -1, best_ex = 99, ties = 0;
        for (int j = 0; j < n; ++j) {
            if (used[j]) continue;
            int ex = extra_dim(Z[j]);
            if (d + ex <= max_dim) {
                if (ex < best_ex) { best_ex = ex; best_j = j; ties = 1; }
                else if (ex == best_ex && rng.pick(++ties) == 0) { best_j = j; }
            }
        }
        if (best_j < 0) break;
        used[best_j] = 1;
        cluster.push_back(best_j);
        add_vec(Z[best_j].a); add_vec(Z[best_j].b); add_vec(Z[best_j].c);
    }

    int k = static_cast<int>(cluster.size());
    if (k < 3 || (d == 7 && k < 4)) return false;
    nl_attempts++;

    U64 pc[64];
    for (int i = 0; i < d; ++i) {
        U64 v = basis[i], c = (1ULL << i);
        for (int j = 0; j < i; ++j) if ((v >> pb[j]) & 1ULL) { v ^= pv[j]; c ^= pc[j]; }
        pc[i] = c;
    }
    auto to_local = [&](U64 v) -> uint8_t {
        U64 c = 0;
        for (int i = 0; i < d; ++i) if ((v >> pb[i]) & 1ULL) { v ^= pv[i]; c ^= pc[i]; }
        assert(v == 0);
        return static_cast<uint8_t>(c);
    };
    auto from_local = [&](uint8_t c) -> U64 {
        U64 v = 0;
        for (int i = 0; i < d; ++i) if ((c >> i) & 1) v ^= basis[i];
        return v;
    };

    std::vector<std::array<uint8_t, 3>> sol;
    int r_new = 999;

    if (d <= 6) {
        U32 omega = 0;
        for (int idx : cluster) omega ^= s6.encode(to_local(Z[idx].a), to_local(Z[idx].b), to_local(Z[idx].c));
        r_new = s6.solve(omega, sol, rng, true);
    } else {
        CubicTensor T7;
        T7.init(7);
        for (int idx : cluster) T7.add_plane(to_local(Z[idx].a), to_local(Z[idx].b), to_local(Z[idx].c));
        int best_c = -1, best_srank = 99;
        std::vector<std::pair<U64, U64>> best_spairs;
        int c_start = rng.pick(7);
        for (int cs = 0; cs < 7; ++cs) {
            int cb = (c_start + cs) % 7;
            U64 A6[6] = {};
            int pidx = 0;
            for (int i = 0; i < 7; ++i) {
                for (int j = i + 1; j < 7; ++j, ++pidx) {
                    U64 row = T7.rows[pidx];
                    while (row) {
                        int kk = std::countr_zero(row); row &= row - 1;
                        if (i == cb || j == cb || kk == cb) {
                            int x = (i == cb) ? j : i;
                            int y = (kk == cb) ? j : kk;
                            int ix = (x > cb) ? (x - 1) : x;
                            int iy = (y > cb) ? (y - 1) : y;
                            A6[ix] ^= (1ULL << iy);
                            A6[iy] ^= (1ULL << ix);
                        }
                    }
                }
            }
            std::vector<std::pair<U64, U64>> raw_pairs, sp;
            for (int i = 0; i < 6; ++i)
                for (int j = i + 1; j < 6; ++j)
                    if ((A6[i] >> j) & 1ULL) raw_pairs.push_back({1ULL << i, 1ULL << j});
            int sr = Symplectic2::factorize(raw_pairs, 0ULL, sp, rng, true);
            if (sr < best_srank) { best_srank = sr; best_c = cb; best_spairs = sp; if (sr <= 1) break; }
        }
        std::array<int, 6> map6;
        int m = 0;
        for (int b = 0; b < 7; ++b) if (b != best_c) map6[m++] = b;
        auto lift6 = [&](uint8_t x6) -> uint8_t {
            uint8_t r = 0;
            for (int b = 0; b < 6; ++b) if ((x6 >> b) & 1) r |= (1U << map6[b]);
            return r;
        };
        U32 base6 = 0;
        int pidx = 0;
        for (int i = 0; i < 7; ++i) {
            for (int j = i + 1; j < 7; ++j, ++pidx) {
                U64 row = T7.rows[pidx];
                while (row) {
                    int kk = std::countr_zero(row); row &= row - 1;
                    if (i != best_c && j != best_c && kk != best_c) {
                        int ii = (i > best_c) ? i - 1 : i;
                        int jj = (j > best_c) ? j - 1 : j;
                        int k2 = (kk > best_c) ? kk - 1 : kk;
                        base6 |= (1U << s6.tri_idx[ii][jj][k2]);
                    }
                }
            }
        }
        if (best_srank == 0) {
            std::vector<std::array<uint8_t, 3>> sol6;
            r_new = s6.solve(base6, sol6, rng, true);
            for (auto& a3 : sol6) sol.push_back({lift6(a3[0]), lift6(a3[1]), lift6(a3[2])});
        } else if (best_srank == 1) {
            uint8_t u6 = static_cast<uint8_t>(best_spairs[0].first);
            uint8_t v6 = static_cast<uint8_t>(best_spairs[0].second);
            int best_h = 0, best_rem_r = 4, h_start = rng.pick(64);
            for (int hs = 0; hs < 64; ++hs) {
                uint8_t h = static_cast<uint8_t>((h_start + hs) & 63);
                U32 rem = base6 ^ s6.encode(h, u6, v6);
                if (rem == 0) { best_h = h; best_rem_r = 0; break; }
                if (s6.code_to_idx[rem] >= 0) { if (best_rem_r > 1) { best_h = h; best_rem_r = 1; } }
                else if (best_rem_r > 2) {
                    for (U32 code : s6.codes) {
                        if (s6.code_to_idx[rem ^ code] >= 0) { best_h = h; best_rem_r = 2; break; }
                    }
                }
            }
            U32 rem = base6 ^ s6.encode(static_cast<uint8_t>(best_h), u6, v6);
            std::vector<std::array<uint8_t, 3>> sol6;
            r_new = 1 + s6.solve(rem, sol6, rng, true);
            sol.push_back({static_cast<uint8_t>((1U << best_c) | lift6(static_cast<uint8_t>(best_h))),
                           lift6(u6), lift6(v6)});
            for (auto& a3 : sol6) sol.push_back({lift6(a3[0]), lift6(a3[1]), lift6(a3[2])});
        } else if (best_srank == 2 && k >= 4) {
            uint8_t u1 = static_cast<uint8_t>(best_spairs[0].first), v1 = static_cast<uint8_t>(best_spairs[0].second);
            uint8_t u2 = static_cast<uint8_t>(best_spairs[1].first), v2 = static_cast<uint8_t>(best_spairs[1].second);
            uint8_t bh1 = 0, bh2 = 0; int best_r6 = 4;
            for (int tr = 0; tr < 24 && best_r6 > 1; ++tr) {
                uint8_t h1 = static_cast<uint8_t>(rng.pick(64)), h2 = static_cast<uint8_t>(rng.pick(64));
                U32 rem = base6 ^ s6.encode(h1, u1, v1) ^ s6.encode(h2, u2, v2);
                if (rem == 0) { bh1 = h1; bh2 = h2; best_r6 = 0; break; }
                if (s6.code_to_idx[rem] >= 0) { bh1 = h1; bh2 = h2; best_r6 = 1; break; }
                if (best_r6 > 2) {
                    for (U32 code : s6.codes) {
                        if (s6.code_to_idx[rem ^ code] >= 0) { bh1 = h1; bh2 = h2; best_r6 = 2; break; }
                    }
                }
            }
            U32 rem = base6 ^ s6.encode(bh1, u1, v1) ^ s6.encode(bh2, u2, v2);
            std::vector<std::array<uint8_t, 3>> sol6;
            r_new = 2 + s6.solve(rem, sol6, rng, true);
            sol.push_back({static_cast<uint8_t>((1U << best_c) | lift6(bh1)), lift6(u1), lift6(v1)});
            sol.push_back({static_cast<uint8_t>((1U << best_c) | lift6(bh2)), lift6(u2), lift6(v2)});
            for (auto& a3 : sol6) sol.push_back({lift6(a3[0]), lift6(a3[1]), lift6(a3[2])});
        } else {
            return false;
        }
    }

    if (r_new > k) return false;
    std::vector<Plane> repl;
    repl.reserve(r_new);
    for (auto& arr : sol) {
        Plane p{from_local(arr[0]), from_local(arr[1]), from_local(arr[2])};
        bool ok = p.canonicalize();
        assert(ok);
        if (semimixed_only && !plane_is_semimixed(p, target_mask)) return false;
        repl.push_back(p);
    }
    std::sort(cluster.rbegin(), cluster.rend());
    for (int idx : cluster) { Z[idx] = Z.back(); Z.pop_back(); }
    for (const auto& p : repl) Z.push_back(p);
    nl_hits++;
    if (r_new < k) nl_drops += (k - r_new);
    return true;
}

// Nonlocal Move B: Common-Vector Symplectic Cluster Refactorization
static bool try_symplectic_cluster_refactor(std::vector<Plane>& Z, U64 target_mask,
                                            bool semimixed_only, Rng& rng,
                                            long long& sym_attempts, long long& sym_hits,
                                            long long& sym_drops) {
    int n = static_cast<int>(Z.size());
    if (n < 3) return false;
    std::vector<VecEntry> entries;
    entries.reserve(n * 7);
    for (int i = 0; i < n; ++i) {
        U64 v[7]; Z[i].all7(v);
        for (int k = 0; k < 7; ++k) entries.push_back({v[k], i});
    }
    std::sort(entries.begin(), entries.end());

    std::vector<std::pair<U64, std::pair<size_t, size_t>>> runs;
    for (size_t s = 0; s < entries.size(); ) {
        size_t e = s + 1;
        while (e < entries.size() && entries[e].vec == entries[s].vec) ++e;
        if (e - s >= 3) {
            U64 u = entries[s].vec;
            if (!semimixed_only || (u & target_mask) == 0ULL || (u & ~target_mask) == 0ULL) {
                runs.push_back({u, {s, e}});
            }
        }
        s = e;
    }
    if (runs.empty()) return false;
    auto [u, rng_se] = runs[rng.pick(static_cast<int>(runs.size()))];
    std::vector<int> idxs;
    for (size_t k = rng_se.first; k < rng_se.second; ++k) idxs.push_back(entries[k].idx);
    int m = static_cast<int>(idxs.size());
    sym_attempts++;

    std::vector<std::pair<U64, U64>> pairs, factored;
    pairs.reserve(m);
    for (int idx : idxs) {
        U64 x, y; Z[idx].basis_with(u, x, y);
        pairs.push_back({x, y});
    }
    int r_new = Symplectic2::factorize(pairs, u, factored, rng, true);
    if (r_new > m) return false;

    std::vector<Plane> repl;
    for (auto [x, y] : factored) {
        Plane p{u, x, y};
        bool ok = p.canonicalize();
        assert(ok);
        if (semimixed_only && !plane_is_semimixed(p, target_mask)) return false;
        repl.push_back(p);
    }
    std::sort(idxs.rbegin(), idxs.rend());
    for (int idx : idxs) { Z[idx] = Z.back(); Z.pop_back(); }
    for (const auto& p : repl) Z.push_back(p);
    sym_hits++;
    if (r_new < m) sym_drops += (m - r_new);
    return true;
}

// Nonlocal Move C: Hyperplane-Cut Crossing-Slice Refactorization (works even with ZERO shared vectors!)
// Pick a coordinate bit c; collect a subset S of m in [3, 6] planes crossing bit c (v_c = 1);
// decompose W_i = (e_c + h_i) ^ u_i ^ v_i with h_i, u_i, v_i in H = {v_c = 0};
// factor the crossing slice Sigma = sum (u_i ^ v_i) via Symplectic2::factorize into r <= m pairs.
// If r < m AND the interior span of {h_i, u_i, v_i} has dim <= 6, solve Delta in Small6Solver!
static bool try_hyperplane_cut_refactor(std::vector<Plane>& Z, int N, const Small6Solver& s6,
                                        U64 target_mask, bool semimixed_only, Rng& rng,
                                        long long& hp_attempts, long long& hp_hits,
                                        long long& hp_drops) {
    int n = static_cast<int>(Z.size());
    if (n < 3) return false;
    int cb = rng.pick(N);
    U64 ebit = (1ULL << cb);
    std::vector<int> crossing;
    for (int i = 0; i < n; ++i) {
        if ((Z[i].a | Z[i].b | Z[i].c) & ebit) crossing.push_back(i);
    }
    if (crossing.size() < 3) return false;
    // Pick a seed crossing plane and greedily add crossing planes keeping interior dim in H <= 6!
    int s0 = crossing[rng.pick(static_cast<int>(crossing.size()))];
    auto decompose_cross = [&](const Plane& p, U64& h, U64& u, U64& v) {
        // Put the unique vector with bit cb = 1 into (ebit | h), and the 2-plane in H into (u, v)
        U64 a = p.a, b = p.b, c = p.c;
        if (!(a & ebit)) {
            if (b & ebit) std::swap(a, b);
            else std::swap(a, c);
        }
        if (b & ebit) b ^= a;
        if (c & ebit) c ^= a;
        h = a ^ ebit;
        u = b; v = c;
    };

    U64 pv[64], basis[64]; int pb[64]; int d = 0;
    auto add_v = [&](U64 v) {
        U64 orig = v;
        for (int i = 0; i < d; ++i) if ((v >> pb[i]) & 1ULL) v ^= pv[i];
        if (v) { pv[d] = v; pb[d] = msb(v); basis[d] = orig; d++; }
    };
    auto extra_v3 = [&](U64 x, U64 y, U64 z) -> int {
        U64 tpv[3]; int tpb[3]; int ex = 0;
        U64 arr[3] = {x, y, z};
        for (int k = 0; k < 3; ++k) {
            U64 v = arr[k];
            for (int i = 0; i < d; ++i) if ((v >> pb[i]) & 1ULL) v ^= pv[i];
            for (int i = 0; i < ex; ++i) if ((v >> tpb[i]) & 1ULL) v ^= tpv[i];
            if (v) { tpv[ex] = v; tpb[ex] = msb(v); ex++; }
        }
        return ex;
    };

    std::vector<int> sel = {s0};
    std::vector<std::array<U64, 3>> huv;
    { U64 h, u, v; decompose_cross(Z[s0], h, u, v); huv.push_back({h, u, v}); add_v(h); add_v(u); add_v(v); }
    if (d > 6) return false;

    for (int idx : crossing) {
        if (idx == s0) continue;
        U64 h, u, v; decompose_cross(Z[idx], h, u, v);
        if (d + extra_v3(h, u, v) <= 6) {
            sel.push_back(idx);
            huv.push_back({h, u, v});
            add_v(h); add_v(u); add_v(v);
            if (sel.size() >= 6) break;
        }
    }
    int m = static_cast<int>(sel.size());
    if (m < 3) return false;
    hp_attempts++;

    // Factor crossing slice Sigma = sum (u_i ^ v_i) in H
    std::vector<std::pair<U64, U64>> raw_uv, fac_uv;
    for (auto& a3 : huv) raw_uv.push_back({a3[1], a3[2]});
    int r_sig = Symplectic2::factorize(raw_uv, 0ULL, fac_uv, rng, true);
    if (r_sig > 2 || r_sig >= m) return false; // only fire when hyperplane slice genuinely compresses!

    // Local coordinates in basis (dim d <= 6)
    U64 pc[64];
    for (int i = 0; i < d; ++i) {
        U64 v = basis[i], c = (1ULL << i);
        for (int j = 0; j < i; ++j) if ((v >> pb[j]) & 1ULL) { v ^= pv[j]; c ^= pc[j]; }
        pc[i] = c;
    }
    auto to_loc = [&](U64 v) -> uint8_t {
        U64 c = 0;
        for (int i = 0; i < d; ++i) if ((v >> pb[i]) & 1ULL) { v ^= pv[i]; c ^= pc[i]; }
        return static_cast<uint8_t>(c);
    };
    auto from_loc = [&](uint8_t c) -> U64 {
        U64 v = 0;
        for (int i = 0; i < d; ++i) if ((c >> i) & 1) v ^= basis[i];
        return v;
    };

    // Interior 3-form base6 = sum (h_i ^ u_i ^ v_i)
    U32 base6 = 0;
    for (auto& a3 : huv) base6 ^= s6.encode(to_loc(a3[0]), to_loc(a3[1]), to_loc(a3[2]));

    std::vector<Plane> repl;
    int r_new = 999;
    if (r_sig == 0) {
        std::vector<std::array<uint8_t, 3>> sol6;
        r_new = s6.solve(base6, sol6, rng, true);
        for (auto& a3 : sol6) repl.push_back(Plane{from_loc(a3[0]), from_loc(a3[1]), from_loc(a3[2])});
    } else if (r_sig == 1) {
        uint8_t u1 = to_loc(fac_uv[0].first), v1 = to_loc(fac_uv[0].second);
        uint8_t bh = 0; int br = 4;
        int lim = (1 << d);
        for (int h = 0; h < lim; ++h) {
            U32 rem = base6 ^ s6.encode(static_cast<uint8_t>(h), u1, v1);
            if (rem == 0) { bh = static_cast<uint8_t>(h); br = 0; break; }
            if (s6.code_to_idx[rem] >= 0) { if (br > 1) { bh = static_cast<uint8_t>(h); br = 1; } }
            else if (br > 2) {
                for (U32 code : s6.codes) if (s6.code_to_idx[rem ^ code] >= 0) { bh = static_cast<uint8_t>(h); br = 2; break; }
            }
        }
        U32 rem = base6 ^ s6.encode(bh, u1, v1);
        std::vector<std::array<uint8_t, 3>> sol6;
        r_new = 1 + s6.solve(rem, sol6, rng, true);
        repl.push_back(Plane{ebit | from_loc(bh), fac_uv[0].first, fac_uv[0].second});
        for (auto& a3 : sol6) repl.push_back(Plane{from_loc(a3[0]), from_loc(a3[1]), from_loc(a3[2])});
    } else {
        // r_sig == 2, m >= 3
        uint8_t u1 = to_loc(fac_uv[0].first), v1 = to_loc(fac_uv[0].second);
        uint8_t u2 = to_loc(fac_uv[1].first), v2 = to_loc(fac_uv[1].second);
        uint8_t bh1 = 0, bh2 = 0; int br = 4;
        int lim = (1 << d);
        for (int tr = 0; tr < 32 && br > 0; ++tr) {
            uint8_t h1 = static_cast<uint8_t>(rng.pick(lim));
            uint8_t h2 = static_cast<uint8_t>(rng.pick(lim));
            U32 rem = base6 ^ s6.encode(h1, u1, v1) ^ s6.encode(h2, u2, v2);
            if (rem == 0) { bh1 = h1; bh2 = h2; br = 0; break; }
            if (s6.code_to_idx[rem] >= 0) { if (br > 1) { bh1 = h1; bh2 = h2; br = 1; } }
            else if (br > 2) {
                for (U32 code : s6.codes) if (s6.code_to_idx[rem ^ code] >= 0) { bh1 = h1; bh2 = h2; br = 2; break; }
            }
        }
        U32 rem = base6 ^ s6.encode(bh1, u1, v1) ^ s6.encode(bh2, u2, v2);
        std::vector<std::array<uint8_t, 3>> sol6;
        r_new = 2 + s6.solve(rem, sol6, rng, true);
        repl.push_back(Plane{ebit | from_loc(bh1), fac_uv[0].first, fac_uv[0].second});
        repl.push_back(Plane{ebit | from_loc(bh2), fac_uv[1].first, fac_uv[1].second});
        for (auto& a3 : sol6) repl.push_back(Plane{from_loc(a3[0]), from_loc(a3[1]), from_loc(a3[2])});
    }

    if (r_new > m) return false;
    for (auto& p : repl) {
        bool ok = p.canonicalize(); assert(ok);
        if (semimixed_only && !plane_is_semimixed(p, target_mask)) return false;
    }
    std::sort(sel.rbegin(), sel.rend());
    for (int idx : sel) { Z[idx] = Z.back(); Z.pop_back(); }
    for (const auto& p : repl) Z.push_back(p);
    hp_hits++;
    if (r_new < m) hp_drops += (m - r_new);
    return true;
}

// Nonlocal Move D: 2-Plane Pencil Bridge in Lambda^3(F_2^N) (works at ANY dimension d <= 64!)
// Exact identity: for any two linearly independent vectors u1, u2 and any 2-form M' in Lambda^2(F_2^N / span(u1,u2)):
//   u1 ^ M1 + u2 ^ M2 + (u1^u2) ^ M3 == u1 ^ (M1^M') + u2 ^ (M2^M') + (u1^u2) ^ (M3^M').
// Combines factors across non-intersecting clusters along the three rays u1, u2, u1^u2 simultaneously!
static bool try_pencil_bridge_refactor(std::vector<Plane>& Z, U64 target_mask,
                                       bool semimixed_only, Rng& rng,
                                       long long& pb_attempts, long long& pb_hits,
                                       long long& pb_drops) {
    int n = static_cast<int>(Z.size());
    if (n < 3) return false;
    // Build vector -> plane list map
    std::vector<VecEntry> entries;
    entries.reserve(n * 7);
    for (int i = 0; i < n; ++i) {
        U64 v[7]; Z[i].all7(v);
        for (int k = 0; k < 7; ++k) entries.push_back({v[k], i});
    }
    std::sort(entries.begin(), entries.end());

    // Collect distinct vectors and their plane lists
    std::vector<U64> uniq_v;
    std::vector<std::pair<size_t, size_t>> runs;
    for (size_t s = 0; s < entries.size(); ) {
        size_t e = s + 1;
        while (e < entries.size() && entries[e].vec == entries[s].vec) ++e;
        uniq_v.push_back(entries[s].vec);
        runs.push_back({s, e});
        s = e;
    }
    int nv = static_cast<int>(uniq_v.size());
    if (nv < 3) return false;

    auto find_vec = [&](U64 v) -> int {
        auto it = std::lower_bound(uniq_v.begin(), uniq_v.end(), v);
        if (it != uniq_v.end() && *it == v) return static_cast<int>(it - uniq_v.begin());
        return -1;
    };

    // Sample pairs (u1, u2) such that at least 2 of {u1, u2, u1^u2} appear (ideally all 3, or 2 with >=2 planes!)
    U64 u1 = 0, u2 = 0;
    int r1 = -1, r2 = -1, r3 = -1;
    for (int tr = 0; tr < 48; ++tr) {
        int a = rng.pick(nv);
        int b = rng.pick(nv - 1); if (b >= a) b++;
        U64 va = uniq_v[a], vb = uniq_v[b];
        if (semimixed_only) {
            // Keep rays pure in target_mask or pure in ~target_mask
            bool a_z = (va & ~target_mask) == 0ULL, a_xy = (va & target_mask) == 0ULL;
            bool b_z = (vb & ~target_mask) == 0ULL, b_xy = (vb & target_mask) == 0ULL;
            if (!((a_z && b_z) || (a_xy && b_xy))) continue;
        }
        int c = find_vec(va ^ vb);
        if (c >= 0) {
            u1 = va; u2 = vb; r1 = a; r2 = b; r3 = c; break;
        }
        // Even if va^vb is not yet present, allow 2-ray bridge when both rays have >= 2 planes!
        if (r1 < 0 && (runs[a].second - runs[a].first) >= 2 && (runs[b].second - runs[b].first) >= 2) {
            u1 = va; u2 = vb; r1 = a; r2 = b; r3 = -1;
        }
    }
    if (r1 < 0) return false;
    U64 u3 = u1 ^ u2;

    // Collect disjoint plane indices assigned to ray 1 (u1), ray 2 (u2), ray 3 (u3)
    // Skip any plane that contains span(u1, u2) (i.e. both u1 and u2) because it already lies inside P!
    std::vector<int> c1, c2, c3;
    std::vector<uint8_t> seen(n, 0);
    auto collect_ray = [&](int r_idx, std::vector<int>& dst) {
        if (r_idx < 0) return;
        for (size_t k = runs[r_idx].first; k < runs[r_idx].second; ++k) {
            int idx = entries[k].idx;
            if (seen[idx]) continue;
            if (Z[idx].contains(u1) && Z[idx].contains(u2)) continue;
            seen[idx] = 1;
            dst.push_back(idx);
        }
    };
    collect_ray(r1, c1);
    collect_ray(r2, c2);
    collect_ray(r3, c3);
    int total_old = static_cast<int>(c1.size() + c2.size() + c3.size());
    if (total_old < 3 || ((c1.empty() ? 0 : 1) + (c2.empty() ? 0 : 1) + (c3.empty() ? 0 : 1)) < 2)
        return false;
    pb_attempts++;

    // Extract exact 2-form pair lists M1, M2, M3 (no mod_P projection so u1^u2^y terms are preserved identically!)
    auto extract_M = [&](const std::vector<int>& idxs, U64 ray) {
        std::vector<std::pair<U64, U64>> out;
        out.reserve(idxs.size());
        for (int idx : idxs) {
            U64 x, y; Z[idx].basis_with(ray, x, y);
            out.push_back({x, y});
        }
        return out;
    };
    auto M1 = extract_M(c1, u1);
    auto M2 = extract_M(c2, u2);
    auto M3 = extract_M(c3, u3);

    auto concat_M = [](const std::vector<std::pair<U64, U64>>& A,
                       const std::vector<std::pair<U64, U64>>& B) {
        std::vector<std::pair<U64, U64>> out = A;
        out.insert(out.end(), B.begin(), B.end());
        return out;
    };

    // Candidate shifts M' in Lambda^2(F_2^N):
    //   M1, M2, M3 (eliminates one ray completely!) or single rank-2 terms from M1, M2, M3
    std::vector<std::vector<std::pair<U64, U64>>> shifts;
    if (!M3.empty()) shifts.push_back(M3);
    if (!M1.empty()) shifts.push_back(M1);
    if (!M2.empty()) shifts.push_back(M2);
    if (!M1.empty()) shifts.push_back({M1[rng.pick(static_cast<int>(M1.size()))]});
    if (!M2.empty()) shifts.push_back({M2[rng.pick(static_cast<int>(M2.size()))]});
    if (!M3.empty()) shifts.push_back({M3[rng.pick(static_cast<int>(M3.size()))]});

    int best_cost = total_old + 1;
    std::vector<Plane> best_repl;
    int ties = 0;

    for (const auto& mp : shifts) {
        std::vector<std::pair<U64, U64>> f1, f2, f3;
        int k1 = Symplectic2::factorize(concat_M(M1, mp), u1, f1, rng, true);
        int k2 = Symplectic2::factorize(concat_M(M2, mp), u2, f2, rng, true);
        int k3 = Symplectic2::factorize(concat_M(M3, mp), u3, f3, rng, true);
        int cost = k1 + k2 + k3;
        if (cost <= total_old) {
            std::vector<Plane> cand;
            cand.reserve(cost);
            bool ok = true;
            auto push_fac = [&](U64 ray, const std::vector<std::pair<U64, U64>>& f) {
                for (auto [x, y] : f) {
                    Plane p{ray, x, y};
                    if (!p.canonicalize() || (semimixed_only && !plane_is_semimixed(p, target_mask))) {
                        ok = false; return;
                    }
                    cand.push_back(p);
                }
            };
            push_fac(u1, f1);
            if (ok) push_fac(u2, f2);
            if (ok) push_fac(u3, f3);
            if (!ok) continue;
            if (cost < best_cost) {
                best_cost = cost; best_repl = std::move(cand); ties = 1;
            } else if (cost == best_cost && rng.pick(++ties) == 0) {
                best_repl = std::move(cand);
            }
        }
    }
    if (best_cost > total_old) return false;

    std::vector<int> all_rm;
    all_rm.insert(all_rm.end(), c1.begin(), c1.end());
    all_rm.insert(all_rm.end(), c2.begin(), c2.end());
    all_rm.insert(all_rm.end(), c3.begin(), c3.end());
    std::sort(all_rm.rbegin(), all_rm.rend());
    for (int idx : all_rm) { Z[idx] = Z.back(); Z.pop_back(); }
    for (const auto& p : best_repl) Z.push_back(p);
    pb_hits++;
    if (best_cost < total_old) pb_drops += (total_old - best_cost);
    return true;
}

static void compute_lower_residuals(int N, const std::vector<Plane>& Z,
                                    const std::vector<FreeSlot>& F,
                                    std::vector<U64>& Q, U64& L) {
    Q.assign(N, 0ULL); L = 0ULL;
    auto add_one = [&](U64 a, U64 b, U64 c) {
        L ^= (a & b & c);
        U64 ab = a & b, ac = a & c, bc = b & c;
        for (int i = 0; i < N; ++i) {
            U64 q = 0;
            if ((ab >> i) & 1ULL) q ^= c;
            if ((ac >> i) & 1ULL) q ^= b;
            if ((bc >> i) & 1ULL) q ^= a;
            if ((a >> i) & 1ULL)  q ^= bc;
            if ((b >> i) & 1ULL)  q ^= ac;
            if ((c >> i) & 1ULL)  q ^= ab;
            U64 mask = (i + 1 < 64) ? (~0ULL << (i + 1)) : 0ULL;
            if (N < 64) mask &= (1ULL << N) - 1ULL;
            Q[i] ^= (q & mask);
        }
    };
    for (const auto& p : Z) add_one(p.a, p.b, p.c);
    for (const auto& f : F) if (f.w) add_one(f.l, f.r, f.w);
}

static CubicTensor build_tensor(int N, const std::vector<Plane>& Z, const std::vector<FreeSlot>& F) {
    CubicTensor T; T.init(N);
    for (const auto& p : Z) T.add_plane(p.a, p.b, p.c);
    for (const auto& f : F) if (f.w) T.add_plane(f.l, f.r, f.w);
    return T;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int N, R_paid, R_free, mode;
    long long steps;
    U64 seed;
    if (!(std::cin >> N >> R_paid >> R_free >> mode >> steps >> seed)) return 1;
    assert(N >= 3 && N <= 64);
    U64 target_mask = 0;
    std::cin >> std::hex >> target_mask;

    std::vector<Plane> init_Z; init_Z.reserve(R_paid);
    for (int i = 0; i < R_paid; ++i) {
        U64 a, b, c; std::cin >> std::hex >> a >> b >> c;
        Plane p{a, b, c}; bool ok = p.canonicalize(); assert(ok);
        init_Z.push_back(p);
    }
    std::vector<FreeSlot> init_F; init_F.reserve(R_free);
    for (int i = 0; i < R_free; ++i) {
        U64 l, r, w; std::cin >> std::hex >> l >> r >> w;
        init_F.push_back({l, r, w});
    }

    const bool full_mix = (mode & 1) != 0;
    const bool semimixed_only = (mode & 2) != 0;
    const bool use_nl_subspace = (mode & 4) != 0;
    const bool use_nl_symp = (mode & 8) != 0;
    const bool do_warmup = (mode & 16) != 0;
    const bool use_nl_hp = (mode & 32) != 0;
    const bool use_nl_pb = (mode & 64) != 0;
    assert(full_mix != semimixed_only);

    Rng rng(seed);
    Small6Solver s6;
    if (use_nl_subspace || use_nl_hp) s6.init();
    NormSpan nspan;
    nspan.init(init_F);

    const CubicTensor target_T = build_tensor(N, init_Z, init_F);

    long long merges = 0, cancels = 0, absorbed = 0;
    long long flips = 0, cross_mode_flips = 0, plus_moves = 0, free_injects = 0;
    long long nl_attempts = 0, nl_hits = 0, nl_drops = 0;
    long long sym_attempts = 0, sym_hits = 0, sym_drops = 0;
    long long hp_attempts = 0, hp_hits = 0, hp_drops = 0;
    long long pb_attempts = 0, pb_hits = 0, pb_drops = 0;
    long long restarts = 0, neutral_accepts = 0, full_mix_planes_seen = 0;
    long long verify_checks = 0;

    std::vector<Plane> Z = init_Z;
    std::vector<FreeSlot> F = init_F;

    while (true) {
        bool r1 = reduce_planes_fast(Z, target_mask, semimixed_only, merges, cancels);
        bool r2 = nspan.absorb(Z, F, target_mask, rng, absorbed);
        if (!r1 && !r2) break;
    }

    int best_R = static_cast<int>(Z.size());
    std::vector<Plane> best_Z = Z;
    std::vector<FreeSlot> best_F = F;

    if (do_warmup && full_mix) {
        // Execute up to 200 genuine partition-breaking cross-mode flips via vector buckets
        // so the walk starts well inside the 3-way mixed Lambda^3(F_2^N) manifold.
        std::vector<VecEntry> went;
        for (int wstep = 0; wstep < 200; ++wstep) {
            int n = static_cast<int>(Z.size());
            if (n < 2) break;
            went.clear();
            went.reserve(n * 7);
            for (int i = 0; i < n; ++i) {
                U64 v[7]; Z[i].all7(v);
                for (int k = 0; k < 7; ++k) went.push_back({v[k], i});
            }
            std::sort(went.begin(), went.end());
            int fi = -1, fj = -1; U64 fu = 0; int ct = 0;
            for (size_t s = 0; s < went.size(); ) {
                size_t e = s + 1;
                while (e < went.size() && went[e].vec == went[s].vec) ++e;
                int rl = static_cast<int>(e - s);
                if (rl >= 2) {
                    int pr = rl * (rl - 1) / 2;
                    ct += pr;
                    if (rng.pick(ct) < pr) {
                        int a = rng.pick(rl), b = rng.pick(rl - 1); if (b >= a) b++;
                        fi = went[s + a].idx; fj = went[s + b].idx; fu = went[s].vec;
                    }
                }
                s = e;
            }
            if (ct == 0) {
                // Take one random plus move to create intersections across partitions
                int i = rng.pick(n), j = rng.pick(n - 1); if (j >= i) j++;
                U64 vi[7], vj[7]; Z[i].all7(vi); Z[j].all7(vj);
                U64 a = vi[rng.pick(7)], b, c; Z[i].basis_with(a, b, c);
                U64 v = vj[rng.pick(7)];
                if (!Z[i].contains(v) && n < R_paid + 3) {
                    Plane p1{a, b, c ^ v}, p2{a, b, v};
                    if (p1.canonicalize() && p2.canonicalize()) { Z[i] = p1; Z.push_back(p2); plus_moves++; }
                }
                continue;
            }
            U64 a, b, c, d;
            Z[fi].basis_with(fu, a, b); Z[fj].basis_with(fu, c, d);
            U64 ab[3] = {a, b, a ^ b}, cd[3] = {c, d, c ^ d};
            int ia = rng.pick(3), ib = (ia + 1 + rng.pick(2)) % 3;
            int ic = rng.pick(3), id = (ic + 1 + rng.pick(2)) % 3;
            // Prefer cross-mode pairing so target_mask mixes with ~target_mask
            U64 a1 = ab[ia], b1 = ab[ib], c1 = cd[ic], d1 = cd[id];
            Plane p1{fu, a1 ^ c1, b1}, p2{fu, c1, b1 ^ d1};
            if (p1.canonicalize() && p2.canonicalize()) {
                Z[fi] = p1; Z[fj] = p2; cross_mode_flips++;
            }
        }
        while (true) {
            bool r1 = reduce_planes_fast(Z, target_mask, semimixed_only, merges, cancels);
            bool r2 = nspan.absorb(Z, F, target_mask, rng, absorbed);
            if (!r1 && !r2) break;
        }
        assert(build_tensor(N, Z, F) == target_T);
        if (static_cast<int>(Z.size()) <= best_R) {
            best_R = static_cast<int>(Z.size());
            best_Z = Z;
            best_F = F;
        }
    }

    long long last_improve = 0;
    long long stall_limit = std::max(1200LL, std::min(6000LL, steps / 12 + 1200));

    std::vector<VecEntry> entries;
    for (long long step = 1; step <= steps; ++step) {
        if (step - last_improve > stall_limit) {
            Z = best_Z; F = best_F;
            last_improve = step; restarts++;
        }

        // Norm-slot injection (single slot OR multi-slot combo factored via Symplectic2!)
        if (!F.empty() && static_cast<int>(Z.size()) < best_R + 3 && rng.pick(16) == 0) {
            int nf = static_cast<int>(F.size());
            // Choose target weight w in target_mask
            U64 w = 0;
            if (!Z.empty() && rng.pick(4) != 0) {
                const Plane& zp = Z[rng.pick(static_cast<int>(Z.size()))];
                U64 cand[3] = {zp.a & target_mask, zp.b & target_mask, zp.c & target_mask};
                w = cand[rng.pick(3)];
                if (rng.pick(3) == 0 && Z.size() >= 2) {
                    const Plane& zp2 = Z[rng.pick(static_cast<int>(Z.size()))];
                    w ^= (zp2.c & target_mask);
                }
            }
            if (!w) {
                int cnt = std::popcount(target_mask);
                int k = rng.pick(cnt);
                U64 m = target_mask; while (k--) m &= m - 1;
                w = (1ULL << std::countr_zero(m));
            }
            int mode_inj = rng.pick(3);
            std::vector<int> chosen_slots;
            if (mode_inj == 0 || nf < 3) {
                chosen_slots.push_back(rng.pick(nf));
            } else if (mode_inj == 1 && (nf % 3 == 0)) {
                // Inject a full GF(4)-place triple (3*p, 3*p+1, 3*p+2) -> sums to 2-plane raw_p!
                int p = rng.pick(nf / 3);
                chosen_slots = {3 * p, 3 * p + 1, 3 * p + 2};
            } else {
                // Inject random 2 or 3 slots
                int k = 2 + rng.pick(std::min(2, nf - 1));
                for (int r = 0; r < k; ++r) {
                    int t = rng.pick(nf);
                    if (std::find(chosen_slots.begin(), chosen_slots.end(), t) == chosen_slots.end())
                        chosen_slots.push_back(t);
                }
            }
            std::vector<std::pair<U64, U64>> raw_p, fac_p;
            for (int t : chosen_slots) raw_p.push_back({F[t].l, F[t].r});
            int rf = Symplectic2::factorize(raw_p, 0ULL, fac_p, rng, true);
            if (rf > 0 && static_cast<int>(Z.size()) + rf <= best_R + 4) {
                bool all_ok = true;
                std::vector<Plane> addp;
                for (auto [fx, fy] : fac_p) {
                    Plane pf{fx, fy, w};
                    if (!pf.canonicalize() || (semimixed_only && !plane_is_semimixed(pf, target_mask))) {
                        all_ok = false; break;
                    }
                    addp.push_back(pf);
                }
                if (all_ok) {
                    for (int t : chosen_slots) F[t].w ^= w;
                    for (const auto& pf : addp) Z.push_back(pf);
                    free_injects++;
                }
            }
        }

        // Periodic Nonlocal Moves A, B, C, D
        bool did_nonlocal = false;
        int nl_roll = rng.pick(64);
        if (use_nl_subspace && nl_roll < 2) {
            did_nonlocal = try_nonlocal_subspace_refactor(
                Z, s6, target_mask, semimixed_only, rng, nl_attempts, nl_hits, nl_drops);
        } else if (use_nl_symp && nl_roll >= 2 && nl_roll < 5) {
            did_nonlocal = try_symplectic_cluster_refactor(
                Z, target_mask, semimixed_only, rng, sym_attempts, sym_hits, sym_drops);
        } else if (use_nl_hp && nl_roll >= 5 && nl_roll < 7) {
            did_nonlocal = try_hyperplane_cut_refactor(
                Z, N, s6, target_mask, semimixed_only, rng, hp_attempts, hp_hits, hp_drops);
        } else if (use_nl_pb && nl_roll >= 7 && nl_roll < 11) {
            did_nonlocal = try_pencil_bridge_refactor(
                Z, target_mask, semimixed_only, rng, pb_attempts, pb_hits, pb_drops);
        }

        if (!did_nonlocal) {
            int n = static_cast<int>(Z.size());
            // O(n log n) exact flip-pair sampling via sorted vector buckets!
            entries.clear();
            entries.reserve(n * 7);
            for (int i = 0; i < n; ++i) {
                U64 v[7]; Z[i].all7(v);
                for (int k = 0; k < 7; ++k) entries.push_back({v[k], i});
            }
            std::sort(entries.begin(), entries.end());

            int fi = -1, fj = -1; U64 fu = 0; int ct = 0;
            for (size_t s = 0; s < entries.size(); ) {
                size_t e = s + 1;
                while (e < entries.size() && entries[e].vec == entries[s].vec) ++e;
                int run_len = static_cast<int>(e - s);
                if (run_len >= 2) {
                    U64 u = entries[s].vec;
                    if (!semimixed_only || (u & target_mask) == 0ULL || (u & ~target_mask) == 0ULL) {
                        int pairs_in_run = run_len * (run_len - 1) / 2;
                        ct += pairs_in_run;
                        if (rng.pick(ct) < pairs_in_run) {
                            int a = rng.pick(run_len);
                            int b = rng.pick(run_len - 1); if (b >= a) b++;
                            fi = entries[s + a].idx;
                            fj = entries[s + b].idx;
                            fu = u;
                        }
                    }
                }
                s = e;
            }

            bool do_plus = (ct == 0) || (n < best_R + 3 && rng.pick(12) < 2);
            if (do_plus) {
                if (n >= best_R + 4) {
                    Z = best_Z; F = best_F; restarts++; last_improve = step; continue;
                }
                int i = rng.pick(n), j = rng.pick(n - 1); if (j >= i) j++;
                U64 vi[7], vj[7]; Z[i].all7(vi); Z[j].all7(vj);
                if (semimixed_only) {
                    U64 x1, y1, z1, x2, y2, z2;
                    if (extract_semimixed_parts(Z[i], target_mask, x1, y1, z1) &&
                        extract_semimixed_parts(Z[j], target_mask, x2, y2, z2)) {
                        if (rng.pick(2)) {
                            if (z2 && z2 != z1) {
                                Plane p1{x1, y1, z1 ^ z2}, p2{x1, y1, z2};
                                if (p1.canonicalize() && p2.canonicalize()) { Z[i] = p1; Z.push_back(p2); plus_moves++; }
                            }
                        } else {
                            U64 v = rng.pick(2) ? x2 : y2;
                            if (rng.pick(2)) std::swap(x1, y1);
                            Plane p1{x1, y1 ^ v, z1}, p2{x1, v, z1};
                            if (p1.canonicalize() && p2.canonicalize()) { Z[i] = p1; Z.push_back(p2); plus_moves++; }
                        }
                    }
                } else {
                    U64 a = vi[rng.pick(7)];
                    U64 b, c; Z[i].basis_with(a, b, c);
                    if (rng.pick(2)) b ^= a;
                    if (rng.pick(2)) c ^= a;
                    U64 v = vj[rng.pick(7)];
                    if (!Z[i].contains(v)) {
                        if (rng.pick(3) != 0) {
                            Plane p1{a, b, c ^ v}, p2{a, b, v};
                            if (p1.canonicalize() && p2.canonicalize()) { Z[i] = p1; Z.push_back(p2); plus_moves++; }
                        } else {
                            U64 x, y; Z[j].basis_with(v, x, y);
                            if (rng.pick(2)) std::swap(x, y);
                            Plane p1{a, b, c ^ v}, p2{v, a ^ x, b}, p3{v, x, b ^ y};
                            if (p1.canonicalize() && p2.canonicalize() && p3.canonicalize()) {
                                Z[i] = p1; Z[j] = p3; Z.push_back(p2); plus_moves++; cross_mode_flips++;
                            }
                        }
                    }
                }
            } else {
                // Execute exact 2-for-2 flip along fu in Z[fi] cap Z[fj]
                if (semimixed_only) {
                    U64 xi, yi, zi, xj, yj, zj;
                    if (extract_semimixed_parts(Z[fi], target_mask, xi, yi, zi) &&
                        extract_semimixed_parts(Z[fj], target_mask, xj, yj, zj)) {
                        if (fu == zi && fu == zj) {
                            if (rng.pick(2)) std::swap(xi, yi);
                            if (rng.pick(2)) std::swap(xj, yj);
                            if (rng.pick(2)) xi ^= yi;
                            if (rng.pick(2)) xj ^= yj;
                            Plane p1{fu, xi ^ xj, yi}, p2{fu, xj, yi ^ yj};
                            if (p1.canonicalize() && p2.canonicalize() &&
                                plane_is_semimixed(p1, target_mask) && plane_is_semimixed(p2, target_mask)) {
                                Z[fi] = p1; Z[fj] = p2; flips++;
                            }
                        } else if ((fu & target_mask) == 0ULL) {
                            U64 oi = (xi == fu) ? yi : ((yi == fu) ? xi : xi);
                            U64 oj = (xj == fu) ? yj : ((yj == fu) ? xj : xj);
                            if (rng.pick(2)) { std::swap(fi, fj); std::swap(oi, oj); std::swap(zi, zj); }
                            Plane p1{fu, oi ^ oj, zi}, p2{fu, oj, zi ^ zj};
                            if (p1.canonicalize() && p2.canonicalize() &&
                                plane_is_semimixed(p1, target_mask) && plane_is_semimixed(p2, target_mask)) {
                                Z[fi] = p1; Z[fj] = p2; flips++;
                            }
                        }
                    }
                } else {
                    U64 a, b, c, d;
                    Z[fi].basis_with(fu, a, b); Z[fj].basis_with(fu, c, d);
                    U64 ab[3] = {a, b, a ^ b}, cd[3] = {c, d, c ^ d};
                    int ia = rng.pick(3), ib = (ia + 1 + rng.pick(2)) % 3;
                    int ic = rng.pick(3), id = (ic + 1 + rng.pick(2)) % 3;
                    U64 a1 = ab[ia] ^ (rng.pick(2) ? fu : 0ULL);
                    U64 b1 = ab[ib] ^ (rng.pick(2) ? fu : 0ULL);
                    U64 c1 = cd[ic] ^ (rng.pick(2) ? fu : 0ULL);
                    U64 d1 = cd[id] ^ (rng.pick(2) ? fu : 0ULL);
                    Plane p1{fu, a1 ^ c1, b1}, p2{fu, c1, b1 ^ d1};
                    if (p1.canonicalize() && p2.canonicalize()) {
                        if (!plane_is_semimixed(p1, target_mask) || !plane_is_semimixed(p2, target_mask))
                            cross_mode_flips++;
                        Z[fi] = p1; Z[fj] = p2; flips++;
                    }
                }
            }
        }

        while (true) {
            bool r1 = reduce_planes_fast(Z, target_mask, semimixed_only, merges, cancels);
            bool r2 = nspan.absorb(Z, F, target_mask, rng, absorbed);
            if (!r1 && !r2) break;
        }

        if (full_mix && (step & 63) == 0) {
            for (const auto& p : Z) {
                if (!plane_is_semimixed(p, target_mask)) { full_mix_planes_seen++; break; }
            }
        }
        if ((step & 8191) == 0) {
            assert(build_tensor(N, Z, F) == target_T);
            verify_checks++;
        }

        int cur_R = static_cast<int>(Z.size());
        if (cur_R < best_R) {
            assert(build_tensor(N, Z, F) == target_T);
            verify_checks++;
            best_R = cur_R; best_Z = Z; best_F = F;
            last_improve = step;
        } else if (cur_R == best_R && rng.pick(8) == 0) {
            best_Z = Z; best_F = F; neutral_accepts++;
        }
    }

    assert(build_tensor(N, best_Z, best_F) == target_T);
    verify_checks++;

    int n_semimixed = 0, n_fully_mixed = 0;
    for (const auto& p : best_Z) {
        if (plane_is_semimixed(p, target_mask)) n_semimixed++;
        else n_fully_mixed++;
    }

    std::vector<U64> Q_res; U64 L_res = 0;
    compute_lower_residuals(N, best_Z, best_F, Q_res, L_res);
    int cz_count = 0;
    for (int i = 0; i < N; ++i) cz_count += std::popcount(Q_res[i]);
    int z_count = std::popcount(L_res);

    std::cout << "{";
    std::cout << "\"N\":" << N
              << ",\"initial_paid\":" << R_paid
              << ",\"free_slots\":" << R_free
              << ",\"mode\":" << mode
              << ",\"steps\":" << steps
              << ",\"seed\":" << seed
              << ",\"best_paid\":" << best_R
              << ",\"exact_cubic_verified\":true"
              << ",\"verify_checks\":" << verify_checks
              << ",\"semimixed_planes\":" << n_semimixed
              << ",\"fully_mixed_planes\":" << n_fully_mixed
              << ",\"cz_residual_count\":" << cz_count
              << ",\"z_residual_count\":" << z_count
              << ",\"stats\":{"
              << "\"merges\":" << merges
              << ",\"cancels\":" << cancels
              << ",\"absorbed_into_free\":" << absorbed
              << ",\"flips\":" << flips
              << ",\"cross_mode_flips\":" << cross_mode_flips
              << ",\"plus_moves\":" << plus_moves
              << ",\"free_injects\":" << free_injects
              << ",\"nl_subspace_attempts\":" << nl_attempts
              << ",\"nl_subspace_hits\":" << nl_hits
              << ",\"nl_subspace_drops\":" << nl_drops
              << ",\"nl_symp_attempts\":" << sym_attempts
              << ",\"nl_symp_hits\":" << sym_hits
              << ",\"nl_symp_drops\":" << sym_drops
              << ",\"nl_hp_attempts\":" << hp_attempts
              << ",\"nl_hp_hits\":" << hp_hits
              << ",\"nl_hp_drops\":" << hp_drops
              << ",\"nl_pb_attempts\":" << pb_attempts
              << ",\"nl_pb_hits\":" << pb_hits
              << ",\"nl_pb_drops\":" << pb_drops
              << ",\"restarts\":" << restarts
              << ",\"neutral_accepts\":" << neutral_accepts
              << ",\"full_mix_samples\":" << full_mix_planes_seen
              << "},\"paid_planes\":[";
    for (size_t i = 0; i < best_Z.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << "[" << best_Z[i].a << "," << best_Z[i].b << "," << best_Z[i].c << "]";
    }
    std::cout << "],\"free_slot_weights\":[";
    for (size_t i = 0; i < best_F.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << best_F[i].w;
    }
    std::cout << "]}\n";
    return 0;
}
