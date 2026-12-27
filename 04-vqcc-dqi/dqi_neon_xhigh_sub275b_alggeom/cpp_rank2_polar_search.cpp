// High-speed C++20 Asymmetric Rank-2 Polarized Flip-Graph & Non-Bilinear Search Engine
// Targets:
//   1. Polarized cross-rank R_pol(GF(2^12)) < 25 (targeting 24, 23, 22!)
//      Starting from BOTH 5-place GF(16) (25 terms) and mixed 5*GF(4)+3*GF(16) (25 terms)!
//   2. Polarized Wronskian (xy, xy^2) over GF(2^12) below 50 (targeting 40..48!)
//   3. Bilinear Wronskian (xy, xy^2) over GF(2^12) below 62 (from GF(8)/GF(4) algebraic seeds!)
//
// Compile: g++ -O3 -march=native -std=c++20 cpp_rank2_polar_search.cpp -o cpp_rank2_polar_search.exe

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// 12x12 binary matrix stored as 12 rows of 12 bits (each in u16)
struct Mat12 {
    u16 r[12];
    bool operator==(const Mat12& o) const { return memcmp(r, o.r, sizeof(r)) == 0; }
    bool is_zero() const {
        u16 x = 0;
        for (int i = 0; i < 12; i++) x |= r[i];
        return x == 0;
    }
};

static inline Mat12 mat_xor(const Mat12& a, const Mat12& b) {
    Mat12 c;
    for (int i = 0; i < 12; i++) c.r[i] = a.r[i] ^ b.r[i];
    return c;
}

static inline Mat12 outer12(u16 col, u16 row) {
    Mat12 m{};
    for (int i = 0; i < 12; i++) m.r[i] = ((col >> i) & 1) ? row : 0;
    return m;
}

// Fast exact check: is rank(M) <= 2? Returns rank (0, 1, 2, or 3 meaning >=3).
// Also optionally outputs (u1, v1, u2, v2) such that M = u1*v1^T ^ u2*v2^T!
static inline int mat_rank_le2(const Mat12& m, u16* u1 = nullptr, u16* v1 = nullptr, u16* u2 = nullptr, u16* v2 = nullptr) {
    u16 r1 = 0, r2 = 0;
    u16 c1 = 0, c2 = 0;
    for (int i = 0; i < 12; i++) {
        u16 v = m.r[i];
        if (!v) continue;
        if (!r1) {
            r1 = v;
            c1 |= (1u << i);
        } else if (v == r1) {
            c1 |= (1u << i);
        } else if (!r2) {
            r2 = v;
            c2 |= (1u << i);
        } else if (v == r2) {
            c2 |= (1u << i);
        } else if (v == (r1 ^ r2)) {
            c1 |= (1u << i);
            c2 |= (1u << i);
        } else {
            return 3; // rank >= 3!
        }
    }
    if (!r1) return 0;
    if (!r2) {
        if (u1) { *u1 = c1; *v1 = r1; *u2 = 0; *v2 = 0; }
        return 1;
    }
    if (u1) { *u1 = c1; *v1 = r1; *u2 = c2; *v2 = r2; }
    return 2;
}

// GF(2^12) mod 0x1053
static u16 g_mul12[4096];
static u16 fmul12(u16 a, u16 b) {
    u16 r = 0;
    for (int i = 0; i < 12; i++) {
        if ((b >> i) & 1) r ^= a;
        u16 hi = a & 0x800;
        a = (a << 1) & 0xFFF;
        if (hi) a ^= 0x053;
    }
    return r;
}

static u16 fmul16(u16 a, u16 b) {
    u16 r = 0;
    for (int i = 0; i < 4; i++) {
        if ((b >> i) & 1) r ^= a << i;
    }
    for (int i = 6; i >= 4; i--) {
        if ((r >> i) & 1) r ^= 0x13 << (i - 4);
    }
    return r;
}

static u16 fmul4(u16 a, u16 b) {
    u16 r = 0;
    if (b & 1) r ^= a;
    if (b & 2) r ^= (a << 1);
    if (r & 4) r ^= 7;
    return r;
}

// Representation of a polarized term: rank <= 2 matrix M and 12-bit (or 24-bit) output weight w
struct Term {
    Mat12 m;
    u32 w;
    u16 u1, v1, u2, v2;
    int rk;
    void refresh() {
        rk = mat_rank_le2(m, &u1, &v1, &u2, &v2);
    }
};

// Build exact 12 multiplication slices for GF(2^12) mod 0x1053
static std::array<Mat12, 12> build_mul12_slices() {
    std::array<Mat12, 12> slices{};
    for (int i = 0; i < 12; i++) {
        for (int j = 0; j < 12; j++) {
            u16 p = fmul12(1u << i, 1u << j);
            for (int o = 0; o < 12; o++) {
                if ((p >> o) & 1) slices[o].r[i] |= (1u << j);
            }
        }
    }
    return slices;
}

static bool verify_mul12(const std::vector<Term>& terms, const std::array<Mat12, 12>& target) {
    std::array<Mat12, 12> acc{};
    for (const auto& t : terms) {
        if (mat_rank_le2(t.m) > 2) return false;
        for (int o = 0; o < 12; o++) {
            if ((t.w >> o) & 1) {
                for (int i = 0; i < 12; i++) acc[o].r[i] ^= t.m.r[i];
            }
        }
    }
    for (int o = 0; o < 12; o++) {
        if (!(acc[o] == target[o])) return false;
    }
    return true;
}

// Solve GF(2) linear system: rows[k] (len cols) -> rhs[k] (u16 output)
static std::vector<u16> solve_gf2(const std::vector<u32>& rows, const std::vector<u16>& rhs, int ncols) {
    std::vector<u32> piv_l(ncols, 0);
    std::vector<u16> piv_r(ncols, 0);
    for (size_t idx = 0; idx < rows.size(); idx++) {
        u32 l = rows[idx];
        u16 r = rhs[idx];
        while (l) {
            int b = 31 - std::countl_zero(l);
            if (piv_l[b]) {
                l ^= piv_l[b];
                r ^= piv_r[b];
            } else {
                piv_l[b] = l;
                piv_r[b] = r;
                break;
            }
        }
    }
    std::vector<u16> sol(ncols, 0);
    for (int b = 0; b < ncols; b++) {
        u32 l = piv_l[b];
        u16 r = piv_r[b];
        for (int j = 0; j < b; j++) {
            if ((l >> j) & 1) r ^= sol[j];
        }
        sol[b] = r;
    }
    return sol;
}

static std::array<u16, 12> invert_gf2_cols12(const std::array<u16, 12>& cols) {
    u32 rows[12];
    for (int i = 0; i < 12; i++) {
        u32 row = 0;
        for (int j = 0; j < 12; j++) {
            if ((cols[j] >> i) & 1) row |= (1u << j);
        }
        rows[i] = row | (1u << (12 + i));
    }
    for (int i = 0; i < 12; i++) {
        int piv = -1;
        for (int r = i; r < 12; r++) if ((rows[r] >> i) & 1) { piv = r; break; }
        if (piv == -1) { std::cerr << "Singular!\n"; exit(1); }
        std::swap(rows[i], rows[piv]);
        for (int r = 0; r < 12; r++) if (r != i && ((rows[r] >> i) & 1)) rows[r] ^= rows[i];
    }
    std::array<u16, 12> out{};
    for (int i = 0; i < 12; i++) out[i] = rows[i] >> 12;
    return out;
}

// Build Seed 1: 5-place GF(16) R=5 polarized (25 terms)
static std::vector<Term> build_seed_gf16_5(int seed_variant) {
    // Find g in GF(2^12) with g^4 + g + 1 = 0
    u16 g = 0;
    for (u16 x = 2; x < 4096; x++) {
        u16 x2 = fmul12(x, x);
        u16 x4 = fmul12(x2, x2);
        if ((x4 ^ x ^ 1) == 0) { g = x; break; }
    }
    u16 gp[4] = {1, g, fmul12(g, g), fmul12(fmul12(g, g), g)};
    u16 phi[16];
    for (int p = 0; p < 16; p++) {
        u16 v = 0;
        for (int b = 0; b < 4; b++) if ((p >> b) & 1) v ^= gp[b];
        phi[p] = v;
    }
    // Basis over GF(16)
    std::array<u16, 12> to_poly{};
    for (u16 cand = 2; cand < 4096; cand++) {
        std::array<u16, 12> bcols{};
        u16 tp = 1;
        for (int k = 0; k < 3; k++) {
            for (int b = 0; b < 4; b++) bcols[4 * k + b] = fmul12(phi[1 << b], tp);
            tp = fmul12(tp, cand);
        }
        // Check invertible
        u16 rows[12];
        for (int i = 0; i < 12; i++) {
            u16 row = 0;
            for (int j = 0; j < 12; j++) if ((bcols[j] >> i) & 1) row |= (1u << j);
            rows[i] = row;
        }
        bool ok = true;
        for (int i = 0; i < 12; i++) {
            int piv = -1;
            for (int r = i; r < 12; r++) if ((rows[r] >> i) & 1) { piv = r; break; }
            if (piv == -1) { ok = false; break; }
            std::swap(rows[i], rows[piv]);
            for (int r = 0; r < 12; r++) if (r != i && ((rows[r] >> i) & 1)) rows[r] ^= rows[i];
        }
        if (ok) { to_poly = invert_gf2_cols12(bcols); break; }
    }
    // Pick 5 places of P^1(GF(16)) depending on seed_variant!
    int places[5];
    if (seed_variant == 0) { places[0]=0; places[1]=1; places[2]=2; places[3]=3; places[4]=-1; }
    else if (seed_variant == 1) { places[0]=0; places[1]=1; places[2]=4; places[3]=7; places[4]=11; }
    else { places[0]=2; places[1]=5; places[2]=9; places[3]=14; places[4]=-1; }

    u16 ev_forms[5][4]{};
    for (int pidx = 0; pidx < 5; pidx++) {
        int r = places[pidx];
        for (int bit = 0; bit < 12; bit++) {
            u16 coord = 0;
            for (int k = 0; k < 12; k++)
                if (std::popcount((unsigned)(to_poly[k] & (1u << bit))) & 1) coord |= (1u << k);
            u16 c0 = coord & 15, c1 = (coord >> 4) & 15, c2 = (coord >> 8) & 15;
            u16 val = (r < 0) ? c2 : (c0 ^ fmul16(c1, r) ^ fmul16(c2, fmul16(r, r)));
            for (int k = 0; k < 4; k++) if ((val >> k) & 1) ev_forms[pidx][k] |= (1u << bit);
        }
    }
    std::vector<u32> rows;
    std::vector<u16> rhs;
    for (int i = 0; i < 12; i++) {
        for (int j = 0; j < 12; j++) {
            u32 rv = 0;
            for (int pidx = 0; pidx < 5; pidx++) {
                u16 ap = 0, bp = 0;
                for (int k = 0; k < 4; k++) {
                    if ((ev_forms[pidx][k] >> i) & 1) ap |= (1u << k);
                    if ((ev_forms[pidx][k] >> j) & 1) bp |= (1u << k);
                }
                u16 ab = fmul16(ap, bp);
                for (int k = 0; k < 4; k++) if ((ab >> k) & 1) rv |= (1u << (4 * pidx + k));
            }
            rows.push_back(rv);
            rhs.push_back(fmul12(1u << i, 1u << j));
        }
    }
    auto W = solve_gf2(rows, rhs, 20);
    // CROSS_GF16_5
    const u16 cross5[5][5] = {
        {15, 11, 11, 15, 13},
        {3, 3, 9, 10, 3},
        {1, 13, 12, 12, 11},
        {5, 5, 2, 7, 2},
        {8, 6, 14, 14, 7}
    };
    std::vector<Term> terms;
    for (int pidx = 0; pidx < 5; pidx++) {
        auto lift_f = [&](u16 m4) {
            u16 out = 0;
            for (int k = 0; k < 4; k++) if ((m4 >> k) & 1) out ^= ev_forms[pidx][k];
            return out;
        };
        auto lift_w = [&](u16 w4) {
            u16 out = 0;
            for (int k = 0; k < 4; k++) if ((w4 >> k) & 1) out ^= W[4 * pidx + k];
            return out;
        };
        for (int s = 0; s < 5; s++) {
            u16 a = lift_f(cross5[s][0]);
            u16 b = lift_f(cross5[s][1]);
            u16 c = lift_f(cross5[s][2]);
            u16 d = lift_f(cross5[s][3]);
            u16 w = lift_w(cross5[s][4]);
            Term t;
            t.m = mat_xor(outer12(a, d), outer12(c, b));
            t.w = w;
            t.refresh();
            terms.push_back(t);
        }
    }
    return terms;
}

// Build Seed 2: Mixed 5*GF(4) + 3*GF(16) (25 terms, unary 17!)
static std::vector<Term> build_seed_mixed_25() {
    // w4 root of w^2 + w + 1 = 0 in GF(2^12)
    u16 w4 = 0;
    for (u16 x = 2; x < 4096; x++) if ((fmul12(x, x) ^ x ^ 1) == 0) { w4 = x; break; }
    std::array<u16, 12> bcols{};
    u16 tp = 1;
    for (int i = 0; i < 6; i++) {
        bcols[2 * i] = tp;
        bcols[2 * i + 1] = fmul12(w4, tp);
        tp = fmul12(tp, 2); // t = X
    }
    auto to_poly = invert_gf2_cols12(bcols);
    // 5 GF(4) places (0, 1, 2, 3, inf) + 3 GF(16) places (roots of deg-2 irreducibles over GF(4): in GF(16) mod 0x13, w4 -> 6, roots 2, 4, 8)
    // Map GF(4) -> GF(16) via 0->0, 1->1, 2->6, 3->7! Check: fmul16(6,6) = 7 = 6^1!
    const u16 emb4[4] = {0, 1, 6, 7};
    auto pow4 = [](u16 a, int e) { u16 r = 1; while (e--) r = fmul4(r, a); return r; };
    auto pow16 = [](u16 a, int e) { u16 r = 1; while (e--) r = fmul16(r, a); return r; };

    u16 ev4[5][2]{};
    for (int p = 0; p < 5; p++) {
        for (int bit = 0; bit < 12; bit++) {
            u16 coord = 0;
            for (int k = 0; k < 12; k++)
                if (std::popcount((unsigned)(to_poly[k] & (1u << bit))) & 1) coord |= (1u << k);
            u16 val = 0;
            if (p == 4) val = (coord >> 10) & 3;
            else {
                for (int j = 0; j < 6; j++) val ^= fmul4((coord >> (2 * j)) & 3, pow4(p, j));
            }
            if (val & 1) ev4[p][0] |= (1u << bit);
            if (val & 2) ev4[p][1] |= (1u << bit);
        }
    }
    const u16 roots16[3] = {2, 4, 8};
    u16 ev16[3][4]{};
    for (int idx = 0; idx < 3; idx++) {
        u16 rt = roots16[idx];
        for (int bit = 0; bit < 12; bit++) {
            u16 coord = 0;
            for (int k = 0; k < 12; k++)
                if (std::popcount((unsigned)(to_poly[k] & (1u << bit))) & 1) coord |= (1u << k);
            u16 val = 0;
            for (int j = 0; j < 6; j++) val ^= fmul16(emb4[(coord >> (2 * j)) & 3], pow16(rt, j));
            for (int k = 0; k < 4; k++) if ((val >> k) & 1) ev16[idx][k] |= (1u << bit);
        }
    }
    // Solve 144 x 22 system!
    std::vector<u32> rows;
    std::vector<u16> rhs;
    for (int i = 0; i < 12; i++) {
        for (int j = 0; j < 12; j++) {
            u32 rv = 0;
            for (int p = 0; p < 5; p++) {
                u16 ap = ((ev4[p][0] >> i) & 1) | (((ev4[p][1] >> i) & 1) << 1);
                u16 bp = ((ev4[p][0] >> j) & 1) | (((ev4[p][1] >> j) & 1) << 1);
                u16 ab = fmul4(ap, bp);
                if (ab & 1) rv |= (1u << (2 * p));
                if (ab & 2) rv |= (1u << (2 * p + 1));
            }
            for (int idx = 0; idx < 3; idx++) {
                u16 ap = 0, bp = 0;
                for (int k = 0; k < 4; k++) {
                    if ((ev16[idx][k] >> i) & 1) ap |= (1u << k);
                    if ((ev16[idx][k] >> j) & 1) bp |= (1u << k);
                }
                u16 ab = fmul16(ap, bp);
                for (int k = 0; k < 4; k++) if ((ab >> k) & 1) rv |= (1u << (10 + 4 * idx + k));
            }
            rows.push_back(rv);
            rhs.push_back(fmul12(1u << i, 1u << j));
        }
    }
    auto W = solve_gf2(rows, rhs, 22);
    std::vector<Term> terms;
    // GF(4) R=2 polarized: (a0+b1)(a1+b0) -> cross a0 b0 + a1 b1 (w=1); (a0+b0)(a1+b1) -> a0 b1 + a1 b0 (w=2? Wait: mul4: c0=a0b0+a1b1, c1=a0b1+a1b0+a1b1)
    // Check:
    //   P0 = (a0 + b1)(a1 + b0) -> cross = a0 b0 + a1 b1  (w = 1)
    //   P1 = (a0 + a1 + b0)(a1 + b0 + b1) -> cross = (a0+a1)(b0+b1) + a1 b0 = a0 b0 + a0 b1 + a1 b1 -> wait:
    //   c0 = a0 b0 + a1 b1 (rk 2!), c1 = a0 b1 + a1 b0 + a1 b1 (rk 2!)!
    for (int p = 0; p < 5; p++) {
        u16 f0 = ev4[p][0], f1 = ev4[p][1];
        Term t0;
        t0.m = mat_xor(outer12(f0, f0), outer12(f1, f1));
        t0.w = W[2 * p];
        t0.refresh();
        terms.push_back(t0);

        Term t1;
        t1.m = mat_xor(outer12(f0, f1), outer12(f1, f0 ^ f1));
        t1.w = W[2 * p + 1];
        t1.refresh();
        terms.push_back(t1);
    }
    const u16 cross5[5][5] = {
        {15, 11, 11, 15, 13},
        {3, 3, 9, 10, 3},
        {1, 13, 12, 12, 11},
        {5, 5, 2, 7, 2},
        {8, 6, 14, 14, 7}
    };
    for (int idx = 0; idx < 3; idx++) {
        auto lift_f = [&](u16 m4) {
            u16 out = 0;
            for (int k = 0; k < 4; k++) if ((m4 >> k) & 1) out ^= ev16[idx][k];
            return out;
        };
        auto lift_w = [&](u16 w4) {
            u16 out = 0;
            for (int k = 0; k < 4; k++) if ((w4 >> k) & 1) out ^= W[10 + 4 * idx + k];
            return out;
        };
        for (int s = 0; s < 5; s++) {
            u16 a = lift_f(cross5[s][0]);
            u16 b = lift_f(cross5[s][1]);
            u16 c = lift_f(cross5[s][2]);
            u16 d = lift_f(cross5[s][3]);
            u16 w = lift_w(cross5[s][4]);
            Term t;
            t.m = mat_xor(outer12(a, d), outer12(c, b));
            t.w = w;
            t.refresh();
            terms.push_back(t);
        }
    }
    return terms;
}

// Compute exact weight-code min distance & linear dependencies among terms!
// Also try exact greedy/merge reductions on the current state:
//   1. Remove zero weight or zero matrix terms
//   2. Merge identical matrices (add weights)
//   3. Merge identical weights if rank(m_i ^ m_j) <= 2!!
//   4. Check if ANY term k can be split into two rank-1 pieces (X, Y) that absorb into two other terms!
static bool try_reduce(std::vector<Term>& ts) {
    bool changed = false;
    // Remove zeros
    for (size_t i = 0; i < ts.size();) {
        if (ts[i].w == 0 || ts[i].rk == 0) {
            ts.erase(ts.begin() + i);
            changed = true;
        } else i++;
    }
    // Identical matrices
    for (size_t i = 0; i < ts.size(); i++) {
        for (size_t j = i + 1; j < ts.size(); j++) {
            if (ts[i].m == ts[j].m) {
                ts[i].w ^= ts[j].w;
                ts.erase(ts.begin() + j);
                return true;
            }
        }
    }
    // Same weight AND rank(m_i ^ m_j) <= 2 -> MERGE!!
    for (size_t i = 0; i < ts.size(); i++) {
        for (size_t j = i + 1; j < ts.size(); j++) {
            if (ts[i].w == ts[j].w) {
                Mat12 sum = mat_xor(ts[i].m, ts[j].m);
                if (mat_rank_le2(sum) <= 2) {
                    ts[i].m = sum;
                    ts[i].refresh();
                    ts.erase(ts.begin() + j);
                    return true;
                }
            }
        }
    }
    // Two rank-1 terms with same weight always merge (covered above).
    // Check if ANY term i is a linear combination of two others? Wait: if m_i ^ m_j ^ m_k == 0 and w_k == w_i etc.
    // Check if ANY term k has rank 1 and there exists i, j with w_i ^ w_j == w_k and rk(m_i ^ m_k) <= 2 and rk(m_j ^ m_k) <= 2!
    for (size_t k = 0; k < ts.size(); k++) {
        if (ts[k].rk != 1) continue;
        for (size_t i = 0; i < ts.size(); i++) {
            if (i == k) continue;
            Mat12 mi = mat_xor(ts[i].m, ts[k].m);
            if (mat_rank_le2(mi) > 2) continue;
            u32 need_w = ts[i].w ^ ts[k].w;
            for (size_t j = i + 1; j < ts.size(); j++) {
                if (j == k || ts[j].w != need_w) continue;
                Mat12 mj = mat_xor(ts[j].m, ts[k].m);
                if (mat_rank_le2(mj) <= 2) {
                    ts[i].m = mi; ts[i].refresh();
                    ts[j].m = mj; ts[j].refresh();
                    ts.erase(ts.begin() + k);
                    return true;
                }
            }
        }
    }
    return changed;
}

// Get all 3 nonzero vectors in a 2-dim span {a, b} (or 1 if b==0)
static inline int span_vecs(u16 a, u16 b, u16 out[3]) {
    if (!a && !b) return 0;
    if (!b || a == b) { out[0] = a; return 1; }
    if (!a) { out[0] = b; return 1; }
    out[0] = a; out[1] = b; out[2] = a ^ b;
    return 3;
}

// Get a random rank-1 piece X such that rank(M ^ X) <= 2 (and X != 0)!
// If rk == 2, ANY X = c * r^T where c in col(M) OR r in row(M) satisfies rank(M ^ X) <= 2?
// Wait: CHECK! If c in col(M), M + c r^T still has col space <= col(M) (dim 2!) -> rank <= 2 ALWAYS!!
// If r in row(M), M + c r^T still has row space <= row(M) (dim 2!) -> rank <= 2 ALWAYS!!
// Even better: if M = u1 v1^T + u2 v2^T (rk 2) and we want M' = M + X to be rank <= 2 AND N' = N + X to be rank <= 2:
//   Pick c in col(M) and r in row(N) -> X = c r^T!
//   Then rank(M + X) <= 2 ALWAYS AND rank(N + X) <= 2 ALWAYS!!
//   Wait: ALSO if c in col(N) and r in row(M), X = c r^T works!
//   AND THAT MEANS EVERY SINGLE PAIR (i, j) IN THE ENTIRE SET HAS 3*3 + 3*3 = 18 VALID BRIDGE MATRICES X!!

int main(int argc, char** argv) {
    auto target = build_mul12_slices();
    int max_iters = (argc > 1) ? atoi(argv[1]) : 4000000;
    int max_cap = (argc > 2) ? atoi(argv[2]) : 28;
    int num_restarts = (argc > 3) ? atoi(argv[3]) : 24;

    int best_rank = 999;
    std::vector<Term> best_terms;

    for (int restart = 0; restart < num_restarts; restart++) {
        std::vector<Term> ts = (restart % 4 == 0) ? build_seed_mixed_25() : build_seed_gf16_5(restart % 3);
        if (!verify_mul12(ts, target)) {
            std::cerr << "Seed verify failed!\n";
            return 1;
        }
        std::mt19937_64 rng(2026122600ULL + restart * 999983ULL);
        int local_best = (int)ts.size();
        int flips = 0, pluses = 0, merges = 0, rk1_merges = 0;

        for (int it = 0; it < max_iters; it++) {
            // Try direct reductions
            while (try_reduce(ts)) {
                merges++;
                if ((int)ts.size() < local_best) {
                    local_best = (int)ts.size();
                    if (local_best < best_rank) {
                        if (!verify_mul12(ts, target)) {
                            std::cerr << "CORRUPTED STATE!\n";
                            return 2;
                        }
                        best_rank = local_best;
                        best_terms = ts;
                        printf("!!! BREAKTHROUGH !!! restart=%d it=%d R_pol=%d (VERIFIED 144/144!)\\n",
                               restart, it, best_rank);
                        fflush(stdout);
                        if (best_rank <= 22) break;
                    }
                }
            }
            if (best_rank <= 22) break;

            int n = (int)ts.size();
            u64 roll = rng() % 100;

            if (roll < 55) {
                // MOVE A: Rank-2 FLIP (preserves size n!)
                // Find a pair (i, j) such that rank(m_i ^ m_j) <= 2 -> replace (m_i, w_i),(m_j, w_j) with (m_i ^ m_j, w_i),(m_j, w_i^w_j)
                // OR find a pair (i, j) sharing a col c or row r -> transfer a rank-1 piece between them!
                int tries = 0;
                bool done = false;
                while (tries++ < 40) {
                    int i = rng() % n;
                    int j = rng() % n;
                    if (i == j) continue;
                    // Check direct rank-2 sum flip:
                    Mat12 s = mat_xor(ts[i].m, ts[j].m);
                    if (mat_rank_le2(s) <= 2) {
                        ts[i].m = s;
                        ts[i].refresh();
                        ts[j].w ^= ts[i].w;
                        flips++;
                        done = true;
                        break;
                    }
                    // Check weight-equal rank-1 transfer (if w_i == w_j, any X with rk(m_i^X)<=2 and rk(m_j^X)<=2!)
                    if (ts[i].w == ts[j].w) {
                        u16 ci[3], rj[3];
                        int nci = span_vecs(ts[i].u1, ts[i].u2, ci);
                        int nrj = span_vecs(ts[j].v1, ts[j].v2, rj);
                        if (nci && nrj) {
                            Mat12 X = outer12(ci[rng() % nci], rj[rng() % nrj]);
                            ts[i].m = mat_xor(ts[i].m, X); ts[i].refresh();
                            ts[j].m = mat_xor(ts[j].m, X); ts[j].refresh();
                            flips++;
                            done = true;
                            break;
                        }
                    }
                    // Check 3-way weight-zero transfer: find k with w_k == w_i ^ w_j and rk(m_k ^ X) <= 2!
                    u32 wk = ts[i].w ^ ts[j].w;
                    for (int k = 0; k < n; k++) {
                        if (k == i || k == j || ts[k].w != wk) continue;
                        // Try bridge X = c * r^T with c in col(i), r in row(j) -> check if rk(m_k ^ X) <= 2!
                        u16 ci[3], rj[3];
                        int nci = span_vecs(ts[i].u1, ts[i].u2, ci);
                        int nrj = span_vecs(ts[j].v1, ts[j].v2, rj);
                        for (int a = 0; a < nci && !done; a++) {
                            for (int b = 0; b < nrj && !done; b++) {
                                Mat12 X = outer12(ci[a], rj[b]);
                                Mat12 mk = mat_xor(ts[k].m, X);
                                if (mat_rank_le2(mk) <= 2) {
                                    ts[i].m = mat_xor(ts[i].m, X); ts[i].refresh();
                                    ts[j].m = mat_xor(ts[j].m, X); ts[j].refresh();
                                    ts[k].m = mk; ts[k].refresh();
                                    flips++;
                                    done = true;
                                }
                            }
                        }
                        if (done) break;
                    }
                    if (done) break;
                }
            } else if (roll < 85 && n < max_cap) {
                // MOVE B: Rank-2 PLUS move (n -> n+1, creates a rank-1 term that can merge with anything!)
                int i = rng() % n;
                int j = rng() % n;
                if (i == j) continue;
                u16 ci[3], rj[3];
                int nci, nrj;
                if (rng() & 1) {
                    nci = span_vecs(ts[i].u1, ts[i].u2, ci);
                    nrj = span_vecs(ts[j].v1, ts[j].v2, rj);
                } else {
                    nci = span_vecs(ts[j].u1, ts[j].u2, ci);
                    nrj = span_vecs(ts[i].v1, ts[i].v2, rj);
                }
                if (nci && nrj) {
                    Mat12 X = outer12(ci[rng() % nci], rj[rng() % nrj]);
                    ts[i].m = mat_xor(ts[i].m, X); ts[i].refresh();
                    ts[j].m = mat_xor(ts[j].m, X); ts[j].refresh();
                    Term nt;
                    nt.m = X;
                    nt.w = ts[i].w ^ ts[j].w;
                    nt.refresh();
                    ts.push_back(nt);
                    pluses++;
                }
            } else if (n < max_cap) {
                // MOVE C: Split one rank-2 term into TWO rank-1 terms (n -> n+1) so each can fuse independently!
                int i = rng() % n;
                if (ts[i].rk == 2) {
                    // Pick random GL_2(F_2) decomposition of M_i = u1 v1^T + u2 v2^T
                    u16 u1 = ts[i].u1, v1 = ts[i].v1, u2 = ts[i].u2, v2 = ts[i].v2;
                    int mode = rng() % 6;
                    u16 a = u1, b = v1, c = u2, d = v2;
                    if (mode == 1) { b = v1 ^ v2; c = u1 ^ u2; }
                    else if (mode == 2) { a = u1 ^ u2; d = v1 ^ v2; }
                    else if (mode == 3) { a = u2; b = v1 ^ v2; c = u1 ^ u2; d = v1; }
                    else if (mode == 4) { a = u1 ^ u2; b = v2; c = u1; d = v1 ^ v2; }
                    else if (mode == 5) { a = u2; b = v2; c = u1; d = v1; }
                    ts[i].m = outer12(a, b); ts[i].refresh();
                    Term nt;
                    nt.m = outer12(c, d);
                    nt.w = ts[i].w;
                    nt.refresh();
                    ts.push_back(nt);
                    pluses++;
                }
            } else {
                // At cap: greedily seek ANY 2-term merge or rank-1 absorption!
                // Try merging any two rank-1 terms (even with different weights -> wait, need same weight;
                // or flip weights to create duplicate weights!)
                int i = rng() % n, j = rng() % n;
                if (i != j) {
                    Mat12 s = mat_xor(ts[i].m, ts[j].m);
                    if (mat_rank_le2(s) <= 2) {
                        ts[i].m = s; ts[i].refresh();
                        ts[j].w ^= ts[i].w;
                        flips++;
                    }
                }
            }
        }
        printf("restart=%2d done: local_best=%d (global_best=%d) flips=%d pluses=%d merges=%d\n",
               restart, local_best, best_rank, flips, pluses, merges);
        fflush(stdout);
        if (best_rank <= 22) break;
    }

    if (best_rank < 25) {
        printf("\n=== VERIFIED NEW WORLD RECORD R_pol(GF(2^12)) = %d ===\n", best_rank);
        for (size_t i = 0; i < best_terms.size(); i++) {
            const auto& t = best_terms[i];
            printf("  %2zu: u1=%u v1=%u u2=%u v2=%u w=%u (rk=%d)\n", i, t.u1, t.v1, t.u2, t.v2, t.w, t.rk);
        }
    } else {
        printf("\nCompleted search: best R_pol = %d\n", best_rank);
    }
    return 0;
}
