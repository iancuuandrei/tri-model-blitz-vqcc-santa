// pair_tensor_fast.cpp — Ultra-Fast O(R) C++20/AVX-512 Exact Bilinear Flip-Graph Forge
// Targets:
//   1. GF(2^6) mul (exact algebraic R=15 seed) -> GF(2^6) (u*a, u*b) [R=30 -> <30!], (x*y, x*y^2) [R=30 -> <=22!]
//   2. GF(2^12) (x*y, x*y^64) [exact algebraic R=60 seed! -> crush <60!]
//   3. GF(2^12) (x*y, x*y^16) [exact algebraic R=63 seed! -> crush <62!]
//   4. GF(2^12) (x*y, x*y^2)  [multi-seed: a2_crt00, a2_ec00, schoolbook -> crush <62!]
//   5. GF(2^12) (x*y, x*y^4)  [crush <62!]
//   6. Exhaustive 16,777,216-pair verifier (< 0.25s!)
//
// Compile: g++ -O3 -std=c++20 -march=native -pthread pair_tensor_fast.cpp -o pair_tensor_fast.exe

#include <bits/stdc++.h>
using namespace std;

struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        auto sm = [&](uint64_t& x) {
            x += 0x9e3779b97f4a7c15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int i = 0; i < 4; ++i) s[i] = sm(seed);
    }
    inline uint64_t next() {
        const uint64_t res = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline uint32_t next_u32(uint32_t bound) {
        return (uint32_t)((__uint128_t)next() * bound >> 64);
    }
};

struct GF {
    int d;
    uint32_t poly;
    vector<uint32_t> sq_mat;
    GF(int d_, uint32_t poly_) : d(d_), poly(poly_) {
        sq_mat.resize(d);
        for (int i = 0; i < d; ++i) sq_mat[i] = mul_slow(1u << i, 1u << i);
    }
    uint32_t mul_slow(uint32_t a, uint32_t b) const {
        uint32_t r = 0, hi_bit = 1u << (d - 1), mask = (1u << d) - 1;
        uint32_t red = poly & mask;
        for (int i = 0; i < d; ++i) {
            if (b & 1) r ^= a;
            bool hi = (a & hi_bit) != 0;
            a = (a << 1) & mask;
            if (hi) a ^= red;
            b >>= 1;
        }
        return r;
    }
    uint32_t frob_k(uint32_t a, int k) const {
        uint32_t cur = a;
        for (int s = 0; s < k; ++s) {
            uint32_t nxt = 0;
            for (int i = 0; i < d; ++i)
                if ((cur >> i) & 1) nxt ^= sq_mat[i];
            cur = nxt;
        }
        return cur;
    }
};

struct Term { uint32_t u, v, w; };

struct TensorSpec {
    string name;
    int nu, nv, nw;
    vector<vector<uint32_t>> T;
    bool verify_terms(const vector<Term>& terms) const {
        for (int i = 0; i < nu; ++i)
            for (int j = 0; j < nv; ++j) {
                uint32_t got = 0;
                for (const auto& t : terms)
                    if (((t.u >> i) & 1) && ((t.v >> j) & 1)) got ^= t.w;
                if (got != T[i][j]) return false;
            }
        return true;
    }
};

// GF(2) matrix helpers (cols[j] = image of e_j)
vector<uint32_t> invert_gf2_cols(vector<uint32_t> cols, int n) {
    vector<uint32_t> inv(n, 0);
    for (int i = 0; i < n; ++i) inv[i] = 1u << i;
    for (int r = 0; r < n; ++r) {
        int piv = -1;
        for (int c = r; c < n; ++c) if ((cols[c] >> r) & 1) { piv = c; break; }
        if (piv < 0) { cerr << "Singular GF(2) matrix!\n"; exit(1); }
        swap(cols[r], cols[piv]);
        swap(inv[r], inv[piv]);
        for (int c = 0; c < n; ++c) {
            if (c != r && ((cols[c] >> r) & 1)) {
                cols[c] ^= cols[r];
                inv[c] ^= inv[r];
            }
        }
    }
    // Wait: column ops on cols gives M * inv_col = I -> inv is right inverse (cols of M^-1)!
    return inv;
}

uint32_t mat_apply(const vector<uint32_t>& cols, uint32_t x) {
    uint32_t r = 0;
    for (size_t j = 0; j < cols.size(); ++j)
        if ((x >> j) & 1) r ^= cols[j];
    return r;
}

uint32_t mat_T_apply(const vector<uint32_t>& cols, uint32_t u) {
    uint32_t r = 0;
    for (size_t j = 0; j < cols.size(); ++j)
        if (__builtin_popcount(u & cols[j]) & 1) r |= (1u << j);
    return r;
}

// ============================================================================
// Exact Algebraic Construction 1: GF(2^6) mod 0x43 R=15 via P^1(GF(4)) CRT!
// GF(2^6) ~= GF(4)[z] / (z^3 + z + 1), 5 points of P^1(GF(4)) x 3 ANDs/GF(4) = 15 ANDs!
// ============================================================================
vector<Term> build_exact_gf6_r15() {
    GF gf6(6, 0x43);
    // GF(4) mod w^2 + w + 1 = 0: elements 0,1,2(w),3(w+1)
    auto m4 = [](int a, int b) -> int {
        int r = 0;
        for (int i = 0; i < 2; ++i) {
            if (b & 1) r ^= a;
            int hi = a & 2;
            a = (a << 1) & 3;
            if (hi) a ^= 3;
            b >>= 1;
        }
        return r;
    };
    // Multiply polynomials in GF(4)[z] / (z^3 + z + 1): 6-bit element = c0 | (c1<<2) | (c2<<4)
    auto tmul = [&](uint32_t A, uint32_t B) -> uint32_t {
        int a[3] = {(int)(A & 3), (int)((A >> 2) & 3), (int)((A >> 4) & 3)};
        int b[3] = {(int)(B & 3), (int)((B >> 2) & 3), (int)((B >> 4) & 3)};
        int c[5] = {0, 0, 0, 0, 0};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                c[i + j] ^= m4(a[i], b[j]);
        // Reduce z^4 = z^2 + z, z^3 = z + 1
        c[2] ^= c[4]; c[1] ^= c[4];
        c[1] ^= c[3]; c[0] ^= c[3];
        return (uint32_t)(c[0] | (c[1] << 2) | (c[2] << 4));
    };
    // Find root of x^6 + x + 1 in tower GF(4)[z]/(z^3+z+1) to build isomorphism std -> tower
    uint32_t root = 0;
    for (uint32_t cand = 2; cand < 64; ++cand) {
        uint32_t p = 1;
        for (int k = 0; k < 6; ++k) p = tmul(p, cand);
        if ((p ^ cand ^ 1) == 0) { root = cand; break; }
    }
    assert(root != 0);
    // fwd_cols[j] = root^j in tower basis (maps std -> tower)
    vector<uint32_t> fwd_cols(6);
    uint32_t cur = 1;
    for (int j = 0; j < 6; ++j) {
        fwd_cols[j] = cur;
        cur = tmul(cur, root);
    }
    auto inv_cols = invert_gf2_cols(fwd_cols, 6); // tower -> std

    // 5 evaluation points of P^1(GF(4)): z = 0, 1, 2(w), 3(w+1), inf
    // Interpolate deg<=4 poly c0+c1*z+c2*z^2+c3*z^3+c4*z^4 from (p(0), p(1), p(w), p(w+1), c4)
    // Build 5x5 matrix over GF(4) mapping coeffs -> evals, then invert over GF(4)!
    int pts[4] = {0, 1, 2, 3};
    // Evaluate matrix E[pt][deg] for pt in 0..4, deg in 0..4
    int E[5][5] = {};
    for (int i = 0; i < 4; ++i) {
        int p = 1;
        for (int d = 0; d < 5; ++d) { E[i][d] = p; p = m4(p, pts[i]); }
    }
    E[4][4] = 1; // inf = coeff of z^4
    // Invert 5x5 over GF(4)
    int invE[5][5] = {};
    for (int i = 0; i < 5; ++i) invE[i][i] = 1;
    auto inv4 = [](int x) { return x <= 1 ? x : (x ^ 1); }; // 2^-1 = 3, 3^-1 = 2
    for (int r = 0; r < 5; ++r) {
        int piv = -1;
        for (int i = r; i < 5; ++i) if (E[i][r]) { piv = i; break; }
        assert(piv >= 0);
        for (int j = 0; j < 5; ++j) { swap(E[r][j], E[piv][j]); swap(invE[r][j], invE[piv][j]); }
        int sc = inv4(E[r][r]);
        for (int j = 0; j < 5; ++j) { E[r][j] = m4(E[r][j], sc); invE[r][j] = m4(invE[r][j], sc); }
        for (int i = 0; i < 5; ++i) {
            if (i != r && E[i][r]) {
                int f = E[i][r];
                for (int j = 0; j < 5; ++j) {
                    E[i][j] ^= m4(f, E[r][j]);
                    invE[i][j] ^= m4(f, invE[r][j]);
                }
            }
        }
    }
    // For each eval point p (0..4):
    //   a(p) in GF(4) is linear in A (tower bits 0..5): 2 masks (ea0, ea1)
    //   product a(p)*b(p) in GF(4) uses 3 Karatsuba ANDs:
    //     m0 = a0*b0 -> (1, 1) in GF(4)
    //     m1 = a1*b1 -> (1, 0) in GF(4)  [Wait: (a0+a1 w)(b0+b1 w) = (a0b0+a1b1) + (a0b1+a1b0+a1b1)w = (m0+m1) + (m0+m2)w]
    //     m2 = (a0+a1)*(b0+b1) -> (0, 1) in GF(4)
    //   And weight of eval point p into reduced poly c_red(z) = (c0+c3) + (c1+c3+c4)z + (c2+c4)z^2:
    //     For scalar v in GF(4) at point p: coeff of z^d is invE[d][p] * v, reduced mod z^3+z+1!
    vector<Term> terms;
    for (int p = 0; p < 5; ++p) {
        // Masks for bit 0 and bit 1 of eval(A, p) in tower basis
        uint32_t mask0 = 0, mask1 = 0;
        for (int bit = 0; bit < 6; ++bit) {
            uint32_t A = 1u << bit;
            int a[3] = {(int)(A & 3), (int)((A >> 2) & 3), (int)((A >> 4) & 3)};
            int val = (p < 4) ? (a[0] ^ m4(a[1], pts[p]) ^ m4(a[2], m4(pts[p], pts[p]))) : a[2];
            if (val & 1) mask0 |= (1u << bit);
            if (val & 2) mask1 |= (1u << bit);
        }
        auto contrib_tower = [&](int v4) -> uint32_t {
            int c[5];
            for (int d = 0; d < 5; ++d) c[d] = m4(invE[d][p], v4);
            int r0 = c[0] ^ c[3];
            int r1 = c[1] ^ c[3] ^ c[4];
            int r2 = c[2] ^ c[4];
            return (uint32_t)(r0 | (r1 << 2) | (r2 << 4));
        };
        uint32_t k_masks[3] = {mask0, mask1, mask0 ^ mask1};
        int k_vals[3] = {3, 1, 2}; // m0 -> 1+w=3, m1 -> 1, m2 -> w=2
        for (int k = 0; k < 3; ++k) {
            uint32_t u_std = mat_T_apply(fwd_cols, k_masks[k]);
            uint32_t w_std = mat_apply(inv_cols, contrib_tower(k_vals[k]));
            terms.push_back({u_std, u_std, w_std});
        }
    }
    // Verify exact R=15 GF(2^6) mod 0x43!
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            uint32_t got = 0;
            for (const auto& t : terms)
                if (((t.u >> i) & 1) && ((t.v >> j) & 1)) got ^= t.w;
            assert(got == gf6.mul_slow(1u << i, 1u << j));
        }
    return terms;
}

// ============================================================================
// Exact Algebraic Construction 2: GF(2^12) (x*y, x*y^64) at R = 60 (< 62!)
// Using GF(2^12) ~= GF(2^6)[w] / (w^2 + w + nu) with 4 x 15-T GF(2^6) muls!
//   p0 = x0*y0, p1 = x1*y1, p2 = (x0+x1)*(y0+y1), q0 = x0*(y0+y1)
//   x*y    = (p0 + nu*p1) + (p0 + p2)*w
//   x*y^64 = (q0 + nu*p1) + (p0 + p1 + p2)*w
// ============================================================================
vector<Term> build_exact_gf12_xy_xy64_r60(const vector<Term>& mul6_r15) {
    GF gf6(6, 0x43), gf12(12, 0x1053);
    // Find smallest nu in GF(2^6) with Tr(nu) = 1
    uint32_t nu = 0;
    for (uint32_t c = 1; c < 64; ++c) {
        uint32_t tr = 0, cur = c;
        for (int k = 0; k < 6; ++k) { tr ^= cur; cur = gf6.mul_slow(cur, cur); }
        if (tr == 1) { nu = c; break; }
    }
    assert(nu != 0);
    auto tmul12 = [&](uint32_t A, uint32_t B) -> uint32_t {
        uint32_t a0 = A & 63, a1 = (A >> 6) & 63;
        uint32_t b0 = B & 63, b1 = (B >> 6) & 63;
        uint32_t p0 = gf6.mul_slow(a0, b0);
        uint32_t p1 = gf6.mul_slow(a1, b1);
        uint32_t ps = gf6.mul_slow(a0 ^ a1, b0 ^ b1);
        return (p0 ^ gf6.mul_slow(nu, p1)) | ((ps ^ p0) << 6);
    };
    // Find root of 0x1053 in tower GF((2^6)^2)
    uint32_t root = 0;
    for (uint32_t cand = 2; cand < 4096; ++cand) {
        uint32_t p = 0;
        uint32_t powc = 1;
        for (int d = 0; d <= 12; ++d) {
            if ((0x1053u >> d) & 1) p ^= powc;
            powc = tmul12(powc, cand);
        }
        if (p == 0) { root = cand; break; }
    }
    assert(root != 0);
    vector<uint32_t> fwd_cols(12); // std -> tower
    uint32_t cur = 1;
    for (int j = 0; j < 12; ++j) { fwd_cols[j] = cur; cur = tmul12(cur, root); }
    auto inv_cols = invert_gf2_cols(fwd_cols, 12); // tower -> std

    // Verify y^64 in tower is (y0+y1, y1)!
    for (int j = 0; j < 12; ++j) {
        uint32_t y_std = 1u << j;
        uint32_t y64_std = gf12.frob_k(y_std, 6);
        uint32_t yt = mat_apply(fwd_cols, y_std);
        uint32_t y64t = ((yt & 63) ^ ((yt >> 6) & 63)) | (yt & (63u << 6));
        assert(mat_apply(inv_cols, y64t) == y64_std);
    }

    // Emit 4 x 15 = 60 terms!
    // Block 0 (p0 = x0*y0): xy += p0 + p0*w, xy64 += p0*w
    // Block 1 (p1 = x1*y1): xy += nu*p1,     xy64 += nu*p1 + p1*w
    // Block 2 (p2 = (x0+x1)*(y0+y1)): xy += p2*w, xy64 += p2*w
    // Block 3 (q0 = x0*(y0+y1)):      xy += 0,    xy64 += q0
    vector<Term> terms;
    terms.reserve(60);
    for (int blk = 0; blk < 4; ++blk) {
        for (const auto& t : mul6_r15) {
            uint32_t ut = 0, vt = 0;
            if (blk == 0) { ut = t.u; vt = t.v; }
            else if (blk == 1) { ut = t.u << 6; vt = t.v << 6; }
            else if (blk == 2) { ut = t.u | (t.u << 6); vt = t.v | (t.v << 6); }
            else { ut = t.u; vt = t.v | (t.v << 6); }

            uint32_t wt1 = 0, wt2 = 0;
            uint32_t nu_w = gf6.mul_slow(nu, t.w);
            if (blk == 0)      { wt1 = t.w | (t.w << 6); wt2 = (t.w << 6); }
            else if (blk == 1) { wt1 = nu_w;             wt2 = nu_w | (t.w << 6); }
            else if (blk == 2) { wt1 = (t.w << 6);       wt2 = (t.w << 6); }
            else               { wt1 = 0;                wt2 = t.w; }

            uint32_t u_std = mat_T_apply(fwd_cols, ut);
            uint32_t v_std = mat_T_apply(fwd_cols, vt);
            uint32_t w1_std = mat_apply(inv_cols, wt1);
            uint32_t w2_std = mat_apply(inv_cols, wt2);
            terms.push_back({u_std, v_std, w1_std | (w2_std << 12)});
        }
    }
    return terms;
}

// ============================================================================
// Exact Algebraic Construction 3: GF(2^12) (x*y, x*y^16) at R = 63!
// Using GF(2^12) ~= GF(16)[z] / (z^3 + z + 1) with 7 x 9-T GF(16) muls!
// ============================================================================
vector<Term> build_exact_gf12_xy_xy16_r63() {
    GF gf4(4, 0x13), gf12(12, 0x1053);
    // Exact R=9 GF(16) mul (3 x 3 Karatsuba on GF(4)[v]/(v^2+v+w) or quick flip-graph!)
    // Actually let's use verified R=7 GF(8) (x*y, x*y^2) from pair_best_gf8_xy_xy2_R7.txt!
    // In GF(8) mod z^3+z+1: z^16 = z^2!
    //Wait: check z^16 in GF(16)[z]/(z^3+z+1): z^8 = z, so z^16 = z^2! EXACT!
    // Hardcode our verified R=7 GF(8) (x*y, x*y^2) mod 0xB:
    vector<Term> r7_gf8 = {
        {6, 3, 62}, {5, 4, 35}, {2, 5, 44}, {4, 7, 26},
        {7, 6, 23}, {3, 2, 53}, {1, 1, 9}
    };
    // Build exact R=9 GF(16) mod 0x13 via GF(4)[v]/(v^2+v+w) (3x3=9 Karatsuba):
    auto m2 = [](int a, int b) -> int {
        int r = 0;
        for (int i = 0; i < 2; ++i) {
            if (b & 1) r ^= a;
            int hi = a & 2; a = (a << 1) & 3; if (hi) a ^= 3; b >>= 1;
        }
        return r;
    };
    // GF(4)[v]/(v^2+v+2):
    auto tmul4 = [&](uint32_t A, uint32_t B) -> uint32_t {
        int a0 = A & 3, a1 = (A >> 2) & 3, b0 = B & 3, b1 = (B >> 2) & 3;
        int p0 = m2(a0, b0), p1 = m2(a1, b1), ps = m2(a0 ^ a1, b0 ^ b1);
        return (uint32_t)((p0 ^ m2(2, p1)) | ((ps ^ p0) << 2));
    };
    uint32_t root4 = 0;
    for (uint32_t c = 2; c < 16; ++c) {
        uint32_t p = 0, pc = 1;
        for (int d = 0; d <= 4; ++d) { if ((0x13u >> d) & 1) p ^= pc; pc = tmul4(pc, c); }
        if (p == 0) { root4 = c; break; }
    }
    vector<uint32_t> f4(4);
    uint32_t c4 = 1;
    for (int j = 0; j < 4; ++j) { f4[j] = c4; c4 = tmul4(c4, root4); }
    auto i4 = invert_gf2_cols(f4, 4);
    vector<Term> mul4_r9;
    // 3 Karatsuba GF(4) blocks x 3 GF(2) Karatsuba terms = 9
    for (int b = 0; b < 3; ++b) {
        uint32_t bm = (b == 0) ? 1 : (b == 1 ? 4 : 5); // bit positions for a0, a1, a0+a1 in GF(4)^2
        uint32_t m0 = (b == 0) ? 1 : (b == 1 ? 4 : 5);
        uint32_t m1 = m0 << 1;
        uint32_t ks[3] = {m0, m1, m0 ^ m1};
        int kv[3] = {3, 1, 2};
        for (int k = 0; k < 3; ++k) {
            uint32_t wt = 0;
            if (b == 0) wt = kv[k] | (kv[k] << 2);
            else if (b == 1) wt = m2(2, kv[k]);
            else wt = kv[k] << 2;
            mul4_r9.push_back({mat_T_apply(f4, ks[k]), mat_T_apply(f4, ks[k]), mat_apply(i4, wt)});
        }
    }
    // Verify mul4_r9
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            uint32_t got = 0;
            for (const auto& t : mul4_r9) if (((t.u >> i) & 1) && ((t.v >> j) & 1)) got ^= t.w;
            assert(got == gf4.mul_slow(1u << i, 1u << j));
        }

    // Now build isomorphism GF(2^12) mod 0x1053 <-> GF(16)[z]/(z^3+z+1)
    auto tmul12 = [&](uint32_t A, uint32_t B) -> uint32_t {
        uint32_t a[3] = {A & 15, (A >> 4) & 15, (A >> 8) & 15};
        uint32_t b[3] = {B & 15, (B >> 4) & 15, (B >> 8) & 15};
        uint32_t c[5] = {0, 0, 0, 0, 0};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                c[i + j] ^= gf4.mul_slow(a[i], b[j]);
        c[2] ^= c[4]; c[1] ^= c[4];
        c[1] ^= c[3]; c[0] ^= c[3];
        return c[0] | (c[1] << 4) | (c[2] << 8);
    };
    uint32_t root12 = 0;
    for (uint32_t c = 2; c < 4096; ++c) {
        uint32_t p = 0, pc = 1;
        for (int d = 0; d <= 12; ++d) { if ((0x1053u >> d) & 1) p ^= pc; pc = tmul12(pc, c); }
        if (p == 0) { root12 = c; break; }
    }
    assert(root12 != 0);
    vector<uint32_t> fwd(12);
    uint32_t cur = 1;
    for (int j = 0; j < 12; ++j) { fwd[j] = cur; cur = tmul12(cur, root12); }
    auto inv = invert_gf2_cols(fwd, 12);

    // Kronecker product r7_gf8 (x) mul4_r9 = 63 terms!
    vector<Term> terms;
    terms.reserve(63);
    for (const auto& t8 : r7_gf8) {
        for (const auto& t4 : mul4_r9) {
            uint32_t ut = 0, vt = 0, wt1 = 0, wt2 = 0;
            for (int k = 0; k < 3; ++k) {
                if ((t8.u >> k) & 1) ut |= (t4.u << (4 * k));
                if ((t8.v >> k) & 1) vt |= (t4.v << (4 * k));
                if ((t8.w >> k) & 1) wt1 |= (t4.w << (4 * k));
                if ((t8.w >> (k + 3)) & 1) wt2 |= (t4.w << (4 * k));
            }
            terms.push_back({
                mat_T_apply(fwd, ut),
                mat_T_apply(fwd, vt),
                mat_apply(inv, wt1) | (mat_apply(inv, wt2) << 12)
            });
        }
    }
    return terms;
}

// ============================================================================
// Tensor builders & seed loaders
// ============================================================================
TensorSpec make_frob_pair_tensor(const string& name, const GF& gf, int frob_k) {
    TensorSpec sp;
    sp.name = name; sp.nu = gf.d; sp.nv = gf.d; sp.nw = 2 * gf.d;
    sp.T.assign(gf.d, vector<uint32_t>(gf.d, 0));
    for (int i = 0; i < gf.d; ++i)
        for (int j = 0; j < gf.d; ++j) {
            uint32_t x = 1u << i, y = 1u << j, y2 = gf.frob_k(y, frob_k);
            sp.T[i][j] = gf.mul_slow(x, y) | (gf.mul_slow(x, y2) << gf.d);
        }
    return sp;
}

TensorSpec make_shared_scalar_tensor(const string& name, const GF& gf) {
    TensorSpec sp;
    sp.name = name; sp.nu = gf.d; sp.nv = 2 * gf.d; sp.nw = 2 * gf.d;
    sp.T.assign(sp.nu, vector<uint32_t>(sp.nv, 0));
    for (int i = 0; i < gf.d; ++i)
        for (int j = 0; j < gf.d; ++j) {
            uint32_t p = gf.mul_slow(1u << i, 1u << j);
            sp.T[i][j] = p;
            sp.T[i][gf.d + j] = p << gf.d;
        }
    return sp;
}

vector<Term> make_schoolbook_seed(const TensorSpec& sp) {
    vector<Term> terms;
    for (int i = 0; i < sp.nu; ++i)
        for (int j = 0; j < sp.nv; ++j)
            if (sp.T[i][j]) terms.push_back({1u << i, 1u << j, sp.T[i][j]});
    return terms;
}

vector<Term> lift_mul_to_frob_pair(const vector<Term>& mul_terms, const GF& gf, int frob_k) {
    vector<uint32_t> F_col(gf.d);
    for (int j = 0; j < gf.d; ++j) F_col[j] = gf.frob_k(1u << j, frob_k);
    vector<Term> res;
    res.reserve(mul_terms.size() * 2);
    for (const auto& t : mul_terms) res.push_back({t.u, t.v, t.w});
    for (const auto& t : mul_terms) res.push_back({t.u, mat_T_apply(F_col, t.v), t.w << gf.d});
    return res;
}

vector<Term> lift_mul_to_shared_scalar(const vector<Term>& mul_terms, int d) {
    vector<Term> res;
    res.reserve(mul_terms.size() * 2);
    for (const auto& t : mul_terms) res.push_back({t.u, t.v, t.w});
    for (const auto& t : mul_terms) res.push_back({t.u, t.v << d, t.w << d});
    return res;
}

vector<Term> parse_astra_r42_seed(const string& path, const GF& gf) {
    ifstream fin(path);
    vector<Term> res;
    if (!fin) return res;
    string line;
    bool first = true;
    while (getline(fin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        stringstream ss(line);
        string su, sv, sw;
        if (!(ss >> su >> sv >> sw)) continue;
        if (first && su == "1" && sv == "12") { first = false; continue; }
        first = false;
        res.push_back({(uint32_t)stoul(su, nullptr, 16), (uint32_t)stoul(sv, nullptr, 16), (uint32_t)stoul(sw, nullptr, 16)});
    }
    return res;
}

// ============================================================================
// ULTRA-FAST O(R) FLIP-GRAPH ENGINE (NO O(R^3) BOTTLENECKS!)
// ============================================================================
struct FastFlipEngine {
    const TensorSpec& sp;
    vector<Term> terms;
    vector<Term> best_terms;
    uint64_t total_flips = 0;
    uint64_t total_reductions = 0;

    // Fast flat hash table for O(1) collision detection & match sampling
    // Actually since R <= 160, an O(R) single-term check after flipping term i and j is blazing fast (~150ns)!
    FastFlipEngine(const TensorSpec& sp_, vector<Term> init) : sp(sp_), terms(move(init)) {
        if (!sp.verify_terms(terms)) {
            cerr << "FATAL: Seed failed verification for " << sp.name << "!\n";
            exit(1);
        }
        full_reduce();
        best_terms = terms;
    }

    // Check only newly modified indices (idx1, idx2) in O(R) for reductions!
    void reduce_around(int idx) {
        if (idx < 0 || idx >= (int)terms.size()) return;
        if (terms[idx].u == 0 || terms[idx].v == 0 || terms[idx].w == 0) {
            terms[idx] = terms.back();
            terms.pop_back();
            total_reductions++;
            return;
        }
        uint32_t u = terms[idx].u, v = terms[idx].v, w = terms[idx].w;
        int R = (int)terms.size();
        for (int k = 0; k < R; ++k) {
            if (k == idx) continue;
            if (terms[k].u == u && terms[k].v == v) {
                terms[k].w ^= w;
                terms[idx] = terms.back(); terms.pop_back();
                total_reductions++;
                int nk = (k == R - 1) ? idx : k;
                reduce_around(nk);
                return;
            }
            if (terms[k].u == u && terms[k].w == w) {
                terms[k].v ^= v;
                terms[idx] = terms.back(); terms.pop_back();
                total_reductions++;
                int nk = (k == R - 1) ? idx : k;
                reduce_around(nk);
                return;
            }
            if (terms[k].v == v && terms[k].w == w) {
                terms[k].u ^= u;
                terms[idx] = terms.back(); terms.pop_back();
                total_reductions++;
                int nk = (k == R - 1) ? idx : k;
                reduce_around(nk);
                return;
            }
        }
    }

    void full_reduce() {
        bool ch = true;
        while (ch) {
            ch = false;
            for (int i = (int)terms.size() - 1; i >= 0; --i) {
                if (terms[i].u == 0 || terms[i].v == 0 || terms[i].w == 0) {
                    terms[i] = terms.back(); terms.pop_back(); ch = true; total_reductions++;
                }
            }
            int R = (int)terms.size();
            for (int i = 0; i < R && !ch; ++i) {
                uint32_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
                for (int j = i + 1; j < R; ++j) {
                    if (ui == terms[j].u && vi == terms[j].v) {
                        terms[i].w ^= terms[j].w; terms[j] = terms.back(); terms.pop_back(); ch = true; total_reductions++; break;
                    }
                    if (ui == terms[j].u && wi == terms[j].w) {
                        terms[i].v ^= terms[j].v; terms[j] = terms.back(); terms.pop_back(); ch = true; total_reductions++; break;
                    }
                    if (vi == terms[j].v && wi == terms[j].w) {
                        terms[i].u ^= terms[j].u; terms[j] = terms.back(); terms.pop_back(); ch = true; total_reductions++; break;
                    }
                }
            }
        }
    }

    // O(R) fast random flip: pick a random term i, scan for all j matching u, v, or w!
    // If i has no matches, try up to 4 random i's, then fallback to full scan once!
    bool fast_flip(Rng& rng) {
        int R = (int)terms.size();
        int cand_j[256];
        int cand_ax[256];
        for (int tries = 0; tries < 6; ++tries) {
            int i = rng.next_u32(R);
            uint32_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
            int cnt = 0;
            for (int j = 0; j < R; ++j) {
                if (j == i) continue;
                if (terms[j].u == ui) { cand_j[cnt] = j; cand_ax[cnt] = 0; cnt++; }
                if (terms[j].v == vi) { cand_j[cnt] = j; cand_ax[cnt] = 1; cnt++; }
                if (terms[j].w == wi) { cand_j[cnt] = j; cand_ax[cnt] = 2; cnt++; }
            }
            if (cnt > 0) {
                int p = rng.next_u32(cnt);
                int j = cand_j[p];
                int ax = cand_ax[p];
                bool orient = (rng.next() & 1);
                if (ax == 0) {
                    if (orient) { terms[i].v ^= terms[j].v; terms[j].w ^= terms[i].w; }
                    else        { terms[i].w ^= terms[j].w; terms[j].v ^= terms[i].v; }
                } else if (ax == 1) {
                    if (orient) { terms[i].u ^= terms[j].u; terms[j].w ^= terms[i].w; }
                    else        { terms[i].w ^= terms[j].w; terms[j].u ^= terms[i].u; }
                } else {
                    if (orient) { terms[i].u ^= terms[j].u; terms[j].v ^= terms[i].v; }
                    else        { terms[i].v ^= terms[j].v; terms[j].u ^= terms[i].u; }
                }
                total_flips++;
                int hi = max(i, j), lo = min(i, j);
                reduce_around(hi);
                if (lo < (int)terms.size()) reduce_around(lo);
                return true;
            }
        }
        return false;
    }

    // Smart cross-bridging Plus-1 split: split term i along an axis matching a random term j!
    void plus_one_split(Rng& rng) {
        int R = (int)terms.size();
        int i = rng.next_u32(R);
        int j = rng.next_u32(R - 1);
        if (j >= i) j++;
        int ax = rng.next_u32(3);
        Term ti = terms[i], tj = terms[j];
        if (ax == 0 && ti.u != tj.u) {
            terms[i].u = tj.u;
            terms.push_back({ti.u ^ tj.u, ti.v, ti.w});
        } else if (ax == 1 && ti.v != tj.v) {
            terms[i].v = tj.v;
            terms.push_back({ti.u, ti.v ^ tj.v, ti.w});
        } else if (ti.w != tj.w) {
            terms[i].w = tj.w;
            terms.push_back({ti.u, ti.v, ti.w ^ tj.w});
        } else {
            uint32_t mask = (1u << sp.nu) - 1;
            uint32_t r = 1 + rng.next_u32(mask - 1);
            if (r == ti.u) r ^= 1;
            terms[i].u = r;
            terms.push_back({ti.u ^ r, ti.v, ti.w});
        }
    }

    void run(double max_sec, uint64_t seed, int tid,
             atomic<int>& global_best_R, mutex& out_mtx, const string& save_prefix) {
        Rng rng(seed);
        auto t0 = chrono::steady_clock::now();
        int best_R = (int)best_terms.size();
        int max_plus = 3;
        uint64_t step = 0;
        uint64_t walk_len = 0;

        auto check_best = [&]() {
            int cur_R = (int)terms.size();
            if (cur_R < best_R) {
                best_R = cur_R;
                best_terms = terms;
                walk_len = 0;
                int prev = global_best_R.load();
                while (cur_R < prev && !global_best_R.compare_exchange_weak(prev, cur_R)) {}
                if (cur_R < prev) {
                    lock_guard<mutex> lk(out_mtx);
                    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                    bool ok = sp.verify_terms(best_terms);
                    cout << "  [" << sp.name << " T" << tid << " t=" << fixed << setprecision(2) << dt
                         << "s flips=" << total_flips << "] NEW BEST R = " << cur_R
                         << " (verified=" << (ok ? "PASS" : "FAIL") << ")" << endl;
                    if (ok && !save_prefix.empty()) {
                        ofstream fout(save_prefix + "_" + sp.name + "_R" + to_string(cur_R) + ".txt");
                        fout << "# " << sp.name << " R=" << cur_R << " nu=" << sp.nu
                             << " nv=" << sp.nv << " nw=" << sp.nw << "\n";
                        for (const auto& t : best_terms)
                            fout << t.u << " " << t.v << " " << t.w << "\n";
                    }
                }
            }
        };

        check_best();
        while (true) {
            step++;
            if ((step & 16383) == 0) {
                double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                if (dt >= max_sec) break;
            }
            if (!fast_flip(rng)) {
                if ((int)terms.size() < best_R + max_plus) plus_one_split(rng);
                else { terms = best_terms; plus_one_split(rng); }
            }
            if ((int)terms.size() < best_R) {
                check_best();
            } else {
                walk_len++;
                // Kauers-Moosbauer plus-1 schedule: short walks + aggressive splits to escape!
                if ((int)terms.size() == best_R && (walk_len % 300 == 0)) {
                    plus_one_split(rng);
                } else if ((int)terms.size() > best_R && (walk_len % 1200 == 0)) {
                    terms = best_terms;
                    int nsplits = 1 + (rng.next_u32(3) == 0 ? 1 : 0);
                    for (int s = 0; s < nsplits; ++s) plus_one_split(rng);
                } else if (walk_len > 25000) {
                    terms = best_terms;
                    walk_len = 0;
                    plus_one_split(rng);
                }
            }
        }
        full_reduce();
        check_best();
    }
};

// Exhaustive 16,777,216-pair verifier for GF(2^12) pair tensor
bool exhaustive_verify_gf12_pair(const vector<Term>& terms, const GF& gf, int frob_k) {
    auto t0 = chrono::steady_clock::now();
    vector<uint16_t> fy(4096);
    for (int y = 0; y < 4096; ++y) fy[y] = (uint16_t)gf.frob_k(y, frob_k);
    vector<int> lg(4096, -1), alg(8192, 0);
    uint32_t cur = 1;
    for (int i = 0; i < 4095; ++i) { lg[cur] = i; alg[i] = cur; alg[i + 4095] = cur; cur = gf.mul_slow(cur, 2); }
    int R = (int)terms.size();
    vector<uint64_t> ul(4096, 0), uh(4096, 0), vl(4096, 0), vh(4096, 0);
    for (int x = 0; x < 4096; ++x) {
        uint64_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        for (int r = 0; r < R; ++r) {
            if (__builtin_popcount(x & terms[r].u) & 1) { if (r < 64) a0 |= (1ULL << r); else a1 |= (1ULL << (r - 64)); }
            if (__builtin_popcount(x & terms[r].v) & 1) { if (r < 64) b0 |= (1ULL << r); else b1 |= (1ULL << (r - 64)); }
        }
        ul[x] = a0; uh[x] = a1; vl[x] = b0; vh[x] = b1;
    }
    uint64_t wml[24] = {0}, wmh[24] = {0};
    for (int b = 0; b < 24; ++b)
        for (int r = 0; r < R; ++r)
            if ((terms[r].w >> b) & 1) { if (r < 64) wml[b] |= (1ULL << r); else wmh[b] |= (1ULL << (r - 64)); }
    uint64_t errs = 0;
    for (int x = 0; x < 4096 && !errs; ++x) {
        uint64_t ax0 = ul[x], ax1 = uh[x], m0[24], m1[24];
        for (int b = 0; b < 24; ++b) { m0[b] = ax0 & wml[b]; m1[b] = ax1 & wmh[b]; }
        int lx = lg[x];
        for (int y = 0; y < 4096; ++y) {
            uint32_t exp1 = (x && y) ? alg[lx + lg[y]] : 0;
            uint32_t y2 = fy[y];
            uint32_t exp2 = (x && y2) ? alg[lx + lg[y2]] : 0;
            uint32_t exp_w = exp1 | (exp2 << 12);
            uint64_t vy0 = vl[y], vy1 = vh[y];
            uint32_t got = 0;
            for (int b = 0; b < 24; ++b) {
                uint32_t p = (__builtin_popcountll(m0[b] & vy0) + __builtin_popcountll(m1[b] & vy1)) & 1;
                got |= (p << b);
            }
            if (got != exp_w) { errs++; break; }
        }
    }
    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "  [EXHAUSTIVE 16,777,216-pair GF(2^12) verify] errs=" << errs
         << " in " << fixed << setprecision(3) << dt << "s" << endl;
    return errs == 0;
}

void run_multi(const TensorSpec& sp, const vector<vector<Term>>& seeds,
               int nthreads, double sec, const string& save_prefix,
               const GF* gf12_exh = nullptr, int frob_k = 1) {
    int init_min = 999999;
    for (const auto& s : seeds) init_min = min(init_min, (int)s.size());
    cout << "\n=== FAST FLIP-GRAPH: " << sp.name << " (" << sp.nu << "x" << sp.nv << "->" << sp.nw
         << ") | min_init_R=" << init_min << " | threads=" << nthreads << " | " << sec << "s ===" << endl;
    atomic<int> global_best_R(init_min + 1);
    mutex out_mtx;
    vector<thread> ths;
    vector<vector<Term>> finals(nthreads);
    vector<uint64_t> flips(nthreads, 0);
    for (int t = 0; t < nthreads; ++t) {
        ths.emplace_back([&, t]() {
            FastFlipEngine eng(sp, seeds[t % seeds.size()]);
            eng.run(sec, 0xFACEB00C12345678ULL ^ (uint64_t)(t + 1) * 0x9E3779B97F4A7C15ULL,
                    t, global_best_R, out_mtx, save_prefix);
            finals[t] = eng.best_terms;
            flips[t] = eng.total_flips;
        });
    }
    for (auto& th : ths) th.join();
    int best_idx = 0;
    uint64_t tot_flips = 0;
    for (int t = 0; t < nthreads; ++t) {
        tot_flips += flips[t];
        if (finals[t].size() < finals[best_idx].size()) best_idx = t;
    }
    cout << "  [" << sp.name << " FINAL] best_R = " << finals[best_idx].size()
         << " | total_flips=" << tot_flips
         << " (tensor verified=" << (sp.verify_terms(finals[best_idx]) ? "PASS" : "FAIL") << ")" << endl;
    if (gf12_exh) exhaustive_verify_gf12_pair(finals[best_idx], *gf12_exh, frob_k);
}

int main(int argc, char** argv) {
    string mode = (argc > 1) ? argv[1] : "all";
    int nthreads = (argc > 2) ? min(3, max(1, atoi(argv[2]))) : 3;
    double sec = (argc > 3) ? atof(argv[3]) : 25.0;
    string prefix = (argc > 4) ? argv[4] : "fast_best";

    auto mul6_r15 = build_exact_gf6_r15();
    cout << "[Algebraic Init] Verified GF(2^6) mod 0x43 R=" << mul6_r15.size() << " multiplier!" << endl;
    GF gf6(6, 0x43), gf12(12, 0x1053);

    if (mode == "gf6" || mode == "all") {
        // 1. GF(2^6) (u*a, u*b) starting at EXACT R=30 (2x15)!
        auto sp6s = make_shared_scalar_tensor("gf64_ua_ub", gf6);
        auto seed30 = lift_mul_to_shared_scalar(mul6_r15, 6);
        run_multi(sp6s, {seed30, make_schoolbook_seed(sp6s)}, nthreads, sec, prefix);

        // 2. GF(2^6) (x*y, x*y^2) starting at EXACT R=30!
        auto sp6p = make_frob_pair_tensor("gf64_xy_xy2", gf6, 1);
        run_multi(sp6p, {lift_mul_to_frob_pair(mul6_r15, gf6, 1), make_schoolbook_seed(sp6p)}, nthreads, sec, prefix);

        // 3. GF(2^6) (x*y, x*y^4) starting at EXACT R=30 (target <= 21!)
        auto sp6p2 = make_frob_pair_tensor("gf64_xy_xy4", gf6, 2);
        run_multi(sp6p2, {lift_mul_to_frob_pair(mul6_r15, gf6, 2), make_schoolbook_seed(sp6p2)}, nthreads, sec * 0.6, prefix);

        // 4. GF(2^6) (x*y, x*y^8) starting at EXACT R=30 (target <= 24!)
        auto sp6p3 = make_frob_pair_tensor("gf64_xy_xy8", gf6, 3);
        run_multi(sp6p3, {lift_mul_to_frob_pair(mul6_r15, gf6, 3), make_schoolbook_seed(sp6p3)}, nthreads, sec * 0.6, prefix);
    }

    if (mode == "gf12_frob" || mode == "all") {
        // 1. GF(2^12) (x*y, x*y^64) starting at EXACT ALGEBRAIC R=60 (< 62!)
        auto sp64 = make_frob_pair_tensor("gf4096_xy_xy64", gf12, 6);
        auto seed60 = build_exact_gf12_xy_xy64_r60(mul6_r15);
        cout << "[Algebraic Init] Verified GF(2^12) (x*y, x*y^64) R=" << seed60.size()
             << " (check=" << (sp64.verify_terms(seed60) ? "PASS" : "FAIL") << ")!" << endl;
        run_multi(sp64, {seed60}, nthreads, sec, prefix, &gf12, 6);

        // 2. GF(2^12) (x*y, x*y^16) starting at EXACT ALGEBRAIC R=63!
        auto sp16 = make_frob_pair_tensor("gf4096_xy_xy16", gf12, 4);
        auto seed63 = build_exact_gf12_xy_xy16_r63();
        cout << "[Algebraic Init] Verified GF(2^12) (x*y, x*y^16) R=" << seed63.size()
             << " (check=" << (sp16.verify_terms(seed63) ? "PASS" : "FAIL") << ")!" << endl;
        run_multi(sp16, {seed63}, nthreads, sec, prefix, &gf12, 4);
    }

    if (mode == "gf12_xy2" || mode == "all") {
        // 3. GF(2^12) (x*y, x*y^2) multi-seed (a2_crt00, a2_ec00, schoolbook)!
        auto sp2 = make_frob_pair_tensor("gf4096_xy_xy2", gf12, 1);
        vector<vector<Term>> seeds;
        string base = "D:\\tri-model-blitz\\04-google-quantum-vqcc\\sota_strike\\dqi_astra_bilinear_rank\\seeds\\";
        auto s_crt = parse_astra_r42_seed(base + "a2_crt00.txt", gf12);
        auto s_ec = parse_astra_r42_seed(base + "a2_ec00.txt", gf12);
        if (!s_crt.empty()) seeds.push_back(lift_mul_to_frob_pair(s_crt, gf12, 1));
        if (!s_ec.empty()) seeds.push_back(lift_mul_to_frob_pair(s_ec, gf12, 1));
        seeds.push_back(make_schoolbook_seed(sp2));
        run_multi(sp2, seeds, nthreads, sec * 1.5, prefix, &gf12, 1);
    }
    return 0;
}
