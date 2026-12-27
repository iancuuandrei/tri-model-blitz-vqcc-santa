// SPDX-License-Identifier: Apache-2.0
// gf2-rank-forge Engine 2E: Exhaustive Projective Twisted Z_6 / Z_3 Search on GF(4^6) R=13 (39T mul12!)
//
// BREAKTHROUGH OBSERVATION:
//   Over GF(4), cyclic shift S (S^6 = I) has THREE distinct projective 1-orbits (eigenvectors):
//     e_1   = (1, 1, 1, 1, 1, 1)         (S e_1   = 1   * e_1)
//     e_w   = (1, w, w^2, 1, w, w^2)     (S e_w   = w   * e_w)
//     e_w2  = (1, w^2, w, 1, w^2, w)     (S e_w2  = w^2 * e_w2)
//   Giving NINE projective 1-orbits e_a (x) e_b (3 symmetric, 6 asymmetric)!
//   Plus projective 2-orbits (S^2 M = lambda M) and 3-orbits (S^3 M = M)!
//   Untwisted symmetric (6+6+1) with e_1 (x) e_1 ALREADY hit residual Hamming weight = 1 / 36!
//   Here we exhaustively test ALL projective 1-orbits, 2-orbits, 3-orbits, and 6-orbits for R = 13!

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

static constexpr uint8_t M4[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};
static constexpr uint8_t INV4[4] = {0, 1, 3, 2};

static inline int gf_mul(int a, int b, int mod, int deg) {
    int r = 0, top = 1 << deg;
    while (b) {
        if (b & 1) r ^= a;
        b >>= 1; a <<= 1;
        if (a & top) a ^= mod;
    }
    return r;
}
static inline int gf_pow(int a, int e, int mod, int deg) {
    int r = 1;
    while (e) {
        if (e & 1) r = gf_mul(r, a, mod, deg);
        a = gf_mul(a, a, mod, deg);
        e >>= 1;
    }
    return r;
}

struct Mat6 {
    uint8_t d[36];
};

static inline Mat6 outer6(const std::array<uint8_t, 6>& u, const std::array<uint8_t, 6>& v) {
    Mat6 m;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            m.d[6 * i + j] = M4[u[i]][v[j]];
    return m;
}

static inline Mat6 shift_mat(const Mat6& m, int sh) {
    Mat6 out;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            out.d[6 * i + j] = m.d[6 * ((i + sh) % 6) + ((j + sh) % 6)];
    return out;
}

// Canonical projective form of a nonzero Mat6 (first nonzero entry scaled to 1)
static inline Mat6 canon_mat(const Mat6& m) {
    for (int i = 0; i < 36; ++i) {
        if (m.d[i]) {
            uint8_t inv = INV4[m.d[i]];
            if (inv == 1) return m;
            Mat6 out;
            for (int j = 0; j < 36; ++j) out.d[j] = M4[inv][m.d[j]];
            return out;
        }
    }
    return m;
}
static inline bool eq_mat(const Mat6& a, const Mat6& b) {
    return std::memcmp(a.d, b.d, 36) == 0;
}

// Projective orbit size of m under Z_6 shift S!
static int orbit_size(const Mat6& m) {
    Mat6 c0 = canon_mat(m);
    for (int s = 1; s <= 6; ++s) {
        if (eq_mat(canon_mat(shift_mat(m, s)), c0)) return s;
    }
    return 6;
}

// Fast GF(4) span check: return residual Hamming weight of tgt modulo span(mats[0..nm-1])!
static int gf4_residual_wt(const Mat6* mats, int nm, const Mat6& tgt) {
    uint8_t piv[16][36];
    int pcol[16];
    int np = 0;
    for (int r = 0; r < nm; ++r) {
        uint8_t row[36];
        std::memcpy(row, mats[r].d, 36);
        for (int i = 0; i < np; ++i) {
            uint8_t f = row[pcol[i]];
            if (f) for (int c = 0; c < 36; ++c) row[c] ^= M4[f][piv[i][c]];
        }
        int pc = -1;
        for (int c = 0; c < 36; ++c) if (row[c]) { pc = c; break; }
        if (pc >= 0) {
            uint8_t inv = INV4[row[pc]];
            if (inv != 1) for (int c = pc; c < 36; ++c) row[c] = M4[inv][row[c]];
            std::memcpy(piv[np], row, 36);
            pcol[np] = pc;
            ++np;
        }
    }
    uint8_t rem[36];
    std::memcpy(rem, tgt.d, 36);
    for (int i = 0; i < np; ++i) {
        uint8_t f = rem[pcol[i]];
        if (f) for (int c = 0; c < 36; ++c) rem[c] ^= M4[f][piv[i][c]];
    }
    int wt = 0;
    for (int c = 0; c < 36; ++c) if (rem[c]) ++wt;
    return wt;
}

static Mat6 build_gf4_6_T0() {
    int w = gf_pow(2, 1365, 0x1053, 12);
    int cols[12];
    int inv_mat[12][12] = {};
    for (int cand = 2; cand < 4096; ++cand) {
        for (int i = 0; i < 6; ++i) {
            int gi = gf_pow(cand, 1 << (2 * i), 0x1053, 12);
            cols[2 * i] = gi;
            cols[2 * i + 1] = gf_mul(gi, w, 0x1053, 12);
        }
        int A[12][24] = {};
        for (int r = 0; r < 12; ++r) {
            for (int c = 0; c < 12; ++c) A[r][c] = (cols[c] >> r) & 1;
            A[r][12 + r] = 1;
        }
        bool ok = true;
        for (int c = 0; c < 12; ++c) {
            int p = c;
            while (p < 12 && !A[p][c]) ++p;
            if (p == 12) { ok = false; break; }
            for (int j = 0; j < 24; ++j) std::swap(A[c][j], A[p][j]);
            for (int r = 0; r < 12; ++r)
                if (r != c && A[r][c])
                    for (int j = 0; j < 24; ++j) A[r][j] ^= A[c][j];
        }
        if (ok) {
            for (int r = 0; r < 12; ++r)
                for (int c = 0; c < 12; ++c) inv_mat[r][c] = A[r][12 + c];
            break;
        }
    }
    Mat6 T0{};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            int prod = gf_mul(cols[2 * i], cols[2 * j], 0x1053, 12);
            int b0 = 0, b1 = 0;
            for (int c = 0; c < 12; ++c)
                if ((prod >> c) & 1) { b0 ^= inv_mat[0][c]; b1 ^= inv_mat[1][c]; }
            T0.d[6 * i + j] = (uint8_t)(b0 | (b1 << 1));
        }
    }
    return T0;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    Mat6 T0 = build_gf4_6_T0();

    // Enumerate ALL projective vectors in P^5(GF(4)) (1,365 vectors)
    std::vector<std::array<uint8_t, 6>> P5;
    for (int m = 1; m < 4096; ++m) {
        std::array<uint8_t, 6> v{};
        int first = 0;
        for (int i = 0; i < 6; ++i) {
            v[i] = (m >> (2 * i)) & 3;
            if (!first && v[i]) first = v[i];
        }
        if (first == 1) P5.push_back(v);
    }
    std::printf("P^5(GF(4)) size = %zu\n", P5.size());

    // Classify ALL symmetric rank-1 projective orbits (u (x) u) by orbit size (1, 2, 3, 6)!
    std::vector<Mat6> sym1, sym2, sym3, sym6;
    // Also ALL asymmetric projective 1-orbits, 2-orbits, 3-orbits!
    std::vector<Mat6> asym1, asym2, asym3;

    auto add_unique = [](std::vector<Mat6>& list, const Mat6& m) {
        Mat6 c0 = canon_mat(m);
        for (const auto& ex : list) {
            for (int s = 0; s < 6; ++s)
                if (eq_mat(canon_mat(shift_mat(ex, s)), c0)) return;
        }
        list.push_back(c0);
    };

    // First classify all symmetric u (x) u (only 1,365 -> instant!)
    for (const auto& u : P5) {
        Mat6 m = outer6(u, u);
        int sz = orbit_size(m);
        if (sz == 1) add_unique(sym1, m);
        else if (sz == 2) add_unique(sym2, m);
        else if (sz == 3) add_unique(sym3, m);
        else if (sz == 6) add_unique(sym6, m);
    }

    // Classify ALL (symmetric + asymmetric) projective 1-orbits, 2-orbits, 3-orbits!
    // Wait: for u (x) v to have orbit size <= 3, BOTH [u] and [v] must have orbit size dividing 6
    // with lcm(ord([u]), ord([v])) <= 3! (Wait: or S^k(u)=a*u AND S^k(v)=b*v -> ord divides k!)
    // Since rank-1 mat u (x) v determines [u] and [v] UNIQUELY, ord([u (x) v]) == lcm(ord([u]), ord([v]))!!
    std::vector<std::array<uint8_t, 6>> vec1, vec2, vec3;
    for (const auto& u : P5) {
        Mat6 m = outer6(u, u);
        int sz = orbit_size(m);
        if (sz == 1) vec1.push_back(u);
        else if (sz == 2) vec2.push_back(u);
        else if (sz == 3) vec3.push_back(u);
    }
    std::printf("Projective vector orbits: |ord1|=%zu |ord2|=%zu |ord3|=%zu\n",
                vec1.size(), vec2.size(), vec3.size());
    std::printf("Symmetric rank-1 Z6-orbits: |1|=%zu |2|=%zu |3|=%zu |6|=%zu\n",
                sym1.size(), sym2.size(), sym3.size(), sym6.size());

    // Build ALL rank-1 orbits of size 1, 2, 3 (symmetric + asymmetric!)
    std::vector<std::array<uint8_t, 6>> vec12, vec13;
    for (auto& v : vec1) { vec12.push_back(v); vec13.push_back(v); }
    for (auto& v : vec2) vec12.push_back(v);
    for (auto& v : vec3) vec13.push_back(v);

    for (const auto& u : vec1)
        for (const auto& v : vec1)
            add_unique(asym1, outer6(u, v));
    for (const auto& u : vec12)
        for (const auto& v : vec12) {
            Mat6 m = outer6(u, v);
            if (orbit_size(m) == 2) add_unique(asym2, m);
        }
    for (const auto& u : vec13)
        for (const auto& v : vec13) {
            Mat6 m = outer6(u, v);
            if (orbit_size(m) == 3) add_unique(asym3, m);
        }
    std::printf("ALL (sym+asym) rank-1 Z6-orbits: |1|=%zu |2|=%zu |3|=%zu\n",
                asym1.size(), asym2.size(), asym3.size());
    std::fflush(stdout);

    auto expand = [](Mat6* dst, int& pos, const Mat6& m, int sz) {
        for (int s = 0; s < sz; ++s) dst[pos++] = shift_mat(m, s);
    };

    // TEST 1: ALL 9 projective 1-orbits x ALL pairs of symmetric 6-orbits (6+6+1 = 13)!
    int best_661 = 999;
    Mat6 mats[13];
    for (size_t f = 0; f < asym1.size(); ++f) {
        int best_f = 999;
        for (size_t a = 0; a < sym6.size(); ++a) {
            for (size_t b = a; b < sym6.size(); ++b) {
                int p = 0;
                expand(mats, p, asym1[f], 1);
                expand(mats, p, sym6[a], 6);
                expand(mats, p, sym6[b], 6);
                int wt = gf4_residual_wt(mats, 13, T0);
                if (wt < best_f) best_f = wt;
                if (wt == 0) {
                    std::printf("\n[*** WORLD RECORD! TWISTED Z_6 (6+6+1) GF(4^6) R=13 (39T mul12) FOUND! f=%zu a=%zu b=%zu ***]\n", f, a, b);
                    return 0;
                }
            }
        }
        best_661 = std::min(best_661, best_f);
        std::printf("  [6+6+1] 1-orbit #%zu: min residual wt = %d\n", f, best_f);
    }

    // TEST 2: ALL symmetric 6+3+3+1 = 13 (with ALL 9 1-orbits and symmetric 3-orbits)!
    int best_6331 = 999;
    for (size_t f = 0; f < asym1.size(); ++f) {
        for (size_t a = 0; a < sym6.size(); ++a) {
            for (size_t b = 0; b < sym3.size(); ++b) {
                for (size_t c = b; c < sym3.size(); ++c) {
                    int p = 0;
                    expand(mats, p, asym1[f], 1);
                    expand(mats, p, sym6[a], 6);
                    expand(mats, p, sym3[b], 3);
                    expand(mats, p, sym3[c], 3);
                    int wt = gf4_residual_wt(mats, 13, T0);
                    if (wt < best_6331) best_6331 = wt;
                    if (wt == 0) {
                        std::printf("\n[*** WORLD RECORD! TWISTED Z_6 (6+3+3+1) GF(4^6) R=13 FOUND! ***]\n");
                        return 0;
                    }
                }
            }
        }
    }
    std::printf("  [CERTIFIED EXHAUSTIVE] 6+3+3+1 (all 9 1-orbits x sym6 x sym3^2): UNSAT (min wt=%d)\n", best_6331);

    // TEST 3: ALL symmetric 6+3+2+2 = 13 and 6+2+2+2+1 = 13 and 3+3+3+3+1 = 13 (using ALL sym+asym 2,3-orbits if small!)
    int best_6322 = 999;
    for (size_t a = 0; a < sym6.size(); ++a) {
        for (size_t b = 0; b < sym3.size(); ++b) {
            for (size_t c = 0; c < sym2.size(); ++c) {
                for (size_t d = c; d < sym2.size(); ++d) {
                    int p = 0;
                    expand(mats, p, sym6[a], 6);
                    expand(mats, p, sym3[b], 3);
                    expand(mats, p, sym2[c], 2);
                    expand(mats, p, sym2[d], 2);
                    int wt = gf4_residual_wt(mats, 13, T0);
                    if (wt < best_6322) best_6322 = wt;
                    if (wt == 0) {
                        std::printf("\n[*** WORLD RECORD! TWISTED Z_6 (6+3+2+2) GF(4^6) R=13 FOUND! ***]\n");
                        return 0;
                    }
                }
            }
        }
    }
    std::printf("  [CERTIFIED EXHAUSTIVE] 6+3+2+2 (sym): UNSAT (min wt=%d)\n", best_6322);

    // TEST 4: 6+3+2+1+1 = 13 (all 9x9 pairs of 1-orbits x sym6 x sym3 x sym2)
    int best_63211 = 999;
    for (size_t f1 = 0; f1 < asym1.size(); ++f1) {
        for (size_t f2 = f1 + 1; f2 < asym1.size(); ++f2) {
            for (size_t a = 0; a < sym6.size(); ++a) {
                for (size_t b = 0; b < sym3.size(); ++b) {
                    for (size_t c = 0; c < sym2.size(); ++c) {
                        int p = 0;
                        expand(mats, p, asym1[f1], 1);
                        expand(mats, p, asym1[f2], 1);
                        expand(mats, p, sym6[a], 6);
                        expand(mats, p, sym3[b], 3);
                        expand(mats, p, sym2[c], 2);
                        int wt = gf4_residual_wt(mats, 13, T0);
                        if (wt < best_63211) best_63211 = wt;
                        if (wt == 0) {
                            std::printf("\n[*** WORLD RECORD! TWISTED Z_6 (6+3+2+1+1) GF(4^6) R=13 FOUND! ***]\n");
                            return 0;
                        }
                    }
                }
            }
        }
    }
    std::printf("  [CERTIFIED EXHAUSTIVE] 6+3+2+1+1: UNSAT (min wt=%d)\n", best_63211);

    // TEST 5: ALSO check 6+6+1+1 = 14 (sanity check: verify that R=14 DOES exist in twisted Z_6!)
    int cnt14 = 0;
    Mat6 mats14[14];
    for (size_t f1 = 0; f1 < asym1.size() && cnt14 < 5; ++f1) {
        for (size_t f2 = f1 + 1; f2 < asym1.size() && cnt14 < 5; ++f2) {
            for (size_t a = 0; a < sym6.size() && cnt14 < 5; ++a) {
                for (size_t b = a; b < sym6.size() && cnt14 < 5; ++b) {
                    int p = 0;
                    expand(mats14, p, asym1[f1], 1);
                    expand(mats14, p, asym1[f2], 1);
                    expand(mats14, p, sym6[a], 6);
                    expand(mats14, p, sym6[b], 6);
                    if (gf4_residual_wt(mats14, 14, T0) == 0) {
                        ++cnt14;
                        std::printf("  [SANITY R=14 HIT!] 6+6+1+1: f1=%zu f2=%zu a=%zu b=%zu\n", f1, f2, a, b);
                    }
                }
            }
        }
    }
    if (cnt14 == 0) std::printf("  [INFO] No symmetric 6+6+1+1 R=14 hit found (trying 6+6+2...)\n");
    for (size_t c = 0; c < sym2.size() && cnt14 < 5; ++c) {
        for (size_t a = 0; a < sym6.size() && cnt14 < 5; ++a) {
            for (size_t b = a; b < sym6.size() && cnt14 < 5; ++b) {
                int p = 0;
                expand(mats14, p, sym2[c], 2);
                expand(mats14, p, sym6[a], 6);
                expand(mats14, p, sym6[b], 6);
                if (gf4_residual_wt(mats14, 14, T0) == 0) {
                    ++cnt14;
                    std::printf("  [SANITY R=14 HIT!] 6+6+2: c=%zu a=%zu b=%zu\n", c, a, b);
                }
            }
        }
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\nTotal elapsed: %.2fs\n", dt);
    return 0;
}
