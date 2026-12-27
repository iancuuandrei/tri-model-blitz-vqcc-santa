// High-speed C++20 Burst-Annealed Asymmetric Rank-2 Polarized Search Engine v2
// Fixes v1's immediate-undo bug: performs bursts of K = 4..16 non-trivial rank-2/rank-1
// moves (splitting, cross-recombining, weight-space flips, subspace pivots) BEFORE
// greedy rank-2 reduction, searching for R_pol(GF(2^12)) <= 24 (targeting 22..24)!
// Also tests Wronskian (xy, xy^2) polarized cross-rank < 50 (targeting 38..48)!
//
// Compile: g++ -O3 -march=native -std=c++20 cpp_rank2_polar_v2.cpp -o cpp_rank2_polar_v2.exe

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

struct Mat12 {
    u16 r[12];
    bool operator==(const Mat12& o) const { return memcmp(r, o.r, sizeof(r)) == 0; }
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

static inline int mat_rank_le2(const Mat12& m, u16* u1 = nullptr, u16* v1 = nullptr, u16* u2 = nullptr, u16* v2 = nullptr) {
    u16 r1 = 0, r2 = 0, c1 = 0, c2 = 0;
    for (int i = 0; i < 12; i++) {
        u16 v = m.r[i];
        if (!v) continue;
        if (!r1) { r1 = v; c1 |= (1u << i); }
        else if (v == r1) { c1 |= (1u << i); }
        else if (!r2) { r2 = v; c2 |= (1u << i); }
        else if (v == r2) { c2 |= (1u << i); }
        else if (v == (r1 ^ r2)) { c1 |= (1u << i); c2 |= (1u << i); }
        else return 3;
    }
    if (!r1) return 0;
    if (!r2) { if (u1) { *u1 = c1; *v1 = r1; *u2 = 0; *v2 = 0; } return 1; }
    if (u1) { *u1 = c1; *v1 = r1; *u2 = c2; *v2 = r2; }
    return 2;
}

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
    for (int i = 0; i < 4; i++) if ((b >> i) & 1) r ^= a << i;
    for (int i = 6; i >= 4; i--) if ((r >> i) & 1) r ^= 0x13 << (i - 4);
    return r;
}

static u16 fmul4(u16 a, u16 b) {
    u16 r = 0;
    if (b & 1) r ^= a;
    if (b & 2) r ^= (a << 1);
    if (r & 4) r ^= 7;
    return r;
}

struct Term {
    Mat12 m;
    u32 w;
    u16 u1, v1, u2, v2;
    int rk;
    void refresh() { rk = mat_rank_le2(m, &u1, &v1, &u2, &v2); }
};

static std::vector<u16> solve_gf2(const std::vector<u32>& rows, const std::vector<u16>& rhs, int ncols) {
    std::vector<u32> piv_l(ncols, 0);
    std::vector<u16> piv_r(ncols, 0);
    for (size_t idx = 0; idx < rows.size(); idx++) {
        u32 l = rows[idx]; u16 r = rhs[idx];
        while (l) {
            int b = 31 - std::countl_zero(l);
            if (piv_l[b]) { l ^= piv_l[b]; r ^= piv_r[b]; }
            else { piv_l[b] = l; piv_r[b] = r; break; }
        }
    }
    std::vector<u16> sol(ncols, 0);
    for (int b = 0; b < ncols; b++) {
        u32 l = piv_l[b]; u16 r = piv_r[b];
        for (int j = 0; j < b; j++) if ((l >> j) & 1) r ^= sol[j];
        sol[b] = r;
    }
    return sol;
}

static std::array<u16, 12> invert_gf2_cols12(const std::array<u16, 12>& cols) {
    u32 rows[12];
    for (int i = 0; i < 12; i++) {
        u32 row = 0;
        for (int j = 0; j < 12; j++) if ((cols[j] >> i) & 1) row |= (1u << j);
        rows[i] = row | (1u << (12 + i));
    }
    for (int i = 0; i < 12; i++) {
        int piv = -1;
        for (int r = i; r < 12; r++) if ((rows[r] >> i) & 1) { piv = r; break; }
        std::swap(rows[i], rows[piv]);
        for (int r = 0; r < 12; r++) if (r != i && ((rows[r] >> i) & 1)) rows[r] ^= rows[i];
    }
    std::array<u16, 12> out{};
    for (int i = 0; i < 12; i++) out[i] = rows[i] >> 12;
    return out;
}

static std::array<Mat12, 12> build_mul12_slices() {
    std::array<Mat12, 12> slices{};
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++) {
            u16 p = fmul12(1u << i, 1u << j);
            for (int o = 0; o < 12; o++) if ((p >> o) & 1) slices[o].r[i] |= (1u << j);
        }
    return slices;
}

static std::array<Mat12, 24> build_wr12_slices() {
    std::array<Mat12, 24> slices{};
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++) {
            u16 x = 1u << i, y = 1u << j;
            u16 p1 = fmul12(x, y);
            u16 p2 = fmul12(x, fmul12(y, y));
            for (int o = 0; o < 12; o++) {
                if ((p1 >> o) & 1) slices[o].r[i] |= (1u << j);
                if ((p2 >> o) & 1) slices[12 + o].r[i] |= (1u << j);
            }
        }
    return slices;
}

template <int K>
static bool verify_slices(const std::vector<Term>& terms, const std::array<Mat12, K>& target) {
    std::array<Mat12, K> acc{};
    for (const auto& t : terms) {
        if (mat_rank_le2(t.m) > 2) return false;
        for (int o = 0; o < K; o++)
            if ((t.w >> o) & 1)
                for (int i = 0; i < 12; i++) acc[o].r[i] ^= t.m.r[i];
    }
    for (int o = 0; o < K; o++) if (!(acc[o] == target[o])) return false;
    return true;
}

static std::vector<Term> build_seed_mixed_25() {
    u16 w4 = 0;
    for (u16 x = 2; x < 4096; x++) if ((fmul12(x, x) ^ x ^ 1) == 0) { w4 = x; break; }
    std::array<u16, 12> bcols{};
    u16 tp = 1;
    for (int i = 0; i < 6; i++) { bcols[2*i] = tp; bcols[2*i+1] = fmul12(w4, tp); tp = fmul12(tp, 2); }
    auto to_poly = invert_gf2_cols12(bcols);
    const u16 emb4[4] = {0, 1, 6, 7};
    auto pow4 = [](u16 a, int e) { u16 r = 1; while (e--) r = fmul4(r, a); return r; };
    auto pow16 = [](u16 a, int e) { u16 r = 1; while (e--) r = fmul16(r, a); return r; };
    u16 ev4[5][2]{};
    for (int p = 0; p < 5; p++)
        for (int bit = 0; bit < 12; bit++) {
            u16 coord = 0;
            for (int k = 0; k < 12; k++) if (std::popcount((unsigned)(to_poly[k] & (1u << bit))) & 1) coord |= (1u << k);
            u16 val = (p == 4) ? ((coord >> 10) & 3) : 0;
            if (p < 4) for (int j = 0; j < 6; j++) val ^= fmul4((coord >> (2 * j)) & 3, pow4(p, j));
            if (val & 1) ev4[p][0] |= (1u << bit);
            if (val & 2) ev4[p][1] |= (1u << bit);
        }
    const u16 roots16[3] = {2, 4, 8};
    u16 ev16[3][4]{};
    for (int idx = 0; idx < 3; idx++)
        for (int bit = 0; bit < 12; bit++) {
            u16 coord = 0;
            for (int k = 0; k < 12; k++) if (std::popcount((unsigned)(to_poly[k] & (1u << bit))) & 1) coord |= (1u << k);
            u16 val = 0;
            for (int j = 0; j < 6; j++) val ^= fmul16(emb4[(coord >> (2 * j)) & 3], pow16(roots16[idx], j));
            for (int k = 0; k < 4; k++) if ((val >> k) & 1) ev16[idx][k] |= (1u << bit);
        }
    std::vector<u32> rows; std::vector<u16> rhs;
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++) {
            u32 rv = 0;
            for (int p = 0; p < 5; p++) {
                u16 ap = ((ev4[p][0]>>i)&1)|(((ev4[p][1]>>i)&1)<<1), bp = ((ev4[p][0]>>j)&1)|(((ev4[p][1]>>j)&1)<<1);
                u16 ab = fmul4(ap, bp);
                if (ab & 1) rv |= (1u << (2*p));
                if (ab & 2) rv |= (1u << (2*p+1));
            }
            for (int idx = 0; idx < 3; idx++) {
                u16 ap = 0, bp = 0;
                for (int k = 0; k < 4; k++) {
                    if ((ev16[idx][k]>>i)&1) ap |= (1u<<k);
                    if ((ev16[idx][k]>>j)&1) bp |= (1u<<k);
                }
                u16 ab = fmul16(ap, bp);
                for (int k = 0; k < 4; k++) if ((ab >> k) & 1) rv |= (1u << (10 + 4*idx + k));
            }
            rows.push_back(rv); rhs.push_back(fmul12(1u<<i, 1u<<j));
        }
    auto W = solve_gf2(rows, rhs, 22);
    std::vector<Term> terms;
    for (int p = 0; p < 5; p++) {
        u16 f0 = ev4[p][0], f1 = ev4[p][1];
        Term t0{mat_xor(outer12(f0, f0), outer12(f1, f1)), W[2*p]}; t0.refresh(); terms.push_back(t0);
        Term t1{mat_xor(outer12(f0, f1), outer12(f1, f0 ^ f1)), W[2*p+1]}; t1.refresh(); terms.push_back(t1);
    }
    const u16 cross5[5][5] = {{15,11,11,15,13},{3,3,9,10,3},{1,13,12,12,11},{5,5,2,7,2},{8,6,14,14,7}};
    for (int idx = 0; idx < 3; idx++) {
        auto lift_f = [&](u16 m4) { u16 o=0; for (int k=0;k<4;k++) if ((m4>>k)&1) o^=ev16[idx][k]; return o; };
        auto lift_w = [&](u16 w4) { u16 o=0; for (int k=0;k<4;k++) if ((w4>>k)&1) o^=W[10+4*idx+k]; return o; };
        for (int s = 0; s < 5; s++) {
            Term t{mat_xor(outer12(lift_f(cross5[s][0]), lift_f(cross5[s][3])),
                           outer12(lift_f(cross5[s][2]), lift_f(cross5[s][1]))), lift_w(cross5[s][4])};
            t.refresh(); terms.push_back(t);
        }
    }
    return terms;
}

// Build Polarized Wronskian (xy, xy^2) seed of rank 50 (25 for xy + 25 for xy^2)!
static std::vector<Term> build_seed_wr_50() {
    auto s1 = build_seed_mixed_25();
    std::vector<Term> out = s1;
    // Build squaring linear map on y: (y -> y^2) => columns of M transform by S!
    u16 sq_img[12];
    for (int j = 0; j < 12; j++) sq_img[j] = fmul12(1u << j, 1u << j);
    auto pull_sq = [&](u16 mask) {
        u16 res = 0;
        for (int j = 0; j < 12; j++) if (std::popcount((unsigned)(mask & sq_img[j])) & 1) res |= (1u << j);
        return res;
    };
    for (const auto& t : s1) {
        Term t2;
        t2.m = mat_xor(outer12(t.u1, pull_sq(t.v1)), outer12(t.u2, pull_sq(t.v2)));
        t2.w = t.w << 12;
        t2.refresh();
        out.push_back(t2);
    }
    return out;
}

static inline int span_vecs(u16 a, u16 b, u16 out[3]) {
    if (!a && !b) return 0;
    if (!b || a == b) { out[0] = a; return 1; }
    if (!a) { out[0] = b; return 1; }
    out[0] = a; out[1] = b; out[2] = a ^ b;
    return 3;
}

// Randomized greedy reduction: removes zeros, merges identical matrices, merges same-weight rank<=2 pairs,
// checks rank-1 absorption into pairs, AND checks random weight-flip merges!
static bool greedy_reduce_once(std::vector<Term>& ts, std::mt19937_64& rng) {
    for (size_t i = 0; i < ts.size();) {
        if (ts[i].w == 0 || ts[i].rk == 0) { ts.erase(ts.begin() + i); return true; }
        else i++;
    }
    int n = (int)ts.size();
    // 1. Identical matrices
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (ts[i].m == ts[j].m) {
                ts[i].w ^= ts[j].w;
                ts.erase(ts.begin() + j);
                return true;
            }
    // 2. Identical weights with rk(m_i ^ m_j) <= 2 (in random order so we don't always undo same move!)
    std::vector<std::pair<int,int>> pairs;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (ts[i].w == ts[j].w && mat_rank_le2(mat_xor(ts[i].m, ts[j].m)) <= 2)
                pairs.push_back({i, j});
    if (!pairs.empty()) {
        auto [i, j] = pairs[rng() % pairs.size()];
        ts[i].m = mat_xor(ts[i].m, ts[j].m); ts[i].refresh();
        ts.erase(ts.begin() + j);
        return true;
    }
    // 3. Linear dependence among 3 matrices: m_i ^ m_j == m_k -> absorb m_k into i, j!
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            Mat12 s = mat_xor(ts[i].m, ts[j].m);
            for (int k = 0; k < n; k++) {
                if (k == i || k == j) continue;
                if (ts[k].m == s) {
                    ts[i].w ^= ts[k].w;
                    ts[j].w ^= ts[k].w;
                    ts.erase(ts.begin() + k);
                    return true;
                }
            }
        }
    // 4. Rank-1 term k absorbed into pair (i, j) with w_i ^ w_j == w_k!
    for (int k = 0; k < n; k++) {
        if (ts[k].rk != 1) continue;
        std::vector<std::pair<int,int>> abs_pairs;
        for (int i = 0; i < n; i++) {
            if (i == k) continue;
            if (mat_rank_le2(mat_xor(ts[i].m, ts[k].m)) > 2) continue;
            u32 need = ts[i].w ^ ts[k].w;
            for (int j = i + 1; j < n; j++) {
                if (j == k || ts[j].w != need) continue;
                if (mat_rank_le2(mat_xor(ts[j].m, ts[k].m)) <= 2)
                    abs_pairs.push_back({i, j});
            }
        }
        if (!abs_pairs.empty()) {
            auto [i, j] = abs_pairs[rng() % abs_pairs.size()];
            ts[i].m = mat_xor(ts[i].m, ts[k].m); ts[i].refresh();
            ts[j].m = mat_xor(ts[j].m, ts[k].m); ts[j].refresh();
            ts.erase(ts.begin() + k);
            return true;
        }
    }
    return false;
}

template <int K>
static void run_burst_search(const char* name, std::vector<Term> seed, const std::array<Mat12, K>& target,
                             int n_restarts, int n_bursts, int burst_len, int max_cap) {
    int best_r = (int)seed.size();
    std::vector<Term> best_ts = seed;
    printf("\n=== BURST-ANNEALED RANK-2 POLARIZED SEARCH: %s (start=%d, cap=%d) ===\n", name, best_r, max_cap);
    fflush(stdout);

    for (int rst = 0; rst < n_restarts; rst++) {
        std::vector<Term> cur = best_ts;
        std::mt19937_64 rng(99112233ULL + rst * 1000003ULL);
        int local_best = (int)cur.size();
        u64 total_moves = 0, total_red = 0;

        for (int b = 0; b < n_bursts; b++) {
            // Save snapshot if cur got too big
            if ((int)cur.size() > best_r + 5) cur = best_ts;

            // Perform a burst of `burst_len` moves WITHOUT calling greedy_reduce!
            int bl = 2 + (rng() % burst_len);
            for (int step = 0; step < bl; step++) {
                int n = (int)cur.size();
                u64 roll = rng() % 100;
                if (roll < 35 && n < max_cap) {
                    // Plus-bridge move: pick random i, j, bridge X = c*r^T with c in col(i), r in row(j)
                    int i = rng() % n, j = rng() % n;
                    if (i == j) continue;
                    u16 ci[3], rj[3];
                    int nci = span_vecs(cur[i].u1, cur[i].u2, ci);
                    int nrj = span_vecs(cur[j].v1, cur[j].v2, rj);
                    if (nci && nrj) {
                        Mat12 X = outer12(ci[rng() % nci], rj[rng() % nrj]);
                        cur[i].m = mat_xor(cur[i].m, X); cur[i].refresh();
                        cur[j].m = mat_xor(cur[j].m, X); cur[j].refresh();
                        Term nt{X, cur[i].w ^ cur[j].w}; nt.refresh();
                        cur.push_back(nt);
                        total_moves++;
                    }
                } else if (roll < 60 && n < max_cap) {
                    // Split a rank-2 term into two rank-1 terms
                    int i = rng() % n;
                    if (cur[i].rk == 2) {
                        u16 u1 = cur[i].u1, v1 = cur[i].v1, u2 = cur[i].u2, v2 = cur[i].v2;
                        int mode = rng() % 6;
                        u16 a=u1, b=v1, c=u2, d=v2;
                        if (mode==1){b=v1^v2;c=u1^u2;} else if(mode==2){a=u1^u2;d=v1^v2;}
                        else if(mode==3){a=u2;b=v1^v2;c=u1^u2;d=v1;} else if(mode==4){a=u1^u2;b=v2;c=u1;d=v1^v2;}
                        else if(mode==5){a=u2;b=v2;c=u1;d=v1;}
                        cur[i].m = outer12(a, b); cur[i].refresh();
                        Term nt{outer12(c, d), cur[i].w}; nt.refresh();
                        cur.push_back(nt);
                        total_moves++;
                    }
                } else {
                    // Weight-flip or rank-2 sum flip!
                    // Try finding a pair (i, j) with rk(m_i ^ m_j) <= 2 (especially pairs with rank 1!)
                    for (int t = 0; t < 30; t++) {
                        int i = rng() % n, j = rng() % n;
                        if (i == j) continue;
                        Mat12 s = mat_xor(cur[i].m, cur[j].m);
                        if (mat_rank_le2(s) <= 2) {
                            cur[i].m = s; cur[i].refresh();
                            cur[j].w ^= cur[i].w;
                            total_moves++;
                            break;
                        }
                    }
                }
            }

            // Now aggressively collapse using randomized greedy reductions + weight-flip-assisted merges!
            bool progress = true;
            while (progress) {
                progress = false;
                while (greedy_reduce_once(cur, rng)) { total_red++; progress = true; }
                // Also try 1-step lookahead flip -> immediate merge!
                int n = (int)cur.size();
                if (!progress && n > best_r - 1) {
                    // Check if any two terms i, j have rk(m_i^m_j)<=2 AND w_i^w_j equals some w_k with rk(m_j^m_k)<=2!
                    for (int i = 0; i < n && !progress; i++) {
                        for (int j = i + 1; j < n && !progress; j++) {
                            Mat12 sij = mat_xor(cur[i].m, cur[j].m);
                            if (mat_rank_le2(sij) > 2) continue;
                            u32 nw = cur[i].w ^ cur[j].w;
                            for (int k = 0; k < n; k++) {
                                if (k == i || k == j || cur[k].w != nw) continue;
                                if (mat_rank_le2(mat_xor(cur[j].m, cur[k].m)) <= 2) {
                                    cur[i].m = sij; cur[i].refresh();
                                    cur[j].m = mat_xor(cur[j].m, cur[k].m); cur[j].refresh();
                                    cur[j].w = nw;
                                    cur.erase(cur.begin() + k);
                                    total_red++;
                                    progress = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if ((int)cur.size() < local_best) {
                local_best = (int)cur.size();
                if (local_best < best_r) {
                    if (!verify_slices<K>(cur, target)) {
                        printf("ERROR: CORRUPTED!\n");
                        exit(2);
                    }
                    best_r = local_best;
                    best_ts = cur;
                    printf("  !!! BREAKTHROUGH on %s !!! rst=%d burst=%d -> NEW R_pol = %d (VERIFIED 100%%!)\n",
                           name, rst, b, best_r);
                    fflush(stdout);
                }
            }
        }
        printf("  [%s] rst=%2d done: local_best=%d, global_best=%d (moves=%llu, reds=%llu)\n",
               name, rst, local_best, best_r, (unsigned long long)total_moves, (unsigned long long)total_red);
        fflush(stdout);
    }

    if (best_r < (int)seed.size()) {
        printf("\n=== VERIFIED BREAKTHROUGH WITNESS FOR %s: R_pol = %d ===\n", name, best_r);
        for (size_t i = 0; i < best_ts.size(); i++) {
            const auto& t = best_ts[i];
            printf("  %2zu: (%u, %u, %u, %u, %u) rk=%d\n", i, t.u1, t.v1, t.u2, t.v2, t.w, t.rk);
        }
    }
}

int main() {
    auto t12 = build_mul12_slices();
    auto s25 = build_seed_mixed_25();
    if (!verify_slices<12>(s25, t12)) { std::cerr << "s25 bad\n"; return 1; }
    run_burst_search<12>("GF(2^12) mul12 R_pol", s25, t12, 8, 60000, 10, 32);

    auto twr = build_wr12_slices();
    auto s50 = build_seed_wr_50();
    if (!verify_slices<24>(s50, twr)) { std::cerr << "s50 bad\n"; return 1; }
    run_burst_search<24>("Wronskian (xy,xy^2) R_pol", s50, twr, 6, 30000, 10, 56);
    return 0;
}
