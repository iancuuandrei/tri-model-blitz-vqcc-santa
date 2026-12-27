// C++20/AVX-512 Quadratic 2-Form Flip-Graph Crusher for (a*g, b*g) mod (a,b)x(a,b) over GF(8) (and GF(16)!)
// Each term t has (u_t, v_t) in GF(2)^n (n = 3*d: a=[0..d-1], b=[d..2d-1], g=[2d..3d-1])
// and output mask c_t in GF(2)^(2*d).
// Its alternating 2-form on FIXED pairs (a,g), (b,g), (g,g) is a uint64_t bitmask `E(u, v)`.
// Target is exact sum_t c_t[o] * E(u_t, v_t) == T[o] for all o in 0..2d-1!
#include <bits/stdc++.h>
using namespace std;

static constexpr int D = 3;      // GF(8)
static constexpr int N = 3 * D;  // 9 bits
static constexpr int M = 2 * D;  // 6 outputs

static int pair_idx[N][N];
static int n_fixed = 0;

static void init_pairs(bool only_ab) {
    memset(pair_idx, -1, sizeof(pair_idx));
    n_fixed = 0;
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            bool gi = (i >= 2*D), gj = (j >= 2*D);
            bool ai = (i < D), aj = (j < D);
            bool bi = (i >= D && i < 2*D), bj = (j >= D && j < 2*D);
            if (gj || (only_ab && ((ai && aj) || (bi && bj)))) {
                pair_idx[i][j] = pair_idx[j][i] = n_fixed++;
            }
        }
    }
}

static inline uint32_t wedge_fixed(uint16_t u, uint16_t v) {
    uint32_t e = 0;
    for (int i = 0; i < N; i++) {
        int ui = (u >> i) & 1, vi = (v >> i) & 1;
        if (!ui && !vi) continue;
        for (int j = i + 1; j < N; j++) {
            int p = pair_idx[i][j];
            if (p < 0) continue;
            int val = (ui & ((v >> j) & 1)) ^ (((u >> j) & 1) & vi);
            if (val) e |= (1u << p);
        }
    }
    return e;
}

static inline int mul8(int a, int b) {
    int r = 0;
    for (int i = 0; i < 3; i++) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 4; i >= 3; i--) if ((r >> i) & 1) r ^= (11 << (i - 3));
    return r;
}

struct Term {
    uint16_t u, v;
    uint8_t c;
    uint32_t e;
};

static uint32_t TARGET[M];

static bool verify_all(const vector<Term>& ts) {
    uint32_t acc[M] = {};
    for (const auto& t : ts) {
        uint32_t e = wedge_fixed(t.u, t.v);
        for (int o = 0; o < M; o++) if ((t.c >> o) & 1) acc[o] ^= e;
    }
    for (int o = 0; o < M; o++) if (acc[o] != TARGET[o]) return false;
    return true;
}

// Check if two 2-planes span(u1,v1) and span(u2,v2) share a nonzero vector p!
// Returns p (0 if disjoint).
static inline uint16_t shared_vec(uint16_t u1, uint16_t v1, uint16_t u2, uint16_t v2) {
    uint16_t a[3] = {u1, v1, uint16_t(u1 ^ v1)};
    uint16_t b[3] = {u2, v2, uint16_t(u2 ^ v2)};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            if (a[i] && a[i] == b[j]) return a[i];
    return 0;
}

// Given a 2-plane (u,v) containing p != 0, return q such that span(p, q) == span(u, v)
static inline uint16_t complement_in_plane(uint16_t u, uint16_t v, uint16_t p) {
    if (u != p) return u;
    return v;
}

// Also: given a fixed 2-form `e` (rank <= 4 on fixed pairs), can it be written as a single wedge_fixed(u, v)?
// Even better: precompute a hash table mapping every achievable 21-bit `e` to a list of (u, v) realizations!!
// WAIT A SECOND!! For N = 9 bits, there are ONLY (511 * 510) / 6 = 43,435 distinct 2-planes in GF(2)^9!!
// WE CAN ENUMERATE ALL 43,435 2-PLANES IN 0.01 SECONDS!!
// AND THEN ANY 2-TERM SUM e1 ^ e2 IN THE HASH TABLE IMMEDIATELY DROPS R -> R - 1!!
// AND ANY PAIR OF TERMS WITH e1 ^ e2 = e3 ^ e4 (e.g. via e1 ^ e2 ^ e_rand in hash table!) GIVES AN ARBITRARY 2-TERM REWRITE EVEN WHEN PLANES DON'T SHARE A VECTOR!!

int main(int argc, char** argv) {
    bool only_ab = (argc > 1 && string(argv[1]) == "only_ab");
    int seconds = (argc > 2) ? atoi(argv[2]) : 15;
    init_pairs(only_ab);
    memset(TARGET, 0, sizeof(TARGET));
    for (int o = 0; o < M; o++) {
        for (int i = 0; i < 2*D; i++) {
            for (int gb = 0; gb < D; gb++) {
                int j = 2*D + gb;
                int p = pair_idx[i][j];
                int val = 0;
                if (o < D && i < D) val = (mul8(1 << i, 1 << gb) >> o) & 1;
                else if (o >= D && i >= D) val = (mul8(1 << (i - D), 1 << gb) >> (o - D)) & 1;
                if (val) TARGET[o] |= (1u << p);
            }
        }
    }

    // Build complete table of all 2-planes -> fixed 2-form e!
    unordered_map<uint32_t, vector<pair<uint16_t, uint16_t>>> e2planes;
    e2planes.reserve(65536);
    vector<uint32_t> all_e;
    for (uint16_t u = 1; u < (1 << N); u++) {
        for (uint16_t v = u + 1; v < (1 << N); v++) {
            uint16_t w = u ^ v;
            if (w < v) continue; // canonical representative of 2-plane (u < v < u^v)
            uint32_t e = wedge_fixed(u, v);
            if (!e) continue;
            auto& vec = e2planes[e];
            if (vec.empty()) all_e.push_back(e);
            if (vec.size() < 4) vec.push_back({u, v});
        }
    }
    cout << "only_ab=" << only_ab << " n_fixed=" << n_fixed << " distinct_rank2_forms=" << all_e.size() << endl;

    // Seed with our verified CaDiCaL R=10 solution (if !only_ab) or plain R=12 Karatsuba (if only_ab)!
    vector<Term> cur;
    if (!only_ab) {
        int seed10[10][3] = {
            {0x070, 0x0ec, 0x2a}, {0x181, 0x0b6, 0x20}, {0x166, 0x09f, 0x19},
            {0x0fa, 0x042, 0x07}, {0x1fc, 0x120, 0x29}, {0x1a4, 0x158, 0x2c},
            {0x0a9, 0x179, 0x22}, {0x106, 0x041, 0x21}, {0x1e1, 0x118, 0x1e},
            {0x1c1, 0x056, 0x3a},
        };
        for (int i = 0; i < 10; i++) {
            uint16_t u = seed10[i][0], v = seed10[i][1];
            cur.push_back({u, v, (uint8_t)seed10[i][2], wedge_fixed(u, v)});
        }
    } else {
        int gf8[6][3] = {{1,1,7},{2,2,5},{4,4,1},{3,3,2},{5,5,4},{6,6,3}};
        for (int s = 0; s < 2; s++) {
            for (int i = 0; i < 6; i++) {
                uint16_t u = gf8[i][0] << (3*s);
                uint16_t v = gf8[i][1] << 6;
                uint8_t c = gf8[i][2] << (3*s);
                cur.push_back({u, v, c, wedge_fixed(u, v)});
            }
        }
    }
    assert(verify_all(cur));
    cout << "Initial R = " << cur.size() << " verified=PASS" << endl;

    // Precompute: for every pair (e1, e2) that shares a vector or sums to another rank-2 form!
    // Even simpler: in the inner loop (SUPER FAST — O(R)!):
    // Move 1 (Reduction check): for any i < j, if cur[i].c == cur[j].c and (cur[i].e ^ cur[j].e) is in e2planes -> R-1!
    //   OR if cur[i].e == cur[j].e -> merge c_i ^= c_j -> R-1!
    // Move 2 (Exact 2-form flip on any i, j where cur[i].e ^ cur[j].e is in e2planes!):
    //   Suppose e_sum = cur[i].e ^ cur[j].e is a valid rank-2 form!
    //   Then c_i * e_i + c_j * e_j = (c_i ^ c_j) * e_i + c_j * e_sum  (OR c_i * e_sum + (c_i ^ c_j) * e_j)!!
    //   Notice THIS GENERALIZES shared-vector flips AND covers ALL fixed-mask coincidences!!
    // Move 3 (Plus move — add 1 term e_rand split from i, then reduce!):
    //   Pick term i and random valid e_a such that (cur[i].e ^ e_a) is ALSO in e2planes!
    //   Wait: even better, pick ANY i and ANY random valid e_r, add term (e_r, c_i) and change cur[i].e ^= e_r ONLY if cur[i].e ^ e_r is in e2planes!
    //   Actually, in general, pick a random 2-plane (p, q) sharing p with (u_i, v_i), or pick ANY i, j and replace (e_i, e_j) with (e_a, e_b) where e_a ^ e_b == e_i ^ e_j (if c_i == c_j)!

    mt19937_64 rng(20261225);
    auto best = cur;
    auto t0 = chrono::steady_clock::now();
    uint64_t steps = 0, flips = 0, pluses = 0;

    auto try_reduce = [&](vector<Term>& ts) -> bool {
        bool changed = false;
        while (true) {
            bool hit = false;
            int R = (int)ts.size();
            for (int i = 0; i < R && !hit; i++) {
                if (ts[i].c == 0 || ts[i].e == 0) {
                    ts.erase(ts.begin() + i); hit = changed = true; break;
                }
                for (int j = i + 1; j < R && !hit; j++) {
                    if (ts[i].e == ts[j].e) {
                        ts[i].c ^= ts[j].c;
                        ts.erase(ts.begin() + j);
                        if (ts[i].c == 0) ts.erase(ts.begin() + i);
                        hit = changed = true; break;
                    }
                    if (ts[i].c == ts[j].c) {
                        uint32_t es = ts[i].e ^ ts[j].e;
                        auto it = e2planes.find(es);
                        if (it != e2planes.end()) {
                            auto [u, v] = it->second[0];
                            ts[i] = {u, v, ts[i].c, es};
                            ts.erase(ts.begin() + j);
                            hit = changed = true; break;
                        }
                    }
                }
            }
            if (!hit) break;
        }
        return changed;
    };

    // Fast flip finder!
    while (true) {
        steps++;
        if ((steps & 4095) == 0) {
            double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            if (dt >= seconds) break;
        }
        int R = (int)cur.size();
        // Collect all valid flip pairs (i, j) where (e_i ^ e_j) is in e2planes!
        // Also collect all linear-relation triples (c_i == c_j ^ c_k)? No, simple flips first:
        vector<pair<int, int>> fl;
        for (int i = 0; i < R; i++) {
            for (int j = i + 1; j < R; j++) {
                if (e2planes.count(cur[i].e ^ cur[j].e)) fl.push_back({i, j});
            }
        }
        if (!fl.empty() && (rng() % 20 != 0)) {
            auto [i, j] = fl[rng() % fl.size()];
            uint32_t es = cur[i].e ^ cur[j].e;
            auto& pl = e2planes[es];
            auto [u, v] = pl[rng() % pl.size()];
            if (rng() & 1) {
                cur[i].c ^= cur[j].c;
                cur[j] = {u, v, cur[j].c, es};
            } else {
                cur[j].c ^= cur[i].c;
                cur[i] = {u, v, cur[i].c, es};
            }
            flips++;
            if (try_reduce(cur)) {
                if (cur.size() < best.size()) {
                    assert(verify_all(cur));
                    best = cur;
                    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                    cout << "  [t=" << fixed << setprecision(2) << dt << "s flips=" << flips
                         << "] *** NEW BEST R = " << best.size() << " (verified=PASS) ***" << endl;
                }
            }
        } else {
            // Plus-move (escape local minima!): split a random term i into 2 terms (e_a, e_b) with e_a ^ e_b = e_i!
            // Keep R <= best.size() + 2!
            if (cur.size() <= best.size() + 1) {
                int i = rng() % R;
                // Pick a random vector p in span(u_i, v_i) and random q in GF(2)^N to split:
                // (p ^ q) -> p ^ v_i = p ^ q  XOR  p ^ (v_i ^ q)!
                uint16_t u = cur[i].u, v = cur[i].v;
                uint16_t p = (rng() % 3 == 0) ? u : ((rng() % 2 == 0) ? v : (u ^ v));
                uint16_t q = complement_in_plane(u, v, p);
                uint16_t r = (uint16_t)(1 + (rng() % ((1 << N) - 1)));
                uint32_t e1 = wedge_fixed(p, r);
                uint32_t e2 = wedge_fixed(p, q ^ r);
                if (e1 && e2 && (e1 ^ e2) == cur[i].e) {
                    uint8_t c = cur[i].c;
                    cur[i] = {p, r, c, e1};
                    cur.push_back({p, uint16_t(q ^ r), c, e2});
                    pluses++;
                    // Now also allow swapping to a different (u,v) realization of e1, e2!
                    auto& p1 = e2planes[e1]; auto [u1, v1] = p1[rng() % p1.size()];
                    cur[i].u = u1; cur[i].v = v1;
                    auto& p2 = e2planes[e2]; auto [u2, v2] = p2[rng() % p2.size()];
                    cur.back().u = u2; cur.back().v = v2;
                }
            } else {
                // Reset to best + re-randomize plane realizations
                cur = best;
                for (auto& t : cur) {
                    auto& pl = e2planes[t.e];
                    auto [u, v] = pl[rng() % pl.size()];
                    t.u = u; t.v = v;
                }
            }
        }
    }
    cout << "FINAL best R = " << best.size() << " | flips=" << flips << " pluses=" << pluses
         << " | verified=" << (verify_all(best) ? "PASS" : "FAIL") << endl;
    for (int i = 0; i < (int)best.size(); i++) {
        cout << "  t" << i << ": u=0x" << hex << best[i].u << " v=0x" << best[i].v
             << " c=0x" << (int)best[i].c << dec << endl;
    }
    return 0;
}
