// Fast C++20 Kauers-Moosbauer Flip-Graph (+ Plus + Reduce) Engine for Multi-Output / Shared-Scalar / Dual / Wronskian Tensors over GF(2)
// Compile: g++ -O3 -std=c++20 cpp_flip_multi.cpp -o cpp_flip_multi.exe
#include <bits/stdc++.h>
using namespace std;

struct Term {
    uint32_t u, v, w;
};

static inline uint8_t mul4(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 2; ++i) if ((b >> i) & 1) r ^= (a << i);
    if (r & 4) r ^= 7;
    return r;
}

static inline uint8_t mul8(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 3; ++i) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 4; i >= 3; --i) if ((r >> i) & 1) r ^= (0xb << (i - 3));
    return r;
}

static inline uint8_t mul16(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 4; ++i) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 6; i >= 4; --i) if ((r >> i) & 1) r ^= (0x13 << (i - 4));
    return r;
}

static inline uint8_t mul64(uint8_t a, uint8_t b) {
    uint16_t r = 0;
    for (int i = 0; i < 6; ++i) if ((b >> i) & 1) r ^= ((uint16_t)a << i);
    for (int i = 10; i >= 6; --i) if ((r >> i) & 1) r ^= (0x43 << (i - 6));
    return (uint8_t)r;
}

// Verify tensor matches expected (na x nb -> nc) on all basis pairs
bool verify_tensor(const vector<Term>& ts, int na, int nb, const vector<uint32_t>& expected) {
    for (int i = 0; i < na; ++i) {
        for (int j = 0; j < nb; ++j) {
            uint32_t got = 0;
            for (const auto& t : ts) {
                if (((t.u >> i) & 1) && ((t.v >> j) & 1)) got ^= t.w;
            }
            if (got != expected[i * nb + j]) return false;
        }
    }
    return true;
}

// Try to reduce rank by 1 if any two terms share 2 of (u,v,w), or any term is 0, or linear dep
bool reduce_rank(vector<Term>& ts) {
    bool changed = false;
    while (true) {
        bool did = false;
        // Remove zero terms
        for (int i = 0; i < (int)ts.size(); ++i) {
            if (!ts[i].u || !ts[i].v || !ts[i].w) {
                ts[i] = ts.back(); ts.pop_back();
                did = changed = true; break;
            }
        }
        if (did) continue;
        // Merge duplicate pairs
        for (int i = 0; i < (int)ts.size() && !did; ++i) {
            for (int j = i + 1; j < (int)ts.size(); ++j) {
                if (ts[i].u == ts[j].u && ts[i].v == ts[j].v) {
                    ts[i].w ^= ts[j].w;
                    ts[j] = ts.back(); ts.pop_back();
                    did = changed = true; break;
                }
                if (ts[i].u == ts[j].u && ts[i].w == ts[j].w) {
                    ts[i].v ^= ts[j].v;
                    ts[j] = ts.back(); ts.pop_back();
                    did = changed = true; break;
                }
                if (ts[i].v == ts[j].v && ts[i].w == ts[j].w) {
                    ts[i].u ^= ts[j].u;
                    ts[j] = ts.back(); ts.pop_back();
                    did = changed = true; break;
                }
            }
        }
        if (!did) break;
    }
    return changed;
}

// Kauers-Moosbauer flip-graph search with plus-moves and restarts
vector<Term> flip_search(const string& name, vector<Term> init, int na, int nb,
                         const vector<uint32_t>& expected, int max_steps, int plus_prob_inv, uint64_t seed) {
    assert(verify_tensor(init, na, nb, expected));
    mt19937_64 rng(seed);
    vector<Term> best = init;
    reduce_rank(best);
    int start_r = (int)best.size();
    vector<Term> cur = best;
    int max_r = start_r + 3;
    int flips = 0, pluses = 0, reductions = 0;

    for (int step = 0; step < max_steps; ++step) {
        int R = (int)cur.size();
        // Collect all valid flip pairs (mode 0: u==u, mode 1: v==v, mode 2: w==w)
        // Fast random sampling of flip pairs or full scan (R <= 40, so O(R^2) is tiny!)
        struct Move { uint8_t i, j, mode; };
        Move moves[2048];
        int nm = 0;
        for (int i = 0; i < R; ++i) {
            for (int j = i + 1; j < R; ++j) {
                if (cur[i].u == cur[j].u && nm < 2048) moves[nm++] = {(uint8_t)i, (uint8_t)j, 0};
                if (cur[i].v == cur[j].v && nm < 2048) moves[nm++] = {(uint8_t)i, (uint8_t)j, 1};
                if (cur[i].w == cur[j].w && nm < 2048) moves[nm++] = {(uint8_t)i, (uint8_t)j, 2};
            }
        }
        bool do_plus = (nm == 0) || (R < max_r && (int)(rng() % plus_prob_inv) == 0);
        if (do_plus && R < max_r) {
            // Plus move: pick i != j, split into 3 terms:
            // (u1, v1, w1) + (u2, v2, w2) = (u1, v1^v2, w1) + (u1^u2, v2, w1^w2) + (u2, v2, w1^w2)?
            // Check exact identity:
            // (u1, v1, w1) + (u2, v2, w2) =
            //   (u1, v1 ^ v2, w1) + (u1 ^ u2, v2, w2) + (u1, v2, w1 ^ w2)
            // Expand: u1 v1 w1 ^ u1 v2 w1 ^ u1 v2 w2 ^ u2 v2 w2 ^ u1 v2 w1 ^ u1 v2 w2 = u1 v1 w1 ^ u2 v2 w2! EXACT!
            int i = rng() % R;
            int j = rng() % (R - 1);
            if (j >= i) j++;
            int perm = rng() % 3;
            Term a = cur[i], b = cur[j];
            if (perm == 0) {
                cur[i] = {a.u, a.v ^ b.v, a.w};
                cur[j] = {a.u ^ b.u, b.v, b.w};
                cur.push_back({a.u, b.v, a.w ^ b.w});
            } else if (perm == 1) {
                cur[i] = {a.u ^ b.u, a.v, a.w};
                cur[j] = {b.u, a.v ^ b.v, b.w};
                cur.push_back({b.u, a.v, a.w ^ b.w});
            } else {
                cur[i] = {a.u, a.v, a.w ^ b.w};
                cur[j] = {b.u, b.v, b.w};
                // wait check perm==2: (u1,v1,w1^w2) + (u2,v1^v2,w2) + (u1^u2,v1,w2) = u1 v1 w1 ^ u2 v2 w2!
                cur[j] = {b.u, a.v ^ b.v, b.w};
                cur.push_back({a.u ^ b.u, a.v, b.w});
            }
            pluses++;
        } else if (nm > 0) {
            auto mv = moves[rng() % nm];
            int i = mv.i, j = mv.j;
            if (rng() & 1) swap(i, j);
            if (mv.mode == 0) {
                // u_i == u_j: (u, v1, w1) + (u, v2, w2) = (u, v1, w1^w2) + (u, v1^v2, w2)
                cur[i].w ^= cur[j].w;
                cur[j].v ^= cur[i].v;
            } else if (mv.mode == 1) {
                cur[i].w ^= cur[j].w;
                cur[j].u ^= cur[i].u;
            } else {
                cur[i].v ^= cur[j].v;
                cur[j].u ^= cur[i].u;
            }
            flips++;
        }
        if (reduce_rank(cur)) {
            reductions++;
            if (cur.size() < best.size()) {
                assert(verify_tensor(cur, na, nb, expected));
                best = cur;
                max_r = (int)best.size() + 3;
                cout << "  >>> [" << name << "] NEW BEST RANK: " << best.size()
                     << " at step " << step << "!\n" << flush;
            }
        }
        // Periodic reset to best to avoid wandering at high rank
        if ((step & 0x3ffff) == 0x3ffff && cur.size() > best.size()) {
            cur = best;
        }
    }
    assert(verify_tensor(best, na, nb, expected));
    cout << "[" << name << "] start=" << start_r << " -> best=" << best.size()
         << " (flips=" << flips << ", pluses=" << pluses << ", reductions=" << reductions << ")\n";
    return best;
}

vector<Term> gf4_base() { return {{1,1,3}, {2,2,1}, {3,3,2}}; }

vector<Term> gf8_base() {
    // 6-AND GF(8) bilinear table (standard verified)
    // Verify via GF(2)[x]/(x^3+x+1): Karatsuba/Toom!
    // x^0*y^0 -> 1; x^1*y^1 -> 4; x^2*y^2 -> 6 (x^4=x^2+x)
    // (x0+x1)(y0+y1) -> 2; (x0+x2)(y0+y2) -> 4; (x1+x2)(y1+y2) -> 3 (x^3=x+1)
    vector<Term> ts = {
        {1, 1, 1 ^ 2 ^ 4},  // wait let's compute exact output weights:
        {2, 2, 4 ^ 2 ^ 3},
        {4, 4, 6 ^ 4 ^ 3},
        {3, 3, 2},
        {5, 5, 4},
        {6, 6, 3},
    };
    // Verify!
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        uint32_t g = 0;
        for (auto& t : ts) if (((t.u >> i) & 1) && ((t.v >> j) & 1)) g ^= t.w;
        assert(g == mul8(1 << i, 1 << j));
    }
    return ts;
}

vector<Term> gf16_base() {
    // 9-AND GF(16) via Karatsuba over GF(4) (mod 0x13)
    // Find omega (w^2+w+1=0) and s (s^2+s+w=0)
    uint8_t w4 = 0, s = 0;
    for (int x = 2; x < 16; ++x) if ((mul16(x, x) ^ x ^ 1) == 0) { w4 = x; break; }
    for (int x = 2; x < 16; ++x) if ((mul16(x, x) ^ x ^ w4) == 0) { s = x; break; }
    uint8_t b[4] = {1, w4, s, mul16(s, w4)};
    // Invert 4x4 basis matrix b[k] -> to_t[i]
    uint8_t to_t[4] = {0};
    for (int i = 0; i < 4; ++i) {
        for (int m = 0; m < 16; ++m) {
            uint8_t v = 0;
            for (int k = 0; k < 4; ++k) if ((m >> k) & 1) v ^= b[k];
            if (v == (1 << i)) { to_t[i] = m; break; }
        }
    }
    auto pull = [&](uint8_t mask) {
        uint32_t out = 0;
        for (int i = 0; i < 4; ++i) if (__builtin_popcount(to_t[i] & mask) & 1) out |= (1u << i);
        return out;
    };
    vector<Term> ts;
    for (auto [l, r, w] : gf4_base()) {
        uint32_t o0 = ((w & 1) ? (b[0] ^ b[2]) : 0) ^ ((w & 2) ? (b[1] ^ b[3]) : 0);
        ts.push_back({pull(l), pull(r), o0});
        uint8_t ww = mul4(2, w);
        uint32_t o1 = ((ww & 1) ? b[0] : 0) ^ ((ww & 2) ? b[1] : 0);
        ts.push_back({pull(l << 2), pull(r << 2), o1});
        uint32_t o2 = ((w & 1) ? b[2] : 0) ^ ((w & 2) ? b[3] : 0);
        ts.push_back({pull(l | (l << 2)), pull(r | (r << 2)), o2});
    }
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
        uint32_t g = 0;
        for (auto& t : ts) if (((t.u >> i) & 1) && ((t.v >> j) & 1)) g ^= t.w;
        assert(g == mul16(1 << i, 1 << j));
    }
    return ts;
}

vector<Term> gf64_base() {
    // 15-AND GF(64) via 5 points of P^1(GF(4)) -> or 18-AND via 3 x GF(8) Karatsuba (we can also build 15-AND!)
    // Let's build 18-AND via GF(8)[h]/(h^2+h+5) first and let flip-graph reduce it to 15 (cool sanity check!), OR build 15-AND directly!
    // Actually 15-AND directly via 5 points of GF(4):
    uint8_t w = 0;
    for (int x = 2; x < 64; ++x) if ((mul64(x, x) ^ x ^ 1) == 0) { w = x; break; }
    auto emb = [&](int v) -> uint8_t { return (v & 1) ^ ((v & 2) ? w : 0); };
    uint8_t cols[6] = {1, emb(2), 2, mul64(2, emb(2)), 4, mul64(4, emb(2))};
    uint8_t to_g[6] = {0};
    for (int i = 0; i < 6; ++i) {
        for (int m = 0; m < 64; ++m) {
            uint8_t v = 0;
            for (int k = 0; k < 6; ++k) if ((m >> k) & 1) v ^= cols[k];
            if (v == (1 << i)) { to_g[i] = m; break; }
        }
    }
    uint8_t ev[5][6];
    for (int p = 0; p < 5; ++p) {
        for (int i = 0; i < 6; ++i) {
            uint8_t c0 = to_g[i] & 3, c1 = (to_g[i] >> 2) & 3, c2 = (to_g[i] >> 4) & 3;
            ev[p][i] = (p == 4) ? c2 : (mul4(mul4(c2, p), p) ^ mul4(c1, p) ^ c0);
        }
    }
    // Solve 10x6 reconstruction matrix over GF(2)
    uint16_t mat[36]; uint8_t rhs[36];
    for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) {
        uint16_t row = 0;
        for (int p = 0; p < 5; ++p) row |= ((uint16_t)mul4(ev[p][i], ev[p][j]) << (2 * p));
        mat[i * 6 + j] = row;
        rhs[i * 6 + j] = mul64(1 << i, 1 << j);
    }
    uint8_t rec[10] = {0};
    for (int bit = 0; bit < 6; ++bit) {
        uint32_t piv[10] = {0};
        for (int r = 0; r < 36; ++r) {
            uint32_t v = mat[r] | (((rhs[r] >> bit) & 1) << 10);
            for (int b = 9; b >= 0; --b) if ((v >> b) & 1) {
                if (piv[b]) v ^= piv[b];
                else { piv[b] = v; break; }
            }
        }
        int sol[10] = {0};
        for (int b = 0; b < 10; ++b) {
            int y = (piv[b] >> 10) & 1;
            for (int j = 0; j < b; ++j) if ((piv[b] >> j) & 1) y ^= sol[j];
            sol[b] = y;
            if (y) rec[b] |= (1 << bit);
        }
    }
    vector<Term> ts;
    for (int p = 0; p < 5; ++p) {
        for (auto [l, r, ww] : gf4_base()) {
            uint32_t lm = 0, rm = 0;
            for (int i = 0; i < 6; ++i) {
                if (__builtin_popcount(ev[p][i] & l) & 1) lm |= (1u << i);
                if (__builtin_popcount(ev[p][i] & r) & 1) rm |= (1u << i);
            }
            uint32_t om = ((ww & 1) ? rec[2 * p] : 0) ^ ((ww & 2) ? rec[2 * p + 1] : 0);
            ts.push_back({lm, rm, om});
        }
    }
    for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) {
        uint32_t g = 0;
        for (auto& t : ts) if (((t.u >> i) & 1) && ((t.v >> j) & 1)) g ^= t.w;
        assert(g == mul64(1 << i, 1 << j));
    }
    return ts;
}

int main() {
    auto g4 = gf4_base();
    auto g8 = gf8_base();
    auto g16 = gf16_base();
    auto g64 = gf64_base();

    // 1. dual4 = GF(4)[eps]/(eps^2): (a0 + eps a1)(b0 + eps b1) = (a0 b0, a0 b1 + a1 b0)
    {
        vector<Term> init;
        for (auto t : g4) init.push_back({t.u, t.v, t.w});
        for (auto t : g4) init.push_back({t.u, t.v << 2, t.w << 2});
        for (auto t : g4) init.push_back({t.u << 2, t.v, t.w << 2});
        vector<uint32_t> exp(16);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
            uint8_t a0 = (i < 2) ? (1 << i) : 0, a1 = (i >= 2) ? (1 << (i - 2)) : 0;
            uint8_t b0 = (j < 2) ? (1 << j) : 0, b1 = (j >= 2) ? (1 << (j - 2)) : 0;
            exp[i * 4 + j] = mul4(a0, b0) | ((mul4(a0, b1) ^ mul4(a1, b0)) << 2);
        }
        flip_search("dual4 (4x4->4)", init, 4, 4, exp, 2000000, 32, 101);
    }

    // 2. dual8 = GF(8)[eps]/(eps^2): start 18 (3x6) -> hunt <= 15!
    {
        vector<Term> init;
        for (auto t : g8) init.push_back({t.u, t.v, t.w});
        for (auto t : g8) init.push_back({t.u, t.v << 3, t.w << 3});
        for (auto t : g8) init.push_back({t.u << 3, t.v, t.w << 3});
        vector<uint32_t> exp(36);
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) {
            uint8_t a0 = (i < 3) ? (1 << i) : 0, a1 = (i >= 3) ? (1 << (i - 3)) : 0;
            uint8_t b0 = (j < 3) ? (1 << j) : 0, b1 = (j >= 3) ? (1 << (j - 3)) : 0;
            exp[i * 6 + j] = mul8(a0, b0) | ((mul8(a0, b1) ^ mul8(a1, b0)) << 3);
        }
        flip_search("dual8 (6x6->6)", init, 6, 6, exp, 2000000, 48, 102);
    }

    // 3. 1x2 shared-scalar GF(16): (c*a, c*b) (4x8->8), start 18 -> hunt <= 17!
    {
        vector<Term> init;
        for (auto t : g16) init.push_back({t.u, t.v, t.w});
        for (auto t : g16) init.push_back({t.u, t.v << 4, t.w << 4});
        vector<uint32_t> exp(32);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 8; ++j) {
            uint8_t c = 1 << i;
            uint8_t a = (j < 4) ? (1 << j) : 0, b = (j >= 4) ? (1 << (j - 4)) : 0;
            exp[i * 8 + j] = mul16(c, a) | (mul16(c, b) << 4);
        }
        flip_search("1x2 GF(16) (4x8->8)", init, 4, 8, exp, 2500000, 48, 103);
    }

    // 4. 1x3 shared-scalar GF(16): (c*a, c*b, c*d) (4x12->12), start 27 -> hunt <= 25!
    {
        vector<Term> init;
        for (auto t : g16) init.push_back({t.u, t.v, t.w});
        for (auto t : g16) init.push_back({t.u, t.v << 4, t.w << 4});
        for (auto t : g16) init.push_back({t.u, t.v << 8, t.w << 8});
        vector<uint32_t> exp(48);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 12; ++j) {
            uint8_t c = 1 << i;
            int blk = j / 4;
            exp[i * 12 + j] = (uint32_t)mul16(c, 1 << (j % 4)) << (4 * blk);
        }
        flip_search("1x3 GF(16) (4x12->12)", init, 4, 12, exp, 2500000, 64, 104);
    }

    // 5. 1x2 shared-scalar GF(64): (c*a, c*b) (6x12->12), start 30 -> hunt <= 28!
    {
        vector<Term> init;
        for (auto t : g64) init.push_back({t.u, t.v, t.w});
        for (auto t : g64) init.push_back({t.u, t.v << 6, t.w << 6});
        vector<uint32_t> exp(72);
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 12; ++j) {
            uint8_t c = 1 << i;
            int blk = j / 6;
            exp[i * 12 + j] = (uint32_t)mul64(c, 1 << (j % 6)) << (6 * blk);
        }
        flip_search("1x2 GF(64) (6x12->12)", init, 6, 12, exp, 2500000, 64, 105);
    }

    // 6. GF(16) Wronskian (x*y, x^2*y) (4x4->8), start 18 -> hunt <= 14!
    {
        // Map x -> x^2 on left input
        auto sq_pull = [&](uint32_t m) {
            uint32_t out = 0;
            for (int i = 0; i < 4; ++i) if (__builtin_popcount(mul16(1 << i, 1 << i) & m) & 1) out |= (1u << i);
            return out;
        };
        vector<Term> init;
        for (auto t : g16) init.push_back({t.u, t.v, t.w});
        for (auto t : g16) init.push_back({sq_pull(t.u), t.v, t.w << 4});
        vector<uint32_t> exp(16);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
            uint8_t x = 1 << i, y = 1 << j;
            exp[i * 4 + j] = mul16(x, y) | (mul16(mul16(x, x), y) << 4);
        }
        auto best = flip_search("GF(16) Wronskian (xy, x^2 y)", init, 4, 4, exp, 2500000, 48, 106);
        if (best.size() <= 14) {
            cout << "  WITNESS terms:\n";
            for (auto t : best) cout << "    (" << t.u << "," << t.v << "," << t.w << ")\n";
        }
    }

    // 7. GF(64) Wronskian (x*y, x^2*y) (6x6->12), start 30 -> hunt <= 22!
    {
        auto sq64_pull = [&](uint32_t m) {
            uint32_t out = 0;
            for (int i = 0; i < 6; ++i) if (__builtin_popcount(mul64(1 << i, 1 << i) & m) & 1) out |= (1u << i);
            return out;
        };
        vector<Term> init;
        for (auto t : g64) init.push_back({t.u, t.v, t.w});
        for (auto t : g64) init.push_back({sq64_pull(t.u), t.v, t.w << 6});
        vector<uint32_t> exp(36);
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) {
            uint8_t x = 1 << i, y = 1 << j;
            exp[i * 6 + j] = mul64(x, y) | (mul64(mul64(x, x), y) << 6);
        }
        auto best = flip_search("GF(64) Wronskian (xy, x^2 y)", init, 6, 6, exp, 3000000, 64, 107);
        if (best.size() <= 24) {
            cout << "  GF(64) Wronskian best=" << best.size() << "!\n";
        }
    }

    return 0;
}
