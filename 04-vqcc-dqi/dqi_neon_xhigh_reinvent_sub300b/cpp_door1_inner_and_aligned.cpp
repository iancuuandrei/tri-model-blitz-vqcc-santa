// Fast C++20 solver for Door #1:
// 1. Bilinear flip-graph + Plus-transition on 2-term inner product c0*y0 + c1*y1 in GF(8) (12->?) & GF(16) (18->?)
// 2. Polarized (non-bilinear depth-1) search on 2-term inner product in GF(8) & GF(16) & GF(64) mul (15->14?)
// 3. Bilinear flip-graph + Plus-transition on physical aligned166 starting from the NEW GF(2^24) 99+42+42=183 basin!
#include <bits/stdc++.h>
using namespace std;

// GF(2^m) helpers
int gf_mul(int a, int b, int m, int poly) {
    int r = 0;
    for (int i = 0; i < m; i++) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 2 * m - 2; i >= m; i--) if ((r >> i) & 1) r ^= (poly << (i - m));
    return r;
}

// Generic bilinear tensor over GF(2): terms (u, v, w) where u in [0, 2^A), v in [0, 2^B), w in [0, 2^C)
struct Term64 { uint64_t u, v, w; };

struct FlipGraph {
    vector<Term64> terms;
    mt19937_64 rng;
    int max_steps;

    FlipGraph(vector<Term64> init, uint64_t seed) : terms(move(init)), rng(seed) {}

    bool reduce_once() {
        int R = (int)terms.size();
        // Check zero terms
        for (int i = 0; i < R; i++) {
            if (!terms[i].u || !terms[i].v || !terms[i].w) {
                terms[i] = terms.back(); terms.pop_back();
                return true;
            }
        }
        // Merge identical pairs in any 2 coordinates
        for (int i = 0; i < R; i++) {
            for (int j = i + 1; j < R; j++) {
                if (terms[i].u == terms[j].u && terms[i].v == terms[j].v) {
                    terms[i].w ^= terms[j].w; terms[j] = terms.back(); terms.pop_back();
                    if (!terms[i].w) { terms[i] = terms.back(); terms.pop_back(); }
                    return true;
                }
                if (terms[i].u == terms[j].u && terms[i].w == terms[j].w) {
                    terms[i].v ^= terms[j].v; terms[j] = terms.back(); terms.pop_back();
                    if (!terms[i].v) { terms[i] = terms.back(); terms.pop_back(); }
                    return true;
                }
                if (terms[i].v == terms[j].v && terms[i].w == terms[j].w) {
                    terms[i].u ^= terms[j].u; terms[j] = terms.back(); terms.pop_back();
                    if (!terms[i].u) { terms[i] = terms.back(); terms.pop_back(); }
                    return true;
                }
            }
        }
        return false;
    }

    void full_reduce() { while (reduce_once()) {} }

    int run(int steps, int plus_every = 5000, int max_rank_plus = 0) {
        full_reduce();
        int best = (int)terms.size();
        vector<Term64> best_terms = terms;
        if (max_rank_plus == 0) max_rank_plus = best + 2;

        vector<pair<int,int>> cand;
        cand.reserve(1024);

        for (int s = 1; s <= steps; s++) {
            // Find all valid flips: pairs (i, j) matching in u, v, or w
            int R = (int)terms.size();
            int mode = rng() % 3; // 0: match u, 1: match v, 2: match w
            cand.clear();
            for (int i = 0; i < R; i++) {
                uint64_t ki = (mode == 0 ? terms[i].u : (mode == 1 ? terms[i].v : terms[i].w));
                for (int j = i + 1; j < R; j++) {
                    uint64_t kj = (mode == 0 ? terms[j].u : (mode == 1 ? terms[j].v : terms[j].w));
                    if (ki == kj) cand.push_back({i, j});
                }
            }
            if (!cand.empty()) {
                auto [i, j] = cand[rng() % cand.size()];
                if (rng() & 1) swap(i, j);
                // Flip: if match u: (u, vi, wi) + (u, vj, wj) = (u, vi^vj, wi) + (u, vj, wi^wj)
                if (mode == 0) {
                    if (rng() & 1) { terms[i].v ^= terms[j].v; terms[j].w ^= terms[i].w; }
                    else           { terms[i].w ^= terms[j].w; terms[j].v ^= terms[i].v; }
                } else if (mode == 1) {
                    if (rng() & 1) { terms[i].u ^= terms[j].u; terms[j].w ^= terms[i].w; }
                    else           { terms[i].w ^= terms[j].w; terms[j].u ^= terms[i].u; }
                } else {
                    if (rng() & 1) { terms[i].u ^= terms[j].u; terms[j].v ^= terms[i].v; }
                    else           { terms[i].v ^= terms[j].v; terms[j].u ^= terms[i].u; }
                }
                full_reduce();
                if ((int)terms.size() < best) {
                    best = (int)terms.size();
                    best_terms = terms;
                }
            }
            // Occasional Plus-transition (Kauers-Moosbauer)
            if (plus_every > 0 && (s % plus_every == 0)) {
                if ((int)terms.size() < max_rank_plus && R >= 2) {
                    int i = rng() % R, j = rng() % (R - 1);
                    if (j >= i) j++;
                    // u_i v_i w_i + u_j v_j w_j = (u_i^u_j) v_i w_i + u_j (v_i^v_j) w_i + u_j v_j (w_i^w_j)
                    Term64 a = terms[i], b = terms[j];
                    int perm = rng() % 3;
                    if (perm == 0) {
                        terms[i] = {a.u ^ b.u, a.v, a.w};
                        terms[j] = {b.u, a.v ^ b.v, a.w};
                        terms.push_back({b.u, b.v, a.w ^ b.w});
                    } else if (perm == 1) {
                        terms[i] = {a.u, a.v ^ b.v, a.w};
                        terms[j] = {a.u ^ b.u, b.v, a.w};
                        terms.push_back({b.u, b.v, a.w ^ b.w});
                    } else {
                        terms[i] = {a.u, a.v, a.w ^ b.w};
                        terms[j] = {a.u ^ b.u, a.v, b.w};
                        terms.push_back({b.u, a.v ^ b.v, b.w});
                    }
                    full_reduce();
                } else {
                    // Restart from best
                    terms = best_terms;
                }
            }
        }
        terms = best_terms;
        return best;
    }
};

// Verify bilinear tensor against a reference lambda
bool verify_tensor(const vector<Term64>& terms, int A, int B, int C, function<uint64_t(int,int)> ref) {
    for (int i = 0; i < A; i++) {
        for (int j = 0; j < B; j++) {
            uint64_t got = 0;
            uint64_t ua = 1ULL << i, vb = 1ULL << j;
            for (auto& t : terms) {
                if (__builtin_parityll(t.u & ua) && __builtin_parityll(t.v & vb)) got ^= t.w;
            }
            if (got != ref(i, j)) return false;
        }
    }
    return true;
}

vector<Term64> schoolbook_gf(int m, int poly, int u_shift = 0, int v_shift = 0, int w_shift = 0) {
    vector<Term64> out;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            int p = gf_mul(1 << i, 1 << j, m, poly);
            if (p) out.push_back({1ULL << (i + u_shift), 1ULL << (j + v_shift), ((uint64_t)p) << w_shift});
        }
    }
    return out;
}

// Test 1: k-term inner product sum_{r=0}^{k-1} c_r * y_r in GF(2^m)
void test_inner_product(const string& name, int m, int poly, int k, int trials, int steps) {
    vector<Term64> init;
    for (int r = 0; r < k; r++) {
        auto s = schoolbook_gf(m, poly, r * m, r * m, 0);
        init.insert(init.end(), s.begin(), s.end());
    }
    int global_best = (int)init.size();
    vector<Term64> best_t = init;
    for (int tr = 0; tr < trials; tr++) {
        FlipGraph fg(init, 10007ULL * tr + 1337 + m * 97 + k * 31);
        int b = fg.run(steps, 1500, global_best + 2);
        if (b < global_best) {
            global_best = b;
            best_t = fg.terms;
        }
    }
    bool ok = verify_tensor(best_t, k * m, k * m, m, [&](int i, int j) -> uint64_t {
        int ri = i / m, bi = i % m;
        int rj = j / m, bj = j % m;
        if (ri != rj) return 0;
        return (uint64_t)gf_mul(1 << bi, 1 << bj, m, poly);
    });
    cout << "[" << name << "] k=" << k << " GF(2^" << m << ") inner product: start=" << init.size()
         << " -> BEST=" << global_best << " (naive=" << (m==3?6*k:(m==4?9*k:15*k)) << "), verified=" << ok << endl;
}

// Test 2: 2x2 outer product (a*x, a*y, b*x, b*y) in GF(8) & GF(16)
void test_outer2x2(const string& name, int m, int poly, int trials, int steps) {
    vector<Term64> init;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            auto s = schoolbook_gf(m, poly, i * m, j * m, (2 * i + j) * m);
            init.insert(init.end(), s.begin(), s.end());
        }
    int global_best = (int)init.size();
    vector<Term64> best_t = init;
    for (int tr = 0; tr < trials; tr++) {
        FlipGraph fg(init, 55555ULL * tr + 99 + m * 17);
        int b = fg.run(steps, 2000, global_best + 2);
        if (b < global_best) { global_best = b; best_t = fg.terms; }
    }
    bool ok = verify_tensor(best_t, 2 * m, 2 * m, 4 * m, [&](int i, int j) -> uint64_t {
        int ri = i / m, bi = i % m;
        int rj = j / m, bj = j % m;
        return ((uint64_t)gf_mul(1 << bi, 1 << bj, m, poly)) << ((2 * ri + rj) * m);
    });
    cout << "[" << name << "] 2x2 outer GF(2^" << m << "): start=" << init.size()
         << " -> BEST=" << global_best << " (4*bil=" << (m==2?12:(m==3?24:36)) << "), verified=" << ok << endl;
}

// Test 3: 1x2 shared-operand (a*x, a*y) in GF(8) & GF(16) & GF(64)
void test_shared1x2(const string& name, int m, int poly, int trials, int steps) {
    vector<Term64> init;
    for (int j = 0; j < 2; j++) {
        auto s = schoolbook_gf(m, poly, 0, j * m, j * m);
        init.insert(init.end(), s.begin(), s.end());
    }
    int global_best = (int)init.size();
    vector<Term64> best_t = init;
    for (int tr = 0; tr < trials; tr++) {
        FlipGraph fg(init, 77777ULL * tr + 42 + m * 13);
        int b = fg.run(steps, 2000, global_best + 2);
        if (b < global_best) { global_best = b; best_t = fg.terms; }
    }
    bool ok = verify_tensor(best_t, m, 2 * m, 2 * m, [&](int i, int j) -> uint64_t {
        int rj = j / m, bj = j % m;
        return ((uint64_t)gf_mul(1 << i, 1 << bj, m, poly)) << (rj * m);
    });
    cout << "[" << name << "] 1x2 shared GF(2^" << m << "): start=" << init.size()
         << " -> BEST=" << global_best << " (2*bil=" << (m==3?12:(m==4?18:30)) << "), verified=" << ok << endl;
}

// Test 4: GF(64) multiplication (bilinear check from schoolbook 36 -> 15 or <15?)
void test_gf64_mul(int trials, int steps) {
    auto init = schoolbook_gf(6, 0b1000011); // x^6 + x + 1
    int global_best = (int)init.size();
    vector<Term64> best_t = init;
    for (int tr = 0; tr < trials; tr++) {
        FlipGraph fg(init, 88888ULL * tr + 7);
        int b = fg.run(steps, 2500, global_best + 2);
        if (b < global_best) { global_best = b; best_t = fg.terms; }
    }
    bool ok = verify_tensor(best_t, 6, 6, 6, [&](int i, int j) -> uint64_t {
        return (uint64_t)gf_mul(1 << i, 1 << j, 6, 0b1000011);
    });
    cout << "[GF64_mul] start=36 -> BEST=" << global_best << ", verified=" << ok << endl;
}

int main() {
    cout << "=== C++20 DOOR #1 BILINEAR FLIP-GRAPH BREAKTHROUGH SWEEP ===" << endl;
    test_inner_product("IP2_GF8",  3, 0b1011,  2, 20, 40000);
    test_inner_product("IP3_GF8",  3, 0b1011,  3, 15, 50000);
    test_inner_product("IP2_GF16", 4, 0b10011, 2, 20, 60000);
    test_outer2x2("OUT2x2_GF4",  2, 0b111,   10, 20000);
    test_outer2x2("OUT2x2_GF8",  3, 0b1011,  20, 60000);
    test_outer2x2("OUT2x2_GF16", 4, 0b10011, 15, 80000);
    test_shared1x2("SH1x2_GF8",  3, 0b1011,  15, 40000);
    test_shared1x2("SH1x2_GF16", 4, 0b10011, 15, 60000);
    test_gf64_mul(15, 60000);
    return 0;
}
