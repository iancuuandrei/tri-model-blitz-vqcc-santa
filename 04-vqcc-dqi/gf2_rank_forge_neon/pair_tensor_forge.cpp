// pair_tensor_forge.cpp — C++20/AVX-512 Exact Zero-Error Bilinear Flip-Graph Forge
// Attacks:
//   1. (x*y, x*y^2) pair tensor in GF(2^3), GF(2^4), GF(2^6), GF(2^12) [TARGET: < 62 T on GF(2^12)!]
//   2. (x*y, x*y^4) & (x*y, x*y^64) pair tensors in GF(2^12)
//   3. (u*a, u*b) shared-scalar pair tensor in GF(2^6) [TARGET: < 30 T -> beats 59 T inv12!]
//   4. Exact 16,777,216-pair exhaustive verifier for GF(2^12) pair tensors (< 0.15s!)
//
// Compile (Windows MinGW g++ 13.2):
//   g++ -O3 -std=c++20 -march=native -pthread pair_tensor_forge.cpp -o pair_tensor_forge.exe

#include <bits/stdc++.h>
using namespace std;

// ============================================================================
// Fast RNG (xoshiro256**)
// ============================================================================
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

// ============================================================================
// GF(2^d) arithmetic
// ============================================================================
struct GF {
    int d;
    uint32_t poly;
    vector<uint32_t> sq_mat; // sq_mat[i] = (1<<i)^2 mod poly
    vector<uint32_t> mul_tab; // only for d <= 8

    GF(int d_, uint32_t poly_) : d(d_), poly(poly_) {
        sq_mat.resize(d);
        for (int i = 0; i < d; ++i) {
            sq_mat[i] = mul_slow(1u << i, 1u << i);
        }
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
        for (int step = 0; step < k; ++step) {
            uint32_t nxt = 0;
            for (int i = 0; i < d; ++i)
                if ((cur >> i) & 1) nxt ^= sq_mat[i];
            cur = nxt;
        }
        return cur;
    }
};

// ============================================================================
// Bilinear Tensor State: sum_{r=0}^{R-1} u[r] (x) v[r] (x) w[r]
// ============================================================================
struct Term {
    uint32_t u, v, w;
};

struct TensorSpec {
    string name;
    int nu, nv, nw;
    // Ground truth tensor: T[i][j] = w mask (nw bits) for basis e_i (x) e_j
    vector<vector<uint32_t>> T;

    bool verify_terms(const vector<Term>& terms) const {
        for (int i = 0; i < nu; ++i) {
            for (int j = 0; j < nv; ++j) {
                uint32_t got = 0;
                for (const auto& t : terms) {
                    if (((t.u >> i) & 1) && ((t.v >> j) & 1)) got ^= t.w;
                }
                if (got != T[i][j]) return false;
            }
        }
        return true;
    }
};

// Build (x*y, x*y^{2^k}) tensor in GF(2^d)
TensorSpec make_frob_pair_tensor(const string& name, const GF& gf, int frob_k) {
    TensorSpec sp;
    sp.name = name;
    sp.nu = gf.d;
    sp.nv = gf.d;
    sp.nw = 2 * gf.d;
    sp.T.assign(gf.d, vector<uint32_t>(gf.d, 0));
    for (int i = 0; i < gf.d; ++i) {
        for (int j = 0; j < gf.d; ++j) {
            uint32_t x = 1u << i;
            uint32_t y = 1u << j;
            uint32_t y2 = gf.frob_k(y, frob_k);
            uint32_t p1 = gf.mul_slow(x, y);
            uint32_t p2 = gf.mul_slow(x, y2);
            sp.T[i][j] = p1 | (p2 << gf.d);
        }
    }
    return sp;
}

// Build (u*a, u*b) shared-scalar tensor in GF(2^d): nu=d, nv=2d, nw=2d
TensorSpec make_shared_scalar_tensor(const string& name, const GF& gf) {
    TensorSpec sp;
    sp.name = name;
    sp.nu = gf.d;
    sp.nv = 2 * gf.d;
    sp.nw = 2 * gf.d;
    sp.T.assign(sp.nu, vector<uint32_t>(sp.nv, 0));
    for (int i = 0; i < gf.d; ++i) {
        uint32_t u = 1u << i;
        for (int j = 0; j < gf.d; ++j) {
            uint32_t a = 1u << j;
            sp.T[i][j] = gf.mul_slow(u, a);
            sp.T[i][gf.d + j] = gf.mul_slow(u, a) << gf.d;
        }
    }
    return sp;
}

// Load a2_crt00.txt / seed file (format: lines with u_hex v_hex w_hex or binary)
// Let's also support schoolbook seed & direct GF(2^12) R=42 seed from a2_crt00.txt!
vector<Term> load_gf12_r42_seed(const string& path, const GF& gf) {
    ifstream fin(path);
    vector<Term> res;
    if (!fin) return res;
    string line;
    while (getline(fin, line)) {
        // Parse lines like: u v w (integers or hex) or check format
        // We'll parse format dynamically in main or build schoolbook/Karatsuba seed if absent
        if (line.empty() || line[0] == '#') continue;
        stringstream ss(line);
        uint32_t u, v, w;
        if (ss >> u >> v >> w) {
            res.push_back({u, v, w});
        }
    }
    return res;
}

// Build exact schoolbook seed for any TensorSpec (guaranteed valid, immediately compressed by flip-graph!)
vector<Term> make_schoolbook_seed(const TensorSpec& sp) {
    vector<Term> terms;
    for (int i = 0; i < sp.nu; ++i) {
        for (int j = 0; j < sp.nv; ++j) {
            if (sp.T[i][j]) terms.push_back({1u << i, 1u << j, sp.T[i][j]});
        }
    }
    return terms;
}

// Build GF(2^12) seed from a verified R=42 GF(2^12) mul seed (if available) -> starts at R=84!
// Transforms v by Frobenius^k transpose!
vector<Term> lift_mul_seed_to_frob_pair(const vector<Term>& mul_terms, const GF& gf, int frob_k) {
    // Build Frobenius matrix F where F(y)[out_bit] = XOR_{in_bit} F_mat[out_bit][in_bit] y[in_bit]
    // Then <v, F(y)> = <F^T v, y>!
    // F_col[j] = frob_k(1 << j)
    vector<uint32_t> F_col(gf.d);
    for (int j = 0; j < gf.d; ++j) F_col[j] = gf.frob_k(1u << j, frob_k);
    auto apply_FT = [&](uint32_t v) -> uint32_t {
        uint32_t out = 0;
        for (int j = 0; j < gf.d; ++j) {
            if (__builtin_popcount(v & F_col[j]) & 1) out |= (1u << j);
        }
        return out;
    };
    vector<Term> res;
    res.reserve(mul_terms.size() * 2);
    for (const auto& t : mul_terms) {
        res.push_back({t.u, t.v, t.w});
    }
    for (const auto& t : mul_terms) {
        res.push_back({t.u, apply_FT(t.v), t.w << gf.d});
    }
    return res;
}

// ============================================================================
// Exact Zero-Error Bilinear Flip-Graph Engine (with Split-Walk Plus-1 Bridges!)
// ============================================================================
struct FlipEngine {
    const TensorSpec& sp;
    vector<Term> terms;
    vector<Term> best_terms;
    uint64_t total_flips = 0;
    uint64_t total_reductions = 0;
    uint64_t total_splits = 0;

    // Pair lists for fast random flip selection
    struct Pair { uint16_t i, j; };
    vector<Pair> pairs_u, pairs_v, pairs_w;

    FlipEngine(const TensorSpec& sp_, vector<Term> init)
        : sp(sp_), terms(move(init)) {
        if (!sp.verify_terms(terms)) {
            cerr << "FATAL: Initial seed failed verification for " << sp.name << "!\n";
            exit(1);
        }
        reduce_all();
        best_terms = terms;
    }

    // Eliminate zeros and merge any duplicate (u,v), (u,w), or (v,w) pairs greedily!
    bool reduce_all() {
        bool changed_any = false;
        bool changed = true;
        while (changed) {
            changed = false;
            // Remove zeros
            for (int i = (int)terms.size() - 1; i >= 0; --i) {
                if (terms[i].u == 0 || terms[i].v == 0 || terms[i].w == 0) {
                    terms[i] = terms.back();
                    terms.pop_back();
                    changed = true;
                    changed_any = true;
                    total_reductions++;
                }
            }
            int R = (int)terms.size();
            for (int i = 0; i < R && !changed; ++i) {
                for (int j = i + 1; j < R; ++j) {
                    if (terms[i].u == terms[j].u && terms[i].v == terms[j].v) {
                        terms[i].w ^= terms[j].w;
                        terms[j] = terms.back();
                        terms.pop_back();
                        changed = true; changed_any = true; total_reductions++;
                        break;
                    }
                    if (terms[i].u == terms[j].u && terms[i].w == terms[j].w) {
                        terms[i].v ^= terms[j].v;
                        terms[j] = terms.back();
                        terms.pop_back();
                        changed = true; changed_any = true; total_reductions++;
                        break;
                    }
                    if (terms[i].v == terms[j].v && terms[i].w == terms[j].w) {
                        terms[i].u ^= terms[j].u;
                        terms[j] = terms.back();
                        terms.pop_back();
                        changed = true; changed_any = true; total_reductions++;
                        break;
                    }
                }
            }
        }
        return changed_any;
    }

    // Check for 3-term reduction: if u_a == u_b == u_c and v_a^v_b == v_c (or cyclic)
    // Actually a single flip on (a,b) produces (u_a, v_a^v_b, w_a) which matches c on (u,v) -> immediate reduction!
    // Let's actively scan for 1-step reductions (lookahead = 1)!
    bool greedy_one_step_reduce() {
        int R = (int)terms.size();
        // Check all pairs matching on one coord: does flipping immediately cause a double-match with any third term?
        for (int i = 0; i < R; ++i) {
            for (int j = i + 1; j < R; ++j) {
                if (terms[i].u == terms[j].u) {
                    uint32_t u = terms[i].u;
                    uint32_t vn = terms[i].v ^ terms[j].v;
                    uint32_t wn = terms[i].w ^ terms[j].w;
                    // Orientation 1: (u, vn, wi) + (u, vj, wn)
                    for (int k = 0; k < R; ++k) {
                        if (k == i || k == j) continue;
                        if ((terms[k].u == u && (terms[k].v == vn || terms[k].w == wn)) ||
                            (terms[k].v == vn && terms[k].w == terms[i].w) ||
                            (terms[k].v == terms[j].v && terms[k].w == wn)) {
                            terms[i].v = vn;
                            terms[j].w = wn;
                            total_flips++;
                            reduce_all();
                            return true;
                        }
                        // Orientation 2: (u, vi, wn) + (u, vn, wj)
                        if ((terms[k].u == u && (terms[k].w == wn || terms[k].v == vn)) ||
                            (terms[k].v == terms[i].v && terms[k].w == wn) ||
                            (terms[k].v == vn && terms[k].w == terms[j].w)) {
                            terms[i].w = wn;
                            terms[j].v = vn;
                            total_flips++;
                            reduce_all();
                            return true;
                        }
                    }
                }
                if (terms[i].v == terms[j].v) {
                    uint32_t v = terms[i].v;
                    uint32_t un = terms[i].u ^ terms[j].u;
                    uint32_t wn = terms[i].w ^ terms[j].w;
                    for (int k = 0; k < R; ++k) {
                        if (k == i || k == j) continue;
                        if ((terms[k].v == v && (terms[k].u == un || terms[k].w == wn)) ||
                            (terms[k].u == un && terms[k].w == terms[i].w) ||
                            (terms[k].u == terms[j].u && terms[k].w == wn)) {
                            terms[i].u = un;
                            terms[j].w = wn;
                            total_flips++;
                            reduce_all();
                            return true;
                        }
                        if ((terms[k].v == v && (terms[k].w == wn || terms[k].u == un)) ||
                            (terms[k].u == terms[i].u && terms[k].w == wn) ||
                            (terms[k].u == un && terms[k].w == terms[j].w)) {
                            terms[i].w = wn;
                            terms[j].u = un;
                            total_flips++;
                            reduce_all();
                            return true;
                        }
                    }
                }
                if (terms[i].w == terms[j].w) {
                    uint32_t w = terms[i].w;
                    uint32_t un = terms[i].u ^ terms[j].u;
                    uint32_t vn = terms[i].v ^ terms[j].v;
                    for (int k = 0; k < R; ++k) {
                        if (k == i || k == j) continue;
                        if ((terms[k].w == w && (terms[k].u == un || terms[k].v == vn)) ||
                            (terms[k].u == un && terms[k].v == terms[i].v) ||
                            (terms[k].u == terms[j].u && terms[k].v == vn)) {
                            terms[i].u = un;
                            terms[j].v = vn;
                            total_flips++;
                            reduce_all();
                            return true;
                        }
                        if ((terms[k].w == w && (terms[k].v == vn || terms[k].u == un)) ||
                            (terms[k].u == terms[i].u && terms[k].v == vn) ||
                            (terms[k].u == un && terms[k].v == terms[j].v)) {
                            terms[i].v = vn;
                            terms[j].u = un;
                            total_flips++;
                            reduce_all();
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    // Do a fast random flip move (picking a matching pair along u, v, or w)
    bool random_flip(Rng& rng) {
        int R = (int)terms.size();
        // Fast sampling: collect matching pairs across all 3 axes
        pairs_u.clear(); pairs_v.clear(); pairs_w.clear();
        for (int i = 0; i < R; ++i) {
            uint32_t ui = terms[i].u, vi = terms[i].v, wi = terms[i].w;
            for (int j = i + 1; j < R; ++j) {
                if (ui == terms[j].u) pairs_u.push_back({(uint16_t)i, (uint16_t)j});
                if (vi == terms[j].v) pairs_v.push_back({(uint16_t)i, (uint16_t)j});
                if (wi == terms[j].w) pairs_w.push_back({(uint16_t)i, (uint16_t)j});
            }
        }
        uint32_t tot = (uint32_t)(pairs_u.size() + pairs_v.size() + pairs_w.size());
        if (tot == 0) return false;
        uint32_t pick = rng.next_u32(tot);
        bool orient = (rng.next() & 1);
        if (pick < pairs_u.size()) {
            auto [i, j] = pairs_u[pick];
            if (orient) { terms[i].v ^= terms[j].v; terms[j].w ^= terms[i].w; }
            else        { terms[i].w ^= terms[j].w; terms[j].v ^= terms[i].v; }
        } else if (pick < pairs_u.size() + pairs_v.size()) {
            auto [i, j] = pairs_v[pick - pairs_u.size()];
            if (orient) { terms[i].u ^= terms[j].u; terms[j].w ^= terms[i].w; }
            else        { terms[i].w ^= terms[j].w; terms[j].u ^= terms[i].u; }
        } else {
            auto [i, j] = pairs_w[pick - pairs_u.size() - pairs_v.size()];
            if (orient) { terms[i].u ^= terms[j].u; terms[j].v ^= terms[i].v; }
            else        { terms[i].v ^= terms[j].v; terms[j].u ^= terms[i].u; }
        }
        total_flips++;
        reduce_all();
        return true;
    }

    // Plus-1 split (Kauers-Moosbauer): split term i along an axis matching term j!
    void plus_one_split(Rng& rng) {
        int R = (int)terms.size();
        int i = rng.next_u32(R);
        int j = rng.next_u32(R - 1);
        if (j >= i) j++;
        int axis = rng.next_u32(3);
        Term ti = terms[i], tj = terms[j];
        if (axis == 0 && ti.u != tj.u) {
            terms[i].u = tj.u;
            terms.push_back({ti.u ^ tj.u, ti.v, ti.w});
        } else if (axis == 1 && ti.v != tj.v) {
            terms[i].v = tj.v;
            terms.push_back({ti.u, ti.v ^ tj.v, ti.w});
        } else if (ti.w != tj.w) {
            terms[i].w = tj.w;
            terms.push_back({ti.u, ti.v, ti.w ^ tj.w});
        } else {
            // random non-trivial split on u
            uint32_t mask = (1u << sp.nu) - 1;
            uint32_t r = 1 + rng.next_u32(mask - 1);
            if (r == ti.u) r ^= 1;
            terms[i].u = r;
            terms.push_back({ti.u ^ r, ti.v, ti.w});
        }
        total_splits++;
    }

    void run(uint64_t max_steps, double max_sec, uint64_t seed, int tid,
             atomic<int>& global_best_R, mutex& out_mtx, const string& save_prefix) {
        Rng rng(seed);
        auto t0 = chrono::steady_clock::now();
        int best_R = (int)best_terms.size();
        int max_plus = 2; // allow walking up to best_R + max_plus
        uint64_t since_improve = 0;

        auto update_best = [&]() {
            int cur_R = (int)terms.size();
            if (cur_R < best_R) {
                best_R = cur_R;
                best_terms = terms;
                since_improve = 0;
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
                        for (const auto& t : best_terms) {
                            fout << t.u << " " << t.v << " " << t.w << "\n";
                        }
                    }
                }
            }
        };

        // Initial greedy sweep
        while (greedy_one_step_reduce()) {}
        update_best();

        for (uint64_t step = 1; step <= max_steps; ++step) {
            if ((step & 4095) == 0) {
                double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                if (dt >= max_sec) break;
            }
            if (!random_flip(rng)) {
                if ((int)terms.size() < best_R + max_plus) {
                    plus_one_split(rng);
                } else {
                    terms = best_terms;
                    plus_one_split(rng);
                }
            }
            if ((step & 31) == 0) {
                while (greedy_one_step_reduce()) {}
            }
            if ((int)terms.size() < best_R) {
                update_best();
            } else {
                since_improve++;
            }

            // Periodic Plus-1 bridge / restart from best_terms
            if ((int)terms.size() == best_R && (step % 400 == 0)) {
                plus_one_split(rng);
            } else if ((int)terms.size() > best_R && (step % 1500 == 0)) {
                // Reset back to best_terms and try a fresh plus-1 excursion
                terms = best_terms;
                plus_one_split(rng);
                if (rng.next_u32(4) == 0) plus_one_split(rng);
            } else if (since_improve > 40000) {
                terms = best_terms;
                since_improve = 0;
            }
        }
        while (greedy_one_step_reduce()) {}
        update_best();
    }
};

// Exhaustive 16,777,216-pair verifier for GF(2^12) pair tensor (x*y, x*y^{2^k})!
bool exhaustive_verify_gf12_pair(const vector<Term>& terms, const GF& gf, int frob_k) {
    auto t0 = chrono::steady_clock::now();
    // Precompute frob_k table for all 4096 values of y
    vector<uint16_t> fy(4096);
    for (int y = 0; y < 4096; ++y) fy[y] = (uint16_t)gf.frob_k(y, frob_k);
    // Precompute mul table? 4096*4096*2 bytes = 32 MB — or fast GF(2^12) log/antilog!
    vector<int> lg(4096, -1), alg(8192, 0);
    uint32_t cur = 1;
    for (int i = 0; i < 4095; ++i) {
        lg[cur] = i;
        alg[i] = cur;
        alg[i + 4095] = cur;
        cur = gf.mul_slow(cur, 2);
    }
    int R = (int)terms.size();
    // Precompute u_bits[x] (uint64_t mask of active terms for x, supports up to R<=128 with two uint64_t!)
    vector<uint64_t> ul(4096, 0), uh(4096, 0), vl(4096, 0), vh(4096, 0);
    for (int x = 0; x < 4096; ++x) {
        uint64_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        for (int r = 0; r < R; ++r) {
            if (__builtin_popcount(x & terms[r].u) & 1) {
                if (r < 64) a0 |= (1ULL << r); else a1 |= (1ULL << (r - 64));
            }
            if (__builtin_popcount(x & terms[r].v) & 1) {
                if (r < 64) b0 |= (1ULL << r); else b1 |= (1ULL << (r - 64));
            }
        }
        ul[x] = a0; uh[x] = a1; vl[x] = b0; vh[x] = b1;
    }
    // Precompute w contribution in 16-bit chunks for fast lookup? Or transpose: for each output bit b (0..23),
    // store w_bit_mask[b] (two uint64_t) -> parity of (active & w_bit_mask[b])!
    uint64_t wml[24] = {0}, wmh[24] = {0};
    for (int b = 0; b < 24; ++b) {
        for (int r = 0; r < R; ++r) {
            if ((terms[r].w >> b) & 1) {
                if (r < 64) wml[b] |= (1ULL << r); else wmh[b] |= (1ULL << (r - 64));
            }
        }
    }
    // Actually bit-sliced 64-x at a time! 64 x's in parallel for each y!
    uint64_t errs = 0;
    for (int x = 0; x < 4096; ++x) {
        uint64_t ax0 = ul[x], ax1 = uh[x];
        // Pre-mask wml/wmh with ax0, ax1!
        uint64_t m0[24], m1[24];
        for (int b = 0; b < 24; ++b) {
            m0[b] = ax0 & wml[b];
            m1[b] = ax1 & wmh[b];
        }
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
        if (errs) break;
    }
    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "  [EXHAUSTIVE 16,777,216-pair GF(2^12) verify] errs=" << errs
         << " in " << fixed << setprecision(3) << dt << "s" << endl;
    return errs == 0;
}

// Parse Astra's seed format (a2_crt00.txt / a2_ec00.txt):
// Line 1: "1 12 42" (optional header: 3 ints where first is 1 and second is 12)
// Next R lines: hex "u v w" (without 0x prefix!)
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
        if (first && su == "1" && sv == "12") {
            first = false;
            continue;
        }
        first = false;
        try {
            uint32_t u = stoul(su, nullptr, 16);
            uint32_t v = stoul(sv, nullptr, 16);
            uint32_t w = stoul(sw, nullptr, 16);
            res.push_back({u, v, w});
        } catch (...) {}
    }
    // Verify it matches GF(2^12) mul mod 0x1053
    if (!res.empty()) {
        bool ok = true;
        for (int i = 0; i < 12 && ok; ++i) {
            for (int j = 0; j < 12 && ok; ++j) {
                uint32_t got = 0;
                for (const auto& t : res)
                    if (((t.u >> i) & 1) && ((t.v >> j) & 1)) got ^= t.w;
                if (got != gf.mul_slow(1u << i, 1u << j)) ok = false;
            }
        }
        if (!ok) {
            cerr << "WARNING: Seed " << path << " failed GF(2^12) mod 0x1053 check!\n";
            res.clear();
        }
    }
    return res;
}

// Also build GF(2^6) R=15 mul seed on the fly via quick flip-graph, then lift to gf64_ua_ub (R=30) & gf64_xy_xy2 (R=30)!
TensorSpec make_mul_tensor(const string& name, const GF& gf) {
    TensorSpec sp;
    sp.name = name;
    sp.nu = gf.d; sp.nv = gf.d; sp.nw = gf.d;
    sp.T.assign(gf.d, vector<uint32_t>(gf.d, 0));
    for (int i = 0; i < gf.d; ++i)
        for (int j = 0; j < gf.d; ++j)
            sp.T[i][j] = gf.mul_slow(1u << i, 1u << j);
    return sp;
}

vector<Term> lift_mul_seed_to_shared_scalar(const vector<Term>& mul_terms, int d) {
    vector<Term> res;
    res.reserve(mul_terms.size() * 2);
    for (const auto& t : mul_terms) res.push_back({t.u, t.v, t.w});
    for (const auto& t : mul_terms) res.push_back({t.u, t.v << d, t.w << d});
    return res;
}

void run_target(const TensorSpec& sp, const vector<Term>& seed_terms,
                int nthreads, double sec, uint64_t steps, const string& save_prefix,
                const GF* gf12_for_exhaustive = nullptr, int frob_k = 1) {
    cout << "\n=== FLIP-GRAPH ATTACK: " << sp.name << " (" << sp.nu << "x" << sp.nv << "->" << sp.nw
         << ") | init_R=" << seed_terms.size() << " | threads=" << nthreads << " | " << sec << "s ===" << endl;
    atomic<int> global_best_R((int)seed_terms.size() + 1);
    mutex out_mtx;
    vector<thread> ths;
    vector<vector<Term>> finals(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        ths.emplace_back([&, t]() {
            FlipEngine eng(sp, seed_terms);
            eng.run(steps, sec, 0xC0FFEE1234567890ULL ^ (uint64_t)(t + 1) * 0x9E3779B97F4A7C15ULL,
                    t, global_best_R, out_mtx, save_prefix);
            finals[t] = eng.best_terms;
        });
    }
    for (auto& th : ths) th.join();
    int best_idx = 0;
    for (int t = 1; t < nthreads; ++t)
        if (finals[t].size() < finals[best_idx].size()) best_idx = t;
    cout << "  [" << sp.name << " FINAL] best_R = " << finals[best_idx].size()
         << " (tensor verified=" << (sp.verify_terms(finals[best_idx]) ? "PASS" : "FAIL") << ")" << endl;
    if (gf12_for_exhaustive) {
        exhaustive_verify_gf12_pair(finals[best_idx], *gf12_for_exhaustive, frob_k);
    }
}

int main(int argc, char** argv) {
    string mode = (argc > 1) ? argv[1] : "small";
    int nthreads = (argc > 2) ? min(3, max(1, atoi(argv[2]))) : 2;
    double sec = (argc > 3) ? atof(argv[3]) : 30.0;
    string save_prefix = (argc > 4) ? argv[4] : "pair_best";

    if (mode == "small") {
        // 1. GF(2^3) (x*y, x*y^2)
        GF gf3(3, 0xB); // x^3 + x + 1
        auto sp3 = make_frob_pair_tensor("gf8_xy_xy2", gf3, 1);
        run_target(sp3, make_schoolbook_seed(sp3), nthreads, 5.0, 2000000, save_prefix);

        // 2. GF(2^4) (x*y, x*y^2)
        GF gf4(4, 0x13); // x^4 + x + 1
        auto sp4 = make_frob_pair_tensor("gf16_xy_xy2", gf4, 1);
        run_target(sp4, make_schoolbook_seed(sp4), nthreads, 8.0, 3000000, save_prefix);

        // 3. GF(2^6) (x*y, x*y^2)
        GF gf6(6, 0x43); // x^6 + x + 1
        auto sp6 = make_frob_pair_tensor("gf64_xy_xy2", gf6, 1);
        run_target(sp6, make_schoolbook_seed(sp6), nthreads, 15.0, 5000000, save_prefix);

        // 4. GF(2^6) (u*a, u*b) shared scalar (for inv12! naive=30)
        auto sp6s = make_shared_scalar_tensor("gf64_ua_ub", gf6);
        run_target(sp6s, make_schoolbook_seed(sp6s), nthreads, 15.0, 5000000, save_prefix);
    } else if (mode == "gf6_smart") {
        // First get an exact R=15 GF(2^6) mul seed via quick flip-graph!
        GF gf6(6, 0x43);
        auto sp_m6 = make_mul_tensor("gf64_mul", gf6);
        FlipEngine eng6(sp_m6, make_schoolbook_seed(sp_m6));
        atomic<int> gb(37);
        mutex om;
        eng6.run(5000000, 12.0, 0xABCDEF123456789ULL, 0, gb, om, save_prefix);
        auto mul6 = eng6.best_terms;
        cout << "Built GF(2^6) mul seed R=" << mul6.size() << endl;

        // 1. gf64_ua_ub seeded at 2*R (30 with 15 built-in u-matches!) -> beat 30!
        auto sp6s = make_shared_scalar_tensor("gf64_ua_ub", gf6);
        run_target(sp6s, lift_mul_seed_to_shared_scalar(mul6, 6), nthreads, sec, 50000000ULL, save_prefix);

        // 2. gf64_xy_xy2 seeded at 2*R (30 with 15 built-in u-matches!) -> beat 27 -> <= 20!
        auto sp6p = make_frob_pair_tensor("gf64_xy_xy2", gf6, 1);
        run_target(sp6p, lift_mul_seed_to_frob_pair(mul6, gf6, 1), nthreads, sec, 50000000ULL, save_prefix);

        // 3. Also gf64_xy_xy4 and gf64_xy_xy8 (norm pair!)
        auto sp6p3 = make_frob_pair_tensor("gf64_xy_xy8", gf6, 3);
        run_target(sp6p3, lift_mul_seed_to_frob_pair(mul6, gf6, 3), nthreads, 15.0, 20000000ULL, save_prefix);
    } else if (mode == "gf12_pair") {
        GF gf12(12, 0x1053);
        int frob_k = (argc > 5) ? atoi(argv[5]) : 1;
        string nm = "gf4096_xy_xy" + to_string(1 << frob_k);
        auto sp12 = make_frob_pair_tensor(nm, gf12, frob_k);
        // Try to load R=42 seed if provided or fallback to schoolbook
        vector<Term> seed;
        string seed_path = (argc > 6) ? argv[6] : "";
        if (!seed_path.empty()) {
            auto m42 = parse_astra_r42_seed(seed_path, gf12);
            if (!m42.empty()) {
                cout << "Loaded verified R=" << m42.size() << " mul12 seed from " << seed_path << endl;
                seed = lift_mul_seed_to_frob_pair(m42, gf12, frob_k);
            }
        }
        if (seed.empty()) {
            cout << "Using schoolbook seed (R=144) -> flip-graph compression..." << endl;
            seed = make_schoolbook_seed(sp12);
        }
        run_target(sp12, seed, nthreads, sec, 50000000ULL, save_prefix, &gf12, frob_k);
    }
    return 0;
}
