// SPDX-License-Identifier: Apache-2.0
// Fast C++20 Flip-Graph + Plus-Move + 3-Mode Reduction Optimizer for
// the GF(2^12) bilinear tensor T(x, y) = (x*y, x*y^2) over GF(2).
// Target: beat rank 62 (minorcircuit_22187.json); every -1 rank saves ~780 Toffolis in DQI!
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
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

static constexpr u32 MOD12 = 0x1053;

static inline u32 kmul(u32 a, u32 b) {
    u32 r = 0;
    while (b) {
        if (b & 1) r ^= a;
        b >>= 1;
        a <<= 1;
        if (a >> 12) a ^= MOD12;
    }
    return r;
}

static inline u32 ksq(u32 a) { return kmul(a, a); }

struct Triple {
    u16 a; // 12 bits (x linear form)
    u16 b; // 12 bits (y linear form)
    u32 c; // 24 bits (lo12 = x*y, hi12 = x*y^2)
};

static u32 TARGET[12][12];

static void init_target() {
    for (int i = 0; i < 12; i++) {
        for (int j = 0; j < 12; j++) {
            u32 x = 1u << i, y = 1u << j;
            TARGET[i][j] = kmul(x, y) | (kmul(x, ksq(y)) << 12);
        }
    }
}

static bool verify_scheme(const std::vector<Triple> &ts) {
    u32 acc[12][12] = {};
    for (const auto &t : ts) {
        if (!t.a || !t.b || !t.c) return false;
        u32 a = t.a, b = t.b, c = t.c;
        for (int i = 0; i < 12; i++) {
            if ((a >> i) & 1) {
                for (int j = 0; j < 12; j++) {
                    if ((b >> j) & 1) acc[i][j] ^= c;
                }
            }
        }
    }
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++)
            if (acc[i][j] != TARGET[i][j]) return false;
    return true;
}

// Fast cleanup: remove zeros and merge duplicate (a,b), (a,c), (b,c) pairs until fixpoint.
static bool cleanup(std::vector<Triple> &ts) {
    bool changed = false;
    bool loop = true;
    while (loop) {
        loop = false;
        // Remove zeros
        size_t w = 0;
        for (size_t i = 0; i < ts.size(); i++) {
            if (ts[i].a && ts[i].b && ts[i].c) ts[w++] = ts[i];
            else { changed = true; loop = true; }
        }
        ts.resize(w);
        size_t n = ts.size();
        for (size_t i = 0; i < n && !loop; i++) {
            for (size_t j = i + 1; j < n; j++) {
                if (ts[i].a == ts[j].a && ts[i].b == ts[j].b) {
                    ts[i].c ^= ts[j].c;
                    ts[j] = ts.back(); ts.pop_back();
                    changed = true; loop = true; break;
                }
                if (ts[i].a == ts[j].a && ts[i].c == ts[j].c) {
                    ts[i].b ^= ts[j].b;
                    ts[j] = ts.back(); ts.pop_back();
                    changed = true; loop = true; break;
                }
                if (ts[i].b == ts[j].b && ts[i].c == ts[j].c) {
                    ts[i].a ^= ts[j].a;
                    ts[j] = ts.back(); ts.pop_back();
                    changed = true; loop = true; break;
                }
            }
        }
    }
    return changed;
}

// Check linear dependence among {a_i (x) b_i} in F2^144; if dependent, reduce rank by >= 1!
struct Bit144 {
    u64 w[3] = {0, 0, 0};
    void set(int idx) { w[idx >> 6] |= 1ULL << (idx & 63); }
    int msb() const {
        for (int k = 2; k >= 0; k--) if (w[k]) return (k << 6) + (63 - __builtin_clzll(w[k]));
        return -1;
    }
    void xor_with(const Bit144 &o) { w[0] ^= o.w[0]; w[1] ^= o.w[1]; w[2] ^= o.w[2]; }
};

struct Bit288 {
    u64 w[5] = {0, 0, 0, 0, 0};
    void set(int idx) { w[idx >> 6] |= 1ULL << (idx & 63); }
    int msb() const {
        for (int k = 4; k >= 0; k--) if (w[k]) return (k << 6) + (63 - __builtin_clzll(w[k]));
        return -1;
    }
    void xor_with(const Bit288 &o) {
        w[0] ^= o.w[0]; w[1] ^= o.w[1]; w[2] ^= o.w[2]; w[3] ^= o.w[3]; w[4] ^= o.w[4];
    }
};

// Mode 0: eliminate linear dependence in a (x) b (updates c)
static bool linear_reduce_ab(std::vector<Triple> &ts) {
    size_t n = ts.size();
    if (n > 120) return false;
    int piv_idx[144];
    std::memset(piv_idx, -1, sizeof(piv_idx));
    std::vector<Bit144> basis_v;
    std::vector<std::array<u64, 2>> basis_comb;
    for (size_t i = 0; i < n; i++) {
        Bit144 v;
        u32 a = ts[i].a, b = ts[i].b;
        for (int r = 0; r < 12; r++) {
            if ((a >> r) & 1) {
                for (int c = 0; c < 12; c++)
                    if ((b >> c) & 1) v.set(r * 12 + c);
            }
        }
        std::array<u64, 2> comb = {0, 0};
        comb[i >> 6] |= 1ULL << (i & 63);
        while (true) {
            int p = v.msb();
            if (p < 0) {
                // Dependent! ts[i]'s outer product = XOR of other ts[k] in comb.
                u32 ci = ts[i].c;
                for (size_t k = 0; k < n; k++) {
                    if (k != i && ((comb[k >> 6] >> (k & 63)) & 1)) {
                        ts[k].c ^= ci;
                    }
                }
                ts[i] = ts.back();
                ts.pop_back();
                cleanup(ts);
                return true;
            }
            int bi = piv_idx[p];
            if (bi < 0) {
                piv_idx[p] = (int)basis_v.size();
                basis_v.push_back(v);
                basis_comb.push_back(comb);
                break;
            }
            v.xor_with(basis_v[bi]);
            comb[0] ^= basis_comb[bi][0];
            comb[1] ^= basis_comb[bi][1];
        }
    }
    return false;
}

// Mode 1 (use_a=true): eliminate linear dependence in a (x) c (updates b)
// Mode 2 (use_a=false): eliminate linear dependence in b (x) c (updates a)
static bool linear_reduce_xc(std::vector<Triple> &ts, bool use_a) {
    size_t n = ts.size();
    if (n > 120) return false;
    int piv_idx[288];
    std::memset(piv_idx, -1, sizeof(piv_idx));
    std::vector<Bit288> basis_v;
    std::vector<std::array<u64, 2>> basis_comb;
    for (size_t i = 0; i < n; i++) {
        Bit288 v;
        u32 x = use_a ? ts[i].a : ts[i].b;
        u32 c = ts[i].c;
        for (int r = 0; r < 12; r++) {
            if ((x >> r) & 1) {
                u32 m = c;
                while (m) {
                    int b = __builtin_ctz(m);
                    v.set(r * 24 + b);
                    m &= m - 1;
                }
            }
        }
        std::array<u64, 2> comb = {0, 0};
        comb[i >> 6] |= 1ULL << (i & 63);
        while (true) {
            int p = v.msb();
            if (p < 0) {
                u16 other = use_a ? ts[i].b : ts[i].a;
                for (size_t k = 0; k < n; k++) {
                    if (k != i && ((comb[k >> 6] >> (k & 63)) & 1)) {
                        if (use_a) ts[k].b ^= other;
                        else ts[k].a ^= other;
                    }
                }
                ts[i] = ts.back();
                ts.pop_back();
                cleanup(ts);
                return true;
            }
            int bi = piv_idx[p];
            if (bi < 0) {
                piv_idx[p] = (int)basis_v.size();
                basis_v.push_back(v);
                basis_comb.push_back(comb);
                break;
            }
            v.xor_with(basis_v[bi]);
            comb[0] ^= basis_comb[bi][0];
            comb[1] ^= basis_comb[bi][1];
        }
    }
    return false;
}

static bool full_reduce(std::vector<Triple> &ts) {
    bool any = cleanup(ts);
    while (true) {
        bool did = false;
        if (linear_reduce_ab(ts)) { did = true; any = true; }
        if (linear_reduce_xc(ts, true)) { did = true; any = true; }
        if (linear_reduce_xc(ts, false)) { did = true; any = true; }
        if (!did) break;
    }
    return any;
}

// Fast random flip or plus-move
struct XorShift64 {
    u64 s;
    explicit XorShift64(u64 seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    u64 next() {
        u64 x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return s = x;
    }
    size_t uniform(size_t n) { return (size_t)(next() % n); }
};

// Apply random symmetry (u*x, v*y) -> (u*v * xy, u*v^2 * xy^2) + Frobenius x->x^2, y->y^2
// Actually changing basis on (a, b, c) preserves rank identically; we can randomize seed!
static std::vector<Triple> load_terms(const std::string &path) {
    std::ifstream in(path);
    std::vector<Triple> ts;
    u32 a, b, c;
    while (in >> a >> b >> c) ts.push_back({(u16)a, (u16)b, c});
    return ts;
}

static void save_terms(const std::string &path, const std::vector<Triple> &ts) {
    std::ofstream out(path);
    out << "{\n \"rank\": " << ts.size() << ",\n \"terms\": [\n";
    for (size_t i = 0; i < ts.size(); i++) {
        out << "  [" << ts[i].a << ", " << ts[i].b << ", " << ts[i].c << "]"
            << (i + 1 < ts.size() ? "," : "") << "\n";
    }
    out << " ]\n}\n";
}

struct FlipPair { u16 i, j; uint8_t axis; }; // axis 0=a, 1=b, 2=c

int main(int argc, char **argv) {
    if (argc < 5) {
        std::cerr << "Usage: flip_xy2 <seed_txt> <out_json> <threads> <seconds> [slack]\n";
        return 1;
    }
    init_target();
    std::string seed_path = argv[1];
    std::string out_path = argv[2];
    int nthreads = std::atoi(argv[3]);
    double max_secs = std::atof(argv[4]);
    int max_slack = (argc >= 6) ? std::atoi(argv[5]) : 4;

    auto init_ts = load_terms(seed_path);
    if (!verify_scheme(init_ts)) {
        std::cerr << "FATAL: seed failed exact 144-eq verification!\n";
        return 2;
    }
    full_reduce(init_ts);
    std::cout << "Loaded seed rank=" << init_ts.size() << " (verified exact 144/144)\n" << std::flush;

    std::mutex best_mtx;
    std::vector<Triple> global_best = init_ts;
    std::atomic<int> global_rank{(int)init_ts.size()};
    std::atomic<u64> total_flips{0}, total_pluses{0}, total_linred{0};
    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](int tid) {
        XorShift64 rng(0x123456789abcdefULL ^ ((u64)(tid + 1) * 0x9e3779b97f4a7c15ULL));
        std::vector<Triple> cur;
        {
            std::lock_guard<std::mutex> lk(best_mtx);
            cur = global_best;
        }
        std::vector<FlipPair> pairs;
        pairs.reserve(512);
        u64 local_flips = 0, local_pluses = 0, local_linred = 0;
        u64 since_improve = 0;
        int target_plus_budget = 1 + (tid % max_slack);

        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= max_secs) break;

            // Find all flippable pairs
            pairs.clear();
            size_t n = cur.size();
            for (size_t i = 0; i < n; i++) {
                u16 ai = cur[i].a, bi = cur[i].b;
                u32 ci = cur[i].c;
                for (size_t j = i + 1; j < n; j++) {
                    if (ai == cur[j].a) pairs.push_back({(u16)i, (u16)j, 0});
                    if (bi == cur[j].b) pairs.push_back({(u16)i, (u16)j, 1});
                    if (ci == cur[j].c) pairs.push_back({(u16)i, (u16)j, 2});
                }
            }

            bool do_plus = pairs.empty() || (since_improve > 3500 && (int)n < global_rank.load() + target_plus_budget);
            // Also occasional small chance of plus move when plateaued
            if (!do_plus && (int)n < global_rank.load() + target_plus_budget && (rng.next() & 4095) == 0) {
                do_plus = true;
            }

            if (do_plus && n >= 2 && (int)n < global_rank.load() + max_slack + 2) {
                // Plus move on two random triples (i, j)
                size_t i = rng.uniform(n), j = rng.uniform(n - 1);
                if (j >= i) j++;
                int axis = (int)(rng.next() % 3);
                Triple ti = cur[i], tj = cur[j];
                if (axis == 0) {
                    // (a_i, b_i, c_i) + (a_j, b_j, c_j) = (a_i, b_i^b_j, c_i) + (a_i^a_j, b_j, c_j) + (a_i, b_j, c_i^c_j)
                    cur[i] = {ti.a, (u16)(ti.b ^ tj.b), ti.c};
                    cur[j] = {(u16)(ti.a ^ tj.a), tj.b, tj.c};
                    cur.push_back({ti.a, tj.b, ti.c ^ tj.c});
                } else if (axis == 1) {
                    // symmetric in b
                    cur[i] = {(u16)(ti.a ^ tj.a), ti.b, ti.c};
                    cur[j] = {tj.a, (u16)(ti.b ^ tj.b), tj.c};
                    cur.push_back({tj.a, ti.b, ti.c ^ tj.c});
                } else {
                    // symmetric in c
                    cur[i] = {(u16)(ti.a ^ tj.a), ti.b, ti.c};
                    cur[j] = {tj.a, (u16)(ti.b ^ tj.b), tj.c};
                    // Wait: verify! (ai^aj)*bi*ci + aj*(bi^bj)*cj + aj*bi*(ci^cj)?
                    // Check: ai*bi*ci + aj*bi*ci + aj*bi*cj + aj*bj*cj + aj*bi*ci + aj*bi*cj = ai*bi*ci + aj*bj*cj! EXACT!
                    // For axis 2 make shared c: (ai, bi, ci^cj) + (aj, bj, cj) + ...
                    // Specifically: (ai, bi^bj, ci) + (aj, bj, ci^cj) + (ai^aj, bj, ci)
                    // Check: ai*bi*ci + ai*bj*ci + aj*bj*ci + aj*bj*cj + ai*bj*ci + aj*bj*ci = ai*bi*ci + aj*bj*cj!
                    cur[i] = {ti.a, (u16)(ti.b ^ tj.b), ti.c};
                    cur[j] = {tj.a, tj.b, ti.c ^ tj.c};
                    cur.push_back({(u16)(ti.a ^ tj.a), tj.b, ti.c});
                }
                local_pluses++;
                cleanup(cur);
                since_improve = 0;
            } else if (!pairs.empty()) {
                // Prioritize flips that directly create a collision (lookahead over a small random sample!)
                size_t chosen = rng.uniform(pairs.size());
                // 30% of time, sample up to 8 candidate flips to see if any creates a duplicate pair!
                if ((rng.next() & 3) == 0 && pairs.size() > 1) {
                    int best_score = -1;
                    for (int s = 0; s < 8; s++) {
                        size_t idx = rng.uniform(pairs.size());
                        auto fp = pairs[idx];
                        u16 ai = cur[fp.i].a, bi = cur[fp.i].b; u32 ci = cur[fp.i].c;
                        u16 aj = cur[fp.j].a, bj = cur[fp.j].b; u32 cj = cur[fp.j].c;
                        u16 na, nb; u32 nc;
                        int sc = 0;
                        if (fp.axis == 0) {
                            nb = bi ^ bj; nc = ci ^ cj;
                            for (size_t k = 0; k < n; k++) if (k != fp.i && k != fp.j) {
                                if (cur[k].b == nb) sc += (cur[k].a == ai || cur[k].c == cj) ? 100 : 1;
                                if (cur[k].c == nc) sc += (cur[k].a == ai || cur[k].b == bi) ? 100 : 1;
                            }
                        } else if (fp.axis == 1) {
                            na = ai ^ aj; nc = ci ^ cj;
                            for (size_t k = 0; k < n; k++) if (k != fp.i && k != fp.j) {
                                if (cur[k].a == na) sc += (cur[k].b == bi || cur[k].c == ci) ? 100 : 1;
                                if (cur[k].c == nc) sc += (cur[k].b == bi || cur[k].a == aj) ? 100 : 1;
                            }
                        } else {
                            na = ai ^ aj; nb = bi ^ bj;
                            for (size_t k = 0; k < n; k++) if (k != fp.i && k != fp.j) {
                                if (cur[k].a == na) sc += (cur[k].c == ci || cur[k].b == bj) ? 100 : 1;
                                if (cur[k].b == nb) sc += (cur[k].c == ci || cur[k].a == ai) ? 100 : 1;
                            }
                        }
                        if (sc > best_score) { best_score = sc; chosen = idx; }
                    }
                }
                auto fp = pairs[chosen];
                if (rng.next() & 1) std::swap(fp.i, fp.j);
                if (fp.axis == 0) {
                    // a_i == a_j: (a, bi, ci^cj) + (a, bi^bj, cj)
                    cur[fp.i].c ^= cur[fp.j].c;
                    cur[fp.j].b ^= cur[fp.i].b;
                } else if (fp.axis == 1) {
                    // b_i == b_j: (ai^aj, b, ci) + (aj, b, ci^cj)
                    cur[fp.i].a ^= cur[fp.j].a;
                    cur[fp.j].c ^= cur[fp.i].c;
                } else {
                    // c_i == c_j: (ai, bi^bj, c) + (ai^aj, bj, c)
                    cur[fp.i].b ^= cur[fp.j].b;
                    cur[fp.j].a ^= cur[fp.i].a;
                }
                local_flips++;
                since_improve++;
                if (cleanup(cur)) since_improve = 0;
            }

            // Periodic exact 3-mode linear dependency reduction (every 256 steps)
            if ((local_flips & 255) == 0) {
                size_t before = cur.size();
                if (full_reduce(cur)) {
                    local_linred += (before - cur.size());
                    since_improve = 0;
                }
            }

            // Check if we beat global_best!
            if ((int)cur.size() < global_rank.load()) {
                full_reduce(cur);
                if (verify_scheme(cur)) {
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if ((int)cur.size() < (int)global_best.size()) {
                        global_best = cur;
                        global_rank.store((int)cur.size());
                        save_terms(out_path, global_best);
                        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        std::cout << "[NEW BEST] rank=" << global_best.size()
                                  << " tid=" << tid << " t=" << el << "s"
                                  << " flips=" << (total_flips.load() + local_flips) << "\n" << std::flush;
                    }
                } else {
                    std::cerr << "BUG: verification failed! resetting\n";
                    std::lock_guard<std::mutex> lk(best_mtx);
                    cur = global_best;
                }
            }

            // Periodic restart from global_best if stuck at high rank
            if (since_improve > 18000 || (int)cur.size() > global_rank.load() + max_slack + 2) {
                std::lock_guard<std::mutex> lk(best_mtx);
                cur = global_best;
                // Apply random invertible GF(2^12) scaling (u*x, v*y) -> (uv*xy, uv^2*xy^2)?
                // Better: just restart with a fresh plus-budget!
                since_improve = 0;
                target_plus_budget = 1 + (int)(rng.next() % max_slack);
            }
        }
        total_flips += local_flips;
        total_pluses += local_pluses;
        total_linred += local_linred;
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &th : ths) th.join();

    if (!verify_scheme(global_best)) {
        std::cerr << "FINAL VERIFY FAILED!\n";
        return 3;
    }
    save_terms(out_path, global_best);
    std::cout << "DONE: best_rank=" << global_best.size()
              << " flips=" << total_flips.load()
              << " pluses=" << total_pluses.load()
              << " linred=" << total_linred.load() << "\n";
    return 0;
}
