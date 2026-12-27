// Ultra-fast Exact Symmetric-Manifold Attack directly over GF(2) for GF(2^n) at Rank R!
// Target: R = 41 (and 40, 39) for GF(2^12, 0x1053) -> beats 42 Toffolis!
// Sanity tested on GF(2^6) R=15 and GF(2^8) R=24, 23.
// Every symmetric vector in GF(2)^D (D = n(n+1)/2 <= 78) fits in TWO uint64_t's (128 bits)!
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <omp.h>
#include <string>
#include <vector>

struct Vec128 {
    uint64_t lo = 0, hi = 0;
    inline bool is_zero() const { return (lo | hi) == 0; }
    inline void xor_with(const Vec128& o) { lo ^= o.lo; hi ^= o.hi; }
    inline bool get(int b) const { return (b < 64) ? ((lo >> b) & 1) : ((hi >> (b - 64)) & 1); }
    inline void set(int b) { if (b < 64) lo |= (1ULL << b); else hi |= (1ULL << (b - 64)); }
    inline int ctz() const { return lo ? __builtin_ctzll(lo) : (64 + __builtin_ctzll(hi)); }
    inline int dot(const Vec128& o) const {
        return __builtin_parityll((lo & o.lo) ^ (hi & o.hi));
    }
    inline bool operator==(const Vec128& o) const { return lo == o.lo && hi == o.hi; }
};

struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next() {
        uint64_t r = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    inline uint32_t rand_u32(uint32_t bound) {
        return (uint32_t)(((__uint128_t)(uint32_t)next() * bound) >> 32);
    }
};

struct Basis128 {
    Vec128 rows[80];
    int piv[80];
    int dim = 0;

    inline void clear() { dim = 0; }
    inline Vec128 reduce(Vec128 v) const {
        for (int k = 0; k < dim; ++k)
            if (v.get(piv[k])) v.xor_with(rows[k]);
        return v;
    }
    inline bool insert(Vec128 v) {
        v = reduce(v);
        if (v.is_zero()) return false;
        int pc = v.ctz();
        for (int k = 0; k < dim; ++k)
            if (rows[k].get(pc)) rows[k].xor_with(v);
        rows[dim] = v;
        piv[dim] = pc;
        dim++;
        return true;
    }
    int nullspace(int D, Vec128* out) const {
        bool is_piv[80] = {false};
        for (int k = 0; k < dim; ++k) is_piv[piv[k]] = true;
        int cnt = 0;
        for (int f = 0; f < D; ++f) {
            if (is_piv[f]) continue;
            Vec128 nv;
            nv.set(f);
            for (int k = 0; k < dim; ++k)
                if (rows[k].get(f)) nv.set(piv[k]);
            out[cnt++] = nv;
        }
        return cnt;
    }
};

static inline uint32_t gf_mul(uint32_t a, uint32_t b, int n, uint32_t mod) {
    uint32_t res = 0;
    while (b) {
        if (b & 1) res ^= a;
        a <<= 1;
        if (a & (1u << n)) a ^= mod;
        b >>= 1;
    }
    return res;
}

int main(int argc, char** argv) {
    int n = 12;
    uint32_t mod = 0x1053;
    int R = 41;
    double seconds = 45.0;
    std::vector<std::string> seed_paths;
    std::string out_path = "found_gf2_sym.txt";
    int threads = omp_get_max_threads();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--n" && i + 1 < argc) n = std::stoi(argv[++i]);
        else if (a == "--mod" && i + 1 < argc) mod = std::stoul(argv[++i], nullptr, 0);
        else if (a == "--R" && i + 1 < argc) R = std::stoi(argv[++i]);
        else if (a == "--sec" && i + 1 < argc) seconds = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed_paths.push_back(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    int D = n * (n + 1) / 2;
    int pair_idx[16][16];
    {
        int idx = 0;
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j)
                pair_idx[i][j] = pair_idx[j][i] = idx++;
    }

    Vec128 M[16];
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            uint32_t prod = gf_mul(1u << i, 1u << j, n, mod);
            int pi = pair_idx[i][j];
            for (int k = 0; k < n; ++k)
                if ((prod >> k) & 1) M[k].set(pi);
        }
    }

    int P = (1 << n) - 1;
    std::vector<Vec128> sym(P);
    for (int u = 1; u <= P; ++u) {
        Vec128 sv;
        for (int i = 0; i < n; ++i) {
            if (!((u >> i) & 1)) continue;
            for (int j = i; j < n; ++j) {
                if ((u >> j) & 1) sv.set(pair_idx[i][j]);
            }
        }
        sym[u - 1] = sv;
    }

    std::vector<std::vector<int>> seeds;
    for (const auto& sp : seed_paths) {
        std::ifstream in(sp);
        std::vector<int> s;
        uint32_t u, v, w;
        while (in >> std::hex >> u >> v >> w) {
            if (u >= 1 && (int)u <= P) s.push_back((int)u - 1);
        }
        if ((int)s.size() >= R) seeds.push_back(s);
    }

    std::cout << "GF(2^" << n << ") Sym-Rank Attack | R=" << R << " | D=" << D
              << " | |P|=" << P << " | seeds=" << seeds.size() << " | sec=" << seconds << "\n" << std::flush;

    std::atomic<bool> solved(false);
    std::atomic<int> best_E(n + 1);
    std::atomic<uint64_t> total_steps(0);
    std::mutex out_mtx;
    auto t0 = std::chrono::steady_clock::now();

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        Rng rng(0x20264141ULL ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL));
        std::vector<int> cur(R);
        uint64_t local_steps = 0;

        auto init_cur = [&]() {
            if (!seeds.empty() && (rng.rand_u32(100) < 80)) {
                auto tmp = seeds[rng.rand_u32((uint32_t)seeds.size())];
                for (int i = 0; i < (int)tmp.size(); ++i)
                    std::swap(tmp[i], tmp[i + rng.rand_u32((uint32_t)tmp.size() - i)]);
                for (int i = 0; i < R; ++i) cur[i] = tmp[i];
            } else {
                for (int i = 0; i < R; ++i) cur[i] = rng.rand_u32(P);
            }
        };
        init_cur();

        auto eval_E = [&](const std::vector<int>& U) {
            Basis128 B;
            for (int i = 0; i < R; ++i) B.insert(sym[U[i]]);
            int rW = B.dim;
            for (int k = 0; k < n; ++k) B.insert(M[k]);
            return B.dim - rW;
        };

        int cur_E = eval_E(cur);
        int stagnation = 0;

        while (!solved.load(std::memory_order_relaxed)) {
            if ((local_steps & 255) == 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el >= seconds) break;
            }
            local_steps++;

            int slot = rng.rand_u32(R);
            Basis128 W, V;
            for (int i = 0; i < R; ++i) if (i != slot) W.insert(sym[cur[i]]);
            V = W;
            for (int k = 0; k < n; ++k) V.insert(M[k]);
            int d_miss = V.dim - W.dim;

            if (d_miss == 0) {
                cur_E = 0;
            } else {
                Vec128 vperp[80], wperp[80];
                int nv = V.nullspace(D, vperp);
                int nw = W.nullspace(D, wperp);
                int good[4096], ng = 0;
                for (int p = 0; p < P; ++p) {
                    if (p == cur[slot]) continue;
                    const Vec128& s = sym[p];
                    bool in_V = true;
                    for (int t = 0; t < nv; ++t) {
                        if (vperp[t].dot(s)) { in_V = false; break; }
                    }
                    if (!in_V) continue;
                    bool in_W = true;
                    for (int t = 0; t < nw; ++t) {
                        if (wperp[t].dot(s)) { in_W = false; break; }
                    }
                    if (!in_W) good[ng++] = p;
                }

                if (ng > 0) {
                    int chosen = good[rng.rand_u32(ng)];
                    int new_E = d_miss - 1;
                    if (new_E <= cur_E || (rng.rand_u32(100) < 10)) {
                        cur[slot] = chosen;
                        cur_E = new_E;
                        if (new_E < best_E.load(std::memory_order_relaxed)) stagnation = 0;
                    }
                } else {
                    stagnation++;
                    if (stagnation > 30 && cur_E <= 3 && (rng.rand_u32(100) < 25)) {
                        cur[slot] = rng.rand_u32(P);
                        cur_E = eval_E(cur);
                        stagnation = 0;
                    }
                }
            }

            // 2-row exact lookahead when cur_E == 1
            if (cur_E == 1 && (local_steps & 31) == 0) {
                int s1 = rng.rand_u32(R), s2 = rng.rand_u32(R - 1);
                if (s2 >= s1) s2++;
                Basis128 W2, V2;
                for (int i = 0; i < R; ++i) if (i != s1 && i != s2) W2.insert(sym[cur[i]]);
                V2 = W2;
                for (int k = 0; k < n; ++k) V2.insert(M[k]);
                int dm2 = V2.dim - W2.dim;
                if (dm2 <= 2) {
                    Vec128 vperp[80], wperp[80];
                    int nv = V2.nullspace(D, vperp), nw = W2.nullspace(D, wperp);
                    int cands[4096], nc = 0;
                    for (int p = 0; p < P; ++p) {
                        const Vec128& s = sym[p];
                        bool in_V = true;
                        for (int t = 0; t < nv; ++t) if (vperp[t].dot(s)) { in_V = false; break; }
                        if (!in_V) continue;
                        bool in_W = true;
                        for (int t = 0; t < nw; ++t) if (wperp[t].dot(s)) { in_W = false; break; }
                        if (!in_W) cands[nc++] = p;
                    }
                    if (dm2 == 1 && nc > 0) {
                        cur[s1] = cands[0]; cur_E = 0;
                    } else if (dm2 == 2 && nc >= 2) {
                        Vec128 r0 = W2.reduce(sym[cands[0]]);
                        for (int a = 1; a < nc; ++a) {
                            Vec128 ra = W2.reduce(sym[cands[a]]);
                            if (!(ra == r0)) {
                                cur[s1] = cands[0]; cur[s2] = cands[a];
                                cur_E = 0; break;
                            }
                        }
                    }
                }
            }

            if (cur_E < best_E.load(std::memory_order_relaxed)) {
                std::lock_guard<std::mutex> lk(out_mtx);
                if (cur_E < best_E.load()) {
                    best_E.store(cur_E);
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "[" << std::fixed << std::setprecision(2) << el << "s] NEW BEST E = "
                              << cur_E << " (tid=" << tid << ")\n" << std::flush;
                }
            }

            if (cur_E == 0) {
                if (!solved.exchange(true)) {
                    std::lock_guard<std::mutex> lk(out_mtx);
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "!!! SOLVED GF(2^" << n << ") AT SYMMETRIC RANK " << R
                              << " IN " << el << "s !!!\n" << std::flush;
                    std::ofstream out(out_path);
                    for (int i = 0; i < R; ++i)
                        out << std::hex << std::setfill('0') << std::setw(3) << (cur[i] + 1) << "\n";
                }
                break;
            }

            if (stagnation > 1500) {
                init_cur();
                cur_E = eval_E(cur);
                stagnation = 0;
            }
        }
        total_steps.fetch_add(local_steps);
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "DONE " << std::fixed << std::setprecision(2) << el << "s | best_E=" << best_E.load()
              << " | steps=" << total_steps.load() << " | solved=" << solved.load() << "\n";
    return 0;
}
