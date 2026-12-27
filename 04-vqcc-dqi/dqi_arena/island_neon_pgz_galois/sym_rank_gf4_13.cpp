// Ultra-fast Exact Projective-Manifold Search for Symmetric Rank-R Multiplication of GF(4^n) over GF(4)!
// Target: R = 13 for GF(4^6) => 13 * 3 = 39 GF(2) multiplications (beats 42 by 3 Toffolis!!).
// Also sanity-tested on GF(4^3) at R=5 and GF(4^4) at R=8!
// Method:
//   Each projective point u in P^{n-1}(GF(4)) defines a symmetric outer product sym(u) in GF(4)^D (D = n(n+1)/2).
//   For GF(4^6): n=6, D=21, |P^5(GF(4))| = (4^6 - 1)/3 = 1,365 points!
//   A set U of R points yields a symmetric rank-R multiplier iff colspace(M) subset colspace(S(U)),
//   i.e., Energy E(U) = dim(span(S(U), M)) - dim(span(S(U))) == 0!
//   At every step, remove 1 (or 2) rows from U, compute orthogonal complement V^\perp of V = span(W, M)
//   in ~1 microsecond, and EXHAUSTIVELY scan ALL 1,365 points of P^5(GF(4)) that fall in V \ W!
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

static const uint8_t F4_MUL[4][4] = {{0,0,0,0},{0,1,2,3},{0,2,3,1},{0,3,1,2}};
static const uint8_t F4_INV[4] = {0,1,3,2};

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

// A vector in GF(4)^D (D <= 21) packed in uint64_t (2 bits per entry, max 32 entries!)
static inline uint8_t vget(uint64_t v, int i) { return (v >> (2 * i)) & 3; }
static inline uint64_t vscale(uint64_t v, uint8_t c) {
    if (c == 0) return 0;
    if (c == 1) return v;
    uint64_t lo = v & 0x5555555555555555ULL;
    uint64_t hi = (v >> 1) & 0x5555555555555555ULL;
    if (c == 2) return hi | ((lo ^ hi) << 1);
    return (lo ^ hi) | (lo << 1);
}
// Dot product over GF(4) of two packed vectors of length <= 32!
static inline uint8_t vdot(uint64_t a, uint64_t b) {
    uint64_t a0 = a & 0x5555555555555555ULL, a1 = (a >> 1) & 0x5555555555555555ULL;
    uint64_t b0 = b & 0x5555555555555555ULL, b1 = (b >> 1) & 0x5555555555555555ULL;
    // (a0 + a1 w)(b0 + b1 w) = (a0 b0 + a1 b1) + (a0 b1 + a1 b0 + a1 b1) w
    uint64_t c0 = (a0 & b0) ^ (a1 & b1);
    uint64_t c1 = (a0 & b1) ^ (a1 & b0) ^ (a1 & b1);
    return (uint8_t)((__builtin_parityll(c0)) | (__builtin_parityll(c1) << 1));
}

struct Basis {
    uint64_t rows[32];
    int piv[32];
    int dim = 0;

    inline void clear() { dim = 0; }
    inline uint64_t reduce(uint64_t v) const {
        for (int k = 0; k < dim; ++k) {
            uint8_t c = vget(v, piv[k]);
            if (c) v ^= vscale(rows[k], c);
        }
        return v;
    }
    inline bool insert(uint64_t v) {
        v = reduce(v);
        if (!v) return false;
        int pc = __builtin_ctzll(v) >> 1;
        uint8_t pv = vget(v, pc);
        v = vscale(v, F4_INV[pv]);
        // Reduce existing rows for RREF (needed to read nullspace directly!)
        for (int k = 0; k < dim; ++k) {
            uint8_t c = vget(rows[k], pc);
            if (c) rows[k] ^= vscale(v, c);
        }
        rows[dim] = v;
        piv[dim] = pc;
        dim++;
        return true;
    }
    // Extract basis of orthogonal complement in GF(4)^D (D - dim vectors)
    int nullspace(int D, uint64_t* out) const {
        bool is_piv[32] = {false};
        for (int k = 0; k < dim; ++k) is_piv[piv[k]] = true;
        int cnt = 0;
        for (int f = 0; f < D; ++f) {
            if (is_piv[f]) continue;
            uint64_t nv = 1ULL << (2 * f);
            for (int k = 0; k < dim; ++k) {
                uint8_t c = vget(rows[k], f);
                if (c) nv |= (uint64_t(c) << (2 * piv[k]));
            }
            out[cnt++] = nv;
        }
        return cnt;
    }
};

static uint64_t poly_mul_f4(uint64_t a, uint64_t b, int n, const uint8_t* mod_poly) {
    uint8_t prod[16] = {0};
    for (int i = 0; i < n; ++i) {
        uint8_t ai = vget(a, i);
        if (!ai) continue;
        for (int j = 0; j < n; ++j) {
            uint8_t bj = vget(b, j);
            if (bj) prod[i + j] ^= F4_MUL[ai][bj];
        }
    }
    for (int i = 2 * n - 2; i >= n; --i) {
        uint8_t c = prod[i];
        if (!c) continue;
        for (int k = 0; k <= n; ++k) prod[i - n + k] ^= F4_MUL[c][mod_poly[k]];
    }
    uint64_t out = 0;
    for (int i = 0; i < n; ++i) out |= (uint64_t(prod[i]) << (2 * i));
    return out;
}

int main(int argc, char** argv) {
    int n = 6;
    int R = 13;
    double seconds = 30.0;
    std::string seed_path = "";
    std::string out_path = "found_gf4_sym.txt";
    int threads = omp_get_max_threads();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--n" && i + 1 < argc) n = std::stoi(argv[++i]);
        else if (a == "--R" && i + 1 < argc) R = std::stoi(argv[++i]);
        else if (a == "--sec" && i + 1 < argc) seconds = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    // Irreducible poly over GF(4):
    // n=3: x^3 + w (mod_poly = {2, 0, 0, 1})
    // n=4: x^4 + x^2 + w x + 1 ({1, 2, 1, 0, 1})
    // n=6: x^6 + x^2 + x + w ({2, 1, 1, 0, 0, 0, 1})
    uint8_t mod_poly[10] = {0};
    if (n == 3) { uint8_t p[] = {2, 0, 0, 1}; memcpy(mod_poly, p, 4); }
    else if (n == 4) { uint8_t p[] = {1, 2, 1, 0, 1}; memcpy(mod_poly, p, 5); }
    else if (n == 6) { uint8_t p[] = {2, 1, 1, 0, 0, 0, 1}; memcpy(mod_poly, p, 7); }
    else { std::cerr << "Unsupported n\n"; return 1; }

    int D = n * (n + 1) / 2;
    int pair_idx[8][8];
    {
        int idx = 0;
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j)
                pair_idx[i][j] = pair_idx[j][i] = idx++;
    }

    // Build target symmetric vectors M[0..n-1] in GF(4)^D
    // Wait: (u . a)(u . b) = sum_i u_i^2 a_i b_i + sum_{i<j} u_i u_j (a_i b_j + a_j b_i)!
    // In GF(4)^n, a*b has symmetric matrix T^{(k)}_{ij} (since a*b = b*a):
    // T^{(k)}_{ii} is coeff of a_i b_i, T^{(k)}_{ij} (i<j) is coeff of (a_i b_j + a_j b_i)!
    uint64_t M[8] = {0};
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            uint64_t prod = poly_mul_f4(1ULL << (2 * i), 1ULL << (2 * j), n, mod_poly);
            int pi = pair_idx[i][j];
            for (int k = 0; k < n; ++k) {
                uint8_t c = vget(prod, k);
                if (c) M[k] |= (uint64_t(c) << (2 * pi));
            }
        }
    }

    // Precompute all projective points in P^{n-1}(GF(4)) and their symmetric vectors!
    std::vector<uint16_t> pts;
    std::vector<uint64_t> sym;
    int total_v = 1 << (2 * n);
    for (int v = 1; v < total_v; ++v) {
        int tz = __builtin_ctz(v) & ~1;
        if (((v >> tz) & 3) != 1) continue; // canonical lead == 1
        pts.push_back((uint16_t)v);
        uint64_t sv = 0;
        for (int i = 0; i < n; ++i) {
            uint8_t vi = (v >> (2 * i)) & 3;
            if (!vi) continue;
            for (int j = i; j < n; ++j) {
                uint8_t vj = (v >> (2 * j)) & 3;
                if (!vj) continue;
                uint8_t prod = F4_MUL[vi][vj];
                sv |= (uint64_t(prod) << (2 * pair_idx[i][j]));
            }
        }
        sym.push_back(sv);
    }
    int P = (int)pts.size();
    std::cout << "GF(4^" << n << ") Projective Sym-Rank Attack | R=" << R
              << " | D=" << D << " | |P^{n-1}(F4)|=" << P << " | sec=" << seconds << "\n" << std::flush;

    // Optional seed (projective indices)
    std::vector<int> seed_idx;
    if (!seed_path.empty()) {
        std::ifstream in(seed_path);
        uint32_t u, v, w;
        while (in >> std::hex >> u >> v >> w) {
            int tz = __builtin_ctz(u) & ~1;
            uint8_t ld = (u >> tz) & 3;
            uint16_t cu = (uint16_t)vscale(u, F4_INV[ld]);
            auto it = std::find(pts.begin(), pts.end(), cu);
            if (it != pts.end()) seed_idx.push_back((int)(it - pts.begin()));
        }
    }

    std::atomic<bool> solved(false);
    std::atomic<int> best_E(n + 1);
    std::atomic<uint64_t> total_steps(0);
    std::mutex out_mtx;
    auto t0 = std::chrono::steady_clock::now();

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        Rng rng(0x46461313ULL ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL));
        std::vector<int> cur(R);
        uint64_t local_steps = 0;

        auto init_cur = [&]() {
            if ((int)seed_idx.size() >= R && (rng.next() & 1)) {
                // Start from R random rows of seed_idx (for R=13 from 14-seed, immediately E=1!)
                auto tmp = seed_idx;
                for (int i = 0; i < (int)tmp.size(); ++i)
                    std::swap(tmp[i], tmp[i + rng.rand_u32((uint32_t)tmp.size() - i)]);
                for (int i = 0; i < R; ++i) cur[i] = tmp[i];
            } else {
                for (int i = 0; i < R; ++i) cur[i] = rng.rand_u32(P);
            }
        };
        init_cur();

        auto eval_E = [&](const std::vector<int>& U, int skip_a = -1, int skip_b = -1) {
            Basis B;
            for (int i = 0; i < R; ++i) if (i != skip_a && i != skip_b) B.insert(sym[U[i]]);
            int rW = B.dim;
            for (int k = 0; k < n; ++k) B.insert(M[k]);
            return B.dim - rW;
        };

        int cur_E = eval_E(cur);
        int stagnation = 0;

        while (!solved.load(std::memory_order_relaxed)) {
            if ((local_steps & 1023) == 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el >= seconds) break;
            }
            local_steps++;

            // Pick a row `slot` to replace, build W = span(cur \ slot) and V = span(W, M)
            int slot = rng.rand_u32(R);
            Basis W, V;
            for (int i = 0; i < R; ++i) if (i != slot) W.insert(sym[cur[i]]);
            V = W;
            for (int k = 0; k < n; ++k) V.insert(M[k]);
            int d_miss = V.dim - W.dim;

            if (d_miss == 0) {
                // Already solved!
                cur_E = 0;
            } else {
                // Compute V^\perp and W^\perp!
                uint64_t vperp[32], wperp[32];
                int nv = V.nullspace(D, vperp);
                int nw = W.nullspace(D, wperp);
                // Scan ALL P projective points for those in V \ W (which give E_new = d_miss - 1)!
                int good[1400], ng = 0;
                for (int p = 0; p < P; ++p) {
                    if (p == cur[slot]) continue;
                    uint64_t s = sym[p];
                    bool in_V = true;
                    for (int t = 0; t < nv; ++t) {
                        if (vdot(vperp[t], s)) { in_V = false; break; }
                    }
                    if (!in_V) continue;
                    // Must NOT be in W!
                    bool in_W = true;
                    for (int t = 0; t < nw; ++t) {
                        if (vdot(wperp[t], s)) { in_W = false; break; }
                    }
                    if (!in_W) good[ng++] = p;
                }

                if (ng > 0) {
                    int chosen = good[rng.rand_u32(ng)];
                    int new_E = d_miss - 1;
                    // Accept if improving OR sideways walk at equal E!
                    if (new_E <= cur_E || (rng.rand_u32(100) < 15)) {
                        cur[slot] = chosen;
                        cur_E = new_E;
                        if (new_E < best_E.load(std::memory_order_relaxed)) {
                            stagnation = 0;
                        }
                    }
                } else {
                    // No 1-row improvement in this slot; with small prob do a random perturbation (accepting E+1) to escape!
                    stagnation++;
                    if (stagnation > 40 && cur_E <= 3 && (rng.rand_u32(100) < 25)) {
                        cur[slot] = rng.rand_u32(P);
                        cur_E = eval_E(cur);
                        stagnation = 0;
                    }
                }
            }

            // Periodically try an EXACT 2-ROW SWAP when cur_E == 1 (checks if removing 2 rows allows 2 points in V\W to hit E=0!)
            if (cur_E == 1 && (local_steps & 63) == 0) {
                int s1 = rng.rand_u32(R), s2 = rng.rand_u32(R - 1);
                if (s2 >= s1) s2++;
                Basis W2, V2;
                for (int i = 0; i < R; ++i) if (i != s1 && i != s2) W2.insert(sym[cur[i]]);
                V2 = W2;
                for (int k = 0; k < n; ++k) V2.insert(M[k]);
                int dm2 = V2.dim - W2.dim;
                if (dm2 <= 2) {
                    uint64_t vperp[32], wperp[32];
                    int nv = V2.nullspace(D, vperp), nw = W2.nullspace(D, wperp);
                    int cands[1400], nc = 0;
                    for (int p = 0; p < P; ++p) {
                        uint64_t s = sym[p];
                        bool in_V = true;
                        for (int t = 0; t < nv; ++t) if (vdot(vperp[t], s)) { in_V = false; break; }
                        if (!in_V) continue;
                        bool in_W = true;
                        for (int t = 0; t < nw; ++t) if (vdot(wperp[t], s)) { in_W = false; break; }
                        if (!in_W) cands[nc++] = p;
                    }
                    if (dm2 == 1 && nc > 0) {
                        cur[s1] = cands[0]; cur_E = 0;
                    } else if (dm2 == 2 && nc >= 2) {
                        // Check if ANY pair of cands spans V2 / W2 (i.e. linearly independent mod W2!)
                        // Reduce each cand mod W2; since dim(V2/W2) == 2, two nonzero reduced vectors span V2/W2 iff they are NOT collinear!
                        uint64_t red0 = W2.reduce(sym[cands[0]]);
                        int tz0 = __builtin_ctzll(red0) >> 1;
                        red0 = vscale(red0, F4_INV[vget(red0, tz0)]);
                        for (int a = 1; a < nc; ++a) {
                            uint64_t ra = W2.reduce(sym[cands[a]]);
                            int tza = __builtin_ctzll(ra) >> 1;
                            ra = vscale(ra, F4_INV[vget(ra, tza)]);
                            if (ra != red0) {
                                cur[s1] = cands[0]; cur[s2] = cands[a];
                                cur_E = 0;
                                break;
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
                    std::cout << "!!! SOLVED GF(4^" << n << ") AT SYMMETRIC RANK " << R
                              << " (=> " << (3 * R) << " GF(2) MULTS!!) IN " << el << "s !!!\n" << std::flush;
                    std::ofstream out(out_path);
                    for (int i = 0; i < R; ++i)
                        out << std::hex << std::setfill('0') << std::setw(3) << pts[cur[i]] << "\n";
                }
                break;
            }

            if (stagnation > 2000) {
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
