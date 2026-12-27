#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Fast 64-bit xoshiro256** PRNG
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
        uint64_t result = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
    inline uint32_t rand_u32(uint32_t bound) {
        return (uint32_t)(((__uint128_t)(uint32_t)next() * bound) >> 32);
    }
};

struct Term {
    uint16_t m[3]; // m[0]=u, m[1]=v, m[2]=w
};

struct Scheme {
    int n;
    std::vector<Term> terms;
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

// Compute exact ground-truth tensor T[i][j] = (1<<i) * (1<<j) mod poly
static std::vector<std::vector<uint16_t>> build_target_tensor(int n, uint32_t mod) {
    std::vector<std::vector<uint16_t>> T(n, std::vector<uint16_t>(n, 0));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            T[i][j] = (uint16_t)gf_mul(1u << i, 1u << j, n, mod);
    return T;
}

static bool verify_scheme(const Scheme& sc, const std::vector<std::vector<uint16_t>>& T) {
    int n = sc.n;
    std::vector<std::vector<uint16_t>> G(n, std::vector<uint16_t>(n, 0));
    for (const auto& t : sc.terms) {
        uint16_t u = t.m[0], v = t.m[1], w = t.m[2];
        if (!u || !v || !w) return false;
        for (int i = 0; i < n; ++i) {
            if ((u >> i) & 1) {
                for (int j = 0; j < n; ++j) {
                    if ((v >> j) & 1) G[i][j] ^= w;
                }
            }
        }
    }
    return G == T;
}

// Clean zero terms and merge any pairs matching on 2 modes. Returns true if rank reduced.
static bool reduce_scheme(std::vector<Term>& terms) {
    bool reduced = false;
    bool changed = true;
    while (changed) {
        changed = false;
        // Remove zero terms
        for (int i = (int)terms.size() - 1; i >= 0; --i) {
            if (terms[i].m[0] == 0 || terms[i].m[1] == 0 || terms[i].m[2] == 0) {
                terms[i] = terms.back();
                terms.pop_back();
                changed = true;
                reduced = true;
            }
        }
        int R = (int)terms.size();
        for (int i = 0; i < R && !changed; ++i) {
            for (int j = i + 1; j < R; ++j) {
                if (terms[i].m[0] == terms[j].m[0] && terms[i].m[1] == terms[j].m[1]) {
                    terms[i].m[2] ^= terms[j].m[2];
                    terms[j] = terms.back();
                    terms.pop_back();
                    changed = true;
                    reduced = true;
                    break;
                }
                if (terms[i].m[0] == terms[j].m[0] && terms[i].m[2] == terms[j].m[2]) {
                    terms[i].m[1] ^= terms[j].m[1];
                    terms[j] = terms.back();
                    terms.pop_back();
                    changed = true;
                    reduced = true;
                    break;
                }
                if (terms[i].m[1] == terms[j].m[1] && terms[i].m[2] == terms[j].m[2]) {
                    terms[i].m[0] ^= terms[j].m[0];
                    terms[j] = terms.back();
                    terms.pop_back();
                    changed = true;
                    reduced = true;
                    break;
                }
            }
        }
    }
    return reduced;
}

// Subspace rank reduction: for any mode m and group of >=3 terms sharing m[mode],
// check if sum of v_t \otimes w_t has binary matrix rank < group size; if so, compress!
static bool reduce_buckets(std::vector<Term>& terms, int n) {
    bool any = false;
    for (int mode = 0; mode < 3; ++mode) {
        int m1 = (mode + 1) % 3;
        int m2 = (mode + 2) % 3;
        int R = (int)terms.size();
        std::vector<uint8_t> visited(R, 0);
        for (int i = 0; i < R; ++i) {
            if (visited[i]) continue;
            uint16_t key = terms[i].m[mode];
            int idxs[64];
            int cnt = 0;
            idxs[cnt++] = i;
            visited[i] = 1;
            for (int j = i + 1; j < R; ++j) {
                if (!visited[j] && terms[j].m[mode] == key) {
                    if (cnt < 64) idxs[cnt++] = j;
                    visited[j] = 1;
                }
            }
            if (cnt >= 2) {
                // Build n x n binary matrix M[r] = row r (n-bit mask)
                uint16_t mat[16] = {0};
                for (int t = 0; t < cnt; ++t) {
                    uint16_t a = terms[idxs[t]].m[m1];
                    uint16_t b = terms[idxs[t]].m[m2];
                    for (int r = 0; r < n; ++r) {
                        if ((a >> r) & 1) mat[r] ^= b;
                    }
                }
                // Decompose mat into rank r minimal sum of rank-1 outer products
                // Row echelon form of mat gives exact basis of rows!
                // Better: factor M = A * B where B are the r basis rows and A[i] tells which basis rows form mat[i]
                uint16_t basis_row[16];
                int pivot_col[16];
                int rank = 0;
                uint16_t col_mask[16] = {0}; // col_mask[k] = bitmask of rows r that use basis k
                for (int r = 0; r < n; ++r) {
                    uint16_t cur = mat[r];
                    uint16_t comb = 0;
                    for (int k = 0; k < rank; ++k) {
                        if ((cur >> pivot_col[k]) & 1) {
                            cur ^= basis_row[k];
                            comb ^= (1u << k);
                        }
                    }
                    if (cur != 0) {
                        int pc = __builtin_ctz(cur);
                        // Reduce previous basis rows? No need for outer product decomposition!
                        // Wait: if cur = mat[r] ^ sum_{k in comb} basis_row[k], then mat[r] = cur ^ sum_{k in comb} basis_row[k].
                        basis_row[rank] = cur;
                        pivot_col[rank] = pc;
                        comb |= (1u << rank);
                        rank++;
                    }
                    for (int k = 0; k < rank; ++k) {
                        if ((comb >> k) & 1) col_mask[k] |= (1u << r);
                    }
                }
                if (rank < cnt) {
                    // Replace the cnt terms with `rank` terms!
                    for (int k = 0; k < rank; ++k) {
                        terms[idxs[k]].m[mode] = key;
                        terms[idxs[k]].m[m1] = col_mask[k];
                        terms[idxs[k]].m[m2] = basis_row[k];
                    }
                    for (int k = rank; k < cnt; ++k) {
                        terms[idxs[k]].m[0] = 0;
                    }
                    reduce_scheme(terms);
                    any = true;
                    break; // restart after modifying terms
                }
            }
        }
        if (any) break;
    }
    return any;
}

// Check if ANY 1-step flip yields an immediate reduction (zero or 2-mode collision).
// If found, apply it and return true!
static bool try_greedy_reducing_flip(std::vector<Term>& terms, int n) {
    int R = (int)terms.size();
    for (int mode = 0; mode < 3; ++mode) {
        int m1 = (mode + 1) % 3;
        int m2 = (mode + 2) % 3;
        for (int i = 0; i < R; ++i) {
            uint16_t key = terms[i].m[mode];
            for (int j = i + 1; j < R; ++j) {
                if (terms[j].m[mode] != key) continue;
                uint16_t a1 = terms[i].m[m1], b1 = terms[i].m[m2];
                uint16_t a2 = terms[j].m[m1], b2 = terms[j].m[m2];
                uint16_t xa = a1 ^ a2;
                uint16_t xb = b1 ^ b2;
                if (xa == 0 || xb == 0) {
                    // Immediate reduction
                    terms[i].m[m1] = xa;
                    terms[j].m[m2] = xb;
                    reduce_scheme(terms);
                    return true;
                }
                // Check all 4 flip variants for 2-mode collision with any k != i, j
                // Variant 0: i gets (key, xa, b1), j gets (key, a2, xb)
                // Variant 1: i gets (key, a1, xb), j gets (key, xa, b2)
                for (int k = 0; k < R; ++k) {
                    if (k == i || k == j) continue;
                    uint16_t km = terms[k].m[mode];
                    uint16_t k1 = terms[k].m[m1];
                    uint16_t k2 = terms[k].m[m2];
                    // Check Variant 0
                    bool v0 = (km == key && (k1 == xa || k2 == xb)) ||
                              (k1 == xa && k2 == b1) ||
                              (k1 == a2 && k2 == xb);
                    if (v0) {
                        terms[i].m[m1] = xa;
                        terms[j].m[m2] = xb;
                        reduce_scheme(terms);
                        return true;
                    }
                    // Check Variant 1
                    bool v1 = (km == key && (k1 == xa || k2 == xb)) ||
                              (k1 == a1 && k2 == xb) ||
                              (k1 == xa && k2 == b2);
                    if (v1) {
                        terms[i].m[m2] = xb;
                        terms[j].m[m1] = xa;
                        reduce_scheme(terms);
                        return true;
                    }
                }
            }
        }
    }
    return reduce_buckets(terms, n);
}

// Perform one random flip move. Returns false if no flip pair exists.
static bool do_random_flip(std::vector<Term>& terms, Rng& rng) {
    int R = (int)terms.size();
    struct Pair { uint8_t mode, i, j; };
    Pair pairs[4096];
    int n_pairs = 0;
    for (int mode = 0; mode < 3; ++mode) {
        for (int i = 0; i < R; ++i) {
            uint16_t key = terms[i].m[mode];
            for (int j = i + 1; j < R; ++j) {
                if (terms[j].m[mode] == key) {
                    if (n_pairs < 4096) pairs[n_pairs++] = {(uint8_t)mode, (uint8_t)i, (uint8_t)j};
                }
            }
        }
    }
    if (n_pairs == 0) return false;
    const auto& p = pairs[rng.rand_u32(n_pairs)];
    int mode = p.mode;
    int m1 = (mode + 1) % 3;
    int m2 = (mode + 2) % 3;
    int i = p.i, j = p.j;
    if (rng.next() & 1) std::swap(i, j);
    if (rng.next() & 1) std::swap(m1, m2);
    // Apply flip:
    // term[i].m1 ^= term[j].m1; term[j].m2 ^= term[i].m2
    terms[i].m[m1] ^= terms[j].m[m1];
    terms[j].m[m2] ^= terms[i].m[m2];
    return true;
}

// Perform a plus-transition (R -> R + 1), optionally targeting pairs whose XOR matches an existing vector!
static void do_plus_transition(std::vector<Term>& terms, Rng& rng, bool targeted) {
    int R = (int)terms.size();
    if (R < 2) return;
    int i = 0, j = 1, perm = rng.rand_u32(6);
    if (targeted) {
        // Look for (i, j) where m[m0] XOR matches some k's m[m0]
        static const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        int m0 = perms[perm][0];
        // Sample up to 32 random pairs to find a targeted match quickly
        bool found = false;
        for (int tries = 0; tries < 32; ++tries) {
            int a = rng.rand_u32(R);
            int b = rng.rand_u32(R - 1);
            if (b >= a) b++;
            uint16_t x = terms[a].m[m0] ^ terms[b].m[m0];
            if (x == 0) continue;
            for (int k = 0; k < R; ++k) {
                if (k != a && k != b && terms[k].m[m0] == x) {
                    i = a; j = b; found = true; break;
                }
            }
            if (found) break;
        }
        if (!found) {
            i = rng.rand_u32(R);
            j = rng.rand_u32(R - 1);
            if (j >= i) j++;
        }
    } else {
        i = rng.rand_u32(R);
        j = rng.rand_u32(R - 1);
        if (j >= i) j++;
    }
    static const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    int m0 = perms[perm][0], m1 = perms[perm][1], m2 = perms[perm][2];
    // u_i v_i w_i + u_j v_j w_j = u_i (v_i^v_j) w_i + (u_i^u_j) v_j w_j + u_i v_j (w_i^w_j)
    uint16_t ui = terms[i].m[m0], vi = terms[i].m[m1], wi = terms[i].m[m2];
    uint16_t uj = terms[j].m[m0], vj = terms[j].m[m1], wj = terms[j].m[m2];
    Term t3;
    t3.m[m0] = ui;
    t3.m[m1] = vj;
    t3.m[m2] = wi ^ wj;
    terms[i].m[m1] = vi ^ vj;
    terms[j].m[m0] = ui ^ uj;
    terms.push_back(t3);
    reduce_scheme(terms);
}

// Build naive schoolbook or Karatsuba/seed scheme for GF(2^n)
static Scheme build_schoolbook(int n, uint32_t mod) {
    Scheme sc;
    sc.n = n;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            uint16_t w = (uint16_t)gf_mul(1u << i, 1u << j, n, mod);
            if (w) sc.terms.push_back({{(uint16_t)(1u << i), (uint16_t)(1u << j), w}});
        }
    }
    return sc;
}

static Scheme load_seed_file(const std::string& path, int n) {
    Scheme sc;
    sc.n = n;
    std::ifstream in(path);
    uint32_t u, v, w;
    while (in >> std::hex >> u >> v >> w) {
        sc.terms.push_back({{(uint16_t)u, (uint16_t)v, (uint16_t)w}});
    }
    return sc;
}

static void save_scheme(const std::string& path, const Scheme& sc) {
    std::ofstream out(path);
    for (const auto& t : sc.terms) {
        out << std::hex << std::setfill('0') << std::setw(3) << t.m[0] << " "
            << std::setw(3) << t.m[1] << " "
            << std::setw(3) << t.m[2] << "\n";
    }
}

int main(int argc, char** argv) {
    int n = 12;
    uint32_t mod = 0x1053;
    double seconds = 30.0;
    std::string seed_path = "";
    std::string out_path = "best_scheme.txt";
    int max_plus_slack = 3;
    int threads = omp_get_max_threads();

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--n" && i + 1 < argc) n = std::stoi(argv[++i]);
        else if (a == "--mod" && i + 1 < argc) mod = std::stoul(argv[++i], nullptr, 0);
        else if (a == "--sec" && i + 1 < argc) seconds = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--slack" && i + 1 < argc) max_plus_slack = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    }

    auto T = build_target_tensor(n, mod);
    Scheme init = seed_path.empty() ? build_schoolbook(n, mod) : load_seed_file(seed_path, n);
    if (!verify_scheme(init, T)) {
        std::cerr << "ERROR: initial seed failed verification!\n";
        return 1;
    }
    reduce_scheme(init.terms);
    std::cout << "Starting flip-graph search for GF(2^" << n << ") mod 0x" << std::hex << mod << std::dec
              << " | init rank=" << init.terms.size()
              << " | threads=" << threads
              << " | sec=" << seconds << " | slack=" << max_plus_slack << "\n" << std::flush;

    std::atomic<int> global_best((int)init.terms.size());
    std::mutex pool_mtx;
    std::vector<std::vector<Term>> elite_pool;
    elite_pool.push_back(init.terms);
    Scheme best_scheme = init;
    save_scheme(out_path, best_scheme);

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<uint64_t> total_flips(0);
    std::atomic<uint64_t> total_plus(0);

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        Rng rng(0x20261225ULL ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL));
        std::vector<Term> cur = init.terms;
        uint64_t local_flips = 0, local_plus = 0;
        int steps_since_best = 0;
        // Vary slack/strategy per thread!
        int my_slack = 1 + (tid % std::max(1, max_plus_slack));
        int my_walk = 200 + (tid % 8) * 300;
        bool my_targeted = (tid % 3 != 0);

        while (true) {
            if ((local_flips & 4095) == 0) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (elapsed >= seconds) break;
            }

            int best_now = global_best.load(std::memory_order_relaxed);
            if ((int)cur.size() > best_now + my_slack || steps_since_best > my_walk * 6) {
                // Reload from elite pool
                std::lock_guard<std::mutex> lk(pool_mtx);
                cur = elite_pool[rng.rand_u32((uint32_t)elite_pool.size())];
                steps_since_best = 0;
            }

            // Greedy immediate reduction check (check every step when near best, or every 4 steps)
            bool did_red = false;
            if ((int)cur.size() <= best_now + 2 || (local_flips & 3) == 0) {
                while (try_greedy_reducing_flip(cur, n)) {
                    did_red = true;
                }
            }

            if ((int)cur.size() < best_now) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                if ((int)cur.size() < global_best.load()) {
                    Scheme cand{n, cur};
                    if (verify_scheme(cand, T)) {
                        global_best.store((int)cur.size());
                        best_scheme = cand;
                        elite_pool.clear();
                        elite_pool.push_back(cur);
                        save_scheme(out_path, best_scheme);
                        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        std::cout << "[" << std::fixed << std::setprecision(2) << elapsed << "s] "
                                  << "NEW BEST RANK = " << cur.size()
                                  << " (thread " << tid << ", verified!)\n" << std::flush;
                    }
                } else if ((int)cur.size() == global_best.load() && elite_pool.size() < 64) {
                    elite_pool.push_back(cur);
                }
                steps_since_best = 0;
            } else if ((int)cur.size() == best_now && (local_flips & 255) == 0) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                if ((int)cur.size() == global_best.load()) {
                    if (elite_pool.size() < 64) elite_pool.push_back(cur);
                    else elite_pool[rng.rand_u32(64)] = cur;
                }
            }

            // Decide flip vs plus-transition
            bool flipped = do_random_flip(cur, rng);
            if (flipped) {
                local_flips++;
                steps_since_best++;
                if (reduce_scheme(cur)) {
                    steps_since_best = 0;
                    continue;
                }
                // Occasional plus transition to jump flip-graph components
                if ((steps_since_best % my_walk == 0) && (int)cur.size() < best_now + my_slack) {
                    do_plus_transition(cur, rng, my_targeted);
                    local_plus++;
                }
            } else {
                // Stuck with 0 flip pairs -> must do plus transition
                if ((int)cur.size() < best_now + my_slack) {
                    do_plus_transition(cur, rng, my_targeted);
                    local_plus++;
                } else {
                    std::lock_guard<std::mutex> lk(pool_mtx);
                    cur = elite_pool[rng.rand_u32((uint32_t)elite_pool.size())];
                    steps_since_best = 0;
                }
            }
        }
        total_flips.fetch_add(local_flips);
        total_plus.fetch_add(local_plus);
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "DONE in " << std::fixed << std::setprecision(2) << elapsed << "s | "
              << "best_rank=" << best_scheme.terms.size()
              << " | flips=" << total_flips.load()
              << " | plus=" << total_plus.load()
              << " | verified=" << (verify_scheme(best_scheme, T) ? "YES" : "NO") << "\n";
    return 0;
}
