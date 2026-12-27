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
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return result;
    }
    inline uint32_t rand_u32(uint32_t bound) {
        return (uint32_t)(((__uint128_t)(uint32_t)next() * bound) >> 32);
    }
};

struct Term {
    uint16_t m[3];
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

static std::vector<std::vector<uint16_t>> build_target_tensor(int n, uint32_t mod) {
    std::vector<std::vector<uint16_t>> T(n, std::vector<uint16_t>(n, 0));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            T[i][j] = (uint16_t)gf_mul(1u << i, 1u << j, n, mod);
    return T;
}

static bool verify_terms(const std::vector<Term>& terms, int n, const std::vector<std::vector<uint16_t>>& T) {
    std::vector<std::vector<uint16_t>> G(n, std::vector<uint16_t>(n, 0));
    for (const auto& t : terms) {
        uint16_t u = t.m[0], v = t.m[1], w = t.m[2];
        if (!u || !v || !w) return false;
        for (int i = 0; i < n; ++i)
            if ((u >> i) & 1)
                for (int j = 0; j < n; ++j)
                    if ((v >> j) & 1) G[i][j] ^= w;
    }
    return G == T;
}

static bool reduce_scheme(std::vector<Term>& terms) {
    bool reduced = false;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int i = (int)terms.size() - 1; i >= 0; --i) {
            if (terms[i].m[0] == 0 || terms[i].m[1] == 0 || terms[i].m[2] == 0) {
                terms[i] = terms.back();
                terms.pop_back();
                changed = true; reduced = true;
            }
        }
        int R = (int)terms.size();
        for (int i = 0; i < R && !changed; ++i) {
            for (int j = i + 1; j < R; ++j) {
                if (terms[i].m[0] == terms[j].m[0] && terms[i].m[1] == terms[j].m[1]) {
                    terms[i].m[2] ^= terms[j].m[2];
                    terms[j] = terms.back(); terms.pop_back();
                    changed = true; reduced = true; break;
                }
                if (terms[i].m[0] == terms[j].m[0] && terms[i].m[2] == terms[j].m[2]) {
                    terms[i].m[1] ^= terms[j].m[1];
                    terms[j] = terms.back(); terms.pop_back();
                    changed = true; reduced = true; break;
                }
                if (terms[i].m[1] == terms[j].m[1] && terms[i].m[2] == terms[j].m[2]) {
                    terms[i].m[0] ^= terms[j].m[0];
                    terms[j] = terms.back(); terms.pop_back();
                    changed = true; reduced = true; break;
                }
            }
        }
    }
    return reduced;
}

static bool reduce_buckets(std::vector<Term>& terms, int n) {
    bool any = false;
    for (int mode = 0; mode < 3; ++mode) {
        int m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
        int R = (int)terms.size();
        uint8_t visited[256] = {0};
        for (int i = 0; i < R; ++i) {
            if (visited[i]) continue;
            uint16_t key = terms[i].m[mode];
            int idxs[64], cnt = 0;
            idxs[cnt++] = i; visited[i] = 1;
            for (int j = i + 1; j < R; ++j) {
                if (!visited[j] && terms[j].m[mode] == key) {
                    if (cnt < 64) idxs[cnt++] = j;
                    visited[j] = 1;
                }
            }
            if (cnt >= 2) {
                uint16_t mat[16] = {0};
                for (int t = 0; t < cnt; ++t) {
                    uint16_t a = terms[idxs[t]].m[m1], b = terms[idxs[t]].m[m2];
                    for (int r = 0; r < n; ++r)
                        if ((a >> r) & 1) mat[r] ^= b;
                }
                uint16_t basis_row[16], col_mask[16] = {0};
                int pivot_col[16], rank = 0;
                for (int r = 0; r < n; ++r) {
                    uint16_t cur = mat[r], comb = 0;
                    for (int k = 0; k < rank; ++k) {
                        if ((cur >> pivot_col[k]) & 1) { cur ^= basis_row[k]; comb ^= (1u << k); }
                    }
                    if (cur != 0) {
                        basis_row[rank] = cur;
                        pivot_col[rank] = __builtin_ctz(cur);
                        comb |= (1u << rank);
                        rank++;
                    }
                    for (int k = 0; k < rank; ++k)
                        if ((comb >> k) & 1) col_mask[k] |= (1u << r);
                }
                if (rank < cnt) {
                    for (int k = 0; k < rank; ++k) {
                        terms[idxs[k]].m[mode] = key;
                        terms[idxs[k]].m[m1] = col_mask[k];
                        terms[idxs[k]].m[m2] = basis_row[k];
                    }
                    for (int k = rank; k < cnt; ++k) terms[idxs[k]].m[0] = 0;
                    reduce_scheme(terms);
                    any = true;
                    break;
                }
            }
        }
        if (any) break;
    }
    return any;
}

// Also check: 1-step flip that creates a zero or 2-mode collision!
static bool try_greedy_reducing_flip(std::vector<Term>& terms, int n) {
    int R = (int)terms.size();
    for (int mode = 0; mode < 3; ++mode) {
        int m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
        for (int i = 0; i < R; ++i) {
            uint16_t key = terms[i].m[mode];
            for (int j = i + 1; j < R; ++j) {
                if (terms[j].m[mode] != key) continue;
                uint16_t a1 = terms[i].m[m1], b1 = terms[i].m[m2];
                uint16_t a2 = terms[j].m[m1], b2 = terms[j].m[m2];
                uint16_t xa = a1 ^ a2, xb = b1 ^ b2;
                if (xa == 0 || xb == 0) {
                    terms[i].m[m1] = xa; terms[j].m[m2] = xb;
                    reduce_scheme(terms);
                    return true;
                }
                for (int k = 0; k < R; ++k) {
                    if (k == i || k == j) continue;
                    uint16_t km = terms[k].m[mode], k1 = terms[k].m[m1], k2 = terms[k].m[m2];
                    if ((km == key && (k1 == xa || k2 == xb)) ||
                        (k1 == xa && k2 == b1) || (k1 == a2 && k2 == xb)) {
                        terms[i].m[m1] = xa; terms[j].m[m2] = xb;
                        reduce_scheme(terms);
                        return true;
                    }
                    if ((km == key && (k1 == xa || k2 == xb)) ||
                        (k1 == a1 && k2 == xb) || (k1 == xa && k2 == b2)) {
                        terms[i].m[m2] = xb; terms[j].m[m1] = xa;
                        reduce_scheme(terms);
                        return true;
                    }
                }
            }
        }
    }
    return reduce_buckets(terms, n);
}

// Try a 2-step reduction: if any 1-step flip produces a state where try_greedy_reducing_flip succeeds!
// (Fast bounded version: test up to max_checks random flips)
static bool try_two_step_reduction(std::vector<Term>& terms, int n, Rng& rng, int max_checks) {
    int R = (int)terms.size();
    struct Pair { uint8_t mode, i, j; };
    Pair pairs[4096];
    int n_pairs = 0;
    for (int mode = 0; mode < 3; ++mode) {
        for (int i = 0; i < R; ++i) {
            uint16_t key = terms[i].m[mode];
            for (int j = i + 1; j < R; ++j) {
                if (terms[j].m[mode] == key && n_pairs < 4096)
                    pairs[n_pairs++] = {(uint8_t)mode, (uint8_t)i, (uint8_t)j};
            }
        }
    }
    if (n_pairs == 0) return false;
    int checks = std::min(n_pairs, max_checks);
    for (int c = 0; c < checks; ++c) {
        const auto& p = (checks == n_pairs) ? pairs[c] : pairs[rng.rand_u32(n_pairs)];
        int mode = p.mode, m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
        for (int dir = 0; dir < 2; ++dir) {
            auto backup = terms;
            if (dir == 0) {
                terms[p.i].m[m1] ^= terms[p.j].m[m1];
                terms[p.j].m[m2] ^= terms[p.i].m[m2];
            } else {
                terms[p.i].m[m2] ^= terms[p.j].m[m2];
                terms[p.j].m[m1] ^= terms[p.i].m[m1];
            }
            reduce_scheme(terms);
            if ((int)terms.size() < R || try_greedy_reducing_flip(terms, n)) {
                return true;
            }
            terms = std::move(backup);
        }
    }
    return false;
}

// Hub-split: pick a mode and a target hub vector `hub` (either existing or XOR of 2 existing),
// and split `count` distinct terms onto `hub`, immediately creating a massive flip cluster!
static void do_hub_split(std::vector<Term>& terms, Rng& rng, int count) {
    int R = (int)terms.size();
    if (R < 3) return;
    int mode = rng.rand_u32(3);
    int m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
    // Choose hub: 50% existing vector, 50% XOR of two existing vectors (to hit triangles!)
    uint16_t hub;
    if (rng.next() & 1) {
        hub = terms[rng.rand_u32(R)].m[mode];
    } else {
        int a = rng.rand_u32(R);
        int b = rng.rand_u32(R - 1);
        if (b >= a) b++;
        hub = terms[a].m[mode] ^ terms[b].m[mode];
        if (!hub) hub = terms[a].m[mode];
    }
    for (int s = 0; s < count; ++s) {
        int i = rng.rand_u32((uint32_t)terms.size());
        if (terms[i].m[mode] == hub) continue;
        // Split term i into (terms[i].m[mode] ^ hub) and hub
        Term t_new = terms[i];
        terms[i].m[mode] ^= hub;
        t_new.m[mode] = hub;
        terms.push_back(t_new);
    }
    reduce_scheme(terms);
}

// Standard plus transition on random (i, j)
static void do_plus_transition(std::vector<Term>& terms, Rng& rng) {
    int R = (int)terms.size();
    if (R < 2) return;
    int i = rng.rand_u32(R);
    int j = rng.rand_u32(R - 1);
    if (j >= i) j++;
    static const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    int p = rng.rand_u32(6);
    int m0 = perms[p][0], m1 = perms[p][1], m2 = perms[p][2];
    uint16_t ui = terms[i].m[m0], vi = terms[i].m[m1], wi = terms[i].m[m2];
    uint16_t uj = terms[j].m[m0], vj = terms[j].m[m1], wj = terms[j].m[m2];
    Term t3;
    t3.m[m0] = ui; t3.m[m1] = vj; t3.m[m2] = wi ^ wj;
    terms[i].m[m1] = vi ^ vj;
    terms[j].m[m0] = ui ^ uj;
    terms.push_back(t3);
    reduce_scheme(terms);
}

// Random flip; optionally prefer flips that INCREASE or KEEP high pair count? No, fast uniform flip!
static bool do_random_flip(std::vector<Term>& terms, Rng& rng, uint32_t& last_key) {
    int R = (int)terms.size();
    struct Pair { uint8_t mode, i, j; };
    Pair pairs[4096];
    int n_pairs = 0;
    for (int mode = 0; mode < 3; ++mode) {
        for (int i = 0; i < R; ++i) {
            uint16_t key = terms[i].m[mode];
            for (int j = i + 1; j < R; ++j) {
                if (terms[j].m[mode] == key && n_pairs < 4096)
                    pairs[n_pairs++] = {(uint8_t)mode, (uint8_t)i, (uint8_t)j};
            }
        }
    }
    if (n_pairs == 0) return false;
    int pick = rng.rand_u32(n_pairs);
    for (int t = 0; t < 4 && n_pairs > 1; ++t) {
        uint32_t hk = (pairs[pick].mode << 16) | (pairs[pick].i << 8) | pairs[pick].j;
        if (hk != last_key) break;
        pick = rng.rand_u32(n_pairs);
    }
    const auto& p = pairs[pick];
    last_key = (p.mode << 16) | (p.i << 8) | p.j;
    int mode = p.mode, m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
    int i = p.i, j = p.j;
    if (rng.next() & 1) std::swap(i, j);
    if (rng.next() & 1) std::swap(m1, m2);
    terms[i].m[m1] ^= terms[j].m[m1];
    terms[j].m[m2] ^= terms[i].m[m2];
    return true;
}

static std::vector<Term> load_seed_file(const std::string& path) {
    std::vector<Term> terms;
    std::ifstream in(path);
    uint32_t u, v, w;
    while (in >> std::hex >> u >> v >> w) {
        terms.push_back({{(uint16_t)u, (uint16_t)v, (uint16_t)w}});
    }
    return terms;
}

static void save_terms(const std::string& path, const std::vector<Term>& terms) {
    std::ofstream out(path);
    for (const auto& t : terms) {
        out << std::hex << std::setfill('0') << std::setw(3) << t.m[0] << " "
            << std::setw(3) << t.m[1] << " "
            << std::setw(3) << t.m[2] << "\n";
    }
}

int main(int argc, char** argv) {
    int n = 12;
    uint32_t mod = 0x1053;
    double seconds = 60.0;
    std::vector<std::string> seed_paths;
    std::string out_path = "best_v3.txt";
    int max_slack = 10;
    int threads = omp_get_max_threads();
    uint64_t salt = 0xCAFEBABE2026ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--n" && i + 1 < argc) n = std::stoi(argv[++i]);
        else if (a == "--mod" && i + 1 < argc) mod = std::stoul(argv[++i], nullptr, 0);
        else if (a == "--sec" && i + 1 < argc) seconds = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed_paths.push_back(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--slack" && i + 1 < argc) max_slack = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--salt" && i + 1 < argc) salt = std::stoull(argv[++i], nullptr, 0);
    }

    auto T = build_target_tensor(n, mod);
    std::vector<std::vector<Term>> elite_pool;
    int best_rank = 1000000;
    std::vector<Term> best_scheme;

    for (const auto& sp : seed_paths) {
        auto sc = load_seed_file(sp);
        if (!verify_terms(sc, n, T)) {
            std::cerr << "ERROR: seed " << sp << " failed verification!\n";
            return 1;
        }
        reduce_scheme(sc);
        elite_pool.push_back(sc);
        if ((int)sc.size() < best_rank) {
            best_rank = (int)sc.size();
            best_scheme = sc;
        }
    }
    if (elite_pool.empty()) {
        std::vector<Term> sb;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                uint16_t w = (uint16_t)gf_mul(1u << i, 1u << j, n, mod);
                if (w) sb.push_back({{(uint16_t)(1u << i), (uint16_t)(1u << j), w}});
            }
        elite_pool.push_back(sb);
        best_rank = (int)sb.size();
        best_scheme = sb;
    }

    save_terms(out_path, best_scheme);
    std::cout << "Flip-graph v3 (Hub-Split + Cascade) GF(2^" << n << ") mod 0x" << std::hex << mod << std::dec
              << " | seeds=" << elite_pool.size()
              << " | init best=" << best_rank
              << " | slack=" << max_slack
              << " | sec=" << seconds << " | threads=" << threads << "\n" << std::flush;

    std::atomic<int> global_best(best_rank);
    std::mutex pool_mtx;
    auto t0 = std::chrono::steady_clock::now();
    std::atomic<uint64_t> total_flips(0);
    std::atomic<uint64_t> total_episodes(0);

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        Rng rng(salt ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL));
        uint64_t local_flips = 0, local_ep = 0;

        // Diverse annealing schedules across the 32 threads!
        int my_slack = 1 + (tid % max_slack);
        int my_walk = 250 + (tid % 8) * 400; // walk length before greedy compression
        int my_hub_style = tid % 3;          // 0: single hub split, 1: multi-mode hub splits, 2: classic plus

        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= seconds) break;

            // Sample starting point from elite pool
            std::vector<Term> cur;
            {
                std::lock_guard<std::mutex> lk(pool_mtx);
                cur = elite_pool[rng.rand_u32((uint32_t)elite_pool.size())];
            }
            int start_best = global_best.load(std::memory_order_relaxed);
            uint32_t last_key = 0xFFFFFFFFu;

            // PHASE 1: EXCITE (raise rank by 1..my_slack creating rich flip web!)
            int target_kicks = 1 + rng.rand_u32(my_slack);
            if (my_hub_style == 0) {
                do_hub_split(cur, rng, target_kicks);
            } else if (my_hub_style == 1) {
                int half = std::max(1, target_kicks / 2);
                do_hub_split(cur, rng, half);
                do_hub_split(cur, rng, target_kicks - half);
            } else {
                for (int k = 0; k < target_kicks; ++k) do_plus_transition(cur, rng);
            }

            // PHASE 2: MIX (pure random flip walk with natural reduction, NO greedy undo!)
            for (int step = 0; step < my_walk; ++step) {
                if (!do_random_flip(cur, rng, last_key)) {
                    if ((int)cur.size() < start_best + my_slack) do_hub_split(cur, rng, 1);
                    else break;
                } else {
                    local_flips++;
                    reduce_scheme(cur);
                    if ((int)cur.size() < start_best) break;
                }
            }

            // PHASE 3: COOL / COMPRESS (alternating short walks + greedy 1-step + 2-step + bucket reductions!)
            for (int round = 0; round < 20; ++round) {
                while (try_greedy_reducing_flip(cur, n)) {}
                if ((int)cur.size() <= start_best + 2) {
                    if (try_two_step_reduction(cur, n, rng, 64)) {
                        while (try_greedy_reducing_flip(cur, n)) {}
                    }
                }
                if ((int)cur.size() < start_best) break;
                // Do a short cooling walk of 40..120 flips to unlock more reductions
                int cw = 40 + (round * 10);
                for (int s = 0; s < cw; ++s) {
                    if (!do_random_flip(cur, rng, last_key)) break;
                    local_flips++;
                    if (reduce_scheme(cur)) {
                        while (try_greedy_reducing_flip(cur, n)) {}
                    }
                }
            }
            while (try_greedy_reducing_flip(cur, n)) {}

            int r_now = (int)cur.size();
            int best_now = global_best.load(std::memory_order_relaxed);
            if (r_now < best_now) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                if (r_now < global_best.load() && verify_terms(cur, n, T)) {
                    global_best.store(r_now);
                    best_scheme = cur;
                    elite_pool.clear();
                    elite_pool.push_back(cur);
                    save_terms(out_path, best_scheme);
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "[" << std::fixed << std::setprecision(2) << el << "s] "
                              << "NEW BEST RANK = " << r_now
                              << " (thread " << tid << ", style=" << my_hub_style
                              << ", slack=" << my_slack << ", verified!)\n" << std::flush;
                }
            } else if (r_now <= best_now + 1) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                if (r_now <= global_best.load() + 1) {
                    if (elite_pool.size() < 256) elite_pool.push_back(cur);
                    else elite_pool[rng.rand_u32(256)] = cur;
                }
            }
            local_ep++;
        }
        total_flips.fetch_add(local_flips);
        total_episodes.fetch_add(local_ep);
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "DONE in " << std::fixed << std::setprecision(2) << elapsed << "s | "
              << "best_rank=" << best_scheme.size()
              << " | flips=" << total_flips.load()
              << " | episodes=" << total_episodes.load()
              << " | verified=" << (verify_terms(best_scheme, n, T) ? "YES" : "NO") << "\n";
    return 0;
}
