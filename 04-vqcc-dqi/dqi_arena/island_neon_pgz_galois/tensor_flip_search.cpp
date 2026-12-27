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

struct Term { uint16_t m[3]; };

static bool verify_tensor(const std::vector<Term>& terms, int n0, int n1, const std::vector<std::vector<uint16_t>>& T) {
    std::vector<std::vector<uint16_t>> G(n0, std::vector<uint16_t>(n1, 0));
    for (const auto& t : terms) {
        uint16_t u = t.m[0], v = t.m[1], w = t.m[2];
        if (!u || !v || !w) return false;
        for (int i = 0; i < n0; ++i)
            if ((u >> i) & 1)
                for (int j = 0; j < n1; ++j)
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
            if (!terms[i].m[0] || !terms[i].m[1] || !terms[i].m[2]) {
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

static bool reduce_buckets(std::vector<Term>& terms, int nmax) {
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
                    for (int r = 0; r < nmax; ++r)
                        if ((a >> r) & 1) mat[r] ^= b;
                }
                uint16_t basis_row[16], col_mask[16] = {0};
                int pivot_col[16], rank = 0;
                for (int r = 0; r < nmax; ++r) {
                    uint16_t cur = mat[r], comb = 0;
                    for (int k = 0; k < rank; ++k)
                        if ((cur >> pivot_col[k]) & 1) { cur ^= basis_row[k]; comb ^= (1u << k); }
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

static bool try_greedy_reducing_flip(std::vector<Term>& terms, int nmax) {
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
    return reduce_buckets(terms, nmax);
}

static void do_hub_split(std::vector<Term>& terms, Rng& rng, int count) {
    int R = (int)terms.size();
    if (R < 2) return;
    int mode = rng.rand_u32(3);
    int m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
    if (rng.next() & 1) std::swap(m1, m2);
    // Pick an existing anchor term k whose vector in `mode` becomes the hub!
    int anchor = rng.rand_u32(R);
    uint16_t hub = terms[anchor].m[mode];
    for (int s = 0; s < count; ++s) {
        int curR = (int)terms.size();
        int i = rng.rand_u32(curR);
        if (i == anchor || terms[i].m[mode] == hub) {
            i = (anchor + 1 + rng.rand_u32(curR - 1)) % curR;
            if (terms[i].m[mode] == hub) continue;
        }
        // Split terms[i] onto hub, then IMMEDIATELY flip with anchor so it doesn't collapse back!
        Term t_new = terms[i];
        terms[i].m[mode] ^= hub;
        t_new.m[mode] = hub;
        // Flip (t_new, terms[anchor]) which both have m[mode] == hub:
        if (rng.next() & 1) {
            t_new.m[m1] ^= terms[anchor].m[m1];
            terms[anchor].m[m2] ^= t_new.m[m2];
        } else {
            t_new.m[m2] ^= terms[anchor].m[m2];
            terms[anchor].m[m1] ^= t_new.m[m1];
        }
        terms.push_back(t_new);
    }
    reduce_scheme(terms);
}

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

static void save_terms(const std::string& path, const std::vector<Term>& terms) {
    std::ofstream out(path);
    for (const auto& t : terms) {
        out << std::hex << std::setfill('0') << std::setw(3) << t.m[0] << " "
            << std::setw(3) << t.m[1] << " "
            << std::setw(3) << t.m[2] << "\n";
    }
}

static std::vector<Term> load_terms(const std::string& path) {
    std::vector<Term> terms;
    std::ifstream in(path);
    uint32_t u, v, w;
    while (in >> std::hex >> u >> v >> w) terms.push_back({{(uint16_t)u, (uint16_t)v, (uint16_t)w}});
    return terms;
}

int main(int argc, char** argv) {
    std::string tensor_file = "";
    std::vector<std::string> seed_paths;
    std::string out_path = "best_tensor.txt";
    double seconds = 10.0;
    int max_slack = 6;
    int threads = omp_get_max_threads();
    uint64_t salt = 0x1337BEEF2026ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tensor" && i + 1 < argc) tensor_file = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_paths.push_back(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--sec" && i + 1 < argc) seconds = std::stod(argv[++i]);
        else if (a == "--slack" && i + 1 < argc) max_slack = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--salt" && i + 1 < argc) salt = std::stoull(argv[++i], nullptr, 0);
    }

    std::ifstream tf(tensor_file);
    int n0, n1, n2;
    tf >> n0 >> n1 >> n2;
    std::vector<std::vector<uint16_t>> T(n0, std::vector<uint16_t>(n1, 0));
    for (int i = 0; i < n0; ++i)
        for (int j = 0; j < n1; ++j) {
            uint32_t val; tf >> std::hex >> val;
            T[i][j] = (uint16_t)val;
        }
    int nmax = std::max({n0, n1, n2});

    std::vector<std::vector<Term>> elite_pool;
    int best_rank = 1000000;
    std::vector<Term> best_scheme;
    for (const auto& sp : seed_paths) {
        auto sc = load_terms(sp);
        if (!verify_tensor(sc, n0, n1, T)) { std::cerr << "Seed verify failed: " << sp << "\n"; return 1; }
        reduce_scheme(sc);
        elite_pool.push_back(sc);
        if ((int)sc.size() < best_rank) { best_rank = (int)sc.size(); best_scheme = sc; }
    }
    if (elite_pool.empty()) {
        std::vector<Term> sb;
        for (int i = 0; i < n0; ++i)
            for (int j = 0; j < n1; ++j)
                if (T[i][j]) sb.push_back({{(uint16_t)(1u << i), (uint16_t)(1u << j), T[i][j]}});
        elite_pool.push_back(sb);
        best_rank = (int)sb.size();
        best_scheme = sb;
    }

    save_terms(out_path, best_scheme);
    std::cout << "Tensor (" << n0 << "x" << n1 << "x" << n2 << ") | init=" << best_rank
              << " | slack=" << max_slack << " | sec=" << seconds << "\n" << std::flush;

    std::atomic<int> global_best(best_rank);
    std::mutex pool_mtx;
    auto t0 = std::chrono::steady_clock::now();
    std::atomic<uint64_t> total_flips(0);

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        Rng rng(salt ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL));
        uint64_t local_flips = 0;
        int my_slack = 1 + (tid % max_slack);
        int my_walk = 500 + (tid % 8) * 1500;
        int my_cool_walk = 200 + (tid % 4) * 300;

        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= seconds) break;

            std::vector<Term> cur;
            {
                std::lock_guard<std::mutex> lk(pool_mtx);
                cur = elite_pool[rng.rand_u32((uint32_t)elite_pool.size())];
            }
            int start_best = global_best.load(std::memory_order_relaxed);
            uint32_t last_key = 0xFFFFFFFFu;

            // Excite with 1..my_slack hub splits across 1 or 2 modes
            int kicks = 1 + rng.rand_u32(my_slack);
            if (tid & 1) {
                do_hub_split(cur, rng, kicks);
            } else {
                int h1 = std::max(1, kicks / 2);
                do_hub_split(cur, rng, h1);
                if (kicks > h1) do_hub_split(cur, rng, kicks - h1);
            }

            // Fast pure-flip random walk!
            for (int step = 0; step < my_walk; ++step) {
                if (!do_random_flip(cur, rng, last_key)) {
                    if ((int)cur.size() < start_best + my_slack) do_hub_split(cur, rng, 1);
                    else break;
                } else {
                    local_flips++;
                    if (reduce_scheme(cur) && (int)cur.size() < start_best) break;
                }
            }

            // Fast greedy compression (NO slow O(R^5) 2-step!)
            while (try_greedy_reducing_flip(cur, nmax)) {}
            for (int step = 0; step < my_cool_walk && (int)cur.size() >= start_best; ++step) {
                if (!do_random_flip(cur, rng, last_key)) break;
                local_flips++;
                if ((step & 31) == 0 || reduce_scheme(cur)) {
                    while (try_greedy_reducing_flip(cur, nmax)) {}
                }
            }
            while (try_greedy_reducing_flip(cur, nmax)) {}

            int r_now = (int)cur.size();
            int best_now = global_best.load(std::memory_order_relaxed);
            if (r_now < best_now) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                if (r_now < global_best.load() && verify_tensor(cur, n0, n1, T)) {
                    global_best.store(r_now);
                    best_scheme = cur;
                    elite_pool.clear();
                    elite_pool.push_back(cur);
                    save_terms(out_path, best_scheme);
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "[" << std::fixed << std::setprecision(2) << el << "s] "
                              << "NEW BEST = " << r_now << " (tid=" << tid << ", verified!)\n" << std::flush;
                }
            } else if (r_now <= best_now) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                if (r_now <= global_best.load()) {
                    if (elite_pool.size() < 256) elite_pool.push_back(cur);
                    else elite_pool[rng.rand_u32(256)] = cur;
                }
            }
        }
        total_flips.fetch_add(local_flips);
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "DONE " << std::fixed << std::setprecision(2) << el << "s | best=" << best_scheme.size()
              << " | flips=" << total_flips.load() << " | ok=" << verify_tensor(best_scheme, n0, n1, T) << "\n";
    return 0;
}
