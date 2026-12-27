// Blazing-fast C++20 Kauers-Moosbauer Flip-Graph + Plus/Reduce Tensor Rank Breaker!
// Targets:
//   1. aligned_native (24 x 24 -> 48, start = 166 = 62 + 62 + 42) — called 360x in #40 (59,760 T)!
//   2. mul24          (24 x 24 -> 24, start = 99)                 — called 650+x in #40 (65,000 T)!
//   3. Wronskian      (12 x 12 -> 24, start = 62)                 — called 792x equiv in #40!
//   4. mul12          (12 x 12 -> 12, start = 42, non-GF(4) GF(8)-seed!)
//
// Each term is (uint32_t u, uint32_t v, uint64_t w).
// Operations:
//   - FLIP on shared u, v, or w (rank-preserving, exact over GF(2)!)
//   - REDUCE whenever two terms match on any 2 of (u, v, w) or any factor is 0 (R -> R - 1!)
//   - PLUS escape: split two terms on axis 0/1/2 (R -> R + 1), then random flip walk until REDUCE drops R!
//   - EXHAUSTIVE basis verification before reporting ANY rank reduction!
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct Term {
    uint32_t u, v;
    uint64_t w;
};

struct Solver {
    int nx, ny, nz;
    std::vector<uint64_t> target; // target[i * ny + j]
    std::vector<Term> best;
    std::mt19937_64 rng;

    bool verify(const std::vector<Term>& ts) const {
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                uint64_t acc = 0;
                for (const auto& t : ts) {
                    if (((t.u >> i) & 1U) && ((t.v >> j) & 1U)) acc ^= t.w;
                }
                if (acc != target[i * ny + j]) return false;
            }
        }
        return true;
    }

    int reduce_all(std::vector<Term>& ts) {
        int removed = 0;
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 0; i < ts.size(); ) {
                if (ts[i].u == 0 || ts[i].v == 0 || ts[i].w == 0) {
                    ts[i] = ts.back(); ts.pop_back();
                    removed++; changed = true;
                } else ++i;
            }
            for (size_t i = 0; i < ts.size() && !changed; ++i) {
                for (size_t j = i + 1; j < ts.size(); ++j) {
                    if (ts[i].u == ts[j].u && ts[i].v == ts[j].v) {
                        ts[i].w ^= ts[j].w;
                        ts[j] = ts.back(); ts.pop_back();
                        removed++; changed = true; break;
                    }
                    if (ts[i].u == ts[j].u && ts[i].w == ts[j].w) {
                        ts[i].v ^= ts[j].v;
                        ts[j] = ts.back(); ts.pop_back();
                        removed++; changed = true; break;
                    }
                    if (ts[i].v == ts[j].v && ts[i].w == ts[j].w) {
                        ts[i].u ^= ts[j].u;
                        ts[j] = ts.back(); ts.pop_back();
                        removed++; changed = true; break;
                    }
                }
            }
        }
        return removed;
    }

    // Attempt one random flip (matching u, v, or w). Returns true if flip happened.
    bool random_flip(std::vector<Term>& ts) {
        int R = (int)ts.size();
        // Collect matching pairs quickly via linear scan of a random pivot or sample
        // For R <= 170, scanning from a random index i takes ~100ns!
        for (int tries = 0; tries < 24; ++tries) {
            int i = (int)(rng() % R);
            int axis = (int)(rng() % 3);
            uint32_t ui = ts[i].u, vi = ts[i].v;
            uint64_t wi = ts[i].w;
            int matches[200];
            int mc = 0;
            if (axis == 0) {
                for (int j = 0; j < R; ++j) if (j != i && ts[j].u == ui) matches[mc++] = j;
            } else if (axis == 1) {
                for (int j = 0; j < R; ++j) if (j != i && ts[j].v == vi) matches[mc++] = j;
            } else {
                for (int j = 0; j < R; ++j) if (j != i && ts[j].w == wi) matches[mc++] = j;
            }
            if (mc > 0) {
                int j = matches[rng() % mc];
                bool dir = (rng() & 1);
                if (axis == 0) {
                    // (u, v1, w1) + (u, v2, w2) -> (u, v1^v2, w1) + (u, v2, w1^w2)
                    if (dir) { ts[i].v ^= ts[j].v; ts[j].w ^= ts[i].w; }
                    else     { ts[j].v ^= ts[i].v; ts[i].w ^= ts[j].w; }
                } else if (axis == 1) {
                    if (dir) { ts[i].u ^= ts[j].u; ts[j].w ^= ts[i].w; }
                    else     { ts[j].u ^= ts[i].u; ts[i].w ^= ts[j].w; }
                } else {
                    if (dir) { ts[i].u ^= ts[j].u; ts[j].v ^= ts[i].v; }
                    else     { ts[j].u ^= ts[i].u; ts[i].v ^= ts[j].v; }
                }
                return true;
            }
        }
        return false;
    }

    void plus_move(std::vector<Term>& ts) {
        int R = (int)ts.size();
        int i = (int)(rng() % R);
        int j = (int)(rng() % (R - 1));
        if (j >= i) j++;
        int axis = (int)(rng() % 3);
        Term a = ts[i], b = ts[j];
        if (axis == 0) {
            // (u1,v1,w1)+(u2,v2,w2) = (u1, v1^v2, w1) + (u1^u2, v2, w2) + (u1, v2, w1^w2)
            ts[i] = {a.u, a.v ^ b.v, a.w};
            ts[j] = {a.u ^ b.u, b.v, b.w};
            ts.push_back({a.u, b.v, a.w ^ b.w});
        } else if (axis == 1) {
            ts[i] = {a.u ^ b.u, a.v, a.w};
            ts[j] = {b.u, a.v ^ b.v, b.w};
            ts.push_back({b.u, a.v, a.w ^ b.w});
        } else {
            ts[i] = {a.u, a.v ^ b.v, a.w};
            ts[j] = {b.u, b.v, a.w ^ b.w};
            ts.push_back({a.u ^ b.u, b.v, a.w});
        }
    }

    void search(const std::string& name, const std::string& out_file, int max_steps, int plus_limit) {
        std::vector<Term> cur = best;
        reduce_all(cur);
        if (cur.size() < best.size()) {
            best = cur;
        }
        std::cout << "[" << name << "] start R=" << best.size() << " (nx=" << nx << ", ny=" << ny << ", nz=" << nz << ") verified=" << verify(best) << std::endl;
        long long total_flips = 0, total_pluses = 0, total_reduces = 0;
        int stale = 0;
        for (int step = 0; step < max_steps; ++step) {
            // Try flips first
            bool flipped = random_flip(cur);
            if (flipped) {
                total_flips++;
                int rem = reduce_all(cur);
                if (rem > 0) {
                    total_reduces += rem;
                    if (cur.size() < best.size()) {
                        if (!verify(cur)) {
                            std::cerr << "BUG: verify failed!" << std::endl;
                            return;
                        }
                        best = cur;
                        stale = 0;
                        std::cout << "  *** [" << name << "] BREAKTHROUGH R=" << best.size()
                                  << " at step=" << step << " (flips=" << total_flips << ") VERIFIED! ***" << std::endl;
                        std::ofstream out(out_file);
                        out << nx << " " << ny << " " << nz << " " << best.size() << "\n";
                        for (const auto& t : best) out << t.u << " " << t.v << " " << t.w << "\n";
                    }
                }
            }
            // Occasional plus move to cross valleys (or if no flip available!)
            if (!flipped || (step % 40 == 0 && (int)cur.size() < (int)best.size() + plus_limit)) {
                if ((int)cur.size() < (int)best.size() + plus_limit) {
                    plus_move(cur);
                    total_pluses++;
                    // Do 15 immediate flips WITHOUT reducing the just-added term back? Actually reduce_all only merges duplicates!
                    for (int k = 0; k < 20; ++k) {
                        if (random_flip(cur)) total_flips++;
                    }
                    int rem = reduce_all(cur);
                    total_reduces += rem;
                    if (cur.size() < best.size()) {
                        if (!verify(cur)) { std::cerr << "BUG!" << std::endl; return; }
                        best = cur;
                        stale = 0;
                        std::cout << "  *** [" << name << "] BREAKTHROUGH R=" << best.size()
                                  << " at step=" << step << " (flips=" << total_flips << ") VERIFIED! ***" << std::endl;
                        std::ofstream out(out_file);
                        out << nx << " " << ny << " " << nz << " " << best.size() << "\n";
                        for (const auto& t : best) out << t.u << " " << t.v << " " << t.w << "\n";
                    }
                }
            }
            stale++;
            if (stale > 30000) {
                cur = best;
                // Do a burst of 2..4 plus moves + 200 flips to jump far!
                int burst = 1 + (int)(rng() % plus_limit);
                for (int b = 0; b < burst; ++b) plus_move(cur);
                for (int k = 0; k < 300; ++k) if (random_flip(cur)) total_flips++;
                reduce_all(cur);
                stale = 0;
            }
        }
        std::cout << "[" << name << "] DONE: best R=" << best.size()
                  << " (flips=" << total_flips << ", plus=" << total_pluses << ", red=" << total_reduces << ")" << std::endl;
    }
};

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    std::string in_file = argv[1];
    std::string out_file = argv[2];
    int steps = std::atoi(argv[3]);
    uint64_t seed = std::strtoull(argv[4], nullptr, 10);
    std::ifstream in(in_file);
    Solver s;
    s.rng.seed(seed);
    int R;
    in >> s.nx >> s.ny >> s.nz >> R;
    s.best.resize(R);
    for (int i = 0; i < R; ++i) in >> s.best[i].u >> s.best[i].v >> s.best[i].w;
    s.target.assign(s.nx * s.ny, 0);
    for (int i = 0; i < s.nx; ++i) {
        for (int j = 0; j < s.ny; ++j) {
            uint64_t acc = 0;
            for (const auto& t : s.best) if (((t.u >> i) & 1U) && ((t.v >> j) & 1U)) acc ^= t.w;
            s.target[i * s.ny + j] = acc;
        }
    }
    s.search(in_file, out_file, steps, 4);
    return 0;
}
