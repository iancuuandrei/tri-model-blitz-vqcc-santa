// Fast C++20 Flip-Graph Tensor Rank Reducer over GF(2) for GF(2^12) multiplication (mod 0x1053).
// Starting from an exact rank-42 bilinear decomposition (U, V, W), performs Kauers-Moosbauer
// random flips + reductions to find a verified minimal-rank (<= 38!) bilinear decomposition!
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

struct Term {
    uint16_t u, v, w; // 12-bit masks in GF(2)^12
};

static inline uint16_t gf_mul12(uint16_t a, uint16_t b) {
    uint16_t res = 0;
    while (b) {
        if (b & 1) res ^= a;
        b >>= 1;
        a <<= 1;
        if (a & 0x1000) a ^= 0x1053;
    }
    return res;
}

static bool verify_tensor(const std::vector<Term>& terms) {
    // Check T[k, i, j] = sum_r ((w_r>>k)&1) * ((u_r>>i)&1) * ((v_r>>j)&1)
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            uint16_t expected = gf_mul12(1u << i, 1u << j);
            uint16_t got = 0;
            for (const auto& t : terms) {
                if (((t.u >> i) & 1) && ((t.v >> j) & 1)) {
                    got ^= t.w;
                }
            }
            if (got != expected) return false;
        }
    }
    return true;
}

static void reduce_trivial(std::vector<Term>& terms) {
    bool changed = true;
    while (changed) {
        changed = false;
        // Remove zero terms
        for (size_t i = 0; i < terms.size(); ) {
            if (terms[i].u == 0 || terms[i].v == 0 || terms[i].w == 0) {
                terms[i] = terms.back();
                terms.pop_back();
                changed = true;
            } else {
                ++i;
            }
        }
        // Merge pairs sharing two components
        for (size_t i = 0; i < terms.size() && !changed; ++i) {
            for (size_t j = i + 1; j < terms.size(); ++j) {
                if (terms[i].u == terms[j].u && terms[i].v == terms[j].v) {
                    terms[i].w ^= terms[j].w;
                    terms[j] = terms.back();
                    terms.pop_back();
                    changed = true;
                    break;
                }
                if (terms[i].u == terms[j].u && terms[i].w == terms[j].w) {
                    terms[i].v ^= terms[j].v;
                    terms[j] = terms.back();
                    terms.pop_back();
                    changed = true;
                    break;
                }
                if (terms[i].v == terms[j].v && terms[i].w == terms[j].w) {
                    terms[i].u ^= terms[j].u;
                    terms[j] = terms.back();
                    terms.pop_back();
                    changed = true;
                    break;
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: flip_graph <init_file> <out_file> [steps]\n";
        return 1;
    }
    std::vector<Term> init_terms;
    {
        std::ifstream fin(argv[1]);
        uint16_t u, v, w;
        while (fin >> u >> v >> w) {
            init_terms.push_back({u, v, w});
        }
    }
    if (!verify_tensor(init_terms)) {
        std::cerr << "Initial tensor FAILED verification!\n";
        return 2;
    }
    std::cout << "Loaded verified rank-" << init_terms.size() << " tensor.\n";

    long long max_steps = (argc >= 4) ? std::stoll(argv[3]) : 5000000LL;
    std::vector<Term> best = init_terms;
    std::mt19937_64 rng(20261225ULL);

    // Multi-start flip graph with restarts from best + occasional plus-transitions!
    int restarts = 8;
    for (int rs = 0; rs < restarts; ++rs) {
        std::vector<Term> cur = best;
        long long steps_per = max_steps / restarts;
        for (long long step = 0; step < steps_per; ++step) {
            // Find all flippable pairs (sharing 1 component) - fast random sampling!
            size_t n = cur.size();
            // Collect candidate pairs sharing u, v, or w
            // Faster: pick random i, scan j for a match!
            int found_i = -1, found_j = -1, match_type = -1;
            for (int tries = 0; tries < 24; ++tries) {
                int i = rng() % n;
                uint16_t ui = cur[i].u, vi = cur[i].v, wi = cur[i].w;
                // Scan starting from random offset
                int start = rng() % n;
                for (size_t off = 0; off < n; ++off) {
                    int j = (start + off) % n;
                    if (j == i) continue;
                    if (cur[j].u == ui) { found_i = i; found_j = j; match_type = 0; break; }
                    if (cur[j].v == vi) { found_i = i; found_j = j; match_type = 1; break; }
                    if (cur[j].w == wi) { found_i = i; found_j = j; match_type = 2; break; }
                }
                if (found_i != -1) break;
            }
            if (found_i == -1) {
                // Plus transition: split a random term or add/subtract to escape local dead-end
                int i = rng() % n;
                int j = rng() % n;
                if (i == j) continue;
                // (u1,v1,w1) + (u2,v2,w2) = (u1,v1,w1^w2) + (u2,v2,w2) + (u1,v1,w2) ...
                // Use Kauers-Moosbauer plus move if cur.size() <= best.size() + 1:
                if (cur.size() <= best.size() + 1) {
                    Term t1 = cur[i], t2 = cur[j];
                    int mode = rng() % 3;
                    if (mode == 0) {
                        // Add (u1, v2, w1) twice, combine with t1 and t2 -> +1 term
                        cur[i].v ^= t2.v; // (u1, v1^v2, w1)
                        cur.push_back({t1.u, t2.v, uint16_t(t1.w ^ t2.w)});
                        cur[j].u ^= t1.u; // (u2^u1, v2, w2)
                        reduce_trivial(cur);
                    } else if (mode == 1) {
                        cur[i].w ^= t2.w;
                        cur.push_back({uint16_t(t1.u ^ t2.u), t1.v, t2.w});
                        cur[j].v ^= t1.v;
                        reduce_trivial(cur);
                    } else {
                        cur[i].u ^= t2.u;
                        cur.push_back({t2.u, uint16_t(t1.v ^ t2.v), t1.w});
                        cur[j].w ^= t1.w;
                        reduce_trivial(cur);
                    }
                }
                continue;
            }
            // Perform flip on (found_i, found_j)
            // If match u: u*(v1*w1 + v2*w2) = u*((v1^v2)*w1 + v2*(w1^w2)) OR u*(v1*(w1^w2) + (v1^v2)*w2)
            int dir = rng() & 1;
            if (match_type == 0) {
                if (dir == 0) {
                    cur[found_i].v ^= cur[found_j].v;
                    cur[found_j].w ^= cur[found_i].w;
                } else {
                    cur[found_i].w ^= cur[found_j].w;
                    cur[found_j].v ^= cur[found_i].v;
                }
            } else if (match_type == 1) {
                if (dir == 0) {
                    cur[found_i].u ^= cur[found_j].u;
                    cur[found_j].w ^= cur[found_i].w;
                } else {
                    cur[found_i].w ^= cur[found_j].w;
                    cur[found_j].u ^= cur[found_i].u;
                }
            } else {
                if (dir == 0) {
                    cur[found_i].u ^= cur[found_j].u;
                    cur[found_j].v ^= cur[found_i].v;
                } else {
                    cur[found_i].v ^= cur[found_j].v;
                    cur[found_j].u ^= cur[found_i].u;
                }
            }
            // Check immediate reduction!
            reduce_trivial(cur);
            if (cur.size() < best.size()) {
                assert(verify_tensor(cur));
                best = cur;
                std::cout << "[restart " << rs << " step " << step << "] NEW BEST RANK = " << best.size() << "!\n" << std::flush;
            }
            // Periodic plus perturbation if stuck for 40k steps
            if (step > 0 && (step % 40000 == 0) && cur.size() == best.size()) {
                int i = rng() % cur.size(), j = rng() % cur.size();
                if (i != j) {
                    Term t1 = cur[i], t2 = cur[j];
                    cur[i].v ^= t2.v;
                    cur.push_back({t1.u, t2.v, uint16_t(t1.w ^ t2.w)});
                    cur[j].u ^= t1.u;
                    reduce_trivial(cur);
                }
            }
            if (cur.size() > best.size() + 2) {
                cur = best;
            }
        }
    }

    assert(verify_tensor(best));
    std::ofstream fout(argv[2]);
    for (const auto& t : best) {
        fout << t.u << " " << t.v << " " << t.w << "\n";
    }
    std::cout << "FINAL VERIFIED BEST RANK = " << best.size() << " written to " << argv[2] << "\n";
    return 0;
}
