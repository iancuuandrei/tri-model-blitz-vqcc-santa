// Fast C++20 Flip-Graph starting from Karatsuba-63 (richly connected!) to find rank <= 39
// bilinear multiplication tensor for GF(2^12) mod 0x1053!
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

struct Term { uint16_t u, v, w; };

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
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            uint16_t expected = gf_mul12(1u << i, 1u << j);
            uint16_t got = 0;
            for (const auto& t : terms) {
                if (((t.u >> i) & 1) && ((t.v >> j) & 1)) got ^= t.w;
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
        for (size_t i = 0; i < terms.size(); ) {
            if (terms[i].u == 0 || terms[i].v == 0 || terms[i].w == 0) {
                terms[i] = terms.back();
                terms.pop_back();
                changed = true;
            } else ++i;
        }
        for (size_t i = 0; i < terms.size() && !changed; ++i) {
            for (size_t j = i + 1; j < terms.size(); ++j) {
                if (terms[i].u == terms[j].u && terms[i].v == terms[j].v) {
                    terms[i].w ^= terms[j].w; terms[j] = terms.back(); terms.pop_back(); changed = true; break;
                }
                if (terms[i].u == terms[j].u && terms[i].w == terms[j].w) {
                    terms[i].v ^= terms[j].v; terms[j] = terms.back(); terms.pop_back(); changed = true; break;
                }
                if (terms[i].v == terms[j].v && terms[i].w == terms[j].w) {
                    terms[i].u ^= terms[j].u; terms[j] = terms.back(); terms.pop_back(); changed = true; break;
                }
            }
        }
    }
}

static void plus_move(std::vector<Term>& cur, std::mt19937_64& rng) {
    size_t n = cur.size();
    if (n < 2) return;
    int i = rng() % n, j = rng() % n;
    if (i == j) return;
    Term t1 = cur[i], t2 = cur[j];
    int mode = rng() % 3;
    if (mode == 0) {
        cur[i].v ^= t2.v;
        cur.push_back({t1.u, t2.v, uint16_t(t1.w ^ t2.w)});
        cur[j].u ^= t1.u;
    } else if (mode == 1) {
        cur[i].w ^= t2.w;
        cur.push_back({uint16_t(t1.u ^ t2.u), t1.v, t2.w});
        cur[j].v ^= t1.v;
    } else {
        cur[i].u ^= t2.u;
        cur.push_back({t2.u, uint16_t(t1.v ^ t2.v), t1.w});
        cur[j].w ^= t1.w;
    }
    reduce_trivial(cur);
}

int main(int argc, char** argv) {
    std::vector<Term> init_terms;
    {
        std::ifstream fin(argv[1]);
        uint16_t u, v, w;
        while (fin >> u >> v >> w) init_terms.push_back({u, v, w});
    }
    assert(verify_tensor(init_terms));
    std::vector<Term> best = init_terms;
    std::mt19937_64 rng(998244353ULL);

    // 40 restarts: perturb best by +3..+6 plus moves, then do fast flip walk to drop below best!
    for (int rs = 0; rs < 40; ++rs) {
        std::vector<Term> cur = best;
        int n_plus = 3 + (rs % 5);
        for (int p = 0; p < n_plus; ++p) plus_move(cur, rng);

        for (int step = 0; step < 600000; ++step) {
            size_t n = cur.size();
            int fi = -1, fj = -1, mt = -1;
            // Collect a random flippable pair fast
            for (int tries = 0; tries < 20; ++tries) {
                int i = rng() % n;
                uint16_t ui = cur[i].u, vi = cur[i].v, wi = cur[i].w;
                int start = rng() % n;
                for (size_t off = 0; off < n; ++off) {
                    int j = (start + off) % n;
                    if (j == i) continue;
                    if (cur[j].u == ui) { fi = i; fj = j; mt = 0; break; }
                    if (cur[j].v == vi) { fi = i; fj = j; mt = 1; break; }
                    if (cur[j].w == wi) { fi = i; fj = j; mt = 2; break; }
                }
                if (fi != -1) break;
            }
            if (fi == -1) {
                if (cur.size() <= best.size() + 6) plus_move(cur, rng);
                else { cur = best; for (int p = 0; p < 4; ++p) plus_move(cur, rng); }
                continue;
            }
            int dir = rng() & 1;
            if (mt == 0) {
                if (dir == 0) { cur[fi].v ^= cur[fj].v; cur[fj].w ^= cur[fi].w; }
                else          { cur[fi].w ^= cur[fj].w; cur[fj].v ^= cur[fi].v; }
            } else if (mt == 1) {
                if (dir == 0) { cur[fi].u ^= cur[fj].u; cur[fj].w ^= cur[fi].w; }
                else          { cur[fi].w ^= cur[fj].w; cur[fj].u ^= cur[fi].u; }
            } else {
                if (dir == 0) { cur[fi].u ^= cur[fj].u; cur[fj].v ^= cur[fi].v; }
                else          { cur[fi].v ^= cur[fj].v; cur[fj].u ^= cur[fi].u; }
            }
            reduce_trivial(cur);
            if (cur.size() < best.size()) {
                assert(verify_tensor(cur));
                best = cur;
                std::cout << "[rs " << rs << " step " << step << "] NEW BEST RANK = " << best.size() << "!\n" << std::flush;
            }
            if (step % 50000 == 49999 && cur.size() >= best.size()) {
                plus_move(cur, rng);
                if (cur.size() > best.size() + 7) cur = best;
            }
        }
    }
    assert(verify_tensor(best));
    std::ofstream fout(argv[2]);
    for (const auto& t : best) fout << t.u << " " << t.v << " " << t.w << "\n";
    std::cout << "FINAL BEST RANK = " << best.size() << "\n";
    return 0;
}
