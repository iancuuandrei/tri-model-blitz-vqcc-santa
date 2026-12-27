// Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
// SPDX-License-Identifier: Apache-2.0
// Clean-from-source GF(2^16) Lovasz linear matroid parity accelerator for fullxor_compiler.py.

#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

namespace {

struct GF16Table {
    uint16_t exp[2 * 65535];
    uint16_t log[65536];
    GF16Table() {
        uint32_t v = 1;
        for (int i = 0; i < 65535; ++i) {
            exp[i] = exp[i + 65535] = static_cast<uint16_t>(v);
            log[v] = static_cast<uint16_t>(i);
            v <<= 1;
            if (v & 0x10000) v ^= 0x1100B;
        }
        log[0] = 0;
    }
    inline uint16_t mul(uint16_t a, uint16_t b) const {
        return (a && b) ? exp[static_cast<int>(log[a]) + static_cast<int>(log[b])] : 0;
    }
    inline uint16_t inv(uint16_t a) const {
        return exp[65535 - static_cast<int>(log[a])];
    }
};

static const GF16Table GF16;

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 0x2545F4914F6CDD1DULL) {
        if (!s) s = 0x123456789ABCDEFULL;
    }
    inline uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    inline uint16_t nz16() {
        uint16_t v;
        do { v = static_cast<uint16_t>(next()); } while (!v);
        return v;
    }
};

static int gf16_rank_flat(std::vector<uint16_t>& M, int u) {
    int r = 0;
    for (int c = 0; c < u && r < u; ++c) {
        int p = r;
        while (p < u && M[p * u + c] == 0) ++p;
        if (p == u) continue;
        if (p != r) {
            uint16_t* row_p = &M[p * u + c];
            uint16_t* row_r = &M[r * u + c];
            for (int j = 0; j < u - c; ++j) std::swap(row_p[j], row_r[j]);
        }
        const uint16_t* row_r = &M[r * u];
        const uint16_t iv = GF16.inv(row_r[c]);
        for (int i = r + 1; i < u; ++i) {
            uint16_t* row_i = &M[i * u];
            const uint16_t a = row_i[c];
            if (!a) continue;
            const uint16_t f = GF16.mul(a, iv);
            const int lf = GF16.log[f];
            row_i[c] = 0;
            for (int j = c + 1; j < u; ++j) {
                const uint16_t v = row_r[j];
                if (v) row_i[j] ^= GF16.exp[lf + GF16.log[v]];
            }
        }
        ++r;
    }
    return r;
}

static int parity_rank_blocks(
    int n_blocks,
    const int* block_off,
    const int* block_len,
    const uint8_t* vecs, // total_vecs x u
    const uint8_t* active,
    int u,
    uint64_t seed
) {
    XorShift64 rng(seed);
    std::vector<uint16_t> M(static_cast<size_t>(u) * u, 0);
    std::vector<int> nz_a, nz_c;
    nz_a.reserve(u);
    nz_c.reserve(u);
    for (int b = 0; b < n_blocks; ++b) {
        if (active && !active[b]) continue;
        const int off = block_off[b];
        const int d = block_len[b];
        if (d < 2) continue;
        for (int i = 0; i < d; ++i) {
            const uint8_t* ai = vecs + static_cast<size_t>(off + i) * u;
            nz_a.clear();
            for (int p = 0; p < u; ++p) if (ai[p]) nz_a.push_back(p);
            for (int j = i + 1; j < d; ++j) {
                const uint8_t* cj = vecs + static_cast<size_t>(off + j) * u;
                const uint16_t z = rng.nz16();
                nz_c.clear();
                for (int q = 0; q < u; ++q) if (cj[q]) nz_c.push_back(q);
                // M ^= z * (a c^T + c a^T)
                for (int p : nz_a) {
                    uint16_t* row_p = &M[static_cast<size_t>(p) * u];
                    for (int q : nz_c) {
                        row_p[q] ^= z;
                        M[static_cast<size_t>(q) * u + p] ^= z;
                    }
                }
            }
        }
    }
    return gf16_rank_flat(M, u);
}

} // namespace

extern "C" {

int c_parity_rank_blocks(
    int n_blocks,
    const int* block_off,
    const int* block_len,
    const uint8_t* vecs,
    int u,
    uint64_t seed
) {
    return parity_rank_blocks(n_blocks, block_off, block_len, vecs, nullptr, u, seed);
}

// Full self-reduction in C++: drops redundant blocks and shrinks each block via random hyperplanes.
// Writes reduced (s, y) pairs to out_s, out_y1, out_y2 (max_pairs capacity), returns number of pairs.
int c_parity_self_reduce(
    int n_blocks,
    const int* block_s,
    const int* block_off,
    const int* block_len,
    const uint32_t* all_ys,
    const uint8_t* all_vecs, // total_vecs x u
    int u,
    uint64_t seed,
    int* out_s,
    uint32_t* out_y1,
    uint32_t* out_y2,
    int max_pairs
) {
    struct Blk {
        int s;
        std::vector<uint32_t> ys;
        std::vector<uint8_t> vecs; // d x u
    };
    std::vector<Blk> blks;
    blks.reserve(n_blocks);
    for (int i = 0; i < n_blocks; ++i) {
        if (block_len[i] < 2) continue;
        Blk bk;
        bk.s = block_s[i];
        bk.ys.assign(all_ys + block_off[i], all_ys + block_off[i] + block_len[i]);
        bk.vecs.assign(
            all_vecs + static_cast<size_t>(block_off[i]) * u,
            all_vecs + static_cast<size_t>(block_off[i] + block_len[i]) * u
        );
        blks.push_back(std::move(bk));
    }
    if (blks.empty()) return 0;

    auto eval_rank = [&](const std::vector<Blk>& cur, uint64_t sd) -> int {
        XorShift64 rng(sd);
        std::vector<uint16_t> M(static_cast<size_t>(u) * u, 0);
        std::vector<int> nz_a, nz_c;
        nz_a.reserve(u);
        nz_c.reserve(u);
        for (const auto& bk : cur) {
            const int d = static_cast<int>(bk.ys.size());
            if (d < 2) continue;
            for (int i = 0; i < d; ++i) {
                const uint8_t* ai = &bk.vecs[static_cast<size_t>(i) * u];
                nz_a.clear();
                for (int p = 0; p < u; ++p) if (ai[p]) nz_a.push_back(p);
                for (int j = i + 1; j < d; ++j) {
                    const uint8_t* cj = &bk.vecs[static_cast<size_t>(j) * u];
                    const uint16_t z = rng.nz16();
                    nz_c.clear();
                    for (int q = 0; q < u; ++q) if (cj[q]) nz_c.push_back(q);
                    for (int p : nz_a) {
                        uint16_t* row_p = &M[static_cast<size_t>(p) * u];
                        for (int q : nz_c) {
                            row_p[q] ^= z;
                            M[static_cast<size_t>(q) * u + p] ^= z;
                        }
                    }
                }
            }
        }
        return gf16_rank_flat(M, u);
    };

    int r_max = std::max(eval_rank(blks, seed), eval_rank(blks, seed + 17));
    if (r_max == 0) return 0;

    // 1. Drop redundant blocks
    for (int i = static_cast<int>(blks.size()) - 1; i >= 0; --i) {
        std::vector<Blk> trial;
        trial.reserve(blks.size() - 1);
        for (int j = 0; j < static_cast<int>(blks.size()); ++j) {
            if (j != i) trial.push_back(blks[j]);
        }
        int rt = eval_rank(trial, seed + 1000 + 31 * static_cast<uint64_t>(i));
        if (rt < r_max) {
            rt = std::max(rt, eval_rank(trial, seed + 2000 + 31 * static_cast<uint64_t>(i)));
        }
        if (rt == r_max) blks = std::move(trial);
    }

    // 2. Shrink each block by random hyperplanes
    XorShift64 hrng(seed ^ 0xABCDEF12ULL);
    for (size_t i = 0; i < blks.size(); ++i) {
        for (;;) {
            const int d = static_cast<int>(blks[i].ys.size());
            if (d <= 2) break;
            bool shrunk = false;
            for (int att = 0; att < 8; ++att) {
                const int drop = static_cast<int>(hrng.next() % static_cast<uint64_t>(d));
                Blk nb;
                nb.s = blks[i].s;
                nb.ys.reserve(d - 1);
                nb.vecs.resize(static_cast<size_t>(d - 1) * u);
                int dst = 0;
                const uint32_t y_drop = blks[i].ys[drop];
                const uint8_t* v_drop = &blks[i].vecs[static_cast<size_t>(drop) * u];
                for (int j = 0; j < d; ++j) {
                    if (j == drop) continue;
                    uint32_t yj = blks[i].ys[j];
                    const uint8_t* vj = &blks[i].vecs[static_cast<size_t>(j) * u];
                    uint8_t* outv = &nb.vecs[static_cast<size_t>(dst) * u];
                    if (hrng.next() & 1ULL) {
                        yj ^= y_drop;
                        for (int p = 0; p < u; ++p) outv[p] = vj[p] ^ v_drop[p];
                    } else {
                        std::memcpy(outv, vj, static_cast<size_t>(u));
                    }
                    nb.ys.push_back(yj);
                    ++dst;
                }
                Blk saved = std::move(blks[i]);
                blks[i] = std::move(nb);
                int rt = eval_rank(blks, seed + 5000 + 97 * i + 7 * static_cast<uint64_t>(att));
                if (rt < r_max) {
                    rt = std::max(rt, eval_rank(blks, seed + 7000 + 97 * i + 7 * static_cast<uint64_t>(att)));
                }
                if (rt == r_max) {
                    shrunk = true;
                    break;
                }
                blks[i] = std::move(saved);
            }
            if (!shrunk) break;
        }
    }

    int np = 0;
    for (const auto& bk : blks) {
        for (size_t j = 0; j + 1 < bk.ys.size(); j += 2) {
            if (np < max_pairs) {
                out_s[np] = bk.s;
                out_y1[np] = bk.ys[j];
                out_y2[np] = bk.ys[j + 1];
                ++np;
            }
        }
    }
    return np;
}

} // extern "C"
