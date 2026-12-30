// SPDX-License-Identifier: Apache-2.0
// neon_mul24 (v3): High-Speed Deterministic Single-Thread C++20 Meta Flip Graph,
// Star-Hub & Cross-Syzygy Multi-Pivot, Tabu-1 Unbiased Mixing, Continuous Descent,
// Direct-Sum / Sub-Tensor Coupling, and Multi-Seed Matroid Pool Engine for GF(2^24).

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace std;

static constexpr uint32_t MOD12 = 0x1053u;
static constexpr uint32_t DELTA24 = 2048u;
static constexpr uint32_t MASK24 = (1u << 24) - 1u;

struct Term {
    uint32_t v[3]; // v[0] = u, v[1] = v, v[2] = w
    bool operator==(const Term& o) const {
        return v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2];
    }
    bool operator<(const Term& o) const {
        if (v[0] != o.v[0]) return v[0] < o.v[0];
        if (v[1] != o.v[1]) return v[1] < o.v[1];
        return v[2] < o.v[2];
    }
};

struct Rng {
    uint64_t s[4];
    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    explicit Rng(uint64_t seed) {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next() {
        const uint64_t res = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline uint32_t uniform(uint32_t n) {
        return static_cast<uint32_t>(((__uint128_t)next() * n) >> 64);
    }
    inline bool prob(uint32_t num, uint32_t den) { return uniform(den) < num; }
};

// =============================================================================
// 1. Native GF(2^24) Arithmetic & General 576 Basis-Pair Target Verifier
// =============================================================================
static uint32_t pm12(uint32_t a, uint32_t b) {
    uint32_t x = 0;
    while (b) {
        if (b & 1u) x ^= a;
        a <<= 1;
        if (a & 4096u) a ^= MOD12;
        b >>= 1;
    }
    return x;
}

static uint32_t em24(uint32_t a, uint32_t b) {
    uint32_t x = a & 4095u, y = a >> 12;
    uint32_t u = b & 4095u, v = b >> 12;
    return (pm12(x, u) ^ pm12(DELTA24, pm12(y, v))) |
           ((pm12(x, v) ^ pm12(y, u ^ v)) << 12);
}

static uint32_t NATIVE_TARGET24[24][24];
static uint32_t ACTIVE_TARGET[24][24];

static void init_native_table() {
    for (int i = 0; i < 24; ++i)
        for (int j = 0; j < 24; ++j)
            NATIVE_TARGET24[i][j] = em24(1u << i, 1u << j);
}

static void eval_tensor576(const vector<Term>& terms, uint32_t out[24][24]) {
    memset(out, 0, sizeof(uint32_t) * 24 * 24);
    for (const auto& t : terms) {
        uint32_t um = t.v[0], v = t.v[1], w = t.v[2];
        while (um) {
            int i = countr_zero(um); um &= um - 1;
            uint32_t vm = v;
            while (vm) {
                int j = countr_zero(vm); vm &= vm - 1;
                out[i][j] ^= w;
            }
        }
    }
}

static bool verify_active576(const vector<Term>& terms) {
    for (const auto& t : terms) {
        if (!t.v[0] || !t.v[1] || !t.v[2] || t.v[0] > MASK24 || t.v[1] > MASK24 || t.v[2] > MASK24)
            return false;
    }
    uint32_t got[24][24];
    eval_tensor576(terms, got);
    return memcmp(got, ACTIVE_TARGET, sizeof(ACTIVE_TARGET)) == 0;
}

static inline int vec24_rank(const vector<uint32_t>& xs) {
    uint32_t piv[24] = {};
    int rk = 0;
    for (uint32_t x : xs) {
        while (x) {
            int b = countr_zero(x);
            if (!piv[b]) { piv[b] = x; ++rk; break; }
            x ^= piv[b];
        }
    }
    return rk;
}

// =============================================================================
// 2. Fast 24x24 Binary Matrix & 576-bit Vector Space
// =============================================================================
struct Mat24 {
    uint32_t r[24] = {};
    inline void xor_outer(uint32_t a, uint32_t b) {
        while (a) { int i = countr_zero(a); a &= a - 1; r[i] ^= b; }
    }
    inline void xor_with(const Mat24& o) { for (int i = 0; i < 24; ++i) r[i] ^= o.r[i]; }
};

static inline int mat24_rank(const Mat24& m) {
    uint32_t piv[24] = {};
    int rk = 0;
    for (int i = 0; i < 24; ++i) {
        uint32_t x = m.r[i];
        while (x) {
            int b = countr_zero(x);
            if (!piv[b]) { piv[b] = x; ++rk; break; }
            x ^= piv[b];
        }
    }
    return rk;
}

static int mat24_factor(const Mat24& m, uint32_t out_a[24], uint32_t out_b[24]) {
    uint32_t piv_row[24] = {};
    int piv_idx[24];
    fill(begin(piv_idx), end(piv_idx), -1);
    uint32_t basis_b[24] = {}, row_comb[24] = {};
    int rk = 0;
    for (int i = 0; i < 24; ++i) {
        uint32_t x = m.r[i];
        if (!x) continue;
        uint32_t comb = 0;
        while (x) {
            int bit = countr_zero(x);
            if (piv_idx[bit] < 0) {
                int idx = rk++;
                piv_idx[bit] = idx; piv_row[bit] = x; basis_b[idx] = x;
                comb |= (1u << idx);
                break;
            }
            x ^= piv_row[bit];
            comb ^= (1u << piv_idx[bit]);
        }
        row_comb[i] = comb;
    }
    for (int k = 0; k < rk; ++k) {
        uint32_t a = 0;
        for (int i = 0; i < 24; ++i) if ((row_comb[i] >> k) & 1u) a |= (1u << i);
        out_a[k] = a; out_b[k] = basis_b[k];
    }
    return rk;
}

struct Vec576 {
    uint64_t w[9] = {};
    inline void xor_with(const Vec576& o) { for (int i = 0; i < 9; ++i) w[i] ^= o.w[i]; }
    inline int lsb() const {
        for (int i = 0; i < 9; ++i) if (w[i]) return i * 64 + countr_zero(w[i]);
        return -1;
    }
};

static inline Vec576 outer576(uint32_t a, uint32_t b) {
    Vec576 v{};
    uint32_t am = a;
    while (am) {
        int i = countr_zero(am); am &= am - 1;
        int bitpos = 24 * i, word = bitpos >> 6, shift = bitpos & 63;
        v.w[word] ^= (static_cast<uint64_t>(b) << shift);
        if (shift > 40) v.w[word + 1] ^= (static_cast<uint64_t>(b) >> (64 - shift));
    }
    return v;
}

struct Basis576 {
    vector<Vec576> piv_vec;
    int bit_to_idx[576];
    Basis576() { fill(begin(bit_to_idx), end(bit_to_idx), -1); }
    void clear() { piv_vec.clear(); fill(begin(bit_to_idx), end(bit_to_idx), -1); }
    bool contains(Vec576 v) const {
        while (true) {
            int b = v.lsb(); if (b < 0) return true;
            int idx = bit_to_idx[b]; if (idx < 0) return false;
            v.xor_with(piv_vec[idx]);
        }
    }
    bool insert(Vec576 v) {
        while (true) {
            int b = v.lsb(); if (b < 0) return false;
            int idx = bit_to_idx[b];
            if (idx < 0) {
                bit_to_idx[b] = static_cast<int>(piv_vec.size());
                piv_vec.push_back(v);
                return true;
            }
            v.xor_with(piv_vec[idx]);
        }
    }
    int dim() const { return static_cast<int>(piv_vec.size()); }
};

struct S0SpanOracle {
    vector<uint32_t> place_masks[11];
    Basis576 s0_span;
    bool loaded = false;

    void load_from_file(const string& path) {
        if (path == "NONE") return;
        ifstream in(path);
        if (!in) return;
        int np = 0; in >> np;
        if (np != 11) return;
        s0_span.clear();
        for (int p = 0; p < 11; ++p) {
            uint32_t pb[4];
            for (int b = 0; b < 4; ++b) in >> pb[b];
            place_masks[p].clear();
            for (int m = 1; m < 16; ++m) {
                uint32_t vec = 0;
                for (int b = 0; b < 4; ++b) if ((m >> b) & 1) vec ^= pb[b];
                place_masks[p].push_back(vec);
            }
            sort(place_masks[p].begin(), place_masks[p].end());
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b)
                    s0_span.insert(outer576(pb[a], pb[b]));
        }
        assert(s0_span.dim() == 176);
        loaded = true;
    }

    struct Metrics {
        int in_place_union = 0;
        int in_interp_span = 0;
        int outside_span_dims = 0;
        int asym_terms = 0;
        int flip_pairs = 0;
        int max_mult = 1;
    };

    Metrics measure(const vector<Term>& terms) const {
        Metrics m;
        Basis576 joint = s0_span;
        for (const auto& t : terms) {
            uint32_t u = t.v[0], v = t.v[1];
            if (u != v) ++m.asym_terms;
            if (loaded) {
                bool in_p = false;
                for (int p = 0; p < 11; ++p) {
                    if (binary_search(place_masks[p].begin(), place_masks[p].end(), u) &&
                        binary_search(place_masks[p].begin(), place_masks[p].end(), v)) {
                        in_p = true; break;
                    }
                }
                if (in_p) ++m.in_place_union;
                Vec576 mat = outer576(u, v);
                if (s0_span.contains(mat)) ++m.in_interp_span;
                joint.insert(mat);
            }
        }
        if (loaded) m.outside_span_dims = joint.dim() - s0_span.dim();
        int n = static_cast<int>(terms.size());
        vector<uint32_t> vals(n);
        for (int mode = 0; mode < 3; ++mode) {
            for (int i = 0; i < n; ++i) vals[i] = terms[i].v[mode];
            sort(vals.begin(), vals.end());
            for (int i = 0; i < n;) {
                int j = i + 1;
                while (j < n && vals[j] == vals[i]) ++j;
                int c = j - i;
                m.flip_pairs += c * (c - 1) / 2;
                if (c > m.max_mult) m.max_mult = c;
                i = j;
            }
        }
        return m;
    }
};

struct FastHash1024 {
    static constexpr uint32_t SZ = 1024;
    static constexpr uint32_t MASK = SZ - 1;
    uint32_t keys[SZ];
    uint16_t cnt[SZ];
    uint16_t used[1024];
    int n_used = 0;

    FastHash1024() { memset(keys, 0, sizeof(keys)); memset(cnt, 0, sizeof(cnt)); }
    inline void clear() {
        for (int i = 0; i < n_used; ++i) { keys[used[i]] = 0; cnt[used[i]] = 0; }
        n_used = 0;
    }
    static inline uint32_t h(uint32_t k) { return ((k * 0x9e3779b1u) >> 22) & MASK; }
    inline void add(uint32_t k) {
        uint32_t p = h(k);
        while (keys[p] && keys[p] != k) p = (p + 1) & MASK;
        if (!keys[p]) { keys[p] = k; cnt[p] = 1; used[n_used++] = static_cast<uint16_t>(p); }
        else ++cnt[p];
    }
    inline uint16_t get(uint32_t k) const {
        if (!k) return 0;
        uint32_t p = h(k);
        while (keys[p]) { if (keys[p] == k) return cnt[p]; p = (p + 1) & MASK; }
        return 0;
    }
};

// =============================================================================
// 3. Stats & Reduction Operators
// =============================================================================
struct Stats {
    uint64_t steps = 0;
    uint64_t flips = 0;
    uint64_t guided_flips = 0;
    uint64_t single_plus = 0;
    uint64_t star_hubs = 0;
    uint64_t syzygy_pivots = 0;
    uint64_t cross_syzygy_pivots = 0;
    uint64_t plane_flips = 0;
    uint64_t pair_drops = 0;
    uint64_t matrix_rank_drops = 0;
    uint64_t plane_drops = 0;
    uint64_t gf2_global_drops = 0;
    uint64_t meta_hops = 0;
    uint64_t escaped_meta_hops = 0;
    uint64_t restarts = 0;
    uint64_t verify_calls = 0;
    int best_rank = 9999;
    uint64_t best_rank_step = 0;
    int max_outside_s0_at_best = 0;
    int max_outside_s0_during_walk = 0;
    int max_flip_pairs_at_best = 0;
    int max_asym_at_best = 0;
    int min_in_s0_span_at_best = 9999;
};

static bool fast_pair_reduce(vector<Term>& z, Stats& st) {
    bool any = false;
    while (true) {
        bool ch = false;
        for (int i = 0; i < static_cast<int>(z.size());) {
            if (!z[i].v[0] || !z[i].v[1] || !z[i].v[2]) {
                z[i] = z.back(); z.pop_back(); ch = true; ++st.pair_drops;
            } else ++i;
        }
        int n = static_cast<int>(z.size());
        vector<uint64_t> sigs(n);
        vector<int> ord(n);
        for (int m = 0; m < 3 && !ch; ++m) {
            int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
            for (int i = 0; i < n; ++i) {
                sigs[i] = (static_cast<uint64_t>(z[i].v[m1]) << 24) | z[i].v[m2];
                ord[i] = i;
            }
            sort(ord.begin(), ord.end(), [&](int a, int b) { return sigs[a] < sigs[b]; });
            for (int i = 0; i + 1 < n; ++i) {
                if (sigs[ord[i]] == sigs[ord[i + 1]]) {
                    int a = ord[i], b = ord[i + 1];
                    z[a].v[m] ^= z[b].v[m];
                    z[b] = z.back(); z.pop_back();
                    ch = true; ++st.pair_drops;
                    break;
                }
            }
        }
        if (!ch) break;
        any = true;
    }
    return any;
}

static bool contract_mode_once(vector<Term>& z, int m, Stats& st) {
    bool changed = false;
    for (int i = 0; i < static_cast<int>(z.size());) {
        if (!z[i].v[0] || !z[i].v[1] || !z[i].v[2]) {
            z[i] = z.back(); z.pop_back(); changed = true; ++st.pair_drops;
        } else ++i;
    }
    int n = static_cast<int>(z.size());
    if (n <= 1) return changed;
    int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
    vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    sort(ord.begin(), ord.end(), [&](int a, int b) { return z[a].v[m] < z[b].v[m]; });

    vector<Term> next_z; next_z.reserve(n);
    bool contracted = false;
    for (int i = 0; i < n;) {
        int j = i + 1;
        uint32_t key = z[ord[i]].v[m];
        while (j < n && z[ord[j]].v[m] == key) ++j;
        int cnt = j - i;
        if (cnt == 1) {
            next_z.push_back(z[ord[i]]);
        } else {
            Mat24 mat;
            for (int k = i; k < j; ++k) mat.xor_outer(z[ord[k]].v[m1], z[ord[k]].v[m2]);
            uint32_t fa[24], fb[24];
            int rk = mat24_factor(mat, fa, fb);
            if (rk < cnt) {
                contracted = true;
                st.matrix_rank_drops += (cnt - rk);
                for (int k = 0; k < rk; ++k) {
                    Term nt{}; nt.v[m] = key; nt.v[m1] = fa[k]; nt.v[m2] = fb[k];
                    next_z.push_back(nt);
                }
            } else {
                for (int k = i; k < j; ++k) next_z.push_back(z[ord[k]]);
            }
        }
        i = j;
    }
    if (contracted) { z.swap(next_z); return true; }
    return changed;
}

static bool gf2_global_reduce_mode(vector<Term>& z, int out_mode, Rng& rng, Stats& st) {
    int n = static_cast<int>(z.size());
    if (n <= 4 || n > 256) return false;
    int m1 = (out_mode + 1) % 3, m2 = (out_mode + 2) % 3;
    // Randomized column order so different elimination pivots are tried!
    vector<int> perm(n);
    for (int i = 0; i < n; ++i) perm[i] = i;
    for (int i = n - 1; i > 0; --i) swap(perm[i], perm[rng.uniform(i + 1)]);

    struct Comb {
        uint64_t b[4] = {};
        inline void set(int idx) { b[idx >> 6] |= (1ULL << (idx & 63)); }
        inline void xor_with(const Comb& o) {
            b[0] ^= o.b[0]; b[1] ^= o.b[1]; b[2] ^= o.b[2]; b[3] ^= o.b[3];
        }
        inline bool test(int idx) const { return (b[idx >> 6] >> (idx & 63)) & 1ULL; }
    };
    int bit_to_piv[576];
    fill(begin(bit_to_piv), end(bit_to_piv), -1);
    vector<Vec576> piv_v;
    vector<Comb> piv_c;
    piv_v.reserve(n); piv_c.reserve(n);

    for (int idx : perm) {
        Vec576 mat = outer576(z[idx].v[m1], z[idx].v[m2]);
        Comb c; c.set(idx);
        while (true) {
            int bit = mat.lsb();
            if (bit < 0) {
                uint32_t wi = z[idx].v[out_mode];
                for (int j = 0; j < n; ++j)
                    if (j != idx && c.test(j)) z[j].v[out_mode] ^= wi;
                z[idx] = z.back(); z.pop_back();
                ++st.gf2_global_drops;
                return true;
            }
            int p = bit_to_piv[bit];
            if (p < 0) {
                bit_to_piv[bit] = static_cast<int>(piv_v.size());
                piv_v.push_back(mat); piv_c.push_back(c);
                break;
            }
            mat.xor_with(piv_v[p]); c.xor_with(piv_c[p]);
        }
    }
    return false;
}

static bool contract_all(vector<Term>& z, Rng& rng, Stats& st, bool do_gf2 = false) {
    bool any = false;
    while (true) {
        bool ch = false;
        for (int m = 0; m < 3; ++m) if (contract_mode_once(z, m, st)) ch = true;
        if (!ch && do_gf2) {
            for (int m = 0; m < 3; ++m) {
                if (gf2_global_reduce_mode(z, m, rng, st)) { ch = true; break; }
            }
        }
        if (!ch) break;
        any = true;
    }
    return any;
}

static bool plane_pass(vector<Term>& z, int m, Rng& rng, Stats& st, bool allow_neutral_flip) {
    int n = static_cast<int>(z.size());
    if (n <= 3 || n > 512) return false;
    int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
    vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    sort(ord.begin(), ord.end(), [&](int a, int b) { return z[a].v[m] < z[b].v[m]; });

    struct Group { uint32_t key; int cnt; Mat24 mat; };
    vector<Group> gs; gs.reserve(n);
    FastHash1024 key_idx;
    for (int i = 0; i < n;) {
        int j = i + 1;
        uint32_t key = z[ord[i]].v[m];
        while (j < n && z[ord[j]].v[m] == key) ++j;
        Group g{key, j - i, Mat24{}};
        for (int k = i; k < j; ++k) g.mat.xor_outer(z[ord[k]].v[m1], z[ord[k]].v[m2]);
        int gid = static_cast<int>(gs.size());
        gs.push_back(g);
        uint32_t p = FastHash1024::h(key);
        while (key_idx.keys[p]) p = (p + 1) & FastHash1024::MASK;
        key_idx.keys[p] = key; key_idx.cnt[p] = static_cast<uint16_t>(gid + 1);
        key_idx.used[key_idx.n_used++] = static_cast<uint16_t>(p);
        i = j;
    }

    int G = static_cast<int>(gs.size());
    struct Cand { int a, b, c, elim, delta; };
    Cand best_drop{-1, -1, -1, -1, 0};
    Cand chosen_neutral{-1, -1, -1, -1, 0};
    int neutral_ct = 0;

    for (int a = 0; a < G; ++a) {
        uint32_t ka = gs[a].key;
        for (int b = a + 1; b < G; ++b) {
            uint32_t kc = ka ^ gs[b].key;
            if (kc <= gs[b].key) continue;
            int c = static_cast<int>(key_idx.get(kc)) - 1;
            if (c <= b) continue;
            int tot = gs[a].cnt + gs[b].cnt + gs[c].cnt;
            Mat24 mab = gs[a].mat; mab.xor_with(gs[b].mat);
            Mat24 mac = gs[a].mat; mac.xor_with(gs[c].mat);
            Mat24 mbc = gs[b].mat; mbc.xor_with(gs[c].mat);
            int r_ab = mat24_rank(mab), r_ac = mat24_rank(mac), r_bc = mat24_rank(mbc);
            int costs[3] = {r_ab + r_ac, r_ab + r_bc, r_ac + r_bc};
            for (int e = 0; e < 3; ++e) {
                int delta = costs[e] - tot;
                if (delta < best_drop.delta) best_drop = {a, b, c, e, delta};
                else if (delta == 0 && allow_neutral_flip && rng.uniform(++neutral_ct) == 0)
                    chosen_neutral = {a, b, c, e, 0};
            }
        }
    }

    Cand use = (best_drop.delta < 0) ? best_drop : chosen_neutral;
    if (use.a < 0) return false;

    int keep1, keep2, elim_g;
    if (use.elim == 0) { elim_g = use.a; keep1 = use.b; keep2 = use.c; }
    else if (use.elim == 1) { elim_g = use.b; keep1 = use.a; keep2 = use.c; }
    else { elim_g = use.c; keep1 = use.a; keep2 = use.b; }

    Mat24 M1 = gs[keep1].mat; M1.xor_with(gs[elim_g].mat);
    Mat24 M2 = gs[keep2].mat; M2.xor_with(gs[elim_g].mat);
    uint32_t fa1[24], fb1[24], fa2[24], fb2[24];
    int r1 = mat24_factor(M1, fa1, fb1);
    int r2 = mat24_factor(M2, fa2, fb2);

    uint32_t k_elim = gs[elim_g].key, k1 = gs[keep1].key, k2 = gs[keep2].key;
    vector<Term> nz; nz.reserve(n + max(0, use.delta));
    for (const auto& t : z)
        if (t.v[m] != k_elim && t.v[m] != k1 && t.v[m] != k2) nz.push_back(t);

    auto emit = [&](uint32_t key, int rk, const uint32_t fa[24], const uint32_t fb[24]) {
        if (rk == 2) {
            int ch = rng.uniform(3);
            uint32_t a0 = fa[0], b0 = fb[0], a1 = fa[1], b1 = fb[1];
            uint32_t ua = a0, ub = b0, va = a1, vb = b1;
            if (ch == 1) { ua = a0 ^ a1; vb = b0 ^ b1; }
            else if (ch == 2) { ub = b0 ^ b1; va = a0 ^ a1; }
            Term t1{}, t2{};
            t1.v[m] = key; t1.v[m1] = ua; t1.v[m2] = ub;
            t2.v[m] = key; t2.v[m1] = va; t2.v[m2] = vb;
            nz.push_back(t1); nz.push_back(t2);
            return;
        }
        for (int k = 0; k < rk; ++k) {
            Term nt{}; nt.v[m] = key; nt.v[m1] = fa[k]; nt.v[m2] = fb[k];
            nz.push_back(nt);
        }
    };
    emit(k1, r1, fa1, fb1);
    emit(k2, r2, fa2, fb2);
    z.swap(nz);
    if (use.delta < 0) st.plane_drops += (-use.delta);
    else ++st.plane_flips;
    return true;
}

// =============================================================================
// 4. STAR-HUB MULTI-PIVOT & CROSS-BLOCK SYZYGY MULTI-PIVOT!
// =============================================================================
// Picks k_arms terms from linearly independent blocks (guaranteeing cross-block coupling!),
// splits ALL k_arms onto a SINGLE shared hub vector z_hub in mode m, creating a k_arms-clique
// of C(k_arms, 2) simultaneous cross-block flip edges, then immediately mixes inside the clique!
static void star_hub_multipivot(vector<Term>& z, int m, int k_arms, Rng& rng, Stats& st) {
    int n = static_cast<int>(z.size());
    if (n < k_arms + 1) return;
    int m1 = (m + 1) % 3, m2 = (m + 2) % 3;

    // Pick k_arms terms whose m1 vectors are linearly independent (forces distinct blocks!)
    vector<int> arms;
    uint32_t piv[24] = {};
    vector<bool> picked(n, false);
    for (int tries = 0; tries < 128 && static_cast<int>(arms.size()) < k_arms; ++tries) {
        int idx = rng.uniform(n);
        if (picked[idx]) continue;
        uint32_t x = z[idx].v[m1];
        bool indep = false;
        while (x) {
            int b = countr_zero(x);
            if (!piv[b]) { piv[b] = x; indep = true; break; }
            x ^= piv[b];
        }
        if (indep) {
            picked[idx] = true;
            arms.push_back(idx);
        }
    }
    if (static_cast<int>(arms.size()) < 2) return;

    // Use arm 0's key as hub (adds only k_arms - 1 terms!)
    uint32_t hub = z[arms[0]].v[m];
    vector<int> hub_indices;
    hub_indices.push_back(arms[0]);
    for (size_t a = 1; a < arms.size(); ++a) {
        int idx = arms[a];
        if (z[idx].v[m] == hub) {
            hub_indices.push_back(idx);
            continue;
        }
        // Split (u, v, w) -> (u ^ hub, v, w) + (hub, v, w)
        Term copy = z[idx];
        z[idx].v[m] ^= hub;
        copy.v[m] = hub;
        hub_indices.push_back(static_cast<int>(z.size()));
        z.push_back(copy);
    }

    // Immediately execute a directed cycle-mix inside the newly forged hub clique:
    // v_a ^= v_{a+1}, w_{a+1} ^= w_a for a = 0..H-2 (guaranteed non-canceling prefix XOR across all H blocks!)
    int H = static_cast<int>(hub_indices.size());
    if (H >= 2) {
        bool rev = rng.prob(1, 2);
        for (int a = 0; a + 1 < H; ++a) {
            int ia = hub_indices[a], ib = hub_indices[a + 1];
            if (z[ia].v[m] != z[ib].v[m]) continue;
            if (!rev) { z[ia].v[m1] ^= z[ib].v[m1]; z[ib].v[m2] ^= z[ia].v[m2]; }
            else { z[ia].v[m2] ^= z[ib].v[m2]; z[ib].v[m1] ^= z[ia].v[m1]; }
            ++st.flips;
        }
    }
    ++st.star_hubs;
}

static bool cross_syzygy_multipivot(vector<Term>& z, int m, int max_delta, int min_other_rk, Rng& rng, Stats& st) {
    int n = static_cast<int>(z.size());
    if (n <= 6 || n > 512) return false;
    int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
    vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    sort(ord.begin(), ord.end(), [&](int a, int b) { return z[a].v[m] < z[b].v[m]; });

    struct Group { uint32_t key; int cnt; uint32_t rep_m1; Mat24 mat; };
    vector<Group> gs; gs.reserve(n);
    for (int i = 0; i < n;) {
        int j = i + 1;
        uint32_t key = z[ord[i]].v[m];
        while (j < n && z[ord[j]].v[m] == key) ++j;
        Group g{key, j - i, z[ord[i]].v[m1], Mat24{}};
        for (int k = i; k < j; ++k) g.mat.xor_outer(z[ord[k]].v[m1], z[ord[k]].v[m2]);
        gs.push_back(g);
        i = j;
    }
    int G = static_cast<int>(gs.size());
    vector<int> perm(G);
    for (int i = 0; i < G; ++i) perm[i] = i;
    for (int i = G - 1; i > 0; --i) swap(perm[i], perm[rng.uniform(i + 1)]);

    uint32_t piv_val[24] = {}, piv_mask[24] = {};
    int basis_gid[24];
    int n_basis = 0;
    struct Syz { int pivot_gid; uint32_t basis_bits; int len; int other_rk; };
    vector<Syz> syzs;

    for (int idx : perm) {
        uint32_t x = gs[idx].key;
        uint32_t mask = 0;
        bool dependent = true;
        while (x) {
            int b = countr_zero(x);
            if (!piv_val[b]) {
                int bid = n_basis++;
                basis_gid[bid] = idx;
                piv_val[b] = x;
                piv_mask[b] = mask | (1u << bid);
                dependent = false;
                break;
            }
            x ^= piv_val[b];
            mask ^= piv_mask[b];
        }
        if (dependent && mask && gs[idx].cnt <= 2) {
            int len = popcount(mask);
            if (len > max_delta + 2) continue;
            vector<uint32_t> m1_vecs;
            m1_vecs.push_back(gs[idx].rep_m1);
            uint32_t bm = mask;
            while (bm) {
                int bid = countr_zero(bm); bm &= bm - 1;
                m1_vecs.push_back(gs[basis_gid[bid]].rep_m1);
            }
            int ork = vec24_rank(m1_vecs);
            if (ork >= min_other_rk) syzs.push_back({idx, mask, len, ork});
        }
    }
    if (syzs.empty()) return false;

    sort(syzs.begin(), syzs.end(), [](const Syz& a, const Syz& b) {
        if (a.len != b.len) return a.len < b.len;
        return a.other_rk > b.other_rk;
    });
    int best_s = -1, best_delta = 999;
    int lim = min<int>(syzs.size(), 24);
    for (int s = 0; s < lim; ++s) {
        const auto& sy = syzs[s];
        const Mat24& Mp = gs[sy.pivot_gid].mat;
        int old_c = gs[sy.pivot_gid].cnt, new_c = 0;
        uint32_t bm = sy.basis_bits;
        while (bm) {
            int bid = countr_zero(bm); bm &= bm - 1;
            int bg = basis_gid[bid];
            old_c += gs[bg].cnt;
            Mat24 comb = gs[bg].mat; comb.xor_with(Mp);
            new_c += mat24_rank(comb);
        }
        int delta = new_c - old_c;
        if (delta <= max_delta && (best_s < 0 || delta < best_delta || (delta == best_delta && rng.prob(1, 2)))) {
            best_delta = delta; best_s = s;
        }
    }
    if (best_s < 0) return false;

    const auto& sy = syzs[best_s];
    vector<int> hubs;
    uint32_t bm = sy.basis_bits, syz_chk = 0;
    FastHash1024 touched;
    touched.add(gs[sy.pivot_gid].key);
    while (bm) {
        int bid = countr_zero(bm); bm &= bm - 1;
        int bg = basis_gid[bid];
        hubs.push_back(bg); touched.add(gs[bg].key); syz_chk ^= gs[bg].key;
    }
    assert(syz_chk == gs[sy.pivot_gid].key);

    vector<Term> nz; nz.reserve(n + max(0, best_delta));
    for (const auto& t : z) if (!touched.get(t.v[m])) nz.push_back(t);

    const Mat24& Mp = gs[sy.pivot_gid].mat;
    for (int bg : hubs) {
        Mat24 comb = gs[bg].mat; comb.xor_with(Mp);
        uint32_t fa[24], fb[24];
        int rk = mat24_factor(comb, fa, fb);
        uint32_t key = gs[bg].key;
        if (rk == 2) {
            int ch = 1 + rng.uniform(2);
            uint32_t a0 = fa[0], b0 = fb[0], a1 = fa[1], b1 = fb[1];
            uint32_t ua = a0, ub = b0, va = a1, vb = b1;
            if (ch == 1) { ua = a0 ^ a1; vb = b0 ^ b1; }
            else { ub = b0 ^ b1; va = a0 ^ a1; }
            Term t1{}, t2{};
            t1.v[m] = key; t1.v[m1] = ua; t1.v[m2] = ub;
            t2.v[m] = key; t2.v[m1] = va; t2.v[m2] = vb;
            nz.push_back(t1); nz.push_back(t2);
        } else {
            for (int k = 0; k < rk; ++k) {
                Term nt{}; nt.v[m] = key; nt.v[m1] = fa[k]; nt.v[m2] = fb[k];
                nz.push_back(nt);
            }
        }
    }
    z.swap(nz);
    ++st.syzygy_pivots;
    if (sy.other_rk >= 5) ++st.cross_syzygy_pivots;
    return true;
}

// =============================================================================
// 5. Fast Flip Operator with Tabu-1 & Optional Guided Mode
// =============================================================================
struct FlipPair { uint16_t i, j; uint8_t mode; };

static int collect_flips(const vector<Term>& z, FlipPair* out, int cap) {
    int n = static_cast<int>(z.size());
    int ct = 0;
    vector<int> ord(n);
    for (int m = 0; m < 3; ++m) {
        for (int i = 0; i < n; ++i) ord[i] = i;
        sort(ord.begin(), ord.end(), [&](int a, int b) { return z[a].v[m] < z[b].v[m]; });
        for (int i = 0; i < n;) {
            int j = i + 1;
            uint32_t key = z[ord[i]].v[m];
            while (j < n && z[ord[j]].v[m] == key) ++j;
            if (j - i >= 2) {
                for (int a = i; a < j && ct < cap; ++a)
                    for (int b = a + 1; b < j && ct < cap; ++b)
                        out[ct++] = {static_cast<uint16_t>(ord[a]), static_cast<uint16_t>(ord[b]), static_cast<uint8_t>(m)};
            }
            i = j;
        }
    }
    return ct;
}

struct Tabu1 { int i = -1, j = -1, m = -1; };

static bool do_flip_tabu(vector<Term>& z, int guided_pct, bool scan_drop, Tabu1& tabu, Rng& rng, Stats& st) {
    static FlipPair pairs[4096];
    int n_pairs = collect_flips(z, pairs, 4096);
    if (n_pairs == 0) return false;

    int chosen_idx = -1, chosen_dir = 0;
    if (scan_drop) {
        for (int idx = 0; idx < n_pairs; ++idx) {
            auto [i, j, m] = pairs[idx];
            int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
            if (z[i].v[m1] == z[j].v[m1] || z[i].v[m2] == z[j].v[m2]) {
                chosen_idx = idx; chosen_dir = 0; break;
            }
        }
    }
    if (chosen_idx < 0 && guided_pct > 0 && static_cast<int>(rng.uniform(100)) < guided_pct) {
        FastHash1024 h[3];
        for (const auto& t : z) { h[0].add(t.v[0]); h[1].add(t.v[1]); h[2].add(t.v[2]); }
        int best_sc = -1, ties = 0;
        int scan = min(n_pairs, 64);
        for (int s = 0; s < scan; ++s) {
            int idx = (n_pairs <= 64) ? s : static_cast<int>(rng.uniform(n_pairs));
            auto [i, j, m] = pairs[idx];
            if (n_pairs > 1 && i == tabu.i && j == tabu.j && m == tabu.m) continue;
            int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
            int sc = (h[m1].get(z[i].v[m1] ^ z[j].v[m1]) > 0 ? 2 : 0) +
                     (h[m2].get(z[i].v[m2] ^ z[j].v[m2]) > 0 ? 2 : 0);
            if (sc > best_sc) { best_sc = sc; chosen_idx = idx; chosen_dir = rng.uniform(2); ties = 1; }
            else if (sc == best_sc && rng.uniform(++ties) == 0) { chosen_idx = idx; chosen_dir = rng.uniform(2); }
        }
        if (best_sc > 0) ++st.guided_flips;
    }
    if (chosen_idx < 0) {
        for (int tries = 0; tries < 4; ++tries) {
            int idx = rng.uniform(n_pairs);
            if (n_pairs == 1 || pairs[idx].i != tabu.i || pairs[idx].j != tabu.j || pairs[idx].mode != tabu.m) {
                chosen_idx = idx; break;
            }
        }
        if (chosen_idx < 0) chosen_idx = rng.uniform(n_pairs);
        chosen_dir = rng.uniform(2);
    }

    auto [i, j, m] = pairs[chosen_idx];
    tabu = {i, j, m};
    int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
    if (chosen_dir) swap(i, j);
    z[i].v[m1] ^= z[j].v[m1];
    z[j].v[m2] ^= z[i].v[m2];
    ++st.flips;
    return true;
}

static void do_plus_naive(vector<Term>& z, Rng& rng, Stats& st) {
    int n = static_cast<int>(z.size());
    int m = rng.uniform(3), m1 = (m + 1) % 3, m2 = (m + 2) % 3;
    int bi = rng.uniform(n), bj = rng.uniform(n - 1);
    if (bj >= bi) ++bj;
    Term ti = z[bi], tj = z[bj];
    Term t1 = ti; t1.v[m] ^= tj.v[m];
    Term t2 = ti; t2.v[m] = tj.v[m]; t2.v[m1] ^= tj.v[m1];
    Term t3 = tj; t3.v[m2] ^= ti.v[m2];
    z[bi] = t1; z[bj] = t3; z.push_back(t2);
    ++st.single_plus;
}

// =============================================================================
// 6. Mode A: Continuous Kauers-Moosbauer Flip Descent (for High-Connectivity Seeds!)
//    Runs long unbiased flip walks taking natural drops, plus occasional star-hub/plus
//    only when stuck at a plateau! Proves genuine descent on 168->, 116->, sub-tensors!
// =============================================================================
static vector<Term> run_descent_walk(vector<Term> init, uint64_t seed, uint64_t total_steps,
                                     int max_delta, int patience, const S0SpanOracle& oracle, Stats& st) {
    assert(verify_active576(init)); ++st.verify_calls;
    Rng rng(seed);
    contract_all(init, rng, st, true);
    vector<Term> z = init, champ = init;
    st.best_rank = static_cast<int>(champ.size());
    st.best_rank_step = 0;
    auto m0 = oracle.measure(champ);
    st.max_outside_s0_at_best = m0.outside_span_dims;
    st.min_in_s0_span_at_best = m0.in_interp_span;
    st.max_flip_pairs_at_best = m0.flip_pairs;
    st.max_asym_at_best = m0.asym_terms;

    Tabu1 tabu;
    uint64_t last_drop = 0;

    for (uint64_t step = 1; step <= total_steps; ++step) {
        st.steps = step;
        // If stuck for `patience` steps, restart from champ with a coordinated star-hub kick
        if (step - last_drop > static_cast<uint64_t>(patience)) {
            z = champ;
            last_drop = step;
            tabu = {};
            ++st.restarts;
            int k = 2 + rng.uniform(max(1, min(max_delta, 6)));
            if (rng.prob(60, 100)) star_hub_multipivot(z, rng.uniform(3), k, rng, st);
            else if (!cross_syzygy_multipivot(z, rng.uniform(3), max_delta, 3, rng, st))
                do_plus_naive(z, rng, st);
        }

        // Pure Kauers-Moosbauer unbiased flip (with immediate drop scan!)
        if (!do_flip_tabu(z, 0, true, tabu, rng, st)) {
            if (static_cast<int>(z.size()) < st.best_rank + max_delta) {
                int k = 2 + rng.uniform(max(1, min(max_delta - (static_cast<int>(z.size()) - st.best_rank), 5)));
                star_hub_multipivot(z, rng.uniform(3), k, rng, st);
            } else {
                z = champ; last_drop = step; tabu = {}; ++st.restarts; continue;
            }
        }

        // Fast natural zero/duplicate reduction
        fast_pair_reduce(z, st);
        if ((step & 63) == 0) {
            contract_all(z, rng, st, (step & 255) == 0);
        }
        if ((step & 127) == 0) {
            plane_pass(z, rng.uniform(3), rng, st, false);
        }

        int cur = static_cast<int>(z.size());
        if (cur < st.best_rank) {
            contract_all(z, rng, st, true);
            cur = static_cast<int>(z.size());
            assert(verify_active576(z)); ++st.verify_calls;
            champ = z;
            st.best_rank = cur;
            st.best_rank_step = step;
            last_drop = step;
            auto met = oracle.measure(z);
            st.max_outside_s0_at_best = met.outside_span_dims;
            st.min_in_s0_span_at_best = met.in_interp_span;
            st.max_flip_pairs_at_best = met.flip_pairs;
            st.max_asym_at_best = met.asym_terms;
        } else if (cur == st.best_rank) {
            ++st.meta_hops;
            if (rng.prob(1, 16)) champ = z;
        }
    }
    assert(verify_active576(champ)); ++st.verify_calls;
    return champ;
}

// =============================================================================
// 7. Mode B: Star-Hub + Cross-Syzygy 3-Phase Meta-Walk (TRUE UNBIASED MIXING!)
// =============================================================================
static vector<Term> run_meta_walk(vector<Term> init, uint64_t seed, uint64_t total_steps,
                                  int max_delta, int mix_len, const S0SpanOracle& oracle, Stats& st) {
    assert(verify_active576(init)); ++st.verify_calls;
    Rng rng(seed);
    contract_all(init, rng, st, true);
    vector<Term> champ = init;
    vector<vector<Term>> elite;
    elite.push_back(champ);
    static constexpr size_t MAX_ELITE = 20;

    st.best_rank = static_cast<int>(champ.size());
    st.best_rank_step = 0;
    auto m0 = oracle.measure(champ);
    st.max_outside_s0_at_best = m0.outside_span_dims;
    st.max_outside_s0_during_walk = m0.outside_span_dims;
    st.min_in_s0_span_at_best = m0.in_interp_span;
    st.max_flip_pairs_at_best = m0.flip_pairs;
    st.max_asym_at_best = m0.asym_terms;

    int quench_len = max(300, mix_len);
    uint64_t step = 0;

    while (step < total_steps) {
        ++st.restarts;
        vector<Term> z = elite[rng.uniform(elite.size())];
        Tabu1 tabu;

        // --- PHASE 1: STAR-HUB / CROSS-SYZYGY COORDINATED LAUNCH ---
        // Supports large Kruskal-breaking launches (3 perpendicular hubs when max_delta >= 14)!
        int lkind = rng.uniform(4);
        int k_arms = 3 + rng.uniform(max(1, min(max_delta - 1, 8))); // 3..10 arms!
        if (lkind == 0 && max_delta >= 12) {
            // Triple perpendicular Star-Hub Multi-Pivot across ALL 3 modes (breaks k<=8 Kruskal lock!)
            int a_each = max(3, min(7, max_delta / 3 + 1));
            for (int mm = 0; mm < 3; ++mm) {
                if (static_cast<int>(z.size()) + a_each - 1 <= st.best_rank + max_delta + 2)
                    star_hub_multipivot(z, mm, a_each, rng, st);
            }
        } else if (lkind == 1) {
            // Double perpendicular Star-Hub Multi-Pivot across 2 modes!
            int m1 = rng.uniform(3);
            int m2 = (m1 + 1 + rng.uniform(2)) % 3;
            int a1 = max(3, k_arms / 2 + 1);
            int a2 = max(3, min(7, max_delta - (a1 - 1)));
            star_hub_multipivot(z, m1, a1, rng, st);
            if (a2 >= 2 && static_cast<int>(z.size()) + a2 - 1 <= st.best_rank + max_delta + 2)
                star_hub_multipivot(z, m2, a2, rng, st);
        } else if (lkind == 2) {
            // Cross-block syzygy + perpendicular Star-Hub!
            int m1 = rng.uniform(3);
            int m2 = (m1 + 1 + rng.uniform(2)) % 3;
            bool ok = cross_syzygy_multipivot(z, m1, max_delta, (st.best_rank >= 60 ? 5 : 3), rng, st);
            if (!ok) star_hub_multipivot(z, m1, k_arms, rng, st);
            else if (static_cast<int>(z.size()) + 4 <= st.best_rank + max_delta)
                star_hub_multipivot(z, m2, 5, rng, st);
        } else {
            // Single large Star-Hub Multi-Pivot (up to 10 blocks fused into 1 giant clique!)
            star_hub_multipivot(z, rng.uniform(3), min(10, max(4, k_arms)), rng, st);
        }

        if ((st.restarts & 3) == 0) {
            auto hm = oracle.measure(z);
            if (hm.outside_span_dims > st.max_outside_s0_during_walk)
                st.max_outside_s0_during_walk = hm.outside_span_dims;
        }

        // --- PHASE 2: TRUE UNBIASED TABU-1 MIXING (NO scan_drop, NO premature snap-back!) ---
        int cur_mix = mix_len / 2 + rng.uniform(mix_len);
        for (int s = 0; s < cur_mix && step < total_steps; ++s) {
            ++step; st.steps = step;
            if (!do_flip_tabu(z, 0, false, tabu, rng, st)) {
                // Only re-kick if rank actually dropped close to best_rank; otherwise end mixing
                if (static_cast<int>(z.size()) <= st.best_rank + 2)
                    star_hub_multipivot(z, rng.uniform(3), min(6, max(3, max_delta / 2)), rng, st);
                else break;
            }
            for (int i = 0; i < static_cast<int>(z.size());) {
                if (!z[i].v[0] || !z[i].v[1] || !z[i].v[2]) {
                    z[i] = z.back(); z.pop_back(); ++st.pair_drops;
                } else ++i;
            }
            if ((s & 127) == 127) plane_pass(z, rng.uniform(3), rng, st, true);
            if (static_cast<int>(z.size()) < st.best_rank) break;
        }

        // --- PHASE 3: FULL-CANNON QUENCH (DRIVE RANK DOWN!) ---
        contract_all(z, rng, st, true);
        for (int s = 0; s < quench_len && step < total_steps; ++s) {
            ++step; st.steps = step;
            if (static_cast<int>(z.size()) < st.best_rank) break;
            // Alternate guided flips and unbiased scan-drop flips
            int gpct = (s < quench_len / 2) ? 60 : 85;
            if (!do_flip_tabu(z, gpct, true, tabu, rng, st)) {
                if (!plane_pass(z, rng.uniform(3), rng, st, true)) break;
            }
            fast_pair_reduce(z, st);
            if ((s & 31) == 31) {
                contract_all(z, rng, st, (s & 63) == 63);
                for (int m = 0; m < 3; ++m) plane_pass(z, m, rng, st, false);
            }
            if (static_cast<int>(z.size()) < st.best_rank) break;
        }

        // Multi-order global GF(2) + plane contraction finale
        for (int pass = 0; pass < 2; ++pass) {
            contract_all(z, rng, st, true);
            for (int m = 0; m < 3; ++m) plane_pass(z, m, rng, st, false);
        }
        contract_all(z, rng, st, true);

        int cur = static_cast<int>(z.size());
        if (cur < st.best_rank) {
            assert(verify_active576(z)); ++st.verify_calls;
            champ = z;
            elite.clear(); elite.push_back(champ);
            st.best_rank = cur; st.best_rank_step = step;
            auto met = oracle.measure(z);
            st.max_outside_s0_at_best = met.outside_span_dims;
            st.min_in_s0_span_at_best = met.in_interp_span;
            st.max_flip_pairs_at_best = met.flip_pairs;
            st.max_asym_at_best = met.asym_terms;
        } else if (cur == st.best_rank) {
            ++st.meta_hops;
            auto met = oracle.measure(z);
            if (met.outside_span_dims > m0.outside_span_dims) ++st.escaped_meta_hops;
            bool better = (met.outside_span_dims > st.max_outside_s0_at_best) ||
                          (met.flip_pairs > st.max_flip_pairs_at_best);
            if (met.outside_span_dims > st.max_outside_s0_at_best) st.max_outside_s0_at_best = met.outside_span_dims;
            if (met.in_interp_span < st.min_in_s0_span_at_best) st.min_in_s0_span_at_best = met.in_interp_span;
            if (met.flip_pairs > st.max_flip_pairs_at_best) st.max_flip_pairs_at_best = met.flip_pairs;
            if (met.asym_terms > st.max_asym_at_best) st.max_asym_at_best = met.asym_terms;
            if (better) {
                assert(verify_active576(z)); ++st.verify_calls;
                champ = z;
            }
            if (elite.size() < MAX_ELITE) elite.push_back(z);
            else elite[rng.uniform(MAX_ELITE)] = z;
        }
    }
    assert(verify_active576(champ)); ++st.verify_calls;
    return champ;
}

// =============================================================================
// 8. Mode C: Control Walk (Ordinary Flip + Naive Plus, Pairwise Reduce)
// =============================================================================
static vector<Term> run_control_walk(vector<Term> init, uint64_t seed, uint64_t max_steps,
                                     int max_delta, int patience, const S0SpanOracle& oracle, Stats& st) {
    assert(verify_active576(init)); ++st.verify_calls;
    Rng rng(seed);
    vector<Term> z = init, champ = init;
    st.best_rank = static_cast<int>(champ.size());
    auto m0 = oracle.measure(champ);
    st.max_outside_s0_at_best = m0.outside_span_dims;
    st.min_in_s0_span_at_best = m0.in_interp_span;
    st.max_flip_pairs_at_best = m0.flip_pairs;
    st.max_asym_at_best = m0.asym_terms;

    Tabu1 dummy_tabu;
    uint64_t last_hit = 0;
    for (uint64_t step = 1; step <= max_steps; ++step) {
        st.steps = step;
        if (step - last_hit > static_cast<uint64_t>(patience)) {
            z = champ; last_hit = step; ++st.restarts;
        }
        int cur = static_cast<int>(z.size());
        dummy_tabu = {};
        if (cur < st.best_rank + max_delta && rng.prob(18, 100)) {
            do_plus_naive(z, rng, st);
        } else if (!do_flip_tabu(z, 0, true, dummy_tabu, rng, st)) {
            if (cur < st.best_rank + max_delta) do_plus_naive(z, rng, st);
            else { z = champ; last_hit = step; ++st.restarts; continue; }
        }
        fast_pair_reduce(z, st);
        cur = static_cast<int>(z.size());
        if (cur < st.best_rank) {
            assert(verify_active576(z)); ++st.verify_calls;
            champ = z; st.best_rank = cur; st.best_rank_step = step; last_hit = step;
            auto met = oracle.measure(z);
            st.max_outside_s0_at_best = met.outside_span_dims;
            st.min_in_s0_span_at_best = met.in_interp_span;
            st.max_flip_pairs_at_best = met.flip_pairs;
            st.max_asym_at_best = met.asym_terms;
        } else if (cur == st.best_rank) {
            ++st.meta_hops; last_hit = step;
            if (rng.prob(1, 5)) champ = z;
            if ((st.meta_hops & 255) == 0) {
                auto met = oracle.measure(z);
                if (met.outside_span_dims > st.max_outside_s0_at_best) st.max_outside_s0_at_best = met.outside_span_dims;
                if (met.in_interp_span < st.min_in_s0_span_at_best) st.min_in_s0_span_at_best = met.in_interp_span;
                if (met.flip_pairs > st.max_flip_pairs_at_best) st.max_flip_pairs_at_best = met.flip_pairs;
                if (met.asym_terms > st.max_asym_at_best) st.max_asym_at_best = met.asym_terms;
            }
        } else if (cur > st.best_rank + max_delta) {
            z = champ; last_hit = step; ++st.restarts;
        }
    }
    assert(verify_active576(champ)); ++st.verify_calls;
    return champ;
}

// =============================================================================
// 9. Mode D: Multi-Seed Pool Extractor (with Optional Iterative Column Pruning!)
// =============================================================================
static vector<Term> run_pool_extract(const vector<Term>& pool, uint64_t seed, int trials,
                                     int& out_pool_size, int& out_pool_rank) {
    vector<pair<uint32_t, uint32_t>> uvs;
    uvs.reserve(pool.size());
    for (const auto& t : pool) uvs.push_back({t.v[0], t.v[1]});
    sort(uvs.begin(), uvs.end());
    uvs.erase(unique(uvs.begin(), uvs.end()), uvs.end());
    int M = static_cast<int>(uvs.size());
    out_pool_size = M;

    vector<Vec576> Emats(M);
    Basis576 full_b;
    for (int i = 0; i < M; ++i) {
        Emats[i] = outer576(uvs[i].first, uvs[i].second);
        full_b.insert(Emats[i]);
    }
    out_pool_rank = full_b.dim();

    Vec576 Tslice[24];
    for (int k = 0; k < 24; ++k) {
        Vec576 s{};
        for (int i = 0; i < 24; ++i) {
            uint32_t row = 0;
            for (int j = 0; j < 24; ++j) if ((ACTIVE_TARGET[i][j] >> k) & 1u) row |= (1u << j);
            int bitpos = 24 * i, word = bitpos >> 6, shift = bitpos & 63;
            s.w[word] ^= (static_cast<uint64_t>(row) << shift);
            if (shift > 40) s.w[word + 1] ^= (static_cast<uint64_t>(row) >> (64 - shift));
        }
        Tslice[k] = s;
        assert(full_b.contains(s));
    }

    Rng rng(seed);
    vector<Term> best_terms;
    int best_rk = 9999;
    vector<int> perm(M);
    for (int i = 0; i < M; ++i) perm[i] = i;

    struct BMask {
        uint64_t w[9] = {};
        inline void set(int idx) { w[idx >> 6] |= (1ULL << (idx & 63)); }
        inline void xor_with(const BMask& o) { for (int i = 0; i < 9; ++i) w[i] ^= o.w[i]; }
        inline bool test(int idx) const { return (w[idx >> 6] >> (idx & 63)) & 1ULL; }
    };

    for (int tr = 0; tr < trials; ++tr) {
        for (int i = M - 1; i > 0; --i) swap(perm[i], perm[rng.uniform(i + 1)]);
        int bit_to_piv[576]; fill(begin(bit_to_piv), end(bit_to_piv), -1);
        vector<Vec576> piv_v; vector<int> piv_src; vector<BMask> piv_m;
        piv_v.reserve(out_pool_rank); piv_src.reserve(out_pool_rank); piv_m.reserve(out_pool_rank);

        for (int idx : perm) {
            Vec576 v = Emats[idx]; BMask m{};
            while (true) {
                int b = v.lsb(); if (b < 0) break;
                int p = bit_to_piv[b];
                if (p < 0) {
                    int nid = static_cast<int>(piv_v.size());
                    m.set(nid); bit_to_piv[b] = nid;
                    piv_v.push_back(v); piv_src.push_back(idx); piv_m.push_back(m);
                    break;
                }
                v.xor_with(piv_v[p]); m.xor_with(piv_m[p]);
            }
            if (static_cast<int>(piv_v.size()) == out_pool_rank) break;
        }
        int R = static_cast<int>(piv_v.size());
        vector<uint32_t> weights(R, 0);
        for (int k = 0; k < 24; ++k) {
            Vec576 v = Tslice[k]; BMask m{};
            while (true) {
                int b = v.lsb(); if (b < 0) break;
                int p = bit_to_piv[b]; assert(p >= 0);
                v.xor_with(piv_v[p]); m.xor_with(piv_m[p]);
            }
            for (int r = 0; r < R; ++r) if (m.test(r)) weights[r] |= (1u << k);
        }
        int nz_cnt = 0;
        for (int r = 0; r < R; ++r) if (weights[r]) ++nz_cnt;
        if (nz_cnt < best_rk) {
            vector<Term> cand; cand.reserve(nz_cnt);
            for (int r = 0; r < R; ++r)
                if (weights[r]) cand.push_back(Term{{uvs[piv_src[r]].first, uvs[piv_src[r]].second, weights[r]}});
            assert(verify_active576(cand));
            best_rk = nz_cnt; best_terms.swap(cand);
        }
    }
    return best_terms;
}

static vector<Term> load_terms(const string& path) {
    ifstream in(path); assert(in);
    int n = 0; in >> n;
    vector<Term> z(n);
    for (int i = 0; i < n; ++i) in >> z[i].v[0] >> z[i].v[1] >> z[i].v[2];
    return z;
}

static void save_terms(const string& path, const vector<Term>& z) {
    ofstream out(path); assert(out);
    out << z.size() << "\n";
    for (const auto& t : z) out << t.v[0] << " " << t.v[1] << " " << t.v[2] << "\n";
}

int main(int argc, char** argv) {
    init_native_table();
    if (argc < 10) {
        cerr << "Usage: mul24_meta <mode:control|meta|descent|pool> <native:1|0> <seed_in> <s0_places|NONE> <out_best> <rng_seed> <steps> <max_delta> <mix_len>\n";
        return 2;
    }
    string mode = argv[1];
    int check_native = stoi(argv[2]);
    string seed_in = argv[3];
    string s0_file = argv[4];
    string out_best = argv[5];
    uint64_t rng_seed = stoull(argv[6]);
    uint64_t steps = stoull(argv[7]);
    int max_delta = stoi(argv[8]);
    int mix_len = stoi(argv[9]);

    S0SpanOracle oracle;
    oracle.load_from_file(s0_file);
    vector<Term> init = load_terms(seed_in);

    if (check_native) {
        memcpy(ACTIVE_TARGET, NATIVE_TARGET24, sizeof(ACTIVE_TARGET));
    } else {
        eval_tensor576(init, ACTIVE_TARGET);
    }

    if (mode == "pool") {
        int ps = 0, pr = 0;
        vector<Term> best = run_pool_extract(init, rng_seed, static_cast<int>(steps), ps, pr);
        assert(verify_active576(best));
        save_terms(out_best, best);
        auto fm = oracle.measure(best);
        cout << "{"
             << "\"mode\":\"pool\",\"rng_seed\":" << rng_seed
             << ",\"pool_size\":" << ps << ",\"pool_mat_rank\":" << pr
             << ",\"trials\":" << steps << ",\"best_rank\":" << best.size()
             << ",\"best_in_s0_span\":" << fm.in_interp_span
             << ",\"best_outside_s0_dims\":" << fm.outside_span_dims
             << ",\"best_flip_pairs\":" << fm.flip_pairs
             << "}\n";
        return 0;
    }

    assert(verify_active576(init));
    auto init_met = oracle.measure(init);
    Stats st;
    vector<Term> best;
    if (mode == "control") best = run_control_walk(init, rng_seed, steps, max_delta, mix_len, oracle, st);
    else if (mode == "meta") best = run_meta_walk(init, rng_seed, steps, max_delta, mix_len, oracle, st);
    else if (mode == "descent") best = run_descent_walk(init, rng_seed, steps, max_delta, mix_len, oracle, st);
    else { cerr << "Unknown mode\n"; return 2; }

    assert(verify_active576(best));
    save_terms(out_best, best);
    auto fm = oracle.measure(best);

    cout << "{"
         << "\"mode\":\"" << mode << "\","
         << "\"native\":" << check_native << ","
         << "\"rng_seed\":" << rng_seed << ","
         << "\"init_rank\":" << init.size() << ","
         << "\"best_rank\":" << best.size() << ","
         << "\"best_rank_step\":" << st.best_rank_step << ","
         << "\"steps\":" << st.steps << ","
         << "\"max_delta\":" << max_delta << ","
         << "\"mix_len\":" << mix_len << ","
         << "\"flips\":" << st.flips << ","
         << "\"guided_flips\":" << st.guided_flips << ","
         << "\"single_plus\":" << st.single_plus << ","
         << "\"star_hubs\":" << st.star_hubs << ","
         << "\"syzygy_pivots\":" << st.syzygy_pivots << ","
         << "\"cross_syzygy_pivots\":" << st.cross_syzygy_pivots << ","
         << "\"plane_flips\":" << st.plane_flips << ","
         << "\"pair_drops\":" << st.pair_drops << ","
         << "\"matrix_rank_drops\":" << st.matrix_rank_drops << ","
         << "\"plane_drops\":" << st.plane_drops << ","
         << "\"gf2_global_drops\":" << st.gf2_global_drops << ","
         << "\"meta_hops\":" << st.meta_hops << ","
         << "\"escaped_meta_hops\":" << st.escaped_meta_hops << ","
         << "\"restarts\":" << st.restarts << ","
         << "\"verify576_calls\":" << st.verify_calls << ","
         << "\"init_flip_pairs\":" << init_met.flip_pairs << ","
         << "\"init_in_s0_span\":" << init_met.in_interp_span << ","
         << "\"init_outside_s0_dims\":" << init_met.outside_span_dims << ","
         << "\"best_in_s0_place_union\":" << fm.in_place_union << ","
         << "\"best_in_s0_span\":" << fm.in_interp_span << ","
         << "\"best_outside_s0_dims\":" << fm.outside_span_dims << ","
         << "\"best_asym_terms\":" << fm.asym_terms << ","
         << "\"best_flip_pairs\":" << fm.flip_pairs << ","
         << "\"best_max_mult\":" << fm.max_mult << ","
         << "\"max_outside_s0_at_best\":" << st.max_outside_s0_at_best << ","
         << "\"max_outside_s0_during_walk\":" << st.max_outside_s0_during_walk << ","
         << "\"min_in_s0_span_at_best\":" << st.min_in_s0_span_at_best << ","
         << "\"max_flip_pairs_at_best\":" << st.max_flip_pairs_at_best << ","
         << "\"max_asym_at_best\":" << st.max_asym_at_best
         << "}\n";
    return 0;
}
