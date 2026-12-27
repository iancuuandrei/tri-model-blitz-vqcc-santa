// SPDX-License-Identifier: Apache-2.0
// Blazing C++20/AVX-512 Per-Block GF(2) Bilinear Relation & Pairing Planner (libgf2plan)
// Supports arbitrary block sizes k <= 6 and output widths m <= 32 (D = k*m <= 192 bits).
// Exact bit-packed Vec256 RREF, cuts/kills admission, randomized greedy pairing,
// 1-out/2-in quotient augmentation, and drop-j/add-(j+1) exchange local search.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct Vec256 {
    uint64_t w[4] = {0, 0, 0, 0};

    inline bool is_zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }
    inline bool operator==(const Vec256& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    inline Vec256& operator^=(const Vec256& o) {
        w[0] ^= o.w[0];
        w[1] ^= o.w[1];
        w[2] ^= o.w[2];
        w[3] ^= o.w[3];
        return *this;
    }
    inline Vec256 operator^(const Vec256& o) const {
        return {{w[0] ^ o.w[0], w[1] ^ o.w[1], w[2] ^ o.w[2], w[3] ^ o.w[3]}};
    }
    inline bool get_bit(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void set_bit(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline void xor_bit(int i) { w[i >> 6] ^= (1ULL << (i & 63)); }
    inline int msb() const {
        if (w[3]) return 192 + (63 - __builtin_clzll(w[3]));
        if (w[2]) return 128 + (63 - __builtin_clzll(w[2]));
        if (w[1]) return 64 + (63 - __builtin_clzll(w[1]));
        if (w[0]) return 63 - __builtin_clzll(w[0]);
        return -1;
    }
    inline int dot(const Vec256& o) const {
        return (__builtin_popcountll(w[0] & o.w[0]) +
                __builtin_popcountll(w[1] & o.w[1]) +
                __builtin_popcountll(w[2] & o.w[2]) +
                __builtin_popcountll(w[3] & o.w[3])) & 1;
    }
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline int randrange(int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
    template <class T>
    void shuffle(std::vector<T>& v) {
        for (int i = static_cast<int>(v.size()) - 1; i > 0; --i) {
            std::swap(v[i], v[randrange(i + 1)]);
        }
    }
};

// Fixed-capacity GF(2) echelon basis in Vec256 (up to 192 pivots)
struct Echelon256 {
    Vec256 piv[256];
    uint64_t has[4] = {0, 0, 0, 0};
    int rank = 0;

    inline void clear() {
        has[0] = has[1] = has[2] = has[3] = 0;
        rank = 0;
    }
    inline bool has_piv(int p) const { return (has[p >> 6] >> (p & 63)) & 1ULL; }
    inline Vec256 reduce(Vec256 v) const {
        while (!v.is_zero()) {
            int p = v.msb();
            if (!has_piv(p)) return v;
            v ^= piv[p];
        }
        return v;
    }
    inline bool insert(Vec256 v) {
        v = reduce(v);
        if (v.is_zero()) return false;
        int p = v.msb();
        piv[p] = v;
        has[p >> 6] |= (1ULL << (p & 63));
        ++rank;
        return true;
    }
};

// Track coordinates in terms of inserted basis vectors (up to 192)
struct TrackedBasis256 {
    Vec256 piv[256];
    Vec256 coord[256];
    uint64_t has[4] = {0, 0, 0, 0};
    int rank = 0;

    inline void clear() {
        has[0] = has[1] = has[2] = has[3] = 0;
        rank = 0;
    }
    inline bool has_piv(int p) const { return (has[p >> 6] >> (p & 63)) & 1ULL; }

    inline int insert(Vec256 v) {
        Vec256 c{};
        int idx = rank;
        c.set_bit(idx);
        while (!v.is_zero()) {
            int p = v.msb();
            if (!has_piv(p)) {
                piv[p] = v;
                coord[p] = c;
                has[p >> 6] |= (1ULL << (p & 63));
                ++rank;
                return idx;
            }
            v ^= piv[p];
            c ^= coord[p];
        }
        return -1;
    }

    // Linear projection: residual has bits ONLY on non-pivot positions; c gives coords on inserted basis
    inline void decompose(Vec256 v, Vec256& res, Vec256& c) const {
        res = {};
        c = {};
        while (!v.is_zero()) {
            int p = v.msb();
            if (has_piv(p)) {
                v ^= piv[p];
                c ^= coord[p];
            } else {
                res.set_bit(p);
                v.xor_bit(p);
            }
        }
    }
};

// Exact RREF nullspace of rows in GF(2)^D (D <= 192)
std::vector<Vec256> nullspace256(const std::vector<Vec256>& rows, int D) {
    Vec256 piv[256];
    bool is_piv[256] = {};
    for (Vec256 v : rows) {
        while (!v.is_zero()) {
            int p = v.msb();
            if (is_piv[p]) {
                v ^= piv[p];
            } else {
                // First reduce v against all existing pivots < p (true RREF!)
                for (int q = p - 1; q >= 0; --q) {
                    if (is_piv[q] && v.get_bit(q)) v ^= piv[q];
                }
                // Then eliminate p from all existing pivots > p
                for (int q = p + 1; q < D; ++q) {
                    if (is_piv[q] && piv[q].get_bit(p)) piv[q] ^= v;
                }
                piv[p] = v;
                is_piv[p] = true;
                break;
            }
        }
    }
    std::vector<Vec256> ns;
    for (int f = 0; f < D; ++f) {
        if (is_piv[f]) continue;
        Vec256 vec{};
        vec.set_bit(f);
        for (int p = 0; p < D; ++p) {
            if (is_piv[p] && piv[p].get_bit(f)) vec.set_bit(p);
        }
        ns.push_back(vec);
    }
    return ns;
}

// Fast uint32_t RREF nullspace in GF(2)^m (m <= 32)
inline void nullspace32(const uint32_t* rows, int n_rows, int m, std::vector<uint32_t>& out) {
    out.clear();
    uint32_t piv[32] = {};
    uint32_t has = 0;
    for (int i = 0; i < n_rows; ++i) {
        uint32_t v = rows[i];
        while (v) {
            int p = 31 - __builtin_clz(v);
            if ((has >> p) & 1U) {
                v ^= piv[p];
            } else {
                // First reduce v against all existing pivots < p (true RREF!)
                uint32_t low = has & ((1U << p) - 1U);
                while (low) {
                    int q = 31 - __builtin_clz(low);
                    low &= ~(1U << q);
                    if ((v >> q) & 1U) v ^= piv[q];
                }
                // Then eliminate p from all existing pivots > p
                uint32_t high = has & ~((1U << p) - 1U);
                while (high) {
                    int q = __builtin_ctz(high);
                    high &= high - 1;
                    if ((piv[q] >> p) & 1U) piv[q] ^= v;
                }
                piv[p] = v;
                has |= (1U << p);
                break;
            }
        }
    }
    uint32_t all_mask = (m == 32) ? 0xFFFFFFFFU : ((1U << m) - 1U);
    uint32_t free_mask = all_mask & ~has;
    while (free_mask) {
        int f = __builtin_ctz(free_mask);
        free_mask &= free_mask - 1;
        uint32_t vec = (1U << f);
        uint32_t tmp = has;
        while (tmp) {
            int p = __builtin_ctz(tmp);
            tmp &= tmp - 1;
            if ((piv[p] >> f) & 1U) vec |= (1U << p);
        }
        out.push_back(vec);
    }
}

// Intersect two subspaces V1, V2 of GF(2)^m (returns basis of V1 cap V2)
inline void intersect32(const std::vector<uint32_t>& V1, const std::vector<uint32_t>& V2,
                        int m, std::vector<uint32_t>& out) {
    out.clear();
    if (V1.empty() || V2.empty()) return;
    if (static_cast<int>(V2.size()) == m) {
        out = V1;
        return;
    }
    if (static_cast<int>(V1.size()) == m) {
        out = V2;
        return;
    }
    std::vector<uint32_t> cons;
    nullspace32(V2.data(), static_cast<int>(V2.size()), m, cons);
    if (cons.empty()) {
        out = V1;
        return;
    }
    int d1 = static_cast<int>(V1.size());
    uint32_t eqs[32];
    int neq = static_cast<int>(cons.size());
    for (int i = 0; i < neq; ++i) {
        uint32_t e = cons[i];
        uint32_t row = 0;
        for (int j = 0; j < d1; ++j) {
            if (__builtin_parity(V1[j] & e)) row |= (1U << j);
        }
        eqs[i] = row;
    }
    std::vector<uint32_t> ns;
    nullspace32(eqs, neq, d1, ns);
    out.reserve(ns.size());
    for (uint32_t c : ns) {
        uint32_t v = 0;
        while (c) {
            int j = __builtin_ctz(c);
            c &= c - 1;
            v ^= V1[j];
        }
        out.push_back(v);
    }
}

struct Line {
    uint8_t f;
    uint8_t g;
    uint32_t v;
    Vec256 c1;
    Vec256 c2;
};

struct BlockProblem {
    int k;
    int m;
    int D;
    int n_forms;
    uint32_t m_mask;
    uint32_t fixed_slot_mask;
    uint32_t row_last[8];
    std::vector<Vec256> kernel; // basis of relations for this block
    std::vector<std::vector<Vec256>> sub_kernels; // sub-(k-1)-slot kernels (chunk(r, s_omit) == 0)!

    inline uint32_t chunk(const Vec256& r, int s) const {
        int base = s * m;
        int wi = base >> 6;
        int sh = base & 63;
        uint64_t val = r.w[wi] >> sh;
        if (sh + m > 64 && wi + 1 < 4) val |= r.w[wi + 1] << (64 - sh);
        return static_cast<uint32_t>(val) & m_mask;
    }

    inline Vec256 col(uint8_t f, uint32_t v) const {
        Vec256 r{};
        uint32_t tmp = f;
        while (tmp) {
            int s = __builtin_ctz(tmp);
            tmp &= tmp - 1;
            int base = s * m;
            int wi = base >> 6;
            int sh = base & 63;
            r.w[wi] |= (static_cast<uint64_t>(v) << sh);
            if (sh + m > 64 && wi + 1 < 4) r.w[wi + 1] |= (static_cast<uint64_t>(v) >> (64 - sh));
        }
        return r;
    }

    // Check if padded last row is completable modulo relations R
    bool last_row_completable(const std::vector<Vec256>& rels) const {
        if (fixed_slot_mask == 0) return true;
        // Build mask of free coordinates in Vec256
        Vec256 free_mask{};
        for (int s = 0; s < k; ++s) {
            if (!((fixed_slot_mask >> s) & 1U)) {
                int base = s * m;
                for (int o = 0; o < m; ++o) free_mask.set_bit(base + o);
            }
        }
        // Check if any combination of rels vanishes on free_mask while having odd dot with row_last on fixed slots
        Echelon256 ech;
        Vec256 dot_vec[256];
        int dot_rhs[256] = {};
        for (const Vec256& r : rels) {
            Vec256 rf;
            rf.w[0] = r.w[0] & free_mask.w[0];
            rf.w[1] = r.w[1] & free_mask.w[1];
            rf.w[2] = r.w[2] & free_mask.w[2];
            rf.w[3] = r.w[3] & free_mask.w[3];
            int d = 0;
            uint32_t fm = fixed_slot_mask;
            while (fm) {
                int s = __builtin_ctz(fm);
                fm &= fm - 1;
                d ^= __builtin_parity(chunk(r, s) & row_last[s]);
            }
            while (!rf.is_zero()) {
                int p = rf.msb();
                if (!ech.has_piv(p)) {
                    ech.piv[p] = rf;
                    ech.has[p >> 6] |= (1ULL << (p & 63));
                    dot_rhs[p] = d;
                    d = -1;
                    break;
                }
                rf ^= ech.piv[p];
                d ^= dot_rhs[p];
            }
            if (d == 1) return false; // inconsistent!
        }
        return true;
    }

    // Compute form spaces V_f for all f = 1..n_forms and check span feasibility
    bool feasible(const std::vector<Vec256>& rels, std::vector<std::vector<uint32_t>>& spaces) const {
        if (!last_row_completable(rels)) return false;
        int nr = static_cast<int>(rels.size());
        std::vector<std::array<uint32_t, 8>> ch(nr);
        for (int i = 0; i < nr; ++i) {
            for (int s = 0; s < k; ++s) ch[i][s] = chunk(rels[i], s);
        }
        spaces.assign(n_forms + 1, {});
        Echelon256 ech;
        std::vector<uint32_t> cons(nr);
        for (int f = 1; f <= n_forms; ++f) {
            int nc = 0;
            for (int i = 0; i < nr; ++i) {
                uint32_t e = 0;
                uint32_t tmp = static_cast<uint32_t>(f);
                while (tmp) {
                    int s = __builtin_ctz(tmp);
                    tmp &= tmp - 1;
                    e ^= ch[i][s];
                }
                if (e) cons[nc++] = e;
            }
            if (nc == 0) {
                spaces[f].resize(m);
                for (int o = 0; o < m; ++o) spaces[f][o] = (1U << o);
            } else {
                nullspace32(cons.data(), nc, m, spaces[f]);
            }
            for (uint32_t v : spaces[f]) {
                ech.insert(col(static_cast<uint8_t>(f), v));
            }
        }
        return ech.rank == (D - nr);
    }

    int cuts_score(const Vec256& r, const std::vector<std::vector<uint32_t>>& spaces) const {
        uint32_t ch[8];
        for (int s = 0; s < k; ++s) ch[s] = chunk(r, s);
        int score = 0;
        for (int f = 1; f <= n_forms; ++f) {
            uint32_t e = 0;
            uint32_t tmp = static_cast<uint32_t>(f);
            while (tmp) {
                int s = __builtin_ctz(tmp);
                tmp &= tmp - 1;
                e ^= ch[s];
            }
            if (!e) continue;
            for (uint32_t v : spaces[f]) {
                if (__builtin_parity(e & v)) {
                    ++score;
                    break;
                }
            }
        }
        return score;
    }

    void build_lines(const std::vector<std::vector<uint32_t>>& spaces, Rng& rng,
                     std::vector<Line>& lines, int cap = 5, int samples = 24) const {
        lines.clear();
        std::vector<uint32_t> inter;
        for (int f = 1; f <= n_forms; ++f) {
            if (spaces[f].empty()) continue;
            for (int g = f + 1; g <= n_forms; ++g) {
                if (spaces[g].empty()) continue;
                intersect32(spaces[f], spaces[g], m, inter);
                int d = static_cast<int>(inter.size());
                if (d == 0) continue;
                if (d <= cap) {
                    int lim = 1 << d;
                    for (int code = 1; code < lim; ++code) {
                        uint32_t v = 0;
                        int tmp = code;
                        while (tmp) {
                            int j = __builtin_ctz(tmp);
                            tmp &= tmp - 1;
                            v ^= inter[j];
                        }
                        lines.push_back({static_cast<uint8_t>(f), static_cast<uint8_t>(g), v,
                                         col(static_cast<uint8_t>(f), v), col(static_cast<uint8_t>(g), v)});
                    }
                } else {
                    for (uint32_t v : inter) {
                        lines.push_back({static_cast<uint8_t>(f), static_cast<uint8_t>(g), v,
                                         col(static_cast<uint8_t>(f), v), col(static_cast<uint8_t>(g), v)});
                    }
                    for (int s = 0; s < samples; ++s) {
                        uint64_t r = rng.next();
                        uint32_t v = 0;
                        for (int j = 0; j < d; ++j) {
                            if ((r >> (j & 63)) & 1ULL) v ^= inter[j];
                        }
                        if (v) {
                            lines.push_back({static_cast<uint8_t>(f), static_cast<uint8_t>(g), v,
                                             col(static_cast<uint8_t>(f), v), col(static_cast<uint8_t>(g), v)});
                        }
                    }
                }
            }
        }
    }

    // 1-out/2-in quotient augmentation in single block!
    void augment_quotient(const std::vector<Line>& lines, std::vector<int>& sel,
                          int target_dim, Rng& rng, int max_pass = 40, int l1_cap = 40) const {
        int n_lines = static_cast<int>(lines.size());
        std::vector<uint8_t> in_sel(n_lines, 0);
        struct DecLine { int li; Vec256 r1, c1, r2, c2; };
        std::vector<DecLine> dec;
        dec.reserve(n_lines);
        struct Cand { int li; Vec256 i1, i2; };
        std::vector<Cand> cands;
        cands.reserve(n_lines);

        for (int pass = 0; pass < max_pass; ++pass) {
            if (2 * static_cast<int>(sel.size()) >= target_dim - 1) break;
            std::fill(in_sel.begin(), in_sel.end(), 0);
            TrackedBasis256 B;
            std::vector<std::pair<int, int>> pos(sel.size());
            for (size_t idx = 0; idx < sel.size(); ++idx) {
                int li = sel[idx];
                in_sel[li] = 1;
                int p1 = B.insert(lines[li].c1);
                int p2 = B.insert(lines[li].c2);
                pos[idx] = {p1, p2};
            }
            dec.clear();
            for (int li = 0; li < n_lines; ++li) {
                if (in_sel[li]) continue;
                Vec256 r1, c1, r2, c2;
                B.decompose(lines[li].c1, r1, c1);
                B.decompose(lines[li].c2, r2, c2);
                dec.push_back({li, r1, c1, r2, c2});
            }
            std::vector<int> order(sel.size());
            std::iota(order.begin(), order.end(), 0);
            rng.shuffle(order);
            int found_p = -1, found_l1 = -1, found_l2 = -1;
            for (int pi : order) {
                int px = pos[pi].first;
                int py = pos[pi].second;
                // Put px, py bits into unused top bits 188, 189 of Vec256 (since D <= 180!)
                cands.clear();
                for (const auto& d : dec) {
                    Vec256 i1 = d.r1;
                    if (d.c1.get_bit(px)) i1.set_bit(252);
                    if (d.c1.get_bit(py)) i1.set_bit(253);
                    if (i1.is_zero()) continue;
                    Vec256 i2 = d.r2;
                    if (d.c2.get_bit(px)) i2.set_bit(252);
                    if (d.c2.get_bit(py)) i2.set_bit(253);
                    if (i2.is_zero() || i1 == i2) continue;
                    cands.push_back({d.li, i1, i2});
                }
                if (cands.size() < 2) continue;
                rng.shuffle(cands);
                int lim1 = std::min(static_cast<int>(cands.size()), l1_cap);
                for (int a = 0; a < lim1; ++a) {
                    Echelon256 e2;
                    e2.insert(cands[a].i1);
                    e2.insert(cands[a].i2);
                    for (int b = a + 1; b < static_cast<int>(cands.size()); ++b) {
                        Vec256 y1 = e2.reduce(cands[b].i1);
                        if (y1.is_zero()) continue;
                        Vec256 y2 = e2.reduce(cands[b].i2);
                        if (y2.is_zero() || y1 == y2) continue;
                        found_p = pi;
                        found_l1 = cands[a].li;
                        found_l2 = cands[b].li;
                        break;
                    }
                    if (found_p >= 0) break;
                }
                if (found_p >= 0) break;
            }
            if (found_p < 0) break;
            sel[found_p] = found_l1;
            sel.push_back(found_l2);
        }
    }

    struct PairingRes {
        int products = 1000000;
        std::vector<std::array<uint32_t, 3>> pairs;   // (f, g, v)
        std::vector<std::array<uint32_t, 2>> singles; // (f, v)
    };

    PairingRes pair_lines(const std::vector<std::vector<uint32_t>>& spaces, int target_dim,
                          const std::vector<Line>& lines, Rng& rng, int trials = 4,
                          const std::vector<std::array<uint32_t, 3>>* seed_pairs = nullptr) const {
        PairingRes best;
        int ideal = (target_dim + 1) / 2;
        int n_lines = static_cast<int>(lines.size());
        std::vector<int> order(n_lines);
        std::iota(order.begin(), order.end(), 0);

        for (int tr = 0; tr < trials; ++tr) {
            Echelon256 ech;
            std::vector<int> sel;
            sel.reserve(target_dim / 2);
            if (tr == 0 && seed_pairs != nullptr && !seed_pairs->empty()) {
                // First try keeping surviving seed pairs!
                for (const auto& sp : *seed_pairs) {
                    // Check if sp is in lines
                    for (int li = 0; li < n_lines; ++li) {
                        if (lines[li].f == sp[0] && lines[li].g == sp[1] && lines[li].v == sp[2]) {
                            Vec256 r1 = ech.reduce(lines[li].c1);
                            if (r1.is_zero()) break;
                            Vec256 r2 = ech.reduce(lines[li].c2);
                            if (r2.is_zero() || r1 == r2) break;
                            ech.insert(lines[li].c1);
                            ech.insert(lines[li].c2);
                            sel.push_back(li);
                            break;
                        }
                    }
                }
            }
            rng.shuffle(order);
            for (int li : order) {
                if (2 * static_cast<int>(sel.size()) >= target_dim - 1) break;
                Vec256 r1 = ech.reduce(lines[li].c1);
                if (r1.is_zero()) continue;
                Vec256 r2 = ech.reduce(lines[li].c2);
                if (r2.is_zero() || r1 == r2) continue;
                ech.insert(lines[li].c1);
                ech.insert(lines[li].c2);
                sel.push_back(li);
            }
            if (2 * static_cast<int>(sel.size()) < target_dim - 1) {
                augment_quotient(lines, sel, target_dim, rng, 32, 40);
            }
            int np = static_cast<int>(sel.size());
            int prod = target_dim - np; // np pairs + (target_dim - 2*np) singles = target_dim - np!
            if (prod < best.products) {
                // Complete with singles
                Echelon256 ech2;
                best.pairs.clear();
                best.singles.clear();
                for (int li : sel) {
                    ech2.insert(lines[li].c1);
                    ech2.insert(lines[li].c2);
                    best.pairs.push_back({lines[li].f, lines[li].g, lines[li].v});
                }
                for (int f = 1; f <= n_forms && ech2.rank < target_dim; ++f) {
                    for (uint32_t v : spaces[f]) {
                        if (ech2.insert(col(static_cast<uint8_t>(f), v))) {
                            best.singles.push_back({static_cast<uint32_t>(f), v});
                            if (ech2.rank == target_dim) break;
                        }
                    }
                }
                if (ech2.rank == target_dim) {
                    best.products = static_cast<int>(best.pairs.size() + best.singles.size());
                }
            }
            if (best.products <= ideal) break;
        }
        return best;
    }

    int kills_score(const Vec256& r, const std::vector<Line>& lines,
                    const std::vector<std::array<uint32_t, 3>>& sel_pairs) const {
        int score = 0;
        for (const auto& sp : sel_pairs) {
            if (r.dot(col(static_cast<uint8_t>(sp[0]), sp[2])) ||
                r.dot(col(static_cast<uint8_t>(sp[1]), sp[2]))) {
                score += 3;
            }
        }
        for (const auto& ln : lines) {
            if (r.dot(ln.c1) || r.dot(ln.c2)) ++score;
        }
        return score;
    }

    // Generate candidate kernel relations outside `piv` (and optionally outside `excl`)
    void sample_candidates(const Echelon256& piv, const Echelon256* excl,
                           const PairingRes* cur_pr, Rng& rng,
                           std::vector<Vec256>& cands, int pool = 64, int protect = 24) const {
        cands.clear();
        // Quotient basis Q of kernel modulo piv
        Echelon256 qpiv = piv;
        std::vector<Vec256> Q;
        for (const Vec256& r : kernel) {
            Vec256 rr = qpiv.reduce(r);
            if (!rr.is_zero()) {
                qpiv.insert(rr);
                Q.push_back(rr);
            }
        }
        int dq = static_cast<int>(Q.size());
        if (dq == 0) return;

        auto push_if_new = [&](const Vec256& v) {
            if (v.is_zero()) return;
            if (excl != nullptr && excl->reduce(v).is_zero()) return;
            for (const auto& x : cands) if (x == v) return;
            cands.push_back(v);
        };

        if (dq <= 6) {
            int lim = 1 << dq;
            for (int code = 1; code < lim; ++code) {
                Vec256 v{};
                int tmp = code;
                while (tmp) {
                    int j = __builtin_ctz(tmp);
                    tmp &= tmp - 1;
                    v ^= Q[j];
                }
                push_if_new(v);
            }
        } else {
            for (const auto& q : Q) push_if_new(q);
            // Sample from sub-(k-1)-slot kernels (sparse relations leaving 1 slot completely untouched!)
            for (const auto& sk : sub_kernels) {
                if (sk.empty()) continue;
                Echelon256 spiv = piv;
                std::vector<Vec256> SQ;
                for (const auto& r : sk) {
                    Vec256 rr = spiv.reduce(r);
                    if (!rr.is_zero()) { spiv.insert(rr); SQ.push_back(rr); }
                }
                int sdq = static_cast<int>(SQ.size());
                if (sdq == 0) continue;
                for (const auto& q : SQ) push_if_new(q);
                int nsub = std::min(16, pool / std::max(1, k));
                for (int i = 0; i < nsub; ++i) {
                    Vec256 v{};
                    uint64_t rr = rng.next();
                    for (int j = 0; j < sdq; ++j) {
                        if ((j & 63) == 0 && j > 0) rr = rng.next();
                        if ((rr >> (j & 63)) & 1ULL) v ^= SQ[j];
                    }
                    push_if_new(v);
                }
            }
            for (int i = 0; i < pool; ++i) {
                Vec256 v{};
                uint64_t r = rng.next();
                for (int j = 0; j < dq; ++j) {
                    if ((j & 63) == 0 && j > 0) r = rng.next();
                    if ((r >> (j & 63)) & 1ULL) v ^= Q[j];
                }
                push_if_new(v);
            }
        }

        // Complete-pair-protecting candidates orthogonal to random subsets of current PAIRS (both c1 AND c2)!
        if (protect > 0 && cur_pr != nullptr && dq >= 3 && !cur_pr->pairs.empty()) {
            int npairs = static_cast<int>(cur_pr->pairs.size());
            std::vector<std::pair<Vec256, Vec256>> pvecs;
            pvecs.reserve(npairs);
            for (const auto& sp : cur_pr->pairs) {
                pvecs.push_back({col(static_cast<uint8_t>(sp[0]), sp[2]),
                                 col(static_cast<uint8_t>(sp[1]), sp[2])});
            }
            int max_p = std::max(1, std::min((dq - 1) / 2, npairs));
            std::vector<int> pidx(npairs);
            std::iota(pidx.begin(), pidx.end(), 0);
            for (int p = 0; p < protect; ++p) {
                rng.shuffle(pidx);
                int take = (p % 3 == 0) ? max_p : std::max(1, max_p - (p % 3));
                std::vector<Vec256> eqs;
                eqs.reserve(2 * take);
                for (int s = 0; s < take; ++s) {
                    const auto& pr = pvecs[pidx[s]];
                    Vec256 e1{}, e2{};
                    for (int j = 0; j < dq; ++j) {
                        if (Q[j].dot(pr.first)) e1.set_bit(j);
                        if (Q[j].dot(pr.second)) e2.set_bit(j);
                    }
                    if (!e1.is_zero()) eqs.push_back(e1);
                    if (!e2.is_zero()) eqs.push_back(e2);
                }
                auto ns = nullspace256(eqs, dq);
                if (!ns.empty()) {
                    Vec256 v{};
                    uint64_t rr = rng.next();
                    bool any = false;
                    for (size_t i = 0; i < ns.size(); ++i) {
                        if ((rr >> (i & 63)) & 1ULL) {
                            any = true;
                            for (int j = 0; j < dq; ++j) {
                                if (ns[i].get_bit(j)) v ^= Q[j];
                            }
                        }
                    }
                    if (!any) {
                        for (int j = 0; j < dq; ++j) {
                            if (ns[0].get_bit(j)) v ^= Q[j];
                        }
                    }
                    push_if_new(v);
                }
            }
        }
    }

    void recombine(std::vector<Vec256>& vecs, Rng& rng) const {
        int n = static_cast<int>(vecs.size());
        if (n <= 1) return;
        std::vector<Vec256> out;
        out.reserve(n);
        Echelon256 ech;
        while (static_cast<int>(out.size()) < n) {
            Vec256 v{};
            uint64_t r = rng.next();
            for (int i = 0; i < n; ++i) {
                if ((i & 63) == 0 && i > 0) r = rng.next();
                if ((r >> (i & 63)) & 1ULL) v ^= vecs[i];
            }
            if (!v.is_zero() && ech.insert(v)) out.push_back(v);
        }
        vecs = std::move(out);
    }

    // Full Phase 1 + Phase 2 + Exchange solver for ONE block!
    void solve(uint64_t seed, double time_budget_s,
               std::vector<Vec256>& best_rels, PairingRes& best_pr) const {
        auto t0 = std::chrono::steady_clock::now();
        auto elapsed = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        Rng rng(seed);
        std::vector<Vec256> rels;
        Echelon256 piv;
        std::vector<std::vector<uint32_t>> spaces;
        bool ok = feasible(rels, spaces);
        (void)ok;
        std::vector<Line> lines;
        PairingRes cur_pr;
        bool have_pr = false;

        int check_from = std::max(0, (m / 2) - 4);
        // Phase 1: PURE cuts_score admission (keeps form spaces balanced & pairing perfect!)
        std::vector<Vec256> cands;
        int fails = 0;
        while (fails < 6 && elapsed() < time_budget_s * 0.45) {
            sample_candidates(piv, nullptr, nullptr, rng, cands, 120, 0);
            if (cands.empty()) break;
            std::vector<std::pair<int, int>> scored;
            scored.reserve(cands.size());
            for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
                scored.push_back({cuts_score(cands[i], spaces), i});
            }
            std::sort(scored.begin(), scored.end());
            bool added = false;
            int lim = std::min(static_cast<int>(scored.size()), 16);
            for (int idx = 0; idx < lim; ++idx) {
                const Vec256& r = cands[scored[idx].second];
                auto trial = rels;
                trial.push_back(r);
                std::vector<std::vector<uint32_t>> sp;
                if (!feasible(trial, sp)) continue;
                int nr = static_cast<int>(trial.size());
                int tdim = D - nr;
                int ideal = (tdim + 1) / 2;
                if (nr >= check_from) {
                    std::vector<Line> nlines;
                    build_lines(sp, rng, nlines, 6, 40);
                    auto pr = pair_lines(sp, tdim, nlines, rng, 5, have_pr ? &cur_pr.pairs : nullptr);
                    if (pr.products > ideal) continue;
                    cur_pr = std::move(pr);
                    lines = std::move(nlines);
                    have_pr = true;
                }
                rels = std::move(trial);
                spaces = std::move(sp);
                piv.insert(r);
                added = true;
                break;
            }
            fails = added ? 0 : fails + 1;
        }

        // Ensure we have a pairing for Phase 1 result
        int tdim = D - static_cast<int>(rels.size());
        build_lines(spaces, rng, lines, 6, 48);
        if (!have_pr || cur_pr.products > (tdim + 1) / 2) {
            cur_pr = pair_lines(spaces, tdim, lines, rng, 10, have_pr ? &cur_pr.pairs : nullptr);
            have_pr = true;
        }
        best_rels = rels;
        best_pr = cur_pr;

        // Phase 2: kills_score + template-protecting admission (allow excess <= 1 while admitting)
        fails = 0;
        while (fails < 6 && elapsed() < time_budget_s * 0.72) {
            sample_candidates(piv, nullptr, &cur_pr, rng, cands, 120, 40);
            if (cands.empty()) break;
            std::vector<std::pair<int, int>> scored;
            scored.reserve(cands.size());
            for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
                scored.push_back({kills_score(cands[i], lines, cur_pr.pairs), i});
            }
            std::sort(scored.begin(), scored.end());
            bool added = false;
            int lim = std::min(static_cast<int>(scored.size()), 14);
            int cur_n = cur_pr.products;
            for (int idx = 0; idx < lim; ++idx) {
                const Vec256& r = cands[scored[idx].second];
                auto trial = rels;
                trial.push_back(r);
                std::vector<std::vector<uint32_t>> sp;
                if (!feasible(trial, sp)) continue;
                int ntdim = D - static_cast<int>(trial.size());
                int nideal = (ntdim + 1) / 2;
                std::vector<Line> nlines;
                build_lines(sp, rng, nlines, 6, 40);
                auto pr = pair_lines(sp, ntdim, nlines, rng, 5, &cur_pr.pairs);
                if (pr.products <= cur_n && pr.products - nideal <= 1) {
                    rels = std::move(trial);
                    spaces = std::move(sp);
                    lines = std::move(nlines);
                    cur_pr = std::move(pr);
                    piv.insert(r);
                    added = true;
                    if (cur_pr.products < best_pr.products ||
                        (cur_pr.products == best_pr.products && rels.size() > best_rels.size())) {
                        best_rels = rels;
                        best_pr = cur_pr;
                    }
                    break;
                }
            }
            fails = added ? 0 : fails + 1;
        }

        // Phase 3: Exchange search (drop j in {1, 2}, re-admit j+1!)
        int stall = 0;
        const int drops[4] = {1, 1, 2, 0};
        while (stall < 120 && elapsed() < time_budget_s) {
            int j = drops[rng.randrange(4)];
            if (static_cast<int>(rels.size()) < j) { ++stall; continue; }
            auto mixed = rels;
            if (j > 0) recombine(mixed, rng);
            std::vector<Vec256> work(mixed.begin() + j, mixed.end());
            Echelon256 wpiv, excl;
            for (const auto& r : work) { wpiv.insert(r); excl.insert(r); }
            for (int i = 0; i < j; ++i) excl.insert(mixed[i]);

            std::vector<std::vector<uint32_t>> wsp;
            if (!feasible(work, wsp)) { ++stall; continue; }
            std::vector<Line> wlines;
            build_lines(wsp, rng, wlines, 5, 24);
            auto wpr = pair_lines(wsp, D - static_cast<int>(work.size()), wlines, rng, 2, &cur_pr.pairs);

            int target_nrel = static_cast<int>(rels.size()) + 1;
            int cur_n = cur_pr.products;
            bool first = true;
            while (static_cast<int>(work.size()) < target_nrel && elapsed() < time_budget_s) {
                sample_candidates(wpiv, first ? &excl : nullptr, &wpr, rng, cands, 64, 24);
                if (cands.empty()) break;
                std::vector<std::pair<int, int>> scored;
                scored.reserve(cands.size());
                for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
                    scored.push_back({kills_score(cands[i], wlines, wpr.pairs), i});
                }
                std::sort(scored.begin(), scored.end());
                int lim = std::min(static_cast<int>(scored.size()), 6);
                bool got = false;
                for (int idx = 0; idx < lim; ++idx) {
                    const Vec256& r = cands[scored[idx].second];
                    auto trial = work;
                    trial.push_back(r);
                    std::vector<std::vector<uint32_t>> sp;
                    if (!feasible(trial, sp)) continue;
                    int ntdim = D - static_cast<int>(trial.size());
                    int nideal = (ntdim + 1) / 2;
                    std::vector<Line> nl;
                    build_lines(sp, rng, nl, 5, 24);
                    auto pr = pair_lines(sp, ntdim, nl, rng, 3, &wpr.pairs);
                    if (pr.products <= cur_n && pr.products - nideal <= 1) {
                        work = std::move(trial);
                        wsp = std::move(sp);
                        wlines = std::move(nl);
                        wpr = std::move(pr);
                        wpiv.insert(r);
                        first = false;
                        got = true;
                        break;
                    }
                }
                if (!got) break;
            }

            if (work.size() > rels.size() && wpr.products <= cur_n) {
                // Progress! Polish pairing!
                int ntdim = D - static_cast<int>(work.size());
                if (wpr.products > (ntdim + 1) / 2) {
                    auto pol = pair_lines(wsp, ntdim, wlines, rng, 12, &wpr.pairs);
                    if (pol.products < wpr.products) wpr = std::move(pol);
                }
                rels = std::move(work);
                spaces = std::move(wsp);
                lines = std::move(wlines);
                cur_pr = std::move(wpr);
                piv = wpiv;
                stall = 0;
                if (cur_pr.products < best_pr.products ||
                    (cur_pr.products == best_pr.products && rels.size() > best_rels.size())) {
                    best_rels = rels;
                    best_pr = cur_pr;
                }
            } else if (work.size() == rels.size() && wpr.products <= cur_n && j > 0) {
                // Neutral plateau move!
                rels = std::move(work);
                spaces = std::move(wsp);
                lines = std::move(wlines);
                cur_pr = std::move(wpr);
                piv = wpiv;
                ++stall;
            } else {
                ++stall;
            }
        }

        // Final high-trial polish on best_rels
        std::vector<std::vector<uint32_t>> bsp;
        if (feasible(best_rels, bsp)) {
            int bdim = D - static_cast<int>(best_rels.size());
            if (best_pr.products > (bdim + 1) / 2) {
                std::vector<Line> blines;
                build_lines(bsp, rng, blines, 6, 48);
                auto pol = pair_lines(bsp, bdim, blines, rng, 24, &best_pr.pairs);
                if (pol.products < best_pr.products) best_pr = std::move(pol);
            }
        }
    }
};

} // namespace

// C API: Solve ONE independent block of k <= 6 low slots, m <= 32 output bits!
// rows_k: [H_k * k] uint32_t (row-major: h * k + s)
// row_last: [k] uint32_t (only slots where fixed_slot_mask bit s is 1 are used)
// Outputs:
//   out_rels:    [max_rels * 3] uint64_t (each relation as Vec256)
//   out_pairs:   [max_pairs * 3] uint32_t (f, g, v)
//   out_singles: [max_singles * 2] uint32_t (f, v)
//   out_counts:  [3] int32_t (n_rels, n_pairs, n_singles)
// Returns total products = n_pairs + n_singles (or -1 on error).
EXPORT int gf2_plan_block_256(
    int k,
    int m,
    int H_k,
    const uint32_t* rows_k,
    uint32_t fixed_slot_mask,
    const uint32_t* row_last,
    uint64_t seed,
    double time_budget_s,
    uint64_t* out_rels,
    uint32_t* out_pairs,
    uint32_t* out_singles,
    int32_t* out_counts
) {
    if (k < 1 || k > 7 || m < 1 || m > 32 || k * m > 250) return -1;
    BlockProblem P;
    P.k = k;
    P.m = m;
    P.D = k * m;
    P.n_forms = (1 << k) - 1;
    P.m_mask = (m == 32) ? 0xFFFFFFFFU : ((1U << m) - 1U);
    P.fixed_slot_mask = fixed_slot_mask;
    for (int s = 0; s < k; ++s) P.row_last[s] = row_last ? (row_last[s] & P.m_mask) : 0U;

    std::vector<Vec256> rows(H_k);
    for (int h = 0; h < H_k; ++h) {
        Vec256 r{};
        for (int s = 0; s < k; ++s) {
            uint32_t val = rows_k[h * k + s] & P.m_mask;
            int base = s * m;
            int wi = base >> 6;
            int sh = base & 63;
            r.w[wi] |= (static_cast<uint64_t>(val) << sh);
            if (sh + m > 64 && wi + 1 < 4) r.w[wi + 1] |= (static_cast<uint64_t>(val) >> (64 - sh));
        }
        rows[h] = r;
    }
    P.kernel = nullspace256(rows, P.D);
    // Precompute sub-(k-1)-slot kernels (relations with 0 on one slot -> half cuts_score!)
    P.sub_kernels.clear();
    if (k >= 3 && (k - 1) * m > H_k) {
        int D_sub = (k - 1) * m;
        for (int omit = 0; omit < k; ++omit) {
            std::vector<Vec256> srows(H_k);
            for (int h = 0; h < H_k; ++h) {
                Vec256 sr{};
                int idx_s = 0;
                for (int s = 0; s < k; ++s) {
                    if (s == omit) continue;
                    uint32_t val = rows_k[h * k + s] & P.m_mask;
                    int base = idx_s * m;
                    int wi = base >> 6, sh = base & 63;
                    sr.w[wi] |= (static_cast<uint64_t>(val) << sh);
                    if (sh + m > 64 && wi + 1 < 4) sr.w[wi + 1] |= (static_cast<uint64_t>(val) >> (64 - sh));
                    ++idx_s;
                }
                srows[h] = sr;
            }
            auto sns = nullspace256(srows, D_sub);
            std::vector<Vec256> lifted;
            lifted.reserve(sns.size());
            for (const Vec256& v : sns) {
                Vec256 lv{};
                int idx_s = 0;
                for (int s = 0; s < k; ++s) {
                    if (s == omit) continue;
                    int sb = idx_s * m;
                    int swi = sb >> 6, ssh = sb & 63;
                    uint64_t val = v.w[swi] >> ssh;
                    if (ssh + m > 64 && swi + 1 < 4) val |= v.w[swi + 1] << (64 - ssh);
                    val &= P.m_mask;
                    int db = s * m;
                    int dwi = db >> 6, dsh = db & 63;
                    lv.w[dwi] |= (val << dsh);
                    if (dsh + m > 64 && dwi + 1 < 4) lv.w[dwi + 1] |= (val >> (64 - dsh));
                    ++idx_s;
                }
                lifted.push_back(lv);
            }
            P.sub_kernels.push_back(std::move(lifted));
        }
    }

    std::vector<Vec256> best_rels;
    BlockProblem::PairingRes best_pr;
    P.solve(seed, time_budget_s, best_rels, best_pr);

    int nr = static_cast<int>(best_rels.size());
    int np = static_cast<int>(best_pr.pairs.size());
    int ns = static_cast<int>(best_pr.singles.size());
    for (int i = 0; i < nr; ++i) {
        out_rels[4 * i + 0] = best_rels[i].w[0];
        out_rels[4 * i + 1] = best_rels[i].w[1];
        out_rels[4 * i + 2] = best_rels[i].w[2];
        out_rels[4 * i + 3] = best_rels[i].w[3];
    }
    for (int i = 0; i < np; ++i) {
        out_pairs[3 * i + 0] = best_pr.pairs[i][0];
        out_pairs[3 * i + 1] = best_pr.pairs[i][1];
        out_pairs[3 * i + 2] = best_pr.pairs[i][2];
    }
    for (int i = 0; i < ns; ++i) {
        out_singles[2 * i + 0] = best_pr.singles[i][0];
        out_singles[2 * i + 1] = best_pr.singles[i][1];
    }
    out_counts[0] = nr;
    out_counts[1] = np;
    out_counts[2] = ns;
    return np + ns;
}
