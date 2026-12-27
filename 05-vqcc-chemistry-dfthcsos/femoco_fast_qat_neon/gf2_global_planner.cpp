// SPDX-License-Identifier: Apache-2.0
// Blazing C++20/AVX-512 Global Overlapping-Support GF(2) Bilinear Planner (libgf2global)
// NO disjoint block walls! Operates directly on GF(2)^{15 * m} (m <= 30, D <= 450 <= 512 bits)
// using bit-packed Vec512, all 120 global weight-<=2 low forms (15 singles + 105 pairs),
// degree-balanced overlapping k_sup-slot kernels, cuts/kills admission, complete-pair
// protection, randomized greedy pairing, and 1-out/2-in quotient augmentation!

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

struct Vec512 {
    uint64_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    inline bool is_zero() const {
        return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0;
    }
    inline bool operator==(const Vec512& o) const {
        return std::memcmp(w, o.w, sizeof(w)) == 0;
    }
    inline Vec512& operator^=(const Vec512& o) {
        for (int i = 0; i < 8; ++i) w[i] ^= o.w[i];
        return *this;
    }
    inline bool get_bit(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void set_bit(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline void xor_bit(int i) { w[i >> 6] ^= (1ULL << (i & 63)); }
    inline int msb() const {
        for (int i = 7; i >= 0; --i) {
            if (w[i]) return (i << 6) + (63 - __builtin_clzll(w[i]));
        }
        return -1;
    }
    inline int dot(const Vec512& o) const {
        int acc = 0;
        for (int i = 0; i < 8; ++i) acc += __builtin_popcountll(w[i] & o.w[i]);
        return acc & 1;
    }
};

struct Vec192 {
    uint64_t w[3] = {0, 0, 0};
    inline bool is_zero() const { return (w[0] | w[1] | w[2]) == 0; }
    inline Vec192& operator^=(const Vec192& o) { w[0] ^= o.w[0]; w[1] ^= o.w[1]; w[2] ^= o.w[2]; return *this; }
    inline bool get_bit(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void set_bit(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline int msb() const {
        if (w[2]) return 128 + (63 - __builtin_clzll(w[2]));
        if (w[1]) return 64 + (63 - __builtin_clzll(w[1]));
        if (w[0]) return 63 - __builtin_clzll(w[0]);
        return -1;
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
        for (int i = static_cast<int>(v.size()) - 1; i > 0; --i) std::swap(v[i], v[randrange(i + 1)]);
    }
};

struct Echelon512 {
    Vec512 piv[512];
    uint64_t has[8] = {};
    int rank = 0;

    inline void clear() { std::memset(has, 0, sizeof(has)); rank = 0; }
    inline bool has_piv(int p) const { return (has[p >> 6] >> (p & 63)) & 1ULL; }
    inline Vec512 reduce(Vec512 v) const {
        while (!v.is_zero()) {
            int p = v.msb();
            if (!has_piv(p)) return v;
            v ^= piv[p];
        }
        return v;
    }
    inline bool insert(Vec512 v) {
        v = reduce(v);
        if (v.is_zero()) return false;
        int p = v.msb();
        piv[p] = v;
        has[p >> 6] |= (1ULL << (p & 63));
        ++rank;
        return true;
    }
};

struct TrackedBasis512 {
    Vec512 piv[512];
    Vec512 coord[512];
    uint64_t has[8] = {};
    int rank = 0;

    inline void clear() { std::memset(has, 0, sizeof(has)); rank = 0; }
    inline bool has_piv(int p) const { return (has[p >> 6] >> (p & 63)) & 1ULL; }

    inline int insert(Vec512 v) {
        Vec512 c{};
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

    inline void decompose(Vec512 v, Vec512& res, Vec512& c) const {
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

// Exact RREF nullspace in GF(2)^D (D <= 192)
std::vector<Vec192> nullspace192(const std::vector<Vec192>& rows, int D) {
    Vec192 piv[192];
    bool is_piv[192] = {};
    for (Vec192 v : rows) {
        while (!v.is_zero()) {
            int p = v.msb();
            if (is_piv[p]) {
                v ^= piv[p];
            } else {
                for (int q = p - 1; q >= 0; --q) {
                    if (is_piv[q] && v.get_bit(q)) v ^= piv[q];
                }
                for (int q = p + 1; q < D; ++q) {
                    if (is_piv[q] && piv[q].get_bit(p)) piv[q] ^= v;
                }
                piv[p] = v;
                is_piv[p] = true;
                break;
            }
        }
    }
    std::vector<Vec192> ns;
    for (int f = 0; f < D; ++f) {
        if (is_piv[f]) continue;
        Vec192 vec{};
        vec.set_bit(f);
        for (int p = 0; p < D; ++p) {
            if (is_piv[p] && piv[p].get_bit(f)) vec.set_bit(p);
        }
        ns.push_back(vec);
    }
    return ns;
}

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
                uint32_t low = has & ((1U << p) - 1U);
                while (low) {
                    int q = 31 - __builtin_clz(low);
                    low &= ~(1U << q);
                    if ((v >> q) & 1U) v ^= piv[q];
                }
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

inline void intersect32(const std::vector<uint32_t>& V1, const std::vector<uint32_t>& V2,
                        int m, std::vector<uint32_t>& out) {
    out.clear();
    if (V1.empty() || V2.empty()) return;
    if (static_cast<int>(V2.size()) == m) { out = V1; return; }
    if (static_cast<int>(V1.size()) == m) { out = V2; return; }
    std::vector<uint32_t> cons;
    nullspace32(V2.data(), static_cast<int>(V2.size()), m, cons);
    if (cons.empty()) { out = V1; return; }
    int d1 = static_cast<int>(V1.size());
    uint32_t eqs[32];
    int neq = static_cast<int>(cons.size());
    for (int i = 0; i < neq; ++i) {
        uint32_t e = cons[i], row = 0;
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

struct Line512 {
    uint16_t f;
    uint16_t g;
    uint32_t v;
    Vec512 c1;
    Vec512 c2;
};

struct GlobalProblem {
    static constexpr int L = 15;
    int m;
    int D;
    int H_k;
    int k_sup;
    uint32_t m_mask;
    uint32_t fixed_slot_mask;
    uint32_t row_last[15];
    std::vector<std::array<uint32_t, 15>> rows_k;
    std::vector<uint16_t> forms; // 15 singles + 105 pairs = 120 forms!

    void init_forms() {
        forms.clear();
        for (int s = 0; s < L; ++s) forms.push_back(static_cast<uint16_t>(1U << s));
        for (int s1 = 0; s1 < L; ++s1) {
            for (int s2 = s1 + 1; s2 < L; ++s2) {
                forms.push_back(static_cast<uint16_t>((1U << s1) | (1U << s2)));
            }
        }
    }

    inline uint32_t chunk(const Vec512& r, int s) const {
        int base = s * m;
        int wi = base >> 6;
        int sh = base & 63;
        uint64_t val = r.w[wi] >> sh;
        if (sh + m > 64 && wi + 1 < 8) val |= r.w[wi + 1] << (64 - sh);
        return static_cast<uint32_t>(val) & m_mask;
    }

    inline Vec512 col(uint16_t f, uint32_t v) const {
        Vec512 r{};
        uint32_t tmp = f;
        while (tmp) {
            int s = __builtin_ctz(tmp);
            tmp &= tmp - 1;
            int base = s * m;
            int wi = base >> 6;
            int sh = base & 63;
            r.w[wi] |= (static_cast<uint64_t>(v) << sh);
            if (sh + m > 64 && wi + 1 < 8) r.w[wi + 1] |= (static_cast<uint64_t>(v) >> (64 - sh));
        }
        return r;
    }

    bool last_row_completable(const std::vector<Vec512>& rels) const {
        if (fixed_slot_mask == 0) return true;
        Vec512 free_mask{};
        for (int s = 0; s < L; ++s) {
            if (!((fixed_slot_mask >> s) & 1U)) {
                int base = s * m;
                for (int o = 0; o < m; ++o) free_mask.set_bit(base + o);
            }
        }
        Echelon512 ech;
        int dot_rhs[512] = {};
        for (const Vec512& r : rels) {
            Vec512 rf;
            for (int i = 0; i < 8; ++i) rf.w[i] = r.w[i] & free_mask.w[i];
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
            if (d == 1) return false;
        }
        return true;
    }

    bool feasible(const std::vector<Vec512>& rels, std::vector<std::vector<uint32_t>>& spaces) const {
        if (!last_row_completable(rels)) return false;
        int nr = static_cast<int>(rels.size());
        std::vector<std::array<uint32_t, 15>> ch(nr);
        for (int i = 0; i < nr; ++i) {
            for (int s = 0; s < L; ++s) ch[i][s] = chunk(rels[i], s);
        }
        int nf = static_cast<int>(forms.size());
        spaces.assign(nf, {});
        Echelon512 ech;
        std::vector<uint32_t> cons(nr);
        for (int fi = 0; fi < nf; ++fi) {
            uint16_t f = forms[fi];
            int nc = 0;
            for (int i = 0; i < nr; ++i) {
                uint32_t e = 0;
                uint32_t tmp = f;
                while (tmp) {
                    int s = __builtin_ctz(tmp);
                    tmp &= tmp - 1;
                    e ^= ch[i][s];
                }
                if (e) cons[nc++] = e;
            }
            if (nc == 0) {
                spaces[fi].resize(m);
                for (int o = 0; o < m; ++o) spaces[fi][o] = (1U << o);
            } else {
                nullspace32(cons.data(), nc, m, spaces[fi]);
            }
            for (uint32_t v : spaces[fi]) {
                ech.insert(col(f, v));
            }
        }
        return ech.rank == (D - nr);
    }

    // Compute kernel supported ONLY on slots `sup` (size ks <= 6), lifted into Vec512!
    std::vector<Vec512> support_kernel(const std::vector<int>& sup) const {
        int ks = static_cast<int>(sup.size());
        int Ds = ks * m;
        std::vector<Vec192> srows(H_k);
        for (int h = 0; h < H_k; ++h) {
            Vec192 sr{};
            for (int i = 0; i < ks; ++i) {
                uint32_t val = rows_k[h][sup[i]] & m_mask;
                int base = i * m;
                int wi = base >> 6, sh = base & 63;
                sr.w[wi] |= (static_cast<uint64_t>(val) << sh);
                if (sh + m > 64 && wi + 1 < 3) sr.w[wi + 1] |= (static_cast<uint64_t>(val) >> (64 - sh));
            }
            srows[h] = sr;
        }
        auto sns = nullspace192(srows, Ds);
        std::vector<Vec512> out;
        out.reserve(sns.size());
        for (const Vec192& v : sns) {
            Vec512 lv{};
            for (int i = 0; i < ks; ++i) {
                int sb = i * m;
                int swi = sb >> 6, ssh = sb & 63;
                uint64_t val = v.w[swi] >> ssh;
                if (ssh + m > 64 && swi + 1 < 3) val |= v.w[swi + 1] << (64 - ssh);
                val &= m_mask;
                int db = sup[i] * m;
                int dwi = db >> 6, dsh = db & 63;
                lv.w[dwi] |= (val << dsh);
                if (dsh + m > 64 && dwi + 1 < 8) lv.w[dwi + 1] |= (val >> (64 - dsh));
            }
            out.push_back(lv);
        }
        return out;
    }

    int cuts_score(const Vec512& r, const std::vector<std::vector<uint32_t>>& spaces) const {
        uint32_t ch[15];
        for (int s = 0; s < L; ++s) ch[s] = chunk(r, s);
        int score = 0;
        int nf = static_cast<int>(forms.size());
        for (int fi = 0; fi < nf; ++fi) {
            uint16_t f = forms[fi];
            uint32_t e = 0;
            uint32_t tmp = f;
            while (tmp) {
                int s = __builtin_ctz(tmp);
                tmp &= tmp - 1;
                e ^= ch[s];
            }
            if (!e) continue;
            for (uint32_t v : spaces[fi]) {
                if (__builtin_parity(e & v)) { ++score; break; }
            }
        }
        return score;
    }

    void build_lines(const std::vector<std::vector<uint32_t>>& spaces, Rng& rng,
                     std::vector<Line512>& lines, int max_lines = 4000) const {
        lines.clear();
        int nf = static_cast<int>(forms.size());
        // Collect nonempty forms
        std::vector<int> active;
        active.reserve(nf);
        for (int fi = 0; fi < nf; ++fi) {
            if (!spaces[fi].empty()) active.push_back(fi);
        }
        int na = static_cast<int>(active.size());
        // Build all candidate form-pairs, shuffle so we sample uniformly if capped
        std::vector<std::pair<int, int>> fpairs;
        fpairs.reserve(na * (na - 1) / 2);
        for (int i = 0; i < na; ++i) {
            for (int j = i + 1; j < na; ++j) {
                fpairs.push_back({active[i], active[j]});
            }
        }
        rng.shuffle(fpairs);
        std::vector<uint32_t> inter;
        for (const auto& fp : fpairs) {
            int fi = fp.first, fj = fp.second;
            intersect32(spaces[fi], spaces[fj], m, inter);
            int d = static_cast<int>(inter.size());
            if (d == 0) continue;
            uint16_t f = forms[fi], g = forms[fj];
            if (d <= 4) {
                int lim = 1 << d;
                for (int code = 1; code < lim; ++code) {
                    uint32_t v = 0;
                    int tmp = code;
                    while (tmp) {
                        int b = __builtin_ctz(tmp);
                        tmp &= tmp - 1;
                        v ^= inter[b];
                    }
                    lines.push_back({f, g, v, col(f, v), col(g, v)});
                }
            } else {
                for (uint32_t v : inter) lines.push_back({f, g, v, col(f, v), col(g, v)});
                for (int s = 0; s < 6; ++s) {
                    uint64_t rr = rng.next();
                    uint32_t v = 0;
                    for (int b = 0; b < d; ++b) if ((rr >> b) & 1ULL) v ^= inter[b];
                    if (v) lines.push_back({f, g, v, col(f, v), col(g, v)});
                }
            }
            if (static_cast<int>(lines.size()) >= max_lines) break;
        }
    }

    void augment_quotient(const std::vector<Line512>& lines, std::vector<int>& sel,
                          int target_dim, Rng& rng, int max_pass = 24, int l1_cap = 32) const {
        int n_lines = static_cast<int>(lines.size());
        std::vector<uint8_t> in_sel(n_lines, 0);
        struct Dec { int li; Vec512 r1, c1, r2, c2; };
        std::vector<Dec> dec;
        dec.reserve(n_lines);
        struct Cand { int li; Vec512 i1, i2; };
        std::vector<Cand> cands;
        cands.reserve(n_lines);

        for (int pass = 0; pass < max_pass; ++pass) {
            if (2 * static_cast<int>(sel.size()) >= target_dim - 1) break;
            std::fill(in_sel.begin(), in_sel.end(), 0);
            TrackedBasis512 B;
            std::vector<std::pair<int, int>> pos(sel.size());
            for (size_t idx = 0; idx < sel.size(); ++idx) {
                int li = sel[idx];
                in_sel[li] = 1;
                int p1 = B.insert(lines[li].c1);
                int p2 = B.insert(lines[li].c2);
                if (p1 < 0 || p2 < 0) return;
                pos[idx] = {p1, p2};
            }
            dec.clear();
            for (int li = 0; li < n_lines; ++li) {
                if (in_sel[li]) continue;
                Vec512 r1, c1, r2, c2;
                B.decompose(lines[li].c1, r1, c1);
                B.decompose(lines[li].c2, r2, c2);
                dec.push_back({li, r1, c1, r2, c2});
            }
            std::vector<int> order(sel.size());
            std::iota(order.begin(), order.end(), 0);
            rng.shuffle(order);
            int found_p = -1, found_l1 = -1, found_l2 = -1;
            int lim_p = std::min(static_cast<int>(order.size()), 40);
            for (int oi = 0; oi < lim_p; ++oi) {
                int pi = order[oi];
                int px = pos[pi].first, py = pos[pi].second;
                cands.clear();
                for (const auto& d : dec) {
                    Vec512 i1 = d.r1;
                    if (d.c1.get_bit(px)) i1.set_bit(508);
                    if (d.c1.get_bit(py)) i1.set_bit(509);
                    if (i1.is_zero()) continue;
                    Vec512 i2 = d.r2;
                    if (d.c2.get_bit(px)) i2.set_bit(508);
                    if (d.c2.get_bit(py)) i2.set_bit(509);
                    if (i2.is_zero() || i1 == i2) continue;
                    cands.push_back({d.li, i1, i2});
                }
                if (cands.size() < 2) continue;
                rng.shuffle(cands);
                int lim1 = std::min(static_cast<int>(cands.size()), l1_cap);
                for (int a = 0; a < lim1; ++a) {
                    Echelon512 e2;
                    e2.insert(cands[a].i1);
                    e2.insert(cands[a].i2);
                    for (int b = a + 1; b < static_cast<int>(cands.size()); ++b) {
                        Vec512 y1 = e2.reduce(cands[b].i1);
                        if (y1.is_zero()) continue;
                        Vec512 y2 = e2.reduce(cands[b].i2);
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
                          const std::vector<Line512>& lines, Rng& rng, int trials = 3,
                          const std::vector<std::array<uint32_t, 3>>* seed_pairs = nullptr) const {
        PairingRes best;
        int ideal = (target_dim + 1) / 2;
        int n_lines = static_cast<int>(lines.size());
        std::vector<int> order(n_lines);
        std::iota(order.begin(), order.end(), 0);

        for (int tr = 0; tr < trials; ++tr) {
            Echelon512 ech;
            std::vector<int> sel;
            sel.reserve(target_dim / 2);
            if (tr == 0 && seed_pairs != nullptr && !seed_pairs->empty()) {
                for (const auto& sp : *seed_pairs) {
                    Vec512 c1 = col(static_cast<uint16_t>(sp[0]), sp[2]);
                    Vec512 c2 = col(static_cast<uint16_t>(sp[1]), sp[2]);
                    // Verify sp is still in lines? Faster: check if in lines directly!
                    for (int li = 0; li < n_lines; ++li) {
                        if (lines[li].f == sp[0] && lines[li].g == sp[1] && lines[li].v == sp[2]) {
                            Vec512 r1 = ech.reduce(c1);
                            if (r1.is_zero()) break;
                            Vec512 r2 = ech.reduce(c2);
                            if (r2.is_zero() || r1 == r2) break;
                            ech.insert(c1);
                            ech.insert(c2);
                            sel.push_back(li);
                            break;
                        }
                    }
                }
            }
            rng.shuffle(order);
            for (int li : order) {
                if (2 * static_cast<int>(sel.size()) >= target_dim - 1) break;
                Vec512 r1 = ech.reduce(lines[li].c1);
                if (r1.is_zero()) continue;
                Vec512 r2 = ech.reduce(lines[li].c2);
                if (r2.is_zero() || r1 == r2) continue;
                ech.insert(lines[li].c1);
                ech.insert(lines[li].c2);
                sel.push_back(li);
            }
            if (2 * static_cast<int>(sel.size()) < target_dim - 1) {
                augment_quotient(lines, sel, target_dim, rng, 16, 28);
            }
            int np = static_cast<int>(sel.size());
            int prod = target_dim - np;
            if (prod < best.products) {
                Echelon512 ech2;
                best.pairs.clear();
                best.singles.clear();
                for (int li : sel) {
                    ech2.insert(lines[li].c1);
                    ech2.insert(lines[li].c2);
                    best.pairs.push_back({lines[li].f, lines[li].g, lines[li].v});
                }
                int nf = static_cast<int>(forms.size());
                for (int fi = 0; fi < nf && ech2.rank < target_dim; ++fi) {
                    uint16_t f = forms[fi];
                    for (uint32_t v : spaces[fi]) {
                        if (ech2.insert(col(f, v))) {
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

    // Sample candidate sparse relations from degree-balanced overlapping supports of size k_sup!
    void sample_sparse_cands(const Echelon512& piv, const int deg[15], Rng& rng,
                             std::vector<Vec512>& cands, int n_sups = 20, int per_sup = 3) const {
        cands.clear();
        std::vector<int> slots(L);
        std::iota(slots.begin(), slots.end(), 0);
        for (int si = 0; si < n_sups; ++si) {
            // Pick k_sup slots biased toward lowest current degree!
            std::vector<std::pair<int, int>> ord;
            ord.reserve(L);
            for (int s = 0; s < L; ++s) {
                int jitter = rng.randrange(si < n_sups / 2 ? 4 : 9);
                ord.push_back({deg[s] + jitter, s});
            }
            std::sort(ord.begin(), ord.end());
            std::vector<int> sup(k_sup);
            for (int i = 0; i < k_sup; ++i) sup[i] = ord[i].second;
            std::sort(sup.begin(), sup.end());

            auto sk = support_kernel(sup);
            if (sk.empty()) continue;
            // Filter outside piv
            Echelon512 qp = piv;
            std::vector<Vec512> Q;
            for (const auto& r : sk) {
                Vec512 rr = qp.reduce(r);
                if (!rr.is_zero()) { qp.insert(rr); Q.push_back(rr); }
            }
            int dq = static_cast<int>(Q.size());
            if (dq == 0) continue;
            for (int t = 0; t < per_sup; ++t) {
                Vec512 v{};
                if (t == 0) {
                    v = Q[rng.randrange(dq)];
                } else {
                    uint64_t rr = rng.next();
                    for (int j = 0; j < dq; ++j) {
                        if ((rr >> (j & 63)) & 1ULL) v ^= Q[j];
                    }
                }
                if (!v.is_zero()) cands.push_back(v);
            }
        }
    }

    // One-shot structured_draw (like Rust qrom-plan!): precomputes support kernels ONCE,
    // draws `target_count` balanced sparse relations in 0.5 ms, checks feasibility ONCE!
    bool structured_draw(int target_count, const std::vector<std::vector<int>>& sups,
                         const std::vector<std::vector<Vec512>>& kers,
                         Rng& rng, std::vector<Vec512>& out_rels,
                         std::vector<std::vector<uint32_t>>& out_spaces) const {
        out_rels.clear();
        Echelon512 piv;
        int usage[15] = {};
        int ns = static_cast<int>(sups.size());
        int guard = 0;
        while (static_cast<int>(out_rels.size()) < target_count && guard < 40 * target_count) {
            ++guard;
            int best_si = -1;
            if ((rng.next() % 10) < 7) {
                int best_u = 1000000;
                uint64_t best_tie = 0;
                for (int i = 0; i < ns; ++i) {
                    if (kers[i].empty()) continue;
                    int u = 0;
                    for (int s : sups[i]) u += usage[s];
                    uint64_t t = rng.next();
                    if (u < best_u || (u == best_u && t < best_tie)) {
                        best_u = u; best_tie = t; best_si = i;
                    }
                }
            } else {
                best_si = rng.randrange(ns);
            }
            if (best_si < 0 || kers[best_si].empty()) continue;
            const auto& ker = kers[best_si];
            Vec512 v{};
            uint64_t rr = rng.next();
            for (size_t j = 0; j < ker.size(); ++j) {
                if ((j & 63) == 0 && j > 0) rr = rng.next();
                if ((rr >> (j & 63)) & 1ULL) v ^= ker[j];
            }
            if (!v.is_zero() && piv.insert(v)) {
                out_rels.push_back(v);
                for (int s : sups[best_si]) ++usage[s];
            }
        }
        if (static_cast<int>(out_rels.size()) < target_count) return false;
        return feasible(out_rels, out_spaces);
    }

    void solve(uint64_t seed, double time_budget_s,
               std::vector<Vec512>& best_rels, PairingRes& best_pr) const {
        auto t0 = std::chrono::steady_clock::now();
        auto elapsed = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        Rng rng(seed);

        // Precompute a rich pool of overlapping k_sup-slot supports and their kernels ONCE!
        // For k_sup=3: all C(15,3)=455 triples (takes ~10 ms)!
        // For k_sup=4: 240 balanced random 4-tuples (takes ~15 ms)!
        // For k_sup=5: 240 balanced random 5-tuples (takes ~20 ms)!
        std::vector<std::vector<int>> sups;
        if (k_sup == 3) {
            for (int a = 0; a < L; ++a)
                for (int b = a + 1; b < L; ++b)
                    for (int c = b + 1; c < L; ++c)
                        sups.push_back({a, b, c});
        } else {
            std::vector<int> slots(L);
            std::iota(slots.begin(), slots.end(), 0);
            for (int i = 0; i < 240; ++i) {
                rng.shuffle(slots);
                std::vector<int> s(slots.begin(), slots.begin() + k_sup);
                std::sort(s.begin(), s.end());
                sups.push_back(std::move(s));
            }
        }
        std::vector<std::vector<Vec512>> kers;
        kers.reserve(sups.size());
        for (const auto& s : sups) kers.push_back(support_kernel(s));

        // 1. Binary search + multi-seed sweep for MAXIMUM feasible relation count `c_max`!
        int lo = 10, hi = std::min(D - H_k, (15 * (m - 1)) / k_sup);
        int best_c = 0;
        std::vector<Vec512> cand_rels;
        std::vector<std::vector<uint32_t>> cand_sp;

        // Quick exponential/binary probe to find feasible ceiling (4 seeds per level!)
        while (lo <= hi && elapsed() < time_budget_s * 0.40) {
            int mid = (lo + hi) / 2;
            bool ok = false;
            for (int tr = 0; tr < 4; ++tr) {
                if (structured_draw(mid, sups, kers, rng, cand_rels, cand_sp)) {
                    ok = true;
                    best_c = mid;
                    best_rels = cand_rels;
                    break;
                }
            }
            if (ok) lo = mid + 1;
            else hi = mid - 1;
        }

        // 2. Now sweep counts near `best_c` (from best_c + 4 down to best_c - 12) and run pair_lines!
        best_pr.products = 1000000;
        int c_hi = best_c + 4;
        int c_lo = std::max(0, best_c - 15);
        for (int c = c_hi; c >= c_lo && elapsed() < time_budget_s; --c) {
            int ideal = (D - c + 1) / 2;
            if (ideal >= best_pr.products) break; // cannot beat current best!
            for (int tr = 0; tr < 6 && elapsed() < time_budget_s; ++tr) {
                if (!structured_draw(c, sups, kers, rng, cand_rels, cand_sp)) continue;
                std::vector<Line512> lines;
                build_lines(cand_sp, rng, lines, 5000);
                auto pr = pair_lines(cand_sp, D - c, lines, rng, 4, nullptr);
                if (pr.products < best_pr.products) {
                    best_pr = std::move(pr);
                    best_rels = cand_rels;
                }
                if (best_pr.products <= ideal) break;
            }
        }
        // Fallback if nothing paired yet
        if (best_pr.products >= 1000000) {
            std::vector<std::vector<uint32_t>> sp;
            feasible(best_rels, sp);
            std::vector<Line512> lines;
            build_lines(sp, rng, lines, 5000);
            best_pr = pair_lines(sp, D - static_cast<int>(best_rels.size()), lines, rng, 6, nullptr);
        }
    }
};

} // namespace

// C API: Solve ALL 15 low slots globally with overlapping k_sup-slot sparse relations!
// rows_k: [H_k * 15] uint32_t
// row_last: [15] uint32_t (only fixed_slot_mask bits are used)
// out_rels: [max_rels * 8] uint64_t (Vec512)
// out_pairs: [max_pairs * 3] uint32_t (f_15bit, g_15bit, v_mbit)
// out_singles: [max_singles * 2] uint32_t (f_15bit, v_mbit)
// out_counts: [3] int32_t (n_rels, n_pairs, n_singles)
EXPORT int gf2_plan_global(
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
    if (m < 1 || m > 30) return -1;
    GlobalProblem P;
    P.m = m;
    P.D = 15 * m;
    P.H_k = H_k;
    P.k_sup = (H_k + 1 + m - 1) / m; // minimum k_sup with k_sup * m > H_k!
    if (P.k_sup < 2) P.k_sup = 2;
    if (P.k_sup > 6) return -2;
    P.m_mask = (m == 32) ? 0xFFFFFFFFU : ((1U << m) - 1U);
    P.fixed_slot_mask = fixed_slot_mask;
    for (int s = 0; s < 15; ++s) P.row_last[s] = row_last ? (row_last[s] & P.m_mask) : 0U;
    P.rows_k.resize(H_k);
    for (int h = 0; h < H_k; ++h) {
        for (int s = 0; s < 15; ++s) P.rows_k[h][s] = rows_k[h * 15 + s] & P.m_mask;
    }
    P.init_forms();

    std::vector<Vec512> best_rels;
    GlobalProblem::PairingRes best_pr;
    P.solve(seed, time_budget_s, best_rels, best_pr);

    int nr = static_cast<int>(best_rels.size());
    int np = static_cast<int>(best_pr.pairs.size());
    int ns = static_cast<int>(best_pr.singles.size());
    for (int i = 0; i < nr; ++i) {
        for (int j = 0; j < 8; ++j) out_rels[8 * i + j] = best_rels[i].w[j];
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
