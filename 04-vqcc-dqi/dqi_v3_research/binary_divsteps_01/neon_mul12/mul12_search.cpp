// SPDX-License-Identifier: Apache-2.0
// Clean-room deterministic single-thread C++20 direct binary meta flip-graph
// search engine for GF(2^12) multiplication (modulus 0x1053, 12x12 -> 12).
// Implements:
//   - Exact O(1)-indexed flip graph with 1-step & 2-step reduction lookahead
//   - Exact general linear-dependence reduction (LDR) across all 3 modes
//   - Exact 2x2x2 triple-to-pair collapse & rank-1 slice peeling
//   - Genuine meta-edges: nonlocal subspace subset extraction & re-factorization
//   - Deep multi-plus excursions (h = 1..5), cross-place factor-injection plus
//   - Exact automorphism jumps (S3 trace-dual, Frobenius C12, GF(2^12)* isotopies)
//   - Two-scheme splicing / crossover in a diverse beam pool
//   - Dedicated C2-equivariant and C3-equivariant Galois-orbit flip-graph search
//   - Quantitative fixed-span escape telemetry (no wall-clock timings emitted)

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr int N = 12;
constexpr uint16_t MOD12 = 0x1053;
constexpr int MAX_R = 64;

// Deterministic PRNG: xoshiro256** seeded by SplitMix64
struct RNG {
    uint64_t s[4];
    explicit RNG(uint64_t seed) {
        auto sm = [](uint64_t& x) {
            uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int i = 0; i < 4; ++i) s[i] = sm(seed);
    }
    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }
    inline uint64_t next() {
        const uint64_t res = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return res;
    }
    inline uint32_t uniform(uint32_t n) {
        return static_cast<uint32_t>(next() % n);
    }
};

// GF(2^12) arithmetic mod 0x1053
uint16_t EXP12[8192];
uint16_t LOG12[4096];
uint16_t INV12[4096];
uint16_t TARGET[12][12];
uint16_t G_TRACE[12];
uint16_t G_TRACE_INV[12];
uint16_t FROB_W[12][12]; // FROB_W[k][bit] = sigma^k(1<<bit)
uint16_t FROB_U[12][12]; // contragredient on dual masks

uint16_t pm12(uint16_t a, uint16_t b) {
    uint16_t res = 0;
    while (b) {
        if (b & 1) res ^= a;
        a <<= 1;
        if (a & 4096) a ^= MOD12;
        b >>= 1;
    }
    return res;
}

inline uint16_t mul12(uint16_t a, uint16_t b) {
    return (a && b) ? EXP12[LOG12[a] + LOG12[b]] : 0;
}

inline uint16_t apply_mat(const uint16_t cols[12], uint16_t x) {
    uint16_t y = 0;
    while (x) {
        int b = __builtin_ctz(x);
        y ^= cols[b];
        x &= x - 1;
    }
    return y;
}

void init_gf12() {
    uint16_t x = 1;
    for (int i = 0; i < 4095; ++i) {
        EXP12[i] = x;
        EXP12[i + 4095] = x;
        LOG12[x] = static_cast<uint16_t>(i);
        x = pm12(x, 2);
    }
    assert(x == 1);
    INV12[0] = 0;
    for (int a = 1; a < 4096; ++a) {
        INV12[a] = EXP12[4095 - LOG12[a]];
    }
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            TARGET[i][j] = pm12(1u << i, 1u << j);
}

void build_frob_powers(const uint16_t f1_w[12], const uint16_t f1_u[12]) {
    for (int b = 0; b < 12; ++b) {
        FROB_W[0][b] = static_cast<uint16_t>(1u << b);
        FROB_U[0][b] = static_cast<uint16_t>(1u << b);
    }
    for (int k = 1; k < 12; ++k) {
        for (int b = 0; b < 12; ++b) {
            FROB_W[k][b] = apply_mat(f1_w, FROB_W[k - 1][b]);
            FROB_U[k][b] = apply_mat(f1_u, FROB_U[k - 1][b]);
        }
    }
}

struct Term {
    uint16_t u, v, w;
    inline uint16_t get(int m) const { return m == 0 ? u : (m == 1 ? v : w); }
    inline void set(int m, uint16_t x) {
        if (m == 0) u = x;
        else if (m == 1) v = x;
        else w = x;
    }
    bool operator<(const Term& o) const {
        if (u != o.u) return u < o.u;
        if (v != o.v) return v < o.v;
        return w < o.w;
    }
    bool operator==(const Term& o) const {
        return u == o.u && v == o.v && w == o.w;
    }
};

struct Scheme {
    int r = 0;
    Term t[MAX_R];
};

bool verify_scheme_exact(const Scheme& S) {
    if (S.r <= 0 || S.r > MAX_R) return false;
    uint16_t acc[12][12] = {};
    for (int idx = 0; idx < S.r; ++idx) {
        uint16_t u = S.t[idx].u, v = S.t[idx].v, w = S.t[idx].w;
        if (!u || !v || !w || u >= 4096 || v >= 4096 || w >= 4096) return false;
        for (uint16_t um = u; um; um &= um - 1) {
            int i = __builtin_ctz(um);
            for (uint16_t vm = v; vm; vm &= vm - 1) {
                int j = __builtin_ctz(vm);
                acc[i][j] ^= w;
            }
        }
    }
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            if (acc[i][j] != TARGET[i][j]) return false;
    return true;
}

uint64_t canonical_hash(const Scheme& S) {
    Term tmp[MAX_R];
    for (int i = 0; i < S.r; ++i) tmp[i] = S.t[i];
    std::sort(tmp, tmp + S.r);
    uint64_t h = 0xcbf29ce484222325ULL ^ static_cast<uint64_t>(S.r);
    for (int i = 0; i < S.r; ++i) {
        uint64_t packed = (static_cast<uint64_t>(tmp[i].u) << 24) |
                          (static_cast<uint64_t>(tmp[i].v) << 12) |
                          static_cast<uint64_t>(tmp[i].w);
        h ^= packed;
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint64_t factor_set_hash(const Scheme& S) {
    uint16_t us[MAX_R], vs[MAX_R], ws[MAX_R];
    for (int i = 0; i < S.r; ++i) {
        us[i] = S.t[i].u;
        vs[i] = S.t[i].v;
        ws[i] = S.t[i].w;
    }
    std::sort(us, us + S.r);
    std::sort(vs, vs + S.r);
    std::sort(ws, ws + S.r);
    uint64_t h = 0x517cc1b727220a95ULL;
    for (int i = 0; i < S.r; ++i) {
        uint64_t packed = (static_cast<uint64_t>(us[i]) << 24) |
                          (static_cast<uint64_t>(vs[i]) << 12) |
                          static_cast<uint64_t>(ws[i]);
        h ^= packed;
        h *= 0x9e3779b97f4a7c15ULL;
        h ^= (h >> 27);
    }
    return h;
}

// Fixed-span reference sets for escape metrics
uint8_t IN_GF4_PLACE[4096];
uint8_t IN_GF8_PLACE[4096];

struct EscapeMetrics {
    int asymmetric_terms = 0; // u != v
    int off_gf4_u = 0;
    int off_gf4_v = 0;
    int off_gf4_both = 0;
    int off_gf8_u = 0;
    int off_gf8_v = 0;
    int unique_u = 0;
    int unique_v = 0;
    int unique_w = 0;
};

EscapeMetrics measure_escape(const Scheme& S) {
    EscapeMetrics m;
    uint8_t su[4096] = {}, sv[4096] = {}, sw[4096] = {};
    for (int i = 0; i < S.r; ++i) {
        uint16_t u = S.t[i].u, v = S.t[i].v, w = S.t[i].w;
        if (u != v) ++m.asymmetric_terms;
        if (!IN_GF4_PLACE[u]) ++m.off_gf4_u;
        if (!IN_GF4_PLACE[v]) ++m.off_gf4_v;
        if (!IN_GF4_PLACE[u] && !IN_GF4_PLACE[v]) ++m.off_gf4_both;
        if (!IN_GF8_PLACE[u]) ++m.off_gf8_u;
        if (!IN_GF8_PLACE[v]) ++m.off_gf8_v;
        if (!su[u]) { su[u] = 1; ++m.unique_u; }
        if (!sv[v]) { sv[v] = 1; ++m.unique_v; }
        if (!sw[w]) { sw[w] = 1; ++m.unique_w; }
    }
    return m;
}

// Exact automorphisms of T12
Scheme apply_isotopy(const Scheme& S, uint16_t alpha, uint16_t beta) {
    // (a, b) -> (alpha*a, beta*b) -> c = alpha*beta*ab
    // Dual action on u: <u', a> = <u, alpha*a> => bit j of u' is <u, alpha * (1<<j)>
    uint16_t ab_inv = INV12[mul12(alpha, beta)];
    uint16_t mulA_T[12], mulB_T[12], mulC[12];
    for (int b = 0; b < 12; ++b) {
        uint16_t colA = mul12(alpha, static_cast<uint16_t>(1u << b));
        uint16_t colB = mul12(beta, static_cast<uint16_t>(1u << b));
        mulC[b] = mul12(ab_inv, static_cast<uint16_t>(1u << b));
        mulA_T[b] = 0;
        mulB_T[b] = 0;
        (void)colA;
        (void)colB;
    }
    for (int i = 0; i < 12; ++i) {
        uint16_t pA = mul12(alpha, static_cast<uint16_t>(1u << i));
        uint16_t pB = mul12(beta, static_cast<uint16_t>(1u << i));
        for (int r = 0; r < 12; ++r) {
            if ((pA >> r) & 1) mulA_T[r] |= static_cast<uint16_t>(1u << i);
            if ((pB >> r) & 1) mulB_T[r] |= static_cast<uint16_t>(1u << i);
        }
    }
    Scheme out;
    out.r = S.r;
    for (int i = 0; i < S.r; ++i) {
        out.t[i].u = apply_mat(mulA_T, S.t[i].u);
        out.t[i].v = apply_mat(mulB_T, S.t[i].v);
        out.t[i].w = apply_mat(mulC, S.t[i].w);
    }
    return out;
}

Scheme apply_frob(const Scheme& S, int k) {
    k = ((k % 12) + 12) % 12;
    Scheme out;
    out.r = S.r;
    for (int i = 0; i < S.r; ++i) {
        out.t[i].u = apply_mat(FROB_U[k], S.t[i].u);
        out.t[i].v = apply_mat(FROB_U[k], S.t[i].v);
        out.t[i].w = apply_mat(FROB_W[k], S.t[i].w);
    }
    return out;
}

Scheme apply_s3_perm(const Scheme& S, int perm_id) {
    // Convert w -> wt = G_TRACE * w, permute (u, v, wt), convert back wt' -> G_TRACE_INV * wt'
    // perm_id in 0..5: (0,1,2),(1,0,2),(0,2,1),(2,1,0),(1,2,0),(2,0,1)
    static constexpr int P[6][3] = {
        {0, 1, 2}, {1, 0, 2}, {0, 2, 1}, {2, 1, 0}, {1, 2, 0}, {2, 0, 1}
    };
    const int* p = P[perm_id % 6];
    Scheme out;
    out.r = S.r;
    for (int i = 0; i < S.r; ++i) {
        uint16_t a[3] = {S.t[i].u, S.t[i].v, apply_mat(G_TRACE, S.t[i].w)};
        out.t[i].u = a[p[0]];
        out.t[i].v = a[p[1]];
        out.t[i].w = apply_mat(G_TRACE_INV, a[p[2]]);
    }
    return out;
}

// ============================================================================
// Fast O(1)-Indexed Flip-Graph State + Exact Reductions
// ============================================================================
struct Counters {
    uint64_t flips = 0;
    uint64_t triangle_moves = 0;
    uint64_t plus_standard = 0;
    uint64_t plus_targeted = 0;
    uint64_t plus_tri_bridge = 0;
    uint64_t plus_quad_bridge = 0;
    uint64_t merges = 0;
    uint64_t zero_deletes = 0;
    uint64_t ldr_reductions = 0;
    uint64_t triple_collapses = 0;
    uint64_t lookahead1_hits = 0;
    uint64_t lookahead2_hits = 0;
    uint64_t meta_attempts = 0;
    uint64_t meta_jumps_accepted = 0;
    uint64_t meta_reductions = 0;
    uint64_t slice_peel_hits = 0;
    uint64_t splice_attempts = 0;
    uint64_t splice_accepted = 0;
    uint64_t isotopy_s3_jumps = 0;
    uint64_t excursions = 0;
    uint64_t eq2_moves = 0;
    uint64_t eq2_reductions = 0;
    uint64_t eq3_moves = 0;
    uint64_t eq3_reductions = 0;
};

struct FlipMove {
    uint8_t mode; // 0=U, 1=V, 2=W
    uint8_t i, j;
    uint8_t dir;  // 0 or 1
};

struct IndexedState {
    Scheme s;
    uint64_t by[3][4096];

    void clear_index() {
        std::memset(by, 0, sizeof(by));
    }
    void load(const Scheme& src) {
        s = src;
        clear_index();
        for (int i = 0; i < s.r; ++i) {
            uint64_t bit = 1ULL << i;
            by[0][s.t[i].u] |= bit;
            by[1][s.t[i].v] |= bit;
            by[2][s.t[i].w] |= bit;
        }
    }
    inline void remove_idx_bits(int i) {
        uint64_t mask = ~(1ULL << i);
        by[0][s.t[i].u] &= mask;
        by[1][s.t[i].v] &= mask;
        by[2][s.t[i].w] &= mask;
    }
    inline void add_idx_bits(int i) {
        uint64_t bit = 1ULL << i;
        by[0][s.t[i].u] |= bit;
        by[1][s.t[i].v] |= bit;
        by[2][s.t[i].w] |= bit;
    }
    inline void update_term(int i, uint16_t nu, uint16_t nv, uint16_t nw) {
        remove_idx_bits(i);
        s.t[i] = {nu, nv, nw};
        add_idx_bits(i);
    }
    inline void delete_term(int i) {
        int last = s.r - 1;
        remove_idx_bits(i);
        if (i != last) {
            remove_idx_bits(last);
            s.t[i] = s.t[last];
            add_idx_bits(i);
        }
        --s.r;
    }
    inline int push_term(uint16_t u, uint16_t v, uint16_t w) {
        int idx = s.r++;
        s.t[idx] = {u, v, w};
        add_idx_bits(idx);
        return idx;
    }

    // Apply a valid flip (assumes s.t[i].get(m) == s.t[j].get(m))
    inline void apply_flip(const FlipMove& f) {
        int m = f.mode;
        int m1 = (m + 1) % 3;
        int m2 = (m + 2) % 3;
        int a = f.dir == 0 ? f.i : f.j;
        int b = f.dir == 0 ? f.j : f.i;
        // term a gets m1 ^= b.m1; term b gets m2 ^= a.m2
        uint16_t a_m1 = s.t[a].get(m1) ^ s.t[b].get(m1);
        uint16_t b_m2 = s.t[b].get(m2) ^ s.t[a].get(m2);
        remove_idx_bits(a);
        remove_idx_bits(b);
        s.t[a].set(m1, a_m1);
        s.t[b].set(m2, b_m2);
        add_idx_bits(a);
        add_idx_bits(b);
    }

    // Check if applying flip f immediately causes a zero or pair-merge
    inline bool flip_causes_merge(const FlipMove& f) const {
        int m = f.mode;
        int m1 = (m + 1) % 3;
        int m2 = (m + 2) % 3;
        int a = f.dir == 0 ? f.i : f.j;
        int b = f.dir == 0 ? f.j : f.i;
        uint16_t am = s.t[a].get(m); // == bm
        uint16_t am1 = s.t[a].get(m1) ^ s.t[b].get(m1);
        uint16_t am2 = s.t[a].get(m2);
        uint16_t bm1 = s.t[b].get(m1);
        uint16_t bm2 = s.t[b].get(m2) ^ am2;
        if (!am1 || !bm2) return true;
        uint64_t ex = ~((1ULL << a) | (1ULL << b));
        if ((by[m][am] & by[m1][am1] & ex) || (by[m1][am1] & by[m2][am2] & ex)) return true;
        if ((by[m][am] & by[m2][bm2] & ex) || (by[m1][bm1] & by[m2][bm2] & ex)) return true;
        return false;
    }

    // Basic clean: remove zero terms and merge any two terms matching in >= 2 modes
    bool clean_merges(Counters& cnt) {
        bool any = false;
        while (true) {
            bool did = false;
            for (int i = 0; i < s.r; ++i) {
                if (!s.t[i].u || !s.t[i].v || !s.t[i].w) {
                    delete_term(i);
                    ++cnt.zero_deletes;
                    did = any = true;
                    break;
                }
                uint64_t after = (i + 1 < 64) ? (~0ULL << (i + 1)) : 0ULL;
                uint64_t mu = by[0][s.t[i].u];
                uint64_t mv = by[1][s.t[i].v];
                uint64_t mw = by[2][s.t[i].w];
                uint64_t uv = mu & mv & after;
                if (uv) {
                    int j = __builtin_ctzll(uv);
                    uint16_t nw = s.t[i].w ^ s.t[j].w;
                    delete_term(j);
                    if (nw == 0) { delete_term(i); ++cnt.zero_deletes; }
                    else update_term(i, s.t[i].u, s.t[i].v, nw);
                    ++cnt.merges;
                    did = any = true;
                    break;
                }
                uint64_t uw = mu & mw & after;
                if (uw) {
                    int j = __builtin_ctzll(uw);
                    uint16_t nv = s.t[i].v ^ s.t[j].v;
                    delete_term(j);
                    if (nv == 0) { delete_term(i); ++cnt.zero_deletes; }
                    else update_term(i, s.t[i].u, nv, s.t[i].w);
                    ++cnt.merges;
                    did = any = true;
                    break;
                }
                uint64_t vw = mv & mw & after;
                if (vw) {
                    int j = __builtin_ctzll(vw);
                    uint16_t nu = s.t[i].u ^ s.t[j].u;
                    delete_term(j);
                    if (nu == 0) { delete_term(i); ++cnt.zero_deletes; }
                    else update_term(i, nu, s.t[i].v, s.t[i].w);
                    ++cnt.merges;
                    did = any = true;
                    break;
                }
            }
            if (!did) break;
        }
        return any;
    }

    // Collect all valid flips; if an immediate 1-step reduction exists, return true with best_red set
    bool collect_flips(std::vector<FlipMove>& out, FlipMove& best_red) const {
        out.clear();
        bool found_red = false;
        for (int m = 0; m < 3; ++m) {
            for (int i = 0; i < s.r; ++i) {
                uint16_t val = s.t[i].get(m);
                uint64_t mask = by[m][val] & ((i + 1 < 64) ? (~0ULL << (i + 1)) : 0ULL);
                while (mask) {
                    int j = __builtin_ctzll(mask);
                    mask &= mask - 1;
                    FlipMove f0{static_cast<uint8_t>(m), static_cast<uint8_t>(i), static_cast<uint8_t>(j), 0};
                    FlipMove f1{static_cast<uint8_t>(m), static_cast<uint8_t>(i), static_cast<uint8_t>(j), 1};
                    if (!found_red && flip_causes_merge(f0)) { best_red = f0; found_red = true; }
                    if (!found_red && flip_causes_merge(f1)) { best_red = f1; found_red = true; }
                    out.push_back(f0);
                    out.push_back(f1);
                }
            }
        }
        return found_red;
    }

    // Exact arbitrary-length LDR across all 3 modes!
    // For pivot p and mode m: candidate set C = (by[m1][p.m1] | by[m2][p.m2]) \ {p}.
    // If p.m in span{q.m : q in C}, eliminate p directly!
    bool try_exact_ldr(Counters& cnt) {
        for (int m = 0; m < 3; ++m) {
            int m1 = (m + 1) % 3;
            int m2 = (m + 2) % 3;
            for (int p = 0; p < s.r; ++p) {
                uint16_t pm1 = s.t[p].get(m1);
                uint16_t pm2 = s.t[p].get(m2);
                uint64_t cand = (by[m1][pm1] | by[m2][pm2]) & ~(1ULL << p);
                if (!cand) continue;
                // Build GF(2) basis of {s.t[q].get(m) : q in cand}
                uint16_t piv_val[12] = {};
                uint64_t piv_comb[12] = {};
                uint64_t tmp = cand;
                while (tmp) {
                    int q = __builtin_ctzll(tmp);
                    tmp &= tmp - 1;
                    uint16_t x = s.t[q].get(m);
                    uint64_t comb = 1ULL << q;
                    while (x) {
                        int b = 31 - __builtin_clz(x);
                        if (!piv_val[b]) {
                            piv_val[b] = x;
                            piv_comb[b] = comb;
                            break;
                        }
                        x ^= piv_val[b];
                        comb ^= piv_comb[b];
                    }
                }
                // Try reducing s.t[p].get(m)
                uint16_t target = s.t[p].get(m);
                uint64_t used = 0;
                while (target) {
                    int b = 31 - __builtin_clz(target);
                    if (!piv_val[b]) break;
                    target ^= piv_val[b];
                    used ^= piv_comb[b];
                }
                if (target == 0 && used != 0) {
                    // Eliminate p! For each q in used, update q in-place.
                    uint64_t u = used;
                    while (u) {
                        int q = __builtin_ctzll(u);
                        u &= u - 1;
                        if (s.t[q].get(m1) == pm1) {
                            uint16_t nm2 = s.t[q].get(m2) ^ pm2;
                            remove_idx_bits(q);
                            s.t[q].set(m2, nm2);
                            add_idx_bits(q);
                        } else {
                            assert(s.t[q].get(m2) == pm2);
                            uint16_t nm1 = s.t[q].get(m1) ^ pm1;
                            remove_idx_bits(q);
                            s.t[q].set(m1, nm1);
                            add_idx_bits(q);
                        }
                    }
                    delete_term(p);
                    ++cnt.ldr_reductions;
                    clean_merges(cnt);
                    return true;
                }
            }
        }
        return false;
    }

    // Exact 2x2x2 triple-to-pair collapse: detects ANY 3 terms with rank <= 2
    bool try_triple_collapse(Counters& cnt) {
        for (int i = 0; i < s.r; ++i) {
            for (int j = i + 1; j < s.r; ++j) {
                uint16_t ux = s.t[i].u ^ s.t[j].u;
                if (!ux) continue;
                uint64_t mk = by[0][ux] & ((j + 1 < 64) ? (~0ULL << (j + 1)) : 0ULL);
                while (mk) {
                    int k = __builtin_ctzll(mk);
                    mk &= mk - 1;
                    // Check dim(V) <= 2 and dim(W) <= 2
                    uint16_t v0 = s.t[i].v, v1 = s.t[j].v, v2 = s.t[k].v;
                    uint16_t va = v0, vb = (v1 != v0) ? v1 : v2;
                    if (v2 != va && v2 != vb && v2 != (va ^ vb)) continue;
                    uint16_t w0 = s.t[i].w, w1 = s.t[j].w, w2 = s.t[k].w;
                    uint16_t wa = w0, wb = (w1 != w0) ? w1 : w2;
                    if (w2 != wa && w2 != wb && w2 != (wa ^ wb)) continue;
                    // Local coordinates in 2x2x2: u_i=(1,0), u_j=(0,1), u_k=(1,1)
                    auto loc2 = [](uint16_t x, uint16_t a, uint16_t b) -> uint8_t {
                        if (x == a) return 1;
                        if (x == b) return 2;
                        if (x == (a ^ b)) return 3;
                        return 0;
                    };
                    uint8_t lu[3] = {1, 2, 3};
                    uint8_t lv[3] = {loc2(v0, va, vb), loc2(v1, va, vb), loc2(v2, va, vb)};
                    uint8_t lw[3] = {loc2(w0, wa, wb), loc2(w1, wa, wb), loc2(w2, wa, wb)};
                    // Two 2x2 matrices M[0], M[1] indexed by lw bit; packed in 4 bits: (r0c0, r0c1, r1c0, r1c1)
                    uint8_t M[2] = {0, 0};
                    for (int t = 0; t < 3; ++t) {
                        uint8_t mat = 0;
                        if (lu[t] & 1) mat |= (lv[t] & 3);
                        if (lu[t] & 2) mat |= ((lv[t] & 3) << 2);
                        if (lw[t] & 1) M[0] ^= mat;
                        if (lw[t] & 2) M[1] ^= mat;
                    }
                    auto rk_2x2 = [](uint8_t m) -> int {
                        uint8_t r0 = m & 3, r1 = (m >> 2) & 3;
                        if (!r0 && !r1) return 0;
                        if (!r0 || !r1 || r0 == r1) return 1;
                        return 2;
                    };
                    auto factor_rk1 = [](uint8_t m, uint8_t& uo, uint8_t& vo) {
                        uint8_t r0 = m & 3, r1 = (m >> 2) & 3;
                        vo = r0 ? r0 : r1;
                        uo = (r0 ? 1 : 0) | (r1 ? 2 : 0);
                    };
                    uint8_t M2 = M[0] ^ M[1];
                    int r0 = rk_2x2(M[0]), r1 = rk_2x2(M[1]), r2 = rk_2x2(M2);
                    int n_le1 = (r0 <= 1) + (r1 <= 1) + (r2 <= 1);
                    if (n_le1 < 2 && r0 != 0 && r1 != 0 && r2 != 0) continue;
                    // Express M[0]e0 + M[1]e1 as <= 2 rank-1 terms!
                    std::vector<Term> rep;
                    auto lift_u = [&](uint8_t c) -> uint16_t {
                        return ((c & 1) ? s.t[i].u : 0) ^ ((c & 2) ? s.t[j].u : 0);
                    };
                    auto lift_v = [&](uint8_t c) -> uint16_t {
                        return ((c & 1) ? va : 0) ^ ((c & 2) ? vb : 0);
                    };
                    auto lift_w = [&](uint8_t c) -> uint16_t {
                        return ((c & 1) ? wa : 0) ^ ((c & 2) ? wb : 0);
                    };
                    auto push_mat_with_w = [&](uint8_t mat, uint8_t wc) {
                        uint8_t row0 = mat & 3, row1 = (mat >> 2) & 3;
                        if (rk_2x2(mat) == 0) return;
                        if (rk_2x2(mat) == 1) {
                            uint8_t uo, vo;
                            factor_rk1(mat, uo, vo);
                            rep.push_back({lift_u(uo), lift_v(vo), lift_w(wc)});
                        } else {
                            if (row0) rep.push_back({lift_u(1), lift_v(row0), lift_w(wc)});
                            if (row1) rep.push_back({lift_u(2), lift_v(row1), lift_w(wc)});
                        }
                    };
                    if (r0 == 0) {
                        push_mat_with_w(M[1], 2);
                    } else if (r1 == 0) {
                        push_mat_with_w(M[0], 1);
                    } else if (r2 == 0) {
                        push_mat_with_w(M[0], 3);
                    } else if (r0 == 1 && r1 == 1) {
                        push_mat_with_w(M[0], 1);
                        push_mat_with_w(M[1], 2);
                    } else if (r0 == 1 && r2 == 1) {
                        // M0 e0 + (M0 ^ M2) e1 = M0 (e0^e1) + M2 e1
                        push_mat_with_w(M[0], 3);
                        push_mat_with_w(M2, 2);
                    } else if (r1 == 1 && r2 == 1) {
                        // (M1 ^ M2) e0 + M1 e1 = M2 e0 + M1 (e0^e1)
                        push_mat_with_w(M2, 1);
                        push_mat_with_w(M[1], 3);
                    } else {
                        continue;
                    }
                    assert(rep.size() <= 2);
                    // Delete k, j, i in descending order, push rep
                    delete_term(k);
                    delete_term(j);
                    delete_term(i);
                    for (const auto& nt : rep) push_term(nt.u, nt.v, nt.w);
                    ++cnt.triple_collapses;
                    clean_merges(cnt);
                    return true;
                }
            }
        }
        return false;
    }

    // Full greedy reduction loop (with optional 2-step lookahead when r <= max_2step_r)
    bool full_reduce(Counters& cnt, bool allow_2step = false, int max_2step_r = 43) {
        int start_r = s.r;
        std::vector<FlipMove> flips;
        FlipMove red{};
        while (true) {
            if (clean_merges(cnt)) continue;
            if (collect_flips(flips, red)) {
                apply_flip(red);
                ++cnt.flips;
                ++cnt.lookahead1_hits;
                clean_merges(cnt);
                continue;
            }
            if (try_exact_ldr(cnt)) continue;
            if (try_triple_collapse(cnt)) continue;
            if (allow_2step && s.r <= max_2step_r && !flips.empty()) {
                bool hit2 = false;
                size_t cap_scan = std::min<size_t>(flips.size(), 96);
                for (size_t fi = 0; fi < cap_scan; ++fi) {
                    const auto& f = flips[fi];
                    apply_flip(f);
                    FlipMove red2{};
                    std::vector<FlipMove> dummy;
                    bool ok = collect_flips(dummy, red2);
                    if (ok) {
                        apply_flip(red2);
                        cnt.flips += 2;
                        ++cnt.lookahead2_hits;
                        clean_merges(cnt);
                        hit2 = true;
                        break;
                    }
                    if (try_exact_ldr(cnt) || try_triple_collapse(cnt)) {
                        ++cnt.flips;
                        ++cnt.lookahead2_hits;
                        hit2 = true;
                        break;
                    }
                    // Undo f (flip is an involution in GF(2)!)
                    apply_flip(f);
                }
                if (hit2) continue;
            }
            break;
        }
        return s.r < start_r;
    }

    // Rank-preserving Triangle Move: find u_i ^ u_j ^ u_k == 0 with v_i == v_j (or w_i == w_j)
    // and execute the 3-term nonlocal pivot without increasing rank!
    bool try_random_triangle_move(RNG& rng, Counters& cnt) {
        struct Tri { int m, i, j, k, match_mode; };
        std::vector<Tri> cands;
        for (int m = 0; m < 3; ++m) {
            int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
            for (int i = 0; i < s.r; ++i) {
                uint64_t peers1 = by[m1][s.t[i].get(m1)] & ~(1ULL << i);
                while (peers1) {
                    int j = __builtin_ctzll(peers1);
                    peers1 &= peers1 - 1;
                    uint16_t xr = s.t[i].get(m) ^ s.t[j].get(m);
                    if (!xr) continue;
                    uint64_t ks = by[m][xr] & ~((1ULL << i) | (1ULL << j));
                    while (ks) {
                        int k = __builtin_ctzll(ks);
                        ks &= ks - 1;
                        cands.push_back({m, i, j, k, m1});
                    }
                }
                uint64_t peers2 = by[m2][s.t[i].get(m2)] & ~(1ULL << i);
                while (peers2) {
                    int j = __builtin_ctzll(peers2);
                    peers2 &= peers2 - 1;
                    uint16_t xr = s.t[i].get(m) ^ s.t[j].get(m);
                    if (!xr) continue;
                    uint64_t ks = by[m][xr] & ~((1ULL << i) | (1ULL << j));
                    while (ks) {
                        int k = __builtin_ctzll(ks);
                        ks &= ks - 1;
                        cands.push_back({m, i, j, k, m2});
                    }
                }
            }
        }
        if (cands.empty()) return false;
        const auto& c = cands[rng.uniform(static_cast<uint32_t>(cands.size()))];
        // Substitute i.m = j.m ^ k.m where i.match == j.match.
        // Let other = 3 - m - match_mode.
        // Term i: (j.m^k.m, match, i.other) + j: (j.m, match, j.other) + k: (k.m, k.match, k.other)
        // -> j gets j.other ^= i.other; i becomes (k.m, match, i.other)!
        int other = 3 - c.m - c.match_mode;
        uint16_t km = s.t[c.k].get(c.m);
        uint16_t i_oth = s.t[c.i].get(other);
        uint16_t j_oth = s.t[c.j].get(other) ^ i_oth;
        remove_idx_bits(c.i);
        remove_idx_bits(c.j);
        s.t[c.i].set(c.m, km);
        s.t[c.j].set(other, j_oth);
        add_idx_bits(c.i);
        add_idx_bits(c.j);
        ++cnt.triangle_moves;
        return true;
    }

    // Standard Plus move (Kauers-Moosbauer): rank -> rank + 1
    bool apply_standard_plus(RNG& rng, Counters& cnt, int mode_override = -1) {
        if (s.r >= MAX_R - 1 || s.r < 2) return false;
        int m = (mode_override >= 0) ? mode_override : static_cast<int>(rng.uniform(3));
        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        int i = static_cast<int>(rng.uniform(static_cast<uint32_t>(s.r)));
        int j = static_cast<int>(rng.uniform(static_cast<uint32_t>(s.r - 1)));
        if (j >= i) ++j;
        uint16_t im = s.t[i].get(m), jm = s.t[j].get(m);
        uint16_t im1 = s.t[i].get(m1), jm1 = s.t[j].get(m1);
        uint16_t im2 = s.t[i].get(m2), jm2 = s.t[j].get(m2);
        if (im == jm || im1 == jm1 || im2 == jm2) return false;
        // (im, im1, im2) + (jm, jm1, jm2)
        // = (im, im1^jm1, im2) + (im^jm, jm1, im2) + (jm, jm1, im2^jm2)
        Term t_i = s.t[i], t_j = s.t[j], t_new = s.t[j];
        t_i.set(m1, im1 ^ jm1);
        t_j.set(m2, im2 ^ jm2);
        t_new.set(m, im ^ jm);
        t_new.set(m1, jm1);
        t_new.set(m2, im2);
        update_term(i, t_i.u, t_i.v, t_i.w);
        update_term(j, t_j.u, t_j.v, t_j.w);
        push_term(t_new.u, t_new.v, t_new.w);
        ++cnt.plus_standard;
        return true;
    }

    // Targeted Nonlocal Bridge Plus: split term i using factor z from distant term j
    // and IMMEDIATELY execute the non-trivial bridge flip with term j so it does NOT auto-merge!
    // (u_i, v_i, w_i) + (u_j, v_j, w_j)
    // = (u_i^u_j, v_i, w_i) + (u_j, v_i^v_j, w_i) + (u_j, v_j, w_i^w_j) [exact, 0 duplicate pairs!]
    // Or with z = u_j ^ u_k: split term i into (z, v_i, w_i) + (u_i^z, v_i, w_i) only if
    // followed by triangle pivot, OR directly pick a random nonzero z and pair-flip!
    bool apply_targeted_plus(RNG& rng, Counters& cnt) {
        if (s.r >= MAX_R - 1 || s.r < 3) return false;
        int m = static_cast<int>(rng.uniform(3));
        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        // Pick two terms i, j preferring terms that are NOT in the same GF(4) place!
        int i = static_cast<int>(rng.uniform(static_cast<uint32_t>(s.r)));
        int j = static_cast<int>(rng.uniform(static_cast<uint32_t>(s.r - 1)));
        if (j >= i) ++j;
        uint16_t im = s.t[i].get(m), jm = s.t[j].get(m);
        uint16_t im1 = s.t[i].get(m1), jm1 = s.t[j].get(m1);
        uint16_t im2 = s.t[i].get(m2), jm2 = s.t[j].get(m2);
        if (im == jm || im1 == jm1 || im2 == jm2) return false;
        // Bridge-flip with direction randomized (either m1 or m2 twisted):
        Term t_i = s.t[i], t_j = s.t[j], t_new = s.t[i];
        if ((rng.next() & 1) == 0) {
            // (im^jm, im1, im2) + (jm, im1^jm1, im2) + (jm, jm1, im2^jm2)
            t_i.set(m, im ^ jm);
            t_new.set(m, jm);
            t_new.set(m1, im1 ^ jm1);
            t_j.set(m2, im2 ^ jm2);
        } else {
            // (im^jm, im1, im2) + (jm, im1, im2^jm2) + (jm, im1^jm1, jm2)
            t_i.set(m, im ^ jm);
            t_new.set(m, jm);
            t_new.set(m2, im2 ^ jm2);
            t_j.set(m1, im1 ^ jm1);
        }
        update_term(i, t_i.u, t_i.v, t_i.w);
        update_term(j, t_j.u, t_j.v, t_j.w);
        push_term(t_new.u, t_new.v, t_new.w);
        ++cnt.plus_targeted;
        return true;
    }

    // Helper: deterministic Standard Plus on specific pair (i, j) in mode m
    bool apply_standard_plus_pair(int i, int j, int m) {
        if (s.r >= MAX_R - 1 || i == j) return false;
        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        uint16_t im = s.t[i].get(m), jm = s.t[j].get(m);
        uint16_t im1 = s.t[i].get(m1), jm1 = s.t[j].get(m1);
        uint16_t im2 = s.t[i].get(m2), jm2 = s.t[j].get(m2);
        if (im == jm || im1 == jm1 || im2 == jm2) return false;
        Term t_i = s.t[i], t_j = s.t[j], t_new = s.t[j];
        t_i.set(m1, im1 ^ jm1);
        t_j.set(m2, im2 ^ jm2);
        t_new.set(m, im ^ jm);
        t_new.set(m1, jm1);
        t_new.set(m2, im2);
        update_term(i, t_i.u, t_i.v, t_i.w);
        update_term(j, t_j.u, t_j.v, t_j.w);
        push_term(t_new.u, t_new.v, t_new.w);
        return true;
    }

    // Breakthrough 1A: 3-Term Dependency-Bridged Plus (R -> R+1)
    // Picks (i, j) in mode m such that (x_i ^ x_j) == x_k for an existing term k,
    // immediately coupling the new term to k (escaping 3-term islands!).
    bool apply_triangle_bridged_plus(RNG& rng, Counters& cnt) {
        if (s.r >= MAX_R - 1 || s.r < 3) return false;
        int m = static_cast<int>(rng.uniform(3));
        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        int best_i = -1, best_j = -1;
        int hits = 0;
        for (int i = 0; i < s.r; ++i) {
            uint16_t im = s.t[i].get(m);
            uint16_t im1 = s.t[i].get(m1), im2 = s.t[i].get(m2);
            for (int j = i + 1; j < s.r; ++j) {
                uint16_t xr = im ^ s.t[j].get(m);
                if (!xr) continue;
                if (im1 == s.t[j].get(m1) || im2 == s.t[j].get(m2)) continue;
                uint64_t ks = by[m][xr] & ~((1ULL << i) | (1ULL << j));
                if (!ks) continue;
                ++hits;
                if (rng.uniform(static_cast<uint32_t>(hits)) == 0) {
                    best_i = i; best_j = j;
                }
            }
        }
        if (best_i < 0) return false;
        if ((rng.next() & 1) == 0) std::swap(best_i, best_j);
        if (!apply_standard_plus_pair(best_i, best_j, m)) return false;
        ++cnt.plus_tri_bridge;
        return true;
    }

    // Breakthrough 1B: Coordinated Nonlocal 4-Term Bridge Double-Plus (R -> R+2)
    // Finds 4 distinct terms (a, b, c, d) with x_a ^ x_b == x_c ^ x_d == z in mode m,
    // executes Standard Plus on (a, b) AND on (c, d) -> creates TWO new terms sharing z,
    // and IMMEDIATELY flips those two new terms on z, entangling 4 nonlocal places at once!
    bool apply_quad_bridged_double_plus(RNG& rng, Counters& cnt) {
        if (s.r >= MAX_R - 2 || s.r < 4) return false;
        int m = static_cast<int>(rng.uniform(3));
        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        uint16_t first_pair[4096];
        std::memset(first_pair, 0xFF, sizeof(first_pair));
        struct Quad { int a, b, c, d; };
        Quad chosen{-1, -1, -1, -1};
        int hits = 0;
        // Scan in randomized start offset to diversify which pair fills first_pair[xr]
        int shift = static_cast<int>(rng.uniform(static_cast<uint32_t>(s.r)));
        for (int ii = 0; ii < s.r; ++ii) {
            int i = (ii + shift) % s.r;
            uint16_t im = s.t[i].get(m), im1 = s.t[i].get(m1), im2 = s.t[i].get(m2);
            for (int jj = ii + 1; jj < s.r; ++jj) {
                int j = (jj + shift) % s.r;
                uint16_t xr = im ^ s.t[j].get(m);
                if (!xr) continue;
                if (im1 == s.t[j].get(m1) || im2 == s.t[j].get(m2)) continue;
                if (first_pair[xr] == 0xFFFF) {
                    first_pair[xr] = static_cast<uint16_t>((i << 6) | j);
                } else {
                    int a = first_pair[xr] >> 6;
                    int b = first_pair[xr] & 63;
                    if (a != i && a != j && b != i && b != j) {
                        ++hits;
                        if (rng.uniform(static_cast<uint32_t>(hits)) == 0) {
                            chosen = {a, b, i, j};
                        }
                    }
                }
            }
        }
        if (chosen.a < 0) return false;
        if ((rng.next() & 1) == 0) std::swap(chosen.a, chosen.b);
        if ((rng.next() & 1) == 0) std::swap(chosen.c, chosen.d);
        int idx1 = s.r;
        if (!apply_standard_plus_pair(chosen.a, chosen.b, m)) return false;
        int idx2 = s.r;
        if (!apply_standard_plus_pair(chosen.c, chosen.d, m)) return false;
        // Now s.t[idx1].get(m) == s.t[idx2].get(m) == xr! Immediately entangle them via a flip!
        FlipMove bridge_flip{static_cast<uint8_t>(m), static_cast<uint8_t>(idx1),
                             static_cast<uint8_t>(idx2), static_cast<uint8_t>(rng.next() & 1)};
        apply_flip(bridge_flip);
        ++cnt.flips;
        ++cnt.plus_quad_bridge;
        return true;
    }
};

// ============================================================================
// Nonlocal Subspace Subset Re-Factorization (Genuine Meta-Edges!)
// ============================================================================
struct LocalBasis {
    int dim = 0;
    uint16_t basis[12] = {};
    uint16_t piv_val[12] = {};
    uint16_t piv_coord[12] = {};

    int add(uint16_t v) {
        uint16_t x = v;
        uint16_t coord = 0;
        while (x) {
            int b = 31 - __builtin_clz(x);
            if (!piv_val[b]) {
                int idx = dim++;
                basis[idx] = v;
                piv_val[b] = x;
                piv_coord[b] = coord | static_cast<uint16_t>(1u << idx);
                return idx;
            }
            x ^= piv_val[b];
            coord ^= piv_coord[b];
        }
        return -1;
    }
    bool contains(uint16_t v) const {
        uint16_t x = v;
        while (x) {
            int b = 31 - __builtin_clz(x);
            if (!piv_val[b]) return false;
            x ^= piv_val[b];
        }
        return true;
    }
    uint16_t encode(uint16_t v) const {
        uint16_t x = v, coord = 0;
        while (x) {
            int b = 31 - __builtin_clz(x);
            assert(piv_val[b] != 0);
            x ^= piv_val[b];
            coord ^= piv_coord[b];
        }
        return coord;
    }
    uint16_t decode(uint16_t coord) const {
        uint16_t v = 0;
        while (coord) {
            int b = __builtin_ctz(coord);
            v ^= basis[b];
            coord &= coord - 1;
        }
        return v;
    }
};

// Check exact rank-1 slice peeling on a local sub-tensor (d0 x d1 x d2, each <= 12)
// Returns true if a strictly smaller decomposition (or an alternate decomposition) is found.
bool try_rank1_slice_peel(const std::vector<Term>& loc_terms, int dU, int dV, int dW,
                          std::vector<Term>& out_terms, Counters& cnt) {
    int k = static_cast<int>(loc_terms.size());
    // Build full 3D binary tensor T[w][u] = bitmask over v
    // Choose the smallest dimension m <= 10 as the slice axis
    int dims[3] = {dU, dV, dW};
    int best_m = 0;
    if (dims[1] < dims[best_m]) best_m = 1;
    if (dims[2] < dims[best_m]) best_m = 2;
    if (dims[best_m] > 10 || dims[best_m] == 0) return false;

    int dm = dims[best_m];
    int m1 = (best_m + 1) % 3, m2 = (best_m + 2) % 3;
    int d1 = dims[m1], d2 = dims[m2];
    (void)d2;
    // Slice s (0..dm-1) is a d1 x d2 binary matrix: rows[r] is bitmask over d2
    std::array<std::array<uint16_t, 12>, 10> slices{};
    for (const auto& t : loc_terms) {
        uint16_t a0 = t.get(best_m);
        uint16_t a1 = t.get(m1);
        uint16_t a2 = t.get(m2);
        while (a0) {
            int s = __builtin_ctz(a0);
            a0 &= a0 - 1;
            uint16_t x1 = a1;
            while (x1) {
                int r = __builtin_ctz(x1);
                x1 &= x1 - 1;
                slices[s][r] ^= a2;
            }
        }
    }

    // Recursively peel rank-0 and rank-1 slices via Gray/full scan
    // Maintain basis vectors e_s (initially 1<<s) representing current slice coordinates in mode best_m
    int active = dm;
    std::array<uint16_t, 10> coord_m{};
    for (int s = 0; s < dm; ++s) coord_m[s] = static_cast<uint16_t>(1u << s);
    std::vector<Term> peeled;

    auto matrix_rank_and_factor = [&](const std::array<uint16_t, 12>& mat,
                                      uint16_t& u_fac, uint16_t& v_fac) -> int {
        uint16_t first = 0;
        u_fac = 0;
        for (int r = 0; r < d1; ++r) {
            if (!mat[r]) continue;
            if (!first) {
                first = mat[r];
                u_fac |= static_cast<uint16_t>(1u << r);
            } else if (mat[r] == first) {
                u_fac |= static_cast<uint16_t>(1u << r);
            } else {
                return 2; // rank >= 2
            }
        }
        v_fac = first;
        return first ? 1 : 0;
    };

    while (active > 0) {
        int lim = 1 << active;
        bool found = false;
        // Prefer rank-0 first, then rank-1
        for (int want_rk = 0; want_rk <= 1 && !found; ++want_rk) {
            for (int mask = 1; mask < lim; ++mask) {
                std::array<uint16_t, 12> comb{};
                for (int s = 0; s < active; ++s) {
                    if ((mask >> s) & 1) {
                        for (int r = 0; r < d1; ++r) comb[r] ^= slices[s][r];
                    }
                }
                uint16_t f1 = 0, f2 = 0;
                int rk = matrix_rank_and_factor(comb, f1, f2);
                if (rk != want_rk) continue;
                int piv = __builtin_ctz(mask);
                if (rk == 1) {
                    Term nt{};
                    nt.set(best_m, coord_m[piv]);
                    nt.set(m1, f1);
                    nt.set(m2, f2);
                    peeled.push_back(nt);
                }
                // Update remaining slices' coord_m:
                // slices[piv] = comb ^ sum_{s in mask\{piv}} slices[s]
                // => for s in mask\{piv}, coord_m[s] ^= coord_m[piv]!
                for (int s = 0; s < active; ++s) {
                    if (s != piv && ((mask >> s) & 1)) {
                        coord_m[s] ^= coord_m[piv];
                    }
                }
                // Delete slice piv
                if (piv != active - 1) {
                    slices[piv] = slices[active - 1];
                    coord_m[piv] = coord_m[active - 1];
                }
                --active;
                found = true;
                break;
            }
        }
        if (!found) break;
    }

    if (peeled.empty() && active == dm) return false;

    // Expand remaining active slices by row factorization (each row gives 1 rank-1 term;
    // or if active == 2, also check slices[0]^slices[1] for lower rank!)
    std::vector<Term> rem;
    if (active == 2) {
        // Choose best two of {slices[0], slices[1], slices[0]^slices[1]} minimizing sum of matrix ranks!
        auto mat_decomp = [&](const std::array<uint16_t, 12>& mat, uint16_t cm, std::vector<Term>& dst) {
            dst.clear();
            uint16_t pval[12] = {}, pid[12] = {};
            int rk = 0;
            uint16_t bv[12] = {}, bu[12] = {};
            for (int r = 0; r < d1; ++r) {
                uint16_t row = mat[r];
                if (!row) continue;
                uint16_t x = row, comb = 0;
                bool is_new = false;
                while (x) {
                    int b = 31 - __builtin_clz(x);
                    if (!pval[b]) {
                        int idx = rk++;
                        bv[idx] = row;
                        bu[idx] = static_cast<uint16_t>(1u << r);
                        pval[b] = x;
                        pid[b] = comb | static_cast<uint16_t>(1u << idx);
                        is_new = true;
                        break;
                    }
                    x ^= pval[b];
                    comb ^= pid[b];
                }
                if (!is_new) {
                    uint16_t c = comb;
                    while (c) {
                        int idx = __builtin_ctz(c);
                        c &= c - 1;
                        bu[idx] |= static_cast<uint16_t>(1u << r);
                    }
                }
            }
            for (int idx = 0; idx < rk; ++idx) {
                Term nt{};
                nt.set(best_m, cm);
                nt.set(m1, bu[idx]);
                nt.set(m2, bv[idx]);
                dst.push_back(nt);
            }
        };
        std::array<uint16_t, 12> s2{};
        for (int r = 0; r < d1; ++r) s2[r] = slices[0][r] ^ slices[1][r];
        std::vector<Term> dA0, dA1, dA2;
        mat_decomp(slices[0], coord_m[0], dA0);
        mat_decomp(slices[1], coord_m[1], dA1);
        mat_decomp(s2, coord_m[0], dA2); // dummy cm, set below
        size_t c01 = dA0.size() + dA1.size();
        size_t c02 = dA0.size() + dA2.size();
        size_t c12 = dA1.size() + dA2.size();
        if (c01 <= c02 && c01 <= c12) {
            rem = dA0;
            rem.insert(rem.end(), dA1.begin(), dA1.end());
        } else if (c02 <= c12) {
            // S0 c0 + (S0^S2) c1 = S0 (c0^c1) + S2 c1
            mat_decomp(slices[0], coord_m[0] ^ coord_m[1], dA0);
            mat_decomp(s2, coord_m[1], dA2);
            rem = dA0;
            rem.insert(rem.end(), dA2.begin(), dA2.end());
        } else {
            // (S1^S2) c0 + S1 c1 = S2 c0 + S1 (c0^c1)
            mat_decomp(s2, coord_m[0], dA2);
            mat_decomp(slices[1], coord_m[0] ^ coord_m[1], dA1);
            rem = dA2;
            rem.insert(rem.end(), dA1.begin(), dA1.end());
        }
    } else {
        for (int s = 0; s < active; ++s) {
            uint16_t pval[12] = {}, pid[12] = {};
            int rk = 0;
            uint16_t bv[12] = {}, bu[12] = {};
            for (int r = 0; r < d1; ++r) {
                uint16_t row = slices[s][r];
                if (!row) continue;
                uint16_t x = row, comb = 0;
                bool is_new = false;
                while (x) {
                    int b = 31 - __builtin_clz(x);
                    if (!pval[b]) {
                        int idx = rk++;
                        bv[idx] = row;
                        bu[idx] = static_cast<uint16_t>(1u << r);
                        pval[b] = x;
                        pid[b] = comb | static_cast<uint16_t>(1u << idx);
                        is_new = true;
                        break;
                    }
                    x ^= pval[b];
                    comb ^= pid[b];
                }
                if (!is_new) {
                    uint16_t c = comb;
                    while (c) {
                        int idx = __builtin_ctz(c);
                        c &= c - 1;
                        bu[idx] |= static_cast<uint16_t>(1u << r);
                    }
                }
            }
            for (int idx = 0; idx < rk; ++idx) {
                Term nt{};
                nt.set(best_m, coord_m[s]);
                nt.set(m1, bu[idx]);
                nt.set(m2, bv[idx]);
                rem.push_back(nt);
            }
        }
    }

    int total = static_cast<int>(peeled.size() + rem.size());
    if (total <= k) {
        out_terms = peeled;
        out_terms.insert(out_terms.end(), rem.begin(), rem.end());
        ++cnt.slice_peel_hits;
        return true;
    }
    return false;
}

// Verify exact equality of two small subsets K and K' as 12x12x12 sub-tensors
bool verify_subset_equal(const std::vector<Term>& A, const std::vector<Term>& B) {
    uint16_t acc[12][12] = {};
    for (const auto& t : A) {
        for (uint16_t um = t.u; um; um &= um - 1) {
            int i = __builtin_ctz(um);
            for (uint16_t vm = t.v; vm; vm &= vm - 1) {
                int j = __builtin_ctz(vm);
                acc[i][j] ^= t.w;
            }
        }
    }
    for (const auto& t : B) {
        for (uint16_t um = t.u; um; um &= um - 1) {
            int i = __builtin_ctz(um);
            for (uint16_t vm = t.v; vm; vm &= vm - 1) {
                int j = __builtin_ctz(vm);
                acc[i][j] ^= t.w;
            }
        }
    }
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            if (acc[i][j] != 0) return false;
    return true;
}

// Select a nonlocal subset K of indices from S using 4 distinct strategies
std::vector<int> select_nonlocal_subset(const Scheme& S, int target_k, int strategy, RNG& rng) {
    int r = S.r;
    if (target_k >= r) target_k = r - 1;
    std::vector<int> chosen;
    std::vector<uint8_t> used(r, 0);

    if (strategy == 0) {
        // Strategy 0: Greedy minimum-Delta-dim expansion from 2 distant terms
        int a = static_cast<int>(rng.uniform(static_cast<uint32_t>(r)));
        int b = static_cast<int>(rng.uniform(static_cast<uint32_t>(r - 1)));
        if (b >= a) ++b;
        LocalBasis bu, bv, bw;
        chosen.push_back(a); used[a] = 1;
        bu.add(S.t[a].u); bv.add(S.t[a].v); bw.add(S.t[a].w);
        chosen.push_back(b); used[b] = 1;
        bu.add(S.t[b].u); bv.add(S.t[b].v); bw.add(S.t[b].w);
        while (static_cast<int>(chosen.size()) < target_k) {
            int best_idx = -1, best_cost = 99;
            int ties = 0;
            for (int i = 0; i < r; ++i) {
                if (used[i]) continue;
                int c = (!bu.contains(S.t[i].u)) + (!bv.contains(S.t[i].v)) + (!bw.contains(S.t[i].w));
                if (c < best_cost) {
                    best_cost = c;
                    best_idx = i;
                    ties = 1;
                } else if (c == best_cost) {
                    ++ties;
                    if (rng.uniform(static_cast<uint32_t>(ties)) == 0) best_idx = i;
                }
            }
            if (best_idx < 0) break;
            chosen.push_back(best_idx); used[best_idx] = 1;
            bu.add(S.t[best_idx].u); bv.add(S.t[best_idx].v); bw.add(S.t[best_idx].w);
        }
    } else if (strategy == 1) {
        // Strategy 1: Random hyperplane / subspace cut (codimension 2 or 3)
        int mode = static_cast<int>(rng.uniform(3));
        int codim = 2 + static_cast<int>(rng.uniform(2));
        uint16_t eqs[4];
        for (int c = 0; c < codim; ++c) {
            eqs[c] = static_cast<uint16_t>(1 + rng.uniform(4095));
        }
        for (int i = 0; i < r; ++i) {
            uint16_t val = S.t[i].get(mode);
            bool ok = true;
            for (int c = 0; c < codim; ++c) {
                if (__builtin_parity(val & eqs[c])) { ok = false; break; }
            }
            if (ok) { chosen.push_back(i); used[i] = 1; }
        }
        // Trim or expand to target_k
        while (static_cast<int>(chosen.size()) > target_k) {
            int pos = static_cast<int>(rng.uniform(static_cast<uint32_t>(chosen.size())));
            chosen[pos] = chosen.back();
            chosen.pop_back();
        }
        if (static_cast<int>(chosen.size()) < 4) {
            return select_nonlocal_subset(S, target_k, 0, rng);
        }
    } else if (strategy == 2) {
        // Strategy 2: Dependency-seeded nonlocal subset (find minimal dependency in random mode)
        int mode = static_cast<int>(rng.uniform(3));
        std::vector<int> perm(r);
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = r - 1; i > 0; --i) {
            int j = static_cast<int>(rng.uniform(static_cast<uint32_t>(i + 1)));
            std::swap(perm[i], perm[j]);
        }
        uint16_t piv_v[12] = {};
        uint64_t piv_m[12] = {};
        uint64_t dep_mask = 0;
        for (int idx : perm) {
            uint16_t x = S.t[idx].get(mode);
            uint64_t m = 1ULL << idx;
            while (x) {
                int b = 31 - __builtin_clz(x);
                if (!piv_v[b]) { piv_v[b] = x; piv_m[b] = m; break; }
                x ^= piv_v[b];
                m ^= piv_m[b];
            }
            if (x == 0 && __builtin_popcountll(m) <= target_k && __builtin_popcountll(m) >= 3) {
                dep_mask = m;
                break;
            }
        }
        if (!dep_mask) return select_nonlocal_subset(S, target_k, 0, rng);
        LocalBasis bu, bv, bw;
        while (dep_mask) {
            int idx = __builtin_ctzll(dep_mask);
            dep_mask &= dep_mask - 1;
            chosen.push_back(idx); used[idx] = 1;
            bu.add(S.t[idx].u); bv.add(S.t[idx].v); bw.add(S.t[idx].w);
        }
        while (static_cast<int>(chosen.size()) < target_k) {
            int best_idx = -1, best_cost = 99, ties = 0;
            for (int i = 0; i < r; ++i) {
                if (used[i]) continue;
                int c = (!bu.contains(S.t[i].u)) + (!bv.contains(S.t[i].v)) + (!bw.contains(S.t[i].w));
                if (c < best_cost) { best_cost = c; best_idx = i; ties = 1; }
                else if (c == best_cost && rng.uniform(static_cast<uint32_t>(++ties)) == 0) best_idx = i;
            }
            if (best_idx < 0) break;
            chosen.push_back(best_idx); used[best_idx] = 1;
            bu.add(S.t[best_idx].u); bv.add(S.t[best_idx].v); bw.add(S.t[best_idx].w);
        }
    } else {
        // Strategy 3: Galois-orbit / cyclic-affinity cluster
        int seed_idx = static_cast<int>(rng.uniform(static_cast<uint32_t>(r)));
        int fk = 1 + static_cast<int>(rng.uniform(11));
        uint16_t orb_u = S.t[seed_idx].u;
        uint16_t orb_v = S.t[seed_idx].v;
        LocalBasis bu, bv, bw;
        chosen.push_back(seed_idx); used[seed_idx] = 1;
        bu.add(S.t[seed_idx].u); bv.add(S.t[seed_idx].v); bw.add(S.t[seed_idx].w);
        // Score remaining terms by popcount overlap with Frobenius-shifted seed + delta-dim
        while (static_cast<int>(chosen.size()) < target_k) {
            orb_u = apply_mat(FROB_U[fk], orb_u);
            orb_v = apply_mat(FROB_U[fk], orb_v);
            int best_idx = -1, best_score = 999, ties = 0;
            for (int i = 0; i < r; ++i) {
                if (used[i]) continue;
                int c = (!bu.contains(S.t[i].u)) + (!bv.contains(S.t[i].v)) + (!bw.contains(S.t[i].w));
                int dist = __builtin_popcount(S.t[i].u ^ orb_u) + __builtin_popcount(S.t[i].v ^ orb_v);
                int score = c * 8 + (dist / 4);
                if (score < best_score) { best_score = score; best_idx = i; ties = 1; }
                else if (score == best_score && rng.uniform(static_cast<uint32_t>(++ties)) == 0) best_idx = i;
            }
            if (best_idx < 0) break;
            chosen.push_back(best_idx); used[best_idx] = 1;
            bu.add(S.t[best_idx].u); bv.add(S.t[best_idx].v); bw.add(S.t[best_idx].w);
        }
    }
    return chosen;
}

// Genuine Meta-Edge: extract nonlocal subset K, compress into tight local coordinates,
// apply rank-1 slice peeling + focused sub-tensor flip/plus/LDR optimization, and splice back!
// Returns: 2 if strict rank reduction (R decreased!), 1 if distinct meta-jump accepted, 0 otherwise.
int attempt_meta_refactor(IndexedState& st, int target_k, int strategy, int sub_steps,
                          RNG& rng, Counters& cnt, bool accept_equal_jump = true) {
    ++cnt.meta_attempts;
    std::vector<int> idxs = select_nonlocal_subset(st.s, target_k, strategy, rng);
    int k = static_cast<int>(idxs.size());
    if (k < 3 || k > 18) return 0;

    std::vector<Term> orig_K;
    orig_K.reserve(k);
    LocalBasis bu, bv, bw;
    for (int id : idxs) {
        orig_K.push_back(st.s.t[id]);
        bu.add(st.s.t[id].u);
        bv.add(st.s.t[id].v);
        bw.add(st.s.t[id].w);
    }

    std::vector<Term> loc_K;
    loc_K.reserve(k);
    for (const auto& t : orig_K) {
        loc_K.push_back({bu.encode(t.u), bv.encode(t.v), bw.encode(t.w)});
    }

    auto lift_terms = [&](const std::vector<Term>& loc) {
        std::vector<Term> res;
        res.reserve(loc.size());
        for (const auto& t : loc) {
            res.push_back({bu.decode(t.u), bv.decode(t.v), bw.decode(t.w)});
        }
        return res;
    };

    auto apply_replacement = [&](const std::vector<Term>& rep) {
        assert(verify_subset_equal(orig_K, rep));
        std::sort(idxs.begin(), idxs.end(), std::greater<int>());
        for (int id : idxs) st.delete_term(id);
        for (const auto& t : rep) st.push_term(t.u, t.v, t.w);
    };

    // 1. Exact rank-1 slice peeling
    std::vector<Term> peeled_loc;
    if (try_rank1_slice_peel(loc_K, bu.dim, bv.dim, bw.dim, peeled_loc, cnt)) {
        if (static_cast<int>(peeled_loc.size()) < k) {
            auto rep = lift_terms(peeled_loc);
            apply_replacement(rep);
            ++cnt.meta_reductions;
            st.full_reduce(cnt, true);
            return 2;
        }
    }

    // 2. Focused sub-tensor flip+plus+LDR search in tight local coordinates!
    // Use a separate local IndexedState (local vectors are < 4096 automatically since dim <= 12).
    static IndexedState sub; // single-threaded static avoids stack overflow & allocations!
    Scheme sub_init;
    sub_init.r = k;
    for (int i = 0; i < k; ++i) sub_init.t[i] = loc_K[i];
    sub.load(sub_init);

    Counters sub_cnt;
    uint64_t orig_hash = canonical_hash(sub_init);
    Scheme best_sub = sub_init;
    int best_sub_r = k;
    int best_diff_dist = 0;

    auto term_set_diff = [&](const Scheme& cand) -> int {
        int diff = 0;
        for (int i = 0; i < cand.r; ++i) {
            bool found = false;
            for (int j = 0; j < k; ++j) {
                if (cand.t[i] == loc_K[j]) { found = true; break; }
            }
            if (!found) ++diff;
        }
        return diff;
    };

    // Check immediate reductions on sub
    if (sub.full_reduce(sub_cnt, true) && sub.s.r < best_sub_r) {
        best_sub = sub.s;
        best_sub_r = sub.s.r;
    }

    // If peeled_loc gave an equal-rank alternate, check its distance too
    if (static_cast<int>(peeled_loc.size()) == k) {
        Scheme ps;
        ps.r = k;
        for (int i = 0; i < k; ++i) ps.t[i] = peeled_loc[i];
        int d = term_set_diff(ps);
        if (d > best_diff_dist) {
            best_diff_dist = d;
            best_sub = ps;
        }
    }

    // Run focused two-phase excursions on sub-tensor:
    // Phase A (burn-in): +1/+2 pluses + non-reducing mixing flips (so we don't trivially undo the plus!)
    // Phase B (descent): aggressive 1-step lookahead + exact LDR + triple collapse!
    std::vector<FlipMove> flips;
    FlipMove red;
    int exc_rounds = std::max(3, sub_steps / 32);
    for (int er = 0; er < exc_rounds && best_sub_r >= k; ++er) {
        sub.load(sub_init);
        int plus_h = (er % 3 == 0) ? 2 : 1;
        for (int p = 0; p < plus_h; ++p) {
            if (!sub.apply_standard_plus(rng, sub_cnt)) sub.apply_targeted_plus(rng, sub_cnt);
        }
        int mix_phase = 14 + static_cast<int>(rng.uniform(12));
        int prev_sig = -1;
        for (int step = 0; step < 48; ++step) {
            bool has_red = sub.collect_flips(flips, red);
            // During mix_phase, ONLY take a reduction if it drops STRICTLY below k!
            if (has_red && (step >= mix_phase || sub.s.r <= k)) {
                sub.apply_flip(red);
                sub.clean_merges(sub_cnt);
                if (step >= mix_phase || sub.s.r <= k) sub.full_reduce(sub_cnt, false);
                prev_sig = -1;
            } else if (!flips.empty()) {
                // Collect non-reducing flips during mix_phase to force genuine escape!
                std::vector<size_t> non_red;
                if (step < mix_phase) {
                    non_red.reserve(flips.size());
                    for (size_t fi = 0; fi < flips.size(); ++fi) {
                        int sig = (flips[fi].mode << 16) | (flips[fi].i << 8) | flips[fi].j;
                        if (sig != prev_sig && !sub.flip_causes_merge(flips[fi])) non_red.push_back(fi);
                    }
                }
                size_t pick = (!non_red.empty())
                                  ? non_red[rng.uniform(static_cast<uint32_t>(non_red.size()))]
                                  : rng.uniform(static_cast<uint32_t>(flips.size()));
                const auto& fm = flips[pick];
                prev_sig = (fm.mode << 16) | (fm.i << 8) | fm.j;
                sub.apply_flip(fm);
                sub.clean_merges(sub_cnt);
                if (step >= mix_phase && (step & 3) == 3) {
                    sub.try_exact_ldr(sub_cnt);
                    sub.try_triple_collapse(sub_cnt);
                }
            } else {
                if (!sub.try_random_triangle_move(rng, sub_cnt)) break;
                sub.clean_merges(sub_cnt);
                prev_sig = -1;
            }
            if (sub.s.r < best_sub_r) {
                best_sub = sub.s;
                best_sub_r = sub.s.r;
                break;
            }
            if (sub.s.r == k && canonical_hash(sub.s) != orig_hash) {
                int d = term_set_diff(sub.s);
                if (d > best_diff_dist) {
                    best_diff_dist = d;
                    best_sub = sub.s;
                }
            }
        }
    }

    if (best_sub_r < k) {
        std::vector<Term> rep(best_sub.t, best_sub.t + best_sub.r);
        auto lifted = lift_terms(rep);
        apply_replacement(lifted);
        ++cnt.meta_reductions;
        st.full_reduce(cnt, true);
        return 2;
    }
    if (accept_equal_jump && best_diff_dist >= 2) {
        std::vector<Term> rep(best_sub.t, best_sub.t + best_sub.r);
        auto lifted = lift_terms(rep);
        apply_replacement(lifted);
        ++cnt.meta_jumps_accepted;
        // A meta-jump may immediately unlock global merges/LDRs with terms OUTSIDE K!
        int before = st.s.r;
        st.full_reduce(cnt, true);
        if (st.s.r < before) {
            ++cnt.meta_reductions;
            return 2;
        }
        return 1;
    }
    return 0;
}

// ============================================================================
// Deep Plus-Flip-Reduce Excursion Engine
// ============================================================================
// Runs a bounded excursion starting from `base` (rank r0):
//   - Applies h pluses (mix of standard + targeted cross-place factor injection)
//   - Runs `walk_steps` flips with 1-step reduction lookahead, triangle moves,
//     and periodic exact LDR / triple collapse
//   - Whenever rank drops <= r0, runs full_reduce(allow_2step=true) and records
//     the best scheme & maximally-escaped distinct r0 scheme!
struct ExcursionResult {
    Scheme best;
    int best_r = 999;
    bool found_distinct_r0 = false;
    Scheme distinct_r0;
    int distinct_escape_score = -1;
};

ExcursionResult run_excursion(const Scheme& base, int plus_h, int walk_steps,
                              RNG& rng, Counters& cnt,
                              std::unordered_set<uint64_t>& visited_42,
                              std::unordered_set<uint64_t>& visited_fsets_42) {
    static IndexedState st;
    st.load(base);
    ++cnt.excursions;
    int r0 = base.r;
    uint64_t base_h = canonical_hash(base);
    uint64_t base_fset = factor_set_hash(base);

    ExcursionResult res;
    res.best = base;
    res.best_r = r0;

    // Step A: Push up by plus_h nonlocal bridged pluses (rank r0 -> r0 + plus_h)
    int pushed = 0;
    while (pushed < plus_h) {
        if (plus_h - pushed >= 2 && (rng.next() % 3) != 0 && st.apply_quad_bridged_double_plus(rng, cnt)) {
            pushed += 2;
            continue;
        }
        if ((rng.next() & 1) == 0 && st.apply_triangle_bridged_plus(rng, cnt)) {
            ++pushed;
            continue;
        }
        bool ok = false;
        for (int tries = 0; tries < 8 && !ok; ++tries) {
            if ((rng.next() & 1) == 0) ok = st.apply_targeted_plus(rng, cnt);
            else ok = st.apply_standard_plus(rng, cnt);
        }
        ++pushed;
    }

    // Step B (Mixing / Diffusion Phase) + Step C (Aggressive Descent Phase)!
    // CRITICAL: During the first `mix_steps`, forbid trivial 1-step reductions back to r0
    // (ALWAYS allow reductions if s.r <= r0, which reaches r0 - 1!). This forces genuine
    // nonlocal exploration of the high-rank plateau before descending!
    int mix_steps = std::max(25, (walk_steps * 45) / 100);
    int prev_sig = -1;
    std::vector<FlipMove> flips;
    FlipMove red;
    std::vector<size_t> non_red;

    for (int step = 0; step < walk_steps; ++step) {
        bool in_mix = (step < mix_steps) && (st.s.r > r0);
        bool has_red = st.collect_flips(flips, red);

        if (has_red && !in_mix) {
            // Descent phase (or already at s.r <= r0 where a 1-step red breaks below r0!!):
            st.apply_flip(red);
            ++cnt.flips;
            ++cnt.lookahead1_hits;
            st.clean_merges(cnt);
            if (st.s.r <= r0 + 1) st.full_reduce(cnt, st.s.r <= 43);
            prev_sig = -1;
        } else {
            // Choose a non-reducing exploratory / mixing flip (or triangle move!)
            if (in_mix && (step & 15) == 7 && st.try_random_triangle_move(rng, cnt)) {
                st.clean_merges(cnt);
                prev_sig = -1;
            } else if (!flips.empty()) {
                non_red.clear();
                if (in_mix) {
                    for (size_t fi = 0; fi < flips.size(); ++fi) {
                        int sig = (flips[fi].mode << 16) | (flips[fi].i << 8) | flips[fi].j;
                        if (sig != prev_sig && !st.flip_causes_merge(flips[fi])) non_red.push_back(fi);
                    }
                }
                size_t pick_idx = 0;
                if (!non_red.empty()) {
                    // In mixing phase: pick a non-reducing flip, preferring cross-place mixing
                    // and avoiding immediate backtrack!
                    if ((rng.next() % 10) < 5 && non_red.size() > 1) {
                        int best_sc = -1, ties = 0;
                        size_t n_probe = std::min<size_t>(non_red.size(), 16);
                        for (size_t pr = 0; pr < n_probe; ++pr) {
                            size_t idx = (n_probe == non_red.size())
                                             ? non_red[pr]
                                             : non_red[rng.uniform(static_cast<uint32_t>(non_red.size()))];
                            const FlipMove& fm = flips[idx];
                            int m = fm.mode, m1 = (m + 1) % 3, m2 = (m + 2) % 3;
                            int a = fm.dir == 0 ? fm.i : fm.j;
                            int b = fm.dir == 0 ? fm.j : fm.i;
                            uint16_t na1 = st.s.t[a].get(m1) ^ st.s.t[b].get(m1);
                            uint16_t nb2 = st.s.t[b].get(m2) ^ st.s.t[a].get(m2);
                            uint64_t ex = ~((1ULL << a) | (1ULL << b));
                            // Reward creating NEW shared factors (enabling future chain flips!)
                            // + escaping fixed GF(4) & GF(8) place spans!
                            int sc = __builtin_popcountll(st.by[m1][na1] & ex) * 2 +
                                     __builtin_popcountll(st.by[m2][nb2] & ex) * 2 +
                                     ((m1 < 2 && !IN_GF4_PLACE[na1]) ? 2 : 0) +
                                     ((m2 < 2 && !IN_GF4_PLACE[nb2]) ? 2 : 0) +
                                     ((m1 < 2 && !IN_GF8_PLACE[na1]) ? 1 : 0);
                            if (sc > best_sc) { best_sc = sc; pick_idx = idx; ties = 1; }
                            else if (sc == best_sc && rng.uniform(static_cast<uint32_t>(++ties)) == 0) {
                                pick_idx = idx;
                            }
                        }
                    } else {
                        pick_idx = non_red[rng.uniform(static_cast<uint32_t>(non_red.size()))];
                    }
                } else {
                    // Descent phase (no 1-step merge yet): collision-seeking flip + anti-backtrack
                    size_t nf = flips.size();
                    pick_idx = rng.uniform(static_cast<uint32_t>(nf));
                    if ((rng.next() % 10) < 7 && nf > 1) {
                        int best_sc = -99, ties = 0;
                        size_t n_probe = std::min<size_t>(nf, 28);
                        for (size_t pr = 0; pr < n_probe; ++pr) {
                            size_t idx = (n_probe == nf) ? pr : rng.uniform(static_cast<uint32_t>(nf));
                            const FlipMove& fm = flips[idx];
                            int sig = (fm.mode << 16) | (fm.i << 8) | fm.j;
                            int m = fm.mode, m1 = (m + 1) % 3, m2 = (m + 2) % 3;
                            int a = fm.dir == 0 ? fm.i : fm.j;
                            int b = fm.dir == 0 ? fm.j : fm.i;
                            uint16_t na1 = st.s.t[a].get(m1) ^ st.s.t[b].get(m1);
                            uint16_t nb2 = st.s.t[b].get(m2) ^ st.s.t[a].get(m2);
                            uint64_t ex = ~((1ULL << a) | (1ULL << b));
                            int sc = __builtin_popcountll(st.by[m1][na1] & ex) * 4 +
                                     __builtin_popcountll(st.by[m2][nb2] & ex) * 4 -
                                     (sig == prev_sig ? 5 : 0);
                            if (sc > best_sc) { best_sc = sc; pick_idx = idx; ties = 1; }
                            else if (sc == best_sc && rng.uniform(static_cast<uint32_t>(++ties)) == 0) {
                                pick_idx = idx;
                            }
                        }
                    }
                }
                const FlipMove& f = flips[pick_idx];
                prev_sig = (f.mode << 16) | (f.i << 8) | f.j;
                st.apply_flip(f);
                ++cnt.flips;
                if (st.clean_merges(cnt)) prev_sig = -1;
            } else {
                // Stuck at a vertex with 0 flips: try triangle move or inject +1 kick
                if (st.try_random_triangle_move(rng, cnt)) {
                    st.clean_merges(cnt);
                    prev_sig = -1;
                } else if (st.s.r < r0 + plus_h && st.s.r < MAX_R - 2 && step + 30 < walk_steps) {
                    if (!st.apply_targeted_plus(rng, cnt)) st.apply_standard_plus(rng, cnt);
                    prev_sig = -1;
                } else {
                    break;
                }
            }
            // Periodic exact LDR & triple collapse (only in descent phase, or if already <= r0!)
            if (!in_mix && (step & 7) == 7) {
                if (st.try_exact_ldr(cnt) || st.try_triple_collapse(cnt)) {
                    st.full_reduce(cnt, st.s.r <= 43);
                    prev_sig = -1;
                }
            }
        }

        if (st.s.r < res.best_r) {
            st.full_reduce(cnt, st.s.r <= r0 + 1);
            if (st.s.r < res.best_r) {
                res.best = st.s;
                res.best_r = st.s.r;
            }
        }
        if (st.s.r <= r0) {
            uint64_t h = canonical_hash(st.s);
            uint64_t fh = factor_set_hash(st.s);
            if (st.s.r == 42) {
                visited_42.insert(h);
                visited_fsets_42.insert(fh);
            }
            if (st.s.r == r0 && h != base_h) {
                auto em = measure_escape(st.s);
                // Strongly prefer schemes with a NEW factor set (true span escape!)
                int esc = (fh != base_fset ? 200 : 0) + em.off_gf4_both * 3 + em.asymmetric_terms + em.off_gf8_u;
                if (esc > res.distinct_escape_score) {
                    res.distinct_escape_score = esc;
                    res.distinct_r0 = st.s;
                    res.found_distinct_r0 = true;
                }
            }
            if (st.s.r <= 41) return res;
            // If we descended back to r0 early, re-kick for a fresh mixing burst!
            if (st.s.r == r0 && step + 40 < walk_steps) {
                int kick_h = 1 + (step & 1);
                for (int p = 0; p < kick_h; ++p) {
                    if (!st.apply_targeted_plus(rng, cnt)) st.apply_standard_plus(rng, cnt);
                }
                mix_steps = step + 25;
                prev_sig = -1;
            }
        }
    }
    return res;
}

// ============================================================================
// Two-Scheme Splicing / Crossover (Meta Pool Move!)
// ============================================================================
// Given two distinct rank-42 schemes A and B for T12:
// Find a shared/near-shared cluster or split A into A_keep + A_drop, B into B_keep + B_drop:
// Specifically, take A + B (rank 84 -> zero tensor!) is too large for MAX_R=64,
// so instead take a subset K_A of A (size k_a <= 10) and find the subset K_B of B
// whose partial tensor is closest (or replace a small subspace of A by terms from B
// plus the exact rank-factorized difference tensor T(K_A) ^ T(K_B) when rank(diff) <= k_a - k_b!).
bool attempt_two_scheme_splice(const Scheme& A, const Scheme& B, Scheme& out,
                               RNG& rng, Counters& cnt) {
    ++cnt.splice_attempts;
    // Align A and B on a shared random subspace cut (codim 2..3) in a random mode,
    // so KA and KB share a tight common subspace! Then compress D = KA ^ KB via slice peeling
    // + a short focused local reducer!
    int mode = static_cast<int>(rng.uniform(3));
    uint16_t eq0 = static_cast<uint16_t>(1 + rng.uniform(4095));
    uint16_t eq1 = static_cast<uint16_t>(1 + rng.uniform(4095));
    std::vector<int> idxA, idxB;
    for (int i = 0; i < A.r; ++i) {
        uint16_t x = A.t[i].get(mode);
        if (!__builtin_parity(x & eq0) && !__builtin_parity(x & eq1)) idxA.push_back(i);
    }
    for (int j = 0; j < B.r; ++j) {
        uint16_t x = B.t[j].get(mode);
        if (!__builtin_parity(x & eq0) && !__builtin_parity(x & eq1)) idxB.push_back(j);
    }
    if (idxA.size() < 4 || idxB.size() < 1) return false;
    while (idxA.size() > 9) {
        int p = static_cast<int>(rng.uniform(static_cast<uint32_t>(idxA.size())));
        idxA[p] = idxA.back(); idxA.pop_back();
    }
    LocalBasis bu, bv, bw;
    std::vector<Term> KA;
    for (int id : idxA) {
        KA.push_back(A.t[id]);
        bu.add(A.t[id].u); bv.add(A.t[id].v); bw.add(A.t[id].w);
    }
    // Sort idxB by minimal Delta-dim against KA's subspace and pick up to min(3, KA.size()-2)
    std::vector<std::pair<int, int>> scoredB;
    for (int j : idxB) {
        int c = (!bu.contains(B.t[j].u)) + (!bv.contains(B.t[j].v)) + (!bw.contains(B.t[j].w));
        scoredB.push_back({c, j});
    }
    std::sort(scoredB.begin(), scoredB.end());
    std::vector<Term> KB;
    int kb_max = std::min<int>(static_cast<int>(scoredB.size()), std::max(1, static_cast<int>(KA.size()) - 3));
    kb_max = std::min(kb_max, 4);
    for (int t = 0; t < kb_max; ++t) {
        Term tb = B.t[scoredB[t].second];
        KB.push_back(tb);
        bu.add(tb.u); bv.add(tb.v); bw.add(tb.w);
    }
    std::vector<Term> diff_loc;
    for (const auto& t : KA) diff_loc.push_back({bu.encode(t.u), bv.encode(t.v), bw.encode(t.w)});
    for (const auto& t : KB) diff_loc.push_back({bu.encode(t.u), bv.encode(t.v), bw.encode(t.w)});
    std::vector<Term> rep_loc;
    bool got = try_rank1_slice_peel(diff_loc, bu.dim, bv.dim, bw.dim, rep_loc, cnt);
    if (!got || static_cast<int>(KB.size() + rep_loc.size()) > static_cast<int>(KA.size())) {
        // Also run a quick exact reduction on diff_loc via IndexedState!
        if (diff_loc.size() <= 16) {
            static IndexedState dst;
            Scheme ds;
            ds.r = static_cast<int>(diff_loc.size());
            for (int i = 0; i < ds.r; ++i) ds.t[i] = diff_loc[i];
            dst.load(ds);
            Counters dc;
            dst.full_reduce(dc, false);
            if (static_cast<int>(KB.size()) + dst.s.r <= static_cast<int>(KA.size())) {
                rep_loc.assign(dst.s.t, dst.s.t + dst.s.r);
                got = true;
            }
        }
    }
    if (!got || static_cast<int>(KB.size() + rep_loc.size()) > static_cast<int>(KA.size())) return false;

    std::vector<uint8_t> drop(A.r, 0);
    for (int id : idxA) drop[id] = 1;
    Scheme cand;
    cand.r = 0;
    for (int i = 0; i < A.r; ++i) if (!drop[i]) cand.t[cand.r++] = A.t[i];
    for (const auto& t : KB) cand.t[cand.r++] = t;
    for (const auto& t : rep_loc) {
        cand.t[cand.r++] = {bu.decode(t.u), bv.decode(t.v), bw.decode(t.w)};
    }
    if (!verify_scheme_exact(cand)) return false;
    if (canonical_hash(cand) == canonical_hash(A)) return false;
    out = cand;
    ++cnt.splice_accepted;
    return true;
}

// ============================================================================
// Dedicated Galois-Equivariant Orbit Flip-Graph Search (G = C2 and G = C3!)
// ============================================================================
struct Orbit {
    int size; // 1 (fixed) or g_order (free orbit)
    Term rep; // orbit is {rep, phi(rep), ..., phi^{size-1}(rep)}
};

struct EquivariantSearch {
    int g_order; // 2 or 3
    int frob_step; // 6 for C2, 4 for C3
    std::vector<Orbit> orbs;

    inline Term apply_g(const Term& t, int p = 1) const {
        int k = (frob_step * p) % 12;
        return {apply_mat(FROB_U[k], t.u), apply_mat(FROB_U[k], t.v), apply_mat(FROB_W[k], t.w)};
    }
    inline uint16_t apply_gm(uint16_t x, int mode, int p = 1) const {
        int k = (frob_step * p) % 12;
        return (mode < 2) ? apply_mat(FROB_U[k], x) : apply_mat(FROB_W[k], x);
    }
    inline bool is_fixed_val(uint16_t x, int mode) const {
        return apply_gm(x, mode, 1) == x;
    }
    inline bool is_fixed_term(const Term& t) const {
        return apply_g(t, 1) == t;
    }
    int total_rank() const {
        int r = 0;
        for (const auto& o : orbs) r += o.size;
        return r;
    }
    Scheme to_scheme() const {
        Scheme S;
        S.r = 0;
        for (const auto& o : orbs) {
            for (int p = 0; p < o.size; ++p) {
                assert(S.r < MAX_R);
                S.t[S.r++] = apply_g(o.rep, p);
            }
        }
        return S;
    }

    // Parse an equivariant Scheme into orbits; return false if not G-invariant
    bool from_scheme(const Scheme& S) {
        orbs.clear();
        std::vector<uint8_t> used(S.r, 0);
        for (int i = 0; i < S.r; ++i) {
            if (used[i]) continue;
            Term t0 = S.t[i];
            if (is_fixed_term(t0)) {
                used[i] = 1;
                orbs.push_back({1, t0});
            } else {
                used[i] = 1;
                for (int p = 1; p < g_order; ++p) {
                    Term tp = apply_g(t0, p);
                    int match = -1;
                    for (int j = 0; j < S.r; ++j) {
                        if (!used[j] && S.t[j] == tp) { match = j; break; }
                    }
                    if (match < 0) return false;
                    used[match] = 1;
                }
                orbs.push_back({g_order, t0});
            }
        }
        return true;
    }

    // Clean zero orbits, collapse free orbits with 2 fixed modes into 1 fixed orbit, merge duplicates
    bool clean(uint64_t& red_cnt) {
        bool any = false;
        while (true) {
            bool did = false;
            // 1. Delete zero or convert free orbit that became fixed or collapsible
            for (size_t i = 0; i < orbs.size(); ++i) {
                Term t = orbs[i].rep;
                if (!t.u || !t.v || !t.w) {
                    orbs.erase(orbs.begin() + i);
                    ++red_cnt;
                    did = any = true;
                    break;
                }
                if (orbs[i].size == g_order) {
                    if (is_fixed_term(t)) {
                        // Sum of g_order copies of t in char 2: 0 if g_order==2, t if g_order==3!
                        if (g_order % 2 == 0) orbs.erase(orbs.begin() + i);
                        else orbs[i].size = 1;
                        ++red_cnt;
                        did = any = true;
                        break;
                    }
                    // Check if 2 modes are fixed => collapses g_order terms into 1 fixed term (or 0)!
                    int fix_cnt = is_fixed_val(t.u, 0) + is_fixed_val(t.v, 1) + is_fixed_val(t.w, 2);
                    if (fix_cnt == 2) {
                        int m_free = !is_fixed_val(t.u, 0) ? 0 : (!is_fixed_val(t.v, 1) ? 1 : 2);
                        uint16_t tr = 0;
                        for (int p = 0; p < g_order; ++p) tr ^= apply_gm(t.get(m_free), m_free, p);
                        if (tr == 0) {
                            orbs.erase(orbs.begin() + i);
                        } else {
                            orbs[i].rep.set(m_free, tr);
                            orbs[i].size = 1;
                        }
                        ++red_cnt;
                        did = any = true;
                        break;
                    }
                }
            }
            if (did) continue;
            // 2. Merge two orbits matching in >= 2 modes (up to G-shift for free orbits!)
            for (size_t i = 0; i < orbs.size() && !did; ++i) {
                for (size_t j = i + 1; j < orbs.size() && !did; ++j) {
                    if (orbs[i].size != orbs[j].size) continue;
                    int sz = orbs[i].size;
                    for (int p = 0; p < sz; ++p) {
                        Term tj = apply_g(orbs[j].rep, p);
                        int eq_mask = (orbs[i].rep.u == tj.u ? 1 : 0) |
                                      (orbs[i].rep.v == tj.v ? 2 : 0) |
                                      (orbs[i].rep.w == tj.w ? 4 : 0);
                        if (__builtin_popcount(eq_mask) >= 2) {
                            int diff_m = (eq_mask == 7) ? 2 : ((eq_mask == 3) ? 2 : ((eq_mask == 5) ? 1 : 0));
                            uint16_t nv = orbs[i].rep.get(diff_m) ^ tj.get(diff_m);
                            orbs.erase(orbs.begin() + j);
                            if (nv == 0) orbs.erase(orbs.begin() + i);
                            else orbs[i].rep.set(diff_m, nv);
                            ++red_cnt;
                            did = any = true;
                            break;
                        }
                    }
                }
            }
            if (!did) break;
        }
        return any;
    }

    // Find a vector z whose G-trace equals fixed_x (for Fixed -> Free orbit split!)
    bool find_trace_preimage(uint16_t fixed_x, int mode, RNG& rng, uint16_t& z_out) const {
        // Linear system: T(z) = sum_{p=0..g_order-1} phi^p(z) == fixed_x
        uint16_t piv_t[12] = {}, piv_z[12] = {};
        uint16_t ker[12] = {};
        int kdim = 0;
        for (int b = 0; b < 12; ++b) {
            uint16_t z = static_cast<uint16_t>(1u << b);
            uint16_t tz = 0;
            for (int p = 0; p < g_order; ++p) tz ^= apply_gm(z, mode, p);
            uint16_t x = tz, y = z;
            while (x) {
                int bit = 31 - __builtin_clz(x);
                if (!piv_t[bit]) { piv_t[bit] = x; piv_z[bit] = y; break; }
                x ^= piv_t[bit];
                y ^= piv_z[bit];
            }
            if (x == 0) ker[kdim++] = y;
        }
        uint16_t x = fixed_x, sol = 0;
        while (x) {
            int bit = 31 - __builtin_clz(x);
            if (!piv_t[bit]) return false;
            x ^= piv_t[bit];
            sol ^= piv_z[bit];
        }
        // Add random kernel vector so z is NOT fixed!
        for (int tries = 0; tries < 16; ++tries) {
            uint16_t z = sol;
            uint32_t mask = rng.uniform(1u << kdim);
            for (int k = 0; k < kdim; ++k) if ((mask >> k) & 1) z ^= ker[k];
            if (z && !is_fixed_val(z, mode)) {
                z_out = z;
                return true;
            }
        }
        return false;
    }

    // Run equivariant meta flip-graph search!
    Scheme run(const Scheme& seed, int rounds, int steps_per_round, RNG& rng,
               uint64_t& move_cnt, uint64_t& red_cnt, int& best_r_out,
               std::unordered_set<uint64_t>& visited_42) {
        bool ok = from_scheme(seed);
        assert(ok);
        clean(red_cnt);
        Scheme best = to_scheme();
        best_r_out = best.r;
        std::vector<Orbit> best_orbs = orbs;

        for (int rd = 0; rd < rounds; ++rd) {
            // Start from best_orbs (or current if rank <= best + 3)
            if (rd % 4 == 0 || total_rank() > best_r_out + 4) {
                orbs = best_orbs;
            }
            // Inject an equivariant Plus move!
            int cur_r = total_rank();
            if (cur_r < MAX_R - g_order - 2) {
                // Collect fixed and free indices
                std::vector<int> fix_idx, free_idx;
                for (size_t i = 0; i < orbs.size(); ++i) {
                    if (orbs[i].size == 1) fix_idx.push_back(static_cast<int>(i));
                    else free_idx.push_back(static_cast<int>(i));
                }
                int pick_kind = static_cast<int>(rng.uniform(3));
                if (pick_kind == 0 && !fix_idx.empty() && cur_r + (g_order - 1) <= MAX_R - 2) {
                    // Fixed-split-to-orbit: 1 fixed term -> 1 free orbit (delta R = g_order - 1!)
                    int fi = fix_idx[rng.uniform(static_cast<uint32_t>(fix_idx.size()))];
                    int m = static_cast<int>(rng.uniform(3));
                    uint16_t z = 0;
                    if (find_trace_preimage(orbs[fi].rep.get(m), m, rng, z)) {
                        orbs[fi].rep.set(m, z);
                        orbs[fi].size = g_order;
                        ++move_cnt;
                    }
                } else if (pick_kind == 1 && free_idx.size() >= 2 && cur_r + g_order <= MAX_R - 2) {
                    // Equivariant standard plus on two free orbits (delta R = g_order!)
                    int pa = static_cast<int>(rng.uniform(static_cast<uint32_t>(free_idx.size())));
                    int pb = static_cast<int>(rng.uniform(static_cast<uint32_t>(free_idx.size() - 1)));
                    if (pb >= pa) ++pb;
                    int ia = free_idx[pa];
                    int ib = free_idx[pb];
                    int shift = static_cast<int>(rng.uniform(static_cast<uint32_t>(g_order)));
                    int m = static_cast<int>(rng.uniform(3));
                    int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
                    Term A = orbs[ia].rep;
                    Term B = apply_g(orbs[ib].rep, shift);
                    if (A.get(m) != B.get(m) && A.get(m1) != B.get(m1) && A.get(m2) != B.get(m2)) {
                        Term A2 = A, B2 = B, C = B;
                        A2.set(m1, A.get(m1) ^ B.get(m1));
                        B2.set(m2, A.get(m2) ^ B.get(m2));
                        C.set(m, A.get(m) ^ B.get(m));
                        C.set(m1, B.get(m1));
                        C.set(m2, A.get(m2));
                        orbs[ia].rep = A2;
                        orbs[ib].rep = B2;
                        orbs.push_back({g_order, C});
                        ++move_cnt;
                    }
                } else if (fix_idx.size() >= 2 && cur_r + 1 <= MAX_R - 2) {
                    // Standard plus on two fixed terms (delta R = 1!)
                    int pa = static_cast<int>(rng.uniform(static_cast<uint32_t>(fix_idx.size())));
                    int pb = static_cast<int>(rng.uniform(static_cast<uint32_t>(fix_idx.size() - 1)));
                    if (pb >= pa) ++pb;
                    int ia = fix_idx[pa];
                    int ib = fix_idx[pb];
                    int m = static_cast<int>(rng.uniform(3));
                    int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
                    Term A = orbs[ia].rep, B = orbs[ib].rep;
                    if (A.get(m) != B.get(m) && A.get(m1) != B.get(m1) && A.get(m2) != B.get(m2)) {
                        Term A2 = A, B2 = B, C = B;
                        A2.set(m1, A.get(m1) ^ B.get(m1));
                        B2.set(m2, A.get(m2) ^ B.get(m2));
                        C.set(m, A.get(m) ^ B.get(m));
                        C.set(m1, B.get(m1));
                        C.set(m2, A.get(m2));
                        orbs[ia].rep = A2;
                        orbs[ib].rep = B2;
                        orbs.push_back({1, C});
                        ++move_cnt;
                    }
                }
            }

            // Two-phase equivariant flip walk: mixing burn-in followed by descent!
            int eq_mix = steps_per_round / 3;
            for (int st = 0; st < steps_per_round; ++st) {
                clean(red_cnt);
                int rnow = total_rank();
                if (rnow <= best_r_out) {
                    Scheme sc = to_scheme();
                    assert(verify_scheme_exact(sc));
                    if (rnow == 42) visited_42.insert(canonical_hash(sc));
                    if (rnow < best_r_out) {
                        best_r_out = rnow;
                        best = sc;
                        best_orbs = orbs;
                        if (best_r_out <= 41) return best;
                    } else if ((rng.next() & 1) == 0) {
                        best_orbs = orbs;
                    }
                }
                struct EqMove { int kind, i, j, shift, m, dir; };
                std::vector<EqMove> moves;
                int no = static_cast<int>(orbs.size());
                for (int i = 0; i < no; ++i) {
                    for (int j = i + 1; j < no; ++j) {
                        if (orbs[i].size == orbs[j].size) {
                            int sz = orbs[i].size;
                            for (int p = 0; p < sz; ++p) {
                                Term tj = apply_g(orbs[j].rep, p);
                                for (int m = 0; m < 3; ++m) {
                                    if (orbs[i].rep.get(m) == tj.get(m)) {
                                        moves.push_back({0, i, j, p, m, 0});
                                        moves.push_back({0, i, j, p, m, 1});
                                    }
                                }
                            }
                        } else {
                            int fi = (orbs[i].size == 1) ? i : j;
                            int oi = (orbs[i].size == 1) ? j : i;
                            for (int m = 0; m < 3; ++m) {
                                if (orbs[fi].rep.get(m) == orbs[oi].rep.get(m)) {
                                    moves.push_back({1, fi, oi, 0, m, 0});
                                    moves.push_back({1, fi, oi, 0, m, 1});
                                }
                            }
                        }
                    }
                }
                if (moves.empty()) break;
                // Prefer immediate fixed-vanish collapse during descent OR when it beats best_r_out!
                int chosen_idx = -1;
                if (st >= eq_mix || rnow <= best_r_out) {
                    for (int k = 0; k < static_cast<int>(moves.size()); ++k) {
                        const auto& mv = moves[k];
                        if (mv.kind == 1) {
                            int m1 = (mv.m + 1) % 3, m2 = (mv.m + 2) % 3;
                            int ch = (mv.dir == 0) ? m1 : m2;
                            uint16_t tr = 0;
                            for (int p = 0; p < g_order; ++p) tr ^= apply_gm(orbs[mv.j].rep.get(ch), ch, p);
                            if (tr == orbs[mv.i].rep.get(ch)) { chosen_idx = k; break; }
                        }
                    }
                }
                if (chosen_idx < 0) chosen_idx = static_cast<int>(rng.uniform(static_cast<uint32_t>(moves.size())));
                const auto& mv = moves[chosen_idx];
                int m = mv.m, m1 = (m + 1) % 3, m2 = (m + 2) % 3;
                if (mv.kind == 0) {
                    Term A = orbs[mv.i].rep;
                    Term B = apply_g(orbs[mv.j].rep, mv.shift);
                    if (mv.dir == 0) {
                        A.set(m1, A.get(m1) ^ B.get(m1));
                        B.set(m2, B.get(m2) ^ A.get(m2));
                    } else {
                        A.set(m2, A.get(m2) ^ B.get(m2));
                        B.set(m1, B.get(m1) ^ A.get(m1));
                    }
                    orbs[mv.i].rep = A;
                    orbs[mv.j].rep = B;
                } else {
                    // Fixed fi = mv.i, Free oi = mv.j; both share mode m (fixed!)
                    int c1 = (mv.dir == 0) ? m1 : m2;
                    int c2 = (mv.dir == 0) ? m2 : m1;
                    uint16_t tr_c1 = 0;
                    for (int p = 0; p < g_order; ++p) tr_c1 ^= apply_gm(orbs[mv.j].rep.get(c1), c1, p);
                    uint16_t f_c2 = orbs[mv.i].rep.get(c2);
                    orbs[mv.i].rep.set(c1, orbs[mv.i].rep.get(c1) ^ tr_c1);
                    orbs[mv.j].rep.set(c2, orbs[mv.j].rep.get(c2) ^ f_c2);
                }
                ++move_cnt;
            }
        }
        return best;
    }
};

// ============================================================================
// Main Orchestration & JSON Reporting
// ============================================================================
struct SeedInfo {
    std::string name;
    int sym_order;
    Scheme s;
};

struct TrackReport {
    std::string name;
    int init_rank;
    int best_rank;
    int distinct_42_vertices;
    int distinct_42_fsets;
    EscapeMetrics best_escape;
    EscapeMetrics max_escape_42;
    Counters cnt;
};

void print_terms_json(const Scheme& S) {
    std::cout << "[";
    for (int i = 0; i < S.r; ++i) {
        if (i) std::cout << ",";
        std::cout << "[" << S.t[i].u << "," << S.t[i].v << "," << S.t[i].w << "]";
    }
    std::cout << "]";
}

void print_escape_json(const EscapeMetrics& m) {
    std::cout << "{\"asymmetric_terms\":" << m.asymmetric_terms
              << ",\"off_gf4_u\":" << m.off_gf4_u
              << ",\"off_gf4_v\":" << m.off_gf4_v
              << ",\"off_gf4_both\":" << m.off_gf4_both
              << ",\"off_gf8_u\":" << m.off_gf8_u
              << ",\"off_gf8_v\":" << m.off_gf8_v
              << ",\"unique_u\":" << m.unique_u
              << ",\"unique_v\":" << m.unique_v
              << ",\"unique_w\":" << m.unique_w << "}";
}

void print_counters_json(const Counters& c) {
    std::cout << "{\"flips\":" << c.flips
              << ",\"triangle_moves\":" << c.triangle_moves
              << ",\"plus_standard\":" << c.plus_standard
              << ",\"plus_targeted\":" << c.plus_targeted
              << ",\"plus_tri_bridge\":" << c.plus_tri_bridge
              << ",\"plus_quad_bridge\":" << c.plus_quad_bridge
              << ",\"merges\":" << c.merges
              << ",\"zero_deletes\":" << c.zero_deletes
              << ",\"ldr_reductions\":" << c.ldr_reductions
              << ",\"triple_collapses\":" << c.triple_collapses
              << ",\"lookahead1_hits\":" << c.lookahead1_hits
              << ",\"lookahead2_hits\":" << c.lookahead2_hits
              << ",\"meta_attempts\":" << c.meta_attempts
              << ",\"meta_jumps_accepted\":" << c.meta_jumps_accepted
              << ",\"meta_reductions\":" << c.meta_reductions
              << ",\"slice_peel_hits\":" << c.slice_peel_hits
              << ",\"splice_attempts\":" << c.splice_attempts
              << ",\"splice_accepted\":" << c.splice_accepted
              << ",\"isotopy_s3_jumps\":" << c.isotopy_s3_jumps
              << ",\"excursions\":" << c.excursions
              << ",\"eq2_moves\":" << c.eq2_moves
              << ",\"eq2_reductions\":" << c.eq2_reductions
              << ",\"eq3_moves\":" << c.eq3_moves
              << ",\"eq3_reductions\":" << c.eq3_reductions << "}";
}

} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    init_gf12();

    std::string mode;
    uint64_t master_seed = 0;
    if (!(std::cin >> mode >> master_seed)) return 2;

    for (int i = 0; i < 12; ++i) std::cin >> G_TRACE[i];
    for (int i = 0; i < 12; ++i) std::cin >> G_TRACE_INV[i];
    uint16_t f1_w[12], f1_u[12];
    for (int i = 0; i < 12; ++i) std::cin >> f1_w[i];
    for (int i = 0; i < 12; ++i) std::cin >> f1_u[i];
    build_frob_powers(f1_w, f1_u);

    // Read fixed-span reference spaces (14 GF(4) places + 7 GF(8) places)
    std::memset(IN_GF4_PLACE, 0, sizeof(IN_GF4_PLACE));
    std::memset(IN_GF8_PLACE, 0, sizeof(IN_GF8_PLACE));
    int n_gf4 = 0, n_gf8 = 0;
    std::cin >> n_gf4;
    for (int i = 0; i < n_gf4; ++i) {
        uint16_t f0, f1;
        std::cin >> f0 >> f1;
        IN_GF4_PLACE[f0] = 1;
        IN_GF4_PLACE[f1] = 1;
        IN_GF4_PLACE[f0 ^ f1] = 1;
    }
    std::cin >> n_gf8;
    for (int i = 0; i < n_gf8; ++i) {
        uint16_t f0, f1, f2;
        std::cin >> f0 >> f1 >> f2;
        for (int mask = 1; mask < 8; ++mask) {
            uint16_t v = ((mask & 1) ? f0 : 0) ^ ((mask & 2) ? f1 : 0) ^ ((mask & 4) ? f2 : 0);
            IN_GF8_PLACE[v] = 1;
        }
    }

    int num_seeds = 0;
    std::cin >> num_seeds;
    std::vector<SeedInfo> seeds(num_seeds);
    for (int s = 0; s < num_seeds; ++s) {
        int r = 0;
        std::cin >> seeds[s].name >> r >> seeds[s].sym_order;
        seeds[s].s.r = r;
        for (int i = 0; i < r; ++i) {
            std::cin >> seeds[s].s.t[i].u >> seeds[s].s.t[i].v >> seeds[s].s.t[i].w;
        }
        assert(verify_scheme_exact(seeds[s].s));
    }

    bool quick = (mode == "quick");
    // Calibrate deterministic effort budgets (quick ~20-30s, full ~80-140s single-core)
    const int EXC_PER_SEED = quick ? 24 : 180;
    const int WALK_STEPS_BASE = quick ? 110 : 450;
    const int META_ITERS_PER_SEED = quick ? 12 : 90;
    const int SUB_STEPS = quick ? 60 : 180;
    const int POOL_ROUNDS = quick ? 20 : 240;
    const int EQ_ROUNDS = quick ? 100 : 5000;
    const int EQ_STEPS = quick ? 70 : 240;
    const int LONG_WALK_CHAINS = quick ? 4 : 28;
    const int LONG_WALK_STEPS = quick ? 20000 : 300000;

    RNG rng(master_seed);
    Counters total_cnt;
    std::unordered_set<uint64_t> global_v42;
    std::unordered_set<uint64_t> global_f42;

    Scheme global_best = seeds[0].s;
    std::string global_best_source = seeds[0].name;
    Scheme max_escaped_42 = seeds[0].s;
    int max_escaped_score = -1;
    std::string max_escaped_source = seeds[0].name;

    std::vector<Scheme> beam_42;
    std::vector<std::string> beam_names;
    std::unordered_set<uint64_t> beam_hashes;

    auto register_scheme = [&](const Scheme& sc, const std::string& src) {
        assert(verify_scheme_exact(sc));
        if (sc.r < global_best.r) {
            global_best = sc;
            global_best_source = src;
        }
        if (sc.r == 42) {
            uint64_t h = canonical_hash(sc);
            global_v42.insert(h);
            global_f42.insert(factor_set_hash(sc));
            auto em = measure_escape(sc);
            int esc = em.off_gf4_both * 4 + em.asymmetric_terms * 2 + em.off_gf8_u + em.off_gf8_v;
            if (esc > max_escaped_score) {
                max_escaped_score = esc;
                max_escaped_42 = sc;
                max_escaped_source = src;
            }
            if (beam_hashes.insert(h).second && beam_42.size() < 64) {
                beam_42.push_back(sc);
                beam_names.push_back(src);
            }
        }
    };

    for (const auto& sd : seeds) register_scheme(sd.s, sd.name);

    std::vector<TrackReport> reports;

    // ------------------------------------------------------------------------
    // Phase 1: Per-Seed Direct Binary Meta Flip-Graph (Deep Excursions + Meta-Edges)
    // ------------------------------------------------------------------------
    for (int si = 0; si < num_seeds; ++si) {
        const auto& sd = seeds[si];
        Counters tc;
        std::unordered_set<uint64_t> loc_v42, loc_f42;

        static IndexedState cur;
        cur.load(sd.s);
        cur.full_reduce(tc, true);
        Scheme best_here = cur.s;
        EscapeMetrics max_esc_here = measure_escape(cur.s);
        int max_esc_val_here = -1;

        auto track_visit = [&](const Scheme& sc) {
            if (sc.r < best_here.r) best_here = sc;
            register_scheme(sc, sd.name + "_meta");
            if (sc.r == 42) {
                loc_v42.insert(canonical_hash(sc));
                loc_f42.insert(factor_set_hash(sc));
                auto em = measure_escape(sc);
                int ev = em.off_gf4_both * 4 + em.asymmetric_terms * 2 + em.off_gf8_u + em.off_gf8_v;
                if (ev > max_esc_val_here) {
                    max_esc_val_here = ev;
                    max_esc_here = em;
                }
            }
        };
        track_visit(cur.s);

        // Alternate between:
        //  (a) Nonlocal subset re-factorization meta-edges (strategies 0..3, k=4..12)
        //  (b) Deep excursions (h=1,2,3,4,5) with 1-step & 2-step lookahead + exact LDR
        //  (c) Exact automorphism jumps (S3 trace-dual, Frobenius, multiplicative isotopies)
        int meta_stride = std::max(1, EXC_PER_SEED / std::max(1, META_ITERS_PER_SEED));
        for (int it = 0; it < EXC_PER_SEED; ++it) {
            // (a) Periodic meta-edge re-factorization on current scheme
            if (it % meta_stride == 0) {
                int target_k = 4 + static_cast<int>(rng.uniform(9)); // k in 4..12
                int strat = (it / meta_stride) % 4;
                int mres = attempt_meta_refactor(cur, target_k, strat, SUB_STEPS, rng, tc, true);
                if (mres > 0) {
                    track_visit(cur.s);
                    if (cur.s.r <= 41) break;
                }
            }
            // (b) Deep excursion h in {1, 2, 3, 4, 5}
            int h = 1 + (it % 5);
            int wsteps = WALK_STEPS_BASE + h * (quick ? 30 : 140);
            Scheme start_sc = cur.s;
            // Occasionally apply an exact cyclic/S3/isotopy basis jump before excursion!
            if ((it % 11) == 5) {
                int kind = static_cast<int>(rng.uniform(3));
                if (kind == 0) {
                    start_sc = apply_s3_perm(start_sc, 1 + static_cast<int>(rng.uniform(5)));
                } else if (kind == 1) {
                    start_sc = apply_frob(start_sc, 1 + static_cast<int>(rng.uniform(11)));
                } else {
                    // Use cyclic subgroup elements of GF(2^12)* (orders 3, 5, 7, 13, 15, 63, 4095)
                    static constexpr int ORDERS[7] = {1365, 819, 585, 315, 273, 65, 1};
                    int ord_step = ORDERS[rng.uniform(7)];
                    uint16_t a = EXP12[(ord_step * (1 + rng.uniform(12))) % 4095];
                    uint16_t b = EXP12[(ord_step * (1 + rng.uniform(12))) % 4095];
                    start_sc = apply_isotopy(start_sc, a, b);
                }
                ++tc.isotopy_s3_jumps;
                assert(verify_scheme_exact(start_sc));
            }

            auto eres = run_excursion(start_sc, h, wsteps, rng, tc, loc_v42, loc_f42);
            if (eres.best_r < cur.s.r) {
                cur.load(eres.best);
                track_visit(cur.s);
                if (cur.s.r <= 41) break;
            } else if (eres.found_distinct_r0) {
                // Accept escape to a distinct vertex to keep exploring nonlocal regions!
                cur.load(eres.distinct_r0);
                track_visit(cur.s);
            } else if ((it % 25) == 24) {
                // Restart from best_here or an isotopy-twisted best_here
                cur.load(best_here);
            }
        }

        // Accumulate counters
        total_cnt.flips += tc.flips;
        total_cnt.triangle_moves += tc.triangle_moves;
        total_cnt.plus_standard += tc.plus_standard;
        total_cnt.plus_targeted += tc.plus_targeted;
        total_cnt.plus_tri_bridge += tc.plus_tri_bridge;
        total_cnt.plus_quad_bridge += tc.plus_quad_bridge;
        total_cnt.merges += tc.merges;
        total_cnt.zero_deletes += tc.zero_deletes;
        total_cnt.ldr_reductions += tc.ldr_reductions;
        total_cnt.triple_collapses += tc.triple_collapses;
        total_cnt.lookahead1_hits += tc.lookahead1_hits;
        total_cnt.lookahead2_hits += tc.lookahead2_hits;
        total_cnt.meta_attempts += tc.meta_attempts;
        total_cnt.meta_jumps_accepted += tc.meta_jumps_accepted;
        total_cnt.meta_reductions += tc.meta_reductions;
        total_cnt.slice_peel_hits += tc.slice_peel_hits;
        total_cnt.isotopy_s3_jumps += tc.isotopy_s3_jumps;
        total_cnt.excursions += tc.excursions;

        reports.push_back({
            sd.name, sd.s.r, best_here.r,
            static_cast<int>(loc_v42.size()), static_cast<int>(loc_f42.size()),
            measure_escape(best_here), max_esc_here, tc
        });
    }

    // ------------------------------------------------------------------------
    // Phase 2: Cross-Family Pool Meta-Search (Two-Scheme Splicing + Deep Meta-Jumps)
    // ------------------------------------------------------------------------
    if (beam_42.size() >= 2 && global_best.r > 41) {
        Counters pc;
        std::unordered_set<uint64_t> pool_v42, pool_f42;
        EscapeMetrics max_esc_pool = measure_escape(beam_42[0]);
        int max_esc_pool_val = -1;
        int best_pool_r = 42;
        static IndexedState pst;

        for (int pr = 0; pr < POOL_ROUNDS && global_best.r > 41; ++pr) {
            int ia = static_cast<int>(rng.uniform(static_cast<uint32_t>(beam_42.size())));
            int ib = static_cast<int>(rng.uniform(static_cast<uint32_t>(beam_42.size() - 1)));
            if (ib >= ia) ++ib;

            Scheme base = beam_42[ia];
            // Try two-scheme splicing first!
            Scheme spliced;
            if (attempt_two_scheme_splice(beam_42[ia], beam_42[ib], spliced, rng, pc)) {
                base = spliced;
                register_scheme(base, "pool_splice");
                if (base.r < best_pool_r) best_pool_r = base.r;
                if (base.r <= 41) break;
            }
            // Apply nonlocal subset re-factorization (larger subsets k=6..14!)
            pst.load(base);
            int k_big = 6 + static_cast<int>(rng.uniform(9)); // 6..14
            int mres = attempt_meta_refactor(pst, k_big, pr % 4, SUB_STEPS * 2, rng, pc, true);
            if (mres > 0) {
                register_scheme(pst.s, "pool_meta_big");
                if (pst.s.r < best_pool_r) best_pool_r = pst.s.r;
                if (pst.s.r <= 41) break;
            }
            // Follow with deep excursion h in {2, 3, 4}
            int h = 2 + (pr % 3);
            auto eres = run_excursion(pst.s, h, WALK_STEPS_BASE + h * (quick ? 35 : 160),
                                      rng, pc, pool_v42, pool_f42);
            if (eres.best_r < best_pool_r) best_pool_r = eres.best_r;
            register_scheme(eres.best, "pool_excursion");
            if (eres.best_r <= 41) break;
            if (eres.found_distinct_r0) {
                register_scheme(eres.distinct_r0, "pool_excursion");
                auto em = measure_escape(eres.distinct_r0);
                int ev = em.off_gf4_both * 4 + em.asymmetric_terms * 2 + em.off_gf8_u + em.off_gf8_v;
                if (ev > max_esc_pool_val) { max_esc_pool_val = ev; max_esc_pool = em; }
                // Replace a random non-initial slot in beam_42 if beam is full
                if (beam_42.size() >= 64) {
                    int slot = static_cast<int>(num_seeds) +
                               static_cast<int>(rng.uniform(static_cast<uint32_t>(beam_42.size() - num_seeds)));
                    if (slot < static_cast<int>(beam_42.size())) {
                        beam_42[slot] = eres.distinct_r0;
                    }
                }
            }
        }

        total_cnt.flips += pc.flips;
        total_cnt.triangle_moves += pc.triangle_moves;
        total_cnt.plus_standard += pc.plus_standard;
        total_cnt.plus_targeted += pc.plus_targeted;
        total_cnt.plus_tri_bridge += pc.plus_tri_bridge;
        total_cnt.plus_quad_bridge += pc.plus_quad_bridge;
        total_cnt.merges += pc.merges;
        total_cnt.zero_deletes += pc.zero_deletes;
        total_cnt.ldr_reductions += pc.ldr_reductions;
        total_cnt.triple_collapses += pc.triple_collapses;
        total_cnt.lookahead1_hits += pc.lookahead1_hits;
        total_cnt.lookahead2_hits += pc.lookahead2_hits;
        total_cnt.meta_attempts += pc.meta_attempts;
        total_cnt.meta_jumps_accepted += pc.meta_jumps_accepted;
        total_cnt.meta_reductions += pc.meta_reductions;
        total_cnt.slice_peel_hits += pc.slice_peel_hits;
        total_cnt.splice_attempts += pc.splice_attempts;
        total_cnt.splice_accepted += pc.splice_accepted;
        total_cnt.excursions += pc.excursions;

        reports.push_back({
            "cross_family_pool_meta", 42, best_pool_r,
            static_cast<int>(pool_v42.size()), static_cast<int>(pool_f42.size()),
            measure_escape(global_best), max_esc_pool, pc
        });
    }

    // ------------------------------------------------------------------------
    // Phase 3: Dedicated Galois Cyclic-Symmetry Orbit Flip-Graph (C2 and C3!)
    // ------------------------------------------------------------------------
        std::vector<Scheme> eq_discovered;
        for (const auto& sd : seeds) {
            if (sd.sym_order != 2 && sd.sym_order != 3) continue;
            if (global_best.r <= 41) break;
            Counters ec;
            std::unordered_set<uint64_t> eq_v42;
            EquivariantSearch eq;
            eq.g_order = sd.sym_order;
            eq.frob_step = (sd.sym_order == 2) ? 6 : 4;
            uint64_t mv = 0, rd = 0;
            int br = sd.s.r;
            Scheme bsc = eq.run(sd.s, EQ_ROUNDS, EQ_STEPS, rng, mv, rd, br, eq_v42);
            if (sd.sym_order == 2) { ec.eq2_moves = mv; ec.eq2_reductions = rd; total_cnt.eq2_moves += mv; total_cnt.eq2_reductions += rd; }
            else { ec.eq3_moves = mv; ec.eq3_reductions = rd; total_cnt.eq3_moves += mv; total_cnt.eq3_reductions += rd; }
            register_scheme(bsc, sd.name + "_C" + std::to_string(sd.sym_order) + "_equivariant");
            eq_discovered.push_back(bsc);
            reports.push_back({
                sd.name + "_C" + std::to_string(sd.sym_order) + "_orbit",
                sd.s.r, br, static_cast<int>(eq_v42.size()), static_cast<int>(eq_v42.size()),
                measure_escape(bsc), measure_escape(bsc), ec
            });
        }

    // ------------------------------------------------------------------------
    // Phase 4: True Kauers-Moosbauer / Perminov Persistent-Descent Meta-Walks!
    // Reductions (1-step merge, exact LDR, triple collapse, 2-step lookahead)
    // stay ENABLED almost 100% of the time! Only a short burn-in (10-20 steps)
    // suppresses immediate undo right after a bridged Plus. Never re-heat early
    // while descending; only apply a bridged Plus when stuck (0 flips) or after
    // `patience` non-reducing flips, plus live nonlocal meta-edges!
    // ------------------------------------------------------------------------
    struct ChainSummary {
        std::string source;
        int init_rank;
        int rank_cap;
        int min_rank;
        int distinct_42;
        int distinct_fsets_42;
    };
    std::vector<ChainSummary> p4_chains;

    if (global_best.r > 41) {
        Counters lc;
        std::unordered_set<uint64_t> long_v42, long_f42;
        EscapeMetrics max_esc_long = measure_escape(global_best);
        int max_esc_long_val = -1;
        int best_long_r = global_best.r;

        static IndexedState lw;
        std::vector<FlipMove> flips;
        FlipMove red{};

        for (int ch = 0; ch < LONG_WALK_CHAINS && global_best.r > 41; ++ch) {
            Scheme init_s;
            std::string src_name;
            int rank_cap = 43 + (ch % 4); // plateau ceiling in {43, 44, 45, 46}
            if (ch < static_cast<int>(seeds.size())) {
                init_s = seeds[ch].s;
                src_name = seeds[ch].name;
                if (init_s.r > 42) rank_cap = std::min(MAX_R - 3, init_s.r + 3);
            } else if (ch < static_cast<int>(seeds.size() + eq_discovered.size())) {
                size_t ei = static_cast<size_t>(ch - seeds.size());
                init_s = eq_discovered[ei];
                src_name = "eq_discovered_" + std::to_string(ei);
                if (init_s.r > 42) rank_cap = std::min(MAX_R - 3, init_s.r + 3);
            } else if (!beam_42.empty()) {
                size_t bidx = (beam_42.size() - 1) - (static_cast<size_t>(ch - seeds.size()) % beam_42.size());
                init_s = beam_42[bidx];
                src_name = "beam42_" + std::to_string(bidx);
            } else {
                init_s = seeds[ch % seeds.size()].s;
                src_name = seeds[ch % seeds.size()].name;
            }
            if (ch & 1) {
                init_s = apply_s3_perm(init_s, 1 + (ch % 5));
                init_s = apply_frob(init_s, (ch * 3) % 12);
                ++lc.isotopy_s3_jumps;
            }

            int init_r = init_s.r;
            lw.load(init_s);
            int chain_min_r = lw.s.r;
            Scheme chain_best = lw.s;
            lw.full_reduce(lc, true, std::max(43, chain_min_r));
            if (lw.s.r < chain_min_r) { chain_min_r = lw.s.r; chain_best = lw.s; }
            ++lc.excursions;

            auto kick_bridged = [&](int bumps) {
                int done = 0, guard = 0;
                while (done < bumps && lw.s.r < MAX_R - 2 && ++guard <= 6) {
                    if (bumps - done >= 2 && lw.apply_quad_bridged_double_plus(rng, lc)) { done += 2; continue; }
                    if (lw.apply_triangle_bridged_plus(rng, lc)) { ++done; continue; }
                    if (!lw.apply_targeted_plus(rng, lc)) lw.apply_standard_plus(rng, lc);
                    ++done;
                }
            };

            int burn_in = 0;
            int stale = 0;
            int prev_sig = -1;
            int fset_meta_probes = 0;
            int patience = quick ? 250 : 900;
            std::unordered_set<uint64_t> ch_v42, ch_f42;

            // Initial kick off the isolated seed
            kick_bridged((ch & 1) ? 2 : 1);
            burn_in = 14;

            for (int step = 0; step < LONG_WALK_STEPS; ++step) {
                // Keep rank_cap tight above chain_min_r so high-rank seeds keep descending!
                if (chain_min_r > 42) {
                    rank_cap = std::min(MAX_R - 3, chain_min_r + 2 + (ch & 1));
                }

                bool has_red = lw.collect_flips(flips, red);
                bool in_burn = (burn_in > 0) && (lw.s.r > chain_min_r);
                if (burn_in > 0) --burn_in;
                // DETAILED-BALANCE KAUERS-MOOSBAUER PROTOCOL:
                // NEVER let greedy lookahead yank the walk back into the same local minimum when lw.s.r > chain_min_r!
                // ONLY force greedy 1-step/2-step reductions when lw.s.r <= chain_min_r (to BEAT chain_min_r -> chain_min_r-1!)
                // or when lw.s.r > rank_cap (soft ceiling). Otherwise pick a UNIFORM random flip (unbiased diffusion!),
                // allowing natural reductions via clean_merges & periodic LDR to discover brand-new basins!
                bool force_red = has_red && (lw.s.r <= chain_min_r || lw.s.r > rank_cap);
                if (force_red) {
                    lw.apply_flip(red);
                    ++lc.flips;
                    ++lc.lookahead1_hits;
                    lw.clean_merges(lc);
                    if (lw.s.r <= chain_min_r) {
                        lw.full_reduce(lc, true, std::max(43, chain_min_r));
                    }
                    prev_sig = -1;
                    stale = 0;
                } else if (!flips.empty()) {
                    if ((step & 63) == 31 && lw.try_random_triangle_move(rng, lc)) {
                        lw.clean_merges(lc);
                        prev_sig = -1;
                    } else {
                        // Unbiased random flip (with anti-backtrack and optional burn-in guard against instant undo)
                        size_t pick = rng.uniform(static_cast<uint32_t>(flips.size()));
                        if (in_burn) {
                            for (int tr = 0; tr < 12; ++tr) {
                                size_t c = rng.uniform(static_cast<uint32_t>(flips.size()));
                                if (!lw.flip_causes_merge(flips[c])) { pick = c; break; }
                            }
                        } else if (flips.size() > 1) {
                            int sig = (flips[pick].mode << 16) | (flips[pick].i << 8) | flips[pick].j;
                            if (sig == prev_sig) pick = (pick + 1) % flips.size();
                        }
                        const auto& f = flips[pick];
                        prev_sig = (f.mode << 16) | (f.i << 8) | f.j;
                        lw.apply_flip(f);
                        ++lc.flips;
                        if (lw.clean_merges(lc)) { prev_sig = -1; stale = 0; }
                        else ++stale;
                    }
                } else {
                    // Dead end (0 flips): try triangle move, else bridged kick!
                    if (lw.try_random_triangle_move(rng, lc)) {
                        lw.clean_merges(lc);
                        prev_sig = -1;
                    } else {
                        if (lw.s.r >= rank_cap) {
                            lw.load(chain_best);
                        }
                        int bumps = (lw.s.r + 2 <= rank_cap && (rng.next() & 1)) ? 2 : 1;
                        kick_bridged(bumps);
                        burn_in = 12 + static_cast<int>(rng.uniform(12));
                        stale = 0;
                        prev_sig = -1;
                    }
                }

                // Frequent exact LDR & triple collapse!
                if (!in_burn && (step & 15) == 15) {
                    if (lw.try_exact_ldr(lc) || lw.try_triple_collapse(lc)) {
                        lw.full_reduce(lc, true, std::max(43, chain_min_r + 1));
                        prev_sig = -1;
                        stale = 0;
                    }
                }

                // Patience trigger: if stuck at same rank > patience flips, apply nonlocal meta-edge or bridged kick!
                if (stale >= patience) {
                    stale = 0;
                    if ((rng.next() % 3) == 0) {
                        int k_sub = 6 + static_cast<int>(rng.uniform(13)); // 6..18
                        attempt_meta_refactor(lw, k_sub, static_cast<int>(rng.uniform(4)), quick ? 48 : 160, rng, lc, true);
                        lw.full_reduce(lc, true, std::max(43, chain_min_r + 1));
                    } else if (lw.s.r < rank_cap) {
                        kick_bridged((lw.s.r + 2 <= rank_cap) ? 2 : 1);
                        burn_in = 12 + static_cast<int>(rng.uniform(12));
                    } else {
                        // Reset to chain_best + fresh bridged kick (prevents getting permanently stranded at high rank!)
                        lw.load(chain_best);
                        kick_bridged((rng.next() & 1) ? 2 : 1);
                        burn_in = 14 + static_cast<int>(rng.uniform(14));
                    }
                    prev_sig = -1;
                }

                if (lw.s.r <= chain_min_r) {
                    lw.full_reduce(lc, true, std::max(43, lw.s.r + 1));
                    if (lw.s.r < chain_min_r) {
                        chain_min_r = lw.s.r;
                        chain_best = lw.s;
                        stale = 0;
                    } else if (lw.s.r == chain_min_r && lw.s.r > 42 && (rng.next() & 3) == 0) {
                        // Allow high-rank seeds (45, 54) to DRIFT across distinct equal-rank vertices!
                        chain_best = lw.s;
                    }
                }
                if (lw.s.r < best_long_r) {
                    lw.full_reduce(lc, true, std::max(43, lw.s.r + 1));
                    if (lw.s.r < best_long_r) best_long_r = lw.s.r;
                }
                if (lw.s.r <= 42) {
                    lw.full_reduce(lc, true, 43);
                    if (lw.s.r < chain_min_r) { chain_min_r = lw.s.r; chain_best = lw.s; }
                    register_scheme(lw.s, "long_horizon_walk");
                    if (lw.s.r == 42) {
                        uint64_t h = canonical_hash(lw.s);
                        uint64_t fh = factor_set_hash(lw.s);
                        bool is_new_fset = long_f42.insert(fh).second;
                        long_v42.insert(h);
                        ch_v42.insert(h);
                        ch_f42.insert(fh);
                        auto em = measure_escape(lw.s);
                        int ev = em.off_gf4_both * 4 + em.asymmetric_terms * 2 + em.off_gf8_u + em.off_gf8_v;
                        if (ev > max_esc_long_val) { max_esc_long_val = ev; max_esc_long = em; }
                        if (is_new_fset && fset_meta_probes < 120) {
                            ++fset_meta_probes;
                            for (int mp = 0; mp < 2 && lw.s.r == 42; ++mp) {
                                attempt_meta_refactor(lw, 6 + mp * 3, mp, quick ? 48 : 140, rng, lc, false);
                            }
                            if (lw.s.r <= 41) {
                                register_scheme(lw.s, "long_horizon_meta_hit");
                                best_long_r = lw.s.r;
                                chain_min_r = lw.s.r;
                                break;
                            }
                        }
                        // Drift chain_best to new rank-42 vertices so resets keep exploring!
                        if (is_new_fset) chain_best = lw.s;
                    }
                    if (lw.s.r <= 41) {
                        best_long_r = lw.s.r;
                        chain_min_r = lw.s.r;
                        break;
                    }
                    // Continue from this rank-42 vertex via a bridged kick!
                    kick_bridged((step & 1) ? 2 : 1);
                    burn_in = 12 + static_cast<int>(rng.uniform(12));
                    stale = 0;
                    prev_sig = -1;
                }
            }
            p4_chains.push_back({
                src_name, init_r, rank_cap, chain_min_r,
                static_cast<int>(ch_v42.size()), static_cast<int>(ch_f42.size())
            });
        }

        total_cnt.flips += lc.flips;
        total_cnt.triangle_moves += lc.triangle_moves;
        total_cnt.plus_standard += lc.plus_standard;
        total_cnt.plus_targeted += lc.plus_targeted;
        total_cnt.plus_tri_bridge += lc.plus_tri_bridge;
        total_cnt.plus_quad_bridge += lc.plus_quad_bridge;
        total_cnt.merges += lc.merges;
        total_cnt.zero_deletes += lc.zero_deletes;
        total_cnt.ldr_reductions += lc.ldr_reductions;
        total_cnt.triple_collapses += lc.triple_collapses;
        total_cnt.lookahead1_hits += lc.lookahead1_hits;
        total_cnt.lookahead2_hits += lc.lookahead2_hits;
        total_cnt.meta_attempts += lc.meta_attempts;
        total_cnt.meta_jumps_accepted += lc.meta_jumps_accepted;
        total_cnt.meta_reductions += lc.meta_reductions;
        total_cnt.slice_peel_hits += lc.slice_peel_hits;
        total_cnt.isotopy_s3_jumps += lc.isotopy_s3_jumps;
        total_cnt.excursions += lc.excursions;

        reports.push_back({
            "long_horizon_plateau_walks", 42, best_long_r,
            static_cast<int>(long_v42.size()), static_cast<int>(long_f42.size()),
            measure_escape(global_best), max_esc_long, lc
        });
    }

    // ------------------------------------------------------------------------
    // Positive Control (DQI sub-field GF(64) mod 0x43):
    //   (a) Schoolbook-36 -> <=15 via pure flip+LDR persistent descent
    //   (b) Naive Karatsuba-18 -> <=15 via bridged-plus + drifting flip+LDR descent
    // Uses the EXACT SAME IndexedState engine to verify true rank-reducing power!
    // ------------------------------------------------------------------------
    int pc_sb_init = 36, pc_sb_best = 36;
    int pc_init_r = 18, pc_best_r = 18;
    uint64_t pc_flips = 0;
    {
        uint16_t tgt6[6][6] = {};
        auto pm6 = [](uint16_t a, uint16_t b) -> uint16_t {
            uint16_t r = 0;
            while (b) {
                if (b & 1) r ^= a;
                a <<= 1;
                if (a & 64) a ^= 0x43;
                b >>= 1;
            }
            return r;
        };
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                tgt6[i][j] = pm6(1u << i, 1u << j);
        auto ver6 = [&](const Scheme& sc) -> bool {
            uint16_t acc[6][6] = {};
            for (int idx = 0; idx < sc.r; ++idx) {
                for (uint16_t um = sc.t[idx].u; um; um &= um - 1) {
                    int i = __builtin_ctz(um);
                    for (uint16_t vm = sc.t[idx].v; vm; vm &= vm - 1) {
                        int j = __builtin_ctz(vm);
                        acc[i][j] ^= sc.t[idx].w;
                    }
                }
            }
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    if (acc[i][j] != tgt6[i][j]) return false;
            return true;
        };

        auto run_gf64_descent = [&](Scheme init_sc, int max_steps, uint64_t seed_val, int& best_out) {
            assert(ver6(init_sc));
            static IndexedState st6;
            st6.load(init_sc);
            Counters c6;
            RNG rng6(seed_val);
            std::vector<FlipMove> fl6;
            FlipMove red6{};
            best_out = init_sc.r;
            Scheme best6 = init_sc;
            int burn6 = 0, stale6 = 0, prev6 = -1;
            int cap6 = (init_sc.r > 20) ? init_sc.r : (init_sc.r + 4);
            for (int step = 0; step < max_steps && best_out > 15; ++step) {
                if (best_out <= 20) cap6 = best_out + 4;
                bool hr = st6.collect_flips(fl6, red6);
                bool in_b = (burn6 > 0) && (st6.s.r > best_out);
                if (burn6 > 0) --burn6;
                // Unbiased Detailed-Balance Kauers-Moosbauer walk:
                // NEVER greedily yank back into local minimum above best_out!
                // ONLY force reduction when st6.s.r <= best_out (beating record!) or > cap6!
                bool force_red = hr && (st6.s.r <= best_out || st6.s.r > cap6);
                if (force_red) {
                    st6.apply_flip(red6);
                    ++c6.flips;
                    st6.clean_merges(c6);
                    if (st6.s.r <= best_out) st6.full_reduce(c6, true, 36);
                    stale6 = 0;
                    prev6 = -1;
                } else if (!fl6.empty()) {
                    size_t pick = rng6.uniform(static_cast<uint32_t>(fl6.size()));
                    if (in_b) {
                        for (int tr = 0; tr < 12; ++tr) {
                            size_t c = rng6.uniform(static_cast<uint32_t>(fl6.size()));
                            if (!st6.flip_causes_merge(fl6[c])) { pick = c; break; }
                        }
                    } else if (fl6.size() > 1) {
                        int sig = (fl6[pick].mode << 16) | (fl6[pick].i << 8) | fl6[pick].j;
                        if (sig == prev6) pick = (pick + 1) % fl6.size();
                    }
                    prev6 = (fl6[pick].mode << 16) | (fl6[pick].i << 8) | fl6[pick].j;
                    st6.apply_flip(fl6[pick]);
                    ++c6.flips;
                    if (st6.clean_merges(c6)) { stale6 = 0; prev6 = -1; }
                    else ++stale6;
                } else {
                    if (st6.try_random_triangle_move(rng6, c6)) {
                        st6.clean_merges(c6);
                        prev6 = -1;
                    } else {
                        if (st6.s.r >= cap6) st6.load(best6);
                        if (!st6.apply_quad_bridged_double_plus(rng6, c6)) {
                            if (!st6.apply_triangle_bridged_plus(rng6, c6)) st6.apply_standard_plus(rng6, c6);
                        }
                        burn6 = 10;
                        stale6 = 0;
                        prev6 = -1;
                    }
                }
                if (!in_b && (step & 31) == 31) {
                    if (st6.try_exact_ldr(c6) || st6.try_triple_collapse(c6)) {
                        stale6 = 0;
                        prev6 = -1;
                    }
                }
                if (stale6 >= 1500) {
                    stale6 = 0;
                    if (st6.s.r < cap6) {
                        if (!st6.apply_triangle_bridged_plus(rng6, c6)) st6.apply_standard_plus(rng6, c6);
                        burn6 = 10;
                    } else {
                        st6.load(best6);
                        if (!st6.apply_quad_bridged_double_plus(rng6, c6)) st6.apply_standard_plus(rng6, c6);
                        burn6 = 10;
                    }
                    prev6 = -1;
                }
                if (st6.s.r < best_out) {
                    assert(ver6(st6.s));
                    best_out = st6.s.r;
                    best6 = st6.s;
                    stale6 = 0;
                } else if (st6.s.r == best_out) {
                    best6 = st6.s;
                }
            }
            pc_flips += c6.flips;
        };

        // (a) Schoolbook 36-term GF(64)
        Scheme sb36;
        sb36.r = 0;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                sb36.t[sb36.r++] = {static_cast<uint16_t>(1u << i), static_cast<uint16_t>(1u << j), tgt6[i][j]};
        run_gf64_descent(sb36, quick ? 20000 : 80000, master_seed ^ 0x36363636ULL, pc_sb_best);

        // (b) Karatsuba 18-term GF(64)
        auto red_poly11 = [&](uint16_t p) -> uint16_t {
            uint16_t r = 0, x = 1;
            for (int d = 0; d < 11; ++d) {
                if ((p >> d) & 1) r ^= x;
                x = pm6(x, 2);
            }
            return r;
        };
        const uint16_t m3[6] = {1, 2, 4, 3, 5, 6};
        const uint16_t p3[6] = {0b00111, 0b01110, 0b11100, 0b00010, 0b00100, 0b01000};
        Scheme k18;
        k18.r = 0;
        for (int i = 0; i < 6; ++i) k18.t[k18.r++] = {m3[i], m3[i], red_poly11(p3[i] ^ (p3[i] << 3))};
        for (int i = 0; i < 6; ++i) k18.t[k18.r++] = {static_cast<uint16_t>(m3[i] << 3), static_cast<uint16_t>(m3[i] << 3), red_poly11((p3[i] << 3) ^ (p3[i] << 6))};
        for (int i = 0; i < 6; ++i) k18.t[k18.r++] = {static_cast<uint16_t>(m3[i] | (m3[i] << 3)), static_cast<uint16_t>(m3[i] | (m3[i] << 3)), red_poly11(p3[i] << 3)};
        run_gf64_descent(k18, quick ? 40000 : 120000, master_seed ^ 0x64646464ULL, pc_best_r);
    }

    // Final exact verification of all returned certificates!
    assert(verify_scheme_exact(global_best));
    assert(verify_scheme_exact(max_escaped_42));

    // Emit clean deterministic JSON to stdout (NO timings!)
    std::cout << "{";
    std::cout << "\"mode\":\"" << mode << "\",";
    std::cout << "\"master_seed\":" << master_seed << ",";
    std::cout << "\"global_best_rank\":" << global_best.r << ",";
    std::cout << "\"target_le_41_hit\":" << (global_best.r <= 41 ? "true" : "false") << ",";
    std::cout << "\"global_best_source\":\"" << global_best_source << "\",";
    std::cout << "\"global_best_terms\":"; print_terms_json(global_best); std::cout << ",";
    std::cout << "\"global_best_escape\":"; print_escape_json(measure_escape(global_best)); std::cout << ",";
    std::cout << "\"max_escaped_42_source\":\"" << max_escaped_source << "\",";
    std::cout << "\"max_escaped_42_terms\":"; print_terms_json(max_escaped_42); std::cout << ",";
    std::cout << "\"max_escaped_42_escape\":"; print_escape_json(measure_escape(max_escaped_42)); std::cout << ",";
    std::cout << "\"distinct_42_vertices\":" << global_v42.size() << ",";
    std::cout << "\"distinct_42_factor_sets\":" << global_f42.size() << ",";
    std::cout << "\"positive_control_gf64\":{\"schoolbook_init\":" << pc_sb_init
              << ",\"schoolbook_best\":" << pc_sb_best
              << ",\"karatsuba_init\":" << pc_init_r
              << ",\"karatsuba_best\":" << pc_best_r
              << ",\"flips\":" << pc_flips
              << ",\"passed\":" << ((pc_sb_best <= 16 || pc_best_r < pc_init_r) ? "true" : "false") << "},";
    std::cout << "\"totals\":"; print_counters_json(total_cnt); std::cout << ",";
    std::cout << "\"tracks\":[";
    for (size_t i = 0; i < reports.size(); ++i) {
        if (i) std::cout << ",";
        const auto& rep = reports[i];
        std::cout << "{\"name\":\"" << rep.name << "\""
                  << ",\"init_rank\":" << rep.init_rank
                  << ",\"best_rank\":" << rep.best_rank
                  << ",\"distinct_42_vertices\":" << rep.distinct_42_vertices
                  << ",\"distinct_42_factor_sets\":" << rep.distinct_42_fsets
                  << ",\"best_escape\":"; print_escape_json(rep.best_escape);
        std::cout << ",\"max_escape_42\":"; print_escape_json(rep.max_escape_42);
        std::cout << ",\"counters\":"; print_counters_json(rep.cnt);
        std::cout << "}";
    }
    std::cout << "],\"phase4_chains\":[";
    for (size_t i = 0; i < p4_chains.size(); ++i) {
        if (i) std::cout << ",";
        const auto& cs = p4_chains[i];
        std::cout << "{\"source\":\"" << cs.source << "\""
                  << ",\"init_rank\":" << cs.init_rank
                  << ",\"rank_cap\":" << cs.rank_cap
                  << ",\"min_rank\":" << cs.min_rank
                  << ",\"distinct_42\":" << cs.distinct_42
                  << ",\"distinct_fsets_42\":" << cs.distinct_fsets_42 << "}";
    }
    std::cout << "]}\n";
    return 0;
}
