// Ultra-fast Kauers-Moosbauer flip-graph search over GF(4) for the 6x6x6 multiplication tensor of GF(4^6) = GF(2^12)!
// Every 6-element vector over GF(4) is packed into a uint16_t (12 bits: 2 bits per GF(4) entry, 0=0, 1=1, 2=w, 3=w+1).
// Note: in GF(4), scalar multiples c*v (c in {1, 2, 3}) are collinear! Canonicalizing (u, v, w) by scaling u, v to first-nonzero-entry == 1
// (absorbing the scalar into w) collapses ALL scalar symmetries automatically and triples flip-pair density!!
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

// GF(4) multiplication table: 0=0, 1=1, 2=w, 3=w^2=w+1 (w^2 + w + 1 = 0)
static const uint8_t F4_MUL[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};
static const uint8_t F4_INV[4] = {0, 1, 3, 2};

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

// Vector of 6 elements in GF(4) packed in uint16_t (bits 2*i, 2*i+1)
static inline uint8_t vec_get(uint16_t v, int i) { return (v >> (2 * i)) & 3; }
static inline uint16_t vec_scale(uint16_t v, uint8_t c) {
    if (c == 0) return 0;
    if (c == 1) return v;
    // Multiply each 2-bit lane by c in {2, 3}
    // c == 2 (w): 0->0, 1->2, 2->3, 3->1  (lo'=hi, hi'=lo^hi)
    // c == 3 (w+1): 0->0, 1->3, 2->1, 3->2 (lo'=lo^hi, hi'=lo)
    uint16_t lo = v & 0x5555;
    uint16_t hi = (v >> 1) & 0x5555;
    if (c == 2) return hi | ((lo ^ hi) << 1);
    return (lo ^ hi) | (lo << 1);
}
static inline uint8_t vec_lead(uint16_t v) {
    if (!v) return 0;
    int tz = __builtin_ctz(v) & ~1;
    return (v >> tz) & 3;
}

struct Term { uint16_t m[3]; };

// Canonicalize a term so m[0] and m[1] have leading nonzero entry == 1 (projective normalization)
static inline void canon_term(Term& t) {
    if (!t.m[0] || !t.m[1] || !t.m[2]) { t.m[0] = t.m[1] = t.m[2] = 0; return; }
    uint8_t c0 = vec_lead(t.m[0]);
    if (c0 != 1) {
        t.m[0] = vec_scale(t.m[0], F4_INV[c0]);
        t.m[2] = vec_scale(t.m[2], c0);
    }
    uint8_t c1 = vec_lead(t.m[1]);
    if (c1 != 1) {
        t.m[1] = vec_scale(t.m[1], F4_INV[c1]);
        t.m[2] = vec_scale(t.m[2], c1);
    }
}

// Projective canonical key of a single vector v (lead == 1)
static inline uint16_t proj_key(uint16_t v) {
    uint8_t c = vec_lead(v);
    return (c <= 1) ? v : vec_scale(v, F4_INV[c]);
}

// Build GF(4^6) multiplication tensor over GF(4):
// Pick irreducible degree-6 poly over GF(4): P(x) = x^6 + x^5 + x^3 + x^2 + w? Let's find/verify one!
// Actually let's check x^6 + x + w over GF(4) or read from file / construct directly!
static uint16_t poly_mul_f4(uint16_t a, uint16_t b, int n, const uint8_t* mod_poly) {
    uint8_t prod[16] = {0};
    for (int i = 0; i < n; ++i) {
        uint8_t ai = vec_get(a, i);
        if (!ai) continue;
        for (int j = 0; j < n; ++j) {
            uint8_t bj = vec_get(b, j);
            if (bj) prod[i + j] ^= F4_MUL[ai][bj];
        }
    }
    for (int i = 2 * n - 2; i >= n; --i) {
        uint8_t c = prod[i];
        if (!c) continue;
        for (int k = 0; k <= n; ++k)
            prod[i - n + k] ^= F4_MUL[c][mod_poly[k]];
    }
    uint16_t out = 0;
    for (int i = 0; i < n; ++i) out |= (uint16_t(prod[i]) << (2 * i));
    return out;
}

static bool verify_f4(const std::vector<Term>& terms, int n, const std::vector<std::vector<uint16_t>>& T) {
    std::vector<std::vector<uint16_t>> G(n, std::vector<uint16_t>(n, 0));
    for (const auto& t : terms) {
        if (!t.m[0] || !t.m[1] || !t.m[2]) return false;
        for (int i = 0; i < n; ++i) {
            uint8_t ui = vec_get(t.m[0], i);
            if (!ui) continue;
            for (int j = 0; j < n; ++j) {
                uint8_t vj = vec_get(t.m[1], j);
                if (!vj) continue;
                G[i][j] ^= vec_scale(t.m[2], F4_MUL[ui][vj]);
            }
        }
    }
    return G == T;
}

// Merge any terms that are collinear on 2 modes!
static bool reduce_scheme(std::vector<Term>& terms) {
    bool reduced = false;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int i = (int)terms.size() - 1; i >= 0; --i) {
            canon_term(terms[i]);
            if (!terms[i].m[0]) {
                terms[i] = terms.back(); terms.pop_back();
                changed = true; reduced = true;
            }
        }
        int R = (int)terms.size();
        for (int i = 0; i < R && !changed; ++i) {
            uint16_t u0 = terms[i].m[0], v0 = terms[i].m[1], w0 = terms[i].m[2];
            uint16_t kw0 = proj_key(w0);
            uint8_t lw0 = vec_lead(w0);
            for (int j = i + 1; j < R; ++j) {
                if (u0 == terms[j].m[0] && v0 == terms[j].m[1]) {
                    terms[i].m[2] ^= terms[j].m[2];
                    terms[j] = terms.back(); terms.pop_back();
                    changed = true; reduced = true; break;
                }
                uint16_t kwj = proj_key(terms[j].m[2]);
                if (u0 == terms[j].m[0] && kw0 == kwj) {
                    // w_j = alpha * w_i where alpha = lead(w_j) / lead(w_i)
                    uint8_t alpha = F4_MUL[vec_lead(terms[j].m[2])][F4_INV[lw0]];
                    terms[i].m[1] ^= vec_scale(terms[j].m[1], alpha);
                    terms[j] = terms.back(); terms.pop_back();
                    changed = true; reduced = true; break;
                }
                if (v0 == terms[j].m[1] && kw0 == kwj) {
                    uint8_t alpha = F4_MUL[vec_lead(terms[j].m[2])][F4_INV[lw0]];
                    terms[i].m[0] ^= vec_scale(terms[j].m[0], alpha);
                    terms[j] = terms.back(); terms.pop_back();
                    changed = true; reduced = true; break;
                }
            }
        }
    }
    return reduced;
}

// Bucket matrix rank reduction over GF(4)
static bool reduce_buckets(std::vector<Term>& terms, int n) {
    bool any = false;
    for (int mode = 0; mode < 3; ++mode) {
        int m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
        int R = (int)terms.size();
        uint16_t keys[128];
        uint8_t leads[128];
        for (int i = 0; i < R; ++i) {
            leads[i] = vec_lead(terms[i].m[mode]);
            keys[i] = (leads[i] <= 1) ? terms[i].m[mode] : vec_scale(terms[i].m[mode], F4_INV[leads[i]]);
        }
        uint8_t vis[128] = {0};
        for (int i = 0; i < R; ++i) {
            if (vis[i]) continue;
            uint16_t key = keys[i];
            int idxs[64], cnt = 0;
            idxs[cnt++] = i; vis[i] = 1;
            for (int j = i + 1; j < R; ++j) {
                if (!vis[j] && keys[j] == key) {
                    if (cnt < 64) idxs[cnt++] = j;
                    vis[j] = 1;
                }
            }
            if (cnt >= 2) {
                // Build n x n matrix over GF(4): mat[r] is row r (packed uint16_t)
                uint16_t mat[8] = {0};
                for (int t = 0; t < cnt; ++t) {
                    int idx = idxs[t];
                    uint16_t a = terms[idx].m[m1];
                    uint16_t b = vec_scale(terms[idx].m[m2], leads[idx]);
                    for (int r = 0; r < n; ++r) {
                        uint8_t ar = vec_get(a, r);
                        if (ar) mat[r] ^= vec_scale(b, ar);
                    }
                }
                // Row-echelon factorization M = sum_{k<rank} col_vec[k] \otimes basis_row[k]
                uint16_t basis_row[8], col_vec[8] = {0};
                int piv_col[8], rank = 0;
                for (int r = 0; r < n; ++r) {
                    uint16_t cur = mat[r];
                    uint8_t comb[8] = {0};
                    for (int k = 0; k < rank; ++k) {
                        uint8_t v = vec_get(cur, piv_col[k]);
                        if (v) {
                            cur ^= vec_scale(basis_row[k], v);
                            comb[k] ^= v;
                        }
                    }
                    if (cur != 0) {
                        int pc = (__builtin_ctz(cur)) >> 1;
                        uint8_t pv = vec_get(cur, pc);
                        basis_row[rank] = vec_scale(cur, F4_INV[pv]);
                        piv_col[rank] = pc;
                        comb[rank] = pv;
                        rank++;
                    }
                    for (int k = 0; k < rank; ++k) {
                        if (comb[k]) col_vec[k] |= (uint16_t(comb[k]) << (2 * r));
                    }
                }
                if (rank < cnt) {
                    for (int k = 0; k < rank; ++k) {
                        terms[idxs[k]].m[mode] = key;
                        terms[idxs[k]].m[m1] = col_vec[k];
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

// Generalized GF(4) flip with scalar alpha in {1, 2, 3}:
// If term[i].mode == c * term[j].mode (we normalize via proj_key):
// Let x = proj_key, term[i] = x \otimes a1 \otimes (li*b1), term[j] = x \otimes a2 \otimes (lj*b2)
// For any alpha in {1, 2, 3}:
// a1 \otimes B1 + a2 \otimes B2 = (a1 + alpha*a2) \otimes B1 + a2 \otimes (B2 + alpha*B1)!!
static bool try_greedy_reducing_flip(std::vector<Term>& terms, int n) {
    int R = (int)terms.size();
    uint16_t pk[3][128];
    uint8_t ld[3][128];
    for (int mode = 0; mode < 3; ++mode)
        for (int i = 0; i < R; ++i) {
            ld[mode][i] = vec_lead(terms[i].m[mode]);
            pk[mode][i] = (ld[mode][i] <= 1) ? terms[i].m[mode] : vec_scale(terms[i].m[mode], F4_INV[ld[mode][i]]);
        }

    for (int mode = 0; mode < 3; ++mode) {
        int m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
        for (int i = 0; i < R; ++i) {
            uint16_t key = pk[mode][i];
            for (int j = i + 1; j < R; ++j) {
                if (pk[mode][j] != key) continue;
                uint16_t a1 = terms[i].m[m1], b1 = vec_scale(terms[i].m[m2], ld[mode][i]);
                uint16_t a2 = terms[j].m[m1], b2 = vec_scale(terms[j].m[m2], ld[mode][j]);
                for (uint8_t alpha = 1; alpha <= 3; ++alpha) {
                    uint16_t na1 = a1 ^ vec_scale(a2, alpha);
                    uint16_t nb2 = b2 ^ vec_scale(b1, alpha);
                    if (na1 == 0 || nb2 == 0) {
                        terms[i].m[mode] = key; terms[i].m[m1] = na1; terms[i].m[m2] = b1;
                        terms[j].m[mode] = key; terms[j].m[m1] = a2;  terms[j].m[m2] = nb2;
                        reduce_scheme(terms);
                        return true;
                    }
                    uint16_t pna1 = proj_key(na1), pnb2 = proj_key(nb2);
                    uint16_t pb1 = proj_key(b1), pa2 = proj_key(a2);
                    for (int k = 0; k < R; ++k) {
                        if (k == i || k == j) continue;
                        if ((pk[mode][k] == key && (pk[m1][k] == pna1 || pk[m2][k] == pnb2)) ||
                            (pk[m1][k] == pna1 && pk[m2][k] == pb1) ||
                            (pk[m1][k] == pa2 && pk[m2][k] == pnb2)) {
                            terms[i].m[mode] = key; terms[i].m[m1] = na1; terms[i].m[m2] = b1;
                            terms[j].m[mode] = key; terms[j].m[m1] = a2;  terms[j].m[m2] = nb2;
                            reduce_scheme(terms);
                            return true;
                        }
                    }
                }
            }
        }
    }
    return reduce_buckets(terms, n);
}

static bool do_random_flip(std::vector<Term>& terms, Rng& rng, uint32_t& last_key) {
    int R = (int)terms.size();
    uint16_t pk[3][128];
    uint8_t ld[3][128];
    for (int mode = 0; mode < 3; ++mode)
        for (int i = 0; i < R; ++i) {
            ld[mode][i] = vec_lead(terms[i].m[mode]);
            pk[mode][i] = (ld[mode][i] <= 1) ? terms[i].m[mode] : vec_scale(terms[i].m[mode], F4_INV[ld[mode][i]]);
        }
    struct Pair { uint8_t mode, i, j; };
    Pair pairs[2048];
    int n_pairs = 0;
    for (int mode = 0; mode < 3; ++mode)
        for (int i = 0; i < R; ++i)
            for (int j = i + 1; j < R; ++j)
                if (pk[mode][i] == pk[mode][j] && n_pairs < 2048)
                    pairs[n_pairs++] = {(uint8_t)mode, (uint8_t)i, (uint8_t)j};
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
    uint8_t alpha = 1 + rng.rand_u32(3);
    uint16_t key = pk[mode][i];
    uint16_t a1 = terms[i].m[m1], b1 = vec_scale(terms[i].m[m2], ld[mode][i]);
    uint16_t a2 = terms[j].m[m1], b2 = vec_scale(terms[j].m[m2], ld[mode][j]);
    terms[i].m[mode] = key; terms[i].m[m1] = a1 ^ vec_scale(a2, alpha); terms[i].m[m2] = b1;
    terms[j].m[mode] = key; terms[j].m[m1] = a2; terms[j].m[m2] = b2 ^ vec_scale(b1, alpha);
    canon_term(terms[i]);
    canon_term(terms[j]);
    return true;
}

static void do_hub_split(std::vector<Term>& terms, Rng& rng, int count) {
    int R = (int)terms.size();
    if (R < 2) return;
    int mode = rng.rand_u32(3);
    int m1 = (mode + 1) % 3, m2 = (mode + 2) % 3;
    if (rng.next() & 1) std::swap(m1, m2);
    int anchor = rng.rand_u32(R);
    uint16_t hub = proj_key(terms[anchor].m[mode]);
    for (int s = 0; s < count; ++s) {
        int curR = (int)terms.size();
        int i = rng.rand_u32(curR);
        if (i == anchor || proj_key(terms[i].m[mode]) == hub) {
            i = (anchor + 1 + rng.rand_u32(curR - 1)) % curR;
            if (proj_key(terms[i].m[mode]) == hub) continue;
        }
        uint8_t c = 1 + rng.rand_u32(3);
        uint16_t xi = terms[i].m[mode];
        Term t_new = terms[i];
        terms[i].m[mode] = xi ^ vec_scale(hub, c);
        t_new.m[mode] = hub;
        t_new.m[m2] = vec_scale(t_new.m[m2], c);
        // Flip (t_new, terms[anchor]) sharing hub!
        uint8_t la = vec_lead(terms[anchor].m[mode]);
        uint16_t b_anc = vec_scale(terms[anchor].m[m2], la);
        uint8_t alpha = 1 + rng.rand_u32(3);
        t_new.m[m1] ^= vec_scale(terms[anchor].m[m1], alpha);
        terms[anchor].m[mode] = hub;
        terms[anchor].m[m2] = b_anc ^ vec_scale(t_new.m[m2], alpha);
        canon_term(terms[i]);
        canon_term(terms[anchor]);
        canon_term(t_new);
        terms.push_back(t_new);
    }
    reduce_scheme(terms);
}

static void save_terms(const std::string& path, const std::vector<Term>& terms) {
    std::ofstream out(path);
    for (const auto& t : terms)
        out << std::hex << std::setfill('0') << std::setw(3) << t.m[0] << " "
            << std::setw(3) << t.m[1] << " " << std::setw(3) << t.m[2] << "\n";
}

static std::vector<Term> load_terms(const std::string& path) {
    std::vector<Term> terms;
    std::ifstream in(path);
    uint32_t u, v, w;
    while (in >> std::hex >> u >> v >> w) terms.push_back({{(uint16_t)u, (uint16_t)v, (uint16_t)w}});
    return terms;
}

int main(int argc, char** argv) {
    int n = 6;
    double seconds = 30.0;
    int max_slack = 6;
    std::string out_path = "best_gf4_ext6.txt";
    std::vector<std::string> seed_paths;
    int threads = omp_get_max_threads();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--n" && i + 1 < argc) n = std::stoi(argv[++i]);
        else if (a == "--sec" && i + 1 < argc) seconds = std::stod(argv[++i]);
        else if (a == "--slack" && i + 1 < argc) max_slack = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_paths.push_back(argv[++i]);
    }

    // Find an irreducible degree-n polynomial over GF(4):
    // Check known irreducible polynomials over GF(4):
    // n=3: x^3 + x + w (mod_poly = {2, 1, 0, 1}) -> roots? x=0:2, x=1:2, x=2:1+2+2=1, x=3:1+3+2=0! Wait: x^3 + x^2 + x + w:
    // n=4: x^4 + x + w? Let's verify irreducibility directly!
    // Better: pass irreducible poly coefficients!
    // For n=6: P(x) = x^6 + x^5 + x^3 + x^2 + w? Let's test irreducibility over GF(4) by checking x^{4^k} - x for k=1..n/2!
    uint8_t mod_poly[10] = {0};
    mod_poly[n] = 1;
    // Search sparse irreducible polynomial over GF(4) of degree n
    bool found_poly = false;
    auto is_irred = [&](const uint8_t* p) {
        // Compute x^{4^k} mod p for k=1..n; must equal x at k=n, and gcd(x^{4^k}-x, p) == 1 for k < n (actually checking k dividing n is sufficient, or checking x^{4^k} mod p != x for k|n, k<n and == x at k=n, wait: gcd needed! Simply check if any element of GF(4^d) is a root, or check order of x is not dividing 4^d-1? Even simpler: Frobenius matrix rank == n-1 and x^{4^n} == x!)
        // Wait: Berlekamp's criterion: p is irreducible iff (1) p | (x^{4^n} - x) AND (2) gcd(x^{4^{n/q}} - x, p) == 1 for all prime divisors q of n (and squarefree, which holds if p' != 0 and gcd(p, p') == 1)!
        // Let's just compute x^{4^k} mod p via repeated squaring (4^k = 2^{2k})!
        auto sq = [&](uint16_t a) { return poly_mul_f4(a, a, n, p); };
        uint16_t cur = 1 << 2; // x
        std::vector<uint16_t> frob(n + 1);
        frob[0] = cur;
        for (int k = 1; k <= n; ++k) {
            cur = sq(sq(cur)); // cur^4
            frob[k] = cur;
        }
        if (frob[n] != (1 << 2)) return false;
        // Also check Frobenius matrix F - I has rank n - 1 (which guarantees p has ONLY ONE irreducible factor, and since x^{4^n}=x it's squarefree => irreducible!)
        // F sends x^j -> (frob[1])^j mod p
        uint16_t cols[8];
        cols[0] = 1;
        for (int j = 1; j < n; ++j) cols[j] = poly_mul_f4(cols[j - 1], frob[1], n, p);
        // Build F - I rows
        uint16_t rows[8] = {0};
        for (int j = 0; j < n; ++j) {
            uint16_t col = cols[j] ^ (uint16_t(1) << (2 * j));
            for (int r = 0; r < n; ++r) {
                uint8_t v = vec_get(col, r);
                if (v) rows[r] |= (uint16_t(v) << (2 * j));
            }
        }
        // Rank of rows over GF(4)
        uint16_t basis[8]; int piv[8], rk = 0;
        for (int r = 0; r < n; ++r) {
            uint16_t c = rows[r];
            for (int k = 0; k < rk; ++k) {
                uint8_t v = vec_get(c, piv[k]);
                if (v) c ^= vec_scale(basis[k], v);
            }
            if (c) {
                int pc = __builtin_ctz(c) >> 1;
                basis[rk] = vec_scale(c, F4_INV[vec_get(c, pc)]);
                piv[rk++] = pc;
            }
        }
        return rk == n - 1;
    };

    for (int mask = 1; mask < (1 << (2 * n)) && !found_poly; ++mask) {
        if ((mask & 3) == 0) continue;
        for (int k = 0; k < n; ++k) mod_poly[k] = (mask >> (2 * k)) & 3;
        if (is_irred(mod_poly)) { found_poly = true; break; }
    }
    if (!found_poly) { std::cerr << "No irred poly found!\n"; return 1; }
    std::cout << "Irreducible GF(4) poly deg " << n << ": ";
    for (int k = n; k >= 0; --k) std::cout << (int)mod_poly[k] << " ";
    std::cout << "\n";

    std::vector<std::vector<uint16_t>> T(n, std::vector<uint16_t>(n, 0));
    std::vector<Term> init;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            T[i][j] = poly_mul_f4(uint16_t(1) << (2 * i), uint16_t(1) << (2 * j), n, mod_poly);
            if (T[i][j]) init.push_back({{uint16_t(1 << (2 * i)), uint16_t(1 << (2 * j)), T[i][j]}});
        }
    std::vector<std::vector<Term>> elite_pool;
    int init_best = 1000000;
    std::vector<Term> best_scheme;
    for (const auto& sp : seed_paths) {
        auto sc = load_terms(sp);
        if (!verify_f4(sc, n, T)) { std::cerr << "Seed verify failed: " << sp << "\n"; return 1; }
        reduce_scheme(sc);
        elite_pool.push_back(sc);
        if ((int)sc.size() < init_best) { init_best = (int)sc.size(); best_scheme = sc; }
    }
    if (elite_pool.empty()) {
        if (!verify_f4(init, n, T)) { std::cerr << "Init verify failed!\n"; return 1; }
        reduce_scheme(init);
        elite_pool.push_back(init);
        init_best = (int)init.size();
        best_scheme = init;
    }

    std::atomic<int> global_best(init_best);
    std::mutex pool_mtx;
    save_terms(out_path, best_scheme);

    std::cout << "GF(4^" << n << ") flip-graph | seeds=" << elite_pool.size()
              << " | init=" << init_best
              << " | slack=" << max_slack << " | sec=" << seconds << " | threads=" << threads << "\n" << std::flush;

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<uint64_t> total_flips(0);

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        Rng rng(0xF4F42026ULL ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL));
        uint64_t local_flips = 0;
        int my_slack = 1 + (tid % max_slack);
        int my_walk = 400 + (tid % 8) * 800;
        int my_cool = 200 + (tid % 4) * 250;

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

            int kicks = 1 + rng.rand_u32(my_slack);
            if (tid & 1) do_hub_split(cur, rng, kicks);
            else {
                int h1 = std::max(1, kicks / 2);
                do_hub_split(cur, rng, h1);
                if (kicks > h1) do_hub_split(cur, rng, kicks - h1);
            }

            for (int step = 0; step < my_walk; ++step) {
                if (!do_random_flip(cur, rng, last_key)) {
                    if ((int)cur.size() < start_best + my_slack) do_hub_split(cur, rng, 1);
                    else break;
                } else {
                    local_flips++;
                    if (reduce_scheme(cur) && (int)cur.size() < start_best) break;
                }
            }
            while (try_greedy_reducing_flip(cur, n)) {}
            for (int step = 0; step < my_cool && (int)cur.size() >= start_best; ++step) {
                if (!do_random_flip(cur, rng, last_key)) break;
                local_flips++;
                if ((step & 15) == 0 || reduce_scheme(cur)) {
                    while (try_greedy_reducing_flip(cur, n)) {}
                }
            }
            while (try_greedy_reducing_flip(cur, n)) {}

            int r_now = (int)cur.size();
            int best_now = global_best.load(std::memory_order_relaxed);
            if (r_now < best_now) {
                std::lock_guard<std::mutex> lk(pool_mtx);
                if (r_now < global_best.load() && verify_f4(cur, n, T)) {
                    global_best.store(r_now);
                    best_scheme = cur;
                    elite_pool.clear();
                    elite_pool.push_back(cur);
                    save_terms(out_path, best_scheme);
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "[" << std::fixed << std::setprecision(2) << el << "s] "
                              << "NEW BEST GF(4^" << n << ") RANK = " << r_now
                              << " (=> " << (3 * r_now) << " GF(2) mults!! tid=" << tid << ")\n" << std::flush;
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
              << " (=> " << (3 * best_scheme.size()) << " GF(2) mults)"
              << " | flips=" << total_flips.load() << " | ok=" << verify_f4(best_scheme, n, T) << "\n";
    return 0;
}
