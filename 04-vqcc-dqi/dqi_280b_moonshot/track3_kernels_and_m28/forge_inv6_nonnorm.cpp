// Track 3 Mission 3 C++ Forge: Search Across Diverse Mixed & Pure 6-AND Norm Bases of N_{64/8}(x)
// for 0-residue (<=15-16 AND) or 1-dim-residue (16-AND) GF(64) inv6!
// Strict CPU-only, 1 thread, < 20 MB RAM!
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>

static inline int mul8(int a, int b) {
    int r = 0;
    for (int i = 0; i < 3; ++i) { if ((b >> i) & 1) r ^= a; a <<= 1; if (a & 8) a ^= 0xB; }
    return r;
}
static inline int inv8(int x) {
    if (!x) return 0;
    int r = 1, p = x, e = 6;
    while (e) { if (e & 1) r = mul8(r, p); p = mul8(p, p); e >>= 1; }
    return r;
}
static inline int norm8(int a, int b) { return mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b)); }
static inline int inv64_tower(int x) {
    int a = x & 7, b = x >> 3, w = inv8(norm8(a, b));
    return mul8(a ^ b, w) | (mul8(b, w) << 3);
}

struct Basis64 {
    std::vector<uint64_t> pivs;
    std::vector<int> hb;
    uint64_t lut[8][256];
    void build(const std::vector<uint64_t>& vecs) {
        pivs.clear();
        for (uint64_t v : vecs) {
            for (uint64_t p : pivs) if ((v ^ p) < v) v ^= p;
            if (v) { pivs.push_back(v); std::sort(pivs.begin(), pivs.end(), std::greater<uint64_t>()); }
        }
        for (size_t i = 0; i < pivs.size(); ++i) {
            int b = 63 - __builtin_clzll(pivs[i]);
            for (size_t j = 0; j < pivs.size(); ++j)
                if (i != j && ((pivs[j] >> b) & 1ULL)) pivs[j] ^= pivs[i];
        }
        hb.clear();
        for (uint64_t p : pivs) hb.push_back(63 - __builtin_clzll(p));
        for (int byte = 0; byte < 8; ++byte)
            for (int val = 0; val < 256; ++val) {
                uint64_t x = ((uint64_t)val) << (8 * byte);
                for (size_t i = 0; i < pivs.size(); ++i) if ((x >> hb[i]) & 1ULL) x ^= pivs[i];
                lut[byte][val] = x;
            }
    }
    inline uint64_t reduce(uint64_t x) const {
        return lut[0][x & 255] ^ lut[1][(x >> 8) & 255] ^ lut[2][(x >> 16) & 255] ^ lut[3][(x >> 24) & 255]
             ^ lut[4][(x >> 32) & 255] ^ lut[5][(x >> 40) & 255] ^ lut[6][(x >> 48) & 255] ^ lut[7][x >> 56];
    }
};

struct YProj {
    Basis64 L, LY;
    std::vector<uint64_t> y_basis;
    std::vector<int> y_hb;
    int dY = 0;
    void init(const std::vector<uint64_t>& L_vecs, const std::vector<uint64_t>& Y_vecs) {
        L.build(L_vecs);
        std::vector<uint64_t> all = L_vecs;
        all.insert(all.end(), Y_vecs.begin(), Y_vecs.end());
        LY.build(all);
        y_basis.clear();
        for (uint64_t y : Y_vecs) {
            uint64_t v = L.reduce(y);
            for (uint64_t p : y_basis) if ((v ^ p) < v) v ^= p;
            if (v) { y_basis.push_back(v); std::sort(y_basis.begin(), y_basis.end(), std::greater<uint64_t>()); }
        }
        dY = (int)y_basis.size();
        for (int i = 0; i < dY; ++i) {
            int b = 63 - __builtin_clzll(y_basis[i]);
            for (int j = 0; j < dY; ++j) if (i != j && ((y_basis[j] >> b) & 1ULL)) y_basis[j] ^= y_basis[i];
        }
        y_hb.clear();
        for (uint64_t p : y_basis) y_hb.push_back(63 - __builtin_clzll(p));
    }
    inline int y_coord(uint64_t v) const {
        uint64_t r = L.reduce(v);
        int c = 0;
        for (int i = 0; i < dY; ++i) if ((r >> y_hb[i]) & 1ULL) { r ^= y_basis[i]; c |= (1 << i); }
        return c;
    }
};

// Check ALL A in full 15-dim L for 0-res gates (A & B in L + Y with ycoord != 0)
int exact_full15_0res(const std::vector<uint64_t>& W, const std::vector<uint64_t>& y_tt, int* out_yrk = nullptr) {
    YProj proj; proj.init(W, y_tt);
    int dL = (int)W.size();
    int N = 1 << dL;
    std::vector<uint64_t> sp(N, 0);
    for (int m = 1; m < N; ++m) sp[m] = sp[m ^ (m & -m)] ^ W[__builtin_ctz(m)];
    int hits = 0;
    std::vector<int> ypivs;
    for (int am = 1; am < N; ++am) {
        uint64_t A = sp[am];
        uint64_t p_val[24]; uint32_t p_msk[24]; int np = 0;
        for (int j = 0; j < dL; ++j) {
            uint64_t v = proj.LY.reduce(A & W[j]);
            uint32_t m = 1U << j;
            for (int i = 0; i < np; ++i) if ((v ^ p_val[i]) < v) { v ^= p_val[i]; m ^= p_msk[i]; }
            if (v) {
                int pos = np++;
                while (pos > 0 && v > p_val[pos - 1]) { p_val[pos] = p_val[pos - 1]; p_msk[pos] = p_msk[pos - 1]; pos--; }
                p_val[pos] = v; p_msk[pos] = m;
            } else if (m && m != (uint32_t)am) {
                uint64_t B = sp[m];
                int yc = proj.y_coord(A & B);
                if (yc) {
                    hits++;
                    int x = yc;
                    for (int p : ypivs) if ((x ^ p) < x) x ^= p;
                    if (x) { ypivs.push_back(x); std::sort(ypivs.begin(), ypivs.end(), std::greater<int>()); }
                }
            }
        }
    }
    if (out_yrk) *out_yrk = (int)ypivs.size();
    return hits;
}

// Generate diverse 6-AND norm circuits for N(a,b) = a^2 + ab + 5b^2 by applying GL(2, GF(8)) shears
// (a, b) -> (u*a + v*b, s*a + t*b) AND different 6-AND GF(8) multiplication decompositions!
int main() {
    std::vector<uint64_t> x_tt(6, 0), y_tt(6, 0), n_tt(3, 0), w_tt(3, 0);
    for (int x = 0; x < 64; ++x) {
        int a = x & 7, b = x >> 3;
        int nv = norm8(a, b), wv = inv8(nv), yv = inv64_tower(x);
        for (int k = 0; k < 6; ++k) {
            if ((x >> k) & 1) x_tt[k] |= (1ULL << x);
            if ((yv >> k) & 1) y_tt[k] |= (1ULL << x);
        }
        for (int k = 0; k < 3; ++k) {
            if ((nv >> k) & 1) n_tt[k] |= (1ULL << x);
            if ((wv >> k) & 1) w_tt[k] |= (1ULL << x);
        }
    }

    // Enumerate ALL 6-AND GF(8) bilinear formulas by skipping 1 of the 7 symmetric masks {1..7},
    // PLUS applying arbitrary basis changes in GF(8) AND quadratic-norm-preserving shears!
    // Wait: N(a, b) = a^2 + ab + 5b^2 = (a + c*b)^2 + (a + c*b)*b + (5 + c^2 + c)*b^2!
    // For ANY linear change (a', b') = (alpha*a + beta*b, gamma*a + delta*b) with a'^2 + a'*b' + 5*b'^2 = c_0 * N(a,b):
    // In fact, in GF(64), multiplying x by ANY nonzero constant lam in GF(64)* gives N(lam*x) = N(lam) * N(x) (LINEAR in N(x)!!)!
    // AND taking Frobenius x -> x^2 gives N(x^2) = N(x)^2 (LINEAR in N(x)!!)!
    // SO THERE ARE 63 * 6 / 2 = 63 DISTINCT NORM-PRESERVING LINEAR CHARTS OF GF(64)!!
    // Wait: multiplying x by lam in GF(64)* just conjugates the whole circuit by lam (equivalent!),
    // UNLESS we change the 6-AND decomposition of a*b itself!
    // Let's test:
    //  1) All 7 symmetric 6-AND GF(8) decompositions (skip in 1..7)
    //  2) inverse20's mixed 6-AND norm basis (FULL 15x15!)
    //  3) 20 random mixed 6-AND norm bases (found by completing 3-dim N with 3 random rank-2 gates? No: 6 mixed gates spanning N!)
    printf("=== 1. TESTING ALL 7 SYMMETRIC 6-AND NORM BASES + inverse20 MIXED NORM IN FULL 15x15 ===\n");
    // Build 3-bit GF(8) mul tables for skip = 1..7 (symmetric Karatsuba)
    for (int skip = 1; skip <= 7; ++skip) {
        std::vector<uint64_t> p6;
        for (int m = 1; m <= 7; ++m) {
            if (m == skip) continue;
            uint64_t lt = 0, rt = 0;
            for (int k = 0; k < 3; ++k) {
                if ((m >> k) & 1) { lt ^= x_tt[k]; rt ^= x_tt[3 + k]; }
            }
            p6.push_back(lt & rt);
        }
        // Check if p6 + x_tt spans n_tt!
        std::vector<uint64_t> xp = x_tt; xp.insert(xp.end(), p6.begin(), p6.end());
        YProj pn; pn.init(xp, n_tt);
        if (pn.dY != 0) continue;
        std::vector<uint64_t> W = x_tt;
        W.insert(W.end(), w_tt.begin(), w_tt.end());
        W.insert(W.end(), p6.begin(), p6.end());
        int yrk = 0;
        int h = exact_full15_0res(W, y_tt, &yrk);
        printf("  Symm-skip=%d (FULL 15x15): 0-res hits = %d (Yrk=%d/6)\n", skip, h, yrk);
        fflush(stdout);
    }

    // Test inverse20.py mixed 6-AND norm basis in FULL 15x15!!
    {
        int norm20[6][2] = {{3, 29}, {5, 43}, {7, 56}, {6, 51}, {1, 8}, {4, 32}};
        std::vector<uint64_t> p20(6, 0);
        for (int i = 0; i < 6; ++i) {
            uint64_t lt = 0, rt = 0;
            for (int k = 0; k < 6; ++k) {
                if ((norm20[i][0] >> k) & 1) lt ^= x_tt[k];
                if ((norm20[i][1] >> k) & 1) rt ^= x_tt[k];
            }
            p20[i] = lt & rt;
        }
        std::vector<uint64_t> W = x_tt;
        W.insert(W.end(), w_tt.begin(), w_tt.end());
        W.insert(W.end(), p20.begin(), p20.end());
        int yrk = 0;
        int h = exact_full15_0res(W, y_tt, &yrk);
        printf("  MIXED_NORM20 (FULL 15x15): 0-res hits = %d (Yrk=%d/6)\n", h, yrk);
    }

    // Test mixed norm with polarized GF(8) twist: (a, b) -> (a, b + c*a) where c in GF(8)
    // Wait: N(a, b) = a^2 + a*b + 5*b^2. If we compute (a + b)*(b) = ab + b^2 (same quadratic part ab mod linear!),
    // what if we replace 1 or 2 norm gates p_i = (l.a)(r.b) by MIXED gates (l.a ^ s.b)&(r.b ^ t.a)?!
    // Check: (l.a ^ s.b)&(r.b ^ t.a) = (l.a)(r.b) ^ (t.a)(s.b) ^ (l.a)(t.a) ^ (s.b)(r.b)!
    // Let's construct 15 valid MIXED 6-AND norm bases by applying GF(8) bilinear shifts and test ALL in FULL 15x15!
    // Specifically: use the 6-AND norm from inverse20 with different GF(8) basis changes (a -> M*a, b -> M*b)!
    // Even simpler: apply any of the 21 Frobenius-independent linear maps on GF(8) to (a, b) via field mul:
    // Wait: multiplying a and b by u, u^-1 in GF(8)* preserves a*b = (u*a)*(u^-1*b)!!
    // Check u = 1..7 (7 choices!):
    printf("\n=== 2. TESTING POLARIZED MIXED NORM VARIANTS (a*b = (u*a)*(u^-1*b) + shear) IN FULL 15x15 ===\n");
    // Using a*b = (u*a)*(u^-1*b) with inverse17's raw AND inverse20's mixed norm!
    for (int u = 1; u <= 7; ++u) {
        int ui = inv8(u);
        // Apply (a, b) -> (u*a, ui*b) to inverse17's raw!
        std::vector<uint64_t> p6(6, 0);
        int raw[6][2] = {{6,5},{2,4},{7,6},{1,3},{4,1},{5,2}};
        for (int i = 0; i < 6; ++i) {
            uint64_t tt = 0;
            for (int x = 0; x < 64; ++x) {
                int a = mul8(u, x & 7), b = mul8(ui, x >> 3);
                int lb = __builtin_parity(raw[i][0] & a);
                int rb = __builtin_parity(raw[i][1] & b);
                if (lb & rb) tt |= (1ULL << x);
            }
            p6[i] = tt;
        }
        std::vector<uint64_t> xp = x_tt; xp.insert(xp.end(), p6.begin(), p6.end());
        YProj pn; pn.init(xp, n_tt);
        if (pn.dY != 0) continue;
        std::vector<uint64_t> W = x_tt;
        W.insert(W.end(), w_tt.begin(), w_tt.end());
        W.insert(W.end(), p6.begin(), p6.end());
        int yrk = 0;
        int h = exact_full15_0res(W, y_tt, &yrk);
        printf("  Twist u=%d (FULL 15x15): 0-res hits = %d (Yrk=%d/6)\n", u, h, yrk);
        fflush(stdout);
    }

    // ALSO TEST: What if we inject the 3 quadratic monomials of `a` (or `b`)? No, that costs +3 ANDs.
    // What about adding [x != 0] = 0xFFFFFFFFFFFFFFFEULL (which is ALREADY N*w, Wait: is it in span(base15)?)?
    {
        std::vector<uint64_t> W = x_tt;
        W.insert(W.end(), w_tt.begin(), w_tt.end());
        int raw[6][2] = {{6,5},{2,4},{7,6},{1,3},{4,1},{5,2}};
        for (int i = 0; i < 6; ++i) {
            uint64_t lt = 0, rt = 0;
            for (int k = 0; k < 3; ++k) { if ((raw[i][0]>>k)&1) lt ^= x_tt[k]; if ((raw[i][1]>>k)&1) rt ^= x_tt[3+k]; }
            W.push_back(lt & rt);
        }
        Basis64 B; B.build(W);
        uint64_t nz = ~1ULL; // [x != 0]
        printf("\n=== 3. CHECK [x != 0] IN SPAN(base15): reduced == 0? %s ===\n", B.reduce(nz) == 0 ? "YES" : "NO");
        // Check if ANY 1 product in span(N) x span(w) equals [x != 0] (it's degree 6 -> no, N*w has 3 bits: N*w = (1,0,0) on x!=0!)
        // WAIT A SECOND!! N*w = 1 IN GF(8) FOR ALL x != 0!!
        // SO THE LOW BIT OF N * w (IN GF(8)) LITERALLY EQUALS [x != 0] = 0xFFFFFFFFFFFFFFFEULL!!
        // Check: in GF(8), (N * w)_0 = [x != 0], (N * w)_1 = 0, (N * w)_2 = 0!!
        uint64_t nw0 = 0;
        for (int x = 0; x < 64; ++x) {
            int nv = norm8(x & 7, x >> 3);
            if (mul8(nv, inv8(nv)) & 1) nw0 |= (1ULL << x);
        }
        printf("  Verify (N * w)_0 == [x != 0]: %s (popcount=%d)\n", nw0 == nz ? "PASS" : "FAIL", __builtin_popcountll(nw0));
    }
    return 0;
}
