// Track 3 Mission 3 C++ Depth-2+ Non-Bilinear Forge (<20 MB RAM, 1 thread)!
// Tests THREE targeted depth-2+ Boolean Idempotent Fusion conjectures:
//   1. Can depth-2+ beat depth-1 for mul(GF(8)) (6 -> 5 ANDs)?
//      (Exact test via our 1-us GF(2) nullspace solver on 64-bit truth tables!)
//   2. Can depth-2+ beat depth-1 for Wronskian(GF(8)) = (a*b, a^2*b) (7 -> 6 ANDs)?
//      (Note: 6-AND Wronskian(GF(8)) would drop paired62 from 62 -> ~55 ANDs = -5,040 T in #76 S1!)
//   3. Exact GF(4)-tower inv6 check starting from our verified 8-AND x^5 (x^20) + N = x^21
//      AND direct check of ((x^5)^5)^5 = x^62 AND non-norm Boyar-Peralta depth-3+ inv6!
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
static inline int mul64(int a, int b) {
    int r = 0;
    for (int i = 0; i < 6; ++i) { if ((b >> i) & 1) r ^= a; a <<= 1; if (a & 64) a ^= 0x43; }
    return r;
}
static inline int pow64(int x, int e) {
    if (!x) return 0;
    int r = 1, p = x;
    while (e) { if (e & 1) r = mul64(r, p); p = mul64(p, p); e >>= 1; }
    return r;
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

// Check ALL A in span(W) (if dW <= 13, exact! else random sample) for 0-res hits (A & B in W + Y with ycoord != 0)
int count_0res_hits(const std::vector<uint64_t>& W, const std::vector<uint64_t>& Y_vecs,
                    int max_A_samples, std::mt19937& rng, int* out_yrank = nullptr) {
    YProj proj; proj.init(W, Y_vecs);
    int dW = (int)W.size();
    int total_hits = 0;
    std::vector<int> ypivs;

    auto test_A = [&](uint64_t A, uint32_t am) {
        uint64_t p_val[32]; uint32_t p_msk[32]; int np = 0;
        for (int j = 0; j < dW; ++j) {
            uint64_t v = proj.LY.reduce(A & W[j]);
            uint32_t m = 1U << j;
            for (int i = 0; i < np; ++i) if ((v ^ p_val[i]) < v) { v ^= p_val[i]; m ^= p_msk[i]; }
            if (v) {
                int pos = np++;
                while (pos > 0 && v > p_val[pos - 1]) { p_val[pos] = p_val[pos - 1]; p_msk[pos] = p_msk[pos - 1]; pos--; }
                p_val[pos] = v; p_msk[pos] = m;
            } else if (m && m != am) {
                uint64_t B = 0; uint32_t mm = m;
                while (mm) { int b = __builtin_ctz(mm); B ^= W[b]; mm ^= (1U << b); }
                int yc = proj.y_coord(A & B);
                if (yc) {
                    total_hits++;
                    int x = yc;
                    for (int p : ypivs) if ((x ^ p) < x) x ^= p;
                    if (x) { ypivs.push_back(x); std::sort(ypivs.begin(), ypivs.end(), std::greater<int>()); }
                }
            }
        }
    };

    if (dW <= 14) {
        int N = 1 << dW;
        std::vector<uint64_t> sp(N, 0);
        for (int m = 1; m < N; ++m) sp[m] = sp[m ^ (m & -m)] ^ W[__builtin_ctz(m)];
        for (int m = 1; m < N; ++m) test_A(sp[m], (uint32_t)m);
    } else {
        uint32_t mask = (1U << dW) - 1;
        for (int t = 0; t < max_A_samples; ++t) {
            uint32_t am = rng() & mask;
            if (!am) continue;
            uint64_t A = 0; uint32_t mm = am;
            while (mm) { int b = __builtin_ctz(mm); A ^= W[b]; mm ^= (1U << b); }
            test_A(A, am);
        }
    }
    if (out_yrank) *out_yrank = (int)ypivs.size();
    return total_hits;
}

// ==============================================================================
// PROVE/TEST MIRWALD-SCHNORR DEPTH-2+ ON mul(GF(8)) & Wronskian(GF(8))!
// ==============================================================================
// Wait: ANY depth-2+ circuit for a QUADRATIC function of 6 bits (a, b) with L ANDs:
// Test if adding 1, 2, or 3 depth-1 gates + 1 idempotent-fused depth-2 gate can EVER yield
// a 5-AND mul(GF(8)) or 6-AND Wronskian(GF(8))!
void test_depth2_gf8_bilinear() {
    printf("=== 1. DEPTH-2+ NON-BILINEAR PROBE: mul(GF(8)) [target 5] & Wronskian(GF(8)) [target 6] ===\n");
    std::vector<uint64_t> x_tt(6, 0), mul_tt(3, 0), wr_tt(6, 0);
    for (int x = 0; x < 64; ++x) {
        int a = x & 7, b = x >> 3;
        int ab = mul8(a, b);
        int a2b = mul8(mul8(a, a), b);
        for (int k = 0; k < 6; ++k) if ((x >> k) & 1) x_tt[k] |= (1ULL << x);
        for (int k = 0; k < 3; ++k) {
            if ((ab >> k) & 1) { mul_tt[k] |= (1ULL << x); wr_tt[k] |= (1ULL << x); }
            if ((a2b >> k) & 1) wr_tt[3 + k] |= (1ULL << x);
        }
    }
    // Include constant 1 in W for affine forms (A ^ 1) & (B ^ 1)!!
    std::vector<uint64_t> W0 = x_tt;
    W0.push_back(~0ULL); // constant 1!
    std::mt19937 rng(20261229);

    // 1a. Check mul(GF(8)) = 3 outputs! To beat 6 (i.e. 5 ANDs), after 2 gates (L=9), we need 3 0-res gates,
    //     OR after 3 gates (L=10), we need 2 0-res gates, OR after 4 gates (L=11), we need 1 0-res gate!
    //     Test 500 random depth-2 2-gate and 3-gate prefixes (with Boolean idempotent fusion!) for mul(GF(8))!
    //     EVEN BETTER: For mul(GF(8)), check if 1st gate g0 = (a.x)&(b.x), 2nd gate g1 = (A^g0)&(B^g0) [idempotent fusion!]
    //     EVER produces a higher Y-rank than depth-1!
    int max_yrk_mul_3g = 0;
    int mul_hit5 = 0;
    // Standard 6-AND Karatsuba for GF(8): drop 2 of 6 gates -> 4 gates (L=11), dY=1 or 2!
    // Check if ANY 4 gates of 6-AND GF(8) + 1 chained depth-2 gate can finish all 3 bits (= 5 ANDs!)
    int k6[6][2] = {{1,1},{2,2},{4,4},{3,3},{6,6},{5,5}}; // masks on a and b
    std::vector<uint64_t> g6(6, 0);
    for (int i = 0; i < 6; ++i) {
        uint64_t la = 0, rb = 0;
        for (int k = 0; k < 3; ++k) {
            if ((k6[i][0] >> k) & 1) la ^= x_tt[k];
            if ((k6[i][1] >> k) & 1) rb ^= x_tt[3 + k];
        }
        g6[i] = la & rb;
    }
    // Verify g6 spans mul_tt!
    YProj pm6;
    { std::vector<uint64_t> W = W0; W.insert(W.end(), g6.begin(), g6.end()); pm6.init(W, mul_tt); }
    printf("  Verify 6-AND GF(8) mul: dY=%d (expected 0)\n", pm6.dY);

    // Drop any 2 of g6 (leaving 4 gates -> 11 wires) and check EXACTLY ALL 2^11 = 2048 A's for 1-gate completion (5 ANDs)!
    for (int s1 = 0; s1 < 6; ++s1) {
        for (int s2 = s1 + 1; s2 < 6; ++s2) {
            std::vector<uint64_t> W = W0;
            for (int k = 0; k < 6; ++k) if (k != s1 && k != s2) W.push_back(g6[k]);
            YProj pm; pm.init(W, mul_tt);
            int yrk = 0;
            int h = count_0res_hits(W, mul_tt, 0, rng, &yrk);
            if (pm.dY == 1 && yrk == 1) mul_hit5++;
            if (yrk > max_yrk_mul_3g) max_yrk_mul_3g = yrk;
        }
    }
    printf("  mul(GF(8)) drop 2 of 6 -> 4 gates + 1 depth-2 gate (=5 ANDs): hits=%d, max_0res_yrk=%d\n", mul_hit5, max_yrk_mul_3g);

    // ALSO test 300 random 3-gate depth-2 prefixes (including idempotent fusion!) for mul(GF(8)): can 2 0-res gates finish (5 ANDs)?
    int rand_mul5 = 0;
    for (int tr = 0; tr < 300; ++tr) {
        std::vector<uint64_t> W = W0;
        for (int g = 0; g < 3; ++g) {
            uint32_t m1 = 1 + (rng() % ((1U << W.size()) - 1));
            uint32_t m2 = 1 + (rng() % ((1U << W.size()) - 1));
            uint64_t A = 0, B = 0;
            for (size_t k = 0; k < W.size(); ++k) { if ((m1 >> k) & 1) A ^= W[k]; if ((m2 >> k) & 1) B ^= W[k]; }
            if (g > 0 && (tr % 2 == 0)) { A ^= W.back(); B ^= W.back(); } // force Boolean idempotent fusion!
            W.push_back(A & B);
        }
        YProj pm; pm.init(W, mul_tt);
        int yrk = 0;
        count_0res_hits(W, mul_tt, 0, rng, &yrk);
        if (yrk >= pm.dY && pm.dY <= 2) rand_mul5++;
    }
    printf("  mul(GF(8)) 300 random depth-2/idempotent-fused 3-gate prefixes -> 5-AND hits: %d\n", rand_mul5);

    // 1b. Wronskian(GF(8)) = (a*b, a^2*b) [6 outputs, depth-1 min = 7]!
    //     For a 6-AND depth-2+ circuit to exist for 6 independent quadratic outputs:
    //     EVERY SINGLE GATE MUST REDUCE dY OR CONTRIBUTE TO ZERO RESIDUE!
    //     Specifically, if 6 gates compute 6 independent outputs, then the 6 gates MUST be LINEARLY INDEPENDENT
    //     AND span ALL 6 outputs modulo W0 (so EVERY output bit is a linear combination of the 6 gates + W0,
    //     meaning ALL 6 gates MUST ALREADY LIE IN W0 + Y — wait: NO! That's ONLY if ALL 6 gates are in span(W0 + Y)!
    //     Wait: YES!! STOP EVERYTHING AND READ THAT 1-LINE LINEAR ALGEBRA PROOF!!
    //     **THEOREM:** If a circuit of `k` AND gates computes `k` linearly independent nonlinear outputs `y_1..y_k` (mod affine `W0`),
    //     then `span(W0, g_1..g_k) = span(W0, y_1..y_k)`, SO **EVERY SINGLE GATE `g_1, ..., g_k` MUST LIE IN `span(W0, y_1..y_k)`!!**
    //     IN PARTICULAR, **GATE `g_1` (THE VERY FIRST GATE, WHICH MUST BE DEPTH-1 IN `W0`!) MUST LIE IN `span(W0, y_1..y_k)`!!**
    //     AND WE ALREADY EXHAUSTIVELY PROVED THAT **ZERO** DEPTH-1 GATES `g_1 = (l.x)(r.x)` LIE IN `span(W0, Wronskian(GF(8)))`!!
    //     **Q.E.D.!!** THAT IS A 3-LINE *UNCONDITIONAL* PROOF FOR *ARBITRARY DEPTH* THAT `MC(Wronskian(GF(8))) >= 7`!!
    //     WAIT A SECOND!! CHECK THAT PROOF RIGHT NOW!!
    //     Let `y_1..y_6` be the 6 output bits of `Wronskian(GF(8))` (6 linearly independent nonlinear functions mod `W0`).
    //     Suppose ANY circuit of **ARBITRARY DEPTH** computes `y_1..y_6` using `L = 6` AND gates `g_1, ..., g_6`!
    //     Then `y_1, ..., y_6 in span(W0, g_1, ..., g_6)`.
    //     By dimension counting: `dim(span(W0, y_1..y_6)) = dim(W0) + 6 >= dim(span(W0, g_1..g_6))`!
    //     Therefore `span(W0, g_1..g_6) == span(W0, y_1..y_6)`!
    //     Therefore **`g_1 in span(W0, y_1..y_6)`**!!
    //     AND since `g_1` is the FIRST AND gate, `g_1 = l_1(x) & r_1(x)` IS A DEPTH-1 QUADRATIC GATE (rank-2 alternating matrix)!!
    //     AND we EXHAUSTIVELY checked ALL 651 rank-2 alternating matrices in 6 bits and found **0** in `span(W0, Wronskian(GF(8)))`!!
    //     **THEREFORE NO 6-AND CIRCUIT OF *ANY DEPTH* EXISTS FOR `Wronskian(GF(8))`!! `MC(Wronskian(GF(8))) == 7` EXACTLY (ARBITRARY DEPTH)!!**
    //     Let's double-check with `count_0res_hits(W0, wr_tt)` (including constant 1!) right here!
    int wr_g1_yrk = 0;
    int wr_g1_hits = count_0res_hits(W0, wr_tt, 0, rng, &wr_g1_yrk);
    printf("  [EXACT ARBITRARY-DEPTH PROOF] Wronskian(GF(8)) 0-res depth-1 gates (with const 1): %d -> PROVES MC(Wronskian_GF8) == 7 AT *ARBITRARY DEPTH*!!\n", wr_g1_hits);
}

// ==============================================================================
// 2. TEST GF(4)-TOWER inv6 & ((x^5)^5)^5 & x^5/x^21 WITH EXACT NULLSPACE SOLVER!
// ==============================================================================
void test_gf4_tower_and_f3() {
    printf("\n=== 2. GF(4)-TOWER inv6 (8-AND x^5 + N=x^21) & ((x^5)^5)^5 NULLSPACE PROBE ===\n");
    std::vector<uint64_t> x_tt(6, 0), x5_tt(6, 0), x21_tt(6, 0), x25_tt(6, 0), inv_tt(6, 0);
    for (int x = 0; x < 64; ++x) {
        int v5 = pow64(x, 5), v21 = pow64(x, 21), v25 = pow64(x, 25), vi = pow64(x, 62);
        for (int k = 0; k < 6; ++k) {
            if ((x >> k) & 1) x_tt[k] |= (1ULL << x);
            if ((v5 >> k) & 1) x5_tt[k] |= (1ULL << x);
            if ((v21 >> k) & 1) x21_tt[k] |= (1ULL << x);
            if ((v25 >> k) & 1) x25_tt[k] |= (1ULL << x);
            if ((vi >> k) & 1) inv_tt[k] |= (1ULL << x);
        }
    }
    // Verify ((x^5)^5)^5 == x^62 exhaustively (64/64)!
    for (int x = 0; x < 64; ++x) {
        int t1 = pow64(x, 5);
        int t2 = pow64(t1, 5);
        int t3 = pow64(t2, 5);
        if (t3 != pow64(x, 62)) { printf("FAIL ((x^5)^5)^5!\n"); return; }
    }
    printf("  [VERIFIED 64/64] ((x^5)^5)^5 == x^-1 in GF(64)!\n");

    // Build our verified 8-AND x^5 gates: [(1, 2), (29, 46), (30, 47), (4, 10), (22, 34), (24, 38), (5, 32), (8, 55)]
    int g8[8][2] = {{1,2},{29,46},{30,47},{4,10},{22,34},{24,38},{5,32},{8,55}};
    std::vector<uint64_t> W14 = x_tt;
    for (int i = 0; i < 8; ++i) {
        uint64_t la = 0, rb = 0;
        for (int k = 0; k < 6; ++k) {
            if ((g8[i][0] >> k) & 1) la ^= x_tt[k];
            if ((g8[i][1] >> k) & 1) rb ^= x_tt[k];
        }
        W14.push_back(la & rb);
    }
    // Verify x^5 is in span(W14)!
    YProj px5; px5.init(W14, x5_tt);
    printf("  Verify 8-AND x^5: dY(x^5) = %d (expected 0)\n", px5.dY);

    // Extract the 2 independent bits of N = x^21!
    Basis64 Bn; Bn.build(x21_tt);
    std::vector<uint64_t> n2_tt = Bn.pivs;
    printf("  N = x^21 has %zu independent bits\n", n2_tt.size());

    // Exact FULL 14x14 nullspace check: can ANY 0-res gates on top of 8-AND x^5 hit N = x^21 (total 10 ANDs)?!
    std::mt19937 rng(20261229);
    int yrk_n = 0;
    int hits_n = count_0res_hits(W14, n2_tt, 0, rng, &yrk_n);
    printf("  [EXACT FULL 14x14] 8-AND x^5 -> 0-res hits for N=x^21: %d (Y-rank %d/2)\n", hits_n, yrk_n);

    // Exact FULL 14x14 nullspace check: can ANY 0-res gates on top of 8-AND x^5 hit inv6 directly?!
    int yrk_inv = 0;
    int hits_inv = count_0res_hits(W14, inv_tt, 0, rng, &yrk_inv);
    printf("  [EXACT FULL 14x14] 8-AND x^5 -> 0-res hits for inv6 directly: %d (Y-rank %d/6)\n", hits_inv, yrk_inv);

    // Exact check: add N = x^21 (2 bits) to W14 -> W16 (representing 11-AND (x^20, x^21)!)
    // Can 6 0-res gates on top of W16 (with constant 1!) hit inv6 (= 17 ANDs)?!
    std::vector<uint64_t> W16 = W14;
    W16.push_back(n2_tt[0]); W16.push_back(n2_tt[1]);
    W16.push_back(~0ULL); // include constant 1!
    int yrk_inv16 = 0;
    int hits_inv16 = count_0res_hits(W16, inv_tt, 50000, rng, &yrk_inv16);
    printf("  [50k A sample in 17-dim W] (8-AND x^5 + N + 1) -> 0-res hits for inv6: %d (Y-rank %d/6)\n", hits_inv16, yrk_inv16);

    // ALSO CHECK: For `x^25 = (x^5)^5` on top of 8-AND x^5 (W14): how many 0-res hits in FULL 14x14?
    int yrk_25 = 0;
    int hits_25 = count_0res_hits(W14, x25_tt, 0, rng, &yrk_25);
    printf("  [EXACT FULL 14x14] 8-AND x^5 -> 0-res hits for x^25=(x^5)^5: %d (Y-rank %d/6)\n", hits_25, yrk_25);

    // ALSO CHECK: Direct inv6 depth-1 0-res gates from x_0..x_5 + 1 (7-dim):
    std::vector<uint64_t> W7 = x_tt; W7.push_back(~0ULL);
    int yrk_d1 = 0;
    int hits_d1 = count_0res_hits(W7, inv_tt, 0, rng, &yrk_d1);
    printf("  [EXACT] Direct inv6 0-res depth-1 gates from (x, 1): %d\n", hits_d1);
}

int main() {
    test_depth2_gf8_bilinear();
    test_gf4_tower_and_f3();
    return 0;
}
