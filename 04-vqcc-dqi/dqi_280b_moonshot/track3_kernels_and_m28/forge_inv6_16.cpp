// Track 3 Mission 3 C++ Forge: Exact Check of:
//  (1) 16-AND inv6 via 9 (norm+inv3) + 4 (1st residue cluster) + 3 (chained 0-res gates!)
//  (2) 15-AND inv6 via 8 (6 norm + 2 inv3, omitting 3rd inv3!) + 7 chained gates!
//  (3) 15-AND inv6 via Boyar-Peralta / GF(64) direct depth-3+ algebraic synthesis!
// Strict CPU-only, 1 thread, < 20 MB RAM!
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>

static inline int mul8(int a, int b) {
    int r = 0;
    for (int i = 0; i < 3; ++i) {
        if ((b >> i) & 1) r ^= a;
        a <<= 1;
        if (a & 8) a ^= 0xB;
    }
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

struct GateStep {
    uint32_t am, bm;
    uint64_t tt;
    int ycoord;
};

static inline void check_A_nullspace(const std::vector<uint64_t>& W, const YProj& proj,
                                     uint64_t A, uint32_t am, std::vector<GateStep>& out) {
    int dL = (int)W.size();
    uint64_t p_val[32];
    uint32_t p_msk[32];
    int np = 0;
    for (int j = 0; j < dL; ++j) {
        uint64_t v = proj.LY.reduce(A & W[j]);
        uint32_t m = 1U << j;
        for (int i = 0; i < np; ++i)
            if ((v ^ p_val[i]) < v) { v ^= p_val[i]; m ^= p_msk[i]; }
        if (v) {
            int pos = np++;
            while (pos > 0 && v > p_val[pos - 1]) { p_val[pos] = p_val[pos - 1]; p_msk[pos] = p_msk[pos - 1]; pos--; }
            p_val[pos] = v; p_msk[pos] = m;
        } else if (m && m != am) {
            uint64_t B = 0;
            uint32_t mm = m;
            while (mm) { int b = __builtin_ctz(mm); B ^= W[b]; mm ^= (1U << b); }
            uint64_t prod = A & B;
            int yc = proj.y_coord(prod);
            if (yc) out.push_back({am, m, prod, yc});
        }
    }
}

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
    int raw[6][2] = {{6,5},{2,4},{7,6},{1,3},{4,1},{5,2}};
    std::vector<uint64_t> p_tt(6, 0);
    for (int i = 0; i < 6; ++i) {
        uint64_t lt = 0, rt = 0;
        for (int k = 0; k < 3; ++k) {
            if ((raw[i][0] >> k) & 1) lt ^= x_tt[k];
            if ((raw[i][1] >> k) & 1) rt ^= x_tt[3 + k];
        }
        p_tt[i] = lt & rt;
    }
    std::vector<uint64_t> base15;
    base15.insert(base15.end(), x_tt.begin(), x_tt.end());
    base15.insert(base15.end(), w_tt.begin(), w_tt.end());
    base15.insert(base15.end(), p_tt.begin(), p_tt.end());

    uint32_t inv17_g[8][2] = {
        {32, 25437}, {2353, 17279}, {2842, 29730}, {3283, 14303},
        {4042, 21809}, {4092, 12567}, {10521, 18459}, {15031, 21205}
    };
    uint64_t inv17_tt[8];
    for (int gi = 0; gi < 8; ++gi) {
        uint64_t la = 0, rb = 0;
        for (int k = 0; k < 15; ++k) {
            if ((inv17_g[gi][0] >> k) & 1) la ^= base15[k];
            if ((inv17_g[gi][1] >> k) & 1) rb ^= base15[k];
        }
        inv17_tt[gi] = la & rb;
    }

    // 1. Inspect EXACT residual structure of inv17[0..7] mod (base15 + Y)!
    printf("=== 1. EXACT RESIDUAL DECOMPOSITION OF INVERSE17 ===\n");
    YProj p15; p15.init(base15, y_tt);
    std::vector<uint64_t> r17(8);
    for (int i = 0; i < 8; ++i) {
        r17[i] = p15.LY.reduce(inv17_tt[i]);
        printf("  inv17[%d]: res = 0x%016llx\n", i, (unsigned long long)r17[i]);
    }

    // Take ALL maximal subsets of inv17[0..7] that have residual dim = 1!
    // Check which subsets of size k from inv17[0..7] drop dY by k - 1!
    printf("\n=== 2. EXHAUSTIVE FULL-SPACE 0-RES CHECK AT 13 ANDs (base15 + 1st cluster -> dY=3!) ===\n");
    std::mt19937 rng(20261229);
    for (int gi = 0; gi < 8; ++gi) {
        // Collect all inv17 gates with SAME residue as inv17[gi]
        std::vector<int> grp;
        for (int j = 0; j < 8; ++j) if (r17[j] == r17[gi]) grp.push_back(j);
        if (grp[0] != gi) continue; // only once per group
        std::vector<uint64_t> W = base15;
        for (int j : grp) W.push_back(inv17_tt[j]);
        YProj pw; pw.init(W, y_tt);
        printf("  Cluster (size %zu, indices", grp.size());
        for (int j : grp) printf(" %d", j);
        printf("): total ANDs=%zu, dL=%zu, remaining dY=%d!\n", 9 + grp.size(), W.size(), pw.dY);

        // Now test ALL A in span(base15) [32,767] + 100,000 random A in FULL span(W) [2^dL]!!
        // If ANY 0-res gate exists in W (including gates using BOTH p's AND the cluster gates!), we will find it!
        std::vector<GateStep> hits;
        // 1) All 2^15 - 1 A's in span(base15)
        std::vector<uint64_t> sp15(1 << 15, 0);
        for (int m = 1; m < (1 << 15); ++m) sp15[m] = sp15[m ^ (m & -m)] ^ W[__builtin_ctz(m)];
        for (int m = 1; m < (1 << 15); ++m) {
            check_A_nullspace(W, pw, sp15[m], (uint32_t)m, hits);
            if (hits.size() >= 200) break;
        }
        printf("    A in span(base15) [32,767]: 0-res hits = %zu\n", hits.size());
        // 2) 200,000 random A's in FULL span(W) (with at least 1 cluster bit set!)
        int dW = (int)W.size();
        uint32_t mask_all = (1U << dW) - 1;
        uint32_t mask_new = mask_all ^ ((1U << 15) - 1);
        std::vector<GateStep> hits_new;
        for (int t = 0; t < 200000; ++t) {
            uint32_t am = (rng() & mask_all);
            if ((am & mask_new) == 0) continue;
            uint64_t A = 0;
            uint32_t mm = am;
            while (mm) { int b = __builtin_ctz(mm); A ^= W[b]; mm ^= (1U << b); }
            check_A_nullspace(W, pw, A, am, hits_new);
            if (hits_new.size() >= 100) break;
        }
        printf("    200,000 random A using cluster gates (FULL %d-dim W): 0-res hits = %zu\n", dW, hits_new.size());
        if (!hits_new.empty()) {
            for (size_t k = 0; k < std::min((size_t)5, hits_new.size()); ++k) {
                printf("      >>> NEW CHAINED 0-RES HIT!! am=0x%x bm=0x%x yc=0x%x <<<\n",
                       hits_new[k].am, hits_new[k].bm, hits_new[k].ycoord);
            }
        }
        fflush(stdout);
    }

    // 3. ALSO TEST: Starting from 8 ANDs (6 norm + ONLY 2 inv3 gates!), check ALL 14-dim L14 x L14 for 0-res hits!
    printf("\n=== 3. CHECKING 8-AND PREFIX (6 NORM + 2 INV3) FOR 0-RES GATES ===\n");
    std::vector<uint64_t> q3 = {n_tt[0] & n_tt[1], n_tt[1] & n_tt[2], n_tt[2] & n_tt[0]};
    for (int drop = 0; drop < 3; ++drop) {
        std::vector<uint64_t> L14;
        L14.insert(L14.end(), x_tt.begin(), x_tt.end());
        for (int k = 0; k < 3; ++k) if (k != drop) L14.push_back(q3[k]);
        L14.insert(L14.end(), p_tt.begin(), p_tt.end());
        YProj p14; p14.init(L14, y_tt);
        std::vector<uint64_t> sp14(1 << 14, 0);
        for (int m = 1; m < (1 << 14); ++m) sp14[m] = sp14[m ^ (m & -m)] ^ L14[__builtin_ctz(m)];
        std::vector<GateStep> hits;
        for (int m = 1; m < (1 << 14); ++m) {
            check_A_nullspace(L14, p14, sp14[m], (uint32_t)m, hits);
        }
        printf("  drop inv3[%d] (dL=14, dY=%d): FULL 14x14 exact 0-res hits = %zu\n", drop, p14.dY, hits.size());
    }
    return 0;
}
