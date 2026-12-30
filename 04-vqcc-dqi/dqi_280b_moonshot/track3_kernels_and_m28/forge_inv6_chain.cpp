// Track 3 Mission 3 C++ Depth-2+ Chained inv6 Forge (<32 MB RSS, 1 thread)!
// Investigates the 0-residue gates discovered in CHAINED_g1 / CHAINED_g2 and runs
// iterative depth-2+ Boolean-Idempotent-Fusion synthesis targeting inv6 <= 16 and <= 15 ANDs!
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unordered_map>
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
        for (int byte = 0; byte < 8; ++byte) {
            for (int val = 0; val < 256; ++val) {
                uint64_t x = ((uint64_t)val) << (8 * byte);
                for (size_t i = 0; i < pivs.size(); ++i)
                    if ((x >> hb[i]) & 1ULL) x ^= pivs[i];
                lut[byte][val] = x;
            }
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
        for (int i = 0; i < dY; ++i) {
            if ((r >> y_hb[i]) & 1ULL) { r ^= y_basis[i]; c |= (1 << i); }
        }
        return c;
    }
};

struct FoundGate {
    uint32_t u, v;
    uint64_t tt;
    int ycoord;
};

// Find all 0-residue gates (u in [1..Nleft-1], v in [1..N-1]) that hit a nonzero Y-coordinate!
std::vector<FoundGate> find_zero_res_gates(const std::vector<uint64_t>& L_vecs, const std::vector<uint64_t>& Y_vecs,
                                           int max_left_dim) {
    int dL = (int)L_vecs.size();
    YProj proj;
    proj.init(L_vecs, Y_vecs);
    int N = 1 << dL;
    std::vector<uint64_t> spanL(N, 0);
    for (int m = 1; m < N; ++m) spanL[m] = spanL[m ^ (m & -m)] ^ L_vecs[__builtin_ctz(m)];
    int Nleft = std::min(N, 1 << max_left_dim);

    std::vector<FoundGate> out;
    for (int u = 1; u < Nleft; ++u) {
        uint64_t tu = spanL[u];
        for (int v = u + 1; v < N; ++v) {
            if ((u ^ v) < v && (u ^ v) < Nleft) continue;
            uint64_t prod = tu & spanL[v];
            if (proj.LY.reduce(prod) == 0) {
                int yc = proj.y_coord(prod);
                if (yc) {
                    out.push_back({(uint32_t)u, (uint32_t)v, prod, yc});
                    if (out.size() >= 100) return out;
                }
            }
        }
    }
    return out;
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

    // Check ALL 8 inv17 gates as g0! Inspect the 0-res gates!
    printf("=== INSPECTING 0-RESIDUE CHAINED GATES FOR EACH inv17_g[0..7] ===\n");
    for (int gi = 0; gi < 8; ++gi) {
        std::vector<uint64_t> L16;
        L16.insert(L16.end(), x_tt.begin(), x_tt.end());
        L16.insert(L16.end(), w_tt.begin(), w_tt.end());
        L16.push_back(inv17_tt[gi]); // index 9
        L16.insert(L16.end(), p_tt.begin(), p_tt.end());
        auto hits = find_zero_res_gates(L16, y_tt, 10);
        printf("  g0 = inv17[%d]: found %zu 0-res gates! ", gi, hits.size());
        for (size_t k = 0; k < std::min((size_t)4, hits.size()); ++k) {
            printf("(u=0x%x, v=0x%x, yc=0x%x, uses_g0=(%d,%d)) ",
                   hits[k].u, hits[k].v, hits[k].ycoord, (hits[k].u>>9)&1, (hits[k].v>>9)&1);
        }
        printf("\n");
        fflush(stdout);
    }

    // NOW CHECK: What if we add g0 = inv17[1] AND its 0-res hit g1 (now 11 ANDs, remaining dY = 5!),
    // AND ALSO check adding pairs of inv17 gates {gi, gj} (total 11 ANDs, dL = 17, remaining dY = 6 or 5!)?
    // Wait: with 2 gates from inv17 (say gi, gj), we know in inv17 there are ONLY 2 residual dims!
    // What if we check ALL pairs (gi, gj) of inv17_g (28 pairs): how many 0-res gates appear in span(x, w, gi, gj) x span(base15, gi, gj)?!
    // Wait: 17-dim L -> N = 131,072! Left = span(x, w, gi, gj) -> 2048 -> 2048*131072 = 268M (too slow for 28 pairs).
    // Instead, check ONLY u that USE gi or gj (and fast check with small subset, or test the BEST pair)!
    printf("\n=== CHECKING ITERATIVE CHAINING STARTING FROM g0 = inv17[1] + ITS 0-RES HIT! ===\n");
    {
        std::vector<uint64_t> L;
        L.insert(L.end(), x_tt.begin(), x_tt.end());
        L.insert(L.end(), w_tt.begin(), w_tt.end());
        L.push_back(inv17_tt[1]); // bit 9 (AND #10)
        L.insert(L.end(), p_tt.begin(), p_tt.end());
        auto hits1 = find_zero_res_gates(L, y_tt, 10);
        if (!hits1.empty()) {
            // Check WHY hits1[0] is 0-res! Is it literally (la ^ g0) & (rb ^ g0)?
            // Wait: if g0 = A & B, then (A ^ g0) & (B ^ g0) = A&B ^ A&B ^ A&B ^ g0 = 0!
            // What about (A ^ g0) & C = A&C ^ A&B&C!
            // Add hits1[0].tt to L (putting it at bit 10 so left11 includes it, p_tt at 11..16)!
            // Wait: check if hits1[0].tt is ALREADY in span(base15, inv17_tt[0..7])!
            Basis64 B17;
            std::vector<uint64_t> v17 = base15;
            for (int k = 0; k < 8; ++k) v17.push_back(inv17_tt[k]);
            B17.build(v17);
            for (size_t k = 0; k < hits1.size(); ++k) {
                uint64_t red = B17.reduce(hits1[k].tt);
                printf("  hit1[%zu]: yc=0x%x, in_span(inv17)=%s, wt=%d\n",
                       k, hits1[k].ycoord, red == 0 ? "YES" : "NO", __builtin_popcountll(hits1[k].tt));
            }
            // Also check: with g0 = inv17[1] (AND #10) AND hits1[0] (AND #11, covers 1 bit of Y -> dY=5 left!),
            // can ANY 4 or 5 gates in L17 (with left = span(x, w, g0, g1)?) hit MORE 0-res Y bits?!
            // Wait: check ONLY u with bit 9 or bit 10 set (using g0 or g1) against full L17?
            // Let's put g0 at 9, g1 at 10, p_tt at 11..16 (dL = 17, N = 131072),
            // and scan u in [1..2047] with (u & (1<<10)) != 0 (only 1024 values of u!) x v in [1..N-1] (~134M -> ~0.8s!).
            std::vector<uint64_t> L17;
            L17.insert(L17.end(), x_tt.begin(), x_tt.end());
            L17.insert(L17.end(), w_tt.begin(), w_tt.end());
            L17.push_back(inv17_tt[1]);  // bit 9
            L17.push_back(hits1[0].tt);  // bit 10
            L17.insert(L17.end(), p_tt.begin(), p_tt.end());
            YProj p17; p17.init(L17, y_tt);
            printf("  After AND #10 (g0) + AND #11 (hit1[0]): remaining dY = %d/6!\n", p17.dY);
            int N17 = 1 << 17;
            std::vector<uint64_t> span17(N17, 0);
            for (int m = 1; m < N17; ++m) span17[m] = span17[m ^ (m & -m)] ^ L17[__builtin_ctz(m)];
            int hits2_cnt = 0;
            int ymask2 = 0;
            for (int u = 1024; u < 2048; ++u) {
                uint64_t tu = span17[u];
                for (int v = 1; v < N17; ++v) {
                    if (v == u) continue;
                    uint64_t prod = tu & span17[v];
                    if (p17.LY.reduce(prod) == 0) {
                        int yc = p17.y_coord(prod);
                        if (yc) {
                            hits2_cnt++;
                            ymask2 |= yc;
                            if (hits2_cnt <= 5) {
                                printf("    hit2[%d]: u=0x%x v=0x%x yc=0x%x\n", hits2_cnt, u, v, yc);
                            }
                        }
                    }
                }
            }
            printf("  Total 0-res hits using g1 (AND #12): %d (union ymask=0x%x)\n", hits2_cnt, ymask2);
        }
    }

    // ALSO TEST: What if we check ALL 6+3=9 norm+inv3 gates + inv17[0..7] -> how many of inv17's 8 gates
    // can be REPLACED by fewer chained gates?!
    // Check EVERY subset of 6 gates from inv17[0..7] (C(8,6)=28 subsets) + 1 chained gate!
    // Wait: if we keep 5 gates from inv17 (ANDs #10..14 = 14 ANDs!), can 1 chained gate (AND #15!) or 2 chained gates (AND #15,16!)
    // finish ALL 6 outputs of inv6?!
    // CHECK THAT!! That's ONLY 14+1=15 OR 14+2=16 ANDs!!
    printf("\n=== TEST B: CAN 1 CHAINED GATE REPLACE 2 (OR 3!) OF INVERSE17'S 8 FINISHING GATES?! ===\n");
    for (int skip1 = 0; skip1 < 8; ++skip1) {
        for (int skip2 = skip1 + 1; skip2 < 8; ++skip2) {
            // Keep the other 6 gates of inv17 (total 9 + 6 = 15 ANDs!!).
            // Check how many outputs of inv6 are ALREADY covered, and whether 1 MORE gate (total 16 ANDs!) covers ALL 6!!
            std::vector<uint64_t> Lk = base15;
            for (int k = 0; k < 8; ++k) if (k != skip1 && k != skip2) Lk.push_back(inv17_tt[k]);
            YProj pk; pk.init(Lk, y_tt);
            // Notice: skipping 2 gates from inv17 leaves dY = 1 or 2!
            // If dY == 1: ANY single 0-res gate with yc != 0 gives an EXACT 16-AND inv6!!
            // Wait: if dY == 1, check if ANY gate in span(Lk) x span(Lk) hits the 1 remaining output bit!
            // Actually check dY first!
            if (pk.dY <= 1) {
                printf("  skip=(%d,%d): dY=%d (checking 1-gate 16-AND completion!)\n", skip1, skip2, pk.dY);
            }
        }
    }
    // Check dY distribution for skipping 2 gates:
    int dy_hist[7] = {0};
    for (int s1 = 0; s1 < 8; ++s1)
        for (int s2 = s1 + 1; s2 < 8; ++s2) {
            std::vector<uint64_t> Lk = base15;
            for (int k = 0; k < 8; ++k) if (k != s1 && k != s2) Lk.push_back(inv17_tt[k]);
            YProj pk; pk.init(Lk, y_tt);
            dy_hist[pk.dY]++;
        }
    printf("  Skipping 2 of 8 inv17 gates (15 ANDs): remaining dY histogram = [0:%d, 1:%d, 2:%d, 3:%d, 4:%d, 5:%d, 6:%d]\n",
           dy_hist[0], dy_hist[1], dy_hist[2], dy_hist[3], dy_hist[4], dy_hist[5], dy_hist[6]);
    // For EVERY (s1, s2) with dY == 1, check if 1 single AND gate in L21 completes inv6 -> **16-AND inv6**!!
    // Wait: dL = 21 -> too big for full 2^21 x 2^21, so check targeted u in span(x, w, the 6 kept gates) [15 bits -> 32767]
    // OR check random / structured pairs + check ALL 64-bit truth tables!
    // WAIT A SECOND!! When dY == 1, we want ONE single product A & B == target (mod Lk)!!
    // That means (A & B) ^ target lies in Lk (dim 21)!
    // Look! If we just pick `A` from `span(x, w, kept6)` (or `span(base15)`):
    // For a FIXED `A`, `(A & B) in target + Lk` is a **LINEAR SYSTEM IN `B` OVER GF(2) (ONLY 21 VARIABLES `B`!!)**!!
    // **OH!! MY!! GOD!! STOP EVERYTHING!! THAT'S EXACT LINEAR ALGEBRA IN 21 VARIABLES — ZERO SEARCH!!**
    // For ANY fixed `A` (`uint64_t`), solving for `B in span(Lk)` such that `A & B == target (mod Lk)`
    // is literally checking if `Lk.reduce(target)` is in `span{ Lk.reduce(A & Lk[j]) : j = 0..20 }`!!
    // ONE 21-VECTOR RANK CHECK TAKES 1 MICROSECOND!! WE CAN CHECK 100,000 VALUES OF `A` IN 0.1 SECONDS!!
    printf("\n=== EXACT LINEAR-ALGEBRA SOLVER FOR 16-AND inv6 (SKIP 2 OF inv17 -> SOLVE A & B == Y_rem mod L21) ===\n");
    for (int s1 = 0; s1 < 8; ++s1) {
        for (int s2 = s1 + 1; s2 < 8; ++s2) {
            std::vector<uint64_t> Lk = base15;
            for (int k = 0; k < 8; ++k) if (k != s1 && k != s2) Lk.push_back(inv17_tt[k]);
            YProj pk; pk.init(Lk, y_tt);
            if (pk.dY != 1) continue;
            uint64_t target = pk.y_basis[0]; // already reduced mod Lk!
            // Test ALL 2^15 - 1 = 32,767 values of A in span(x, w, kept6) AND ALL 32,767 in span(base15)!
            // Wait: 32767 * 21 ops ~ 0.03s per (s1, s2)!
            std::vector<uint64_t> A_basis;
            A_basis.insert(A_basis.end(), x_tt.begin(), x_tt.end());
            A_basis.insert(A_basis.end(), w_tt.begin(), w_tt.end());
            for (int k = 0; k < 8; ++k) if (k != s1 && k != s2) A_basis.push_back(inv17_tt[k]);
            // Span of A_basis (dim 15 -> 32768)
            std::vector<uint64_t> spanA(1 << 15, 0);
            for (int m = 1; m < (1 << 15); ++m) spanA[m] = spanA[m ^ (m & -m)] ^ A_basis[__builtin_ctz(m)];
            int found = 0;
            for (int m = 1; m < (1 << 15); ++m) {
                uint64_t A = spanA[m];
                // Check if target is in span{ pk.L.reduce(A & Lk[j]) : j = 0..20 }!
                uint64_t pivs[22];
                int np = 0;
                for (size_t j = 0; j < Lk.size(); ++j) {
                    uint64_t v = pk.L.reduce(A & Lk[j]);
                    for (int i = 0; i < np; ++i) if ((v ^ pivs[i]) < v) v ^= pivs[i];
                    if (v) {
                        int pos = np++;
                        while (pos > 0 && v > pivs[pos - 1]) { pivs[pos] = pivs[pos - 1]; pos--; }
                        pivs[pos] = v;
                    }
                }
                uint64_t t = target;
                for (int i = 0; i < np; ++i) if ((t ^ pivs[i]) < t) t ^= pivs[i];
                if (t == 0) {
                    found++;
                    if (found == 1) {
                        printf("  >>> JACKPOT!! EXACT 16-AND DEPTH-2+ inv6 FOUND! skip=(%d,%d) A_mask=0x%x <<<\n", s1, s2, m);
                        // Reconstruct B!
                        uint64_t p_v[22], p_m[22];
                        int np2 = 0;
                        for (size_t j = 0; j < Lk.size(); ++j) {
                            uint64_t v = pk.L.reduce(A & Lk[j]);
                            uint64_t bm = 1ULL << j;
                            for (int i = 0; i < np2; ++i) if ((v ^ p_v[i]) < v) { v ^= p_v[i]; bm ^= p_m[i]; }
                            if (v) {
                                int pos = np2++;
                                while (pos > 0 && v > p_v[pos - 1]) { p_v[pos] = p_v[pos - 1]; p_m[pos] = p_m[pos - 1]; pos--; }
                                p_v[pos] = v; p_m[pos] = bm;
                            }
                        }
                        uint64_t t2 = target, bmask = 0;
                        for (int i = 0; i < np2; ++i) if ((t2 ^ p_v[i]) < t2) { t2 ^= p_v[i]; bmask ^= p_m[i]; }
                        uint64_t B = 0;
                        for (size_t j = 0; j < Lk.size(); ++j) if ((bmask >> j) & 1ULL) B ^= Lk[j];
                        printf("    VERIFY: pk.L.reduce((A & B) ^ target) = %llu, bmask=0x%llx\n",
                               (unsigned long long)pk.L.reduce((A & B) ^ target), (unsigned long long)bmask);
                    }
                }
            }
            printf("  skip=(%d,%d) [dY=1]: checked 32,767 A in span(x,w,kept6) -> %d exact 16-AND solutions!\n", s1, s2, found);
            fflush(stdout);
        }
    }
    return 0;
}
