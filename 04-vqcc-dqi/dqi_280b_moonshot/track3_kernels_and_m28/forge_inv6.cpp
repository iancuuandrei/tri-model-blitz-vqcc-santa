// Track 3 Mission 3 C++ Forge: Ultra-Fast, Low-Memory (<32 MB RSS, 1 thread) Depth-2+ inv6 <= 15/16 Search!
// Uses 2-pass 16M-slot 4-bit counting Bloom filter (8 MB RAM) + 8-byte RREF LUT (16 KB L1 cache).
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
    while (e) {
        if (e & 1) r = mul8(r, p);
        p = mul8(p, p);
        e >>= 1;
    }
    return r;
}

static inline int norm8(int a, int b) {
    return mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b));
}

static inline int inv64_tower(int x) {
    int a = x & 7, b = x >> 3;
    int w = inv8(norm8(a, b));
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
            if (v) {
                pivs.push_back(v);
                std::sort(pivs.begin(), pivs.end(), std::greater<uint64_t>());
            }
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

    int rank_with(const std::vector<uint64_t>& extra) const {
        std::vector<uint64_t> tmp;
        for (uint64_t v : extra) {
            v = reduce(v);
            for (uint64_t p : tmp) if ((v ^ p) < v) v ^= p;
            if (v) { tmp.push_back(v); std::sort(tmp.begin(), tmp.end(), std::greater<uint64_t>()); }
        }
        return (int)tmp.size();
    }
};

struct YProjector {
    Basis64 L, LY;
    uint64_t y_basis[6];
    int y_hb[6];

    void init(const std::vector<uint64_t>& L_vecs, const std::vector<uint64_t>& Y_vecs) {
        L.build(L_vecs);
        std::vector<uint64_t> all = L_vecs;
        all.insert(all.end(), Y_vecs.begin(), Y_vecs.end());
        LY.build(all);
        std::vector<uint64_t> ry;
        for (uint64_t y : Y_vecs) {
            uint64_t v = L.reduce(y);
            for (uint64_t p : ry) if ((v ^ p) < v) v ^= p;
            if (v) { ry.push_back(v); std::sort(ry.begin(), ry.end(), std::greater<uint64_t>()); }
        }
        for (int i = 0; i < 6; ++i) {
            int b = 63 - __builtin_clzll(ry[i]);
            for (int j = 0; j < 6; ++j) if (i != j && ((ry[j] >> b) & 1ULL)) ry[j] ^= ry[i];
        }
        for (int i = 0; i < 6; ++i) { y_basis[i] = ry[i]; y_hb[i] = 63 - __builtin_clzll(ry[i]); }
    }

    inline int y_coord(uint64_t v) const {
        uint64_t r = L.reduce(v);
        int c = 0;
        for (int i = 0; i < 6; ++i) {
            if ((r >> y_hb[i]) & 1ULL) { r ^= y_basis[i]; c |= (1 << i); }
        }
        return c;
    }
};

static inline uint32_t hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return (uint32_t)(x ^ (x >> 33));
}

// Global 8 MB counting Bloom filter (16M 4-bit counters -> strictly 8 MB RAM!)
static constexpr uint32_t BLOOM_SLOTS = 1U << 24; // 16,777,216 slots
static constexpr uint32_t BLOOM_MASK = BLOOM_SLOTS - 1;
static uint8_t bloom_buf[BLOOM_SLOTS / 2]; // 8 MB!

static inline uint8_t bloom_get(uint32_t idx) {
    uint8_t b = bloom_buf[idx >> 1];
    return (idx & 1) ? (b >> 4) : (b & 15);
}
static inline void bloom_inc(uint32_t idx) {
    uint8_t& b = bloom_buf[idx >> 1];
    if (idx & 1) {
        if ((b >> 4) < 15) b += 16;
    } else {
        if ((b & 15) < 15) b += 1;
    }
}

void probe_space_lowmem(const char* label, const std::vector<uint64_t>& L_vecs, const std::vector<uint64_t>& Y_vecs,
                        int max_left_dim, bool check_triples) {
    int dL = (int)L_vecs.size();
    YProjector proj;
    proj.init(L_vecs, Y_vecs);
    int dY = (int)proj.LY.pivs.size() - (int)proj.L.pivs.size();
    if (dY != 6) {
        printf("[%s] dY=%d (skip)\n", label, dY);
        return;
    }

    int N = 1 << dL;
    std::vector<uint64_t> spanL(N, 0);
    for (int m = 1; m < N; ++m) {
        int lsb = m & -m;
        spanL[m] = spanL[m ^ lsb] ^ L_vecs[__builtin_ctz(lsb)];
    }
    int Nleft = std::min(N, 1 << max_left_dim);

    // PASS 1: 8 MB Bloom filter to identify repeated residues (count >= 2) and 0-residue gates!
    memset(bloom_buf, 0, sizeof(bloom_buf));
    std::vector<std::pair<uint32_t, uint32_t>> zero_gates;
    std::vector<int> zero_yvecs;
    long long pairs = 0;

    for (int u = 1; u < Nleft; ++u) {
        uint64_t tu = spanL[u];
        for (int v = u + 1; v < N; ++v) {
            if ((u ^ v) < v && (u ^ v) < Nleft) continue;
            pairs++;
            uint64_t prod = tu & spanL[v];
            uint64_t res = proj.LY.reduce(prod);
            if (res == 0) {
                int yc = proj.y_coord(prod);
                if (yc) {
                    if (zero_gates.size() < 64) zero_gates.push_back({(uint32_t)u, (uint32_t)v});
                    int x = yc;
                    for (int p : zero_yvecs) if ((x ^ p) < x) x ^= p;
                    if (x) { zero_yvecs.push_back(x); std::sort(zero_yvecs.begin(), zero_yvecs.end(), std::greater<int>()); }
                }
            } else {
                bloom_inc(hash64(res) & BLOOM_MASK);
            }
        }
    }

    // PASS 2: Collect ONLY residues with Bloom count >= 4 (for 7-gate res-dim-1 need >= 7; for triples need >= 2)
    int min_bloom = check_triples ? 3 : 5;
    std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> buckets;
    buckets.reserve(1 << 16);
    for (int u = 1; u < Nleft; ++u) {
        uint64_t tu = spanL[u];
        for (int v = u + 1; v < N; ++v) {
            if ((u ^ v) < v && (u ^ v) < Nleft) continue;
            uint64_t prod = tu & spanL[v];
            uint64_t res = proj.LY.reduce(prod);
            if (res && bloom_get(hash64(res) & BLOOM_MASK) >= min_bloom) {
                if (buckets.size() < 200000 || buckets.find(res) != buckets.end()) {
                    auto& vec = buckets[res];
                    if (vec.size() < 16) vec.push_back({(uint32_t)u, (uint32_t)v});
                }
            }
        }
    }

    int max_bucket = 0;
    int best_r1_rank = (int)zero_yvecs.size();
    uint64_t best_r1_res = 0;
    int buckets_ge2 = 0, buckets_ge3 = 0, buckets_ge5 = 0;
    for (auto& kv : buckets) {
        int sz = (int)kv.second.size();
        if (sz >= 2) buckets_ge2++;
        if (sz >= 3) buckets_ge3++;
        if (sz >= 5) buckets_ge5++;
        if (sz > max_bucket) max_bucket = sz;
        if (sz >= 2) {
            std::vector<int> yv = zero_yvecs;
            uint64_t t0 = spanL[kv.second[0].first] & spanL[kv.second[0].second];
            for (int k = 1; k < sz; ++k) {
                uint64_t tk = spanL[kv.second[k].first] & spanL[kv.second[k].second];
                int x = proj.y_coord(t0 ^ tk);
                for (int p : yv) if ((x ^ p) < x) x ^= p;
                if (x) { yv.push_back(x); std::sort(yv.begin(), yv.end(), std::greater<int>()); }
            }
            if ((int)yv.size() > best_r1_rank) {
                best_r1_rank = (int)yv.size();
                best_r1_res = kv.first;
            }
        }
    }
    printf("[%s] dL=%d pairs=%lldM: 0-res=%zu(Yrk=%zu/6), b>=3:%d, b>=5:%d, max_b=%d, best_resdim1_Yrk=%d/6\n",
           label, dL, pairs / 1000000LL, zero_gates.size(), zero_yvecs.size(), buckets_ge3, buckets_ge5, max_bucket, best_r1_rank);
    if (zero_yvecs.size() == 6) {
        printf("  >>> BREAKTHROUGH!! 6-GATE (0-RES) FINISHING FOUND!! <<<\n");
    }
    if (best_r1_rank == 6) {
        printf("  >>> BREAKTHROUGH!! 7-GATE (RES-DIM-1) FINISHING FOUND!! res=%llu <<<\n", (unsigned long long)best_r1_res);
        for (auto& g : buckets[best_r1_res]) printf("    gate: am=%u bm=%u\n", g.first, g.second);
    }
    if (check_triples && best_r1_rank < 6) {
        std::vector<uint64_t> big;
        for (auto& kv : buckets) if (kv.second.size() >= 3) big.push_back(kv.first);
        int hits8 = 0;
        for (size_t i = 0; i < big.size() && i < 1500; ++i) {
            uint64_t r1 = big[i];
            for (size_t j = i + 1; j < big.size() && j < 1500; ++j) {
                uint64_t r2 = big[j];
                auto it3 = buckets.find(r1 ^ r2);
                if (it3 == buckets.end()) continue;
                auto& b1 = buckets[r1]; auto& b2 = buckets[r2]; auto& b3 = it3->second;
                if (b1.size() + b2.size() + b3.size() + zero_gates.size() < 8) continue;
                std::vector<int> yv = zero_yvecs;
                auto add_y = [&](uint64_t diff) {
                    int x = proj.y_coord(diff);
                    for (int p : yv) if ((x ^ p) < x) x ^= p;
                    if (x) { yv.push_back(x); std::sort(yv.begin(), yv.end(), std::greater<int>()); }
                };
                uint64_t t1 = spanL[b1[0].first] & spanL[b1[0].second];
                uint64_t t2 = spanL[b2[0].first] & spanL[b2[0].second];
                uint64_t t3 = spanL[b3[0].first] & spanL[b3[0].second];
                add_y(t1 ^ t2 ^ t3);
                for (size_t k = 1; k < b1.size(); ++k) add_y(t1 ^ (spanL[b1[k].first] & spanL[b1[k].second]));
                for (size_t k = 1; k < b2.size(); ++k) add_y(t2 ^ (spanL[b2[k].first] & spanL[b2[k].second]));
                for (size_t k = 1; k < b3.size(); ++k) add_y(t3 ^ (spanL[b3[k].first] & spanL[b3[k].second]));
                if ((int)yv.size() == 6) hits8++;
            }
        }
        printf("  (triples checked over %zu buckets>=3: 8-gate hits=%d)\n", big.size(), hits8);
    }
    fflush(stdout);
}

int main() {
    std::vector<uint64_t> x_tt(6, 0), y_tt(6, 0), n_tt(3, 0), w_tt(3, 0);
    for (int x = 0; x < 64; ++x) {
        int a = x & 7, b = x >> 3;
        int nv = norm8(a, b);
        int wv = inv8(nv);
        int yv = inv64_tower(x);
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

    // TEST 1: Baseline 15-dim L (left in span(x,w) [511], right in full 15-dim L [32767])
    probe_space_lowmem("GF8_base15_left9", base15, y_tt, 9, true);

    // TEST 2: Depth-2 CHAINED (put g0 at bit 9 so left = span(x,w,g0) [1023], right in full L16 [65535])!
    // Check g0 = each of inverse17's finishing gates!
    uint32_t inv17_g[8][2] = {
        {32, 25437}, {2353, 17279}, {2842, 29730}, {3283, 14303},
        {4042, 21809}, {4092, 12567}, {10521, 18459}, {15031, 21205}
    };
    printf("\n=== TEST 2: DEPTH-2 CHAINED FINISHING (6 norm + 3 inv3 + 1 chained g0 + finishing!) ===\n");
    for (int gi = 0; gi < 4; ++gi) {
        uint64_t la = 0, rb = 0;
        for (int k = 0; k < 15; ++k) {
            if ((inv17_g[gi][0] >> k) & 1) la ^= base15[k];
            if ((inv17_g[gi][1] >> k) & 1) rb ^= base15[k];
        }
        uint64_t g0 = la & rb;
        // Put g0 at index 9 (inside left10), p0..p5 at 10..15!
        std::vector<uint64_t> L16;
        L16.insert(L16.end(), x_tt.begin(), x_tt.end());
        L16.insert(L16.end(), w_tt.begin(), w_tt.end());
        L16.push_back(g0);
        L16.insert(L16.end(), p_tt.begin(), p_tt.end());
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "CHAINED_g%d_L16_left10", gi);
        probe_space_lowmem(lbl, L16, y_tt, 10, false);
    }

    // TEST 3: FUSED-inv3 (replace pure n_i&n_j with (n_i ^ A_i) & (n_j ^ B_i))!
    printf("\n=== TEST 3: FUSED-inv3 (6 norm + 3 fused-inv3 + finishing!) ===\n");
    std::mt19937 rng(20261229);
    std::vector<uint64_t> spanX(64, 0);
    for (int m = 1; m < 64; ++m) spanX[m] = spanX[m ^ (m & -m)] ^ x_tt[__builtin_ctz(m)];
    for (int tr = 0; tr < 6; ++tr) {
        std::vector<uint64_t> q_fus(3);
        q_fus[0] = (n_tt[0] ^ spanX[rng() % 64]) & (n_tt[1] ^ spanX[rng() % 64]);
        q_fus[1] = (n_tt[1] ^ spanX[rng() % 64]) & (n_tt[2] ^ spanX[rng() % 64]);
        q_fus[2] = (n_tt[2] ^ spanX[rng() % 64]) & (n_tt[0] ^ spanX[rng() % 64]);
        std::vector<uint64_t> Lf;
        Lf.insert(Lf.end(), x_tt.begin(), x_tt.end());
        Lf.insert(Lf.end(), q_fus.begin(), q_fus.end());
        Lf.insert(Lf.end(), p_tt.begin(), p_tt.end());
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "FUSED_INV3_tr%d", tr);
        probe_space_lowmem(lbl, Lf, y_tt, 9, false);
    }

    // TEST 4: MIXED/POLARIZED 6-AND NORM BASIS (inverse20.py NORM!) + 3 inv3
    printf("\n=== TEST 4: MIXED/POLARIZED 6-AND NORM BASIS (inverse20.py NORM) + 3 inv3 ===\n");
    int norm20[6][2] = {{3, 29}, {5, 43}, {7, 56}, {6, 51}, {1, 8}, {4, 32}};
    std::vector<uint64_t> p20_tt(6, 0);
    for (int i = 0; i < 6; ++i) {
        uint64_t lt = 0, rt = 0;
        for (int k = 0; k < 6; ++k) {
            if ((norm20[i][0] >> k) & 1) lt ^= x_tt[k];
            if ((norm20[i][1] >> k) & 1) rt ^= x_tt[k];
        }
        p20_tt[i] = lt & rt;
    }
    std::vector<uint64_t> base20;
    base20.insert(base20.end(), x_tt.begin(), x_tt.end());
    base20.insert(base20.end(), w_tt.begin(), w_tt.end());
    base20.insert(base20.end(), p20_tt.begin(), p20_tt.end());
    probe_space_lowmem("MIXED_NORM20_L15_left9", base20, y_tt, 9, true);

    return 0;
}
