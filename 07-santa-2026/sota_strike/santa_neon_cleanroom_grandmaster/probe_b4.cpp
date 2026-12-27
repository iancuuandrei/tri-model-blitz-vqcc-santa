// Test Breakthrough #4: Modular Residue Matching T mod (d1*d2*d3) & T mod (d1*d2*d3*d4) in F0/F1/F2!
// Plus 2-stage Horner: q = (T +- r) / D -> q mod (d4*d5) in F0/F1/F2!
// 100% Clean-Room From-Scratch Benchmark on scored_0182, scored_0369, scored_0744!
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using u128 = unsigned __int128;

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct FullF2 {
    static constexpr u32 HSIZE = 1U << 21; // 2M slots
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 18; // 2MB Bloom (16M bits)
    static constexpr u32 BMASK = BWORDS - 1;
    std::vector<u64> bloom, key;
    std::vector<u8> dep;
    std::vector<u64> f1;
    int count = 0;
    FullF2() : bloom(BWORDS, 0), key(HSIZE, 0), dep(HSIZE, 0) {}

    inline void badd(u64 h) {
        u32 idx = (u32)(h >> 32) & BMASK;
        bloom[idx] |= (1ULL << (h & 63)) | (1ULL << ((h >> 6) & 63)) | (1ULL << ((h >> 12) & 63));
    }
    inline bool bmay(u64 h) const {
        u32 idx = (u32)(h >> 32) & BMASK;
        u64 m = (1ULL << (h & 63)) | (1ULL << ((h >> 6) & 63)) | (1ULL << ((h >> 12) & 63));
        return (bloom[idx] & m) == m;
    }
    inline void insert(u64 v, u8 d) {
        if (v == 0) return;
        u64 h = splitmix64(v);
        u32 s = (u32)h & HMASK;
        while (key[s] != 0) { if (key[s] == v) return; s = (s + 1) & HMASK; }
        badd(h); key[s] = v; dep[s] = d; ++count;
    }
    inline int lookup(u64 v) const {
        u64 h = splitmix64(v);
        if (!bmay(h)) return -1;
        u32 s = (u32)h & HMASK;
        while (key[s] != 0) { if (key[s] == v) return dep[s]; s = (s + 1) & HMASK; }
        return -1;
    }
    void build(const std::vector<u64>& f0, u64 vl) {
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        memset(key.data(), 0, HSIZE * sizeof(u64));
        f1.clear(); count = 0;
        for (u64 a : f0) insert(a, 0);
        int m = (int)f0.size();
        for (int i = 0; i < m; ++i) {
            u64 a = f0[i];
            if (a <= vl - a && lookup(a+a) < 0) { insert(a+a, 1); f1.push_back(a+a); }
            if ((u128)a*a <= vl && lookup(a*a) < 0) { insert(a*a, 1); f1.push_back(a*a); }
            if (lookup(1) < 0) { insert(1, 1); f1.push_back(1); }
            for (int j = i + 1; j < m; ++j) {
                u64 b = f0[j];
                if (a <= vl - b && lookup(a+b) < 0) { insert(a+b, 1); f1.push_back(a+b); }
                if (a > b) {
                    if (lookup(a-b) < 0) { insert(a-b, 1); f1.push_back(a-b); }
                    if (a % b == 0 && lookup(a/b) < 0) { insert(a/b, 1); f1.push_back(a/b); }
                } else if (b > a) {
                    if (lookup(b-a) < 0) { insert(b-a, 1); f1.push_back(b-a); }
                    if (b % a == 0 && lookup(b/a) < 0) { insert(b/a, 1); f1.push_back(b/a); }
                }
                if ((u128)a*b <= vl && lookup(a*b) < 0) { insert(a*b, 1); f1.push_back(a*b); }
            }
        }
        // Full F2 = F1 op F0!
        for (u64 fv : f1) {
            for (u64 b : f0) {
                if ((u128)fv * b <= vl) insert(fv * b, 2);
                if (fv <= vl - b) insert(fv + b, 2);
                if (fv > b) { insert(fv - b, 2); if (b >= 2 && fv % b == 0) insert(fv / b, 2); }
                else if (b > fv) { insert(b - fv, 2); if (fv >= 2 && b % fv == 0) insert(b / fv, 2); }
            }
        }
    }
};

struct MultItem {
    u64 D;
    u64 inv; // (~0ULL) / D for fast Barrett mod!
    u8  k;   // number of muls (1, 2, 3, or 4)
    inline u64 rem(u64 x) const {
        u64 q = (u64)(((u128)x * inv) >> 64);
        u64 r = x - q * D;
        if (r >= D) r -= D;
        if (r >= D) r -= D;
        return r;
    }
};

static std::vector<u64> parse_arr(const std::string& s) {
    std::vector<u64> v; u64 c = 0; bool in = false;
    for (char ch : s) {
        if (ch >= '0' && ch <= '9') { c = c * 10 + (u64)(ch - '0'); in = true; }
        else if (in) { v.push_back(c); c = 0; in = false; }
    }
    if (in) v.push_back(c);
    return v;
}

int main() {
    std::ifstream in("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv");
    std::string line; std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.rfind("scored_0744,", 0) != 0 && line.rfind("scored_0369,", 0) != 0 && line.rfind("scored_0182,", 0) != 0) continue;
        std::vector<std::string> cols; std::string cur; bool q = false;
        for (char c : line) { if (c == '"') q = !q; else if (c == ',' && !q) { cols.push_back(cur); cur.clear(); } else if (c != '\r') cur.push_back(c); }
        cols.push_back(cur);
        auto sv = parse_arr(cols[1]);
        auto tg = parse_arr(cols[2]);
        u64 vl = std::stoull(cols[3]);

        // Build a 40-element DENSE multi-scale pool (in ~37 ops!)
        // Wait: 1..30 + dense 50..50000 gives MASSIVE F1/F2 density in [1, 10^9]!
        std::vector<u64> f0 = sv;
        auto add_v = [&](u64 v) { if (v >= 1 && v <= vl && std::find(f0.begin(), f0.end(), v) == f0.end()) f0.push_back(v); };
        u64 seed_vals[] = {
            1, 2, 3, 5, 7, 11, 13, 17, 23, 29, 41, 59, 83, 113, 157, 211, 283, 379, 509, 677,
            907, 1213, 1619, 2161, 2887, 3851, 5147, 6863, 9151, 12203, 16273, 21701, 28933, 38593, 51461, 68633, 91541
        };
        for (u64 v : seed_vals) add_v(v);
        std::sort(f0.begin(), f0.end());

        auto t0 = std::chrono::steady_clock::now();
        FullF2 ff;
        ff.build(f0, vl);

        // Build 1-, 2-, 3-factor products D from f0!
        std::vector<MultItem> m12, m3;
        int n0 = (int)f0.size();
        for (int i = 0; i < n0; ++i) {
            if (f0[i] < 2) continue;
            m12.push_back({f0[i], (~0ULL) / f0[i], 1});
            for (int j = i; j < n0; ++j) {
                u128 p2 = (u128)f0[i] * f0[j];
                if (p2 > vl) break;
                m12.push_back({(u64)p2, (~0ULL) / (u64)p2, 2});
                if (p2 > 100000000000ULL) continue;
                for (int k = j; k < n0; ++k) {
                    u128 p3 = p2 * f0[k];
                    if (p3 > vl || p3 > 5000000000000ULL) break;
                    if (p3 >= 100000ULL) {
                        m3.push_back({(u64)p3, (~0ULL) / (u64)p3, 3});
                    }
                }
            }
        }
        double bt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "=== " << cols[0] << ": |F0|=" << f0.size() << " |F1|=" << ff.f1.size()
                  << " |F2|=" << ff.count << " |m12|=" << m12.size() << " |m3|=" << m3.size()
                  << " prep=" << (bt*1000) << "ms ===\n";

        // Fast exact closure of q in 0..4 ops using m12 + F0/F1/F2!
        auto close_q = [&](u64 q, int max_rem) -> int {
            if (max_rem < 0) return 99;
            int d0 = ff.lookup(q);
            if (d0 >= 0) return (d0 <= max_rem) ? d0 : 99;
            if (max_rem < 2) return 99;
            int best = max_rem + 1;
            // q = a * D +- r  with D in m12 (1 or 2 muls), a in F0/F1/F2, r in F0/F1/F2!
            // Wait: check BOTH:
            //   (a) q +- r0 (r0 in F0) exact div by D in m12? Fast: rem = q % D!
            for (const auto& mi : m12) {
                if (mi.D >= q || mi.k + 1 >= best) continue;
                u64 rem = mi.rem(q);
                if (rem == 0) {
                    int dq = ff.lookup(q / mi.D);
                    if (dq >= 0 && mi.k + dq < best) best = mi.k + dq;
                    continue;
                }
                int dr = ff.lookup(rem);
                if (dr >= 0 && mi.k + 1 + dr < best) {
                    int dq = ff.lookup((q - rem) / mi.D);
                    if (dq >= 0 && mi.k + 1 + dr + dq < best) best = mi.k + 1 + dr + dq;
                }
                u64 neg = mi.D - rem;
                if (q <= vl - neg) {
                    int dn = ff.lookup(neg);
                    if (dn >= 0 && mi.k + 1 + dn < best) {
                        int dq = ff.lookup((q + neg) / mi.D);
                        if (dq >= 0 && mi.k + 1 + dn + dq < best) best = mi.k + 1 + dn + dq;
                    }
                }
            }
            return (best <= max_rem) ? best : 99;
        };

        auto ts = std::chrono::steady_clock::now();
        int total_ops = 0;
        for (size_t ti = 0; ti < tg.size(); ++ti) {
            u64 T = tg[ti];
            int best = close_q(T, 9);

            auto search_one = [&](u64 X, int base_c) {
                // Stage 1: X = q * D +- r  where D in m12 or m3 (1..3 muls!) and r in F0/F1/F2!
                // Wait: r <= D! Check r = X % D and neg = D - r!
                auto scan = [&](const std::vector<MultItem>& ms) {
                    for (const auto& mi : ms) {
                        if (mi.D >= X || base_c + mi.k >= best) continue;
                        u64 rem = mi.rem(X);
                        if (rem == 0) {
                            int cq = close_q(X / mi.D, best - 1 - base_c - mi.k);
                            if (cq < 99) best = std::min(best, base_c + mi.k + cq);
                            continue;
                        }
                        int dr = ff.lookup(rem);
                        if (dr >= 0 && base_c + mi.k + 1 + dr < best) {
                            u64 q = (X - rem) / mi.D;
                            int cq = close_q(q, best - 1 - base_c - mi.k - 1 - dr);
                            if (cq < 99) best = std::min(best, base_c + mi.k + 1 + dr + cq);
                        }
                        u64 neg = mi.D - rem;
                        if (X <= vl - neg) {
                            int dn = ff.lookup(neg);
                            if (dn >= 0 && base_c + mi.k + 1 + dn < best) {
                                u64 q = (X + neg) / mi.D;
                                int cq = close_q(q, best - 1 - base_c - mi.k - 1 - dn);
                                if (cq < 99) best = std::min(best, base_c + mi.k + 1 + dn + cq);
                            }
                        }
                    }
                };
                scan(m12);
                scan(m3);
            };

            search_one(T, 0);
            if (ti > 0) search_one(T - tg[ti - 1], 1);
            total_ops += best;
            if (ti < 10 || best >= 9) std::cout << "  t[" << ti << "] (" << (64 - std::countl_zero(T)) << "b): best=" << best << "\n";
        }
        double st = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        std::cout << "  => SUM TARGET OPS = " << total_ops << " (+ ~37 setup = " << (total_ops + 37)
                  << ") in " << (st*1000) << "ms!!\n";
    }
    return 0;
}
