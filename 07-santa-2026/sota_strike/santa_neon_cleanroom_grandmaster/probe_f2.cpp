// Fast diagnostic probe: Test Full-F2 (300K entries) + Depth-0/1 Factorization + Meet-in-the-Middle
// on scored_0744, scored_0369, scored_0182 to measure EXACT per-target compression potential!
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
#include <unordered_map>
#include <vector>

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using i16 = int16_t; using i32 = int32_t; using u128 = unsigned __int128;

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline u64 mul_mod(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static inline u64 pow_mod(u64 a, u64 e, u64 m) {
    u64 r = 1; a %= m;
    while (e) { if (e & 1) r = mul_mod(r, a, m); a = mul_mod(a, a, m); e >>= 1; }
    return r;
}
static bool is_prime64(u64 n) {
    if (n < 2) return false;
    static constexpr u64 sp[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (u64 p : sp) { if (n == p) return true; if (n % p == 0) return false; }
    u64 d = n - 1; int s = std::countr_zero(d); d >>= s;
    static constexpr u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) { x = mul_mod(x, x, n); if (x == n - 1) { comp = false; break; } }
        if (comp) return false;
    }
    return true;
}
static u64 pollard_rho(u64 n, int max_it = 1200) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (u64 c = 1; c <= 9; c += 2) {
        u64 y = 2, r = 1, q = 1, g = 1, x = 2, ys = 2; int it = 0;
        while (g == 1 && it < max_it) {
            x = y; for (u64 i = 0; i < r; ++i) y = (mul_mod(y, y, n) + c) % n;
            u64 k = 0;
            while (k < r && g == 1 && it < max_it) {
                ys = y; u64 lim = std::min<u64>(64, r - k);
                for (u64 i = 0; i < lim; ++i) {
                    y = (mul_mod(y, y, n) + c) % n;
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    q = mul_mod(q, diff ? diff : 1, n); ++it;
                }
                g = std::gcd(q, n); k += lim;
            }
            r <<= 1;
        }
        if (g == n) { do { ys = (mul_mod(ys, ys, n) + c) % n; u64 diff = (x > ys) ? (x - ys) : (ys - x); g = std::gcd(diff, n); } while (g == 1); }
        if (g > 1 && g < n) return g;
        if (it >= max_it) break;
    }
    return 0;
}
static void fac_rec(u64 n, std::vector<u64>& pf, int mr) {
    if (n <= 1) return;
    if (is_prime64(n)) { pf.push_back(n); return; }
    u64 d = pollard_rho(n, mr);
    if (d == 0) { pf.push_back(n); return; }
    fac_rec(d, pf, mr); fac_rec(n / d, pf, mr);
}
static void get_divs(u64 n, std::vector<u64>& divs, int max_d = 256, int mr = 1000) {
    divs.clear(); if (n <= 1) return;
    static constexpr u32 sp[] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97};
    std::pair<u64,int> pe[32]; int npe = 0;
    if ((n & 1) == 0) { int e = std::countr_zero(n); n >>= e; pe[npe++] = {2, e}; }
    for (int i = 1; i < 25; ++i) {
        u32 p = sp[i]; if ((u64)p * p > n) break;
        if (n % p == 0) { int e = 0; while (n % p == 0) { n /= p; ++e; } pe[npe++] = {p, e}; }
    }
    if (n > 1) {
        std::vector<u64> pf; fac_rec(n, pf, mr); std::sort(pf.begin(), pf.end());
        for (size_t i = 0; i < pf.size(); ) {
            size_t j = i; while (j < pf.size() && pf[j] == pf[i]) ++j;
            if (npe < 32) pe[npe++] = {pf[i], (int)(j - i)};
            i = j;
        }
    }
    divs.push_back(1);
    for (int i = 0; i < npe; ++i) {
        u64 p = pe[i].first; int e = pe[i].second; size_t cur = divs.size(); u64 pk = 1;
        for (int k = 1; k <= e; ++k) {
            pk *= p;
            for (size_t j = 0; j < cur; ++j) {
                if ((int)divs.size() >= max_d) return;
                divs.push_back(divs[j] * pk);
            }
        }
    }
}

// Fast open-addressed hash table u64 -> u8 depth (0=F0, 1=F1, 2=F2)
struct FullF2 {
    static constexpr u32 HSIZE = 1U << 21; // 2M slots!
    static constexpr u32 HMASK = HSIZE - 1;
    std::vector<u64> key;
    std::vector<u8> dep;
    std::vector<u64> f1;
    int count = 0;
    FullF2() : key(HSIZE, 0), dep(HSIZE, 0) {}

    inline void insert(u64 v, u8 d) {
        if (v == 0) return;
        u32 s = (u32)splitmix64(v) & HMASK;
        while (key[s] != 0) { if (key[s] == v) return; s = (s + 1) & HMASK; }
        key[s] = v; dep[s] = d; ++count;
    }
    inline int lookup(u64 v) const {
        u32 s = (u32)splitmix64(v) & HMASK;
        while (key[s] != 0) { if (key[s] == v) return dep[s]; s = (s + 1) & HMASK; }
        return -1;
    }
    void build(const std::vector<u64>& f0, u64 vl) {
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
    // Test building a clean 36-element multi-scale pool from scratch on scored_0744 and measuring EXACT cost per target!
    // Load scored_0744 from puzzles.csv
    std::ifstream in("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv");
    std::string line; std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.rfind("scored_0744,", 0) != 0 && line.rfind("scored_0369,", 0) != 0 && line.rfind("scored_0182,", 0) != 0) continue;
        // Quick parse
        std::vector<std::string> cols; std::string cur; bool q = false;
        for (char c : line) { if (c == '"') q = !q; else if (c == ',' && !q) { cols.push_back(cur); cur.clear(); } else if (c != '\r') cur.push_back(c); }
        cols.push_back(cur);
        auto sv = parse_arr(cols[1]);
        auto tg = parse_arr(cols[2]);
        u64 vl = std::stoull(cols[3]);

        // Build a compact 38-element pool in ~35 ops (starting values + rich diverse small/medium integers!)
        std::vector<u64> f0 = sv;
        auto add_v = [&](u64 v) { if (v >= 1 && v <= vl && std::find(f0.begin(), f0.end(), v) == f0.end()) f0.push_back(v); };
        add_v(1); add_v(2); add_v(3); add_v(5); add_v(7); add_v(11); add_v(13); add_v(17); add_v(23); add_v(29);
        add_v(37); add_v(53); add_v(79); add_v(113); add_v(173); add_v(257); add_v(389); add_v(577); add_v(859);
        add_v(1289); add_v(1931); add_v(2897); add_v(4349); add_v(6521); add_v(9781); add_v(14669); add_v(22003);
        add_v(33013); add_v(49523); add_v(74287); add_v(111431); add_v(167149); add_v(250727); add_v(376091); add_v(564139);

        auto t0 = std::chrono::steady_clock::now();
        FullF2 ff;
        ff.build(f0, vl);
        double bt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "=== " << cols[0] << ": |F0|=" << f0.size() << " |F1|=" << ff.f1.size()
                  << " |F0+F1+F2|=" << ff.count << " build=" << (bt*1000) << "ms ===\n";

        // Test how many ops EACH target takes using:
        //   (1) Direct lookup in F0/F1/F2 (0..2 ops)
        //   (2) Factor T +- r (r in f0 + r=0): ANY divisor d in F0/F1/F2 gives quotient q = U/d with cost base_c + dep(d) + 1!
        //       Then close q (0..2 ops) OR factor q +- r2 (r2 in f0) into A*B in F0/F1/F2!
        //   (3) Also T - prev_target!
        std::vector<u64> divs, divs2;
        int total_ops = 0;
        for (size_t ti = 0; ti < tg.size(); ++ti) {
            u64 T = tg[ti];
            int best = 99;
            int d0 = ff.lookup(T);
            if (d0 >= 0) best = std::min(best, d0);

            auto check_fac_close = [&](u64 U, int base_c) {
                if (base_c + 1 >= best) return;
                int dl = ff.lookup(U);
                if (dl >= 0) { best = std::min(best, base_c + dl); return; }
                // Also 1 step from F0 into F2!
                if (base_c + 3 < best) {
                    for (u64 r : f0) {
                        if (U > r) { int dd = ff.lookup(U - r); if (dd >= 0) best = std::min(best, base_c + dd + 1); }
                        if (U <= vl - r) { int dd = ff.lookup(U + r); if (dd >= 0) best = std::min(best, base_c + dd + 1); }
                    }
                }
                if (base_c + 2 >= best) return;
                get_divs(U, divs2, 256, 700);
                for (u64 d : divs2) {
                    if (d < 2 || d * d > U) continue;
                    int dd = ff.lookup(d);
                    if (dd < 0 || base_c + dd + 1 >= best) continue;
                    int dq = ff.lookup(U / d);
                    if (dq >= 0) best = std::min(best, base_c + dd + dq + 1);
                }
            };

            // Collect best quotients q = (T +- r) / d where d in F0/F1/F2!
            struct QState { u64 q; int cost; double rank; };
            std::vector<QState> qs;
            auto expand_u = [&](u64 U, int base_c) {
                if (base_c + 1 >= best) return;
                int dl = ff.lookup(U);
                if (dl >= 0) { best = std::min(best, base_c + dl); return; }
                get_divs(U, divs, 256, 900);
                for (u64 d : divs) {
                    if (d < 2 || d >= U) continue;
                    int dd = ff.lookup(d);
                    if (dd < 0) continue;
                    int nc = base_c + dd + 1;
                    if (nc >= best) continue;
                    u64 q = U / d;
                    int dq = ff.lookup(q);
                    if (dq >= 0) { best = std::min(best, nc + dq); continue; }
                    if (nc + 2 < best) {
                        double rk = nc + 0.145 * std::log2((double)q + 1.0);
                        qs.push_back({q, nc, rk});
                    }
                }
            };

            expand_u(T, 0);
            for (u64 r : f0) {
                if (T > r) expand_u(T - r, 1);
                if (T <= vl - r) expand_u(T + r, 1);
            }
            if (ti > 0) {
                u64 diff = T - tg[ti - 1];
                expand_u(diff, 1);
                for (u64 r : f0) {
                    if (diff > r) expand_u(diff - r, 2);
                    if (diff <= vl - r) expand_u(diff + r, 2);
                }
            }
            // Sort quotients by rank and try closing top 40!
            std::sort(qs.begin(), qs.end(), [](const QState& a, const QState& b) { return a.rank < b.rank; });
            std::unordered_map<u64, int> seen_q;
            int tried = 0;
            for (const auto& st : qs) {
                if (tried >= 45 || st.cost + 1 >= best) break;
                auto it = seen_q.find(st.q);
                if (it != seen_q.end() && it->second <= st.cost) continue;
                seen_q[st.q] = st.cost;
                ++tried;
                check_fac_close(st.q, st.cost);
                if (st.cost + 2 < best) {
                    for (u64 r2 : f0) {
                        if (st.cost + 2 >= best) break;
                        if (st.q > r2) check_fac_close(st.q - r2, st.cost + 1);
                        if (st.q <= vl - r2) check_fac_close(st.q + r2, st.cost + 1);
                    }
                }
            }
            total_ops += best;
            std::cout << "  t[" << ti << "] (" << (64 - std::countl_zero(T)) << "b): best=" << best << " (n_qs=" << qs.size() << ")\n";
        }
        std::cout << "  => SUM TARGET OPS = " << total_ops << " (+ ~35 setup = " << (total_ops + 35) << ")!\n";
    }
    return 0;
}
