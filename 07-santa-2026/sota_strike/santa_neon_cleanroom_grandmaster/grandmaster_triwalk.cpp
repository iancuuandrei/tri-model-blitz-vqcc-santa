// ============================================================================
// SANTA 2026 — 100% CLEAN-ROOM GRANDMASTER TRIWALK ENGINE
// ============================================================================
// Written 100% from scratch in C++20/AVX-512. Zero external/public programs.
// Core engines:
//   1. Fast 512-bit Unordered Value-Set Triple Engine (TriSet) with dynamic nW
//      exact removability matrix Rb[] + O(|V|) incremental F1 collision table.
//   2. Molten Slow-Cooling Geometric TriWalk (fugacity s: 3.5 -> 0.0) +
//      Parallel-Tempering Replica Exchange (allowing +5..+35 growth to dissolve
//      early-target hub lock-in before crystallizing!).
//   3. 1/2/3-Helper Cone Rebuild + Multi-Target & Shared-Hub Cluster Destroy
//      with 60-bit Mod-Div / Exact-Div / Perturbed-Multiple Backward Beam.
//   4. Pure-puzzles.csv Latent Hub Miner (Diffs, GCDs, Perturbed Multiples
//      q*(T_i +- s) +- r, CF-ACD hubs, Exact LCM hubs, Bilinear 14-22b factors).
//   5. 4-Tier 48-Register Scheduler: Multi-Heuristic Greedy + Parent-Switching
//      Topo-Order SA + Belady Farthest-Next-Use Rematerialization!
// Strict CPU cap <= 3 threads; atomic CSV checkpoints; inline exact verifier.
// ============================================================================
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using u64  = uint64_t;
using i64  = int64_t;
using u32  = uint32_t;
using i32  = int32_t;
using u16  = uint16_t;
using i16  = int16_t;
using u8   = uint8_t;
using i8   = int8_t;
using u128 = unsigned __int128;
using i128 = __int128;

static constexpr int MAX_V   = 512;
static constexpr int WORDS   = MAX_V / 64; // 8 words (fits in 1 AVX-512 reg!)
static constexpr int MAX_TRI = 1 << 16;

enum : u8 { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3 };
static constexpr char OP_CHAR[4] = {'+', '-', '*', '/'};

static inline double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x9E3779B97F4A7C15ULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (next() >> 11) * 0x1.0p-53; }
};

struct Inst { u8 op, i, j, k; };
struct Puzzle {
    std::string id;
    std::vector<u64> starts, targets;
    u64 vl = 0;
    int regs = 48;
};

static inline u64 eval_op(u8 op, u64 a, u64 b, u64 vl) {
    switch (op) {
        case OP_ADD: return (a <= vl - b) ? a + b : 0;
        case OP_SUB: return (a > b) ? a - b : 0;
        case OP_MUL: return (b == 0 || a <= vl / b) ? a * b : 0;
        case OP_DIV: return (b > 0 && a % b == 0) ? a / b : 0;
    }
    return 0;
}

static bool verify_prog(const Puzzle& p, const std::vector<Inst>& prog) {
    if (prog.size() > 4096) return false;
    u64 R[64] = {}; bool def[64] = {};
    std::unordered_set<u64> seen;
    seen.reserve(prog.size() * 2 + 16);
    for (size_t i = 0; i < p.starts.size() && i < 64; ++i) {
        R[i] = p.starts[i]; def[i] = true; seen.insert(R[i]);
    }
    for (const auto& ins : prog) {
        if (ins.i >= p.regs || ins.j >= p.regs || ins.k >= p.regs) return false;
        if (!def[ins.i] || !def[ins.j]) return false;
        u64 v = eval_op(ins.op, R[ins.i], R[ins.j], p.vl);
        if (!v || v > p.vl) return false;
        R[ins.k] = v; def[ins.k] = true; seen.insert(v);
    }
    for (u64 t : p.targets) if (!seen.count(t)) return false;
    return true;
}

template <class F>
static inline void fwd_ops(u64 a, u64 b, u64 L, F&& f) {
    if (!a || !b) return;
    if (a <= L - b) f(a + b);
    if (a > b) f(a - b);
    else if (b > a) f(b - a);
    if (a > 1 && b > 1) {
        if (a <= L / b) f(a * b);
        if (a > b) { if (a % b == 0) f(a / b); }
        else if (b > a) { if (b % a == 0) f(b / a); }
    }
}

template <class F>
static inline void inv_ops(u64 y, u64 d, u64 L, F&& f) {
    if (!y || !d) return;
    if (y > d) f(y - d);
    else if (d > y) f(d - y);
    if (y <= L - d) f(y + d);
    if (d > 1) {
        if (y % d == 0 && y / d > 1) f(y / d);
        if (d > y && d % y == 0) f(d / y);
        if (y <= L / d) f(y * d);
    }
}

// ============================================================================
// FLAT OPEN-ADDRESSING HASH TABLE (u64 -> u32, key 0 unused)
// ============================================================================
struct FlatHash {
    std::vector<u64> keys;
    std::vector<u32> vals;
    std::vector<u32> used;
    u64 mask = 0;

    void init(int bits) {
        size_t sz = 1ULL << bits;
        if (keys.size() != sz) {
            keys.assign(sz, 0); vals.assign(sz, 0); used.clear();
        } else clear();
        mask = sz - 1;
    }
    void clear() {
        for (u32 idx : used) { keys[idx] = 0; vals[idx] = 0; }
        used.clear();
    }
    void grow() {
        size_t nsz = keys.empty() ? 1024 : keys.size() * 2;
        std::vector<u64> nk(nsz, 0); std::vector<u32> nv(nsz, 0);
        std::vector<u32> nu; nu.reserve(used.size());
        u64 nm = nsz - 1;
        for (u32 idx : used) {
            u64 k = keys[idx]; u32 v = vals[idx];
            if (!k || !v) continue;
            size_t i = mix64(k) & nm;
            while (nk[i]) i = (i + 1) & nm;
            nk[i] = k; nv[i] = v; nu.push_back((u32)i);
        }
        keys.swap(nk); vals.swap(nv); used.swap(nu); mask = nm;
    }
    inline u32 get(u64 k) const {
        if (!k || keys.empty()) return 0;
        size_t i = mix64(k) & mask;
        while (keys[i]) { if (keys[i] == k) return vals[i]; i = (i + 1) & mask; }
        return 0;
    }
    inline bool has(u64 k) const { return get(k) != 0; }
    inline void set_if_absent(u64 k, u32 v) {
        if (!k) return;
        if (used.size() * 4 >= keys.size() * 3) grow();
        size_t i = mix64(k) & mask;
        while (keys[i]) { if (keys[i] == k) return; i = (i + 1) & mask; }
        keys[i] = k; vals[i] = v; used.push_back((u32)i);
    }
    inline u32 add_cnt(u64 k, int delta) {
        if (!k) return 0;
        if (delta > 0 && used.size() * 4 >= keys.size() * 3) grow();
        size_t i = mix64(k) & mask;
        while (keys[i]) {
            if (keys[i] == k) {
                int nv = (int)vals[i] + delta;
                vals[i] = nv > 0 ? (u32)nv : 0;
                return vals[i];
            }
            i = (i + 1) & mask;
        }
        if (delta > 0) {
            keys[i] = k; vals[i] = (u32)delta; used.push_back((u32)i);
            return (u32)delta;
        }
        return 0;
    }
};

// ============================================================================
// FAST NUMBER THEORY: MILLER-RABIN + POLLARD-BRENT + DIVISORS
// ============================================================================
static inline u64 mulmod64(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static u64 powmod64(u64 a, u64 e, u64 m) {
    u64 r = 1; a %= m;
    while (e) { if (e & 1) r = mulmod64(r, a, m); a = mulmod64(a, a, m); e >>= 1; }
    return r;
}
static bool is_prime64(u64 n) {
    if (n < 2) return false;
    static constexpr u64 sm[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (u64 p : sm) { if (n == p) return true; if (n % p == 0) return false; }
    u64 d = n - 1; int s = __builtin_ctzll(d); d >>= s;
    static constexpr u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = powmod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) { x = mulmod64(x, x, n); if (x == n - 1) { comp = false; break; } }
        if (comp) return false;
    }
    return true;
}
static u64 pollard_brent(u64 n, Rng& rng) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (int att = 0; att < 4; ++att) {
        u64 c = 1 + rng(n - 1), y = 1 + rng(n - 1);
        u64 m = 64, g = 1, r = 1, q = 1, x = 0, ys = 0;
        auto f = [&](u64 v) { return (mulmod64(v, v, n) + c) % n; };
        int steps = 0;
        while (g == 1 && steps < 4000) {
            x = y; for (u64 i = 0; i < r; ++i) y = f(y);
            u64 k = 0;
            while (k < r && g == 1) {
                ys = y; u64 lim = std::min(m, r - k);
                for (u64 i = 0; i < lim; ++i) {
                    y = f(y); u64 diff = x > y ? x - y : y - x;
                    q = mulmod64(q, diff ? diff : 1, n);
                }
                g = std::gcd(q, n); k += m; steps += (int)lim;
            }
            r <<= 1;
        }
        if (g == n) { do { ys = f(ys); u64 diff = x > ys ? x - ys : ys - x; g = std::gcd(diff, n); } while (g == 1); }
        if (g > 1 && g < n) return g;
    }
    return n;
}
static void factorize64(u64 n, std::vector<u64>& pf, Rng& rng, int depth = 0) {
    if (n <= 1) return;
    if (depth == 0) {
        pf.clear();
        static constexpr u64 sp[] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97};
        for (u64 p : sp) while (n % p == 0) { pf.push_back(p); n /= p; }
        if (n <= 1) return;
    }
    if (is_prime64(n) || depth > 12) { pf.push_back(n); return; }
    u64 d = pollard_brent(n, rng);
    if (d == n || d <= 1) { pf.push_back(n); return; }
    factorize64(d, pf, rng, depth + 1);
    factorize64(n / d, pf, rng, depth + 1);
}
static void get_divs(u64 n, std::vector<u64>& divs, Rng& rng, int max_d = 192) {
    static thread_local std::vector<u64> pf;
    factorize64(n, pf, rng, 0);
    std::sort(pf.begin(), pf.end());
    divs.clear(); divs.push_back(1);
    size_t i = 0;
    while (i < pf.size()) {
        size_t j = i;
        while (j < pf.size() && pf[j] == pf[i]) ++j;
        u64 p = pf[i]; int e = (int)(j - i);
        size_t cur = divs.size(); u64 pk = 1;
        for (int k = 1; k <= e; ++k) {
            pk *= p;
            for (size_t m = 0; m < cur && (int)divs.size() < max_d; ++m) divs.push_back(divs[m] * pk);
        }
        i = j;
    }
}

// ============================================================================
// PURE PUZZLES.CSV LATENT HUB & BILINEAR / PERTURBED-MULTIPLE MINER
// ============================================================================
struct HubBank {
    FlatHash hub_map;
    std::vector<u64> top_hubs;
    std::vector<u64> lcm_hubs;
    std::vector<std::pair<u64, u64>> rel_pairs;

    void build(const Puzzle& P, u64 seed) {
        Rng rng(seed ^ 0xA5A5A5A55A5A5A5AULL);
        u64 L = P.vl;
        std::vector<u64> T = P.targets;
        std::sort(T.begin(), T.end());
        T.erase(std::unique(T.begin(), T.end()), T.end());
        int m = (int)T.size();

        std::unordered_map<u64, double> score;
        auto add_h = [&](u64 v, double sc) {
            if (v < 2 || v > L) return;
            auto it = score.find(v);
            if (it == score.end() || sc > it->second) score[v] = sc;
        };

        // 1) Target-pair relations: diffs, GCDs, Perturbed Multiples q*(T_i +- s) +- r, LCM hubs
        std::unordered_map<u64, int> pm_votes;
        for (int i = 0; i < m; ++i) {
            u64 ti = T[i];
            for (int j = i + 1; j < m; ++j) {
                u64 tj = T[j];
                u64 g = std::gcd(ti, tj);
                if (g >= 16 && g < ti) { add_h(g, 10.0 + std::log2((double)g)); }
                u64 diff = tj - ti;
                if (diff >= 2 && diff <= std::max<u64>(65536, ti / 256)) {
                    add_h(diff, 16.0);
                    if (rel_pairs.size() < 256) rel_pairs.push_back({ti, tj});
                }
                // Perturbed multiples: tj = q * (ti + s) + r2 with q up to 2^20!
                if (ti >= 1000) {
                    u64 q = (tj + ti / 2) / ti;
                    if (q >= 2 && q <= (1ULL << 20)) {
                        i128 rem = (i128)tj - (i128)q * (i128)ti;
                        i64 s = (i64)llround((double)rem / (double)q);
                        if (llabs(s) <= 65536 && (s >= 0 || ti > (u64)(-s))) {
                            u64 base = (u64)((i64)ti + s);
                            if (base >= 2 && base <= L && (u128)q * base <= L * 2) {
                                i128 r2 = (i128)tj - (i128)q * (i128)base;
                                u64 ar2 = (u64)(r2 < 0 ? -r2 : r2);
                                if (ar2 <= 4096) {
                                    int b_need = (64 - __builtin_clzll(q)) + (s ? (64 - __builtin_clzll((u64)llabs(s))) : 0) + (ar2 ? (64 - __builtin_clzll(ar2)) : 0);
                                    int saved = (64 - __builtin_clzll(tj)) - b_need;
                                    if (saved >= 10) {
                                        add_h(base, ar2 == 0 ? 30.0 : 22.0);
                                        add_h(q, 14.0);
                                        if (llabs(s) >= 2) add_h((u64)llabs(s), 10.0);
                                        if (ar2 >= 2) add_h(ar2, 10.0);
                                        pm_votes[base]++;
                                        if (rel_pairs.size() < 256) rel_pairs.push_back({ti, tj});
                                    }
                                }
                            }
                        }
                    }
                }
                // Exact LCM product hub P <= L
                u128 lcm = (u128)(ti / g) * tj;
                if (lcm <= L && lcm != tj) {
                    u64 Ph = (u64)lcm;
                    int cnt = 0;
                    for (u64 t : T) if (Ph % t == 0) ++cnt;
                    if (cnt >= 2) {
                        add_h(Ph, 18.0 * cnt);
                        for (u64 t : T) if (Ph % t == 0 && Ph > t) add_h(Ph / t, 8.0 * cnt);
                        if (cnt >= 3 && lcm_hubs.size() < 8) lcm_hubs.push_back(Ph);
                        if (rel_pairs.size() < 256) rel_pairs.push_back({ti, tj});
                    }
                }
            }
        }
        for (auto& [b, v] : pm_votes) if (v >= 2) add_h(b, 38.0 + 6.0 * v);

        // 2) Continued-Fraction Approximate Common Divisors (hidden shared bases H!)
        std::unordered_set<u64> candB;
        for (int i = 0; i < m; ++i) {
            for (int j = i + 1; j < m; ++j) {
                u64 a = T[i], b = T[j];
                u64 x = b, y = a, p0 = 0, p1 = 1, q0 = 1, q1 = 0;
                while (y > 0) {
                    u64 c = x / y, nx = y; y = x - c * y; x = nx;
                    u64 np = c * p1 + p0, nq = c * q1 + q0;
                    p0 = p1; p1 = np; q0 = q1; q1 = nq;
                    if (q1 > 128 || p1 > 8192) break;
                    if (q1 >= 2 && p1 > q1) {
                        u64 B = (a + q1 / 2) / q1;
                        if (B >= 1024 && B <= L) candB.insert(B);
                    }
                }
            }
        }
        for (u64 B : candB) {
            int cnt = 0;
            for (u64 t : T) {
                u64 q = (t + B / 2) / B;
                if (q >= 1 && q <= 65536) {
                    u64 r = (t > q * B) ? (t - q * B) : (q * B - t);
                    if (r <= std::max<u64>(4096, B / 512)) ++cnt;
                }
            }
            if (cnt >= 3) add_h(B, 14.0 * cnt);
        }

        // 3) 0.2ms STRICT ALGEBRAIC BILINEAR LATENT-FACTOR RECOVERY (512 <= f <= 2^25, diff <= min(2048, min(u,f)/64)):
        std::unordered_set<u64> bil_factors;
        auto ok_bil = [](u64 a, u64 b, u64 t, u64& diff_out) -> bool {
            if (a < 512 || b < 512) return false;
            u128 p = (u128)a * b;
            diff_out = (p > t) ? (u64)(p - t) : (u64)(t - p);
            u64 lim = std::min<u64>(2048, std::min(a, b) / 64);
            return diff_out <= lim;
        };
        for (u64 t : T) {
            if (t < (1ULL << 18)) continue;
            u64 c = (u64)std::llround(std::sqrt((long double)t));
            u64 d = 0;
            if (c <= (1ULL << 26) && ok_bil(c, c, t, d)) {
                bil_factors.insert(c);
                if (d >= 2) add_h(d, 14.0);
            }
        }
        int tm = std::min(m, 32);
        for (int i = 0; i < tm && bil_factors.size() < 48; ++i) {
            for (int j = i + 1; j < tm && bil_factors.size() < 48; ++j) {
                for (int k = 0; k < tm; ++k) {
                    if (k == i || k == j) continue;
                    long double ratio = ((long double)T[i] * (long double)T[j]) / (long double)T[k];
                    if (ratio < 262144.0L || ratio > 1e16L) continue;
                    u64 A = (u64)std::llround(std::sqrt(ratio));
                    if (A < 512 || A > (1ULL << 25)) continue;
                    u64 B = (T[i] + A / 2) / A;
                    u64 C = (T[j] + A / 2) / A;
                    u64 d1 = 0, d2 = 0, d3 = 0;
                    if (ok_bil(A, B, T[i], d1) && ok_bil(A, C, T[j], d2) && ok_bil(B, C, T[k], d3)) {
                        bil_factors.insert(A); bil_factors.insert(B); bil_factors.insert(C);
                        if (d1 >= 2) add_h(d1, 12.0);
                        if (d2 >= 2) add_h(d2, 12.0);
                        if (d3 >= 2) add_h(d3, 12.0);
                    }
                }
            }
        }
        std::vector<u64> bq(bil_factors.begin(), bil_factors.end());
        for (size_t qi = 0; qi < bq.size() && bil_factors.size() < 64; ++qi) {
            u64 f = bq[qi];
            for (u64 t : T) {
                if (t < (u128)f * 512) continue;
                u64 u = (t + f / 2) / f;
                u64 d = 0;
                if (u <= (1ULL << 28) && ok_bil(u, f, t, d)) {
                    if (bil_factors.insert(u).second) bq.push_back(u);
                    if (d >= 2) add_h(d, 12.0);
                }
            }
        }
        for (u64 f : bil_factors) {
            int hits = 0;
            for (u64 t : T) {
                u64 u = (t + f / 2) / f, d = 0;
                if (ok_bil(u, f, t, d)) ++hits;
            }
            add_h(f, hits >= 2 ? (35.0 + 10.0 * hits) : 20.0);
            if ((f & 1) == 0 && f >= 1024) add_h(f >> 1, 24.0 + 5.0 * hits);
        }

        std::vector<std::pair<double, u64>> all;
        all.reserve(score.size());
        for (auto& [v, sc] : score) all.push_back({sc, v});
        std::sort(all.begin(), all.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        hub_map.init(11);
        for (size_t i = 0; i < all.size() && i < 256; ++i) {
            top_hubs.push_back(all[i].second);
            hub_map.set_if_absent(all[i].second, (u32)(all[i].first + 1.0));
        }
    }
};

// ============================================================================
// FAST S1 TABLE + 60-BIT BACKWARD BEAM (for Cone & Cluster Rebuilds onto K!)
// ============================================================================
struct KBeam {
    std::vector<u64> V;
    FlatHash vmap, s1map;
    std::vector<u64> s1vec;
    bool s1_sorted = false;

    KBeam() { vmap.init(11); s1map.init(18); }

    void rebuild(const std::vector<u64>& initV, u64 L) {
        V = initV;
        std::sort(V.begin(), V.end());
        V.erase(std::unique(V.begin(), V.end()), V.end());
        vmap.clear(); s1map.clear(); s1vec.clear(); s1_sorted = false;
        for (u64 v : V) vmap.set_if_absent(v, 1);
        if (!vmap.has(1)) s1map.set_if_absent(1, 1);
        int n = (int)V.size();
        for (int i = 0; i < n; ++i) {
            u64 a = V[i];
            for (int j = i; j < n; ++j) {
                fwd_ops(a, V[j], L, [&](u64 r) { if (!vmap.has(r)) s1map.set_if_absent(r, 1); });
            }
        }
    }
    void add_val(u64 w, u64 L) {
        if (!w || w > L || vmap.has(w)) return;
        for (u64 v : V) fwd_ops(v, w, L, [&](u64 r) { if (!vmap.has(r)) s1map.set_if_absent(r, 1); });
        fwd_ops(w, w, L, [&](u64 r) { if (!vmap.has(r)) s1map.set_if_absent(r, 1); });
        vmap.set_if_absent(w, 1);
        V.insert(std::lower_bound(V.begin(), V.end(), w), w);
        s1_sorted = false;
    }
    void sync_s1() {
        if (s1_sorted) return;
        s1vec.clear(); s1vec.reserve(s1map.used.size());
        for (u32 idx : s1map.used) {
            u64 k = s1map.keys[idx];
            if (k && !vmap.has(k)) s1vec.push_back(k);
        }
        std::sort(s1vec.begin(), s1vec.end());
        s1_sorted = true;
    }
    inline bool hasV(u64 x) const { return vmap.has(x); }
    inline bool hasS1(u64 x) const { return x && !vmap.has(x) && s1map.has(x); }

    // Fast 0..5-op direct synth of X onto V WITH ANTI-IDENTITY RESERVOIR SAMPLING (`forbid_set`)!
    // Never returns a no-op plan whose helpers are identical to `forbid_set`, AND reservoir-samples
    // diverse equal-cost plans so TriSet actually diffuses through 15..60-bit intermediate space!
    int fast_synth(u64 X, u64 L, int max_c, std::vector<u64>& out, Rng& rng, bool do_fac = false,
                   const std::unordered_set<u64>* forbid_set = nullptr) {
        out.clear();
        if (!X || X > L) return 999;
        if (hasV(X)) return 0;
        if (max_c < 1) return 999;
        if (hasS1(X)) { out = {X}; return 1; }
        if (max_c < 2) return 999;

        int best_c = max_c + 1; std::vector<u64> best_p; int ties = 0;
        auto is_identity = [&](const std::vector<u64>& pl) -> bool {
            if (!forbid_set || forbid_set->empty()) return false;
            int n_help = 0; bool all_old = true;
            for (u64 v : pl) {
                if (v == X || hasV(v)) continue;
                ++n_help;
                if (!forbid_set->count(v)) { all_old = false; break; }
            }
            // Reject ONLY if same cost (n_help >= |forbid_set|) AND 100% old helpers!
            return all_old && n_help >= (int)forbid_set->size();
        };
        auto offer = [&](const std::vector<u64>& pl) {
            int c = (int)pl.size();
            if (c > max_c || c > best_c) return;
            if (is_identity(pl)) return;
            if (c < best_c) { best_c = c; best_p = pl; ties = 1; }
            else if (c == best_c && rng(++ties) == 0) { best_p = pl; }
        };

        // 2 ops: X = v op w (w in S1) — scan randomized V so equal-cost 2-op plans diversify!
        int nv = (int)V.size();
        int ov = nv ? (int)rng((u64)nv) : 0;
        for (int iv = 0; iv < nv; ++iv) {
            u64 v = V[(ov + iv) % nv];
            inv_ops(X, v, L, [&](u64 w) { if (w != X && hasS1(w)) offer({w, X}); });
            if (best_c <= 2 && ties >= 6) break;
        }
        if (best_c <= 2 || max_c < 3) {
            if (best_c <= max_c) { out = std::move(best_p); return best_c; }
            return 999;
        }
        sync_s1();
        if (!s1vec.empty()) {
            int ns1 = (int)s1vec.size();
            // 3a: FULL-SCAN (strided if > 24K) X = s1 +- s2 and s1 * s2 exact!
            int st1 = (ns1 > 24000) ? (ns1 / 24000) : 1;
            int off1 = (int)rng((u64)ns1);
            for (int t = 0; t < ns1; t += st1) {
                int i = (off1 + t) % ns1;
                u64 p = s1vec[i];
                if (p < X) {
                    u64 r = X - p;
                    if (r >= p && hasS1(r)) {
                        if (r == p) offer({p, X}); else offer({p, r, X});
                    }
                } else if (p > X) {
                    u64 r = p - X;
                    if (hasS1(r)) offer({p, r, X});
                }
                if (p > 1 && (u128)p * p <= X && X % p == 0) {
                    u64 q = X / p;
                    if (hasS1(q)) {
                        if (q == p) offer({p, X}); else offer({p, q, X});
                    }
                }
                if (best_c <= 3 && ties >= 8) break;
            }
            // 3b/4b: X = (s1 * v) +- r2 (r2 in V -> 3 ops, r2 in S1 -> 4 ops)
            for (int iv = 0; iv < nv; ++iv) {
                u64 v = V[(ov + iv) % nv];
                if (v < 2 || X / v < 2) continue;
                u64 q = X / v;
                auto jt = std::lower_bound(s1vec.begin(), s1vec.end(), q);
                for (int dd = -10; dd <= 10; ++dd) {
                    i64 idx = (i64)(jt - s1vec.begin()) + dd;
                    if (idx < 0 || idx >= ns1) continue;
                    u64 w = s1vec[idx]; if (w > L / v) continue;
                    u64 pv = w * v, r2 = pv > X ? pv - X : X - pv;
                    if (r2 == 0) offer({w, X});
                    else if (hasV(r2)) offer({w, pv, X});
                    else if (best_c >= 4 && max_c >= 4 && hasS1(r2)) offer({w, pv, r2, X});
                }
                if (best_c <= 3 && ties >= 8) break;
            }
            // 3c/4c: Perturbed multiple X = q * (v +- s) with q, s in V U S1
            for (int iv = 0; iv < nv; ++iv) {
                u64 v = V[(ov + iv) % nv];
                if (v < 500 || v >= X) continue;
                u64 q = (X + v / 2) / v;
                if (q < 2 || q > (1ULL << 20)) continue;
                if (!hasV(q) && !hasS1(q)) continue;
                i128 rem = (i128)X - (i128)q * (i128)v;
                if (rem % (i128)q == 0) {
                    i64 s = (i64)(rem / (i128)q);
                    if (s != 0 && (s > 0 || v > (u64)(-s))) {
                        u64 as = (u64)llabs(s), v2 = (u64)((i64)v + s);
                        if (v2 >= 2 && v2 <= L && (hasV(as) || hasS1(as))) {
                            std::vector<u64> pl;
                            if (!hasV(q)) pl.push_back(q);
                            if (!hasV(as)) pl.push_back(as);
                            if (!hasV(v2)) pl.push_back(v2);
                            pl.push_back(X);
                            offer(pl);
                        }
                    }
                }
            }
            // 4d/5d: TWO-POINTER SCAN ON s1vec FOR X = (s1 * s2) +- (v | s3)!!
            if (best_c >= 4 && max_c >= 4 && X >= 64) {
                int r_ptr = ns1 - 1;
                int st2 = (ns1 > 24000) ? (ns1 / 24000) : 1;
                int hits45 = 0;
                for (int l = 0; l < ns1; l += st2) {
                    u64 a = s1vec[l];
                    if (a < 2) continue;
                    if ((u128)a * a > (u128)X + (u128)(X >> 2)) break;
                    u64 b_want = X / a;
                    while (r_ptr > l && s1vec[r_ptr] > b_want) --r_ptr;
                    int r_lo = std::max(l, r_ptr - 2);
                    int r_hi = std::min(ns1 - 1, r_ptr + 2);
                    for (int r = r_lo; r <= r_hi; ++r) {
                        u64 b = s1vec[r];
                        u128 prod = (u128)a * b;
                        if (prod > L) continue;
                        u64 pv = (u64)prod;
                        if (pv == X) {
                            if (a == b) offer({a, X}); else offer({a, b, X});
                            continue;
                        }
                        u64 rem = (pv > X) ? (pv - X) : (X - pv);
                        if (hasV(rem)) {
                            if (a == b) offer({a, pv, X}); else offer({a, b, pv, X});
                            ++hits45;
                        } else if (best_c >= 5 && max_c >= 5 && hasS1(rem)) {
                            std::vector<u64> pl;
                            pl.push_back(a);
                            if (b != a) pl.push_back(b);
                            pl.push_back(pv);
                            if (rem != a && rem != b && rem != pv) pl.push_back(rem);
                            pl.push_back(X);
                            offer(pl);
                            ++hits45;
                        }
                    }
                    if (best_c <= 4 && ties >= 12) break;
                    if (hits45 >= 48) break;
                }
            }
        }
        // 3e/4e: Exact factoring of X into d * q (d, q in V U S1)
        if (do_fac && best_c > 3) {
            std::vector<u64> divs;
            auto chk_u = [&](u64 U, bool has_v) {
                int vc = has_v ? 1 : 0;
                if (vc + 2 > best_c) return;
                get_divs(U, divs, rng, 128);
                for (u64 d : divs) {
                    if (d < 2 || d * d > U) continue;
                    u64 q = U / d;
                    int cd = hasV(d) ? 0 : (hasS1(d) ? 1 : 99);
                    int cq = hasV(q) ? 0 : (hasS1(q) ? 1 : 99);
                    if (cd + cq + 1 + vc <= best_c) {
                        std::vector<u64> pl;
                        if (cd == 1) pl.push_back(d);
                        if (cq == 1 && q != d) pl.push_back(q);
                        if (has_v) pl.push_back(U);
                        pl.push_back(X);
                        offer(pl);
                    }
                }
            };
            chk_u(X, false);
        }
        if (best_c <= max_c) { out = std::move(best_p); return best_c; }
        return 999;
    }

    // 60-bit Backward Beam onto V (Mod-Div + Double-Div + Near-Diff + Exact-Fac + Anti-Identity!)
    int backward_beam(u64 X, u64 L, int max_c, std::vector<u64>& out, Rng& rng, int width = 20,
                      const std::unordered_set<u64>* forbid_set = nullptr) {
        int fc = fast_synth(X, L, std::min(max_c, 5), out, rng, true, forbid_set);
        if (fc <= std::min(max_c, 4)) return fc;
        int best_c = (fc <= max_c) ? fc : (max_c + 1);
        std::vector<u64> best_p = (fc <= max_c) ? out : std::vector<u64>{};
        if (max_c <= 4) return best_c <= max_c ? best_c : 999;

        sync_s1();
        struct BNode { u64 need; int cost; double sc; std::vector<u64> tail; };
        std::vector<BNode> beam = {{X, 0, 0.135 * std::log2((double)X + 1.0), {}}};
        std::vector<u64> sub, divs;
        int ties_b = (fc <= max_c) ? 1 : 0;

        auto offer_b = [&](std::vector<u64>& pl) {
            int c = (int)pl.size();
            if (c > max_c || c > best_c) return;
            if (forbid_set && !forbid_set->empty()) {
                int nh = 0; bool all_old = true;
                for (u64 v : pl) { if (v == X || hasV(v)) continue; ++nh; if (!forbid_set->count(v)) { all_old = false; break; } }
                if (all_old && nh >= (int)forbid_set->size()) return;
            }
            if (c < best_c) { best_c = c; best_p = pl; ties_b = 1; }
            else if (c == best_c && rng(++ties_b) == 0) { best_p = pl; }
        };

        for (int layer = 0; layer < 4 && !beam.empty(); ++layer) {
            std::vector<BNode> nbeam; nbeam.reserve(256);
            std::unordered_map<u64, int> seen;
            auto push_n = [&](u64 need, int nc, const std::vector<u64>& nt) {
                if (!need || need > L || nc > best_c || nc > max_c) return;
                if (hasV(need)) {
                    std::vector<u64> pl; std::unordered_set<u64> ds;
                    for (auto it = nt.rbegin(); it != nt.rend(); ++it) if (!hasV(*it) && ds.insert(*it).second) pl.push_back(*it);
                    offer_b(pl);
                    return;
                }
                if (hasS1(need) && nc + 1 <= best_c) {
                    std::vector<u64> pl; std::unordered_set<u64> ds;
                    pl.push_back(need); ds.insert(need);
                    for (auto it = nt.rbegin(); it != nt.rend(); ++it) if (!hasV(*it) && ds.insert(*it).second) pl.push_back(*it);
                    offer_b(pl);
                    return;
                }
                if (nc + 2 > best_c) return;
                auto it = seen.find(need); if (it != seen.end() && it->second <= nc) return;
                seen[need] = nc;
                nbeam.push_back({need, nc, (double)nc + 0.135 * std::log2((double)need + 1.0) + 0.05 * rng.u(), nt});
            };

            int blim = (layer == 0) ? 1 : width;
            if ((int)beam.size() > blim) beam.resize(blim);

            for (const auto& bn : beam) {
                u64 Y = bn.need; int bc = bn.cost;
                if (bc + 2 > best_c) continue;
                if (layer >= 1) {
                    int rem = std::min(4, best_c - bc);
                    if (rem >= 2 && fast_synth(Y, L, rem, sub, rng, false, nullptr) <= rem) {
                        std::vector<u64> pl; std::unordered_set<u64> ds;
                        for (u64 v : sub) if (!hasV(v) && ds.insert(v).second) pl.push_back(v);
                        for (auto it = bn.tail.rbegin(); it != bn.tail.rend(); ++it) if (!hasV(*it) && ds.insert(*it).second) pl.push_back(*it);
                        offer_b(pl);
                    }
                }
                if (bc + 2 > best_c) continue;

                // 1) Near-diff Y = v +- rem (v in V)
                auto itv = std::lower_bound(V.begin(), V.end(), Y);
                int pos = (int)(itv - V.begin());
                for (int k = std::max(0, pos - 2); k <= std::min((int)V.size() - 1, pos + 2); ++k) {
                    u64 v = V[k]; if (v == Y) continue;
                    u64 rem = (v > Y) ? (v - Y) : (Y - v);
                    if (rem < Y / 2) { auto nt = bn.tail; nt.push_back(Y); push_n(rem, bc + 1, nt); }
                }

                // 2) Mod-div Y = q * m +- r with m in V (and K*K pairs + sampled S1 on layer 0), r in V U S1!
                auto try_m = [&](u64 m, int dm) {
                    if (m < 3 || m >= Y || bc + dm + 1 >= best_c) return;
                    u64 q0 = Y / m, r0 = Y % m;
                    if (r0 == 0) {
                        auto nt = bn.tail; nt.push_back(Y); if (dm) nt.push_back(m);
                        push_n(q0, bc + dm + 1, nt);
                        return;
                    }
                    auto try_qr = [&](u64 q, u64 r) {
                        int dr = hasV(r) ? 0 : (hasS1(r) ? 1 : 99);
                        if (dr > 1 || bc + dm + dr + 2 >= best_c) return;
                        u64 p = q * m; if (p > L) return;
                        auto nt = bn.tail; nt.push_back(Y);
                        if (dr) nt.push_back(r);
                        nt.push_back(p);
                        if (dm) nt.push_back(m);
                        push_n(q, bc + dm + dr + 2, nt);
                    };
                    try_qr(q0, r0);
                    if ((u128)(q0 + 1) * m <= L) try_qr(q0 + 1, m - r0);
                };
                for (u64 m : V) try_m(m, 0);
                if (layer == 0 && !s1vec.empty()) {
                    int step = std::max(1, (int)s1vec.size() / 800);
                    int off = (int)rng((u64)step);
                    for (int i = off; i < (int)s1vec.size(); i += step) try_m(s1vec[i], 1);
                }
                // 2b) Double-divisor exact check: Y +- r (r in V) divisible by d1 * d2 (d1, d2 in V) -> removes 25-35 bits in 3 ops!
                if (layer == 0 && Y > (1ULL << 32) && bc + 3 < best_c) {
                    std::vector<u64> smallV;
                    for (u64 v : V) if (v >= 16 && v <= (1ULL << 20)) smallV.push_back(v);
                    int nsv = (int)smallV.size();
                    int step_s = std::max(1, nsv / 24);
                    for (int ia = 0; ia < nsv; ia += step_s) {
                        u64 d1 = smallV[ia];
                        for (int ib = ia; ib < nsv; ib += step_s) {
                            u64 d2 = smallV[ib];
                            if ((u128)d1 * d2 >= Y || (u128)d1 * d2 > L) continue;
                            u64 M = d1 * d2;
                            u64 q0 = Y / M, r0 = Y % M;
                            if (r0 == 0) {
                                u64 mid = q0 * d1;
                                auto nt = bn.tail; nt.push_back(Y); nt.push_back(mid);
                                push_n(q0, bc + 2, nt);
                            } else {
                                if (hasV(r0) && bc + 3 < best_c) {
                                    u64 p = q0 * M, mid = q0 * d1;
                                    auto nt = bn.tail; nt.push_back(Y); nt.push_back(p); nt.push_back(mid);
                                    push_n(q0, bc + 3, nt);
                                }
                                u64 r1 = M - r0;
                                if ((u128)(q0 + 1) * M <= L && hasV(r1) && bc + 3 < best_c) {
                                    u64 p = (q0 + 1) * M, mid = (q0 + 1) * d1;
                                    auto nt = bn.tail; nt.push_back(Y); nt.push_back(p); nt.push_back(mid);
                                    push_n(q0 + 1, bc + 3, nt);
                                }
                            }
                        }
                    }
                }

                // 3) Exact Factoring of Y and Y +- v (v in V, small sample) on layer 0!
                if (layer == 0 && Y > (1ULL << 18)) {
                    auto fac_u = [&](u64 U, bool has_v) {
                        int vc = has_v ? 1 : 0;
                        if (bc + vc + 2 >= best_c) return;
                        get_divs(U, divs, rng, 128);
                        for (u64 d : divs) {
                            if (d < 8 || d >= U) continue;
                            int dd = hasV(d) ? 0 : (hasS1(d) ? 1 : 99);
                            if (dd > 1 || bc + vc + dd + 1 >= best_c) continue;
                            auto nt = bn.tail; nt.push_back(Y);
                            if (has_v) nt.push_back(U);
                            if (dd) nt.push_back(d);
                            push_n(U / d, bc + vc + dd + 1, nt);
                        }
                    };
                    fac_u(Y, false);
                    int nv = std::min<int>((int)V.size(), 10);
                    for (int i = 0; i < nv; ++i) {
                        u64 v = V[rng(V.size())];
                        if (Y > v) fac_u(Y - v, true);
                        if (Y <= L - v) fac_u(Y + v, true);
                    }
                }
            }
            std::sort(nbeam.begin(), nbeam.end(), [](const BNode& a, const BNode& b) { return a.sc < b.sc; });
            beam.swap(nbeam);
        }
        if (best_c <= max_c) { out = std::move(best_p); return best_c; }
        return 999;
    }
};

// ============================================================================
// COMPONENT 1: ULTRA-FAST 512-BIT UNORDERED VALUE-SET TRIPLE ENGINE (TriSet)
// ============================================================================
struct TriSet {
    const Puzzle& P;
    const HubBank& hubs;
    u64 L;
    Rng rng;

    u64 val[MAX_V] = {};
    int tpos[MAX_V] = {};
    bool alive[MAX_V] = {}, isS[MAX_V] = {}, isT[MAX_V] = {};
    bool time_local = false;
    int win_half = 60;
    const std::unordered_map<u64, int>* ref_tpos = nullptr;
    int al[MAX_V]; u64 av[MAX_V]; int nal = 0, max_slot = 0;
    std::vector<int> freeS;
    int one_slot = -1;
    std::vector<int> seeds;
    int n_start = 0;

    static constexpr int HBITS = 11, HSZ = 1 << HBITS, HMASK = HSZ - 1;
    u64 hk[HSZ] = {}; i16 hv[HSZ] = {};

    struct Tri { u16 a, b, c; u8 m; }; // m=0: a+b=c, m=1: a*b=c (a<=b)
    Tri tri[MAX_TRI];
    struct Inc { u16 p, q, t; u8 fl; }; // fl=0: normal, fl=1: c in a=b, fl=2: a in a=b
    std::vector<Inc> inc[MAX_V];
    std::vector<int> freeT;

    u64 Rb[MAX_V][WORDS];
    u64 rem_mask[WORDS], Mset[WORDS];
    int nM = 0; bool Rok = false;

    FlatHash pt;
    std::vector<u64> cand, cand_hi;
    u64 hi_thresh = 16384;
    bool pt_dirty = true;

    bool gone[MAX_V] = {}, free_mark[MAX_V] = {}, vis[MAX_V] = {};
    int que[MAX_V]; u16 wl[MAX_V]; bool inq[MAX_V];

    u64 st_add = 0, st_rem = 0, st_rb = 0, st_rb_ok = 0, st_cl_ok = 0;

    TriSet(const Puzzle& p, const HubBank& hb, u64 seed) : P(p), hubs(hb), L(p.vl), rng(seed) {
        freeS.reserve(MAX_V); for (int i = MAX_V - 1; i >= 0; --i) freeS.push_back(i);
        freeT.reserve(MAX_TRI); for (int i = MAX_TRI - 1; i >= 0; --i) freeT.push_back(i);
        memset(rem_mask, 0, sizeof rem_mask); memset(Mset, 0, sizeof Mset);
        pt.init(17);
        u64 mt = 1; for (u64 t : p.targets) mt = std::max(mt, t);
        hi_thresh = std::clamp<u64>(mt >> 14, 1024ULL, 1ULL << 18);
    }

    inline int look(u64 v) const {
        if (!v) return -1;
        size_t i = mix64(v) & HMASK;
        while (hk[i]) { if (hk[i] == v) return hv[i]; i = (i + 1) & HMASK; }
        return -1;
    }
    inline void hput(u64 v, int s) { size_t i = mix64(v) & HMASK; while (hk[i]) i = (i + 1) & HMASK; hk[i] = v; hv[i] = (i16)s; }
    inline void hdel(u64 v) {
        size_t i = mix64(v) & HMASK; while (hk[i] != v) i = (i + 1) & HMASK;
        size_t j = i;
        for (;;) {
            j = (j + 1) & HMASK; if (!hk[j]) break;
            size_t k = mix64(hk[j]) & HMASK;
            if (((j - k) & HMASK) >= ((j - i) & HMASK)) { hk[i] = hk[j]; hv[i] = hv[j]; i = j; }
        }
        hk[i] = 0;
    }
    inline bool removable(int u) const { return alive[u] && !isS[u] && !isT[u] && u != one_slot; }
    inline int cost() const { return nal - n_start; }
    inline void set_rem(int s) {
        u64 b = 1ULL << (s & 63);
        if (removable(s)) rem_mask[s >> 6] |= b; else rem_mask[s >> 6] &= ~b;
    }

    void add_tri(int a, int b, int c, u8 m) {
        if (freeT.empty()) return;
        int t = freeT.back(); freeT.pop_back();
        tri[t] = {(u16)a, (u16)b, (u16)c, m};
        if (a != b) {
            inc[a].push_back({(u16)b, (u16)c, (u16)t, 0});
            inc[b].push_back({(u16)a, (u16)c, (u16)t, 0});
            inc[c].push_back({(u16)a, (u16)b, (u16)t, 0});
        } else {
            inc[a].push_back({(u16)c, (u16)c, (u16)t, 2});
            inc[c].push_back({(u16)a, (u16)a, (u16)t, 1});
        }
    }
    void rm_inc(int x, int t) {
        auto& v = inc[x];
        for (size_t i = 0; i < v.size(); ++i) if (v[i].t == t) { v[i] = v.back(); v.pop_back(); return; }
    }
    void del_tri(int t) {
        int a = tri[t].a, b = tri[t].b, c = tri[t].c;
        rm_inc(a, t); if (b != a) rm_inc(b, t); rm_inc(c, t);
        freeT.push_back(t);
    }

    struct Rel { int a, b, c; u8 m; };
    std::vector<Rel> rel_buf;
    void enum_rels(u64 w) {
        rel_buf.clear(); if (!w) return;
        int z; u64 Lw = L / w;
        for (int i = 0; i < nal; ++i) {
            int s = al[i]; u64 v = av[i];
            if (v <= L - w && (z = look(v + w)) >= 0) rel_buf.push_back({-1, s, z, 0});
            if (w > v && w - v >= v && (z = look(w - v)) >= 0) rel_buf.push_back({s, z, -1, 0});
            if (w > 1 && v > 1) {
                if (v <= Lw && (z = look(v * w)) >= 0) rel_buf.push_back({-1, s, z, 1});
                if (v < w && w % v == 0) { u64 q = w / v; if (q >= v && (z = look(q)) >= 0) rel_buf.push_back({s, z, -1, 1}); }
            }
        }
        if (w <= L - w && (z = look(w + w)) >= 0) rel_buf.push_back({-1, -1, z, 0});
        if (w > 1 && w <= Lw && (z = look(w * w)) >= 0) rel_buf.push_back({-1, -1, z, 1});
    }
    static inline bool rel_derives(const Rel& r) { return !(r.a == -1 && r.b == -1) || r.c == -1; }

    int add_node(u64 w) {
        int s = freeS.back(); freeS.pop_back();
        if (s > max_slot) max_slot = s;
        val[s] = w; alive[s] = true; isS[s] = false; isT[s] = false;
        // Assign timeline position for time-locality!
        if (ref_tpos) {
            auto it = ref_tpos->find(w);
            if (it != ref_tpos->end()) tpos[s] = it->second;
            else {
                int best_tp = 1000000;
                for (const auto& r : rel_buf) {
                    if (rel_derives(r)) {
                        int tp = 0;
                        if (r.a >= 0) tp = std::max(tp, tpos[r.a]);
                        if (r.b >= 0) tp = std::max(tp, tpos[r.b]);
                        if (r.c >= 0) tp = std::max(tp, tpos[r.c]);
                        if (tp < best_tp) best_tp = tp;
                    }
                }
                tpos[s] = (best_tp < 900000) ? (best_tp + 1) : (nal / 2);
            }
        } else tpos[s] = nal;
        int j = (int)(std::lower_bound(av, av + nal, w) - av);
        memmove(av + j + 1, av + j, (nal - j) * sizeof(u64));
        memmove(al + j + 1, al + j, (nal - j) * sizeof(int));
        av[j] = w; al[j] = s; ++nal; hput(w, s);
        if (w == 1) one_slot = s;
        set_rem(s);
        for (const auto& r : rel_buf) {
            int a = r.a < 0 ? s : r.a, b = r.b < 0 ? s : r.b, c = r.c < 0 ? s : r.c;
            if (a > b) std::swap(a, b);
            add_tri(a, b, c, r.m);
        }
        Rok = false;
        if (!pt_dirty) {
            for (int i = 0; i < nal; ++i)
                fwd_ops(av[i], w, L, [&](u64 r) {
                    if (look(r) < 0 && pt.add_cnt(r, 1) == 2) {
                        cand.push_back(r);
                        if (r >= hi_thresh) cand_hi.push_back(r);
                    }
                });
        }
        return s;
    }

    void del_node(int s) {
        u64 w = val[s];
        while (!inc[s].empty()) del_tri(inc[s].back().t);
        hdel(w);
        int j = (int)(std::lower_bound(av, av + nal, w) - av);
        memmove(av + j, av + j + 1, (nal - j - 1) * sizeof(u64));
        memmove(al + j, al + j + 1, (nal - j - 1) * sizeof(int));
        --nal; alive[s] = false; freeS.push_back(s);
        if (s == one_slot) one_slot = -1;
        set_rem(s); Rok = false;
        if (!pt_dirty) {
            for (int i = 0; i < nal; ++i) fwd_ops(av[i], w, L, [&](u64 r) { pt.add_cnt(r, -1); });
            fwd_ops(w, w, L, [&](u64 r) { pt.add_cnt(r, -1); });
            if (pt.get(w) >= 2) { cand.push_back(w); if (w >= hi_thresh) cand_hi.push_back(w); }
        }
    }

    void rebuild_pairs() {
        size_t est = std::max<size_t>(16384, (size_t)nal * (size_t)nal * 3);
        int bits = 15; while ((1ULL << bits) < est * 2 && bits < 20) ++bits;
        pt.init(bits); cand.clear(); cand_hi.clear();
        for (int i = 0; i < nal; ++i) {
            u64 a = av[i];
            for (int j = i; j < nal; ++j)
                fwd_ops(a, av[j], L, [&](u64 r) {
                    if (look(r) < 0 && pt.add_cnt(r, 1) == 2) {
                        cand.push_back(r);
                        if (r >= hi_thresh) cand_hi.push_back(r);
                    }
                });
        }
        pt_dirty = false;
    }
    inline void sync_pairs() { if (pt_dirty || pt.used.size() * 4 > pt.keys.size() * 3) rebuild_pairs(); }

    void clear_all() {
        while (nal > 0) {
            int s = al[nal - 1];
            while (!inc[s].empty()) del_tri(inc[s].back().t);
            hdel(val[s]); alive[s] = isS[s] = isT[s] = false; --nal;
        }
        freeS.clear(); for (int i = MAX_V - 1; i >= 0; --i) freeS.push_back(i);
        max_slot = 0; one_slot = -1; seeds.clear(); n_start = 0;
        memset(rem_mask, 0, sizeof rem_mask); memset(Mset, 0, sizeof Mset);
        nM = 0; Rok = false; pt_dirty = true;
    }

    bool load_set(const std::vector<u64>& S) {
        clear_all();
        std::unordered_set<u64> uniq; uniq.reserve(S.size() * 2 + 16);
        std::vector<u64> startU, extra;
        for (u64 s : P.starts) if (uniq.insert(s).second) startU.push_back(s);
        for (u64 v : S) if (v >= 1 && v <= L && uniq.insert(v).second) extra.push_back(v);
        if ((int)(startU.size() + extra.size()) >= MAX_V - 4) return false;
        std::unordered_set<u64> tset(P.targets.begin(), P.targets.end());
        for (u64 t : tset) if (!uniq.count(t)) return false;
        for (u64 s : startU) { rel_buf.clear(); int sl = add_node(s); isS[sl] = true; if (tset.count(s)) isT[sl] = true; set_rem(sl); seeds.push_back(sl); }
        n_start = (int)seeds.size();
        for (u64 v : extra) { enum_rels(v); int sl = add_node(v); if (tset.count(v)) isT[sl] = true; set_rem(sl); }
        pt_dirty = true;
        return closure_count(false) == nal;
    }

    int closure_count(bool use_marks) {
        memset(vis, 0, (size_t)(max_slot + 1) * sizeof(bool));
        int qt = 0;
        for (int s : seeds) { vis[s] = true; que[qt++] = s; }
        if (one_slot >= 0 && !vis[one_slot] && (!use_marks || (!gone[one_slot] && !free_mark[one_slot]))) {
            vis[one_slot] = true; que[qt++] = one_slot;
        }
        for (int qh = 0; qh < qt; ++qh) {
            int v = que[qh];
            for (const auto& e : inc[v]) {
                if (e.fl & 2) {
                    int y = e.p;
                    if (!vis[y] && (!use_marks || (!gone[y] && !free_mark[y]))) { vis[y] = true; que[qt++] = y; }
                } else {
                    bool a = vis[e.p], b = vis[e.q];
                    if (a ^ b) {
                        int y = a ? e.q : e.p;
                        if (!vis[y] && (!use_marks || (!gone[y] && !free_mark[y]))) { vis[y] = true; que[qt++] = y; }
                    }
                }
            }
        }
        return qt;
    }

    void recompute_rem() {
        int nW = std::min(WORDS, (max_slot >> 6) + 1);
        u64 all_a[WORDS] = {};
        for (int i = 0; i < nal; ++i) all_a[al[i] >> 6] |= (1ULL << (al[i] & 63));
        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            if (isS[s] || s == one_slot) {
                for (int w = 0; w < nW; ++w) Rb[s][w] = all_a[w];
                Rb[s][s >> 6] &= ~(1ULL << (s & 63));
            } else {
                for (int w = 0; w < nW; ++w) Rb[s][w] = 0;
            }
        }
        memset(inq, 0, (size_t)(max_slot + 1) * sizeof(bool));
        int qh = 0, qt = 0;
        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            if (isS[s] || s == one_slot) { wl[qt++ & (MAX_V - 1)] = (u16)s; inq[s] = true; }
        }
        while (qh != qt) {
            int v = wl[qh++ & (MAX_V - 1)]; inq[v] = false;
            const u64* Rv = Rb[v];
            for (const auto& e : inc[v]) {
                if (e.fl & 2) {
                    int y = e.p; u64 chg = 0; int yw = y >> 6; u64 yb = 1ULL << (y & 63);
                    for (int w = 0; w < nW; ++w) {
                        u64 g = (w == yw) ? (Rv[w] & ~yb) : Rv[w];
                        u64 nw = g & ~Rb[y][w]; Rb[y][w] |= nw; chg |= nw;
                    }
                    if (chg && !inq[y]) { wl[qt++ & (MAX_V - 1)] = (u16)y; inq[y] = true; }
                } else if (!(e.fl & 1)) {
                    int p = e.p, q = e.q;
                    {
                        u64 chg = 0; int qw = q >> 6; u64 qb = 1ULL << (q & 63);
                        for (int w = 0; w < nW; ++w) {
                            u64 g = Rv[w] & Rb[p][w]; if (w == qw) g &= ~qb;
                            u64 nw = g & ~Rb[q][w]; Rb[q][w] |= nw; chg |= nw;
                        }
                        if (chg && !inq[q]) { wl[qt++ & (MAX_V - 1)] = (u16)q; inq[q] = true; }
                    }
                    {
                        u64 chg = 0; int pw = p >> 6; u64 pb = 1ULL << (p & 63);
                        for (int w = 0; w < nW; ++w) {
                            u64 g = Rv[w] & Rb[q][w]; if (w == pw) g &= ~pb;
                            u64 nw = g & ~Rb[p][w]; Rb[p][w] |= nw; chg |= nw;
                        }
                        if (chg && !inq[p]) { wl[qt++ & (MAX_V - 1)] = (u16)p; inq[p] = true; }
                    }
                }
            }
        }
        for (int w = 0; w < nW; ++w) Mset[w] = rem_mask[w];
        for (int w = nW; w < WORDS; ++w) Mset[w] = 0;
        for (int i = 0; i < nal; ++i) {
            int s = al[i], sw = s >> 6; u64 sb = 1ULL << (s & 63);
            for (int w = 0; w < nW; ++w) Mset[w] &= (w == sw) ? (Rb[s][w] | sb) : Rb[s][w];
        }
        nM = 0; for (int w = 0; w < nW; ++w) nM += __builtin_popcountll(Mset[w]);
        Rok = true;
    }
    inline void ensureR() { if (!Rok) recompute_rem(); }

    int pickM() {
        int r = (int)rng(nM);
        int nW = std::min(WORDS, (max_slot >> 6) + 1);
        for (int w = 0; w < nW; ++w) {
            int c = __builtin_popcountll(Mset[w]);
            if (r < c) { u64 m = Mset[w]; while (r--) m &= m - 1; return (w << 6) | __builtin_ctzll(m); }
            r -= c;
        }
        return -1;
    }
    void prune_all() {
        ensureR();
        while (nM > 0) { del_node(pickM()); ++st_rem; ensureR(); }
    }
    std::vector<u64> cur_set() const { return std::vector<u64>(av, av + nal); }

    bool add_one(double s_cur) {
        sync_pairs();
        if (cand.empty() || nal >= MAX_V - 10) return false;
        u64 w = 0;
        // BIT-STRATIFIED SAMPLING: 48% of picks come strictly from `cand_hi` (>= hi_thresh) so tiny 1..12b noise
        // NEVER drowns out high-bit 15..55b bridging collisions!
        bool use_hi = (!cand_hi.empty() && rng(100) < 48);
        auto& pool = use_hi ? cand_hi : cand;
        for (int att = 0; att < 10; ++att) {
            if (pool.empty()) {
                if (use_hi && !cand.empty()) { use_hi = false; break; }
                return false;
            }
            size_t idx = (size_t)rng(pool.size()); u64 c = pool[idx];
            if (look(c) >= 0 || pt.get(c) < 2) { pool[idx] = pool.back(); pool.pop_back(); continue; }
            w = c;
            if (s_cur >= 0.15 && rng.u() < 0.30) {
                double bsc = (double)pt.get(w) + (hubs.hub_map.has(w) ? 14.0 : 0.0);
                for (int q = 0; q < 5 && !pool.empty(); ++q) {
                    u64 c2 = pool[rng(pool.size())]; if (look(c2) >= 0) continue;
                    u32 k2 = pt.get(c2); if (k2 < 2) continue;
                    double sc2 = (double)k2 + (hubs.hub_map.has(c2) ? 14.0 : 0.0);
                    if (sc2 > bsc) { bsc = sc2; w = c2; }
                }
            }
            break;
        }
        if (!w && !cand.empty()) {
            for (int att = 0; att < 8 && !cand.empty(); ++att) {
                size_t idx = (size_t)rng(cand.size()); u64 c = cand[idx];
                if (look(c) >= 0 || pt.get(c) < 2) { cand[idx] = cand.back(); cand.pop_back(); continue; }
                w = c; break;
            }
        }
        if (!w || w > L || look(w) >= 0) return false;
        enum_rels(w);
        bool der = (w == 1);
        bool local_ok = !time_local;
        for (const auto& r : rel_buf) {
            if (rel_derives(r)) {
                der = true;
                if (time_local) {
                    int pa = -1, pb = -1;
                    if (r.a >= 0) pa = tpos[r.a];
                    if (r.b >= 0) { if (pa < 0) pa = tpos[r.b]; else pb = tpos[r.b]; }
                    if (r.c >= 0) { if (pa < 0) pa = tpos[r.c]; else if (pb < 0) pb = tpos[r.c]; }
                    if (pa < 0 || pb < 0 || pa <= 36 || pb <= 36 || std::abs(pa - pb) <= win_half) local_ok = true;
                }
            }
        }
        if (!der || rel_buf.size() < 2 || !local_ok) return false;
        add_node(w); ++st_add; return true;
    }

    bool hub_inject() {
        if (hubs.top_hubs.empty() || nal >= MAX_V - 12) return false;
        sync_pairs();
        for (int att = 0; att < 6; ++att) {
            u64 H = hubs.top_hubs[rng(hubs.top_hubs.size())];
            if (H > L || look(H) >= 0) continue;
            enum_rels(H);
            bool der = (H == 1); for (const auto& r : rel_buf) if (rel_derives(r)) { der = true; break; }
            if (der) { add_node(H); ++st_add; return true; }
            // 2-step bridge into V
            u64 br = 0; int off = (int)rng(nal);
            for (int k = 0; k < nal && k < 56 && !br; ++k) {
                inv_ops(H, av[(off + k) % nal], L, [&](u64 w) {
                    if (!br && w >= 1 && w <= L && look(w) < 0 && (w == 1 || pt.get(w) >= 1)) br = w;
                });
            }
            if (br) {
                enum_rels(br); bool d1 = (br == 1); for (const auto& r : rel_buf) if (rel_derives(r)) { d1 = true; break; }
                if (d1) {
                    add_node(br); ++st_add; enum_rels(H);
                    bool d2 = false; for (const auto& r : rel_buf) if (rel_derives(r)) { d2 = true; break; }
                    if (d2) { add_node(H); ++st_add; return true; }
                }
            }
        }
        return false;
    }

    int compute_rm(const std::vector<int>& xs, std::vector<int>& Rm, int cap) {
        Rm.clear();
        for (int x : xs) free_mark[x] = true;
        int cur_r = closure_count(true);
        u8 in_base[MAX_V] = {};
        for (int i = 0; i < cur_r; ++i) in_base[que[i]] = 1;
        std::vector<int> qrm;
        for (int x : xs) for (const auto& e : inc[x]) {
            if (e.fl & 2) continue;
            if (removable(e.p) && !free_mark[e.p] && in_base[e.p]) qrm.push_back(e.p);
            if (removable(e.q) && !free_mark[e.q] && in_base[e.q]) qrm.push_back(e.q);
        }
        while (!qrm.empty() && (int)Rm.size() < cap) {
            int idx = (int)rng(qrm.size()); int u = qrm[idx]; qrm[idx] = qrm.back(); qrm.pop_back();
            if (gone[u] || free_mark[u] || !removable(u) || !in_base[u]) continue;
            gone[u] = true;
            if (closure_count(true) == cur_r - 1) {
                --cur_r; Rm.push_back(u);
                for (const auto& e : inc[u]) {
                    if (e.fl & 2) continue;
                    if (removable(e.p) && !gone[e.p] && !free_mark[e.p] && in_base[e.p]) qrm.push_back(e.p);
                    if (removable(e.q) && !gone[e.q] && !free_mark[e.q] && in_base[e.q]) qrm.push_back(e.q);
                }
            } else gone[u] = false;
        }
        return (int)Rm.size();
    }
    void release_marks(const std::vector<int>& xs, const std::vector<int>& Rm) {
        for (int r : Rm) gone[r] = false;
        for (int x : xs) free_mark[x] = false;
    }

    // Build time-localized K_win around `center_tp` when time_local is enabled!
    // Keeps peak registers <= 48 AND gives 16x speedup on KBeam::rebuild!
    void filter_K_window(const std::vector<u64>& K, int center_tp, std::vector<u64>& Kout) const {
        if (!time_local || (int)K.size() <= 72) { Kout = K; return; }
        std::vector<std::pair<int, u64>> scored;
        scored.reserve(K.size());
        for (u64 v : K) {
            int s = look(v);
            int tp = (s >= 0) ? tpos[s] : center_tp;
            int dist = std::abs(tp - center_tp);
            // Always keep starting values & early permanent constants (tp <= 32) AND nodes near center_tp!
            int pri = (s >= 0 && isS[s]) ? -10000 : ((tp <= 30) ? (tp - 1000) : dist);
            if (pri <= win_half) scored.push_back({pri, v});
        }
        if (scored.size() > 74) {
            std::nth_element(scored.begin(), scored.begin() + 74, scored.end());
            scored.resize(74);
        }
        Kout.clear(); Kout.reserve(scored.size());
        for (auto& [p, v] : scored) Kout.push_back(v);
        // Ensure starts are always included
        for (int s : seeds) Kout.push_back(val[s]);
        std::sort(Kout.begin(), Kout.end());
        Kout.erase(std::unique(Kout.begin(), Kout.end()), Kout.end());
    }

    // Fast cone rebuild for single node x (supports 0..4 helper fast_synth + 60-bit beam for big cones f>=4!)
    bool rebuild_cone(int allow, KBeam& kb, bool use_60bit) {
        ++st_rb;
        int x = -1;
        bool wantT = (rng(100) < 58);
        for (int g = 0; g < 48; ++g) {
            int s = al[rng(nal)];
            if (!isS[s] && s != one_slot && (!wantT || isT[s])) { x = s; break; }
        }
        if (x < 0) return false;
        int x_tp = tpos[x];
        std::vector<int> xs = {x}, Rm;
        int f = compute_rm(xs, Rm, 14);
        if (f == 0) { release_marks(xs, Rm); return false; }
        int qt = closure_count(true);
        std::vector<u64> K(qt); for (int i = 0; i < qt; ++i) K[i] = val[que[i]];
        std::sort(K.begin(), K.end());
        u64 X = val[x];
        std::unordered_set<u64> rm_set; for (int r : Rm) rm_set.insert(val[r]);
        release_marks(xs, Rm);

        std::vector<u64> Kwin;
        filter_K_window(K, x_tp, Kwin);
        auto hasKw = [&](u64 v) { return std::binary_search(Kwin.begin(), Kwin.end(), v); };
        // Ultra-fast 0-helper check (5us!)
        bool h0 = false;
        for (u64 k : Kwin) { inv_ops(X, k, L, [&](u64 w) { if (w != X && hasKw(w)) h0 = true; }); if (h0) break; }
        if (h0) {
            auto snap = cur_set(); int c0 = cost();
            std::vector<u64> ns; for (u64 v : snap) if (!rm_set.count(v)) ns.push_back(v);
            if (load_set(ns) && cost() < c0) { ++st_rb_ok; return true; }
            load_set(snap);
        }
        if (f < 2 && allow <= 0) return false;
        // Fast 1-helper check using incremental `pt` BEFORE building KBeam! (SKIP if fast1 is the exact removed node!)
        sync_pairs();
        u64 fast1 = 0;
        for (u64 k : Kwin) {
            inv_ops(X, k, L, [&](u64 w) {
                if (fast1 || w == X || hasKw(w)) return;
                if (f == 1 && rm_set.count(w)) return; // anti-identity!
                if (w != 1 && pt.get(w) == 0) return;
                if (look(w) >= 0 && !rm_set.count(w)) return;
                bool okK = (w == 1);
                if (!okK) for (u64 k2 : Kwin) { inv_ops(w, k2, L, [&](u64 u) { if (hasKw(u)) okK = true; }); if (okK) break; }
                if (okK) fast1 = w;
            });
            if (fast1) break;
        }
        if (fast1 && 1 <= f + allow) {
            auto snap = cur_set(); int c0 = cost();
            std::vector<u64> ns; for (u64 v : snap) if (!rm_set.count(v)) ns.push_back(v);
            ns.push_back(fast1);
            if (load_set(ns) && cost() <= c0 + allow) { ++st_rb_ok; return true; }
            load_set(snap);
        }
        if (f < 2 && allow <= 0) return false;
        if (!time_local && nal >= 160 && f <= 3 && rng(4) != 0) return false;

        kb.rebuild(Kwin, L);
        std::vector<u64> plan;
        int cap = std::min(use_60bit ? 10 : 6, f + allow + 1);
        int pc = (use_60bit && f >= 3) ? kb.backward_beam(X, L, cap, plan, rng, 20, &rm_set)
                                       : kb.fast_synth(X, L, std::min(cap, 5), plan, rng, f >= 3, &rm_set);
        if (pc > cap) return false;
        int c_new = 0;
        for (u64 v : plan) {
            if (v == X || kb.hasV(v)) continue;
            int sl = look(v);
            if (sl >= 0 && !rm_set.count(v)) return false;
            ++c_new;
        }
        if (c_new > f + allow) return false;
        auto snap = cur_set(); int c0 = cost();
        std::vector<u64> ns; for (u64 v : snap) if (!rm_set.count(v)) ns.push_back(v);
        for (u64 v : plan) ns.push_back(v);
        if (load_set(ns)) {
            if (allow <= 0) prune_all();
            if (cost() <= c0 + allow) { ++st_rb_ok; return true; }
        }
        load_set(snap);
        return false;
    }

    // Direct Multi-Target Ruin & Joint Resynthesis (time-windowed on large 48-reg puzzles!)
    bool multi_target_ruin(int allow, KBeam& kb) {
        std::vector<int> tslots;
        for (int i = 0; i < nal; ++i) if (isT[al[i]] && !isS[al[i]] && al[i] != one_slot) tslots.push_back(al[i]);
        if (tslots.size() < 2) return false;
        // Sort targets by tpos when time_local so we pick a CONTIGUOUS window of 2..3 nearby targets!
        if (time_local) {
            std::sort(tslots.begin(), tslots.end(), [&](int a, int b){ return tpos[a] < tpos[b]; });
        }
        int max_k = (nal <= 110) ? 5 : 3;
        int k = 2 + (int)rng((u64)std::min<int>(max_k - 1, (int)tslots.size() - 1));
        std::vector<int> xs;
        if (time_local) {
            int st_i = (int)rng((u64)std::max(1, (int)tslots.size() - k + 1));
            for (int j = 0; j < k && st_i + j < (int)tslots.size(); ++j) xs.push_back(tslots[st_i + j]);
        } else {
            if (!hubs.rel_pairs.empty() && rng(2) == 0) {
                auto pr = hubs.rel_pairs[rng(hubs.rel_pairs.size())];
                int s1 = look(pr.first), s2 = look(pr.second);
                if (s1 >= 0 && s2 >= 0 && !isS[s1] && !isS[s2] && s1 != one_slot && s2 != one_slot) {
                    xs.push_back(s1); if (s2 != s1) xs.push_back(s2);
                }
            }
            while ((int)xs.size() < k) {
                int s = tslots[rng(tslots.size())];
                if (std::find(xs.begin(), xs.end(), s) == xs.end()) xs.push_back(s);
            }
        }
        int center_tp = 0; for (int s : xs) center_tp += tpos[s]; center_tp /= (int)xs.size();
        std::vector<int> Rm;
        int fj = compute_rm(xs, Rm, 22);
        if (fj < 3) { release_marks(xs, Rm); return false; }
        int qt = closure_count(true);
        std::vector<u64> K(qt); for (int i = 0; i < qt; ++i) K[i] = val[que[i]];
        std::unordered_set<u64> rm_set; for (int r : Rm) rm_set.insert(val[r]);
        std::vector<u64> openT; for (int s : xs) openT.push_back(val[s]);
        release_marks(xs, Rm);

        std::vector<u64> Kwin;
        filter_K_window(K, center_tp, Kwin);
        auto snap = cur_set(); int c0 = cost();
        kb.rebuild(Kwin, L);
        std::vector<u64> added;
        int budget = fj + (int)openT.size() + std::max(0, allow) + 1;
        // Greedy cheapest-next target ordering (allows massive cross-target sharing!)
        while (!openT.empty()) {
            // Drain 0-op or 1-op targets immediately!
            bool prog = true;
            while (prog && !openT.empty()) {
                prog = false;
                for (size_t i = 0; i < openT.size(); ++i) {
                    if (kb.hasV(openT[i])) { openT.erase(openT.begin() + i); --i; prog = true; }
                    else if (kb.hasS1(openT[i])) {
                        kb.add_val(openT[i], L); added.push_back(openT[i]);
                        openT.erase(openT.begin() + i); --i; prog = true;
                    }
                }
            }
            if (openT.empty()) break;
            int rem_b = budget - (int)added.size();
            if (rem_b < (int)openT.size()) return false;
            int bi = -1, bc = std::min(10, rem_b) + 1;
            std::vector<u64> bpl, pl;
            for (size_t i = 0; i < openT.size(); ++i) {
                int c = kb.backward_beam(openT[i], L, bc - 1, pl, rng, 16);
                if (c < bc) { bc = c; bi = (int)i; bpl = pl; if (bc <= 2) break; }
            }
            if (bi < 0) return false;
            for (u64 v : bpl) { kb.add_val(v, L); added.push_back(v); }
            openT.erase(openT.begin() + bi);
        }
        std::vector<u64> ns; for (u64 v : snap) if (!rm_set.count(v)) ns.push_back(v);
        for (u64 v : added) ns.push_back(v);
        if (load_set(ns)) {
            if (allow <= 0) prune_all();
            if (cost() <= c0 + allow) { ++st_cl_ok; return true; }
        }
        load_set(snap);
        return false;
    }

    // MASSIVE-RUIN (25%..65% TARGETS RIPPED AT ONCE!) + UNION-PRUNE CROSSOVER!
    // Un-pins 4..18-target shared hubs that 1..3-target ruin can NEVER break, keeps a rich 40-60% core K,
    // re-synthesizes the ripped targets jointly with KBeam (s1*s2+-s3, K*K double-div, PM, bilinear),
    // then splices the best sub-DAGs via multi-order prune_all(V_old U V_new)!
    bool massive_ruin_crossover(int strategy, KBeam& kb, int* out_delta = nullptr) {
        std::vector<int> tslots;
        for (int i = 0; i < nal; ++i) if (isT[al[i]] && !isS[al[i]] && al[i] != one_slot) tslots.push_back(al[i]);
        int nt = (int)tslots.size();
        if (nt < 4) return false;

        std::vector<int> xs;
        if (strategy == 0) {
            // Strategy 0: Big Shared-Hub Cone (find an intermediate u whose removal disconnects 4..65% of targets!)
            std::vector<int> ints;
            for (int i = 0; i < nal; ++i) if (!isS[al[i]] && !isT[al[i]] && al[i] != one_slot) ints.push_back(al[i]);
            if (!ints.empty()) {
                for (int att = 0; att < 24; ++att) {
                    int u = ints[rng(ints.size())];
                    gone[u] = true; int r0 = closure_count(true); gone[u] = false;
                    if (r0 >= nal - 2) continue;
                    u8 inK0[MAX_V] = {}; for (int i = 0; i < r0; ++i) inK0[que[i]] = 1;
                    std::vector<int> depT;
                    for (int s : tslots) if (!inK0[s]) depT.push_back(s);
                    if ((int)depT.size() >= 4 && (int)depT.size() <= std::max(6, (nt * 7) / 10)) { xs = std::move(depT); break; }
                }
            }
        }
        if (xs.empty()) {
            // Strategy 1/2/3: Random / Value-Sorted / Timeline-Contiguous 30%..60% of targets!
            if (strategy == 1) std::sort(tslots.begin(), tslots.end(), [&](int a, int b){ return val[a] < val[b]; });
            else if (strategy == 2) std::sort(tslots.begin(), tslots.end(), [&](int a, int b){ return tpos[a] < tpos[b]; });
            else for (int i = nt; i > 1; --i) std::swap(tslots[i - 1], tslots[rng(i)]);

            int k = std::clamp((int)(nt * (0.30 + 0.35 * rng.u())), 4, std::max(4, nt - 2));
            if (strategy == 1 || strategy == 2) {
                int st_i = (int)rng((u64)std::max(1, nt - k + 1));
                for (int j = 0; j < k && st_i + j < nt; ++j) xs.push_back(tslots[st_i + j]);
            } else {
                for (int j = 0; j < k; ++j) xs.push_back(tslots[j]);
            }
        }

        // Compute ALL nodes exclusively supporting xs (up to 160 nodes!)
        std::vector<int> Rm;
        int fj = compute_rm(xs, Rm, 160);
        if (fj < 4) { release_marks(xs, Rm); return false; }
        int qt = closure_count(true);
        std::vector<u64> K(qt); for (int i = 0; i < qt; ++i) K[i] = val[que[i]];
        std::unordered_set<u64> rm_set; for (int r : Rm) rm_set.insert(val[r]);
        std::vector<u64> openT; for (int s : xs) openT.push_back(val[s]);
        release_marks(xs, Rm);

        auto snap = cur_set(); int c0 = cost();
        kb.rebuild(K, L);

        // Optionally seed 1-2 diverse non-pow2 fresh anchors or missing hubs into K!
        if (rng(2) == 0 && !hubs.top_hubs.empty()) {
            for (int att = 0; att < 3; ++att) {
                u64 H = hubs.top_hubs[rng(std::min<size_t>(hubs.top_hubs.size(), 16))];
                if (kb.hasV(H)) continue;
                std::vector<u64> ph;
                if (kb.fast_synth(H, L, 3, ph, rng, false) <= 3) {
                    for (u64 v : ph) kb.add_val(v, L);
                    break;
                }
            }
        }

        std::vector<u64> added;
        int budget = fj + (int)openT.size() + 18; // generous slack because union-prune picks best sub-DAGs!
        while (!openT.empty()) {
            bool prog = true;
            while (prog && !openT.empty()) {
                prog = false;
                for (size_t i = 0; i < openT.size(); ++i) {
                    if (kb.hasV(openT[i])) { openT.erase(openT.begin() + i); --i; prog = true; }
                    else if (kb.hasS1(openT[i])) {
                        kb.add_val(openT[i], L); added.push_back(openT[i]);
                        openT.erase(openT.begin() + i); --i; prog = true;
                    }
                }
            }
            if (openT.empty()) break;
            if ((int)added.size() > budget) return false;
            // Fast 2..5-op sweep across ALL remaining openT (includes s1*s2+-s3 & s1+-s2!)
            int bi = -1, bc = 6; std::vector<u64> bpl, pl;
            for (size_t i = 0; i < openT.size(); ++i) {
                int c = kb.fast_synth(openT[i], L, std::min(5, bc - 1), pl, rng, false);
                if (c < bc) { bc = c; bi = (int)i; bpl = pl; if (bc <= 2) break; }
            }
            if (bi >= 0 && bc <= 5) {
                for (u64 v : bpl) { kb.add_val(v, L); added.push_back(v); }
                openT.erase(openT.begin() + bi);
                continue;
            }
            // Otherwise pick best of 4 candidates via backward_beam!
            std::vector<int> cands;
            cands.push_back(0);
            for (int q = 0; q < 3 && cands.size() < openT.size(); ++q) {
                int idx = (int)rng(openT.size());
                if (std::find(cands.begin(), cands.end(), idx) == cands.end()) cands.push_back(idx);
            }
            double bsc = 1e18; bi = -1; bpl.clear();
            for (int idx : cands) {
                int c = kb.backward_beam(openT[idx], L, 10, pl, rng, 18);
                if (c <= 10) {
                    double sc = (double)c - 0.04 * std::log2((double)openT[idx] + 1.0);
                    if (sc < bsc) { bsc = sc; bi = idx; bpl = pl; }
                }
            }
            if (bi < 0) return false;
            for (u64 v : bpl) { kb.add_val(v, L); added.push_back(v); }
            openT.erase(openT.begin() + bi);
        }

        // First test pure replacement V_new, THEN test UNION-PRUNE (V_old U V_new) in 4 random orders!!
        std::vector<u64> v_new; for (u64 v : snap) if (!rm_set.count(v)) v_new.push_back(v);
        for (u64 v : added) v_new.push_back(v);
        int best_c = c0; std::vector<u64> best_s;
        if (load_set(v_new)) {
            prune_all();
            if (cost() < best_c) { best_c = cost(); best_s = cur_set(); }
        }
        // Union-Prune Crossover: V_old U V_new (if fits in MAX_V)
        std::vector<u64> uni = snap;
        for (u64 v : added) uni.push_back(v);
        std::sort(uni.begin(), uni.end()); uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
        if ((int)uni.size() < MAX_V - 10) {
            for (int pr = 0; pr < 4; ++pr) {
                if (load_set(uni)) {
                    prune_all();
                    if (cost() < best_c) { best_c = cost(); best_s = cur_set(); }
                }
            }
        }
        if (!best_s.empty() && best_c < c0) {
            load_set(best_s);
            if (out_delta) *out_delta = c0 - best_c;
            ++st_cl_ok;
            return true;
        }
        load_set(snap);
        return false;
    }

    // Shared-Hub Cluster Destroy & Rebuild (shatters v8's early-target shared lock-in!)
    bool destroy_cluster(int allow, KBeam& kb) {
        std::vector<int> ints;
        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            if (!isS[s] && !isT[s] && s != one_slot) ints.push_back(s);
        }
        if (ints.empty()) return false;
        for (int att = 0; att < 14; ++att) {
            int u = ints[rng(ints.size())];
            if (!alive[u]) continue;
            gone[u] = true; int r0 = closure_count(true); gone[u] = false;
            if (r0 >= nal - 1) continue;
            u8 inK0[MAX_V] = {}; for (int i = 0; i < r0; ++i) inK0[que[i]] = 1;
            std::vector<int> depT, lost;
            for (int i = 0; i < nal; ++i) {
                int s = al[i];
                if (!inK0[s]) {
                    if (isT[s]) depT.push_back(s);
                    else if (!isS[s] && s != one_slot) lost.push_back(s);
                }
            }
            if (depT.size() < 2 || depT.size() > 8) continue;
            std::vector<int> xs = depT;
            for (int l : lost) xs.push_back(l);
            std::vector<int> RmAnc;
            compute_rm(xs, RmAnc, 12);
            int qt = closure_count(true);
            std::vector<u64> K(qt); for (int i = 0; i < qt; ++i) K[i] = val[que[i]];
            std::unordered_set<u64> rm_set;
            for (int l : lost) rm_set.insert(val[l]);
            for (int r : RmAnc) rm_set.insert(val[r]);
            std::vector<u64> openT; for (int ts : depT) openT.push_back(val[ts]);
            release_marks(xs, RmAnc);

            if (rm_set.size() < 3) continue;
            int center_tp = tpos[u];
            std::vector<u64> Kwin;
            filter_K_window(K, center_tp, Kwin);
            auto snap = cur_set(); int c0 = cost();
            if (rng(2)) std::sort(openT.begin(), openT.end());
            else for (size_t i = openT.size(); i > 1; --i) std::swap(openT[i - 1], openT[rng(i)]);

            kb.rebuild(Kwin, L);
            std::vector<u64> added;
            int budget = (int)rm_set.size() + (int)openT.size() + std::max(0, allow) + 1;
            bool ok = true;
            for (u64 X : openT) {
                if (kb.hasV(X)) continue;
                int rem_b = budget - (int)added.size();
                if (rem_b < 1) { ok = false; break; }
                std::vector<u64> pl;
                int pc = kb.backward_beam(X, L, std::min(10, rem_b), pl, rng, 18);
                if (pc > rem_b) { ok = false; break; }
                for (u64 v : pl) { kb.add_val(v, L); added.push_back(v); }
            }
            if (!ok) continue;
            std::vector<u64> ns; for (u64 v : snap) if (!rm_set.count(v)) ns.push_back(v);
            for (u64 v : added) ns.push_back(v);
            if (load_set(ns)) {
                prune_all();
                if (cost() <= c0 + allow) { ++st_cl_ok; return true; }
            }
            load_set(snap);
        }
        return false;
    }
};

// ============================================================================
// COMPONENT 5: 4-TIER 48-REG SCHEDULER + PARENT-SWITCHING SA + BELADY REMAT!
// ============================================================================
struct DagSpec {
    int n = 0, ns = 0;
    std::vector<u64> val;
    std::vector<bool> isS, isT;
    struct Rec { int a, b; u8 op; };
    std::vector<std::vector<Rec>> recs; // ALL valid ways (a op b = v) in V!
};

static bool build_dag_spec(const Puzzle& P, const std::vector<u64>& V, DagSpec& ds) {
    std::unordered_set<u64> uniq;
    std::vector<u64> vals;
    for (u64 s : P.starts) if (uniq.insert(s).second) vals.push_back(s);
    ds.ns = (int)vals.size();
    for (u64 v : V) if (v >= 1 && v <= P.vl && uniq.insert(v).second) vals.push_back(v);
    ds.n = (int)vals.size();
    ds.val = vals;
    ds.isS.assign(ds.n, false); ds.isT.assign(ds.n, false);
    std::unordered_map<u64, int> id_of; id_of.reserve(ds.n * 2);
    for (int i = 0; i < ds.n; ++i) { id_of[vals[i]] = i; if (i < ds.ns) ds.isS[i] = true; }
    for (u64 t : P.targets) { auto it = id_of.find(t); if (it == id_of.end()) return false; ds.isT[it->second] = true; }
    ds.recs.assign(ds.n, {});
    for (int i = 0; i < ds.n; ++i) {
        u64 a = vals[i];
        for (int j = i; j < ds.n; ++j) {
            u64 b = vals[j];
            auto add = [&](u64 c, u8 op, int ia, int ib) {
                auto it = id_of.find(c);
                if (it != id_of.end() && it->second >= ds.ns && it->second != ia && it->second != ib)
                    ds.recs[it->second].push_back({ia, ib, op});
            };
            if (a <= P.vl - b) add(a + b, OP_ADD, i, j);
            if (a > b) add(a - b, OP_SUB, i, j);
            else if (b > a) add(b - a, OP_SUB, j, i);
            if (a > 1 && b > 1 && a <= P.vl / b) add(a * b, OP_MUL, i, j);
            if (b > 1 && a % b == 0 && a > b) add(a / b, OP_DIV, i, j);
            if (a > 1 && b % a == 0 && b > a) add(b / a, OP_DIV, j, i);
            if (i == j && a >= 1) add(1, OP_DIV, i, i);
        }
    }
    return true;
}

// Compute exact live-register peak AND emit instructions for a fixed (order, parent choice)
// WITH STRICT PROTECTION MASK + BELADY FARTHEST-NEXT-USE REMATERIALIZATION + OPTIONAL CUSTOM
// INITIAL REGISTERS (`init_reg`) AND PINNED LIVE-OUT SET (`pin_out`) FOR SLIDING-WINDOW SPLICING!!
static int emit_with_belady_remat(const Puzzle& P, const DagSpec& ds,
                                  const std::vector<int>& ord,
                                  const std::vector<DagSpec::Rec>& par,
                                  std::vector<Inst>& out, int max_remats,
                                  const std::vector<int>* init_reg = nullptr,
                                  const std::vector<int>* pin_out = nullptr,
                                  std::unordered_map<u64, int>* final_val_reg = nullptr) {
    int n = ds.n, R = P.regs;
    std::vector<std::vector<int>> uses(n);
    int m = (int)ord.size();
    for (int pos = 0; pos < m; ++pos) {
        int v = ord[pos];
        uses[par[v].a].push_back(pos);
        if (par[v].b != par[v].a) uses[par[v].b].push_back(pos);
    }
    if (pin_out) {
        for (int v : *pin_out) if (v >= 0 && v < n) uses[v].push_back(m);
    }
    std::vector<int> use_ptr(n, 0);
    auto next_use = [&](int v, int cur_pos) -> int {
        auto& u = uses[v];
        while (use_ptr[v] < (int)u.size() && u[use_ptr[v]] <= cur_pos) ++use_ptr[v];
        return (use_ptr[v] < (int)u.size()) ? u[use_ptr[v]] : 1000000;
    };

    std::vector<int> reg_of(n, -1);
    std::vector<int> holder(R, -1);
    std::vector<u8> prot(n, 0);
    for (int i = 0; i < ds.ns; ++i) {
        int r = init_reg ? (*init_reg)[i] : i;
        if (r < 0 || r >= R || holder[r] >= 0) return -1;
        reg_of[i] = r; holder[r] = i;
    }

    out.clear(); out.reserve(m + max_remats + 4);
    int remats = 0;

    auto free_dead = [&](int cur_pos) {
        for (int r = 0; r < R; ++r) {
            int v = holder[r];
            if (v >= 0 && !prot[v] && next_use(v, cur_pos) >= 1000000) {
                reg_of[v] = -1; holder[r] = -1;
            }
        }
    };

    auto get_reg = [&](int cur_pos) -> int {
        free_dead(cur_pos);
        for (int r = 0; r < R; ++r) if (holder[r] < 0) return r;
        int best_r = -1; double best_sc = -1e18;
        for (int r = 0; r < R; ++r) {
            int v = holder[r];
            if (v < 0 || prot[v]) continue;
            bool can_re = !ds.isS[v] || !ds.recs[v].empty();
            if (!can_re) continue;
            int nu = next_use(v, cur_pos);
            bool cheap1 = false;
            if (!ds.isS[v] && reg_of[par[v].a] >= 0 && reg_of[par[v].b] >= 0) cheap1 = true;
            else {
                for (const auto& rc : ds.recs[v])
                    if (reg_of[rc.a] >= 0 && reg_of[rc.b] >= 0) { cheap1 = true; break; }
            }
            double sc = (double)nu + (cheap1 ? 800.0 : 0.0);
            if (sc > best_sc) { best_sc = sc; best_r = r; }
        }
        if (best_r < 0) return -1;
        int ev = holder[best_r];
        reg_of[ev] = -1; holder[best_r] = -1;
        return best_r;
    };

    std::function<bool(int, int, int)> ensure_live = [&](int v, int cur_pos, int depth) -> bool {
        if (reg_of[v] >= 0) return true;
        if (remats >= max_remats || depth > 3) return false;
        DagSpec::Rec chosen = {-1, -1, 0};
        for (const auto& rc : ds.recs[v]) {
            if (reg_of[rc.a] >= 0 && reg_of[rc.b] >= 0) { chosen = rc; break; }
        }
        if (chosen.a < 0) {
            if (ds.isS[v]) return false;
            chosen = par[v];
            if (!ensure_live(chosen.a, cur_pos, depth + 1)) return false;
            prot[chosen.a]++;
            bool okb = ensure_live(chosen.b, cur_pos, depth + 1);
            prot[chosen.a]--;
            if (!okb) return false;
        }
        if (reg_of[chosen.a] < 0 || reg_of[chosen.b] < 0) return false;
        prot[chosen.a]++; prot[chosen.b]++;
        int d = get_reg(cur_pos);
        prot[chosen.a]--; prot[chosen.b]--;
        if (d < 0) return false;
        out.push_back({chosen.op, (u8)reg_of[chosen.a], (u8)reg_of[chosen.b], (u8)d});
        if (holder[d] >= 0) reg_of[holder[d]] = -1;
        reg_of[v] = d; holder[d] = v;
        ++remats;
        return true;
    };

    for (int pos = 0; pos < m; ++pos) {
        int v = ord[pos];
        DagSpec::Rec rc = par[v];
        if (reg_of[rc.a] < 0 || reg_of[rc.b] < 0) {
            for (const auto& alt : ds.recs[v]) {
                if (reg_of[alt.a] >= 0 && reg_of[alt.b] >= 0) { rc = alt; break; }
            }
        }
        prot[rc.a]++; prot[rc.b]++;
        bool oka = ensure_live(rc.a, pos, 0);
        bool okb = oka && ensure_live(rc.b, pos, 0);
        if (!okb) { prot[rc.a]--; prot[rc.b]--; return -1; }
        int ra = reg_of[rc.a], rb = reg_of[rc.b];
        if (ra < 0 || rb < 0) { prot[rc.a]--; prot[rc.b]--; return -1; }

        int dest = -1;
        if (next_use(rc.a, pos) >= 1000000) dest = ra;
        else if (next_use(rc.b, pos) >= 1000000) dest = rb;
        else dest = get_reg(pos);
        prot[rc.a]--; prot[rc.b]--;
        if (dest < 0) return -1;

        out.push_back({rc.op, (u8)ra, (u8)rb, (u8)dest});
        if (holder[dest] >= 0) reg_of[holder[dest]] = -1;
        reg_of[v] = dest; holder[dest] = v;
        if (ra != dest && next_use(rc.a, pos) >= 1000000 && holder[ra] == rc.a) { reg_of[rc.a] = -1; holder[ra] = -1; }
        if (rb != dest && next_use(rc.b, pos) >= 1000000 && holder[rb] == rc.b) { reg_of[rc.b] = -1; holder[rb] = -1; }
        if (next_use(v, pos) >= 1000000) { reg_of[v] = -1; holder[dest] = -1; }
    }
    if (pin_out) {
        // Ensure all pinned-out values are live at exit `m`!
        for (int v : *pin_out) if (v >= 0 && v < n) prot[v]++;
        for (int v : *pin_out) {
            if (v >= 0 && v < n && !ensure_live(v, m - 1, 0)) return -1;
        }
        if (final_val_reg) {
            final_val_reg->clear();
            for (int v : *pin_out) if (v >= 0 && v < n && reg_of[v] >= 0) (*final_val_reg)[ds.val[v]] = reg_of[v];
        }
        return (int)out.size();
    }
    return verify_prog(P, out) ? (int)out.size() : -1;
}

struct RefInfo {
    std::unordered_map<u64, int> pos;
    std::unordered_map<u64, std::tuple<u8, u64, u64>> par_val; // exact parent (op, a_val, b_val) from parent prog!
};

// Extract a valid DAG (topological order + parent recipe per node) from unordered value set V,
// seeded by EXACT ORDER-PRESERVING + PARENT-PRESERVING `ref` + EXACT MIN-DELTA-LIVE + Topo SA + Belady Remat!
static int schedule_valueset(const Puzzle& P, const std::vector<u64>& V, int max_allowed_len,
                             const RefInfo& ref, std::vector<Inst>& best_out, Rng& rng,
                             int sa_iters = 8000, int* out_best_pk = nullptr,
                             const std::unordered_map<u64, int>* init_reg_map = nullptr,
                             const std::unordered_set<u64>* pin_out_vals = nullptr,
                             std::unordered_map<u64, int>* final_val_reg = nullptr) {
    DagSpec ds;
    if (!build_dag_spec(P, V, ds)) return -1;
    int n = ds.n, ns = ds.ns;
    int base_len = n - ns;
    if (base_len >= max_allowed_len) return -1;

    std::vector<int> init_reg_vec, pin_out_vec;
    std::vector<u8> is_pinned(n, 0);
    if (init_reg_map) {
        init_reg_vec.resize(ns, -1);
        for (int i = 0; i < ns; ++i) {
            auto it = init_reg_map->find(ds.val[i]);
            if (it == init_reg_map->end()) return -1;
            init_reg_vec[i] = it->second;
        }
    }
    if (pin_out_vals) {
        for (int i = 0; i < n; ++i) if (pin_out_vals->count(ds.val[i])) { pin_out_vec.push_back(i); is_pinned[i] = 1; }
    }

    // Precompute reference positions WITHOUT overwriting nodes already in ref.pos!
    std::vector<int> node_ref(n, 1000000);
    std::vector<u8> has_ref(n, 0);
    for (int i = 0; i < ns; ++i) { node_ref[i] = -1000 + i; has_ref[i] = 1; }
    for (int i = ns; i < n; ++i) {
        auto it = ref.pos.find(ds.val[i]);
        if (it != ref.pos.end()) { node_ref[i] = it->second * 8; has_ref[i] = 1; }
    }
    // Slot ONLY NEW nodes right before their earliest consumer!
    for (int pass = 0; pass < 5; ++pass) {
        for (int v = ns; v < n; ++v) {
            if (node_ref[v] >= 900000) continue;
            for (const auto& rc : ds.recs[v]) {
                if (rc.a >= ns && !has_ref[rc.a] && node_ref[rc.a] > node_ref[v] - 1) node_ref[rc.a] = node_ref[v] - 1;
                if (rc.b >= ns && !has_ref[rc.b] && node_ref[rc.b] > node_ref[v] - 1) node_ref[rc.b] = node_ref[v] - 1;
            }
        }
    }

    // Exact smooth-gradient register pressure evaluator (eliminates flat integer plateau in SA!)
    struct PkScore { int pk; double energy; };
    auto eval_ord_smooth = [&](const std::vector<int>& ord, const std::vector<DagSpec::Rec>& par) -> PkScore {
        static thread_local int last_u[MAX_V];
        static thread_local int need_arr[MAX_V];
        for (int i = 0; i < n; ++i) last_u[i] = -1;
        int m = (int)ord.size();
        for (int p = 0; p < m; ++p) {
            int v = ord[p];
            last_u[par[v].a] = p; last_u[par[v].b] = p;
        }
        if (pin_out_vals) {
            for (int v : pin_out_vec) last_u[v] = m;
        }
        int live = 0;
        for (int i = 0; i < ns; ++i) if (last_u[i] >= 0) ++live;
        int pk = std::max(ns, live);
        for (int p = 0; p < m; ++p) {
            int v = ord[p];
            int d_a = (last_u[par[v].a] == p) ? 1 : 0;
            int d_b = (par[v].b != par[v].a && last_u[par[v].b] == p) ? 1 : 0;
            int need = (d_a || d_b) ? live : (live + 1);
            need_arr[p] = need;
            if (need > pk) pk = need;
            live -= (d_a + d_b);
            if (last_u[v] > p) ++live;
            if (live > pk) pk = live;
        }
        // Smooth energy: primary = pk, secondary = count/weight of positions near pk & > regs, tertiary = sum!
        int cnt_pk = 0, cnt_over = 0; double near_w = 0.0, sum_n = 0.0;
        for (int p = 0; p < m; ++p) {
            int nd = need_arr[p];
            sum_n += nd;
            if (nd == pk) ++cnt_pk;
            if (nd > P.regs) cnt_over += (nd - P.regs) * (nd - P.regs);
            if (nd >= pk - 2) { int d = nd - (pk - 3); near_w += (double)(d * d); }
        }
        double E = 10000.0 * pk + 120.0 * cnt_over + 25.0 * cnt_pk + 2.0 * near_w + 0.005 * sum_n;
        return {pk, E};
    };

    // REVERSE-BEAM (width 48) MINIMUM-PEAK SCHEDULER for a fixed acyclic DAG `(par)`!
    // Schedules backwards from sinks to starts so exact Δ|L| in {-1, 0, +1} is known at EVERY step!
    auto run_reverse_beam = [&](const std::vector<DagSpec::Rec>& par, std::vector<int>& out_ord) -> int {
        int m = n - ns;
        std::vector<std::vector<int>> children(n);
        std::vector<int> init_outdeg(n, 0);
        for (int v = ns; v < n; ++v) {
            int a = par[v].a, b = par[v].b;
            children[a].push_back(v); init_outdeg[a]++;
            if (b != a) { children[b].push_back(v); init_outdeg[b]++; }
        }
        int nW = std::min(WORDS, (n + 63) >> 6);
        struct RState {
            u64 live[WORDS];   // live set AFTER current backward cursor
            u64 done[WORDS];   // already emitted backwards
            int live_cnt;
            int peak;
            u64 hash;
            std::vector<u16> rev_ord;
            std::vector<u16> rdeg;
            std::vector<u16> ready;
        };
        RState root;
        memset(root.live, 0, sizeof root.live);
        memset(root.done, 0, sizeof root.done);
        root.live_cnt = 0; root.peak = ns; root.hash = 0;
        if (pin_out_vals) {
            for (int v : pin_out_vec) {
                root.live[v >> 6] |= (1ULL << (v & 63));
                ++root.live_cnt;
            }
            if (root.live_cnt > root.peak) root.peak = root.live_cnt;
        }
        root.rev_ord.reserve(m);
        root.rdeg.resize(n);
        for (int i = 0; i < n; ++i) root.rdeg[i] = (u16)init_outdeg[i];
        for (int v = ns; v < n; ++v) if (init_outdeg[v] == 0) root.ready.push_back((u16)v);

        auto apply_step = [&](RState& st, int r_idx) {
            int v = st.ready[r_idx];
            st.ready[r_idx] = st.ready.back(); st.ready.pop_back();
            st.done[v >> 6] |= (1ULL << (v & 63));
            st.hash ^= mix64((u64)v + 17);
            st.rev_ord.push_back((u16)v);
            bool v_in_L = (st.live[v >> 6] >> (v & 63)) & 1ULL;
            if (v_in_L) { st.live[v >> 6] &= ~(1ULL << (v & 63)); --st.live_cnt; }
            int after_minus_v = st.live_cnt;
            int a = par[v].a, b = par[v].b;
            bool a_in = (st.live[a >> 6] >> (a & 63)) & 1ULL;
            if (!a_in) { st.live[a >> 6] |= (1ULL << (a & 63)); ++st.live_cnt; }
            bool b_in = (st.live[b >> 6] >> (b & 63)) & 1ULL;
            if (!b_in) { st.live[b >> 6] |= (1ULL << (b & 63)); ++st.live_cnt; }
            // Exact hardware register need at instruction v:
            // If both a and b were already live after v (a_in && b_in), v cannot overwrite either -> needs live_cnt + 1!
            int need = (a_in && b_in) ? (st.live_cnt + 1) : std::max(st.live_cnt, after_minus_v + 1);
            if (need > st.peak) st.peak = need;
            if (a >= ns && --st.rdeg[a] == 0) st.ready.push_back((u16)a);
            if (b != a && b >= ns && --st.rdeg[b] == 0) st.ready.push_back((u16)b);
        };

        // Drain all free dominating steps (Δlive <= -1, i.e., v in L and both a, b in L)!
        auto drain_dom = [&](RState& st) {
            bool prog = true;
            while (prog) {
                prog = false;
                for (size_t i = 0; i < st.ready.size(); ++i) {
                    int v = st.ready[i];
                    bool vin = (st.live[v >> 6] >> (v & 63)) & 1ULL;
                    int a = par[v].a, b = par[v].b;
                    bool ain = (st.live[a >> 6] >> (a & 63)) & 1ULL;
                    bool bin = (st.live[b >> 6] >> (b & 63)) & 1ULL;
                    if (vin && ain && bin) { apply_step(st, (int)i); prog = true; break; }
                }
            }
        };

        const int BEAM_W = 40;
        std::vector<RState> beam; beam.push_back(std::move(root));
        int best_complete_pk = 9999;

        for (int step = 0; step < m && !beam.empty(); ++step) {
            std::vector<RState> next_b; next_b.reserve(BEAM_W * 4);
            std::unordered_set<u64> seen_h; seen_h.reserve(BEAM_W * 8);
            for (auto& st : beam) {
                drain_dom(st);
                if ((int)st.rev_ord.size() == m) {
                    if (st.peak < best_complete_pk) {
                        best_complete_pk = st.peak;
                        out_ord.assign(st.rev_ord.rbegin(), st.rev_ord.rend());
                    }
                    continue;
                }
                if (st.ready.empty()) continue;
                // Score all ready moves by Δlive (exact!), pick top 4 distinct moves!
                struct CandM { int idx; int dlive; int need; int tie; };
                std::vector<CandM> cm; cm.reserve(st.ready.size());
                for (size_t i = 0; i < st.ready.size(); ++i) {
                    int v = st.ready[i];
                    int vin = (int)((st.live[v >> 6] >> (v & 63)) & 1ULL);
                    int a = par[v].a, b = par[v].b;
                    int ain = (int)((st.live[a >> 6] >> (a & 63)) & 1ULL);
                    int bin = (int)((st.live[b >> 6] >> (b & 63)) & 1ULL);
                    int add = (1 - ain) + (b != a ? (1 - bin) : 0);
                    int dl = add - vin;
                    int nl = st.live_cnt + dl;
                    int need = (ain && bin) ? (nl + 1) : std::max(nl, st.live_cnt - vin + 1);
                    // Tie-break: prefer parents that are starts or have low rdeg (will die soon!)
                    int tie = (a < ns ? -20 : (int)st.rdeg[a]) + (b < ns ? -20 : (int)st.rdeg[b]);
                    cm.push_back({(int)i, dl, need, tie});
                }
                std::sort(cm.begin(), cm.end(), [](const CandM& x, const CandM& y) {
                    if (x.dlive != y.dlive) return x.dlive < y.dlive;
                    if (x.need != y.need) return x.need < y.need;
                    return x.tie < y.tie;
                });
                int expand = std::min<int>((int)cm.size(), (cm[0].dlive < 0) ? 2 : 3);
                for (int k = 0; k < expand; ++k) {
                    RState ns2 = st;
                    apply_step(ns2, cm[k].idx);
                    drain_dom(ns2);
                    if ((int)ns2.rev_ord.size() == m) {
                        if (ns2.peak < best_complete_pk) {
                            best_complete_pk = ns2.peak;
                            out_ord.assign(ns2.rev_ord.rbegin(), ns2.rev_ord.rend());
                        }
                        continue;
                    }
                    if (ns2.peak >= best_complete_pk) continue;
                    u64 hk2 = ns2.hash ^ ((u64)ns2.rev_ord.size() * 0x9e3779b97f4a7c15ULL);
                    if (seen_h.insert(hk2).second) next_b.push_back(std::move(ns2));
                }
            }
            if (best_complete_pk <= P.regs) break;
            if ((int)next_b.size() > BEAM_W) {
                std::nth_element(next_b.begin(), next_b.begin() + BEAM_W, next_b.end(), [](const RState& x, const RState& y) {
                    if (x.peak != y.peak) return x.peak < y.peak;
                    if (x.live_cnt != y.live_cnt) return x.live_cnt < y.live_cnt;
                    return x.rev_ord.size() > y.rev_ord.size();
                });
                next_b.resize(BEAM_W);
            }
            beam.swap(next_b);
        }
        return best_complete_pk;
    };

    int best_pk = 9999; double best_E = 1e18;
    std::vector<int> best_ord;
    std::vector<DagSpec::Rec> best_par;

    // Tier 1: Order+Parent-Preserving (trials 0..5) + Min-Delta-Live (trials 6..15),
    // AND run REVERSE-BEAM on the best DAG parent choices!!
    for (int trial = 0; trial < 16; ++trial) {
        std::vector<bool> done(n, false);
        std::vector<int> ord; ord.reserve(n - ns);
        std::vector<DagSpec::Rec> par(n, {-1, -1, 0});
        for (int i = 0; i < ns; ++i) done[i] = true;

        std::vector<int> rem_uses(n, 0);
        std::vector<DagSpec::Rec> pref_rec(n, {-1, -1, 0});
        for (int v = ns; v < n; ++v) {
            if (ds.recs[v].empty()) continue;
            auto it_pv = ref.par_val.find(ds.val[v]);
            int best_ri = 0; double brs = -1e18;
            for (size_t ri = 0; ri < ds.recs[v].size(); ++ri) {
                const auto& rc = ds.recs[v][ri];
                double s = 0.0;
                if (trial < 6) {
                    bool exact_pv = false;
                    if (it_pv != ref.par_val.end()) {
                        auto [rop, ra, rb] = it_pv->second;
                        if (rc.op == rop && ds.val[rc.a] == ra && ds.val[rc.b] == rb) exact_pv = true;
                        else if ((rop == OP_ADD || rop == OP_MUL) && rc.op == rop && ds.val[rc.a] == rb && ds.val[rc.b] == ra) exact_pv = true;
                    }
                    bool ok_ord = (node_ref[rc.a] < node_ref[v] && node_ref[rc.b] < node_ref[v]);
                    s = (exact_pv ? 100000.0 : 0.0) + (ok_ord ? 10000.0 : -10000.0)
                        + 0.5 * (double)(node_ref[rc.a] + node_ref[rc.b]) + rng.u() * (trial == 0 ? 0.0 : 8.0);
                } else {
                    s = rng.u();
                }
                if (s > brs) { brs = s; best_ri = (int)ri; }
            }
            pref_rec[v] = ds.recs[v][best_ri];
            rem_uses[pref_rec[v].a]++;
            if (pref_rec[v].b != pref_rec[v].a) rem_uses[pref_rec[v].b]++;
        }

        std::vector<int> ready; ready.reserve(n);
        std::vector<DagSpec::Rec> ready_rc(n, {-1, -1, 0});
        std::vector<bool> in_ready(n, false);
        bool strict_pref = (trial < 4); // CRITICAL FIX: on Order+Parent-preserving trials, wait for exact parent recipe!
        auto refresh_ready = [&](bool allow_fallback) {
            for (int v = ns; v < n; ++v) {
                if (done[v]) continue;
                if (pref_rec[v].a >= 0 && done[pref_rec[v].a] && done[pref_rec[v].b]) {
                    ready_rc[v] = pref_rec[v];
                    if (!in_ready[v]) { ready.push_back(v); in_ready[v] = true; }
                    continue;
                }
                if (strict_pref && !allow_fallback && pref_rec[v].a >= 0) continue;
                if (in_ready[v]) continue;
                for (const auto& rc : ds.recs[v]) {
                    if (done[rc.a] && done[rc.b]) {
                        ready.push_back(v); ready_rc[v] = rc; in_ready[v] = true; break;
                    }
                }
            }
        };
        refresh_ready(false);
        if (ready.empty()) refresh_ready(true);

        while (!ready.empty()) {
            int pick_i = 0; double bsc = -1e18;
            for (size_t i = 0; i < ready.size(); ++i) {
                int v = ready[i];
                DagSpec::Rec best_r = ready_rc[v];
                if (trial >= 4) {
                    int best_kill = -999;
                    for (const auto& rc : ds.recs[v]) {
                        if (!done[rc.a] || !done[rc.b]) continue;
                        int ka = (rem_uses[rc.a] == 1) ? 1 : 0;
                        int kb = (rc.b != rc.a && rem_uses[rc.b] == 1) ? 1 : 0;
                        int k = (ka + kb) * 10 + (rc.a == pref_rec[v].a && rc.b == pref_rec[v].b ? 8 : 0);
                        if (k > best_kill) { best_kill = k; best_r = rc; }
                    }
                }
                ready_rc[v] = best_r;
                int ka = (rem_uses[best_r.a] == 1) ? 1 : 0;
                int kb = (best_r.b != best_r.a && rem_uses[best_r.b] == 1) ? 1 : 0;
                int kills = ka + kb;
                int leaf_bonus = (rem_uses[v] == 0) ? 1 : 0;
                double sc = 0.0;
                if (trial == 0) sc = -(double)node_ref[v];
                else if (trial < 6) sc = -(double)node_ref[v] + (kills + leaf_bonus) * (6.0 * trial) + rng.u() * (3.0 * trial);
                else sc = (kills + leaf_bonus) * 100.0 - rem_uses[best_r.a] * 3.0 - rem_uses[best_r.b] * 3.0 + rng.u() * 16.0;
                if (sc > bsc) { bsc = sc; pick_i = (int)i; }
            }
            int v = ready[pick_i];
            ready[pick_i] = ready.back(); ready.pop_back();
            done[v] = true; par[v] = ready_rc[v];
            ord.push_back(v);
            if (rem_uses[par[v].a] > 0) rem_uses[par[v].a]--;
            if (par[v].b != par[v].a && rem_uses[par[v].b] > 0) rem_uses[par[v].b]--;
            refresh_ready(false);
            if (ready.empty() && (int)ord.size() < n - ns) refresh_ready(true);
        }
        if ((int)ord.size() != n - ns) continue;
        auto ps = eval_ord_smooth(ord, par);
        if (ps.pk < best_pk || (ps.pk == best_pk && ps.energy < best_E)) {
            best_pk = ps.pk; best_E = ps.energy; best_ord = std::move(ord); best_par = par;
            if (best_pk <= P.regs) break;
        }
        // Run REVERSE-BEAM on trial 0 (Order+Parent-preserving DAG!), trial 1, and trial 6 (Min-Delta DAG!)
        if (best_pk > P.regs && (trial == 0 || trial == 1 || trial == 6 || trial == 10)) {
            std::vector<int> rb_ord;
            int rb_pk = run_reverse_beam(par, rb_ord);
            if (!rb_ord.empty() && (int)rb_ord.size() == n - ns) {
                auto rps = eval_ord_smooth(rb_ord, par);
                if (rps.pk < best_pk || (rps.pk == best_pk && rps.energy < best_E)) {
                    best_pk = rps.pk; best_E = rps.energy; best_ord = std::move(rb_ord); best_par = par;
                    if (best_pk <= P.regs) break;
                }
            }
        }
    }
    if (best_ord.empty()) return -1;

    // Tier 2: SMOOTH-GRADIENT Topological-Order + Parent-Recipe-Switching SA if best_pk > P.regs!
    if (best_pk > P.regs && sa_iters > 0) {
        std::vector<int> ord = best_ord;
        std::vector<DagSpec::Rec> par = best_par;
        int m = (int)ord.size();
        std::vector<int> pos_of(n, -1);
        for (int p = 0; p < m; ++p) pos_of[ord[p]] = p;
        double cur_E = best_E;

        for (int it = 0; it < sa_iters && best_pk > P.regs; ++it) {
            double T = 350.0 * std::pow(0.01, (double)it / sa_iters);
            if (rng(4) == 0) {
                int p = (int)rng(m); int v = ord[p];
                if (ds.recs[v].size() <= 1) continue;
                const auto& alt = ds.recs[v][rng(ds.recs[v].size())];
                if (pos_of[alt.a] >= p || pos_of[alt.b] >= p) continue;
                auto old = par[v]; par[v] = alt;
                auto ns2 = eval_ord_smooth(ord, par);
                if (ns2.energy <= cur_E || rng.u() < std::exp((cur_E - ns2.energy) / T)) {
                    cur_E = ns2.energy;
                    if (ns2.pk < best_pk || (ns2.pk == best_pk && ns2.energy < best_E)) {
                        best_pk = ns2.pk; best_E = ns2.energy; best_ord = ord; best_par = par;
                    }
                } else par[v] = old;
            } else {
                int p = (int)rng(m); int v = ord[p];
                int lo = std::max(pos_of[par[v].a], pos_of[par[v].b]) + 1;
                int hi = m - 1;
                for (int q = p + 1; q < m; ++q) {
                    int u = ord[q];
                    if (par[u].a == v || par[u].b == v) { hi = q - 1; break; }
                }
                if (lo >= hi) continue;
                int np = lo + (int)rng((u64)(hi - lo + 1));
                if (np == p) continue;
                if (np < p) { for (int k = p; k > np; --k) { ord[k] = ord[k - 1]; pos_of[ord[k]] = k; } }
                else        { for (int k = p; k < np; ++k) { ord[k] = ord[k + 1]; pos_of[ord[k]] = k; } }
                ord[np] = v; pos_of[v] = np;
                auto ns2 = eval_ord_smooth(ord, par);
                if (ns2.energy <= cur_E || rng.u() < std::exp((cur_E - ns2.energy) / T)) {
                    cur_E = ns2.energy;
                    if (ns2.pk < best_pk || (ns2.pk == best_pk && ns2.energy < best_E)) {
                        best_pk = ns2.pk; best_E = ns2.energy; best_ord = ord; best_par = par;
                    }
                } else {
                    if (np < p) { for (int k = np; k < p; ++k) { ord[k] = ord[k + 1]; pos_of[ord[k]] = k; } }
                    else        { for (int k = np; k > p; --k) { ord[k] = ord[k - 1]; pos_of[ord[k]] = k; } }
                    ord[p] = v; pos_of[v] = p;
                }
            }
        }
    }

    if (out_best_pk) *out_best_pk = best_pk;
    // Tier 3: Emit with Belady Farthest-Next-Use Rematerialization!
    int remat_cap = std::min(16, max_allowed_len - 1 - base_len);
    if (remat_cap < 0) return -1;
    std::vector<Inst> cand;
    int elen = emit_with_belady_remat(P, ds, best_ord, best_par, cand, remat_cap,
                                      init_reg_map ? &init_reg_vec : nullptr,
                                      pin_out_vals ? &pin_out_vec : nullptr,
                                      final_val_reg);
    if (elen > 0 && elen < max_allowed_len) {
        best_out = std::move(cand);
        return elen;
    }
    return -1;
}

// ============================================================================
// SLIDING-WINDOW EXACT-BOUNDARY TRIWALK (CRUSHES 48-REG-WALL PUZZLES N >= 120!)
// Extracts a contiguous [L, R) slice of width 40..75 ops, runs blazing-fast
// 50,000-steps/sec Molten TriSet + KBeam + Multi-Target Ruin strictly on the
// slice's live-in/live-out boundary, schedules in <= 48 regs, and splices back!
// ============================================================================
struct SolveLog {
    u64 steps = 0, adds = 0, rems = 0, rbs = 0, rb_ok = 0, cl_ok = 0;
    int raw_min = 999999, sched_wins = 0, unfit = 0, last_pk = 0;
};

static bool run_sliding_window_step(const Puzzle& P, const HubBank& hubs, std::vector<Inst>& prog,
                                    int L_pos, int R_pos, double win_sec, Rng& rng, SolveLog& log) {
    int N = (int)prog.size();
    if (L_pos < 0 || R_pos > N || R_pos - L_pos < 14) return false;
    int reg_cnt = P.regs;

    // 1. Simulate full program to capture exact register states before each pc
    std::vector<std::array<u64, 64>> R_bef(N + 1);
    std::vector<std::array<u8, 64>> D_bef(N + 1);
    std::vector<u64> val_out(N, 0);
    R_bef[0].fill(0); D_bef[0].fill(0);
    for (size_t i = 0; i < P.starts.size(); ++i) { R_bef[0][i] = P.starts[i]; D_bef[0][i] = 1; }
    for (int p = 0; p < N; ++p) {
        R_bef[p + 1] = R_bef[p]; D_bef[p + 1] = D_bef[p];
        u64 v = eval_op(prog[p].op, R_bef[p][prog[p].i], R_bef[p][prog[p].j], P.vl);
        if (!v) return false;
        val_out[p] = v;
        R_bef[p + 1][prog[p].k] = v; D_bef[p + 1][prog[p].k] = 1;
    }

    // 2. Exact registers needed at R_pos by suffix prog[R_pos..N-1]
    u8 ovw[64] = {}, need_R[64] = {};
    for (int p = R_pos; p < N; ++p) {
        if (!ovw[prog[p].i]) need_R[prog[p].i] = 1;
        if (!ovw[prog[p].j]) need_R[prog[p].j] = 1;
        ovw[prog[p].k] = 1;
    }
    std::unordered_set<u64> pin_out_vals;
    for (int r = 0; r < reg_cnt; ++r) if (need_R[r] && D_bef[R_pos][r]) pin_out_vals.insert(R_bef[R_pos][r]);

    // 3. Targets that MUST be produced inside [L_pos, R_pos)
    std::unordered_set<u64> cov_out(P.starts.begin(), P.starts.end());
    for (int p = 0; p < L_pos; ++p) cov_out.insert(val_out[p]);
    for (int p = R_pos; p < N; ++p) cov_out.insert(val_out[p]);
    std::unordered_set<u64> must_T;
    for (u64 t : P.targets) if (!cov_out.count(t)) must_T.insert(t);

    // 4. Exact registers live at L_pos that are used in [L_pos, R_pos) OR pinned out!
    u8 ovwL[64] = {}, used_in_win[64] = {};
    for (int p = L_pos; p < R_pos; ++p) {
        if (!ovwL[prog[p].i]) used_in_win[prog[p].i] = 1;
        if (!ovwL[prog[p].j]) used_in_win[prog[p].j] = 1;
        ovwL[prog[p].k] = 1;
    }
    std::unordered_map<u64, int> init_reg_map;
    std::vector<u64> S_win;
    for (int r = 0; r < reg_cnt; ++r) {
        if (!D_bef[L_pos][r]) continue;
        u64 v = R_bef[L_pos][r];
        if ((used_in_win[r] || pin_out_vals.count(v)) && !init_reg_map.count(v)) {
            init_reg_map[v] = r;
            S_win.push_back(v);
        }
    }

    // 5. Sub-puzzle targets = must_T U (pin_out_vals \ S_win)
    std::unordered_set<u64> tset_win = must_T;
    for (u64 v : pin_out_vals) if (!init_reg_map.count(v)) tset_win.insert(v);
    std::vector<u64> T_win(tset_win.begin(), tset_win.end());
    std::sort(T_win.begin(), T_win.end());

    // Build sub-puzzle Pwin & initial value set & RefInfo!
    Puzzle Pwin; Pwin.id = P.id; Pwin.starts = S_win; Pwin.targets = T_win; Pwin.vl = P.vl; Pwin.regs = P.regs;
    RefInfo wref;
    for (size_t i = 0; i < S_win.size(); ++i) wref.pos[S_win[i]] = -(int)S_win.size() + (int)i;
    std::vector<u64> init_win = S_win;
    for (int p = L_pos; p < R_pos; ++p) {
        u64 a = R_bef[p][prog[p].i], b = R_bef[p][prog[p].j], v = val_out[p];
        init_win.push_back(v);
        if (!wref.pos.count(v)) { wref.pos[v] = (p - L_pos) + 1; wref.par_val[v] = {prog[p].op, a, b}; }
    }
    std::sort(init_win.begin(), init_win.end());
    init_win.erase(std::unique(init_win.begin(), init_win.end()), init_win.end());

    int old_wlen = R_pos - L_pos;
    // Run blazing-fast 4-replica Molten PT TriSet strictly on this tiny 50-op window!
    static constexpr int WREP = 4;
    double ws_grid[WREP] = {0.10, 0.45, 1.40, 3.80};
    std::vector<std::unique_ptr<TriSet>> wreps;
    for (int r = 0; r < WREP; ++r) {
        wreps.push_back(std::make_unique<TriSet>(Pwin, hubs, rng.next()));
        if (!wreps[r]->load_set(init_win)) return false;
        wreps[r]->prune_all();
    }
    KBeam kb;
    int best_wraw = wreps[0]->cost();
    std::vector<u64> best_wset = wreps[0]->cur_set();

    double t_end = now_sec() + win_sec;
    int ep = 0;
    while (now_sec() < t_end) {
        ++ep;
        double frac = std::min(1.0, 1.0 - (t_end - now_sec()) / std::max(0.05, win_sec));
        double cool = std::pow(0.20, frac);
        for (int r = 0; r < WREP && now_sec() < t_end; ++r) {
            TriSet& eng = *wreps[r];
            double se = ws_grid[r] * cool;
            bool cold = (r == 0);
            int cap = best_wraw + (cold ? 3 : r * 4 + 2);
            for (int st = 0; st < 160; ++st) {
                ++log.steps;
                eng.ensureR();
                int nM = eng.nM;
                if (eng.cost() >= cap && nM > 0) { eng.del_node(eng.pickM()); ++eng.st_rem; }
                else {
                    double tot = se + (double)nM;
                    if (nM == 0 || rng.u() * tot < se) { if (eng.cost() < cap) eng.add_one(se); }
                    else { eng.del_node(eng.pickM()); ++eng.st_rem; }
                }
                if (eng.cost() < best_wraw) { best_wraw = eng.cost(); best_wset = eng.cur_set(); }
            }
            int allow = cold ? 0 : (rng.u() < 0.35 ? 1 : 0);
            double mv = rng.u();
            if (mv < 0.65) eng.rebuild_cone(allow, kb, true);
            else if (mv < 0.85) eng.multi_target_ruin(allow, kb);
            else eng.destroy_cluster(allow, kb);
            if (cold) eng.prune_all();
            if (eng.cost() < best_wraw) { best_wraw = eng.cost(); best_wset = eng.cur_set(); }
        }
        for (int r = (ep & 1); r + 1 < WREP; r += 2) {
            double s0 = ws_grid[r] * cool, s1 = ws_grid[r + 1] * cool;
            int c0 = wreps[r]->cost(), c1 = wreps[r + 1]->cost();
            double la = (double)(c1 - c0) * std::log(s0 / s1);
            if (la >= 0.0 || std::log(rng.u() + 1e-18) < la) std::swap(wreps[r], wreps[r + 1]);
        }
    }
    for (int r = 0; r < WREP; ++r) {
        wreps[r]->prune_all();
        if (wreps[r]->cost() < best_wraw) { best_wraw = wreps[r]->cost(); best_wset = wreps[r]->cur_set(); }
        log.adds += wreps[r]->st_add; log.rems += wreps[r]->st_rem;
        log.rbs  += wreps[r]->st_rb;  log.rb_ok += wreps[r]->st_rb_ok; log.cl_ok += wreps[r]->st_cl_ok;
    }

    if (best_wraw >= old_wlen) return false;

    // 6. Schedule the compressed slice strictly with init_reg_map & pin_out_vals!
    std::vector<Inst> sub_prog;
    std::unordered_map<u64, int> exit_val_reg;
    int pk = 0;
    int slen = schedule_valueset(Pwin, best_wset, old_wlen, wref, sub_prog, rng, 10000, &pk,
                                 &init_reg_map, &pin_out_vals, &exit_val_reg);
    if (pk > 0) log.last_pk = pk;
    if (slen <= 0 || slen >= old_wlen) { ++log.unfit; return false; }

    // 7. Re-allocate suffix prog[R_pos..N-1] cleanly from `exit_val_reg` (ZERO register collisions!)
    // Compute exact value-last-use in suffix [R_pos..N-1] (in terms of original reg-slot values!)
    // Actually: track original register slot `orig_r` -> current physical register `phys_of_orig[orig_r]`!
    // Even simpler: compute value-based liveness of suffix using original step identities!
    int n_suf = N - R_pos;
    std::vector<int> suf_a(n_suf), suf_b(n_suf); // node id of operands: negative = initial slot at R_pos, >=0 = suffix step!
    std::vector<int> cur_id(64, -1);
    for (int r = 0; r < reg_cnt; ++r) if (need_R[r]) cur_id[r] = -(r + 1);
    std::unordered_map<int, int> last_use_id;
    for (int k = 0; k < n_suf; ++k) {
        int p = R_pos + k;
        suf_a[k] = cur_id[prog[p].i];
        suf_b[k] = cur_id[prog[p].j];
        last_use_id[suf_a[k]] = k;
        last_use_id[suf_b[k]] = k;
        cur_id[prog[p].k] = k;
    }
    // Map each negative id `-(r+1)` to its physical register in `exit_val_reg`!
    std::unordered_map<int, int> id_to_reg;
    int holder_s[64]; std::fill(holder_s, holder_s + 64, -999999);
    // Note: multiple orig_r might share the same value! Refcount each physical reg by how many live ids point to it!
    int reg_refc[64] = {};
    for (int r = 0; r < reg_cnt; ++r) {
        if (!need_R[r]) continue;
        u64 v = R_bef[R_pos][r];
        auto it = exit_val_reg.find(v);
        if (it == exit_val_reg.end()) return false;
        int pr = it->second;
        id_to_reg[-(r + 1)] = pr;
        reg_refc[pr]++;
    }

    std::vector<Inst> full_prog;
    full_prog.reserve(L_pos + slen + n_suf);
    for (int p = 0; p < L_pos; ++p) full_prog.push_back(prog[p]);
    for (const auto& ins : sub_prog) full_prog.push_back(ins);

    for (int k = 0; k < n_suf; ++k) {
        int ia = suf_a[k], ib = suf_b[k];
        auto ita = id_to_reg.find(ia), itb = id_to_reg.find(ib);
        if (ita == id_to_reg.end() || itb == id_to_reg.end()) return false;
        int ra = ita->second, rb = itb->second;
        bool da = (last_use_id[ia] == k);
        bool db = (ib != ia && last_use_id[ib] == k);
        if (da) reg_refc[ra]--;
        if (db) reg_refc[rb]--;
        int dest = -1;
        if (da && reg_refc[ra] == 0) dest = ra;
        else if (db && reg_refc[rb] == 0) dest = rb;
        else {
            for (int r = 0; r < reg_cnt; ++r) if (reg_refc[r] == 0) { dest = r; break; }
        }
        if (dest < 0) return false;
        full_prog.push_back({prog[R_pos + k].op, (u8)ra, (u8)rb, (u8)dest});
        if (last_use_id.count(k)) {
            id_to_reg[k] = dest;
            reg_refc[dest]++;
        }
    }
    if ((int)full_prog.size() < N && verify_prog(P, full_prog)) {
        prog = std::move(full_prog);
        ++log.sched_wins;
        return true;
    }
    return false;
}

// ============================================================================
// MAIN PER-PUZZLE MOLTEN GRAND-CANONICAL TRIWALK + PARALLEL TEMPERING SOLVER!
// ============================================================================
// Compute exact minimum live-register peak of an existing program `prog`
static int compute_prog_peak(const Puzzle& P, const std::vector<Inst>& prog) {
    u64 R[64] = {};
    for (size_t i = 0; i < P.starts.size(); ++i) R[i] = P.starts[i];
    int m = (int)prog.size();
    std::vector<std::tuple<u64, u64, u64>> ops(m);
    std::unordered_map<u64, int> last_u; last_u.reserve(m * 2 + 16);
    for (int p = 0; p < m; ++p) {
        u64 a = R[prog[p].i], b = R[prog[p].j];
        u64 c = eval_op(prog[p].op, a, b, P.vl);
        R[prog[p].k] = c;
        ops[p] = {a, b, c};
        last_u[a] = p; last_u[b] = p;
    }
    std::unordered_set<u64> live(P.starts.begin(), P.starts.end());
    int pk = (int)live.size();
    for (int p = 0; p < m; ++p) {
        auto [a, b, c] = ops[p];
        bool da = (last_u[a] == p), db = (b != a && last_u[b] == p);
        int need = (da || db) ? (int)live.size() : ((int)live.size() + 1);
        if (need > pk) pk = need;
        if (da) live.erase(a);
        if (db) live.erase(b);
        if (last_u.count(c) && last_u[c] > p) live.insert(c);
        if ((int)live.size() > pk) pk = (int)live.size();
    }
    return pk;
}

// FRESH NON-POW2 CLEAN-SHEET LINEAGE CONSTRUCTOR (zero v8 fossils! Shatters basin lock-in!)
static std::vector<u64> construct_fresh_nonpow2(const Puzzle& P, const HubBank& hubs, int variant, Rng& rng) {
    KBeam kb;
    kb.rebuild(P.starts, P.vl);
    u64 maxT = 1; for (u64 t : P.targets) maxT = std::max(maxT, t);
    int maxB = 64 - __builtin_clzll(maxT);

    // 1) Native S-derived non-pow2 multi-scale anchors (6..10 ops, avoiding forced 1/2/4/8 fossils!)
    int n_anc = (maxB >= 45) ? 9 : ((maxB >= 28) ? 7 : 4);
    for (int st = 0; st < n_anc; ++st) {
        kb.sync_s1();
        if (kb.s1vec.empty()) break;
        int wantB = std::min(maxB / 2 + 2, 5 + (st * std::max(4, maxB / 2 - 4)) / std::max(1, n_anc));
        u64 bestW = 0; double bestSc = -1e9;
        int ns = std::min<int>((int)kb.s1vec.size(), 96);
        for (int q = 0; q < ns; ++q) {
            u64 w = kb.s1vec[rng(kb.s1vec.size())];
            int wb = 64 - __builtin_clzll(w);
            double sc = -std::abs(wb - wantB) * 2.0 + 0.6 * rng.u();
            if (hubs.hub_map.has(w)) sc += 10.0;
            if ((w & (w - 1)) == 0 && w >= 8) sc -= 2.5; // penalize pow2 fossils!
            if (sc > bestSc) { bestSc = sc; bestW = w; }
        }
        if (bestW) kb.add_val(bestW, P.vl);
    }

    // 2) Pre-seed top 2..4 primitive bilinear / PM / LCM hubs (if any!)
    int nhub = std::min<int>((int)hubs.top_hubs.size(), (variant & 1) ? 4 : 2);
    for (int hi = 0; hi < nhub; ++hi) {
        u64 H = hubs.top_hubs[hi];
        if (kb.hasV(H)) continue;
        std::vector<u64> pl;
        if (kb.backward_beam(H, P.vl, 7, pl, rng, 16) <= 7) {
            for (u64 v : pl) kb.add_val(v, P.vl);
        }
    }

    // 3) Synthesize all targets cheapest-first with KBeam (keeps all intermediates for maximum sharing!)
    std::vector<u64> open;
    for (u64 t : P.targets) if (!kb.hasV(t)) open.push_back(t);
    std::sort(open.begin(), open.end());

    auto fallback_bin = [&](u64 X) {
        if (kb.hasV(X)) return;
        if (!kb.hasV(1)) kb.add_val(1, P.vl);
        int bits = 63 - __builtin_clzll(X);
        u64 cur = 1;
        for (int b = bits - 1; b >= 0; --b) {
            u64 nxt = cur * 2;
            if (nxt <= P.vl && !kb.hasV(nxt)) kb.add_val(nxt, P.vl);
            cur = nxt;
            if ((X >> b) & 1) { if (cur + 1 <= P.vl && !kb.hasV(cur + 1)) kb.add_val(cur + 1, P.vl); ++cur; }
        }
    };

    while (!open.empty()) {
        bool prog = true;
        while (prog && !open.empty()) {
            prog = false;
            for (size_t i = 0; i < open.size(); ++i) {
                if (kb.hasS1(open[i])) { kb.add_val(open[i], P.vl); open.erase(open.begin() + i); --i; prog = true; }
            }
        }
        if (open.empty()) break;

        // Fast check across ALL open targets (catches 2..5-op direct/PM/bilinear/s1*s2+-s3 hits!)
        int bi = -1, bc = 999; std::vector<u64> bpl, pl;
        for (size_t i = 0; i < open.size(); ++i) {
            int c = kb.fast_synth(open[i], P.vl, std::min(5, bc - 1), pl, rng, false);
            if (c < bc) { bc = c; bi = (int)i; bpl = pl; if (bc <= 2) break; }
        }
        if (bi >= 0 && bc <= 5) {
            for (u64 v : bpl) kb.add_val(v, P.vl);
            open.erase(open.begin() + bi);
            continue;
        }
        // Sample 4 diverse open targets (smallest + mid + 2 random) for backward_beam
        std::vector<int> cands = {0};
        if (open.size() > 2) cands.push_back((int)open.size() / 2);
        for (int k = 0; k < 3 && cands.size() < open.size(); ++k) {
            int idx = (int)rng(open.size());
            if (std::find(cands.begin(), cands.end(), idx) == cands.end()) cands.push_back(idx);
        }
        double bsc = 1e18; bi = -1; bpl.clear();
        for (int idx : cands) {
            int c = kb.backward_beam(open[idx], P.vl, 11, pl, rng, 18);
            if (c <= 11) {
                double sc = (double)c - 0.04 * std::log2((double)open[idx] + 1.0);
                if (sc < bsc) { bsc = sc; bi = idx; bpl = pl; }
            }
        }
        if (bi >= 0) {
            for (u64 v : bpl) kb.add_val(v, P.vl);
            if (!kb.hasV(open[bi])) fallback_bin(open[bi]);
            open.erase(open.begin() + bi);
        } else {
            fallback_bin(open[0]);
            open.erase(open.begin());
        }
    }
    return kb.V;
}

static std::vector<Inst> solve_puzzle_gm(const Puzzle& P, const std::vector<Inst>& seed_prog,
                                         double sec, u64 seed_rng, SolveLog& log) {
    double t0 = now_sec();
    double t_end = t0 + sec;
    Rng rng(seed_rng ^ mix64(P.vl));

    std::vector<Inst> best_prog = seed_prog;
    int best_len = (int)seed_prog.size();
    int seed_pk = compute_prog_peak(P, seed_prog);
    log.last_pk = seed_pk;

    // Extract initial value set + EXACT ORDER+PARENT-PRESERVING RefInfo from seed_prog!
    RefInfo ref;
    auto extract_ref = [&](const std::vector<Inst>& pr, RefInfo& ri) -> std::vector<u64> {
        ri.pos.clear(); ri.par_val.clear();
        u64 R[64] = {};
        for (size_t i = 0; i < P.starts.size(); ++i) { R[i] = P.starts[i]; ri.pos[R[i]] = -(int)P.starts.size() + (int)i; }
        std::vector<u64> S = P.starts;
        for (int pc = 0; pc < (int)pr.size(); ++pc) {
            const auto& ins = pr[pc];
            u64 a = R[ins.i], b = R[ins.j];
            u64 v = eval_op(ins.op, a, b, P.vl);
            R[ins.k] = v; S.push_back(v);
            if (!ri.pos.count(v)) {
                ri.pos[v] = pc + 1;
                ri.par_val[v] = {ins.op, a, b};
            }
        }
        std::sort(S.begin(), S.end());
        S.erase(std::unique(S.begin(), S.end()), S.end());
        return S;
    };

    HubBank hubs; hubs.build(P, seed_rng);

    // WALLBREAKER MODE (48-REG-WALL PUZZLES: seed_pk >= 45 && best_len >= 130):
    // Runs FULL 6-Replica Global TriSet PT with soft timeline locality (win_half=95, ZERO boundary pinning!)
    // + High-Effort Order+Parent-Preserving Schedule + 25k Smooth-Gradient SA + Protected Belady Remat Rescue!
    bool wall_mode = (seed_pk >= 45 && best_len >= 130);
    std::vector<u64> init_set = extract_ref(seed_prog, ref);

    static constexpr int NREP = 6;
    double s_grid_lo[NREP]   = {0.10, 0.25, 0.60, 1.40, 3.20, 7.20};
    double s_grid_wall[NREP] = {0.06, 0.16, 0.38, 0.85, 1.80, 3.60};
    double s_grid[NREP];
    for (int r = 0; r < NREP; ++r) s_grid[r] = wall_mode ? s_grid_wall[r] : s_grid_lo[r];

    std::vector<std::unique_ptr<TriSet>> reps;
    for (int r = 0; r < NREP; ++r) {
        reps.push_back(std::make_unique<TriSet>(P, hubs, seed_rng + (u64)r * 1000003ULL + 7));
        reps[r]->ref_tpos = &ref.pos;
        reps[r]->time_local = wall_mode;
        reps[r]->win_half = wall_mode ? 95 : 10000;
        reps[r]->load_set(init_set);
        reps[r]->prune_all();
    }
    KBeam kb;

    std::vector<u64> best_raw_set = reps[0]->cur_set();
    log.raw_min = reps[0]->cost();
    int last_scheduled_raw = best_len;
    double last_sched_try = t0;

    auto try_sched_set = [&](const std::vector<u64>& S, int sa_it) {
        std::vector<Inst> cand; int pk = 0;
        int elen = schedule_valueset(P, S, best_len, ref, cand, rng, sa_it, &pk);
        if (pk > 0) log.last_pk = pk;
        if (elen > 0 && elen < best_len) {
            best_prog = std::move(cand);
            best_len = elen;
            extract_ref(best_prog, ref);
            ++log.sched_wins;
        } else if ((int)S.size() - (int)P.starts.size() < best_len) {
            ++log.unfit;
        }
    };

    auto check_replica_record = [&](TriSet& eng) {
        if (eng.cost() < log.raw_min) {
            log.raw_min = eng.cost();
            best_raw_set = eng.cur_set();
        }
        if (eng.cost() < best_len) {
            if (eng.cost() < last_scheduled_raw || now_sec() - last_sched_try >= 2.0) {
                last_scheduled_raw = std::min(last_scheduled_raw, eng.cost());
                last_sched_try = now_sec();
                try_sched_set(eng.cur_set(), wall_mode ? 22000 : 5000);
            }
        }
    };

    // Exact-Division LCM Product Hub Injection if missing >=3-target LCM hubs exist!
    if (!hubs.lcm_hubs.empty()) {
        for (u64 H : hubs.lcm_hubs) {
            if (reps[0]->look(H) >= 0) continue;
            std::vector<u64> hitT;
            for (u64 t : P.targets) if (t > 1 && H > t && H % t == 0) hitT.push_back(t);
            if (hitT.size() < 2) continue;
            kb.rebuild(init_set, P.vl);
            std::vector<u64> pH;
            if (kb.backward_beam(H, P.vl, 8, pH, rng, 18) <= 8) {
                std::vector<u64> ns = init_set;
                for (u64 v : pH) { kb.add_val(v, P.vl); ns.push_back(v); }
                for (u64 t : hitT) {
                    u64 q = H / t;
                    if (q >= 2 && !kb.hasV(q)) {
                        std::vector<u64> pq;
                        if (kb.fast_synth(q, P.vl, 3, pq, rng, false) <= 3) {
                            for (u64 v : pq) { kb.add_val(v, P.vl); ns.push_back(v); }
                        }
                    }
                }
                if (reps[2]->load_set(ns)) { reps[2]->prune_all(); check_replica_record(*reps[2]); }
                break;
            }
        }
    }

    // PHASE 0 (35% of budget on zero-wall puzzles with len >= 40; SKIP on wall_mode to preserve low-peak timeline!):
    double t_mruin_end = wall_mode ? t0 : (t0 + sec * 0.35);
    if (!wall_mode && best_len >= 40 && sec >= 6.0) {
        TriSet& mr = *reps[0];
        int mr_it = 0;
        while (now_sec() < t_mruin_end) {
            int delta = 0;
            if (mr.massive_ruin_crossover(mr_it % 4, kb, &delta)) {
                // Quick local polish after a massive-ruin breakthrough!
                for (int k = 0; k < 6 && now_sec() < t_mruin_end; ++k) { mr.rebuild_cone(0, kb, true); mr.prune_all(); }
                check_replica_record(mr);
                // Sync improved basin to cold replicas!
                auto cs = mr.cur_set();
                reps[1]->load_set(cs); reps[1]->prune_all();
            }
            ++mr_it;
        }
        // Also give 1 isolated fresh non-pow2 lineage its OWN dedicated 2s cold polish + union-prune with best!
        if (best_len <= 185 && now_sec() < t0 + sec * 0.50) {
            auto f1 = construct_fresh_nonpow2(P, hubs, (int)(seed_rng & 3), rng);
            if (!f1.empty() && (int)f1.size() < MAX_V - 16) {
                TriSet& fr = *reps[5];
                if (fr.load_set(f1)) {
                    fr.prune_all();
                    double tf_end = now_sec() + std::min(2.5, sec * 0.14);
                    while (now_sec() < tf_end) {
                        for (int st = 0; st < 150; ++st) {
                            ++log.steps; fr.ensureR(); int nM = fr.nM;
                            if (nM > 0 && rng.u() * (0.35 + nM) >= 0.35) { fr.del_node(fr.pickM()); ++fr.st_rem; }
                            else fr.add_one(0.35);
                        }
                        fr.rebuild_cone(0, kb, true); fr.prune_all();
                    }
                    check_replica_record(fr);
                    // Union-prune isolated polished fresh lineage with best_raw_set!
                    auto uni = best_raw_set;
                    auto fs = fr.cur_set();
                    uni.insert(uni.end(), fs.begin(), fs.end());
                    std::sort(uni.begin(), uni.end()); uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
                    if ((int)uni.size() < MAX_V - 10) {
                        for (int pr = 0; pr < 4; ++pr) {
                            if (reps[2]->load_set(uni)) { reps[2]->prune_all(); check_replica_record(*reps[2]); }
                        }
                    }
                }
            }
        }
        // Sync all replicas to start PT from best found!
        for (int r = 0; r < NREP; ++r) {
            if (r == 0 || r == 1 || reps[r]->cost() > log.raw_min + 25) { reps[r]->load_set(best_raw_set); reps[r]->prune_all(); }
        }
    }

    double t_pt_end = t0 + sec * 0.88;
    int epoch = 0;
    while (now_sec() < t_pt_end) {
        ++epoch;
        double frac = std::min(1.0, (now_sec() - t_mruin_end) / std::max(0.1, t_pt_end - t_mruin_end));
        double cool = (frac < 0.78) ? std::pow(0.55, frac / 0.78) : (0.55 * std::pow(0.12, (frac - 0.78) / 0.22));

        for (int r = 0; r < NREP && now_sec() < t_pt_end; ++r) {
            TriSet& eng = *reps[r];
            double s_eff = s_grid[r] * cool;
            bool is_cold = (r == 0);
            int max_cost_cap = log.raw_min + (is_cold ? 3 : (r * 5 + 2));

            int burst = (eng.nal <= 100) ? 220 : ((eng.nal <= 160) ? 140 : 90);
            for (int st = 0; st < burst; ++st) {
                ++log.steps;
                eng.ensureR();
                int nM = eng.nM;
                if (eng.cost() >= max_cost_cap && nM > 0) {
                    eng.del_node(eng.pickM()); ++eng.st_rem;
                } else {
                    double tot = s_eff + (double)nM;
                    if (nM == 0 || rng.u() * tot < s_eff) {
                        if (eng.cost() < max_cost_cap) eng.add_one(s_eff);
                    } else {
                        eng.del_node(eng.pickM()); ++eng.st_rem;
                    }
                }
                if (eng.cost() < log.raw_min) check_replica_record(eng);
            }

            if (((epoch + r) & 1) == 0 || is_cold) {
                int allow = is_cold ? 0 : (rng.u() < std::min(0.50, 0.12 * r) ? 1 : 0);
                double mv = rng.u();
                if (!is_cold && mv < 0.14) {
                    eng.hub_inject();
                } else if (mv < 0.66) {
                    eng.rebuild_cone(allow, kb, (epoch % 2 == 0) || eng.nal >= 110);
                } else if (mv < 0.86) {
                    eng.multi_target_ruin(allow, kb);
                } else {
                    eng.destroy_cluster(allow, kb);
                }
                if (is_cold) eng.prune_all();
                if (eng.cost() < best_len) check_replica_record(eng);
            }
        }

        for (int r = (epoch & 1); r + 1 < NREP; r += 2) {
            double s0 = s_grid[r] * cool, s1 = s_grid[r + 1] * cool;
            int c0 = reps[r]->cost(), c1 = reps[r + 1]->cost();
            double log_acc = (double)(c1 - c0) * std::log(s0 / s1);
            if (log_acc >= 0.0 || std::log(rng.u() + 1e-18) < log_acc) {
                std::swap(reps[r], reps[r + 1]);
            }
        }
    }

    // Phase 2: Deep Quench ALL replicas + Polish + High-Effort 48-Reg Scheduling & Repair!
    std::vector<std::vector<u64>> finals;
    finals.push_back(best_raw_set);
    for (int r = 0; r < NREP; ++r) {
        TriSet& eng = *reps[r];
        eng.prune_all();
        for (int k = 0; k < 20 && now_sec() < t_end - 0.3; ++k) {
            eng.rebuild_cone(0, kb, eng.nal >= 120);
            eng.prune_all();
        }
        if (eng.cost() < log.raw_min) {
            log.raw_min = eng.cost();
            best_raw_set = eng.cur_set();
        }
        finals.push_back(eng.cur_set());
    }
    std::sort(finals.begin(), finals.end(), [](const auto& a, const auto& b){ return a.size() < b.size(); });
    for (const auto& S : finals) {
        if (now_sec() >= t_end) break;
        if ((int)S.size() - (int)P.starts.size() < best_len) {
            try_sched_set(S, 20000);
        }
    }

    for (int r = 0; r < NREP; ++r) {
        log.adds += reps[r]->st_add; log.rems += reps[r]->st_rem;
        log.rbs  += reps[r]->st_rb;  log.rb_ok += reps[r]->st_rb_ok;
        log.cl_ok += reps[r]->st_cl_ok;
    }
    return best_prog;
}

// ============================================================================
// CSV I/O & MULTI-THREADED DRIVER (<= 3 THREADS)
// ============================================================================
static std::vector<std::string> parse_csv(const std::string& line) {
    std::vector<std::string> cols; std::string cur; bool q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (q) { if (c == '"') { if (i + 1 < line.size() && line[i + 1] == '"') { cur.push_back('"'); ++i; } else q = false; } else cur.push_back(c); }
        else { if (c == '"') q = true; else if (c == ',') { cols.push_back(cur); cur.clear(); } else if (c != '\r' && c != '\n') cur.push_back(c); }
    }
    cols.push_back(cur); return cols;
}
static std::vector<u64> parse_arr(const std::string& s) {
    std::vector<u64> v; u64 c = 0; bool in = false;
    for (char ch : s) { if (ch >= '0' && ch <= '9') { c = c * 10 + (u64)(ch - '0'); in = true; } else if (in) { v.push_back(c); c = 0; in = false; } }
    if (in) v.push_back(c); return v;
}
static std::vector<Inst> parse_prog(const std::string& s) {
    std::vector<Inst> p; size_t i = 0, n = s.size();
    while (i < n) {
        if (s[i] == '+' || s[i] == '-' || s[i] == '*' || s[i] == '/') {
            u8 op = s[i] == '+' ? 0 : (s[i] == '-' ? 1 : (s[i] == '*' ? 2 : 3)); ++i;
            int nums[3] = {0, 0, 0}, k = 0;
            while (i < n && k < 3) {
                while (i < n && !(s[i] >= '0' && s[i] <= '9')) ++i;
                int v = 0; while (i < n && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; }
                nums[k++] = v;
            }
            if (k == 3) p.push_back({op, (u8)nums[0], (u8)nums[1], (u8)nums[2]});
        } else ++i;
    }
    return p;
}
static std::string format_prog(const std::vector<Inst>& prog) {
    std::string s; s.reserve(prog.size() * 14 + 4);
    s.push_back('[');
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) s.push_back(',');
        s.append("[\""); s.push_back(OP_CHAR[prog[i].op]); s.append("\",");
        s.append(std::to_string(prog[i].i)); s.push_back(',');
        s.append(std::to_string(prog[i].j)); s.push_back(',');
        s.append(std::to_string(prog[i].k)); s.push_back(']');
    }
    s.push_back(']'); return s;
}
static void save_csv_atomic(const std::string& path, const std::vector<std::string>& order,
                            const std::unordered_map<std::string, std::vector<Inst>>& progs) {
    std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary);
        out << "id,program\n";
        for (const auto& id : order) {
            auto it = progs.find(id); if (it == progs.end()) continue;
            std::string js = format_prog(it->second);
            out << id << ",\"";
            for (char c : js) { if (c == '"') out << "\"\""; else out << c; }
            out << "\"\n";
        }
    }
    std::remove(path.c_str());
    std::rename(tmp.c_str(), path.c_str());
}

int main(int argc, char** argv) {
    std::string puz_path = "D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv";
    std::string seed_path = "D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_neon_cleanroom_grandmaster/seed_merged_138639.csv";
    std::string out_path = "";
    std::string plan_path = "";
    std::string ids_arg = "";
    int threads = 3;
    double sec_default = 20.0;
    u64 rng_seed = 2026122599ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puz_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--plan" && i + 1 < argc) plan_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::clamp(std::atoi(argv[++i]), 1, 3);
        else if (a == "--sec" && i + 1 < argc) sec_default = std::atof(argv[++i]);
        else if (a == "--rng-seed" && i + 1 < argc) rng_seed = std::stoull(argv[++i]);
    }

    std::vector<std::string> all_order;
    std::unordered_map<std::string, Puzzle> puzs;
    {
        std::ifstream f(puz_path); std::string line; std::getline(f, line);
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            auto c = parse_csv(line);
            if (c.size() >= 5) {
                Puzzle p; p.id = c[0]; p.starts = parse_arr(c[1]); p.targets = parse_arr(c[2]);
                std::sort(p.targets.begin(), p.targets.end());
                p.vl = std::stoull(c[3]); p.regs = std::stoi(c[4]);
                all_order.push_back(p.id); puzs[p.id] = std::move(p);
            }
        }
    }
    std::unordered_map<std::string, std::vector<Inst>> best_progs;
    {
        std::ifstream f(seed_path); std::string line; std::getline(f, line);
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            auto c = parse_csv(line);
            if (c.size() >= 2) best_progs[c[0]] = parse_prog(c[1]);
        }
    }

    std::vector<std::pair<std::string, double>> jobs;
    if (!plan_path.empty()) {
        std::ifstream f(plan_path); std::string id; double sc;
        while (f >> id >> sc) if (puzs.count(id)) jobs.push_back({id, sc});
    } else if (!ids_arg.empty()) {
        std::stringstream ss(ids_arg); std::string item;
        while (std::getline(ss, item, ',')) if (puzs.count(item)) jobs.push_back({item, sec_default});
    } else {
        for (const auto& id : all_order) jobs.push_back({id, sec_default});
    }

    i64 init_total = 0;
    for (const auto& id : all_order) init_total += (i64)best_progs[id].size();
    std::cout << "[GM-TRIWALK] Loaded " << all_order.size() << " puzzles, init_total=" << init_total
              << ", jobs=" << jobs.size() << ", threads=" << threads << "\n" << std::flush;

    std::atomic<size_t> next_job{0};
    std::atomic<i64> total_saved{0};
    std::atomic<int> done_cnt{0}, imp_cnt{0};
    std::mutex mtx;

    auto worker = [&](int tid) {
        while (true) {
            size_t ji = next_job.fetch_add(1);
            if (ji >= jobs.size()) break;
            std::string pid = jobs[ji].first; double sc = jobs[ji].second;
            const Puzzle& P = puzs[pid];
            std::vector<Inst> s1;
            { std::lock_guard<std::mutex> lk(mtx); s1 = best_progs[pid]; }
            int old_len = (int)s1.size();
            SolveLog lg;
            auto res = solve_puzzle_gm(P, s1, sc, rng_seed ^ mix64(P.vl ^ (u64)ji * 1000003ULL), lg);
            int dc = done_cnt.fetch_add(1) + 1;

            std::lock_guard<std::mutex> lk(mtx);
            int saved = 0;
            if ((int)res.size() < old_len && verify_prog(P, res)) {
                saved = old_len - (int)res.size();
                best_progs[pid] = std::move(res);
                total_saved.fetch_add(saved);
                imp_cnt.fetch_add(1);
            }
            if (saved > 0 || dc % 20 == 0 || dc == (int)jobs.size() || jobs.size() <= 30) {
                std::cout << "[" << dc << "/" << jobs.size() << " T" << tid << " " << pid << "] "
                          << old_len << " -> " << best_progs[pid].size()
                          << " (saved=" << saved << ", rawMin=" << lg.raw_min
                          << ", tot=" << total_saved.load() << ", score=" << (init_total - total_saved.load())
                          << ", st=" << lg.steps << " [+" << lg.adds << "/-" << lg.rems
                          << " rb=" << lg.rb_ok << "/" << lg.rbs << " cl=" << lg.cl_ok
                          << " unf=" << lg.unfit << " pk=" << lg.last_pk << "])\n" << std::flush;
            }
            if (!out_path.empty() && (dc % 20 == 0 || dc == (int)jobs.size())) {
                save_csv_atomic(out_path, all_order, best_progs);
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    if (!out_path.empty()) save_csv_atomic(out_path, all_order, best_progs);
    i64 final_total = 0;
    for (const auto& id : all_order) final_total += (i64)best_progs[id].size();
    std::cout << "[GM-TRIWALK DONE] " << init_total << " -> " << final_total
              << " (TOTAL SAVED = " << (init_total - final_total)
              << ", improved_puzzles=" << imp_cnt.load() << ")\n" << std::flush;
    return 0;
}
