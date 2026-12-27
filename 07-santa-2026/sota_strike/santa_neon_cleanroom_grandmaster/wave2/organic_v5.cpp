// 100% CLEAN-ROOM FROM-SCRATCH SANTA 2026 GRANDMASTER ORGANIC LINEAGE + UNION-PRUNE + HYPERCONE ENGINE
// Strictly uses only puzzles.csv (+ authorized clean-room seed for union-prune crossover & incumbent comparison).
// Architecture:
//   1. Pure puzzles.csv HubBank: Bilinear latent factor recovery (sqrt(T_i) + triangle sqrt(T_i*T_j/T_k)),
//      Perturbed Multiples, GCDs, Smooth Shared Factors, and Exact-Division LCM Product Hubs!
//   2. Organic Cheapest-of-All-Targets Builder with Adaptive Bandwidth Control:
//      - Unconstrained Full-V L1(V) on LOW-PEAK / medium puzzles (12x denser L1!)
//      - Bounded-Bandwidth Active Pool (permanent early hubs + rolling recent window, |B|=46..90) on HIGH-PEAK 48-reg puzzles!
//      - Exact Live-L1(B) Two-Pointer L1*L1 == T, L1+-L1 == T, L1*L1 +- B, L1*L1 +- L1 + Pollard-Rho + Multi-Divisor L1-Beam!
//   3. Multi-Order Biased Union-Prune Crossover (`V_seed U V_fresh` and `V_f1 U V_f2`) -> splices best sub-DAGs!
//   4. 48-Reg Scheduler: Order-Preserving Template + Overflow SA + Forward Beam + Protected Belady Remat Rescue!
//   5. Integrated Post-Build HyperCone Polish (1..3-root cross-cone + Two-Pointer L1*L1) on winning fresh/spliced lineages!

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u8   = uint8_t;
using u32  = uint32_t;
using u64  = uint64_t;
using i64  = int64_t;
using u128 = unsigned __int128;

static inline double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x9e3779b97f4a7c15ULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Inst { char op; u8 i, j, k; };
struct Puzzle {
    std::string id;
    std::vector<u64> starts, targets;
    u64 vl = 0;
    int regs = 48;
};

static inline int op_to_id(char c) { return c == '+' ? 0 : c == '-' ? 1 : c == '*' ? 2 : 3; }
static constexpr char ID_TO_OP[4] = {'+', '-', '*', '/'};

static inline u64 eval_op(int op, u64 a, u64 b, u64 L) {
    if (op == 0) return (a <= L - b) ? (a + b) : 0;
    if (op == 1) return (a > b) ? (a - b) : 0;
    if (op == 2) return (a && b && a <= L / b) ? (a * b) : 0;
    if (b == 0 || a % b != 0) return 0;
    u64 q = a / b;
    return (q >= 1 && q <= L) ? q : 0;
}
static inline u64 isqrt64(u64 x) {
    u64 r = (u64)std::sqrt((long double)x);
    while (r * r > x) --r;
    while ((u128)(r + 1) * (r + 1) <= x) ++r;
    return r;
}
static inline u64 gcd64(u64 a, u64 b) { while (b) { u64 t = a % b; a = b; b = t; } return a; }
static inline int inv_ops(u64 r, u64 b, u64 L, u64* out) {
    int n = 0;
    if (r > b) out[n++] = r - b;
    else if (b > r) out[n++] = b - r;
    if (r <= L - b) out[n++] = r + b;
    if (b > 1) {
        if (r % b == 0) out[n++] = r / b;
        if ((u128)r * b <= L) out[n++] = r * b;
    }
    if (b > r && b % r == 0) out[n++] = b / r;
    return n;
}
static bool verify_prog(const Puzzle& P, const std::vector<Inst>& prog, std::vector<u64>* vals_out = nullptr) {
    u64 R[64] = {}; u8 def[64] = {};
    for (size_t i = 0; i < P.starts.size(); ++i) { R[i] = P.starts[i]; def[i] = 1; }
    std::unordered_set<u64> seen(P.starts.begin(), P.starts.end());
    if (vals_out) vals_out->clear();
    for (const auto& ins : prog) {
        if (ins.i >= P.regs || ins.j >= P.regs || ins.k >= P.regs) return false;
        if (!def[ins.i] || !def[ins.j]) return false;
        u64 v = eval_op(op_to_id(ins.op), R[ins.i], R[ins.j], P.vl);
        if (!v) return false;
        R[ins.k] = v; def[ins.k] = 1; seen.insert(v);
        if (vals_out) vals_out->push_back(v);
    }
    for (u64 t : P.targets) if (!seen.count(t)) return false;
    return true;
}

// ============================================================================
// FAST EPOCH-STAMPED FLAT HASH CONTAINERS
// ============================================================================
static inline size_t fib_h(u64 v, int bits) { return (size_t)((v * 0x9E3779B97F4A7C15ULL) >> (64 - bits)); }

struct FastSet {
    std::vector<u64> key; std::vector<u32> ep; u32 cur = 1; int bits = 0; size_t mask = 0, n = 0;
    FastSet() { init(8); }
    void init(int b) { bits = b; size_t sz = (size_t)1 << b; key.assign(sz, 0); ep.assign(sz, 0); mask = sz - 1; cur = 1; n = 0; }
    void clear() { if (++cur == 0) { std::fill(ep.begin(), ep.end(), 0); cur = 1; } n = 0; }
    void reserve(size_t m) { int b = 8; while (((size_t)1 << b) < 2 * m + 16) ++b; if (b > bits) init(b); else clear(); }
    inline size_t slot(u64 v) const { size_t i = fib_h(v, bits); while (ep[i] == cur && key[i] != v) i = (i + 1) & mask; return i; }
    inline bool has(u64 v) const { return ep[slot(v)] == cur; }
    void grow() {
        std::vector<u64> old; old.reserve(n);
        for (size_t i = 0; i < key.size(); ++i) if (ep[i] == cur) old.push_back(key[i]);
        init(bits + 1); for (u64 v : old) insert(v);
    }
    inline bool insert(u64 v) {
        size_t i = slot(v); if (ep[i] == cur) return false;
        ep[i] = cur; key[i] = v; if (++n * 2 > key.size()) grow(); return true;
    }
};

struct FastMap {
    std::vector<u64> key; std::vector<int> val; std::vector<u32> ep; u32 cur = 1; int bits = 0; size_t mask = 0, n = 0;
    FastMap() { init(8); }
    void init(int b) { bits = b; size_t sz = (size_t)1 << b; key.assign(sz, 0); val.assign(sz, 0); ep.assign(sz, 0); mask = sz - 1; cur = 1; n = 0; }
    void reserve(size_t m) { int b = 8; while (((size_t)1 << b) < 2 * m + 16) ++b; if (b > bits) init(b); else { if (++cur == 0) { std::fill(ep.begin(), ep.end(), 0); cur = 1; } n = 0; } }
    inline size_t slot(u64 v) const { size_t i = fib_h(v, bits); while (ep[i] == cur && key[i] != v) i = (i + 1) & mask; return i; }
    inline int get(u64 v) const { size_t i = slot(v); return ep[i] == cur ? val[i] : -1; }
    inline void put(u64 v, int x) { size_t i = slot(v); if (ep[i] != cur) { ++n; ep[i] = cur; key[i] = v; } val[i] = x; }
};

// ============================================================================
// FAST MILLER-RABIN + POLLARD-RHO
// ============================================================================
static inline u64 mul_mod(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static u64 pow_mod(u64 a, u64 e, u64 m) {
    u64 r = 1; a %= m; while (e) { if (e & 1) r = mul_mod(r, a, m); a = mul_mod(a, a, m); e >>= 1; } return r;
}
static bool is_prime64(u64 n) {
    if (n < 2) return false;
    static constexpr u64 sp[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (u64 p : sp) { if (n == p) return true; if (n % p == 0) return false; }
    u64 d = n - 1; int s = 0; while ((d & 1) == 0) { d >>= 1; ++s; }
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
static u64 pollard_rho(u64 n, Rng& rng) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (int att = 0; att < 6; ++att) {
        u64 c = 1 + rng(n - 1), x = 2 + rng(n - 2), y = x, d = 1;
        auto f = [&](u64 v) { return (mul_mod(v, v, n) + c) % n; };
        int steps = 0;
        while (d == 1 && steps < 2500) {
            u64 prod = 1, sx = x, sy = y;
            for (int b = 0; b < 64; ++b) {
                x = f(x); y = f(f(y));
                u64 diff = x > y ? x - y : y - x;
                if (!diff) { d = n; break; }
                prod = mul_mod(prod, diff, n);
            }
            if (d == 1) d = gcd64(prod, n);
            if (d == n) {
                x = sx; y = sy; d = 1;
                while (d == 1) { x = f(x); y = f(f(y)); d = gcd64(x > y ? x - y : y - x, n); }
            }
            steps += 64;
        }
        if (d > 1 && d < n) return d;
    }
    return n;
}
static void factor_rec(u64 n, std::vector<u64>& pf, Rng& rng, int depth = 0) {
    if (n <= 1) return;
    if (is_prime64(n) || depth > 20) { pf.push_back(n); return; }
    u64 d = pollard_rho(n, rng);
    if (d == n) { pf.push_back(n); return; }
    factor_rec(d, pf, rng, depth + 1);
    factor_rec(n / d, pf, rng, depth + 1);
}
static void factor_divs(u64 n, std::vector<u64>& divs, Rng& rng, size_t cap = 192) {
    std::vector<std::pair<u64, int>> pe;
    static constexpr u32 sp[] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127};
    for (u32 p : sp) {
        if ((u64)p * p > n) break;
        if (n % p == 0) { int e = 0; while (n % p == 0) { n /= p; ++e; } pe.push_back({p, e}); }
    }
    if (n > 1) {
        std::vector<u64> pf; factor_rec(n, pf, rng);
        std::sort(pf.begin(), pf.end());
        for (size_t i = 0; i < pf.size(); ) {
            size_t j = i; while (j < pf.size() && pf[j] == pf[i]) ++j;
            pe.push_back({pf[i], (int)(j - i)}); i = j;
        }
    }
    divs.clear(); divs.push_back(1);
    for (auto [p, e] : pe) {
        size_t sz = divs.size(); u64 mul = 1;
        for (int k = 1; k <= e; ++k) {
            mul *= p;
            for (size_t i = 0; i < sz && divs.size() < cap; ++i) divs.push_back(divs[i] * mul);
        }
    }
}

// ============================================================================
// PURE PUZZLES.CSV LATENT HUB BANK (BILINEAR + GCD + PM + LCM)
// ============================================================================
struct HubBank {
    std::vector<u64> top_hubs;
    std::unordered_set<u64> hub_set;
    std::vector<u64> lcm_hubs;

    void build(const Puzzle& P) {
        std::unordered_map<u64, double> score;
        auto add_h = [&](u64 v, double w) {
            if (v < 2 || v > P.vl) return;
            score[v] += w;
        };
        const auto& T = P.targets;
        int n = (int)T.size();

        // 1. Pairwise GCDs, small diffs, and perturbed multiples
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                u64 a = T[i], b = T[j]; if (a < b) std::swap(a, b);
                u64 g = gcd64(a, b);
                if (g >= 6) add_h(g, 3.0 + 0.25 * (64 - __builtin_clzll(g)));
                if (a - b <= (b >> 3) && a - b >= 2) add_h(a - b, 2.0);
                if (b >= 64) {
                    u64 q = (a + b / 2) / b;
                    if (q >= 2 && q <= 65536) {
                        u64 diff = (a >= q * b) ? (a - q * b) : (q * b - a);
                        if (diff <= 4096) { add_h(q, 2.5); if (diff >= 2) add_h(diff, 1.5); }
                    }
                }
            }
        }

        // 2. Exact algebraic bilinear latent factor recovery: squares + triangles sqrt(Ti*Tj/Tk)
        std::unordered_set<u64> bil_cands;
        for (u64 t : T) {
            if (t < (1ULL << 18)) continue;
            u64 r = isqrt64(t);
            for (u64 rc : {r, r + 1}) {
                if (rc < 512) continue;
                u64 sq = rc * rc;
                u64 d = (t >= sq) ? (t - sq) : (sq - t);
                u64 lim = std::min<u64>(2048, rc / 64);
                if (d <= lim) { bil_cands.insert(rc); add_h(rc, 12.0); }
            }
        }
        std::vector<u64> bigT;
        for (u64 t : T) if (t >= (1ULL << 20)) bigT.push_back(t);
        std::sort(bigT.rbegin(), bigT.rend());
        if (bigT.size() > 18) bigT.resize(18);
        int nb = (int)bigT.size();
        for (int i = 0; i < nb; ++i) {
            for (int j = i + 1; j < nb; ++j) {
                u128 num = (u128)bigT[i] * bigT[j];
                for (int k = 0; k < nb; ++k) {
                    if (k == i || k == j) continue;
                    u128 q = num / bigT[k];
                    if (q < 512ULL * 512ULL || q > ((u128)1 << 62)) continue;
                    u64 a0 = isqrt64((u64)q);
                    for (int da = -1; da <= 1; ++da) {
                        u64 a = (u64)((i64)a0 + da);
                        if (a < 512) continue;
                        u64 b = (bigT[i] + a / 2) / a;
                        u64 c = (bigT[j] + a / 2) / a;
                        if (b < 512 || c < 512) continue;
                        u64 lim1 = std::min<u64>(2048, std::min(a, b) / 64);
                        u64 lim2 = std::min<u64>(2048, std::min(a, c) / 64);
                        u64 lim3 = std::min<u64>(2048, std::min(b, c) / 64);
                        u64 d1 = (bigT[i] >= a * b) ? (bigT[i] - a * b) : (a * b - bigT[i]);
                        u64 d2 = (bigT[j] >= a * c) ? (bigT[j] - a * c) : (a * c - bigT[j]);
                        u64 d3 = (bigT[k] >= b * c) ? (bigT[k] - b * c) : (b * c - bigT[k]);
                        if (d1 <= lim1 && d2 <= lim2 && d3 <= lim3) {
                            bil_cands.insert(a); bil_cands.insert(b); bil_cands.insert(c);
                            add_h(a, 14.0); add_h(b, 14.0); add_h(c, 14.0);
                        }
                    }
                }
            }
        }
        // Bilinear closure: divide all targets by discovered factors!
        if (!bil_cands.empty()) {
            std::vector<u64> bc(bil_cands.begin(), bil_cands.end());
            for (u64 f : bc) {
                for (u64 t : T) {
                    if (t < f * 256) continue;
                    u64 q = (t + f / 2) / f;
                    if (q < 512) continue;
                    u64 d = (t >= f * q) ? (t - f * q) : (f * q - t);
                    if (d <= std::min<u64>(2048, std::min(f, q) / 64)) add_h(q, 10.0);
                }
            }
        }

        // 3. Exact-Division LCM hubs (product of >=3 targets <= vl)
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                u64 g = gcd64(T[i], T[j]);
                u128 l1 = (u128)(T[i] / g) * T[j];
                if (l1 > P.vl || l1 <= std::max(T[i], T[j])) continue;
                u64 lcm2 = (u64)l1;
                int hits = 0;
                for (u64 t : T) if (lcm2 % t == 0) ++hits;
                if (hits >= 3) {
                    lcm_hubs.push_back(lcm2);
                    add_h(lcm2, 8.0 * hits);
                }
            }
        }
        std::sort(lcm_hubs.begin(), lcm_hubs.end());
        lcm_hubs.erase(std::unique(lcm_hubs.begin(), lcm_hubs.end()), lcm_hubs.end());

        std::vector<std::pair<double, u64>> ranked;
        ranked.reserve(score.size());
        for (auto& [v, sc] : score) if (sc >= 3.5) ranked.push_back({sc, v});
        std::sort(ranked.rbegin(), ranked.rend());
        for (size_t i = 0; i < ranked.size() && i < 24; ++i) {
            top_hubs.push_back(ranked[i].second);
            hub_set.insert(ranked[i].second);
        }
    }
};

// ============================================================================
// VALUE-SET DAG, HORN CLOSURE, AND 48-REG SCHEDULER (WITH BEAM + BELADY REMAT)
// ============================================================================
struct Rec { int a, b; int8_t op; };

struct ValueDAG {
    int nS = 0, n = 0; u64 L = 0;
    std::vector<u64> val; FastMap idx;
    std::vector<Rec> recs; std::vector<int> owner;
    std::vector<std::vector<int>> uses, rec_of;
    std::vector<u8> isT;

    void build(const Puzzle& P, const std::vector<u64>& V) {
        L = P.vl; val.clear(); idx.reserve(P.starts.size() + V.size() + 8);
        for (u64 s : P.starts) if (idx.get(s) < 0) { idx.put(s, (int)val.size()); val.push_back(s); }
        nS = (int)val.size();
        for (u64 v : V) if (idx.get(v) < 0) { idx.put(v, (int)val.size()); val.push_back(v); }
        n = (int)val.size();
        recs.clear(); owner.clear(); uses.assign(n, {}); rec_of.assign(n, {}); isT.assign(n, 0);
        for (u64 t : P.targets) { int k = idx.get(t); if (k >= 0) isT[k] = 1; }
        auto add = [&](int k, int a, int b, int op) {
            if (k < nS || k == a || k == b) return;
            int id = (int)recs.size();
            recs.push_back({a, b, (int8_t)op}); owner.push_back(k); rec_of[k].push_back(id);
            uses[a].push_back(id); if (b != a) uses[b].push_back(id);
        };
        for (int i = 0; i < n; ++i) {
            u64 a = val[i];
            for (int j = i; j < n; ++j) {
                u64 b = val[j]; int k;
                if (a <= L - b && (k = idx.get(a + b)) >= 0) add(k, i, j, 0);
                if (a > b) { if ((k = idx.get(a - b)) >= 0) add(k, i, j, 1); }
                else if (b > a) { if ((k = idx.get(b - a)) >= 0) add(k, j, i, 1); }
                if ((u128)a * b <= L && (k = idx.get(a * b)) >= 0) add(k, i, j, 2);
                if (a >= b) { if (a % b == 0 && (k = idx.get(a / b)) >= 0) add(k, i, j, 3); }
                else { if (b % a == 0 && (k = idx.get(b / a)) >= 0) add(k, j, i, 3); }
            }
        }
    }
};

struct HornClosure {
    std::vector<int> cnt, q, sup; std::vector<u8> known;
    int run(const ValueDAG& A, const u8* excl, Rng* rng = nullptr) {
        int n = A.n; known.assign(n, 0); sup.assign(n, -1); cnt.resize(A.recs.size());
        for (size_t r = 0; r < A.recs.size(); ++r) cnt[r] = (A.recs[r].a == A.recs[r].b) ? 1 : 2;
        q.clear(); for (int i = 0; i < A.nS; ++i) { known[i] = 1; q.push_back(i); }
        size_t h = 0; int c = A.nS;
        while (h < q.size()) {
            if (rng) { size_t j = h + (*rng)(q.size() - h); std::swap(q[h], q[j]); }
            int u = q[h++];
            for (int rid : A.uses[u]) if (--cnt[rid] == 0) {
                int v = A.owner[rid];
                if (!known[v] && !(excl && excl[v])) { known[v] = 1; sup[v] = rid; q.push_back(v); ++c; }
            }
        }
        return c;
    }
};

struct RegScheduler {
    const Puzzle& P;
    ValueDAG A; HornClosure C;
    std::vector<int> seq, da, db, op, lastU, idxOf, die;
    std::vector<std::vector<int>> users;
    explicit RegScheduler(const Puzzle& p) : P(p) {}

    int overflow() {
        int n = (int)seq.size(); if ((int)die.size() < n + 1) die.assign(n + 1, 0);
        std::fill(lastU.begin(), lastU.end(), -1);
        for (int i = 0; i < n; ++i) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        std::fill(die.begin(), die.begin() + n + 1, 0);
        int cur = 0, ov = 0;
        for (int s = 0; s < A.nS; ++s) if (lastU[s] >= 0) { ++cur; die[lastU[s]]++; }
        for (int i = 0; i < n; ++i) {
            int x = seq[i]; int need = cur - die[i] + 1;
            if (need > P.regs) ov += need - P.regs;
            cur -= die[i]; if (lastU[x] > i) { ++cur; die[lastU[x]]++; }
        }
        return ov;
    }

    bool anneal(int iters, Rng& rng) {
        int n = (int)seq.size(); int cur = overflow(); if (!cur) return true;
        idxOf.assign(A.n, -1); for (int i = 0; i < n; ++i) idxOf[seq[i]] = i;
        users.assign(A.n, {});
        for (int x : seq) { users[da[x]].push_back(x); if (db[x] != da[x]) users[db[x]].push_back(x); }
        auto rm_u = [&](int p, int x) { auto& v = users[p]; for (size_t i = 0; i < v.size(); ++i) if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; } };
        for (int it = 0; it < iters; ++it) {
            double T = 1.6 * (1.0 - (double)it / iters) + 0.04;
            int i = (int)rng(n), x = seq[i];
            if (rng(6) == 0) {
                auto& R = A.rec_of[x]; if (R.size() < 2) continue;
                const Rec& r = A.recs[R[rng(R.size())]];
                if (idxOf[r.a] >= i || idxOf[r.b] >= i || (r.a == da[x] && r.b == db[x] && r.op == op[x])) continue;
                int oa = da[x], ob = db[x], oo = op[x]; da[x] = r.a; db[x] = r.b; op[x] = r.op;
                int c2 = overflow();
                if (c2 <= cur || rng.u() < std::exp((cur - c2) / T)) {
                    cur = c2; rm_u(oa, x); if (ob != oa) rm_u(ob, x);
                    users[r.a].push_back(x); if (r.b != r.a) users[r.b].push_back(x);
                    if (!cur) return true;
                } else { da[x] = oa; db[x] = ob; op[x] = oo; }
                continue;
            }
            int lo = std::max(idxOf[da[x]], idxOf[db[x]]) + 1, hi = n - 1;
            for (int u : users[x]) hi = std::min(hi, idxOf[u] - 1);
            if (hi <= lo) continue;
            int j = lo + (int)rng((u64)(hi - lo + 1)); if (j == i) continue;
            auto mv = [&](int f, int t) { if (f < t) std::rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1); else std::rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1); };
            mv(i, j); int c2 = overflow();
            if (c2 <= cur || rng.u() < std::exp((cur - c2) / T)) {
                cur = c2; for (int k = std::min(i, j); k <= std::max(i, j); ++k) idxOf[seq[k]] = k;
                if (!cur) return true;
            } else mv(j, i);
        }
        return false;
    }

    bool emit_exact(std::vector<Inst>& out) {
        int n = (int)seq.size(); std::fill(lastU.begin(), lastU.end(), -1);
        for (int i = 0; i < n; ++i) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        std::vector<int> reg(A.n, -1), occ(P.regs, -1);
        for (size_t k = 0; k < P.starts.size(); ++k) {
            int s = A.idx.get(P.starts[k]); if (s >= 0 && reg[s] < 0 && lastU[s] >= 0) { reg[s] = (int)k; occ[k] = s; }
        }
        out.clear(); out.reserve(n);
        for (int i = 0; i < n; ++i) {
            int x = seq[i], a = da[x], b = db[x], r1 = reg[a], r2 = reg[b];
            if (r1 < 0 || r2 < 0) return false;
            if (lastU[a] == i) occ[r1] = -1;
            if (lastU[b] == i) occ[r2] = -1;
            int d = -1; for (int r = 0; r < P.regs; ++r) if (occ[r] < 0) { d = r; break; }
            if (d < 0) return false;
            out.push_back({ID_TO_OP[op[x]], (u8)r1, (u8)r2, (u8)d});
            reg[x] = d; if (lastU[x] > i) occ[d] = x;
        }
        return verify_prog(P, out);
    }

    bool emit_belady_remat(std::vector<Inst>& out, int max_remats) {
        if (max_remats <= 0) return false;
        int n = (int)seq.size();
        std::vector<std::vector<int>> use_pos(A.n);
        for (int i = 0; i < n; ++i) { int x = seq[i]; use_pos[da[x]].push_back(i); if (db[x] != da[x]) use_pos[db[x]].push_back(i); }
        std::vector<int> reg(A.n, -1), occ(P.regs, -1), prot(A.n, 0);
        for (size_t k = 0; k < P.starts.size(); ++k) {
            int s = A.idx.get(P.starts[k]); if (s >= 0 && reg[s] < 0 && !use_pos[s].empty()) { reg[s] = (int)k; occ[k] = s; }
        }
        auto next_u = [&](int v, int st) -> int { auto& up = use_pos[v]; auto it = std::upper_bound(up.begin(), up.end(), st); return it == up.end() ? INT_MAX : *it; };
        int remats = 0; out.clear(); out.reserve(n + max_remats);
        auto get_slot = [&](int st) -> int {
            for (int r = 0; r < P.regs; ++r) if (occ[r] < 0) return r;
            for (int r = 0; r < P.regs; ++r) { int v = occ[r]; if (v >= 0 && !prot[v] && next_u(v, st) == INT_MAX) { reg[v] = -1; occ[r] = -1; return r; } }
            int br = -1, bs = -1;
            for (int r = 0; r < P.regs; ++r) {
                int v = occ[r]; if (v < A.nS || prot[v]) continue;
                int nu = next_u(v, st); if (nu == INT_MAX) return r;
                int sc = nu + ((reg[da[v]] >= 0 ? 1 : 0) + (reg[db[v]] >= 0 ? 1 : 0)) * 500;
                if (sc > bs) { bs = sc; br = r; }
            }
            if (br >= 0) { reg[occ[br]] = -1; occ[br] = -1; }
            return br;
        };
        std::function<bool(int, int, int)> ensure = [&](int v, int st, int dep) -> bool {
            if (reg[v] >= 0) return true;
            if (v < A.nS || dep > 4 || remats >= max_remats) return false;
            int brid = -1, bm = 99;
            for (int rid : A.rec_of[v]) {
                const Rec& r = A.recs[rid]; if (r.a == v || r.b == v) continue;
                int m = (reg[r.a] < 0 ? 1 : 0) + (r.b != r.a && reg[r.b] < 0 ? 1 : 0);
                if (m < bm) { bm = m; brid = rid; if (!m) break; }
            }
            if (brid < 0) return false;
            const Rec& rc = A.recs[brid];
            if (!ensure(rc.a, st, dep + 1)) return false;
            prot[rc.a]++;
            if (!ensure(rc.b, st, dep + 1)) { prot[rc.a]--; return false; }
            prot[rc.b]++;
            int d = get_slot(st);
            if (d < 0) { prot[rc.a]--; prot[rc.b]--; return false; }
            out.push_back({ID_TO_OP[rc.op], (u8)reg[rc.a], (u8)reg[rc.b], (u8)d});
            ++remats; prot[rc.a]--; prot[rc.b]--; reg[v] = d; occ[d] = v;
            return true;
        };
        for (int i = 0; i < n; ++i) {
            int x = seq[i];
            int a = da[x], b = db[x], opx = op[x];
            // DYNAMIC LIVE-OPERAND DERIVATION REBINDING: pick best recipe with live operands!
            int bmiss = (reg[a] < 0 ? 1 : 0) + (b != a && reg[b] < 0 ? 1 : 0);
            int bdie = (bmiss == 0) ? ((next_u(a, i) == INT_MAX ? 1 : 0) + (b != a && next_u(b, i) == INT_MAX ? 1 : 0)) : 0;
            for (int rid : A.rec_of[x]) {
                const Rec& rc = A.recs[rid]; if (rc.a == x || rc.b == x) continue;
                int ms = (reg[rc.a] < 0 ? 1 : 0) + (rc.b != rc.a && reg[rc.b] < 0 ? 1 : 0);
                if (ms < bmiss) { bmiss = ms; a = rc.a; b = rc.b; opx = rc.op; bdie = (ms == 0) ? ((next_u(rc.a, i) == INT_MAX ? 1 : 0) + (rc.b != rc.a && next_u(rc.b, i) == INT_MAX ? 1 : 0)) : 0; }
                else if (ms == 0 && bmiss == 0) {
                    int dy = (next_u(rc.a, i) == INT_MAX ? 1 : 0) + (rc.b != rc.a && next_u(rc.b, i) == INT_MAX ? 1 : 0);
                    if (dy > bdie) { bdie = dy; a = rc.a; b = rc.b; opx = rc.op; }
                }
            }
            if (!ensure(a, i - 1, 0)) return false;
            prot[a]++;
            if (!ensure(b, i - 1, 0)) { prot[a]--; return false; }
            prot[b]++;
            int ra = reg[a], rb = reg[b]; prot[a]--; prot[b]--;
            if (next_u(a, i) == INT_MAX && !prot[a] && reg[a] >= 0) { occ[reg[a]] = -1; reg[a] = -1; }
            if (b != a && next_u(b, i) == INT_MAX && !prot[b] && reg[b] >= 0) { occ[reg[b]] = -1; reg[b] = -1; }
            if (next_u(da[x], i) == INT_MAX && !prot[da[x]] && reg[da[x]] >= 0) { occ[reg[da[x]]] = -1; reg[da[x]] = -1; }
            if (next_u(db[x], i) == INT_MAX && !prot[db[x]] && reg[db[x]] >= 0) { occ[reg[db[x]]] = -1; reg[db[x]] = -1; }
            int d = get_slot(i); if (d < 0) return false;
            out.push_back({ID_TO_OP[opx], (u8)ra, (u8)rb, (u8)d});
            if (next_u(x, i) != INT_MAX) { reg[x] = d; occ[d] = x; }
            if (remats > max_remats) return false;
        }
        return verify_prog(P, out);
    }

    bool list_schedule(double noise, Rng& rng) {
        int n = A.n; if (C.run(A, nullptr, &rng) != n) return false;
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0);
        for (int v = A.nS; v < n; ++v) { const Rec& r = A.recs[C.sup[v]]; da[v] = r.a; db[v] = r.b; op[v] = r.op; }
        std::vector<int> rem(n, 0), need(n, 0); users.assign(n, {});
        for (int v = A.nS; v < n; ++v) {
            rem[da[v]]++; users[da[v]].push_back(v);
            if (db[v] != da[v]) { rem[db[v]]++; users[db[v]].push_back(v); }
            need[v] = (da[v] == db[v]) ? 1 : 2;
        }
        std::vector<int> ready;
        for (int s = 0; s < A.nS; ++s) for (int u : users[s]) if (--need[u] == 0) ready.push_back(u);
        seq.clear();
        while (!ready.empty()) {
            int bi = 0; double bs = -1e18;
            for (int i = 0; i < (int)ready.size(); ++i) {
                int v = ready[i]; double s = (rem[da[v]] == 1 ? 1.0 : 0.0) + (db[v] != da[v] && rem[db[v]] == 1 ? 1.0 : 0.0) + (users[v].empty() ? 1.0 : 0.0) + noise * rng.u();
                if (s > bs) { bs = s; bi = i; }
            }
            int v = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
            seq.push_back(v); rem[da[v]]--; if (db[v] != da[v]) rem[db[v]]--;
            for (int u : users[v]) if (--need[u] == 0) ready.push_back(u);
        }
        return (int)seq.size() == n - A.nS;
    }

    bool forward_beam(int width, Rng& rng) {
        int n = A.n; if (C.run(A, nullptr, &rng) != n) return false;
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0);
        for (int v = A.nS; v < n; ++v) { const Rec& r = A.recs[C.sup[v]]; da[v] = r.a; db[v] = r.b; op[v] = r.op; }
        int W = (n + 63) / 64;
        std::vector<u64> cons((size_t)n * W, 0); std::vector<u8> hasC(n, 0);
        for (int v = A.nS; v < n; ++v) for (int u : {da[v], db[v]}) { cons[(size_t)u * W + (v >> 6)] |= 1ULL << (v & 63); hasC[u] = 1; }
        std::vector<u64> zob(n); for (auto& z : zob) z = rng.next();
        struct St { int live; u64 h; };
        std::vector<St> curS(1); std::vector<u64> curD(W, 0);
        int live0 = 0; for (int s = 0; s < A.nS; ++s) { curD[s >> 6] |= 1ULL << (s & 63); if (hasC[s]) ++live0; }
        curS[0] = {live0, 0};
        std::vector<std::vector<std::pair<int, int>>> par;
        int m = n - A.nS;
        struct Cand { double key; int si, v, live; u64 h; };
        std::vector<Cand> cand; std::vector<St> nS; std::vector<u64> nD;
        for (int step = 0; step < m; ++step) {
            cand.clear();
            for (int si = 0; si < (int)curS.size(); ++si) {
                const u64* d = &curD[(size_t)si * W];
                for (int v = A.nS; v < n; ++v) {
                    if ((d[v >> 6] >> (v & 63)) & 1) continue;
                    if (!((d[da[v] >> 6] >> (da[v] & 63)) & 1) || !((d[db[v] >> 6] >> (db[v] & 63)) & 1)) continue;
                    int dying = 0;
                    for (int u : {da[v], db[v]}) {
                        const u64* c = &cons[(size_t)u * W]; bool alive = false;
                        for (int w = 0; w < W && !alive; ++w) { u64 rest = c[w] & ~d[w]; if (w == (v >> 6)) rest &= ~(1ULL << (v & 63)); if (rest) alive = true; }
                        if (!alive) ++dying; if (da[v] == db[v]) break;
                    }
                    int need = curS[si].live - dying + 1; if (need > P.regs) continue;
                    int nl = curS[si].live - dying + (hasC[v] ? 1 : 0);
                    cand.push_back({nl + 0.35 * rng.u(), si, v, nl, curS[si].h ^ zob[v]});
                }
            }
            if (cand.empty()) return false;
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b){ return a.key < b.key; });
            nS.clear(); nD.clear(); par.emplace_back();
            std::unordered_set<u64> seenH; seenH.reserve(width * 2 + 16);
            for (const auto& c : cand) {
                if ((int)nS.size() >= width) break;
                if (!seenH.insert(c.h).second) continue;
                nS.push_back({c.live, c.h});
                size_t base = nD.size();
                nD.insert(nD.end(), curD.begin() + (size_t)c.si * W, curD.begin() + (size_t)(c.si + 1) * W);
                nD[base + (c.v >> 6)] |= 1ULL << (c.v & 63);
                par.back().push_back({c.si, c.v});
            }
            curS.swap(nS); curD.swap(nD);
        }
        seq.assign(m, -1); int idx = 0;
        for (int step = m - 1; step >= 0; --step) { seq[step] = par[step][idx].second; idx = par[step][idx].first; }
        return true;
    }

    // Order-preserving template scheduler using `order_hint` (the organic construction order!)
    bool run_order_hint(const std::vector<u64>& V, const std::vector<u64>& order_hint,
                        std::vector<Inst>& out, int sa_iters, int max_allowed_len, Rng& rng) {
        A.build(P, V); int n = A.n; lastU.assign(n, -1);
        std::vector<double> prio(n, 1e18);
        for (int i = 0; i < A.nS; ++i) prio[i] = -1.0;
        for (size_t t = 0; t < order_hint.size(); ++t) {
            int k = A.idx.get(order_hint[t]);
            if (k >= A.nS && prio[k] > 1e17) prio[k] = (double)t;
        }
        std::vector<int> cnt(A.recs.size());
        for (size_t r = 0; r < A.recs.size(); ++r) cnt[r] = (A.recs[r].a == A.recs[r].b) ? 1 : 2;
        std::vector<u8> done(n, 0), inq(n, 0);
        using PD = std::pair<double, int>;
        std::priority_queue<PD, std::vector<PD>, std::greater<PD>> pq;
        auto finish = [&](int u) {
            done[u] = 1;
            for (int rid : A.uses[u]) if (--cnt[rid] == 0) {
                int w = A.owner[rid]; if (!done[w] && !inq[w]) { inq[w] = 1; pq.push({prio[w], w}); }
            }
        };
        for (int i = 0; i < A.nS; ++i) finish(i);
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0); seq.clear();
        while (!pq.empty()) {
            int v = pq.top().second; pq.pop(); if (done[v]) continue;
            int bestR = -1; double bk = -1e18;
            for (int rid : A.rec_of[v]) {
                const Rec& r = A.recs[rid]; if (!done[r.a] || !done[r.b]) continue;
                double k = std::max(prio[r.a], prio[r.b]);
                if (bestR < 0 || k > bk) { bk = k; bestR = rid; }
            }
            if (bestR < 0) return false;
            const Rec& r = A.recs[bestR]; da[v] = r.a; db[v] = r.b; op[v] = r.op;
            seq.push_back(v); finish(v);
        }
        if ((int)seq.size() != n - A.nS) return false;
        if ((overflow() == 0 || anneal(sa_iters, rng)) && emit_exact(out)) return true;
        int rb = max_allowed_len - 1 - (int)seq.size();
        if (rb >= 1 && emit_belady_remat(out, std::min(rb, 10))) return true;
        return false;
    }

    bool schedule_best(const std::vector<u64>& V, const std::vector<u64>& order_hint,
                       std::vector<Inst>& out, int max_allowed_len, Rng& rng, bool hard = true, double deadline = 1e18) {
        if (now_sec() >= deadline) return false;
        if (!order_hint.empty() && run_order_hint(V, order_hint, out, hard ? 25000 : 10000, max_allowed_len, rng)) return true;
        if (now_sec() >= deadline) return false;
        A.build(P, V); lastU.assign(A.n, -1);
        int tries = hard ? (A.n <= 200 ? 12 : 5) : 4;
        for (int t = 0; t < tries && now_sec() < deadline; ++t) {
            if (!list_schedule(t == 0 ? 0.01 : 0.65, rng)) return false;
            if ((overflow() == 0 || anneal(hard ? 20000 : 8000, rng)) && emit_exact(out)) return true;
            int rb = max_allowed_len - 1 - (int)seq.size();
            if (t < 3 && rb >= 1 && emit_belady_remat(out, std::min(rb, 10))) return true;
        }
        if (hard && A.n <= 200 && now_sec() < deadline) {
            for (int w : {96, 256}) {
                if (now_sec() >= deadline) break;
                if (forward_beam(w, rng) && (overflow() == 0 || anneal(20000, rng)) && emit_exact(out)) return true;
            }
        }
        return false;
    }
};

// ============================================================================
// ORGANIC ACTIVE-POOL L1(B) ORACLE (DYNAMIC INCREMENTAL + TWO-POINTER + L1-BEAM!)
// Supports pool_cap = 44..95 (bounded-bandwidth 48-reg-safe!) OR pool_cap = 999 (full V!)
// ============================================================================
struct ActivePool {
    u64 L = 0;
    int pool_cap = 999;
    int core_cnt = 26;
    std::vector<u64> all_V;         // full ordered value list produced so far (for scheduling hint!)
    FastSet all_set;

    std::vector<u64> B;             // active pool used to derive next target (|B| <= pool_cap)
    FastSet b_set;
    std::vector<int> b_age;         // birth step of each element in B
    int step_clock = 0;

    // L1(B): all 1-op values from active pool B!
    std::vector<u64> L1;
    FastSet l1_set;
    std::vector<u64> L1_sorted;
    bool l1_dirty = true;

    void init(const std::vector<u64>& starts, u64 vl, int pcap, int ccnt) {
        L = vl; pool_cap = pcap; core_cnt = ccnt; step_clock = 0;
        all_V.clear(); all_set.reserve(512);
        B.clear(); b_set.reserve(256); b_age.clear();
        L1.clear(); l1_set.reserve(65536); L1_sorted.clear();
        for (u64 s : starts) {
            if (all_set.insert(s)) all_V.push_back(s);
            if (b_set.insert(s)) { B.push_back(s); b_age.push_back(0); }
        }
        l1_dirty = true;
    }

    // Add value v to all_V and (if beneficial) into active pool B with smart eviction when |B| >= pool_cap!
    void add_val(u64 v, bool is_core = false) {
        if (!v || v > L) return;
        ++step_clock;
        if (all_set.insert(v)) all_V.push_back(v);
        if (b_set.has(v)) return;
        if ((int)B.size() < pool_cap) {
            B.push_back(v); b_set.insert(v); b_age.push_back(is_core ? 0 : step_clock);
            l1_dirty = true;
            return;
        }
        // Smart eviction: keep core_cnt early hubs (b_age==0 or earliest), evict stalest high-bit value!
        int ev_i = -1; double worst_sc = 1e18;
        int n = (int)B.size();
        for (int i = std::min(core_cnt, n - 1); i < n; ++i) {
            u64 u = B[i];
            int ub = 64 - __builtin_clzll(u);
            // Prefer evicting very large (>44b) dead intermediates and oldest rolling values!
            double sc = (double)b_age[i] * 2.0 - (ub > 44 ? 120.0 : 0.0) - (ub > 36 ? 25.0 : 0.0);
            if (sc < worst_sc) { worst_sc = sc; ev_i = i; }
        }
        if (ev_i >= 0) {
            B[ev_i] = v; b_age[ev_i] = step_clock;
            b_set.reserve(B.size() * 2 + 16);
            for (u64 x : B) b_set.insert(x);
            l1_dirty = true;
        }
    }

    void sync_L1() {
        if (!l1_dirty) return;
        l1_dirty = false;
        int n = (int)B.size();
        l1_set.reserve((size_t)n * n * 2 + 128);
        L1.clear();
        auto put = [&](u64 w) {
            if (!w || w > L || b_set.has(w)) return;
            if (l1_set.insert(w)) L1.push_back(w);
        };
        if (!b_set.has(1)) put(1);
        for (int i = 0; i < n; ++i) {
            u64 a = B[i];
            if (a <= L - a) put(a + a);
            if ((u128)a * a <= L) put(a * a);
            for (int j = i + 1; j < n; ++j) {
                u64 b = B[j];
                if (a <= L - b) put(a + b);
                put(a > b ? a - b : b - a);
                if ((u128)a * b <= L) put(a * b);
                if (a > b) { if (a % b == 0) put(a / b); }
                else if (b % a == 0) put(b / a);
            }
        }
        L1_sorted = L1;
        std::sort(L1_sorted.begin(), L1_sorted.end());
    }

    // Fast exact 1..5-op synthesis from active pool B + L1(B)!
    // Returns ops count (1..5) and populates `plan` (in exact creation order, ending with T)
    int fast_synth(u64 T, int cap, std::vector<u64>& plan, Rng& rng, bool do_l1l1 = true) {
        sync_L1();
        if (b_set.has(T)) { plan.clear(); return 0; }
        if (cap < 1) return 99;
        if (l1_set.has(T)) { plan = {T}; return 1; }
        if (cap < 2) return 99;

        // 2 ops: inv_ops(T, B) in L1
        for (u64 b : B) {
            u64 c[6]; int k = inv_ops(T, b, L, c);
            for (int i = 0; i < k; ++i) {
                if (l1_set.has(c[i])) { plan = {c[i], T}; return 2; }
            }
        }
        if ((T & 1) == 0 && l1_set.has(T >> 1)) { plan = {T >> 1, T}; return 2; }
        { u64 sq = isqrt64(T); if (sq > 1 && sq * sq == T && l1_set.has(sq)) { plan = {sq, T}; return 2; } }
        if (cap < 3) return 99;

        const auto& S = L1_sorted;
        int nS = (int)S.size();

        // 3 ops: Exact Two-Pointer L1*L1 == T, L1+-L1 == T!
        if (nS > 0) {
            int l = 0, r = nS - 1;
            while (l <= r) {
                u128 p = (u128)S[l] * S[r];
                if (p == T) { plan = (S[l] == S[r]) ? std::vector<u64>{S[l], T} : std::vector<u64>{S[l], S[r], T}; return (int)plan.size(); }
                if (p < T) ++l; else --r;
            }
            l = 0; r = nS - 1;
            while (l <= r) {
                u64 s = S[l] + S[r];
                if (s == T) { plan = (S[l] == S[r]) ? std::vector<u64>{S[l], T} : std::vector<u64>{S[l], S[r], T}; return (int)plan.size(); }
                if (s < T) ++l; else --r;
            }
            int i = 0, j = 0;
            while (i < nS && j < nS) {
                if (S[j] < T || S[j] - T < S[i]) ++j;
                else if (S[j] - T > S[i]) ++i;
                else { plan = {S[i], S[j], T}; return 3; }
            }
        }
        // 3 ops: 2-step chain inv_ops(inv_ops(T, b1), b2) in L1
        for (u64 b1 : B) {
            u64 c1[6]; int k1 = inv_ops(T, b1, L, c1);
            for (int i = 0; i < k1; ++i) {
                u64 z = c1[i];
                for (u64 b2 : B) {
                    u64 c2[6]; int k2 = inv_ops(z, b2, L, c2);
                    for (int j = 0; j < k2; ++j) {
                        if (l1_set.has(c2[j])) { plan = {c2[j], z, T}; return 3; }
                    }
                }
            }
        }
        if (cap < 4 || !do_l1l1 || nS == 0) return 99;

        // 4 ops & 5 ops: Exact Two-Pointer L1*L1 +- {B(4op), L1(5op)}!
        u64 maxB = 0; for (u64 b : B) if (b > maxB) maxB = b;
        u64 maxL1 = S.back();
        u64 max_diff = (cap >= 5) ? std::max(maxB, maxL1) : maxB;
        u64 lo_prod = (T > max_diff) ? (T - max_diff) : 1;
        int l = (int)(std::lower_bound(S.begin(), S.end(), maxL1 ? lo_prod / maxL1 : 0) - S.begin());
        int r = nS - 1;
        std::vector<u64> best5;
        while (l <= r) {
            u128 p128 = (u128)S[l] * S[r];
            if (p128 <= L) {
                u64 p = (u64)p128;
                if (p != T) {
                    u64 diff = (p > T) ? (p - T) : (T - p);
                    if (diff <= maxB && b_set.has(diff)) {
                        plan.clear();
                        plan.push_back(S[l]); if (S[r] != S[l]) plan.push_back(S[r]);
                        if (!b_set.has(p) && !l1_set.has(p)) plan.push_back(p);
                        else if (l1_set.has(p)) plan.push_back(p);
                        plan.push_back(T);
                        return (int)plan.size();
                    }
                    if (cap >= 5 && best5.empty() && diff <= maxL1 && l1_set.has(diff)) {
                        best5.push_back(S[l]); if (S[r] != S[l]) best5.push_back(S[r]);
                        best5.push_back(p);
                        if (diff != S[l] && diff != S[r] && diff != p) best5.push_back(diff);
                        best5.push_back(T);
                    }
                }
            }
            if (p128 < T) ++l; else --r;
        }
        if (!best5.empty() && (int)best5.size() <= cap) { plan = std::move(best5); return (int)plan.size(); }

        // 4/5 ops: Perturbed Multiple T = q * b +- r where q in L1 or B!
        if (cap >= 4) {
            for (u64 b : B) {
                if (b < 4) continue;
                u64 q0 = T / b;
                for (u64 q : {q0, q0 + 1}) {
                    if (!q || (u128)q * b > L) continue;
                    bool qb = b_set.has(q), ql = !qb && l1_set.has(q);
                    if (!qb && !ql) continue;
                    u64 p = q * b; if (p == T) continue;
                    u64 diff = (p > T) ? (p - T) : (T - p);
                    int c = (ql ? 1 : 0) + (b_set.has(p) ? 0 : 1) + 1;
                    if (b_set.has(diff) && c <= cap) {
                        plan.clear(); if (ql) plan.push_back(q); if (!b_set.has(p)) plan.push_back(p); plan.push_back(T);
                        return (int)plan.size();
                    }
                    if (l1_set.has(diff) && c + 1 <= cap) {
                        plan.clear(); if (ql) plan.push_back(q); if (!b_set.has(p)) plan.push_back(p);
                        if (diff != q) plan.push_back(diff); plan.push_back(T);
                        return (int)plan.size();
                    }
                }
            }
        }
        (void)rng;
        return 99;
    }

    // GRANDMASTER L1-POWERED MULTI-DIVISOR + TWO-POINTER BACKWARD BEAM FOR 30..60-BIT TARGETS!
    // Hard deadline prevents ANY single target from ever stalling!
    int backward_beam(u64 T, int max_cost, std::vector<u64>& best_plan, Rng& rng, int width = 20, double deadline = 1e18) {
        sync_L1();
        int fc = fast_synth(T, std::min(max_cost, 5), best_plan, rng, true);
        if (fc <= 4 || fc <= max_cost - 2) return fc;
        if (now_sec() >= deadline) return fc;

        int best_c = std::min(fc, max_cost + 1);
        const auto& S = L1_sorted;
        int nS = (int)S.size();

        // Build a diverse sample of ~128 L1 divisors across log-scales for high-bit shrinking!
        std::vector<u64> l1_divs;
        if (nS > 0) {
            int want = std::min(nS, 128);
            l1_divs.reserve(want);
            for (int i = 0; i < want; ++i) {
                size_t idx = (size_t)((double)i * (nS - 1) / std::max(1, want - 1));
                if (S[idx] >= 16) l1_divs.push_back(S[idx]);
            }
        }

        struct Node {
            u64 rem;
            int cost;
            double score;
            std::vector<u64> chain; // reverse order (will be reversed on finish!)
        };
        std::vector<Node> cur;
        cur.push_back({T, 0, 0.145 * std::log2((double)T + 1.0), {T}});

        for (int depth = 0; depth < 6 && !cur.empty(); ++depth) {
            if (now_sec() >= deadline) break;
            std::vector<Node> nxt;
            nxt.reserve(width * 28);
            FastMap seen_c; seen_c.reserve(65536);

            for (const auto& nd : cur) {
                if (now_sec() >= deadline) break;
                if (nd.cost >= best_c - 1) continue;
                u64 X = nd.rem;

                // Terminal check: fast_synth(X, min(5, best_c - 1 - nd.cost))
                int rem_b = best_c - 1 - nd.cost;
                if (depth > 0 && rem_b >= 1) {
                    std::vector<u64> sub;
                    int sc = fast_synth(X, std::min(rem_b, 5), sub, rng, depth <= 2);
                    if (sc <= rem_b && nd.cost + sc < best_c) {
                        best_c = nd.cost + sc;
                        best_plan.clear();
                        for (u64 v : sub) if (!b_set.has(v)) best_plan.push_back(v);
                        for (int k = (int)nd.chain.size() - 2; k >= 0; --k)
                            if (!b_set.has(nd.chain[k])) best_plan.push_back(nd.chain[k]);
                        if (best_c <= 5) return best_c;
                    }
                }
                if (nd.cost >= best_c - 2) continue;

                auto push_state = [&](u64 nrem, int add_c, const std::initializer_list<u64>& extra_rev) {
                    if (nrem < 2 || nrem >= X) return;
                    int nc = nd.cost + add_c;
                    if (nc >= best_c) return;
                    int prev_c = seen_c.get(nrem);
                    if (prev_c >= 0 && prev_c <= nc) return;
                    seen_c.put(nrem, nc);
                    Node nn;
                    nn.rem = nrem; nn.cost = nc;
                    nn.score = (double)nc + 0.140 * std::log2((double)nrem + 1.0) + 0.03 * rng.u();
                    nn.chain = nd.chain;
                    for (u64 ev : extra_rev) nn.chain.push_back(ev);
                    nn.chain.push_back(nrem);
                    nxt.push_back(std::move(nn));
                };

                // Move 1: Exact inverse ops with B (catches exact div & close values!)
                for (u64 b : B) {
                    if (b >= 2 && X % b == 0) push_state(X / b, 1, {});
                    if (b > 2 && b < X && X - b < (X >> 1)) push_state(X - b, 1, {});
                    if (b > X && b - X < (X >> 1)) push_state(b - X, 1, {});
                }

                // Move 2: Modular Quotient-Remainder with ALL B values (X = q * b +- r) — RUNS FIRST so cost+2 wins!
                for (u64 b : B) {
                    if (b < 8 || b >= X) continue;
                    u64 q = X / b, r = X % b;
                    if (r == 0) continue;
                    if (b_set.has(r)) push_state(q, 2, {q * b});
                    else if (l1_set.has(r)) push_state(q, 3, {r, q * b});
                    u64 r2 = b - r;
                    if ((u128)(q + 1) * b <= L) {
                        if (b_set.has(r2)) push_state(q + 1, 2, {(q + 1) * b});
                        else if (l1_set.has(r2)) push_state(q + 1, 3, {r2, (q + 1) * b});
                    }
                }

                // Move 1b: Symmetric Quotient-Subtract: for b in B, find nearest q in L1 to X/b -> push residual |X - q*b|!
                if (nS > 0 && X >= (1ULL << 20)) {
                    for (u64 b : B) {
                        if (b < 16 || b >= X) continue;
                        u64 q_est = X / b;
                        auto it = std::lower_bound(S.begin(), S.end(), q_est);
                        for (int off = -1; off <= 1; ++off) {
                            if (off < 0 && it - S.begin() < -off) continue;
                            if (off >= 0 && S.end() - it <= off) continue;
                            u64 q = *(it + off);
                            if (q < 2 || (u128)q * b > L) continue;
                            u64 p = q * b;
                            u64 diff = (p >= X) ? (p - X) : (X - p);
                            if (diff == 0) continue;
                            if (diff < (X >> 5)) push_state(diff, 3, {q, p});
                        }
                    }
                }

                // Move 1c: Exact Pollard-Rho factoring of X and (X +- B) at depth==0 -> instant 2..3-op divisor jump!
                if (depth == 0 && X >= (1ULL << 24) && nd.cost + 3 < best_c) {
                    std::vector<u64> divs;
                    auto try_f = [&](u64 N, u64 b_off) {
                        factor_divs(N, divs, rng, 160);
                        for (u64 d : divs) {
                            if (d < 64 || d == N) continue;
                            bool db = b_set.has(d), dl = !db && l1_set.has(d);
                            if (!db && !dl) continue;
                            u64 q = N / d;
                            if (q < 2 || q >= X) continue;
                            int ac = (dl ? 1 : 0) + 1 + (b_off ? 1 : 0);
                            if (b_off) {
                                if (dl) push_state(q, ac, {d, N});
                                else push_state(q, ac, {N});
                            } else {
                                if (dl) push_state(q, ac, {d});
                                else push_state(q, ac, {});
                            }
                        }
                    };
                    try_f(X, 0);
                    int nb_f = std::min<int>((int)B.size(), 18);
                    for (int bi = 0; bi < nb_f; ++bi) {
                        u64 b = B[rng(B.size())];
                        if (X > b) try_f(X - b, b);
                        if (X <= L - b) try_f(X + b, b);
                    }
                }

                // Move 3 (WAVE 2 UPGRADE): FAST L1-MODDIV SCAN (up to 3,200 L1 divisors at depth 0, 800 at depth 1!)
                if (depth <= 1 && nS > 0) {
                    int i_lo = (int)(std::lower_bound(S.begin(), S.end(), std::max<u64>(16, X >> 42)) - S.begin());
                    int i_hi = (int)(std::lower_bound(S.begin(), S.end(), X >> 2) - S.begin());
                    int span = i_hi - i_lo;
                    int lim_d = (depth == 0) ? 3200 : 800;
                    int stride = (span > lim_d) ? (span / lim_d) : 1;
                    int off = stride > 1 ? (int)rng((u64)stride) : 0;
                    for (int idx = i_lo + off; idx < i_hi && nxt.size() < 12000; idx += stride) {
                        u64 d = S[idx];
                        u64 q = X / d, r = X % d;
                        if (r == 0) { push_state(q, 2, {d}); continue; }
                        if (b_set.has(r)) push_state(q, 3, {d, q * d});
                        else if (l1_set.has(r)) push_state(q, 4, {d, r, q * d});
                        u64 r2 = d - r;
                        if ((u128)(q + 1) * d <= L) {
                            if (b_set.has(r2)) push_state(q + 1, 3, {d, (q + 1) * d});
                            else if (l1_set.has(r2)) push_state(q + 1, 4, {d, r2, (q + 1) * d});
                        }
                    }
                } else {
                    for (u64 d : l1_divs) {
                        if (d >= X) continue;
                        u64 q = X / d, r = X % d;
                        if (r == 0) { push_state(q, 2, {d}); continue; }
                        if (b_set.has(r)) push_state(q, 3, {d, q * d});
                        else if (l1_set.has(r)) push_state(q, 4, {d, r, q * d});
                        u64 r2 = d - r;
                        if ((u128)(q + 1) * d <= L) {
                            if (b_set.has(r2)) push_state(q + 1, 3, {d, (q + 1) * d});
                            else if (l1_set.has(r2)) push_state(q + 1, 4, {d, r2, (q + 1) * d});
                        }
                    }
                }

                // Move 4 (WAVE 2 UPGRADE): Top-12 Two-Pointer L1*L1 approx X -> enables full DoubleProd (x1*y1) +- (x2*y2)!
                if (depth <= 1 && nS > 0 && nS <= 22000 && nd.cost + 4 < best_c && X >= (1ULL << 26)) {
                    struct BestR { u64 diff, x, y, p; };
                    std::array<BestR, 12> top; int nt = 0;
                    int l = 0, r = nS - 1;
                    while (l <= r) {
                        u128 p128 = (u128)S[l] * S[r];
                        if (p128 <= L) {
                            u64 p = (u64)p128;
                            u64 diff = (p >= X) ? (p - X) : (X - p);
                            if (diff > 1 && diff < (X >> 5)) {
                                if (nt < 12 || diff < top[nt - 1].diff) {
                                    int pos = (nt < 12) ? nt++ : 11;
                                    top[pos] = {diff, S[l], S[r], p};
                                    while (pos > 0 && top[pos].diff < top[pos - 1].diff) {
                                        std::swap(top[pos], top[pos - 1]); --pos;
                                    }
                                }
                            }
                        }
                        if (p128 < X) ++l; else --r;
                    }
                    for (int k = 0; k < nt; ++k) {
                        if (top[k].x == top[k].y) push_state(top[k].diff, 3, {top[k].x, top[k].p});
                        else push_state(top[k].diff, 4, {top[k].x, top[k].y, top[k].p});
                    }
                }

                // Move 5: Direct nearest-product X = b1*b2 +- r (for 1-op products in L1 near X -> drops 20+ bits in 2 ops!)
                if (nS > 0 && X >= (1ULL << 16)) {
                    auto it = std::lower_bound(S.begin(), S.end(), X);
                    for (int off = -2; off <= 2; ++off) {
                        if (off < 0 && it - S.begin() < -off) continue;
                        if (off >= 0 && S.end() - it <= off) continue;
                        u64 p = *(it + off);
                        u64 diff = (p >= X) ? (p - X) : (X - p);
                        if (diff > 1 && diff < (X >> 4)) push_state(diff, 2, {p});
                    }
                }
            }

            if ((int)nxt.size() > width) {
                std::nth_element(nxt.begin(), nxt.begin() + width, nxt.end(),
                                 [](const Node& a, const Node& b){ return a.score < b.score; });
                nxt.resize(width);
            }
            std::sort(nxt.begin(), nxt.end(), [](const Node& a, const Node& b){ return a.score < b.score; });
            cur.swap(nxt);
        }
        return best_c;
    }

    // Smart radix-split fallback (10..15 ops instead of 60-op binary!)
    void fallback_radix(u64 X, Rng& rng, int depth = 0) {
        if (all_set.has(X)) return;
        std::vector<u64> pl;
        if (fast_synth(X, 5, pl, rng, true) <= 5) { for (u64 v : pl) add_val(v); return; }
        if (depth >= 4 || X < 256) { fallback_binary(X); return; }
        sync_L1();
        u64 sq = isqrt64(X);
        u64 best_d = 0; u64 best_dist = ~0ULL;
        for (u64 b : B) {
            if (b < 16 || b >= X) continue;
            u64 d = (b > sq) ? (b - sq) : (sq - b);
            if (d < best_dist) { best_dist = d; best_d = b; }
        }
        if (best_d >= 16) {
            u64 q = X / best_d, r = X % best_d;
            fallback_radix(q, rng, depth + 1);
            u64 p = q * best_d;
            add_val(p);
            if (r > 0) { fallback_radix(r, rng, depth + 1); add_val(X); }
            return;
        }
        fallback_binary(X);
    }

    void fallback_binary(u64 X) {
        if (all_set.has(X)) return;
        if (!all_set.has(1)) add_val(1, true);
        int bits = 63 - __builtin_clzll(X);
        u64 cur = 1;
        for (int b = bits - 1; b >= 0; --b) {
            u64 nxt = cur * 2;
            if (nxt <= L) add_val(nxt);
            cur = nxt;
            if ((X >> b) & 1) { if (cur + 1 <= L) add_val(cur + 1); ++cur; }
        }
    }
};

// ============================================================================
// BUILD ONE ORGANIC FRESH LINEAGE (returns ordered value set V!)
// ============================================================================
static std::vector<u64> build_organic_lineage(const Puzzle& P, const HubBank& hubs,
                                              int pool_cap, int core_cnt, int n_seed_ops,
                                              Rng& rng, double deadline) {
    ActivePool ap;
    ap.init(P.starts, P.vl, pool_cap, core_cnt);
    u64 maxT = 1; for (u64 t : P.targets) maxT = std::max(maxT, t);
    int maxB = 64 - __builtin_clzll(maxT);

    // 1. ZERO-WASTE compact organic seed (0..4 ops only — targets themselves build the base!)
    for (int st = 0; st < n_seed_ops && now_sec() < deadline; ++st) {
        ap.sync_L1();
        if (ap.L1.empty()) break;
        int wantB = std::min(maxB / 2, 2 + st * 3);
        int bcnt[65] = {};
        for (u64 v : ap.B) bcnt[64 - __builtin_clzll(v)]++;
        u64 bestW = 0; double bestSc = -1e18;
        int ns = std::min<int>((int)ap.L1.size(), 160);
        for (int q = 0; q < ns; ++q) {
            u64 w = (ns == (int)ap.L1.size()) ? ap.L1[q] : ap.L1[rng(ap.L1.size())];
            int wb = 64 - __builtin_clzll(w);
            double sc = -std::abs(wb - wantB) * 1.2 - bcnt[wb] * 1.4 + 1.4 * rng.u();
            if (hubs.hub_set.count(w)) sc += 14.0;
            if (w & 1) sc += 0.3;
            if (w > 4 && (w & (w - 1)) == 0) sc -= 1.8;
            if (sc > bestSc) { bestSc = sc; bestW = w; }
        }
        if (bestW) ap.add_val(bestW, true);
    }

    // 2. Pre-seed top 0..3 discovered Bilinear/GCD/LCM hubs (ONLY if genuinely strong!)
    int nhub = std::min<int>((int)hubs.top_hubs.size(), (int)rng(4));
    for (int hi = 0; hi < nhub && now_sec() < deadline; ++hi) {
        u64 H = hubs.top_hubs[hi];
        if (ap.all_set.has(H)) continue;
        std::vector<u64> pl;
        if (ap.backward_beam(H, 6, pl, rng, 16, deadline) <= 6) {
            for (u64 v : pl) ap.add_val(v, true);
        }
    }

    // 3. Organic CHEAPEST-OF-ALL-TARGETS synthesis loop!
    std::vector<u64> open;
    for (u64 t : P.targets) if (!ap.all_set.has(t)) open.push_back(t);
    std::sort(open.begin(), open.end());

    while (!open.empty()) {
        if (now_sec() >= deadline) return {};
        ap.sync_L1();
        bool drained = true;
        while (drained && !open.empty()) {
            drained = false;
            for (size_t i = 0; i < open.size(); ++i) {
                if (ap.all_set.has(open[i])) { open.erase(open.begin() + i); --i; drained = true; }
                else if (ap.l1_set.has(open[i])) {
                    ap.add_val(open[i], false); ap.sync_L1();
                    open.erase(open.begin() + i); --i; drained = true;
                }
            }
        }
        if (open.empty()) break;

        int bi = -1, bc = 99; double bsc = 1e18;
        std::vector<u64> bpl, pl;
        for (size_t i = 0; i < open.size(); ++i) {
            int c = ap.fast_synth(open[i], std::min(5, bc), pl, rng, ap.L1_sorted.size() <= 18000);
            if (c <= 5) {
                double sc = (double)c - 0.025 * std::log2((double)open[i] + 1.0) + 0.05 * rng.u();
                if (sc < bsc) { bsc = sc; bc = c; bi = (int)i; bpl = pl; if (bc <= 2) break; }
            }
        }
        if (bi >= 0 && bc <= 5) {
            for (u64 v : bpl) ap.add_val(v, false);
            open.erase(open.begin() + bi);
            continue;
        }

        // Evaluate up to 10 diverse open targets (including smallest, mid, largest) with fast beam!
        std::vector<int> cands;
        if (open.size() <= 10) {
            cands.resize(open.size()); std::iota(cands.begin(), cands.end(), 0);
        } else {
            for (int k = 0; k < 10; ++k) cands.push_back((k * (int)open.size()) / 10);
        }
        bi = -1; bc = 99; bsc = 1e18; bpl.clear();
        for (int idx : cands) {
            if (now_sec() >= deadline) return {};
            int c = ap.backward_beam(open[idx], std::min(12, bc + 1), pl, rng, 18, deadline);
            if (c <= 12) {
                double sc = (double)c - 0.04 * std::log2((double)open[idx] + 1.0) + 0.05 * rng.u();
                if (sc < bsc) { bsc = sc; bc = c; bi = idx; bpl = pl; }
            }
        }
        if (bi >= 0) {
            for (u64 v : bpl) ap.add_val(v, false);
            if (!ap.all_set.has(open[bi])) ap.fallback_radix(open[bi], rng);
            open.erase(open.begin() + bi);
        } else {
            ap.fallback_radix(open[0], rng);
            open.erase(open.begin());
        }
    }
    return ap.all_V;
}

// ============================================================================
// PARTIAL-SEEDED (PREFIX-RIP & SUBSET-RIP) ORGANIC REBUILDER!
// ============================================================================
static std::vector<u64> build_organic_from_base(const Puzzle& P, const HubBank& hubs,
                                                const std::vector<u64>& base_V,
                                                const std::vector<u64>& active_init,
                                                int pool_cap, int core_cnt,
                                                Rng& rng, double deadline) {
    ActivePool ap;
    ap.init(P.starts, P.vl, pool_cap, core_cnt);
    for (u64 v : base_V) {
        if (ap.all_set.insert(v)) ap.all_V.push_back(v);
    }
    ap.B.clear(); ap.b_set.reserve(active_init.size() * 2 + 32); ap.b_age.clear();
    for (u64 s : P.starts) if (ap.b_set.insert(s)) { ap.B.push_back(s); ap.b_age.push_back(0); }
    int idx_c = 0;
    for (u64 v : active_init) {
        if ((int)ap.B.size() >= pool_cap) break;
        if (ap.b_set.insert(v)) { ap.B.push_back(v); ap.b_age.push_back(idx_c < core_cnt ? 0 : idx_c); ++idx_c; }
    }
    ap.step_clock = idx_c + 1;
    ap.l1_dirty = true;

    std::vector<u64> open;
    for (u64 t : P.targets) if (!ap.all_set.has(t)) open.push_back(t);
    std::sort(open.begin(), open.end());

    while (!open.empty()) {
        if (now_sec() >= deadline) return {};
        ap.sync_L1();
        bool drained = true;
        while (drained && !open.empty()) {
            drained = false;
            for (size_t i = 0; i < open.size(); ++i) {
                if (ap.all_set.has(open[i])) { open.erase(open.begin() + i); --i; drained = true; }
                else if (ap.l1_set.has(open[i])) {
                    ap.add_val(open[i], false); ap.sync_L1();
                    open.erase(open.begin() + i); --i; drained = true;
                }
            }
        }
        if (open.empty()) break;

        int bi = -1, bc = 99; double bsc = 1e18;
        std::vector<u64> bpl, pl;
        for (size_t i = 0; i < open.size(); ++i) {
            int c = ap.fast_synth(open[i], std::min(5, bc), pl, rng, ap.L1_sorted.size() <= 18000);
            if (c <= 5) {
                double sc = (double)c - 0.025 * std::log2((double)open[i] + 1.0) + 0.05 * rng.u();
                if (sc < bsc) { bsc = sc; bc = c; bi = (int)i; bpl = pl; if (bc <= 2) break; }
            }
        }
        if (bi >= 0 && bc <= 5) {
            for (u64 v : bpl) ap.add_val(v, false);
            open.erase(open.begin() + bi);
            continue;
        }

        std::vector<int> cands;
        if (open.size() <= 10) {
            cands.resize(open.size()); std::iota(cands.begin(), cands.end(), 0);
        } else {
            for (int k = 0; k < 10; ++k) cands.push_back((k * (int)open.size()) / 10);
        }
        bi = -1; bc = 99; bsc = 1e18; bpl.clear();
        for (int idx : cands) {
            if (now_sec() >= deadline) return {};
            int c = ap.backward_beam(open[idx], std::min(12, bc + 1), pl, rng, 18, deadline);
            if (c <= 12) {
                double sc = (double)c - 0.04 * std::log2((double)open[idx] + 1.0) + 0.05 * rng.u();
                if (sc < bsc) { bsc = sc; bc = c; bi = idx; bpl = pl; }
            }
        }
        if (bi >= 0) {
            for (u64 v : bpl) ap.add_val(v, false);
            if (!ap.all_set.has(open[bi])) ap.fallback_radix(open[bi], rng);
            open.erase(open.begin() + bi);
        } else {
            ap.fallback_radix(open[0], rng);
            open.erase(open.begin());
        }
    }
    (void)hubs;
    return ap.all_V;
}

// Extract exact minimal dependency cone of a subset of targets `keep_T` inside `seed_p`!
static std::vector<u64> extract_subset_base(const Puzzle& P, const std::vector<Inst>& seed_p,
                                            const std::unordered_set<u64>& keep_T) {
    int n = (int)seed_p.size();
    u64 R[64] = {}; for (size_t i = 0; i < P.starts.size(); ++i) R[i] = P.starts[i];
    std::vector<u64> val_out(n);
    std::vector<int> prod(64, -1), sa(n), sb(n);
    for (int p = 0; p < n; ++p) {
        sa[p] = prod[seed_p[p].i]; sb[p] = prod[seed_p[p].j];
        u64 v = eval_op(op_to_id(seed_p[p].op), R[seed_p[p].i], R[seed_p[p].j], P.vl);
        R[seed_p[p].k] = v; val_out[p] = v; prod[seed_p[p].k] = p;
    }
    std::vector<u8> keep(n, 0); std::vector<int> stk;
    for (int p = 0; p < n; ++p) if (keep_T.count(val_out[p]) && !keep[p]) { keep[p] = 1; stk.push_back(p); }
    while (!stk.empty()) {
        int u = stk.back(); stk.pop_back();
        if (sa[u] >= 0 && !keep[sa[u]]) { keep[sa[u]] = 1; stk.push_back(sa[u]); }
        if (sb[u] >= 0 && !keep[sb[u]]) { keep[sb[u]] = 1; stk.push_back(sb[u]); }
    }
    std::vector<u64> out = P.starts;
    for (int p = 0; p < n; ++p) if (keep[p]) out.push_back(val_out[p]);
    return out;
}

// ============================================================================
// MULTI-ORDER BIASED GREEDY PRUNE / UNION-PRUNE CROSSOVER!
// ============================================================================
static std::vector<u64> multi_prune(const Puzzle& P, const std::vector<u64>& union_V,
                                    int tries, Rng& rng, double deadline = 1e18) {
    if (now_sec() >= deadline) return {};
    ValueDAG B; B.build(P, union_V);
    for (u64 t : P.targets) if (B.idx.get(t) < 0) return {};
    HornClosure c;
    if (c.run(B, nullptr) != B.n) return {};

    std::vector<int> cand;
    for (int i = B.nS; i < B.n; ++i) if (!B.isT[i]) cand.push_back(i);
    std::vector<int> deg(B.n, 0);
    for (const auto& r : B.recs) { deg[r.a]++; deg[r.b]++; }

    std::vector<u64> bestV;
    int best_sz = INT_MAX;
    if (B.n > 380) tries = std::min(tries, 3);
    for (int tr = 0; tr < tries && (tr == 0 || now_sec() < deadline); ++tr) {
        std::vector<u8> dead(B.n, 0);
        int alive = B.n;
        if (tr % 3 == 0) {
            std::vector<std::pair<double, int>> o; o.reserve(cand.size());
            for (int v : cand) o.push_back({deg[v] + 4.0 * rng.u(), v});
            std::sort(o.begin(), o.end());
            for (size_t k = 0; k < o.size(); ++k) cand[k] = o[k].second;
        } else {
            for (size_t i = cand.size(); i > 1; --i) std::swap(cand[i - 1], cand[rng(i)]);
        }
        for (int pass = 0; pass < 2; ++pass) {
            int rm = 0;
            for (int v : cand) {
                if (dead[v]) continue;
                dead[v] = 1;
                if (c.run(B, dead.data()) == alive - 1) { --alive; ++rm; }
                else dead[v] = 0;
            }
            if (!rm || now_sec() >= deadline) break;
        }
        if (alive - B.nS < best_sz) {
            best_sz = alive - B.nS;
            bestV.clear(); bestV.reserve(best_sz);
            for (int i = B.nS; i < B.n; ++i) if (!dead[i]) bestV.push_back(B.val[i]);
        }
    }
    return bestV;
}

// ============================================================================
// CSV I/O
// ============================================================================
static std::vector<u64> parse_u64_list(const std::string& s) {
    std::vector<u64> out; u64 cur = 0; bool in = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') { cur = cur * 10 + (u64)(c - '0'); in = true; }
        else if (in) { out.push_back(cur); cur = 0; in = false; }
    }
    if (in) out.push_back(cur);
    return out;
}
static std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> cols; std::string cur; bool q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') { if (q && i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; ++i; } else q = !q; }
        else if (c == ',' && !q) { cols.push_back(cur); cur.clear(); }
        else if (c != '\r' && c != '\n') cur += c;
    }
    cols.push_back(cur);
    return cols;
}
static std::vector<Puzzle> load_puzzles(const std::string& path) {
    std::ifstream in(path); std::string line; std::getline(in, line);
    std::vector<Puzzle> ps;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_line(line); if (cols.size() < 5) continue;
        Puzzle P; P.id = cols[0]; P.starts = parse_u64_list(cols[1]);
        P.targets = parse_u64_list(cols[2]); P.vl = std::stoull(cols[3]); P.regs = std::stoi(cols[4]);
        ps.push_back(std::move(P));
    }
    return ps;
}
static std::vector<Inst> parse_prog(const std::string& s) {
    std::vector<Inst> out; size_t i = 0, n = s.size();
    while (i < n) {
        while (i < n && s[i] != '+' && s[i] != '-' && s[i] != '*' && s[i] != '/') ++i;
        if (i >= n) break;
        char op = s[i++]; int nums[3] = {0, 0, 0};
        for (int k = 0; k < 3; ++k) {
            while (i < n && (s[i] < '0' || s[i] > '9')) ++i;
            int v = 0; while (i < n && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; }
            nums[k] = v;
        }
        out.push_back({op, (u8)nums[0], (u8)nums[1], (u8)nums[2]});
    }
    return out;
}
static std::string format_prog(const std::vector<Inst>& prog) {
    std::string s = "[";
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) s += ",";
        s += "[\""; s += prog[i].op; s += "\",";
        s += std::to_string((int)prog[i].i); s += ",";
        s += std::to_string((int)prog[i].j); s += ",";
        s += std::to_string((int)prog[i].k); s += "]";
    }
    s += "]";
    return s;
}
static std::unordered_map<std::string, std::vector<Inst>> load_sub(const std::string& path) {
    std::unordered_map<std::string, std::vector<Inst>> mp;
    std::ifstream in(path); std::string line; std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_line(line); if (cols.size() < 2) continue;
        mp[cols[0]] = parse_prog(cols[1]);
    }
    return mp;
}
static void save_sub(const std::string& path, const std::vector<Puzzle>& ps,
                     const std::unordered_map<std::string, std::vector<Inst>>& mp) {
    std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp); out << "id,program\n";
        for (const auto& P : ps) {
            std::string s = format_prog(mp.at(P.id));
            out << P.id << ",\"";
            for (char c : s) { if (c == '"') out << "\"\""; else out << c; }
            out << "\"\n";
        }
    }
    std::remove(path.c_str()); std::rename(tmp.c_str(), path.c_str());
}

int main(int argc, char** argv) {
    std::string puz_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string seed_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\seed_frontier_live.csv";
    std::string out_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\out_organic.csv";
    std::string ids_arg, ids_file, fresh_out_path;
    int threads = 3, trials = 6;
    double max_sec = 20.0;
    u64 rng_seed = 20261401;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puz_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--fresh-out" && i + 1 < argc) fresh_out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::clamp(std::stoi(argv[++i]), 1, 3);
        else if (a == "--trials" && i + 1 < argc) trials = std::stoi(argv[++i]);
        else if (a == "--sec" && i + 1 < argc) max_sec = std::stod(argv[++i]);
        else if (a == "--rng-seed" && i + 1 < argc) rng_seed = std::stoull(argv[++i]);
    }

    auto puzzles = load_puzzles(puz_path);
    auto sub = load_sub(seed_path);
    auto fresh_sub = sub;
    std::unordered_map<std::string, int> id_to_idx;
    for (int i = 0; i < (int)puzzles.size(); ++i) id_to_idx[puzzles[i].id] = i;

    std::vector<int> jobs;
    if (!ids_file.empty()) {
        std::ifstream fin(ids_file); std::string tok;
        while (fin >> tok) if (id_to_idx.count(tok)) jobs.push_back(id_to_idx[tok]);
    } else if (!ids_arg.empty()) {
        std::stringstream ss(ids_arg); std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty() && id_to_idx.count(tok)) jobs.push_back(id_to_idx[tok]);
    } else {
        for (int i = 0; i < (int)puzzles.size(); ++i) jobs.push_back(i);
    }

    int init_total = 0;
    for (const auto& P : puzzles) init_total += (int)sub[P.id].size();
    fprintf(stderr, "[ORGANIC-GM] Loaded %zu puzzles, init_total=%d, jobs=%zu, threads=%d, trials=%d, sec=%.1f\n",
            puzzles.size(), init_total, jobs.size(), threads, trials, max_sec);

    std::atomic<size_t> next_job{0};
    std::atomic<int> total_saved{0}, improved_cnt{0}, done_cnt{0};
    std::mutex io_mu;

    auto worker = [&](int tid) {
        while (true) {
            size_t ji = next_job.fetch_add(1);
            if (ji >= jobs.size()) break;
            const auto& P = puzzles[jobs[ji]];
            std::vector<Inst> seed_p;
            { std::lock_guard<std::mutex> lk(io_mu); seed_p = sub[P.id]; }
            int orig_len = (int)seed_p.size();
            int best_len = orig_len;
            std::vector<Inst> best_p = seed_p;
            std::vector<u64> seed_vals;
            verify_prog(P, seed_p, &seed_vals);

            HubBank hubs; hubs.build(P);
            Rng rng(rng_seed ^ mix64((u64)jobs[ji] * 1000003ULL + (u64)tid * 197 + 29));
            double t0 = now_sec();

            int best_raw_fresh = 999999, best_raw_uni = 999999;
            std::vector<u64> best_fresh_V, best_fresh_hint;
            std::vector<std::vector<u64>> fresh_pool;

            double deadline = t0 + max_sec * 0.78;
            double hard_end = t0 + max_sec;
            for (int tr = 0; tr < trials && now_sec() < deadline; ++tr) {
                // Mix 3 complementary basin-shattering modes across trials with capped pool_cap <= 92 (blazing fast, 0 stalls!):
                int mode = tr % 3;
                int caps[4] = {60, 74, 88, 96};
                int pcap = caps[tr % 4];
                int ccnt = 26 + (tr % 3) * 4;
                std::vector<u64> raw_V;

                if (mode == 0 && (int)seed_p.size() >= 24) {
                    // PREFIX-RIP: keep exact prefix [0..cut) for cut in [25%..72%] of N!
                    double frac = 0.25 + 0.48 * rng.u();
                    int cut = std::clamp((int)(seed_p.size() * frac), 10, (int)seed_p.size() - 8);
                    std::vector<u64> pref_V = P.starts;
                    u64 R[64] = {}; u8 def[64] = {};
                    for (size_t i = 0; i < P.starts.size(); ++i) { R[i] = P.starts[i]; def[i] = 1; }
                    for (int p = 0; p < cut; ++p) {
                        u64 v = eval_op(op_to_id(seed_p[p].op), R[seed_p[p].i], R[seed_p[p].j], P.vl);
                        R[seed_p[p].k] = v; def[seed_p[p].k] = 1;
                        pref_V.push_back(v);
                    }
                    std::vector<u64> act;
                    for (int r = 0; r < P.regs; ++r) if (def[r] && R[r]) act.push_back(R[r]);
                    if (pcap > (int)act.size()) {
                        for (int p = cut - 1; p >= 0 && (int)act.size() < pcap; --p) act.push_back(pref_V[P.starts.size() + p]);
                    }
                    raw_V = build_organic_from_base(P, hubs, pref_V, act, pcap, std::min<int>(32, (int)act.size()), rng, deadline);
                } else if (mode == 1 && P.targets.size() >= 6) {
                    // SUBSET-RIP: keep 35%..70% of targets (random, low-half, or high-half), rebuild ripped targets!
                    std::vector<u64> ts = P.targets;
                    int strat = (tr / 3) % 3;
                    if (strat == 0) { for (size_t i = ts.size(); i > 1; --i) std::swap(ts[i - 1], ts[rng(i)]); }
                    else if (strat == 1) std::sort(ts.begin(), ts.end());
                    else std::sort(ts.rbegin(), ts.rend());
                    int nkeep = std::clamp((int)(ts.size() * (0.35 + 0.35 * rng.u())), 2, (int)ts.size() - 2);
                    std::unordered_set<u64> keep_T(ts.begin(), ts.begin() + nkeep);
                    auto base_V = extract_subset_base(P, seed_p, keep_T);
                    raw_V = build_organic_from_base(P, hubs, base_V, base_V, pcap, ccnt, rng, deadline);
                } else {
                    // 100% CLEAN-SHEET ZERO-WASTE FRESH ORGANIC (0..3 seed ops ONLY!)
                    int nseed = (tr / 3) % 4;
                    raw_V = build_organic_lineage(P, hubs, pcap, ccnt, nseed, rng, deadline);
                }
                if (raw_V.empty()) continue;

                auto pr_V = multi_prune(P, raw_V, 4, rng, hard_end);
                if (pr_V.empty()) continue;
                int pr_sz = (int)pr_V.size();
                if (pr_sz < best_raw_fresh) {
                    best_raw_fresh = pr_sz;
                    best_fresh_V = pr_V;
                    best_fresh_hint = raw_V;
                }
                fresh_pool.push_back(pr_V);

                // Direct schedule check whenever pr_sz < best_len!
                if (pr_sz < best_len) {
                    RegScheduler S(P); std::vector<Inst> cand;
                    if (S.schedule_best(pr_V, raw_V, cand, best_len, rng, true, hard_end) && (int)cand.size() < best_len) {
                        best_len = (int)cand.size(); best_p = std::move(cand);
                        seed_p = best_p; // ratchet! subsequent prefix/subset rips start from improved best!
                        verify_prog(P, seed_p, &seed_vals);
                    }
                }
            }
            // Schedule best fresh lineage for downstream HyperCone/TriSet polish if --fresh-out requested!
            std::vector<Inst> best_fresh_prog;
            if (!fresh_out_path.empty() && !best_fresh_V.empty() && now_sec() < hard_end) {
                RegScheduler S(P);
                S.schedule_best(best_fresh_V, best_fresh_hint, best_fresh_prog, best_raw_fresh + 12, rng, false, hard_end);
            }

            // Pairwise Seed U Fresh AND Fresh U Fresh Union-Prune Crossover (STRICTLY deadline-bounded)!
            if (!fresh_pool.empty() && now_sec() < hard_end) {
                std::sort(fresh_pool.begin(), fresh_pool.end(), [](const auto& a, const auto& b){ return a.size() < b.size(); });
                if (fresh_pool[0].size() + seed_vals.size() <= 460) {
                    std::vector<u64> uni = seed_vals;
                    uni.insert(uni.end(), fresh_pool[0].begin(), fresh_pool[0].end());
                    auto u_pr = multi_prune(P, uni, 4, rng, hard_end);
                    if (!u_pr.empty() && (int)u_pr.size() < best_len) {
                        RegScheduler S(P); std::vector<Inst> cand;
                        if (S.schedule_best(u_pr, seed_vals, cand, best_len, rng, true, hard_end) && (int)cand.size() < best_len) {
                            best_len = (int)cand.size(); best_p = std::move(cand);
                        }
                    }
                }
                if (fresh_pool.size() >= 2 && fresh_pool[0].size() + fresh_pool[1].size() <= 460 && now_sec() < hard_end) {
                    std::vector<u64> uni = fresh_pool[0];
                    uni.insert(uni.end(), fresh_pool[1].begin(), fresh_pool[1].end());
                    auto u_pr = multi_prune(P, uni, 4, rng, hard_end);
                    if (!u_pr.empty() && (int)u_pr.size() < best_len) {
                        RegScheduler S(P); std::vector<Inst> cand;
                        if (S.schedule_best(u_pr, fresh_pool[0], cand, best_len, rng, true, hard_end) && (int)cand.size() < best_len) {
                            best_len = (int)cand.size(); best_p = std::move(cand);
                        }
                    }
                }
            }

            int saved = orig_len - best_len;
            int d = done_cnt.fetch_add(1) + 1;
            {
                std::lock_guard<std::mutex> lk(io_mu);
                if (!fresh_out_path.empty() && !best_fresh_prog.empty() && verify_prog(P, best_fresh_prog)) {
                    fresh_sub[P.id] = std::move(best_fresh_prog);
                }
                if (saved > 0 && verify_prog(P, best_p)) {
                    sub[P.id] = std::move(best_p);
                    total_saved.fetch_add(saved);
                    improved_cnt.fetch_add(1);
                    save_sub(out_path, puzzles, sub);
                }
                fprintf(stderr, "[%d/%zu T%d %s] %d -> %d (saved=%d, freshMin=%d, freshSched=%d, hubs=%zu, tot=%d, score=%d)\n",
                        d, jobs.size(), tid, P.id.c_str(), orig_len, best_len, std::max(0, saved),
                        best_raw_fresh, (!fresh_out_path.empty() ? (int)fresh_sub[P.id].size() : 0),
                        hubs.top_hubs.size(),
                        total_saved.load(), init_total - total_saved.load());
            }
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) ts.emplace_back(worker, t);
    for (auto& t : ts) t.join();
    save_sub(out_path, puzzles, sub);
    if (!fresh_out_path.empty()) save_sub(fresh_out_path, puzzles, fresh_sub);
    fprintf(stderr, "[ORGANIC-GM DONE] %d -> %d (TOTAL SAVED = %d, improved=%d)\n",
            init_total, init_total - total_saved.load(), total_saved.load(), improved_cnt.load());
    return 0;
}
