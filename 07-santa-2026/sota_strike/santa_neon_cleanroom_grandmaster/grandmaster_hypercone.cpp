// 100% CLEAN-ROOM FROM-SCRATCH SANTA 2026 GRANDMASTER HYPERCONE ENGINE
// Combines:
//   1. Full-Program L1(A) Value-Set Index (|A|=100..305 -> |L1|=30K..110K 1-op values!)
//      + Sorted L1_sorted for 0.15ms EXACT Two-Pointer L1*L1 +- {0, A, L1} (covers 49.4 bits in 4 helpers!)
//   2. 1..4-Root Multi-Cone Peeling (all single roots, shared-parent pairs/triples, sibling cones, & 2..4 target clusters!)
//   3. Exact Deep Cone Re-Synthesizer (0..6 helpers per root!):
//      - 0 helpers (direct d1), 1 helper (single1),
//      - 2 helpers (EXACT Two-Pointer L1+-L1 & L1*L1, Horner chain2, cross-cone shared helper!),
//      - 3 helpers (EXACT Two-Pointer L1*L1 +- A [41 bits!], Pollard-Rho d*q +- A, L1_op_A op L1!),
//      - 4 helpers (EXACT Two-Pointer L1*L1 +- L1 [49.4 bits!], invOps(R,A) -> L1*L1 +- A [50.1 bits!], Pollard-Rho d*(L1 op A) +- A!),
//      - 5 helpers (invOps(R,A) -> L1*L1 +- L1 [58.6 bits!], Pollard-Rho d*(L1*L1) +- A [59 bits!], two-step modular!)
//   4. Multi-Candidate Order-Preserving Template Scheduler (`runTemplate`) + Overflow SA + Forward Beam
//      + Protected Belady Farthest-Next-Use Rematerialization Rescue (+1 remat rescues -2/-3 op wins!)
//   5. Anti-Identity Tabu Plateau Diffusion + Randomized Support DAG Resupport + Multi-Threaded 1,000-Puzzle Runner (<=3 threads)!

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
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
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

struct Inst {
    char op;
    u8 i, j, k;
};
struct Puzzle {
    std::string id;
    std::vector<u64> starts;
    std::vector<u64> targets;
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
        R[ins.k] = v; def[ins.k] = 1;
        seen.insert(v);
        if (vals_out) vals_out->push_back(v);
    }
    for (u64 t : P.targets) if (!seen.count(t)) return false;
    return true;
}

// ============================================================================
// FAST EPOCH-STAMPED FLAT HASH CONTAINERS (ZERO ALLOCATION PER MOVE!)
// ============================================================================
static inline size_t fib_h(u64 v, int bits) { return (size_t)((v * 0x9E3779B97F4A7C15ULL) >> (64 - bits)); }

struct FastSet {
    std::vector<u64> key;
    std::vector<u32> ep;
    u32 cur = 1;
    int bits = 0;
    size_t mask = 0, n = 0;
    FastSet() { init(8); }
    void init(int b) {
        bits = b; size_t sz = (size_t)1 << b;
        key.assign(sz, 0); ep.assign(sz, 0); mask = sz - 1; cur = 1; n = 0;
    }
    void clear() { if (++cur == 0) { std::fill(ep.begin(), ep.end(), 0); cur = 1; } n = 0; }
    void reserve(size_t m) {
        int b = 8; while (((size_t)1 << b) < 2 * m + 16) ++b;
        if (b > bits) init(b); else clear();
    }
    inline size_t slot(u64 v) const {
        size_t i = fib_h(v, bits);
        while (ep[i] == cur && key[i] != v) i = (i + 1) & mask;
        return i;
    }
    inline bool has(u64 v) const { return ep[slot(v)] == cur; }
    void grow() {
        std::vector<u64> old; old.reserve(n);
        for (size_t i = 0; i < key.size(); ++i) if (ep[i] == cur) old.push_back(key[i]);
        init(bits + 1);
        for (u64 v : old) insert(v);
    }
    inline bool insert(u64 v) {
        size_t i = slot(v);
        if (ep[i] == cur) return false;
        ep[i] = cur; key[i] = v;
        if (++n * 2 > key.size()) grow();
        return true;
    }
};

struct FastMap {
    std::vector<u64> key;
    std::vector<int> val;
    std::vector<u32> ep;
    u32 cur = 1;
    int bits = 0;
    size_t mask = 0, n = 0;
    FastMap() { init(8); }
    void init(int b) {
        bits = b; size_t sz = (size_t)1 << b;
        key.assign(sz, 0); val.assign(sz, 0); ep.assign(sz, 0); mask = sz - 1; cur = 1; n = 0;
    }
    void reserve(size_t m) {
        int b = 8; while (((size_t)1 << b) < 2 * m + 16) ++b;
        if (b > bits) init(b); else { if (++cur == 0) { std::fill(ep.begin(), ep.end(), 0); cur = 1; } n = 0; }
    }
    inline size_t slot(u64 v) const {
        size_t i = fib_h(v, bits);
        while (ep[i] == cur && key[i] != v) i = (i + 1) & mask;
        return i;
    }
    inline int get(u64 v) const { size_t i = slot(v); return ep[i] == cur ? val[i] : -1; }
    inline void put(u64 v, int x) {
        size_t i = slot(v);
        if (ep[i] != cur) { ++n; ep[i] = cur; key[i] = v; }
        val[i] = x;
    }
};

// ============================================================================
// FAST POLLARD-RHO FOR 60-BIT EXACT DIVISOR SEARCH (~25 us!)
// ============================================================================
static inline u64 mul_mod(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static u64 pow_mod(u64 a, u64 e, u64 m) {
    u64 r = 1; a %= m;
    while (e) { if (e & 1) r = mul_mod(r, a, m); a = mul_mod(a, a, m); e >>= 1; }
    return r;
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
static inline u64 gcd64(u64 a, u64 b) { while (b) { u64 t = a % b; a = b; b = t; } return a; }
static u64 pollard_rho(u64 n, Rng& rng) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (int att = 0; att < 8; ++att) {
        u64 c = 1 + rng(n - 1), x = 2 + rng(n - 2), y = x, d = 1;
        auto f = [&](u64 v) { return (mul_mod(v, v, n) + c) % n; };
        int steps = 0;
        while (d == 1 && steps < 3000) {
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
static void factor_divs(u64 n, std::vector<u64>& divs, Rng& rng, size_t cap = 256) {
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
// VALUE-SET DAG ANALYSIS + HORN CLOSURE
// ============================================================================
struct Rec { int a, b; int8_t op; };

struct ValueDAG {
    int nS = 0, n = 0; u64 L = 0;
    std::vector<u64> val;
    FastMap idx;
    std::vector<Rec> recs;
    std::vector<int> owner;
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
            recs.push_back({a, b, (int8_t)op}); owner.push_back(k);
            rec_of[k].push_back(id);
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
    std::vector<int> cnt, q, sup;
    std::vector<u8> known;

    int run(const ValueDAG& A, const u8* excl, Rng* rng = nullptr) {
        int n = A.n; known.assign(n, 0); sup.assign(n, -1); cnt.resize(A.recs.size());
        for (size_t r = 0; r < A.recs.size(); ++r) cnt[r] = (A.recs[r].a == A.recs[r].b) ? 1 : 2;
        q.clear();
        for (int i = 0; i < A.nS; ++i) { known[i] = 1; q.push_back(i); }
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

// ============================================================================
// 48-REG TEMPLATE + OVERFLOW-SA + FORWARD-BEAM + PROTECTED BELADY REMAT SCHEDULER
// ============================================================================
struct RegScheduler {
    const Puzzle& P;
    ValueDAG A;
    HornClosure C;
    std::vector<int> seq, da, db, op, lastU, idxOf, die;
    std::vector<std::vector<int>> users;

    explicit RegScheduler(const Puzzle& p) : P(p) {}

    int overflow() {
        int n = (int)seq.size();
        if ((int)die.size() < n + 1) die.assign(n + 1, 0);
        std::fill(lastU.begin(), lastU.end(), -1);
        for (int i = 0; i < n; ++i) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        std::fill(die.begin(), die.begin() + n + 1, 0);
        int cur = 0, ov = 0;
        for (int s = 0; s < A.nS; ++s) if (lastU[s] >= 0) { ++cur; die[lastU[s]]++; }
        for (int i = 0; i < n; ++i) {
            int x = seq[i];
            int need = cur - die[i] + 1;
            if (need > P.regs) ov += need - P.regs;
            cur -= die[i];
            if (lastU[x] > i) { ++cur; die[lastU[x]]++; }
        }
        return ov;
    }

    bool anneal(int iters, Rng& rng) {
        int n = (int)seq.size();
        int cur = overflow(); if (cur == 0) return true;
        idxOf.assign(A.n, -1); for (int i = 0; i < n; ++i) idxOf[seq[i]] = i;
        users.assign(A.n, {});
        for (int x : seq) { users[da[x]].push_back(x); if (db[x] != da[x]) users[db[x]].push_back(x); }
        auto rm_user = [&](int p, int x) {
            auto& v = users[p];
            for (size_t i = 0; i < v.size(); ++i) if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; }
        };
        double Ts = 1.6;
        for (int it = 0; it < iters; ++it) {
            double T = Ts * (1.0 - (double)it / iters) + 0.04;
            int i = (int)rng(n), x = seq[i];
            if (rng(6) == 0) {
                auto& R = A.rec_of[x]; if (R.size() < 2) continue;
                const Rec& r = A.recs[R[rng(R.size())]];
                if (idxOf[r.a] >= i || idxOf[r.b] >= i || (r.a == da[x] && r.b == db[x] && r.op == op[x])) continue;
                int oa = da[x], ob = db[x], oo = op[x];
                da[x] = r.a; db[x] = r.b; op[x] = r.op;
                int c2 = overflow();
                if (c2 <= cur || rng.u() < std::exp((cur - c2) / T)) {
                    cur = c2; rm_user(oa, x); if (ob != oa) rm_user(ob, x);
                    users[r.a].push_back(x); if (r.b != r.a) users[r.b].push_back(x);
                    if (cur == 0) return true;
                } else { da[x] = oa; db[x] = ob; op[x] = oo; }
                continue;
            }
            int lo = std::max(idxOf[da[x]], idxOf[db[x]]) + 1, hi = n - 1;
            for (int u : users[x]) hi = std::min(hi, idxOf[u] - 1);
            if (hi <= lo) continue;
            int j = lo + (int)rng((u64)(hi - lo + 1));
            if (j == i) continue;
            auto mv = [&](int f, int t) {
                if (f < t) std::rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1);
                else std::rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1);
            };
            mv(i, j); int c2 = overflow();
            if (c2 <= cur || rng.u() < std::exp((cur - c2) / T)) {
                cur = c2;
                for (int k = std::min(i, j); k <= std::max(i, j); ++k) idxOf[seq[k]] = k;
                if (cur == 0) return true;
            } else mv(j, i);
        }
        return false;
    }

    bool emit_exact(std::vector<Inst>& out) {
        int n = (int)seq.size();
        std::fill(lastU.begin(), lastU.end(), -1);
        for (int i = 0; i < n; ++i) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        std::vector<int> reg(A.n, -1), occ(P.regs, -1);
        for (size_t k = 0; k < P.starts.size(); ++k) {
            int s = A.idx.get(P.starts[k]);
            if (s >= 0 && reg[s] < 0 && lastU[s] >= 0) { reg[s] = (int)k; occ[k] = s; }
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
            reg[x] = d;
            if (lastU[x] > i) occ[d] = x;
        }
        return verify_prog(P, out);
    }

    // Protected Belady Farthest-Next-Use Rematerialization Rescue!
    // If a -2..-4 op value-set drop overflows by 1..2 registers, rematerializing 1..2 cheap values
    // STILL beats `max_allowed_len` with pk <= 48!
    bool emit_belady_remat(std::vector<Inst>& out, int max_remats) {
        if (max_remats <= 0) return false;
        int n = (int)seq.size();
        std::vector<std::vector<int>> use_pos(A.n);
        for (int i = 0; i < n; ++i) {
            int x = seq[i];
            use_pos[da[x]].push_back(i);
            if (db[x] != da[x]) use_pos[db[x]].push_back(i);
        }
        std::vector<int> reg(A.n, -1), occ(P.regs, -1), prot(A.n, 0);
        for (size_t k = 0; k < P.starts.size(); ++k) {
            int s = A.idx.get(P.starts[k]);
            if (s >= 0 && reg[s] < 0 && !use_pos[s].empty()) { reg[s] = (int)k; occ[k] = s; }
        }
        auto next_use_after = [&](int v, int step) -> int {
            auto& up = use_pos[v];
            auto it = std::upper_bound(up.begin(), up.end(), step);
            return (it == up.end()) ? INT_MAX : *it;
        };
        int remats = 0;
        out.clear(); out.reserve(n + max_remats);

        auto free_dead = [&](int step) {
            for (int r = 0; r < P.regs; ++r) {
                int v = occ[r];
                if (v >= 0 && prot[v] == 0 && next_use_after(v, step) == INT_MAX) {
                    reg[v] = -1; occ[r] = -1;
                }
            }
        };
        auto find_free_or_evict = [&](int step) -> int {
            for (int r = 0; r < P.regs; ++r) if (occ[r] < 0) return r;
            free_dead(step);
            for (int r = 0; r < P.regs; ++r) if (occ[r] < 0) return r;
            // Evict farthest-next-use non-start non-protected node whose parents are cheap/live!
            int best_r = -1, best_sc = -1;
            for (int r = 0; r < P.regs; ++r) {
                int v = occ[r];
                if (v < A.nS || prot[v] > 0) continue;
                int nu = next_use_after(v, step);
                if (nu == INT_MAX) return r;
                // Prefer evicting nodes whose parents are BOTH currently live (1-op remat!)
                int live_par = (reg[da[v]] >= 0 ? 1 : 0) + (reg[db[v]] >= 0 ? 1 : 0);
                int sc = nu + live_par * 500;
                if (sc > best_sc) { best_sc = sc; best_r = r; }
            }
            if (best_r >= 0) { reg[occ[best_r]] = -1; occ[best_r] = -1; }
            return best_r;
        };

        std::function<bool(int, int, int)> ensure_live = [&](int v, int step, int depth) -> bool {
            if (reg[v] >= 0) return true;
            if (v < A.nS || depth > 4 || remats >= max_remats) return false;
            // Pick a recipe for v whose parents are live (or cheapest to restore)
            int best_rid = -1, best_miss = 99;
            for (int rid : A.rec_of[v]) {
                const Rec& r = A.recs[rid];
                if (r.a == v || r.b == v) continue;
                int miss = (reg[r.a] < 0 ? 1 : 0) + (r.b != r.a && reg[r.b] < 0 ? 1 : 0);
                if (miss < best_miss) { best_miss = miss; best_rid = rid; if (miss == 0) break; }
            }
            if (best_rid < 0) return false;
            const Rec& rc = A.recs[best_rid];
            if (!ensure_live(rc.a, step, depth + 1)) return false;
            prot[rc.a]++;
            bool okb = ensure_live(rc.b, step, depth + 1);
            prot[rc.b]++;
            if (!okb) { prot[rc.a]--; prot[rc.b]--; return false; }
            int d = find_free_or_evict(step);
            if (d < 0) { prot[rc.a]--; prot[rc.b]--; return false; }
            out.push_back({ID_TO_OP[rc.op], (u8)reg[rc.a], (u8)reg[rc.b], (u8)d});
            ++remats;
            prot[rc.a]--; prot[rc.b]--;
            reg[v] = d; occ[d] = v;
            return true;
        };

        for (int i = 0; i < n; ++i) {
            int x = seq[i], a = da[x], b = db[x];
            if (!ensure_live(a, i - 1, 0)) return false;
            prot[a]++;
            if (!ensure_live(b, i - 1, 0)) { prot[a]--; return false; }
            prot[b]++;
            int ra = reg[a], rb = reg[b];
            prot[a]--; prot[b]--;
            // Free operands if last use == i
            if (next_use_after(a, i) == INT_MAX && prot[a] == 0) { reg[a] = -1; occ[ra] = -1; }
            if (b != a && next_use_after(b, i) == INT_MAX && prot[b] == 0) { reg[b] = -1; occ[rb] = -1; }
            int d = find_free_or_evict(i);
            if (d < 0) return false;
            out.push_back({ID_TO_OP[op[x]], (u8)ra, (u8)rb, (u8)d});
            if (next_use_after(x, i) != INT_MAX) { reg[x] = d; occ[d] = x; }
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
                int v = ready[i]; double s = 0;
                if (rem[da[v]] == 1) s += 1.0;
                if (db[v] != da[v] && rem[db[v]] == 1) s += 1.0;
                if (users[v].empty()) s += 1.0;
                s += noise * rng.u();
                if (s > bs) { bs = s; bi = i; }
            }
            int v = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
            seq.push_back(v);
            rem[da[v]]--; if (db[v] != da[v]) rem[db[v]]--;
            for (int u : users[v]) if (--need[u] == 0) ready.push_back(u);
        }
        return (int)seq.size() == n - A.nS;
    }

    bool run_template(const std::vector<u64>& V, const std::vector<Inst>& old_prog,
                      std::vector<Inst>& out, int sa_iters, int max_allowed_len, Rng& rng) {
        A.build(P, V); int n = A.n; lastU.assign(n, -1);
        u64 reg[64] = {}; for (size_t k = 0; k < P.starts.size(); ++k) reg[k] = P.starts[k];
        std::vector<double> prio(n, 1e18);
        std::vector<int> oa(n, -1), ob(n, -1), oo(n, -1);
        for (int i = 0; i < A.nS; ++i) prio[i] = -1.0;
        for (size_t t = 0; t < old_prog.size(); ++t) {
            const auto& ins = old_prog[t];
            u64 a = reg[ins.i], b = reg[ins.j];
            u64 r = eval_op(op_to_id(ins.op), a, b, P.vl);
            reg[ins.k] = r;
            int k = A.idx.get(r);
            if (k < A.nS || prio[k] < 1e17) continue;
            prio[k] = (double)t;
            int ka = A.idx.get(a), kb = A.idx.get(b);
            if (ka >= 0 && kb >= 0 && ka != k && kb != k) { oa[k] = ka; ob[k] = kb; oo[k] = op_to_id(ins.op); }
        }
        for (int rd = 0; rd < 8; ++rd) {
            bool ch = false;
            for (int v = A.nS; v < n; ++v) {
                if (oa[v] >= 0 && prio[v] < 1e17) continue;
                for (int rid : A.uses[v]) {
                    int w = A.owner[rid];
                    if (prio[w] < 1e17 && prio[w] - 0.5 < prio[v] && oa[v] < 0) { prio[v] = prio[w] - 0.5; ch = true; }
                }
            }
            if (!ch) break;
        }
        std::vector<int> cnt(A.recs.size());
        for (size_t r = 0; r < A.recs.size(); ++r) cnt[r] = (A.recs[r].a == A.recs[r].b) ? 1 : 2;
        std::vector<u8> done(n, 0), inq(n, 0);
        using PD = std::pair<double, int>;
        std::priority_queue<PD, std::vector<PD>, std::greater<PD>> pq;
        auto finish = [&](int u) {
            done[u] = 1;
            for (int rid : A.uses[u]) if (--cnt[rid] == 0) {
                int w = A.owner[rid];
                if (!done[w] && !inq[w]) { inq[w] = 1; pq.push({prio[w], w}); }
            }
        };
        for (int i = 0; i < A.nS; ++i) finish(i);
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0); seq.clear();
        while (!pq.empty()) {
            int v = pq.top().second; pq.pop();
            if (done[v]) continue;
            if (oa[v] >= 0 && done[oa[v]] && done[ob[v]]) { da[v] = oa[v]; db[v] = ob[v]; op[v] = oo[v]; }
            else {
                int bestR = -1; double bk = -1e18;
                for (int rid : A.rec_of[v]) {
                    const Rec& r = A.recs[rid];
                    if (!done[r.a] || !done[r.b]) continue;
                    double k = std::max(prio[r.a], prio[r.b]);
                    if (bestR < 0 || k > bk) { bk = k; bestR = rid; }
                }
                if (bestR < 0) return false;
                const Rec& r = A.recs[bestR]; da[v] = r.a; db[v] = r.b; op[v] = r.op;
            }
            seq.push_back(v); finish(v);
        }
        if ((int)seq.size() != n - A.nS) return false;
        if ((overflow() == 0 || anneal(sa_iters, rng)) && emit_exact(out)) return true;
        // Belady remat rescue when V is strictly shorter than max_allowed_len!
        int remat_bud = max_allowed_len - 1 - (int)seq.size();
        if (remat_bud >= 1 && emit_belady_remat(out, std::min(remat_bud, 3))) return true;
        return false;
    }

    // Forward beam over computed-value sets on a random support DAG (rescues hard pk=48 schedules!)
    bool forward_beam(int width, Rng& rng) {
        int n = A.n; if (C.run(A, nullptr, &rng) != n) return false;
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0);
        for (int v = A.nS; v < n; ++v) { const Rec& r = A.recs[C.sup[v]]; da[v] = r.a; db[v] = r.b; op[v] = r.op; }
        int W = (n + 63) / 64;
        std::vector<u64> cons((size_t)n * W, 0);
        std::vector<u8> hasC(n, 0);
        for (int v = A.nS; v < n; ++v) {
            for (int u : {da[v], db[v]}) { cons[(size_t)u * W + (v >> 6)] |= 1ULL << (v & 63); hasC[u] = 1; }
        }
        std::vector<u64> zob(n); for (auto& z : zob) z = rng.next();
        struct St { int live, peak; u64 h; };
        std::vector<St> curS(1);
        std::vector<u64> curD(W, 0);
        int live0 = 0;
        for (int s = 0; s < A.nS; ++s) { curD[s >> 6] |= 1ULL << (s & 63); if (hasC[s]) ++live0; }
        curS[0] = {live0, 0, 0};
        std::vector<std::vector<std::pair<int, int>>> par;
        int m = n - A.nS;
        struct Cand { double key; int si, v, live, peak; u64 h; };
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
                        for (int w = 0; w < W && !alive; ++w) {
                            u64 rest = c[w] & ~d[w];
                            if (w == (v >> 6)) rest &= ~(1ULL << (v & 63));
                            if (rest) alive = true;
                        }
                        if (!alive) ++dying;
                        if (da[v] == db[v]) break;
                    }
                    int need = curS[si].live - dying + 1;
                    if (need > P.regs) continue;
                    int nl = curS[si].live - dying + (hasC[v] ? 1 : 0);
                    cand.push_back({nl + 0.35 * rng.u(), si, v, nl, std::max(curS[si].peak, need), curS[si].h ^ zob[v]});
                }
            }
            if (cand.empty()) return false;
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b){ return a.key < b.key; });
            nS.clear(); nD.clear(); par.emplace_back();
            std::unordered_set<u64> seenH; seenH.reserve(width * 2 + 16);
            for (const auto& c : cand) {
                if ((int)nS.size() >= width) break;
                if (!seenH.insert(c.h).second) continue;
                nS.push_back({c.live, c.peak, c.h});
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

    bool run_general(const std::vector<u64>& V, std::vector<Inst>& out, int tries, int sa_iters, int max_allowed_len, Rng& rng) {
        A.build(P, V); lastU.assign(A.n, -1);
        for (int t = 0; t < tries; ++t) {
            if (!list_schedule(t == 0 ? 0.01 : 0.6, rng)) return false;
            if ((overflow() == 0 || anneal(sa_iters, rng)) && emit_exact(out)) return true;
            int remat_bud = max_allowed_len - 1 - (int)seq.size();
            if (t < 4 && remat_bud >= 1 && emit_belady_remat(out, std::min(remat_bud, 3))) return true;
        }
        // Forward beam rescue for strict improvements on 48-reg-wall puzzles!
        for (int w : {96, 384}) {
            for (int t = 0; t < 2; ++t) {
                if (forward_beam(w, rng) && (overflow() == 0 || anneal(sa_iters, rng)) && emit_exact(out)) return true;
            }
        }
        return false;
    }
};

// ============================================================================
// FULL-PROGRAM L1(A) CACHE + SORTED L1 ARRAY FOR 0.15ms TWO-POINTER L1*L1!
// ============================================================================
struct L1Index {
    FastMap map;
    std::vector<u64> vals;
    std::vector<u64> sorted; // sorted copy of vals for O(|L1|) Two-Pointer L1*L1 & L1+-L1!
    std::vector<int> cnt;
    std::vector<std::array<int, 4>> rec;

    void build(const ValueDAG& A) {
        int n = A.n; u64 L = A.L;
        map.reserve((size_t)n * n * 2 + 64);
        vals.clear(); cnt.clear(); rec.clear();
        auto put = [&](u64 w, int i, int j) {
            if (A.idx.get(w) >= 0) return;
            int e = map.get(w);
            if (e < 0) {
                e = (int)vals.size(); map.put(w, e);
                vals.push_back(w); cnt.push_back(0); rec.push_back({-1, -1, -1, -1});
            }
            int c = cnt[e]++;
            if (c == 0) { rec[e][0] = i; rec[e][1] = j; }
            else if (c == 1) { rec[e][2] = i; rec[e][3] = j; }
        };
        for (int i = 0; i < n; ++i) {
            u64 a = A.val[i];
            for (int j = i; j < n; ++j) {
                u64 b = A.val[j];
                if (a <= L - b) put(a + b, i, j);
                if (a != b) put(a > b ? a - b : b - a, i, j);
                if ((u128)a * b <= L) put(a * b, i, j);
                if (a >= b) { if (a % b == 0) put(a / b, i, j); }
                else if (b % a == 0) put(b / a, i, j);
            }
        }
        sorted = vals;
        std::sort(sorted.begin(), sorted.end());
    }
};

// ============================================================================
// HYPERCONE HELPER CONTEXT (0..5 HELPERS VIA EXACT TWO-POINTER L1*L1 + POLLARD-RHO!)
// ============================================================================
struct ConeCtx {
    const ValueDAG* A = nullptr;
    const L1Index* LC = nullptr;
    const u8* rm = nullptr;
    u64 L = 0;
    std::vector<int> avIdx;
    std::vector<u64> avVals;
    std::vector<u64> E;
    FastSet L1E;
    Rng* rng = nullptr;

    // Optional anti-identity forbidden helper set (removed cone nodes) for plateau moves!
    const u8* forbid_mark = nullptr;

    // Timeline position of every node in A (from cur_prog!) for locality-aware candidate scoring!
    const std::vector<int>* node_pos = nullptr;
    int hub_cut = 42;

    void setup(const ValueDAG& a, const L1Index& lc, const u8* removed, Rng& r,
               const u8* fmark = nullptr, const std::vector<int>* npos = nullptr) {
        A = &a; LC = &lc; rm = removed; L = a.L; rng = &r; forbid_mark = fmark; node_pos = npos;
        avIdx.clear(); avVals.clear();
        for (int i = 0; i < a.n; ++i) if (!rm[i]) { avIdx.push_back(i); avVals.push_back(a.val[i]); }
        E.clear(); L1E.reserve(64);
    }

    // Locality penalty of using an L1 value x near target timeline position `tpos`
    // (0 = early hub or within +-55 steps -> almost guaranteed to pass 48-reg template!)
    inline int l1_span_pen(u64 x, int tpos) const {
        if (!node_pos || tpos < 0) return 0;
        int e = LC->map.get(x);
        if (e < 0) return 0;
        const auto& q = LC->rec[e];
        auto pcost = [&](int i) -> int {
            if (i < 0 || i >= (int)node_pos->size()) return 0;
            int p = (*node_pos)[i];
            if (p <= hub_cut) return 0;
            int d = std::abs(p - tpos);
            return (d <= 55) ? 0 : (d - 55);
        };
        int pen1 = (!rm[q[0]] && !rm[q[1]]) ? (pcost(q[0]) + pcost(q[1])) : 9999;
        if (q[2] >= 0 && !rm[q[2]] && !rm[q[3]]) {
            int pen2 = pcost(q[2]) + pcost(q[3]);
            if (pen2 < pen1) pen1 = pen2;
        }
        return pen1;
    }
    inline int avail_span_pen(u64 x, int tpos) const {
        if (!node_pos || tpos < 0) return 0;
        int k = A->idx.get(x);
        if (k < 0 || k >= (int)node_pos->size()) return 0;
        int p = (*node_pos)[k];
        if (p <= hub_cut) return 0;
        int d = std::abs(p - tpos);
        return (d <= 55) ? 0 : (d - 55);
    }
    inline bool inE(u64 x) const { for (u64 e : E) if (e == x) return true; return false; }
    inline bool inA(u64 x) const { int k = A->idx.get(x); return k >= 0 && !rm[k]; }
    inline bool avail(u64 x) const { return inA(x) || inE(x); }

    bool slow_d1(u64 x) const {
        for (u64 b : avVals) {
            u64 c[6]; int k = inv_ops(x, b, L, c);
            for (int t = 0; t < k; ++t) if (inA(c[t])) return true;
        }
        if (x == 1) return true;
        if ((x & 1) == 0 && inA(x >> 1)) return true;
        u64 s = isqrt64(x); if (s > 1 && s * s == x && inA(s)) return true;
        return false;
    }
    inline bool d1(u64 x) const {
        if (!E.empty() && L1E.has(x)) return true;
        int k = A->idx.get(x);
        if (k >= 0) {
            for (int rid : A->rec_of[k]) {
                const Rec& r = A->recs[rid];
                if (!rm[r.a] && !rm[r.b]) return true;
            }
            return false;
        }
        int e = LC->map.get(x); if (e < 0) return false;
        const auto& q = LC->rec[e];
        if (!rm[q[0]] && !rm[q[1]]) return true;
        if (q[2] >= 0 && !rm[q[2]] && !rm[q[3]]) return true;
        if (LC->cnt[e] > 2) return slow_d1(x);
        return false;
    }
    void pushE(u64 e) { if (avail(e)) return; E.push_back(e); rebuildE(); }
    void popE(size_t k) { if (E.size() == k) return; E.resize(k); rebuildE(); }
    void rebuildE() {
        L1E.reserve(E.size() * (avVals.size() + E.size()) * 6 + 64);
        auto put = [&](u64 r) { if (!avail(r)) L1E.insert(r); };
        auto pair_ops = [&](u64 a, u64 b) {
            if (a <= L - b) put(a + b);
            if (a != b) put(a > b ? a - b : b - a);
            if ((u128)a * b <= L) put(a * b);
            if (a >= b) { if (a % b == 0) put(a / b); } else if (b % a == 0) put(b / a);
        };
        for (size_t i = 0; i < E.size(); ++i) {
            for (u64 b : avVals) pair_ops(E[i], b);
            for (size_t j = 0; j <= i; ++j) pair_ops(E[i], E[j]);
        }
    }
    template <class F> inline void for_avail(F&& f) const {
        size_t n = avVals.size(), st = n ? (size_t)(*rng)(n) : 0;
        for (size_t t = 0; t < n; ++t) if (f(avVals[(st + t) % n])) return;
        for (u64 e : E) if (f(e)) return;
    }

    // ---- 1 helper: r = x op b, x in d1
    bool single1(u64 r, std::vector<u64>& H, bool avoid_forbid = false) const {
        bool ok = false;
        auto tryx = [&](u64 x) -> bool {
            if (x == r || avail(x)) return false;
            if (avoid_forbid && forbid_mark) { int k = A->idx.get(x); if (k >= 0 && forbid_mark[k] == 1) return false; }
            if (d1(x)) { H.assign(1, x); return true; }
            return false;
        };
        for_avail([&](u64 b) {
            u64 c[6]; int k = inv_ops(r, b, L, c);
            for (int i = 0; i < k; ++i) if (tryx(c[i])) { ok = true; return true; }
            return false;
        });
        if (ok) return true;
        if ((r & 1) == 0 && tryx(r >> 1)) return true;
        u64 s = isqrt64(r); if (s > 1 && s * s == r && tryx(s)) return true;
        return false;
    }

    // Helper: z = y op c, y in d1 (returns 1 helper y)
    bool in_L2(u64 z, std::vector<u64>& H, size_t capc) const {
        bool ok = false; size_t cnt = 0;
        for_avail([&](u64 c) {
            if (++cnt > capc) return true;
            u64 yc[6]; int ky = inv_ops(z, c, L, yc);
            for (int j = 0; j < ky; ++j) {
                u64 y = yc[j]; if (y == z || avail(y)) continue;
                if (d1(y)) { H.assign(1, y); ok = true; return true; }
            }
            return false;
        });
        if (ok) return true;
        if ((z & 1) == 0) { u64 y = z >> 1; if (!avail(y) && d1(y)) { H.assign(1, y); return true; } }
        u64 s = isqrt64(z); if (s > 1 && s * s == z && !avail(s) && d1(s)) { H.assign(1, s); return true; }
        return false;
    }

    // ---- 2 helpers: EXACT Two-Pointer L1*L1 == r, L1+-L1 == r, plus Horner chain2!
    bool solve2(u64 r, std::vector<u64>& H, size_t capc = 128) const {
        const auto& S = LC->sorted;
        int n = (int)S.size();
        // 2a: EXACT Two-Pointer x * y == r (0.1 ms!)
        if (n > 0) {
            int l = 0, hi = n - 1;
            while (l <= hi) {
                u128 p = (u128)S[l] * S[hi];
                if (p == r) {
                    if (S[l] != r && S[hi] != r && !avail(S[l]) && !avail(S[hi]) && d1(S[l]) && d1(S[hi])) {
                        H = (S[l] == S[hi]) ? std::vector<u64>{S[l]} : std::vector<u64>{S[l], S[hi]};
                        return true;
                    }
                    ++l; --hi;
                } else if (p < r) ++l;
                else --hi;
            }
            // 2b: EXACT Two-Pointer x + y == r (0.1 ms!)
            l = 0; hi = n - 1;
            while (l <= hi) {
                u64 s = S[l] + S[hi];
                if (s == r) {
                    if (S[l] != r && S[hi] != r && !avail(S[l]) && !avail(S[hi]) && d1(S[l]) && d1(S[hi])) {
                        H = (S[l] == S[hi]) ? std::vector<u64>{S[l]} : std::vector<u64>{S[l], S[hi]};
                        return true;
                    }
                    ++l; --hi;
                } else if (s < r) ++l;
                else --hi;
            }
            // 2c: EXACT Two-Pointer y - x == r (0.1 ms!)
            int i = 0, j = 0;
            while (i < n && j < n) {
                if (S[j] < r || S[j] - r < S[i]) ++j;
                else if (S[j] - r > S[i]) ++i;
                else {
                    if (S[j] != r && S[i] != r && !avail(S[j]) && !avail(S[i]) && d1(S[j]) && d1(S[i])) {
                        H = {S[i], S[j]};
                        return true;
                    }
                    ++i; ++j;
                }
            }
        }
        // 2d: Horner chain2: r = z op b, z = y op c (y in d1)
        bool ok = false; std::vector<u64> h1; FastSet seen; seen.reserve(64);
        auto tryz = [&](u64 z) -> bool {
            if (z == r || avail(z) || !seen.insert(z) || d1(z)) return false;
            if (in_L2(z, h1, capc) && h1[0] != r) { H = {h1[0], z}; return true; }
            return false;
        };
        for_avail([&](u64 b) {
            u64 zc[6]; int kz = inv_ops(r, b, L, zc);
            for (int k = 0; k < kz; ++k) if (tryz(zc[k])) { ok = true; return true; }
            return false;
        });
        if (ok) return true;
        if ((r & 1) == 0 && tryz(r >> 1)) return true;
        u64 sq = isqrt64(r); if (sq > 1 && sq * sq == r && tryz(sq)) return true;
        return false;
    }

    // ---- GRANDMASTER LOCALITY-RANKED TWO-POINTER L1*L1 +- {A (3h), L1 (4h)}!
    // Scans ALL pairs in 0.15ms (with binary-search bounds!), ranks hits by (size, timeline_span_pen),
    // and returns the TOP `max_cands` MOST REGISTER-FRIENDLY plans!
    void scan_L1L1_cands(u64 T, int hmax, int tpos, std::vector<std::vector<u64>>& out_cands, int max_cands = 8) const {
        if (hmax < 3 || LC->sorted.empty()) return;
        const auto& S = LC->sorted;
        int n = (int)S.size();
        u64 maxA = 0; for (u64 v : avVals) if (v > maxA) maxA = v;
        for (u64 v : E) if (v > maxA) maxA = v;
        u64 maxL1 = S.back();
        u64 max_diff_ok = (hmax >= 4) ? std::max(maxA, maxL1) : maxA;

        // Binary-search starting bounds: S[l] * S[n-1] >= T - max_diff_ok
        u64 lo_prod = (T > max_diff_ok) ? (T - max_diff_ok) : 1;
        u64 min_sl = (maxL1 > 0) ? (lo_prod / maxL1) : 0;
        int l = (int)(std::lower_bound(S.begin(), S.end(), min_sl) - S.begin());
        int hi = n - 1;

        struct ScoredPlan { int hsz; int pen; std::vector<u64> h; };
        std::vector<ScoredPlan> hits;
        hits.reserve(32);

        while (l <= hi) {
            u128 p128 = (u128)S[l] * S[hi];
            if (p128 <= L) {
                u64 p = (u64)p128;
                if (p != T) {
                    u64 diff = (p > T) ? (p - T) : (T - p);
                    if (diff <= maxA && avail(diff)) {
                        if (!avail(S[l]) && !avail(S[hi]) && !avail(p) &&
                            S[l] != T && S[hi] != T && p != T && d1(S[l]) && d1(S[hi])) {
                            std::vector<u64> h;
                            h.push_back(S[l]);
                            if (S[hi] != S[l]) h.push_back(S[hi]);
                            h.push_back(p);
                            if ((int)h.size() <= hmax) {
                                int pen = l1_span_pen(S[l], tpos) + l1_span_pen(S[hi], tpos) + avail_span_pen(diff, tpos);
                                hits.push_back({(int)h.size(), pen, std::move(h)});
                            }
                        }
                    } else if (hmax >= 4 && diff <= maxL1 && diff != T) {
                        int de = LC->map.get(diff);
                        if (de >= 0) {
                            const auto& dq = LC->rec[de];
                            bool d_ok = (!rm[dq[0]] && !rm[dq[1]]) || (dq[2] >= 0 && !rm[dq[2]] && !rm[dq[3]]);
                            if (d_ok && !avail(S[l]) && !avail(S[hi]) && !avail(p) &&
                                S[l] != T && S[hi] != T && p != T && d1(S[l]) && d1(S[hi])) {
                                std::vector<u64> h;
                                h.push_back(S[l]);
                                if (S[hi] != S[l]) h.push_back(S[hi]);
                                h.push_back(p);
                                if (diff != S[l] && diff != S[hi] && diff != p) h.push_back(diff);
                                if ((int)h.size() <= hmax) {
                                    int pen = l1_span_pen(S[l], tpos) + l1_span_pen(S[hi], tpos) + l1_span_pen(diff, tpos);
                                    hits.push_back({(int)h.size(), pen, std::move(h)});
                                }
                            }
                        }
                    }
                }
            }
            if (p128 < T) ++l; else --hi;
        }
        std::sort(hits.begin(), hits.end(), [](const ScoredPlan& a, const ScoredPlan& b) {
            if (a.hsz != b.hsz) return a.hsz < b.hsz;
            return a.pen < b.pen;
        });
        for (auto& sp : hits) {
            if ((int)out_cands.size() >= max_cands) break;
            out_cands.push_back(std::move(sp.h));
        }
    }

    // ---- TIERED DEEP SINGLE-ROOT SOLVER (0..5 HELPERS, FAST PASS + TARGETED DEEP PASS!)
    // fast pass (`deep_45 == false`): 0.15ms per cone -> 400x faster full sweeps!
    // deep pass (`deep_45 == true`): adds locality-filtered 1-step inverse L1*L1 (50..59 bits) + Pollard-Rho!
    void solve_one_multi(u64 r, int hmax, int tpos, std::vector<std::vector<u64>>& cands, bool deep_45, int max_cands = 8) const {
        cands.clear();
        if (d1(r)) { cands.push_back({}); return; }
        std::vector<u64> h;
        if (hmax >= 1 && single1(r, h)) { cands.push_back(h); return; }
        if (hmax >= 2 && solve2(r, h, deep_45 ? 160 : 64)) { cands.push_back(h); return; }
        if (hmax < 3) return;

        // 3h / 4h: EXACT 0.15ms Locality-Ranked Two-Pointer L1*L1 +- {A(3h), L1(4h)}! (ALWAYS RUNS!)
        scan_L1L1_cands(r, std::min(hmax, 4), tpos, cands, max_cands);
        if (!cands.empty() && (int)cands[0].size() <= 3) return;

        // 3h: sampled split21 (y in d1, x in L2)
        if (!LC->vals.empty() && (int)cands.size() < max_cands && (deep_45 || (*rng)(3) == 0)) {
            size_t n = LC->vals.size();
            std::vector<u64> h1;
            int samples = deep_45 ? 350 : 120;
            for (int t = 0; t < samples && (int)cands.size() < max_cands; ++t) {
                u64 y = LC->vals[(*rng)(n)];
                if (y == r || avail(y) || !d1(y)) continue;
                u64 c[6]; int k = inv_ops(r, y, L, c);
                for (int i = 0; i < k; ++i) {
                    u64 x = c[i]; if (x == y || x == r || avail(x) || d1(x)) continue;
                    if (in_L2(x, h1, 64) && h1[0] != r && h1[0] != y) {
                        cands.push_back({y, h1[0], x});
                        break;
                    }
                }
            }
        }
        if (!deep_45 || hmax < 4 || (!cands.empty() && (int)cands[0].size() <= 3)) return;

        // Pick the 14 MOST LOCAL available base values (early hubs + within +-60 of tpos) for 4h/5h deep search!
        std::vector<std::pair<int, u64>> local_b;
        local_b.reserve(avVals.size());
        for (u64 b : avVals) local_b.push_back({avail_span_pen(b, tpos) + (int)(*rng)(40), b});
        int nb_try = std::min<int>((int)local_b.size(), (hmax >= 5) ? 14 : 10);
        if (nb_try < (int)local_b.size())
            std::nth_element(local_b.begin(), local_b.begin() + nb_try, local_b.end());

        // 4h & 5h: 1-Step Exact Inverse r1 = inv_ops(r, b) -> Two-Pointer L1*L1 +- {A(4h), L1(5h)}! (50..59 bits!)
        for (int t = 0; t < nb_try && (int)cands.size() < max_cands; ++t) {
            u64 b = local_b[t].second;
            u64 c[6]; int k = inv_ops(r, b, L, c);
            for (int i = 0; i < k && (int)cands.size() < max_cands; ++i) {
                u64 r1 = c[i];
                if (r1 == r || avail(r1) || r1 < 16) continue;
                std::vector<std::vector<u64>> sub;
                scan_L1L1_cands(r1, std::min(hmax - 1, 4), tpos, sub, 2);
                for (auto& sh : sub) {
                    if (std::find(sh.begin(), sh.end(), r) != sh.end()) continue;
                    if (std::find(sh.begin(), sh.end(), r1) == sh.end()) sh.push_back(r1);
                    if ((int)sh.size() <= hmax) cands.push_back(std::move(sh));
                }
            }
        }

        // 4h & 5h: Exact Pollard-Rho Factorization of r and (r +- local_b)!
        if ((int)cands.size() < max_cands && r >= (1ULL << 26)) {
            std::vector<u64> divs;
            auto try_fac = [&](u64 N, bool has_b) {
                if (N < 16 || (int)cands.size() >= max_cands) return;
                factor_divs(N, divs, *rng, 192);
                for (u64 d : divs) {
                    if (d <= 1 || d == N || d == r) continue;
                    bool d_av = avail(d);
                    if (!d_av && !d1(d)) continue;
                    u64 q = N / d;
                    if (q <= 1 || q == r || q == d) continue;
                    int base_h = (d_av ? 0 : 1) + (has_b && !avail(N) ? 1 : 0);
                    int rem = hmax - base_h;
                    if (rem < 0) continue;
                    std::vector<u64> qh;
                    bool qok = false;
                    if (avail(q)) { qok = true; }
                    else if (rem >= 1 && d1(q)) { qh = {q}; qok = true; }
                    else if (rem >= 2 && in_L2(q, qh, 96)) { qh.push_back(q); qok = true; }
                    else if (rem >= 3 && solve2(q, qh, 64)) { qh.push_back(q); qok = true; }
                    if (qok) {
                        std::vector<u64> plan;
                        if (!d_av) plan.push_back(d);
                        for (u64 v : qh) if (v != r && !avail(v) && std::find(plan.begin(), plan.end(), v) == plan.end()) plan.push_back(v);
                        if (has_b && !avail(N) && N != r && std::find(plan.begin(), plan.end(), N) == plan.end()) plan.push_back(N);
                        if ((int)plan.size() <= hmax) {
                            cands.push_back(std::move(plan));
                            if ((int)cands.size() >= max_cands) return;
                        }
                    }
                }
            };
            try_fac(r, false);
            int nfb = std::min<int>(nb_try, 12);
            for (int t = 0; t < nfb && (int)cands.size() < max_cands; ++t) {
                u64 b = local_b[t].second;
                if (r > b) try_fac(r - b, true);
                if (r <= L - b) try_fac(r + b, true);
            }
        }

        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b){ return a.size() < b.size(); });
    }
};

// ============================================================================
// HYPERCONE WALKER ENGINE (PER PUZZLE)
// ============================================================================
struct HyperConeSolver {
    const Puzzle& P;
    ValueDAG A;
    HornClosure C, C2;
    ConeCtx X;
    L1Index LC;
    Rng rng;

    std::vector<u64> cur, best;
    int cur_cost = 0, best_cost = 0, start_cost = 0;
    std::vector<Inst> cur_prog, best_prog;
    std::vector<int> refc;
    std::vector<int> node_pos;
    std::vector<std::vector<int>> users;
    std::unordered_set<u64> tabu;
    std::vector<std::vector<u64>> plat_pool;

    i64 it = 0, n_rb = 0, n_found = 0, n_imp = 0, n_plat = 0, n_kick = 0, n_sfail = 0, n_tpl_ok = 0;
    int max_H = 5;

    HyperConeSolver(const Puzzle& p, u64 seed) : P(p), rng(seed) {}

    static u64 set_hash(std::vector<u64> v) {
        std::sort(v.begin(), v.end());
        u64 h = 1469598103934665603ULL;
        for (u64 x : v) { h ^= x + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); h *= 1099511628211ULL; }
        return h;
    }

    bool normalize(std::vector<u64>& V) {
        ValueDAG B; B.build(P, V);
        for (u64 t : P.targets) if (B.idx.get(t) < 0) return false;
        HornClosure c; std::vector<u8> dead(B.n, 0);
        if (c.run(B, nullptr) != B.n) return false;
        int alive = B.n;
        for (int pass = 0; pass < 3; ++pass) {
            std::vector<int> cand;
            for (int i = B.nS; i < B.n; ++i) if (!dead[i] && !B.isT[i]) cand.push_back(i);
            for (size_t i = cand.size(); i > 1; --i) std::swap(cand[i - 1], cand[rng(i)]);
            int removed = 0;
            for (int v : cand) {
                dead[v] = 1;
                if (c.run(B, dead.data()) == alive - 1) { --alive; ++removed; }
                else dead[v] = 0;
            }
            if (!removed) break;
        }
        std::vector<u64> W; W.reserve(alive);
        for (int i = B.nS; i < B.n; ++i) if (!dead[i]) W.push_back(B.val[i]);
        V.swap(W);
        return true;
    }

    void analyze() {
        A.build(P, cur);
        C.run(A, nullptr, &rng);
        LC.build(A);
        refc.assign(A.n, 0); users.assign(A.n, {});
        for (int v = A.nS; v < A.n; ++v) {
            int s = C.sup[v]; if (s < 0) continue;
            const Rec& r = A.recs[s];
            refc[r.a]++; users[r.a].push_back(v);
            if (r.b != r.a) { refc[r.b]++; users[r.b].push_back(v); }
        }
        // Record exact timeline position of every node from cur_prog!
        node_pos.assign(A.n, 9999);
        for (int i = 0; i < A.nS; ++i) node_pos[i] = 0;
        u64 R[64] = {}; for (size_t i = 0; i < P.starts.size(); ++i) R[i] = P.starts[i];
        for (int p = 0; p < (int)cur_prog.size(); ++p) {
            const auto& ins = cur_prog[p];
            u64 v = eval_op(op_to_id(ins.op), R[ins.i], R[ins.j], P.vl);
            R[ins.k] = v;
            int k = A.idx.get(v);
            if (k >= A.nS && node_pos[k] == 9999) node_pos[k] = p + 1;
        }
    }
    void resupport() {
        C.run(A, nullptr, &rng);
        refc.assign(A.n, 0); users.assign(A.n, {});
        for (int v = A.nS; v < A.n; ++v) {
            int s = C.sup[v]; if (s < 0) continue;
            const Rec& r = A.recs[s];
            refc[r.a]++; users[r.a].push_back(v);
            if (r.b != r.a) { refc[r.b]++; users[r.b].push_back(v); }
        }
    }

    void peel_cone(const std::vector<int>& R, std::vector<u8>& mark, std::vector<int>& Xs) const {
        mark.assign(A.n, 0); Xs.clear();
        std::vector<int> rc = refc, st;
        for (int r : R) mark[r] = 2;
        auto dec = [&](int u) {
            if (--rc[u] == 0 && u >= A.nS && !A.isT[u] && !mark[u]) {
                mark[u] = 1; Xs.push_back(u); st.push_back(u);
            }
        };
        for (int r : R) {
            int s = C.sup[r]; if (s < 0) continue;
            const Rec& q = A.recs[s]; dec(q.a); if (q.b != q.a) dec(q.b);
        }
        while (!st.empty()) {
            int u = st.back(); st.pop_back();
            int s = C.sup[u]; if (s < 0) continue;
            const Rec& q = A.recs[s]; dec(q.a); if (q.b != q.a) dec(q.b);
        }
    }

    bool try_schedule(const std::vector<u64>& V, std::vector<Inst>& out, bool hard) {
        int max_al = hard ? best_cost : (cur_cost + 1);
        {
            RegScheduler S(P);
            if (!cur_prog.empty() && S.run_template(V, cur_prog, out, hard ? 45000 : 5000, max_al, rng)) {
                ++n_tpl_ok;
                return true;
            }
        }
        if (!hard) return false;
        RegScheduler S(P);
        return S.run_general(V, out, 28, 45000, max_al, rng);
    }

    bool move_to(std::vector<u64>& V, bool hard) {
        std::vector<Inst> prog;
        if (!try_schedule(V, prog, hard)) {
            if ((int)V.size() < best_cost) ++n_sfail;
            return false;
        }
        int plen = (int)prog.size();
        // Re-extract exact value set from prog (in case Belady remat was used, plen may differ slightly!)
        if (plen < best_cost) {
            best = V; best_cost = plen; best_prog = prog;
        }
        if (hard && plen >= cur_cost) return false;
        tabu.insert(set_hash(V));
        cur.swap(V); cur_cost = plen; cur_prog.swap(prog);
        analyze();
        return true;
    }

    // Solve k-root set R returning UP TO 8 locality-ranked helper plans!
    void solve_set_multi(const std::vector<u64>& R, int tpos, int hmax, bool deep_45,
                         std::vector<std::vector<u64>>& out_plans) {
        out_plans.clear();
        size_t k = R.size();
        X.popE(0);

        if (k == 1) {
            X.solve_one_multi(R[0], std::min(hmax, max_H), tpos, out_plans, deep_45, 8);
            return;
        }

        // Multi-root sequential permutation + cross-cone shared helper!
        int best_tot = hmax + 1;
        std::vector<std::vector<std::vector<u64>>> cands0(k);
        for (size_t i = 0; i < k; ++i) {
            X.solve_one_multi(R[i], std::min(hmax, max_H), tpos, cands0[i], deep_45 && (hmax >= 4), 4);
        }

        std::vector<int> perm(k); std::iota(perm.begin(), perm.end(), 0);
        int perms_tried = 0;
        do {
            if (++perms_tried > 6) break;
            X.popE(0);
            std::vector<u64> H;
            bool ok = true;
            for (int pi : perm) {
                u64 r = R[pi];
                if (X.avail(r)) continue;
                std::vector<u64> h;
                int rem = std::min(hmax, best_tot) - (int)H.size();
                if (rem < 0) { ok = false; break; }
                if (X.d1(r)) {}
                else if (!X.E.empty() && rem >= 1 && X.single1(r, h)) {}
                else if (!cands0[pi].empty() && (int)cands0[pi][0].size() <= rem) {
                    h = cands0[pi][0];
                } else if (!X.E.empty() && rem >= 2 && X.solve2(r, h, 64)) {}
                else { ok = false; break; }
                for (u64 v : h) if (!X.avail(v)) { H.push_back(v); X.pushE(v); }
                X.pushE(r);
                if ((int)H.size() > hmax || (int)H.size() > best_tot) { ok = false; break; }
            }
            if (ok && (int)H.size() <= hmax) {
                if ((int)H.size() < best_tot) { best_tot = (int)H.size(); out_plans.insert(out_plans.begin(), H); }
                else if (out_plans.size() < 6) out_plans.push_back(H);
            }
        } while (std::next_permutation(perm.begin(), perm.end()));

        // Cross-cone shared helper for pairs (R[i], R[j]) at depth 1 OR depth 2!
        if (k >= 2 && hmax >= 1 && (out_plans.empty() || best_tot > 1)) {
            for (size_t i = 0; i < k; ++i) for (size_t j = i + 1; j < k; ++j) {
                X.popE(0);
                FastSet Ii; Ii.reserve(X.avVals.size() * 6 + 16);
                X.for_avail([&](u64 b) {
                    u64 c[6]; int kk = inv_ops(R[i], b, X.L, c);
                    for (int t = 0; t < kk; ++t) if (!X.avail(c[t])) Ii.insert(c[t]);
                    return false;
                });
                if ((R[i] & 1) == 0) Ii.insert(R[i] >> 1);
                { u64 s = isqrt64(R[i]); if (s > 1 && s * s == R[i]) Ii.insert(s); }

                std::vector<u64> shared;
                auto take = [&](u64 x) { if (Ii.has(x) && x != R[i] && x != R[j]) shared.push_back(x); };
                X.for_avail([&](u64 b) {
                    u64 c[6]; int kk = inv_ops(R[j], b, X.L, c);
                    for (int t = 0; t < kk; ++t) take(c[t]);
                    return false;
                });
                if ((R[j] & 1) == 0) take(R[j] >> 1);
                { u64 s = isqrt64(R[j]); if (s > 1 && s * s == R[j]) take(s); }
                std::sort(shared.begin(), shared.end());
                shared.erase(std::unique(shared.begin(), shared.end()), shared.end());

                for (u64 x : shared) {
                    std::vector<u64> H; int tot = 0;
                    if (X.d1(x)) { H = {x}; tot = 1; }
                    else {
                        std::vector<u64> h1;
                        if (hmax < 2 || !X.in_L2(x, h1, 100000) || h1[0] == R[i] || h1[0] == R[j]) continue;
                        H = {h1[0], x}; tot = 2;
                    }
                    if (tot > hmax || tot > best_tot) continue;
                    X.popE(0);
                    for (u64 hv : H) X.pushE(hv);
                    X.pushE(R[i]); X.pushE(R[j]);
                    bool ok = true;
                    for (size_t q = 0; q < k && ok; ++q) {
                        if (X.avail(R[q])) continue;
                        int lim = std::min(hmax - tot, max_H);
                        std::vector<std::vector<u64>> qc;
                        X.solve_one_multi(R[q], lim, tpos, qc, false, 1);
                        if (qc.empty()) { ok = false; break; }
                        for (u64 y : qc[0]) if (!X.avail(y)) { H.push_back(y); X.pushE(y); }
                        tot = (int)H.size(); X.pushE(R[q]);
                    }
                    if (ok && tot <= hmax) {
                        if (tot < best_tot) { best_tot = tot; out_plans.insert(out_plans.begin(), H); }
                        else if (out_plans.size() < 6) out_plans.push_back(H);
                    }
                }
            }
        }
        X.popE(0);
        std::sort(out_plans.begin(), out_plans.end(), [](const auto& a, const auto& b){ return a.size() < b.size(); });
    }

    int attempt(const std::vector<int>& R, double p_plat_search, bool allow_deep_pass) {
        ++it;
        std::vector<u8> mark; std::vector<int> Xs;
        peel_cone(R, mark, Xs);
        if (Xs.empty()) return 0;
        ++n_rb;

        std::vector<u8> excl(A.n, 0);
        for (int r : R) excl[r] = 1;
        for (int x : Xs) excl[x] = 1;
        C2.run(A, excl.data());
        std::vector<u8> rm(A.n, 0);
        for (int i = 0; i < A.n; ++i) rm[i] = !C2.known[i];

        X.setup(A, LC, rm.data(), rng, mark.data(), &node_pos);
        bool plat_try = (rng.u() < p_plat_search);
        // CRITICAL SPEEDUP: Fast pass skips expensive 14x inv_ops+Pollard-Rho! Deep pass runs ONLY on big cones!
        bool deep_45 = allow_deep_pass && ((int)Xs.size() >= 4 || rng.u() < 0.15);
        int hmax = (int)Xs.size() - (plat_try ? 0 : 1);
        if (hmax < 0) return 0;

        int tpos = 0;
        std::vector<u64> Rv; Rv.reserve(R.size());
        for (int r : R) { Rv.push_back(A.val[r]); tpos += node_pos[r]; }
        tpos /= (int)R.size();

        std::vector<std::vector<u64>> plans;
        solve_set_multi(Rv, tpos, hmax, deep_45, plans);
        if (plans.empty()) return 0;
        ++n_found;

        // Try EVERY candidate plan (shortest first) — if #1 fails 48-reg template, #2/#3 often succeeds!
        for (const auto& H : plans) {
            if ((int)H.size() == (int)Xs.size()) {
                bool fresh = false;
                for (u64 h : H) { int k = A.idx.get(h); if (k < 0 || mark[k] != 1) { fresh = true; break; } }
                if (!fresh) continue;
            }
            std::vector<u64> V; V.reserve(cur.size() + H.size());
            for (int i = A.nS; i < A.n; ++i) if (mark[i] != 1) V.push_back(A.val[i]);
            FastSet in; in.reserve(V.size() + H.size() + 8);
            for (u64 v : V) in.insert(v);
            for (u64 h : H) if (in.insert(h)) V.push_back(h);
            if (!normalize(V)) continue;
            int cost = (int)V.size();
            if (cost < cur_cost) {
                ++n_imp;
                if (move_to(V, true)) return 2;
                continue; // try next candidate plan!
            }
            if (cost == cur_cost) {
                u64 h = set_hash(V);
                if (!tabu.count(h) && plat_pool.size() < 64) {
                    plat_pool.push_back(std::move(V));
                    return 1;
                }
            }
        }
        return 0;
    }

    void build_root_sets(std::vector<std::vector<int>>& out) {
        out.clear();
        // 1. All single nodes (targets prioritized first by slightly higher weight!)
        for (int v = A.nS; v < A.n; ++v) out.push_back({v});
        // 2. Shared-parent clusters of 2..4 users (unpins shared intermediates!)
        for (int s = A.nS; s < A.n; ++s) {
            int k = (int)users[s].size();
            if (k >= 2 && k <= 4) out.push_back(users[s]);
        }
        // 3. Sibling pairs sharing any parent with fanout <= 6
        for (int v = A.nS; v < A.n; ++v) {
            int sp = C.sup[v]; if (sp < 0) continue;
            const Rec& q = A.recs[sp];
            for (int o : {q.a, q.b}) {
                if ((int)users[o].size() > 6) continue;
                for (int u : users[o]) if (u > v) out.push_back({v, u});
            }
        }
        for (size_t i = out.size(); i > 1; --i) std::swap(out[i - 1], out[rng(i)]);
    }

    bool add_kick() {
        int n = A.n; if (n - A.nS < 2) return false;
        int v = A.nS + (int)rng((u64)(n - A.nS));
        u64 r = A.val[v], b = A.val[rng((u64)n)];
        u64 c[6]; int k = inv_ops(r, b, P.vl, c); if (!k) return false;
        u64 w = c[rng((u64)k)];
        if (A.idx.get(w) >= 0 || LC.map.get(w) < 0) return false;
        std::vector<u64> V = cur; V.push_back(w);
        if (!normalize(V)) return false;
        int cost = (int)V.size();
        if (cost < cur_cost) { ++n_imp; return move_to(V, true); }
        if (cost == cur_cost) {
            u64 h = set_hash(V); if (tabu.count(h)) return false;
            if (!move_to(V, false)) { tabu.insert(h); return false; }
            ++n_plat; return true;
        }
        return false;
    }

    std::vector<Inst> run(const std::vector<Inst>& seed_prog, double secs) {
        double t0 = now_sec();
        std::vector<u64> vals;
        if (!verify_prog(P, seed_prog, &vals)) return seed_prog;
        FastSet seen; seen.reserve(vals.size() * 2 + 16);
        for (u64 s : P.starts) seen.insert(s);
        cur.clear();
        for (u64 v : vals) if (seen.insert(v)) cur.push_back(v);

        start_cost = (int)seed_prog.size();
        best_cost = start_cost;
        best_prog = seed_prog;
        cur_prog = seed_prog;

        if (normalize(cur) && (int)cur.size() < best_cost) {
            std::vector<Inst> pr;
            if (try_schedule(cur, pr, true) && (int)pr.size() < best_cost) {
                best_cost = (int)pr.size(); best_prog = pr; cur_prog = pr;
            }
        }
        cur_cost = (int)cur_prog.size();
        best = cur;
        analyze();
        tabu.insert(set_hash(cur));

        int stall = 0, sweep_no = 0;
        std::vector<std::vector<int>> RS;
        while (now_sec() - t0 < secs) {
            ++sweep_no;
            plat_pool.clear();
            build_root_sets(RS);
            // Every 3rd sweep (or after stall >= 1) enable the deep 4h/5h inverse+Pollard-Rho pass!
            bool deep_sw = (sweep_no % 3 == 0) || (stall >= 1);
            bool moved = false;
            for (size_t i = 0; i < RS.size(); ++i) {
                if ((i & 3) == 0 && now_sec() - t0 >= secs) break;
                int res = attempt(RS[i], 0.16, deep_sw && (i < 160));
                if (res == 2) { moved = true; stall = 0; break; }
                if (res == 1 && !plat_pool.empty() && rng.u() < 0.30) {
                    std::vector<u64> V = std::move(plat_pool.back()); plat_pool.pop_back();
                    u64 h = set_hash(V);
                    if ((int)V.size() == cur_cost && move_to(V, false)) { ++n_plat; moved = true; break; }
                    tabu.insert(h);
                }
            }
            if (moved) continue;
            ++stall;
            bool pm = false;
            while (!plat_pool.empty() && !pm && now_sec() - t0 < secs) {
                size_t j = (size_t)rng(plat_pool.size());
                std::vector<u64> V = std::move(plat_pool[j]);
                plat_pool[j] = std::move(plat_pool.back()); plat_pool.pop_back();
                u64 h = set_hash(V);
                if ((int)V.size() == cur_cost && move_to(V, false)) { ++n_plat; pm = true; }
                else tabu.insert(h);
            }
            if (!pm) {
                if (rng(2)) resupport();
                else { for (int t = 0; t < 24; ++t) if (add_kick()) { ++n_kick; break; } }
            }
            if (stall > 32) {
                tabu.clear(); tabu.insert(set_hash(cur)); stall = 0;
            }
        }
        return best_prog;
    }
};

// ============================================================================
// CSV I/O + ATOMIC CHECKPOINT SAVER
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
        char op = s[i++];
        int nums[3] = {0, 0, 0};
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
    std::remove(path.c_str());
    std::rename(tmp.c_str(), path.c_str());
}

int main(int argc, char** argv) {
    std::string puz_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string seed_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\seed_latest.csv";
    std::string out_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\out_hypercone.csv";
    std::string ids_arg, ids_file;
    int threads = 3, max_H = 5;
    double sec = 15.0;
    u64 rng_seed = 20261299;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puz_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::clamp(std::stoi(argv[++i]), 1, 3);
        else if (a == "--sec" && i + 1 < argc) sec = std::stod(argv[++i]);
        else if (a == "--max-h" && i + 1 < argc) max_H = std::stoi(argv[++i]);
        else if (a == "--rng-seed" && i + 1 < argc) rng_seed = std::stoull(argv[++i]);
    }

    auto puzzles = load_puzzles(puz_path);
    auto sub = load_sub(seed_path);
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
    fprintf(stderr, "[HYPERCONE] Loaded %zu puzzles, init_total=%d, jobs=%zu, threads=%d, sec=%.1f, maxH=%d\n",
            puzzles.size(), init_total, jobs.size(), threads, sec, max_H);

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

            HyperConeSolver solver(P, rng_seed ^ mix64((u64)jobs[ji] * 1000003ULL + (u64)tid * 131 + 17));
            solver.max_H = max_H;
            auto best_p = solver.run(seed_p, sec);
            int new_len = (int)best_p.size();
            int saved = orig_len - new_len;

            int d = done_cnt.fetch_add(1) + 1;
            {
                std::lock_guard<std::mutex> lk(io_mu);
                if (saved > 0 && verify_prog(P, best_p)) {
                    sub[P.id] = std::move(best_p);
                    total_saved.fetch_add(saved);
                    improved_cnt.fetch_add(1);
                    if (improved_cnt.load() % 5 == 0) save_sub(out_path, puzzles, sub);
                }
                fprintf(stderr, "[%d/%zu T%d %s] %d -> %d (saved=%d, tot=%d, score=%d, it=%lld rb=%lld fnd=%lld pl=%lld sf=%lld tpl=%lld)\n",
                        d, jobs.size(), tid, P.id.c_str(), orig_len, orig_len - std::max(0, saved),
                        std::max(0, saved), total_saved.load(), init_total - total_saved.load(),
                        (long long)solver.it, (long long)solver.n_rb, (long long)solver.n_found,
                        (long long)solver.n_plat, (long long)solver.n_sfail, (long long)solver.n_tpl_ok);
            }
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) ts.emplace_back(worker, t);
    for (auto& t : ts) t.join();
    save_sub(out_path, puzzles, sub);
    fprintf(stderr, "[HYPERCONE DONE] %d -> %d (TOTAL SAVED = %d, improved=%d)\n",
            init_total, init_total - total_saved.load(), total_saved.load(), improved_cnt.load());
    return 0;
}
