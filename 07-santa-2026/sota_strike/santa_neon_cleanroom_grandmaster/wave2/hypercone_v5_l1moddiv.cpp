// 100% CLEAN-ROOM FROM-SCRATCH SANTA 2026 WAVE-2 GRANDMASTER ENGINE:
// `HYPERCONE v3 (RELAXED-PEAK + DYNAMIC LIVE-OPERAND REBINDING + MULTI-LINEAGE UNION CROSSOVER)`
//
// Key Wave-2 Breakthroughs:
//   1. RELAXED-PEAK WALKING (`R_walk = P.regs + slack`, default slack=3 -> pk<=51):
//      Breaks the pk=48 local-minimum trap (where HyperCone v2 had sf=27..28 on scored_0941/0106/0698/0859)!
//      Allows chaining -3..-10 consecutive cross-cone compressions without scrambling into pk=70 spaghetti!
//   2. DYNAMIC LIVE-OPERAND DERIVATION REBINDING (`emit_live_rebind_remat`):
//      At EVERY step i, checks ALL valid recipes in A.rec_of[x] whose operands are ALREADY LIVE in the 48 regs!
//      Dynamically rebinds step i (zero extra ops!) to kill dead registers early or avoid remats altogether!
//      Also scores eviction victims by (rebindable-for-free > low live-remat-cost > farthest-next-use)!
//   3. CLEAN-ROOM MULTI-LINEAGE UNION-PRUNE CROSSOVER (`--lineages`):
//      Takes diverse verified 0-public-copy team lineages for each puzzle, runs biased multi_prune on
//      V_incumbent U V_alt (plus target-subset splices), schedules via 100k Overflow-SA + Forward Beam + Live-Rebind Remat!
//   4. FULL-PROGRAM L1(A) SORTED INDEX + 0.15ms LOCALITY-RANKED TWO-POINTER L1*L1 +- {0, A, L1} + POLLARD-RHO + 1..4-ROOT CONES!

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
struct Puzzle { std::string id; std::vector<u64> starts, targets; u64 vl = 0; int regs = 48; };

static inline int op_to_id(char c) { return c == '+' ? 0 : c == '-' ? 1 : c == '*' ? 2 : 3; }
static constexpr char ID_TO_OP[4] = {'+', '-', '*', '/'};
static inline u64 eval_op(int op, u64 a, u64 b, u64 L) {
    if (op == 0) return (a <= L - b) ? (a + b) : 0;
    if (op == 1) return (a > b) ? (a - b) : 0;
    if (op == 2) return (a && b && a <= L / b) ? (a * b) : 0;
    if (b == 0 || a % b != 0) return 0;
    u64 q = a / b; return (q >= 1 && q <= L) ? q : 0;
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
        if (ins.i >= P.regs || ins.j >= P.regs || ins.k >= P.regs || !def[ins.i] || !def[ins.j]) return false;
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
    void grow() { std::vector<u64> old; old.reserve(n); for (size_t i = 0; i < key.size(); ++i) if (ep[i] == cur) old.push_back(key[i]); init(bits + 1); for (u64 v : old) insert(v); }
    inline bool insert(u64 v) { size_t i = slot(v); if (ep[i] == cur) return false; ep[i] = cur; key[i] = v; if (++n * 2 > key.size()) grow(); return true; }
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
// FAST POLLARD-RHO FOR 60-BIT EXACT DIVISOR SEARCH
// ============================================================================
static inline u64 mul_mod(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static u64 pow_mod(u64 a, u64 e, u64 m) { u64 r = 1; a %= m; while (e) { if (e & 1) r = mul_mod(r, a, m); a = mul_mod(a, a, m); e >>= 1; } return r; }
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
            if (d == n) { x = sx; y = sy; d = 1; while (d == 1) { x = f(x); y = f(f(y)); d = gcd64(x > y ? x - y : y - x, n); } }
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
    factor_rec(d, pf, rng, depth + 1); factor_rec(n / d, pf, rng, depth + 1);
}
static void factor_divs(u64 n, std::vector<u64>& divs, Rng& rng, size_t cap = 192) {
    std::vector<std::pair<u64, int>> pe;
    static constexpr u32 sp[] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127};
    for (u32 p : sp) {
        if ((u64)p * p > n) break;
        if (n % p == 0) { int e = 0; while (n % p == 0) { n /= p; ++e; } pe.push_back({p, e}); }
    }
    if (n > 1) {
        std::vector<u64> pf; factor_rec(n, pf, rng); std::sort(pf.begin(), pf.end());
        for (size_t i = 0; i < pf.size(); ) { size_t j = i; while (j < pf.size() && pf[j] == pf[i]) ++j; pe.push_back({pf[i], (int)(j - i)}); i = j; }
    }
    divs.clear(); divs.push_back(1);
    for (auto [p, e] : pe) {
        size_t sz = divs.size(); u64 mul = 1;
        for (int k = 1; k <= e; ++k) { mul *= p; for (size_t i = 0; i < sz && divs.size() < cap; ++i) divs.push_back(divs[i] * mul); }
    }
}

// ============================================================================
// VALUE-SET DAG ANALYSIS + HORN CLOSURE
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

// ============================================================================
// WAVE-2 GRANDMASTER SCHEDULER:
//   - Supports RELAXED peak limit `R_lim` for walking (`P.regs + 3`) AND EXACT `P.regs` for banking!
//   - DYNAMIC LIVE-OPERAND DERIVATION REBINDING (`emit_live_rebind_remat`):
//     Dynamically switches ANY instruction x at emit time to ANY recipe (a', b') whose operands are BOTH LIVE!
//   - 80k-iter Overflow+Peak SA + Wide Forward Beam (w=192, 640) + Multi-Profile Belady Remat!
// ============================================================================
struct RelaxedSched {
    const Puzzle& P;
    ValueDAG A; HornClosure C;
    std::vector<int> seq, da, db, op, lastU, idxOf, die, need_arr;
    std::vector<std::vector<int>> users;
    explicit RelaxedSched(const Puzzle& p) : P(p) {}

    inline int eval_ov_pk(int R_lim, int& pk_out) {
        int n = (int)seq.size();
        if ((int)die.size() < n + 1) die.assign(n + 1, 0);
        if ((int)need_arr.size() < n + 1) need_arr.assign(n + 1, 0);
        std::fill(lastU.begin(), lastU.end(), -1);
        for (int i = 0; i < n; ++i) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        std::fill(die.begin(), die.begin() + n + 1, 0);
        int cur = 0, ov = 0, pk = 0;
        for (int s = 0; s < A.nS; ++s) if (lastU[s] >= 0) { ++cur; die[lastU[s]]++; }
        pk = cur;
        for (int i = 0; i < n; ++i) {
            int x = seq[i]; int need = cur - die[i] + 1;
            need_arr[i] = need;
            if (need > pk) pk = need;
            if (need > R_lim) ov += need - R_lim;
            cur -= die[i]; if (lastU[x] > i) { ++cur; die[lastU[x]]++; }
        }
        pk_out = pk;
        return ov;
    }

    int anneal_to_R(int R_lim, int iters, Rng& rng) {
        int n = (int)seq.size(); int pk = 0; int cur_ov = eval_ov_pk(R_lim, pk);
        if (cur_ov == 0) return 0;
        auto sc_fn = [&](int ov, int p) -> double { int ex = std::max(0, p - R_lim); return (double)ov + 3.5 * ex * ex; };
        double curE = sc_fn(cur_ov, pk), bestE = curE;
        int best_ov = cur_ov;
        std::vector<int> bseq = seq, bda = da, bdb = db, bop = op;

        idxOf.assign(A.n, -1); for (int i = 0; i < n; ++i) idxOf[seq[i]] = i;
        users.assign(A.n, {});
        for (int x : seq) { users[da[x]].push_back(x); if (db[x] != da[x]) users[db[x]].push_back(x); }
        auto rm_u = [&](int p, int x) { auto& v = users[p]; for (size_t i = 0; i < v.size(); ++i) if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; } };

        // WAVE-2.1: BOTTLENECK-TARGETED PICK (72% focus directly on nodes crossing overflow steps!)
        auto pick_idx = [&]() -> int {
            if (cur_ov <= 0 || rng(100) >= 72) return (int)rng((u64)n);
            int hot[512]; int nh = 0;
            for (int i = 0; i < n && nh < 512; ++i) if (need_arr[i] > R_lim) hot[nh++] = i;
            if (nh == 0) return (int)rng((u64)n);
            int piv = hot[rng((u64)nh)];
            if (rng(2) == 0) {
                int lo = std::max(0, piv - 14), hi = std::min(n - 1, piv + 14);
                return lo + (int)rng((u64)(hi - lo + 1));
            }
            int cross[512]; int nc = 0;
            for (int i = 0; i <= piv && nc < 512; ++i) if (lastU[seq[i]] >= piv) cross[nc++] = i;
            return nc > 0 ? cross[rng((u64)nc)] : piv;
        };

        for (int it = 0; it < iters; ++it) {
            double T = 2.4 * std::pow(0.012, (double)it / iters);
            int i = pick_idx(), x = seq[i];
            if (rng(5) == 0) {
                auto& R = A.rec_of[x]; if (R.size() < 2) continue;
                const Rec& r = A.recs[R[rng(R.size())]];
                if (idxOf[r.a] >= i || idxOf[r.b] >= i || (r.a == da[x] && r.b == db[x] && r.op == op[x])) continue;
                int oa = da[x], ob = db[x], oo = op[x]; da[x] = r.a; db[x] = r.b; op[x] = r.op;
                int npk = 0; int nov = eval_ov_pk(R_lim, npk); double nE = sc_fn(nov, npk);
                if (nE <= curE || rng.u() < std::exp((curE - nE) / T)) {
                    curE = nE; cur_ov = nov;
                    rm_u(oa, x); if (ob != oa) rm_u(ob, x);
                    users[r.a].push_back(x); if (r.b != r.a) users[r.b].push_back(x);
                    if (nE < bestE) { bestE = nE; best_ov = nov; bseq = seq; bda = da; bdb = db; bop = op; }
                    if (nov == 0) return 0;
                } else { da[x] = oa; db[x] = ob; op[x] = oo; }
                continue;
            }
            int lo = std::max(idxOf[da[x]], idxOf[db[x]]) + 1, hi = n - 1;
            for (int u : users[x]) hi = std::min(hi, idxOf[u] - 1);
            if (hi <= lo) continue;
            int j = (rng(4) == 0) ? (rng(2) ? lo : hi) : (lo + (int)rng((u64)(hi - lo + 1)));
            if (j == i) continue;
            auto mv = [&](int f, int t) { if (f < t) std::rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1); else std::rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1); };
            mv(i, j);
            int npk = 0; int nov = eval_ov_pk(R_lim, npk); double nE = sc_fn(nov, npk);
            if (nE <= curE || rng.u() < std::exp((curE - nE) / T)) {
                curE = nE; cur_ov = nov;
                for (int k = std::min(i, j); k <= std::max(i, j); ++k) idxOf[seq[k]] = k;
                if (nE < bestE) { bestE = nE; best_ov = nov; bseq = seq; bda = da; bdb = db; bop = op; }
                if (nov == 0) return 0;
            } else mv(j, i);
        }
        seq = bseq; da = bda; db = bdb; op = bop;
        return best_ov;
    }

    bool emit_exact(std::vector<Inst>& out) {
        int n = (int)seq.size(); std::fill(lastU.begin(), lastU.end(), -1);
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
            reg[x] = d; if (lastU[x] > i) occ[d] = x;
        }
        return verify_prog(P, out);
    }

    // WAVE-2 BREAKTHROUGH: DYNAMIC LIVE-OPERAND DERIVATION REBINDING + BELADY REMAT!
    // At step i, dynamically checks ALL recipes of x in A.rec_of[x]:
    //   - If ANY recipe has BOTH operands live right now (even if da[x]/db[x] was evicted!), REBINDS x for FREE!
    //   - Eviction prefers nodes whose remaining uses can be rebound or whose parents are LIVE (1-op remat)!
    bool emit_live_rebind_remat(std::vector<Inst>& out, int max_remats, int mode, Rng& rng) {
        if (max_remats < 0) return false;
        int n = (int)seq.size();
        std::vector<std::vector<int>> use_pos(A.n);
        for (int i = 0; i < n; ++i) { int x = seq[i]; use_pos[da[x]].push_back(i); if (db[x] != da[x]) use_pos[db[x]].push_back(i); }
        std::vector<int> reg(A.n, -1), occ(P.regs, -1), prot(A.n, 0);
        for (size_t k = 0; k < P.starts.size(); ++k) {
            int s = A.idx.get(P.starts[k]);
            if (s >= 0 && reg[s] < 0 && !use_pos[s].empty()) { reg[s] = (int)k; occ[k] = s; }
        }
        auto next_u = [&](int v, int st) -> int { auto& up = use_pos[v]; auto it = std::upper_bound(up.begin(), up.end(), st); return it == up.end() ? INT_MAX : *it; };
        auto live_miss = [&](int v) -> int {
            int bm = 3;
            for (int rid : A.rec_of[v]) {
                const Rec& r = A.recs[rid]; if (r.a == v || r.b == v) continue;
                int m = (reg[r.a] < 0 ? 1 : 0) + (r.b != r.a && reg[r.b] < 0 ? 1 : 0);
                if (m < bm) { bm = m; if (!bm) break; }
            }
            return bm;
        };

        int remats = 0; out.clear(); out.reserve(n + max_remats);
        auto get_slot = [&](int st) -> int {
            for (int r = 0; r < P.regs; ++r) if (occ[r] < 0) return r;
            for (int r = 0; r < P.regs; ++r) { int v = occ[r]; if (v >= 0 && !prot[v] && next_u(v, st) == INT_MAX) { reg[v] = -1; occ[r] = -1; return r; } }
            int br = -1; double bs = -1e18;
            for (int r = 0; r < P.regs; ++r) {
                int v = occ[r]; if (v < A.nS || prot[v]) continue;
                int nu = next_u(v, st); if (nu == INT_MAX) return r;
                int lm = live_miss(v);
                double sc = (double)nu - lm * (mode == 0 ? 450.0 : (mode == 1 ? 150.0 : 900.0)) + (mode >= 2 ? 35.0 * rng.u() : 0.0);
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
            // DYNAMIC LIVE-OPERAND REBINDING: pick best recipe for x among ALL valid recipes in A.rec_of[x]!
            int best_a = da[x], best_b = db[x], best_op = op[x];
            int best_miss = (reg[best_a] < 0 ? 1 : 0) + (best_b != best_a && reg[best_b] < 0 ? 1 : 0);
            int best_dying = 0;
            if (best_miss == 0) {
                best_dying = (next_u(best_a, i) == INT_MAX ? 1 : 0) + (best_b != best_a && next_u(best_b, i) == INT_MAX ? 1 : 0);
            }
            for (int rid : A.rec_of[x]) {
                const Rec& rc = A.recs[rid];
                if (rc.a == x || rc.b == x) continue;
                int m = (reg[rc.a] < 0 ? 1 : 0) + (rc.b != rc.a && reg[rc.b] < 0 ? 1 : 0);
                if (m < best_miss) {
                    best_miss = m; best_a = rc.a; best_b = rc.b; best_op = rc.op;
                    best_dying = (m == 0) ? ((next_u(rc.a, i) == INT_MAX ? 1 : 0) + (rc.b != rc.a && next_u(rc.b, i) == INT_MAX ? 1 : 0)) : 0;
                } else if (m == 0 && best_miss == 0) {
                    int dy = (next_u(rc.a, i) == INT_MAX ? 1 : 0) + (rc.b != rc.a && next_u(rc.b, i) == INT_MAX ? 1 : 0);
                    if (dy > best_dying) { best_dying = dy; best_a = rc.a; best_b = rc.b; best_op = rc.op; }
                }
            }

            if (!ensure(best_a, i - 1, 0)) return false;
            prot[best_a]++;
            if (!ensure(best_b, i - 1, 0)) { prot[best_a]--; return false; }
            prot[best_b]++;
            int ra = reg[best_a], rb = reg[best_b];
            prot[best_a]--; prot[best_b]--;
            // Free dead registers (including both best_a/best_b AND original da[x]/db[x] if last use == i!)
            if (next_u(best_a, i) == INT_MAX && !prot[best_a] && reg[best_a] >= 0) { occ[reg[best_a]] = -1; reg[best_a] = -1; }
            if (best_b != best_a && next_u(best_b, i) == INT_MAX && !prot[best_b] && reg[best_b] >= 0) { occ[reg[best_b]] = -1; reg[best_b] = -1; }
            if (next_u(da[x], i) == INT_MAX && !prot[da[x]] && reg[da[x]] >= 0) { occ[reg[da[x]]] = -1; reg[da[x]] = -1; }
            if (next_u(db[x], i) == INT_MAX && !prot[db[x]] && reg[db[x]] >= 0) { occ[reg[db[x]]] = -1; reg[db[x]] = -1; }

            int d = get_slot(i); if (d < 0) return false;
            out.push_back({ID_TO_OP[best_op], (u8)ra, (u8)rb, (u8)d});
            if (next_u(x, i) != INT_MAX) { reg[x] = d; occ[d] = x; }
            if (remats > max_remats) return false;
        }
        return verify_prog(P, out);
    }

    bool build_template_seq(const std::vector<u64>& V, const std::vector<u64>& order_hint,
                            const std::unordered_map<u64, std::tuple<int, u64, u64>>* pref_rec = nullptr) {
        A.build(P, V); int n = A.n; lastU.assign(n, -1);
        std::vector<double> prio(n, 1e18);
        std::vector<int> oa(n, -1), ob(n, -1), oo(n, -1);
        for (int i = 0; i < A.nS; ++i) prio[i] = -1.0;
        for (size_t t = 0; t < order_hint.size(); ++t) {
            int k = A.idx.get(order_hint[t]);
            if (k >= A.nS && prio[k] > 1e17) prio[k] = (double)t;
        }
        if (pref_rec) {
            for (int v = A.nS; v < n; ++v) {
                auto it = pref_rec->find(A.val[v]);
                if (it != pref_rec->end()) {
                    auto [opid, va, vb] = it->second;
                    int ka = A.idx.get(va), kb = A.idx.get(vb);
                    if (ka >= 0 && kb >= 0 && ka != v && kb != v) { oa[v] = ka; ob[v] = kb; oo[v] = opid; }
                }
            }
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
                int w = A.owner[rid]; if (!done[w] && !inq[w]) { inq[w] = 1; pq.push({prio[w], w}); }
            }
        };
        for (int i = 0; i < A.nS; ++i) finish(i);
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0); seq.clear();
        while (!pq.empty()) {
            int v = pq.top().second; pq.pop(); if (done[v]) continue;
            if (oa[v] >= 0 && done[oa[v]] && done[ob[v]]) { da[v] = oa[v]; db[v] = ob[v]; op[v] = oo[v]; }
            else {
                int bestR = -1; double bk = -1e18;
                for (int rid : A.rec_of[v]) {
                    const Rec& r = A.recs[rid]; if (!done[r.a] || !done[r.b]) continue;
                    double k = std::max(prio[r.a], prio[r.b]);
                    if (bestR < 0 || k > bk) { bk = k; bestR = rid; }
                }
                if (bestR < 0) return false;
                const Rec& r = A.recs[bestR]; da[v] = r.a; db[v] = r.b; op[v] = r.op;
            }
            seq.push_back(v); finish(v);
        }
        return (int)seq.size() == n - A.nS;
    }

    bool forward_beam(int width, int slack, Rng& rng, bool use_cur_sup = false) {
        int n = A.n; lastU.assign(n, -1);
        if (!use_cur_sup) {
            if (C.run(A, nullptr, &rng) != n) return false;
            da.assign(n, -1); db.assign(n, -1); op.assign(n, 0);
            for (int v = A.nS; v < n; ++v) { const Rec& r = A.recs[C.sup[v]]; da[v] = r.a; db[v] = r.b; op[v] = r.op; }
        }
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
                    int need = curS[si].live - dying + 1;
                    if (need > P.regs + slack) continue;
                    int nl = curS[si].live - dying + (hasC[v] ? 1 : 0);
                    cand.push_back({nl + (need > P.regs ? 3.0 * (need - P.regs) : 0.0) + 0.30 * rng.u(), si, v, nl, curS[si].h ^ zob[v]});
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

    // Try to repair & emit a valid <=P.regs program shorter than `max_len`!
    bool try_bank_exact(const std::vector<u64>& V, const std::vector<u64>& order_hint,
                        const std::unordered_map<u64, std::tuple<int, u64, u64>>* pref_rec,
                        int max_len, std::vector<Inst>& out, Rng& rng, bool deep = true) {
        if ((int)V.size() >= max_len) return false;
        int rbud = max_len - 1 - (int)V.size();
        if (build_template_seq(V, order_hint, pref_rec)) {
            int ov = anneal_to_R(P.regs, deep ? 110000 : 18000, rng);
            if (ov == 0 && emit_exact(out) && (int)out.size() < max_len) return true;
            // Dynamic Live-Operand Derivation Rebinding + Belady Remat!
            for (int m = 0; m < (deep ? 8 : 3); ++m) {
                if (emit_live_rebind_remat(out, std::min(rbud, 12), m, rng) && (int)out.size() < max_len) return true;
            }
            if (deep && ov <= 40) {
                for (int sl : {0, 2}) {
                    if (forward_beam(sl == 0 ? 384 : 192, sl, rng, true)) {
                        if (anneal_to_R(P.regs, 25000, rng) == 0 && emit_exact(out) && (int)out.size() < max_len) return true;
                        for (int m = 0; m < 4; ++m)
                            if (emit_live_rebind_remat(out, std::min(rbud, 12), m, rng) && (int)out.size() < max_len) return true;
                    }
                }
            }
        }
        if (!deep) return false;
        // Fallback random-support beam!
        for (int w : {192, 512}) {
            if (forward_beam(w, 0, rng, false) && anneal_to_R(P.regs, 25000, rng) == 0 && emit_exact(out) && (int)out.size() < max_len) return true;
        }
        return false;
    }

    // Fast check if V fits within relaxed ceiling `P.regs + slack` (returns updated order_hint!)
    bool check_relaxed_walk(const std::vector<u64>& V, const std::vector<u64>& order_hint,
                            const std::unordered_map<u64, std::tuple<int, u64, u64>>* pref_rec,
                            int slack, int sa_iters, std::vector<u64>& new_hint,
                            std::unordered_map<u64, std::tuple<int, u64, u64>>& new_rec, Rng& rng) {
        if (!build_template_seq(V, order_hint, pref_rec)) return false;
        int ov = anneal_to_R(P.regs + slack, sa_iters, rng);
        if (ov > 0) return false;
        new_hint.clear(); new_hint.reserve(seq.size());
        new_rec.clear(); new_rec.reserve(seq.size() * 2 + 16);
        for (int v : seq) {
            new_hint.push_back(A.val[v]);
            new_rec[A.val[v]] = {op[v], A.val[da[v]], A.val[db[v]]};
        }
        return true;
    }
};

// ============================================================================
// FULL-PROGRAM L1(A) SORTED INDEX + LOCALITY-RANKED TWO-POINTER L1*L1 + POLLARD-RHO
// ============================================================================
struct L1Index {
    FastMap map; std::vector<u64> vals, sorted; std::vector<int> cnt; std::vector<std::array<int, 4>> rec;
    void build(const ValueDAG& A) {
        int n = A.n; u64 L = A.L;
        map.reserve((size_t)n * n * 2 + 64); vals.clear(); cnt.clear(); rec.clear();
        auto put = [&](u64 w, int i, int j) {
            if (A.idx.get(w) >= 0) return;
            int e = map.get(w);
            if (e < 0) { e = (int)vals.size(); map.put(w, e); vals.push_back(w); cnt.push_back(0); rec.push_back({-1, -1, -1, -1}); }
            int c = cnt[e]++;
            if (c == 0) { rec[e][0] = i; rec[e][1] = j; } else if (c == 1) { rec[e][2] = i; rec[e][3] = j; }
        };
        for (int i = 0; i < n; ++i) {
            u64 a = A.val[i];
            for (int j = i; j < n; ++j) {
                u64 b = A.val[j];
                if (a <= L - b) put(a + b, i, j);
                if (a != b) put(a > b ? a - b : b - a, i, j);
                if ((u128)a * b <= L) put(a * b, i, j);
                if (a >= b) { if (a % b == 0) put(a / b, i, j); } else if (b % a == 0) put(b / a, i, j);
            }
        }
        sorted = vals; std::sort(sorted.begin(), sorted.end());
    }
};

struct ConeCtx {
    const ValueDAG* A = nullptr; const L1Index* LC = nullptr; const u8* rm = nullptr; u64 L = 0;
    std::vector<u64> avVals, E; FastSet L1E; Rng* rng = nullptr;
    const std::vector<int>* node_pos = nullptr; int hub_cut = 42;

    void setup(const ValueDAG& a, const L1Index& lc, const u8* removed, Rng& r, const std::vector<int>* npos) {
        A = &a; LC = &lc; rm = removed; L = a.L; rng = &r; node_pos = npos;
        avVals.clear(); for (int i = 0; i < a.n; ++i) if (!rm[i]) avVals.push_back(a.val[i]);
        E.clear(); L1E.reserve(64);
    }
    inline bool inE(u64 x) const { for (u64 e : E) if (e == x) return true; return false; }
    inline bool inA(u64 x) const { int k = A->idx.get(x); return k >= 0 && !rm[k]; }
    inline bool avail(u64 x) const { return inA(x) || inE(x); }
    inline int l1_pen(u64 x, int tpos) const {
        if (!node_pos || tpos < 0) return 0;
        int e = LC->map.get(x); if (e < 0) return 0;
        const auto& q = LC->rec[e];
        auto pc = [&](int i) -> int { if (i < 0 || i >= (int)node_pos->size()) return 0; int p = (*node_pos)[i]; if (p <= hub_cut) return 0; int d = std::abs(p - tpos); return d <= 55 ? 0 : d - 55; };
        int p1 = (!rm[q[0]] && !rm[q[1]]) ? (pc(q[0]) + pc(q[1])) : 9999;
        if (q[2] >= 0 && !rm[q[2]] && !rm[q[3]]) p1 = std::min(p1, pc(q[2]) + pc(q[3]));
        return p1;
    }
    inline int av_pen(u64 x, int tpos) const {
        if (!node_pos || tpos < 0) return 0;
        int k = A->idx.get(x); if (k < 0 || k >= (int)node_pos->size()) return 0;
        int p = (*node_pos)[k]; if (p <= hub_cut) return 0; int d = std::abs(p - tpos); return d <= 55 ? 0 : d - 55;
    }
    bool slow_d1(u64 x) const {
        for (u64 b : avVals) { u64 c[6]; int k = inv_ops(x, b, L, c); for (int t = 0; t < k; ++t) if (inA(c[t])) return true; }
        if (x == 1) return true;
        if ((x & 1) == 0 && inA(x >> 1)) return true;
        u64 s = isqrt64(x); if (s > 1 && s * s == x && inA(s)) return true;
        return false;
    }
    inline bool d1(u64 x) const {
        if (!E.empty() && L1E.has(x)) return true;
        int k = A->idx.get(x);
        if (k >= 0) { for (int rid : A->rec_of[k]) { const Rec& r = A->recs[rid]; if (!rm[r.a] && !rm[r.b]) return true; } return false; }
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
        auto po = [&](u64 a, u64 b) {
            if (a <= L - b) put(a + b);
            if (a != b) put(a > b ? a - b : b - a);
            if ((u128)a * b <= L) put(a * b);
            if (a >= b) { if (a % b == 0) put(a / b); } else if (b % a == 0) put(b / a);
        };
        for (size_t i = 0; i < E.size(); ++i) { for (u64 b : avVals) po(E[i], b); for (size_t j = 0; j <= i; ++j) po(E[i], E[j]); }
    }
    template <class F> inline void for_avail(F&& f) const {
        size_t n = avVals.size(), st = n ? (size_t)(*rng)(n) : 0;
        for (size_t t = 0; t < n; ++t) if (f(avVals[(st + t) % n])) return;
        for (u64 e : E) if (f(e)) return;
    }
    bool single1(u64 r, std::vector<u64>& H) const {
        bool ok = false;
        auto tx = [&](u64 x) -> bool { if (x == r || avail(x)) return false; if (d1(x)) { H.assign(1, x); return true; } return false; };
        for_avail([&](u64 b) { u64 c[6]; int k = inv_ops(r, b, L, c); for (int i = 0; i < k; ++i) if (tx(c[i])) { ok = true; return true; } return false; });
        if (ok) return true;
        if ((r & 1) == 0 && tx(r >> 1)) return true;
        u64 s = isqrt64(r); if (s > 1 && s * s == r && tx(s)) return true;
        return false;
    }
    bool in_L2(u64 z, std::vector<u64>& H, size_t capc) const {
        bool ok = false; size_t cnt = 0;
        for_avail([&](u64 c) {
            if (++cnt > capc) return true;
            u64 yc[6]; int ky = inv_ops(z, c, L, yc);
            for (int j = 0; j < ky; ++j) { u64 y = yc[j]; if (y == z || avail(y)) continue; if (d1(y)) { H.assign(1, y); ok = true; return true; } }
            return false;
        });
        if (ok) return true;
        if ((z & 1) == 0) { u64 y = z >> 1; if (!avail(y) && d1(y)) { H.assign(1, y); return true; } }
        u64 s = isqrt64(z); if (s > 1 && s * s == z && !avail(s) && d1(s)) { H.assign(1, s); return true; }
        return false;
    }
    bool solve2(u64 r, std::vector<u64>& H, size_t capc = 128) const {
        const auto& S = LC->sorted; int n = (int)S.size();
        if (n > 0) {
            int l = 0, hi = n - 1;
            while (l <= hi) {
                u128 p = (u128)S[l] * S[hi];
                if (p == r) {
                    if (S[l] != r && S[hi] != r && !avail(S[l]) && !avail(S[hi]) && d1(S[l]) && d1(S[hi])) {
                        H = (S[l] == S[hi]) ? std::vector<u64>{S[l]} : std::vector<u64>{S[l], S[hi]}; return true;
                    }
                    ++l; --hi;
                } else if (p < r) ++l; else --hi;
            }
            l = 0; hi = n - 1;
            while (l <= hi) {
                u64 s = S[l] + S[hi];
                if (s == r) {
                    if (S[l] != r && S[hi] != r && !avail(S[l]) && !avail(S[hi]) && d1(S[l]) && d1(S[hi])) {
                        H = (S[l] == S[hi]) ? std::vector<u64>{S[l]} : std::vector<u64>{S[l], S[hi]}; return true;
                    }
                    ++l; --hi;
                } else if (s < r) ++l; else --hi;
            }
            int i = 0, j = 0;
            while (i < n && j < n) {
                if (S[j] < r || S[j] - r < S[i]) ++j;
                else if (S[j] - r > S[i]) ++i;
                else {
                    if (S[j] != r && S[i] != r && !avail(S[j]) && !avail(S[i]) && d1(S[j]) && d1(S[i])) { H = {S[i], S[j]}; return true; }
                    ++i; ++j;
                }
            }
        }
        bool ok = false; std::vector<u64> h1; FastSet seen; seen.reserve(64);
        auto tz = [&](u64 z) -> bool { if (z == r || avail(z) || !seen.insert(z) || d1(z)) return false; if (in_L2(z, h1, capc) && h1[0] != r) { H = {h1[0], z}; return true; } return false; };
        for_avail([&](u64 b) { u64 zc[6]; int kz = inv_ops(r, b, L, zc); for (int k = 0; k < kz; ++k) if (tz(zc[k])) { ok = true; return true; } return false; });
        if (ok) return true;
        if ((r & 1) == 0 && tz(r >> 1)) return true;
        u64 sq = isqrt64(r); if (sq > 1 && sq * sq == r && tz(sq)) return true;
        return false;
    }
    void scan_L1L1(u64 T, int hmax, int tpos, std::vector<std::vector<u64>>& out, int max_c = 8) const {
        if (hmax < 3 || LC->sorted.empty()) return;
        const auto& S = LC->sorted; int n = (int)S.size();
        u64 maxA = 0; for (u64 v : avVals) if (v > maxA) maxA = v; for (u64 v : E) if (v > maxA) maxA = v;
        u64 maxL1 = S.back(), mdo = (hmax >= 4) ? std::max(maxA, maxL1) : maxA;
        u64 lop = (T > mdo) ? (T - mdo) : 1;
        int l = (int)(std::lower_bound(S.begin(), S.end(), maxL1 ? lop / maxL1 : 0) - S.begin()), hi = n - 1;
        struct SP { int sz, pen; std::vector<u64> h; }; std::vector<SP> hits; hits.reserve(32);
        while (l <= hi) {
            u128 p128 = (u128)S[l] * S[hi];
            if (p128 <= L) {
                u64 p = (u64)p128;
                if (p != T) {
                    u64 diff = p > T ? p - T : T - p;
                    if (diff <= maxA && avail(diff)) {
                        if (!avail(S[l]) && !avail(S[hi]) && !avail(p) && S[l] != T && S[hi] != T && p != T && d1(S[l]) && d1(S[hi])) {
                            std::vector<u64> h = {S[l]}; if (S[hi] != S[l]) h.push_back(S[hi]); h.push_back(p);
                            if ((int)h.size() <= hmax) hits.push_back({(int)h.size(), l1_pen(S[l], tpos) + l1_pen(S[hi], tpos) + av_pen(diff, tpos), std::move(h)});
                        }
                    } else if (hmax >= 4 && diff <= maxL1 && diff != T) {
                        int de = LC->map.get(diff);
                        if (de >= 0) {
                            const auto& dq = LC->rec[de];
                            if (((!rm[dq[0]] && !rm[dq[1]]) || (dq[2] >= 0 && !rm[dq[2]] && !rm[dq[3]])) &&
                                !avail(S[l]) && !avail(S[hi]) && !avail(p) && S[l] != T && S[hi] != T && p != T && d1(S[l]) && d1(S[hi])) {
                                std::vector<u64> h = {S[l]}; if (S[hi] != S[l]) h.push_back(S[hi]); h.push_back(p);
                                if (diff != S[l] && diff != S[hi] && diff != p) h.push_back(diff);
                                if ((int)h.size() <= hmax) hits.push_back({(int)h.size(), l1_pen(S[l], tpos) + l1_pen(S[hi], tpos) + l1_pen(diff, tpos), std::move(h)});
                            }
                        }
                    }
                }
            }
            if (p128 < T) ++l; else --hi;
        }
        std::sort(hits.begin(), hits.end(), [](const SP& a, const SP& b){ return a.sz != b.sz ? a.sz < b.sz : a.pen < b.pen; });
        for (auto& sp : hits) { if ((int)out.size() >= max_c) break; out.push_back(std::move(sp.h)); }
    }
    // WAVE-2 BREAKTHROUGH A: DOUBLE-PRODUCT MITM `T = (x1*y1) ± (x2*y2)` (`x_i,y_i in A U L1`, 3..6 helpers!)
    // Finds closest P1 = a*s (base=2) & P1 = s1*s2 (base=3) to T, then solves residual R1 = |T - P1|
    // via A, L1, A*L1, or bounded two-pointer exact L1*L1 / L1+L1!
    mutable i64 dp_hits = 0, md_hits = 0;

    bool exact_L1L1_prod(u64 R, u64& u_out, u64& v_out) const {
        const auto& S = LC->sorted; int n = (int)S.size();
        if (n == 0 || R < 4) return false;
        int hi = (int)(std::upper_bound(S.begin(), S.end(), R) - S.begin()) - 1;
        if (hi < 0 || (u128)S[hi] * S[hi] < R) return false;
        u64 lo_val = (R + S[hi] - 1) / S[hi];
        int l = (int)(std::lower_bound(S.begin(), S.end(), lo_val) - S.begin());
        while (l <= hi) {
            u128 p = (u128)S[l] * S[hi];
            if (p == R) {
                if (S[l] != R && S[hi] != R && !avail(S[l]) && !avail(S[hi]) && d1(S[l]) && d1(S[hi])) {
                    u_out = S[l]; v_out = S[hi]; return true;
                }
                ++l; --hi;
            } else if (p < R) ++l; else --hi;
        }
        return false;
    }

    bool exact_L1L1_sum(u64 R, u64& u_out, u64& v_out) const {
        const auto& S = LC->sorted; int n = (int)S.size();
        if (n == 0 || R < 2 || R > S.back() * 2ULL) return false;
        int hi = (int)(std::upper_bound(S.begin(), S.end(), R) - S.begin()) - 1;
        if (hi < 0 || S[hi] * 2ULL < R) return false;
        u64 lo_val = (R > S[hi]) ? (R - S[hi]) : 0;
        int l = (int)(std::lower_bound(S.begin(), S.end(), lo_val) - S.begin());
        while (l <= hi) {
            u64 s = S[l] + S[hi];
            if (s == R) {
                if (S[l] != R && S[hi] != R && !avail(S[l]) && !avail(S[hi]) && d1(S[l]) && d1(S[hi])) {
                    u_out = S[l]; v_out = S[hi]; return true;
                }
                ++l; --hi;
            } else if (s < R) ++l; else --hi;
        }
        return false;
    }

    void scan_double_prod(u64 T, int hmax, int tpos, std::vector<std::vector<u64>>& out, int max_c = 8) const {
        if (hmax < 3 || LC->sorted.empty() || T < 64) return;
        const auto& S = LC->sorted; int n = (int)S.size();
        struct Prim { u64 diff, p, h1, h2; int base_c, pen; };
        std::vector<Prim> prims; prims.reserve(256);

        // 1) A * L1 closest products (base_c = 2: s, p) — O(|A| log |S|) = 0.02 ms!
        for (u64 a : avVals) {
            if (a < 2 || a > T) continue;
            u64 q = T / a;
            int idx = (int)(std::lower_bound(S.begin(), S.end(), q) - S.begin());
            for (int d = -2; d <= 2; ++d) {
                int j = idx + d; if (j < 0 || j >= n) continue;
                u64 s = S[j];
                if ((u128)a * s > L) continue;
                u64 p = a * s; if (p == T || avail(p) || avail(s)) continue;
                u64 diff = (p > T) ? (p - T) : (T - p);
                if (diff == 0 || diff >= T) continue;
                prims.push_back({diff, p, s, 0, 2, av_pen(a, tpos) + l1_pen(s, tpos)});
            }
        }

        // 2) L1 * L1 closest products (base_c = 3: s1, s2, p) — single O(|S|) two-pointer = 0.15 ms!
        if (hmax >= 5) {
            int l = 0, hi = n - 1;
            // Start l near T / S[hi]
            u64 q0 = (S[hi] > 0) ? (T / S[hi]) : 0;
            if (q0 > 0) l = std::max(0, (int)(std::lower_bound(S.begin(), S.end(), q0) - S.begin()) - 1);
            std::vector<Prim> l1p; l1p.reserve(128);
            u64 worst_d = ULLONG_MAX;
            while (l <= hi) {
                u128 p128 = (u128)S[l] * S[hi];
                if (p128 <= L) {
                    u64 p = (u64)p128;
                    u64 diff = (p > T) ? (p - T) : (T - p);
                    if (diff > 0 && diff < worst_d && diff < (T >> 3)) {
                        if (p != T && S[l] != T && S[hi] != T && !avail(p) && !avail(S[l]) && !avail(S[hi]) && d1(S[l]) && d1(S[hi])) {
                            int bc = (S[l] == S[hi]) ? 2 : 3;
                            l1p.push_back({diff, p, S[l], (S[l] == S[hi] ? 0ULL : S[hi]), bc, l1_pen(S[l], tpos) + l1_pen(S[hi], tpos)});
                            if (l1p.size() >= 120) {
                                std::nth_element(l1p.begin(), l1p.begin() + 48, l1p.end(), [](const Prim& x, const Prim& y){ return x.diff < y.diff; });
                                l1p.resize(48);
                                worst_d = 0; for (const auto& q : l1p) if (q.diff > worst_d) worst_d = q.diff;
                            }
                        }
                    }
                }
                if (p128 < T) ++l; else --hi;
            }
            for (auto& q : l1p) prims.push_back(q);
        }

        if (prims.empty()) return;
        std::sort(prims.begin(), prims.end(), [](const Prim& x, const Prim& y){
            if (x.base_c != y.base_c && x.diff < (1ULL << 36) && y.diff < (1ULL << 36)) return x.base_c < y.base_c;
            return x.diff < y.diff;
        });
        int ncheck = std::min((int)prims.size(), 80);

        struct DPRes { int sz, pen; std::vector<u64> h; };
        std::vector<DPRes> hits;
        auto add_unique = [&](std::vector<u64>& h, u64 v) {
            if (!v || v == T || avail(v)) return;
            if (std::find(h.begin(), h.end(), v) == h.end()) h.push_back(v);
        };

        for (int idx = 0; idx < ncheck && (int)hits.size() < max_c; ++idx) {
            const auto& pr = prims[idx];
            if (!d1(pr.h1) || (pr.h2 && !d1(pr.h2))) continue;
            int rem = hmax - pr.base_c;
            if (rem < 0) continue;
            u64 R = pr.diff;
            if (avail(R)) {
                std::vector<u64> h; add_unique(h, pr.h1); add_unique(h, pr.h2); add_unique(h, pr.p);
                if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), pr.pen, std::move(h)}); ++dp_hits; }
                continue;
            }
            if (rem >= 1 && d1(R)) {
                std::vector<u64> h; add_unique(h, pr.h1); add_unique(h, pr.h2); add_unique(h, pr.p); add_unique(h, R);
                if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), pr.pen + l1_pen(R, tpos), std::move(h)}); ++dp_hits; }
                continue;
            }
            if (rem >= 2) {
                bool got2 = false;
                // Check R = a2 * s2 (a2 in A, s2 in L1 -> +2 helpers: s2, R!)
                for (u64 a2 : avVals) {
                    if (a2 < 2 || a2 > R || (R % a2) != 0) continue;
                    u64 s2 = R / a2;
                    if (s2 > 1 && s2 != T && !avail(s2) && d1(s2)) {
                        std::vector<u64> h; add_unique(h, pr.h1); add_unique(h, pr.h2); add_unique(h, pr.p); add_unique(h, s2); add_unique(h, R);
                        if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), pr.pen + av_pen(a2, tpos) + l1_pen(s2, tpos), std::move(h)}); ++dp_hits; got2 = true; break; }
                    }
                }
                if (got2) continue;
            }
            if (rem >= 3) {
                u64 u2 = 0, v2 = 0;
                if (exact_L1L1_prod(R, u2, v2) || exact_L1L1_sum(R, u2, v2)) {
                    std::vector<u64> h; add_unique(h, pr.h1); add_unique(h, pr.h2); add_unique(h, pr.p);
                    add_unique(h, u2); add_unique(h, v2); add_unique(h, R);
                    if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), pr.pen + l1_pen(u2, tpos) + l1_pen(v2, tpos), std::move(h)}); ++dp_hits; }
                }
            }
        }
        std::sort(hits.begin(), hits.end(), [](const DPRes& a, const DPRes& b){ return a.sz != b.sz ? a.sz < b.sz : a.pen < b.pen; });
        for (auto& r : hits) { if ((int)out.size() >= max_c) break; out.push_back(std::move(r.h)); }
    }

    // WAVE-2 BREAKTHROUGH B (v5): FULL L1-MODDIV `T = q * d ± a` (`d in A U L1, a in A U L1, d | (T ± a)`)!
    // Scans ALL d in A (d_cost=0) AND ALL d in LC->sorted (50K values, d_cost=1) with O(1) hash check
    // on T % d and d - (T % d), then solves quotient q via A, L1, A*L1, L1*L1, or scan_L1L1 (3..6 helpers)!
    void scan_moddiv_l1l1(u64 T, int hmax, int tpos, std::vector<std::vector<u64>>& out, int max_c = 10) const {
        if (hmax < 3 || LC->sorted.empty() || T < 256) return;
        struct QCand { u64 q, d, a, P; int d_cost, a_cost, pen; };
        std::vector<QCand> qc; qc.reserve(512);

        // 1) d in A (d_cost = 0!)
        for (u64 d : avVals) {
            if (d < 7 || d > (T >> 3)) continue;
            u64 rm = T % d, ru = d - rm;
            int dp = av_pen(d, tpos);
            if (rm > 0) {
                if (avail(rm)) qc.push_back({(T - rm) / d, d, rm, T - rm, 0, 0, dp + av_pen(rm, tpos)});
                else if (d1(rm)) qc.push_back({(T - rm) / d, d, rm, T - rm, 0, 1, dp + l1_pen(rm, tpos)});
            }
            if (ru > 0 && ru < d && T <= L - ru) {
                if (avail(ru)) qc.push_back({(T + ru) / d, d, ru, T + ru, 0, 0, dp + av_pen(ru, tpos)});
                else if (d1(ru)) qc.push_back({(T + ru) / d, d, ru, T + ru, 0, 1, dp + l1_pen(ru, tpos)});
            }
            if (d >= 64) {
                for (u64 a : avVals) {
                    if (a == 0 || a == rm || a == ru) continue;
                    u64 am = a % d;
                    if (a < T && am == rm) qc.push_back({(T - a) / d, d, a, T - a, 0, 0, dp + av_pen(a, tpos)});
                    else if (T <= L - a && am == ru) qc.push_back({(T + a) / d, d, a, T + a, 0, 0, dp + av_pen(a, tpos)});
                }
            }
        }

        // 2) FULL L1 DIVISOR SCAN: d in LC->sorted (`50,000` values, d_cost = 1!) -> 0.4ms for 500 exact reductions!
        const auto& S = LC->sorted; int nS = (int)S.size();
        int i_lo = (int)(std::lower_bound(S.begin(), S.end(), std::max<u64>(256, T >> 44)) - S.begin());
        int i_hi = (int)(std::upper_bound(S.begin(), S.end(), T >> 4) - S.begin());
        int stride = (i_hi - i_lo > 28000) ? ((i_hi - i_lo) / 28000) : 1;
        int off = stride > 1 ? (int)(*rng)((u64)stride) : 0;
        for (int idx = i_lo + off; idx < i_hi; idx += stride) {
            u64 d = S[idx];
            u64 rm = T % d;
            if (rm == 0) continue; // exact divisor already handled elsewhere
            u64 ru = d - rm;
            // Check rm in A (a_cost=0) or L1 (a_cost=1)
            bool rm_A = avail(rm);
            int rm_L1 = (!rm_A && hmax >= 5) ? LC->map.get(rm) : -1;
            if (rm_A || rm_L1 >= 0) {
                if (d1(d) && (rm_A || d1(rm))) {
                    int ac = rm_A ? 0 : 1;
                    int pen = l1_pen(d, tpos) + (rm_A ? av_pen(rm, tpos) : l1_pen(rm, tpos));
                    qc.push_back({(T - rm) / d, d, rm, T - rm, 1, ac, pen});
                }
            }
            if (T <= L - ru) {
                bool ru_A = avail(ru);
                int ru_L1 = (!ru_A && hmax >= 5) ? LC->map.get(ru) : -1;
                if (ru_A || ru_L1 >= 0) {
                    if (d1(d) && (ru_A || d1(ru))) {
                        int ac = ru_A ? 0 : 1;
                        int pen = l1_pen(d, tpos) + (ru_A ? av_pen(ru, tpos) : l1_pen(ru, tpos));
                        qc.push_back({(T + ru) / d, d, ru, T + ru, 1, ac, pen});
                    }
                }
            }
            if (qc.size() >= 1400) break;
        }

        if (qc.empty()) return;
        // Sort by (base_cost + log2(q)/16) so cheapest & smallest quotients q are solved FIRST!
        std::sort(qc.begin(), qc.end(), [](const QCand& x, const QCand& y) {
            int bx = (x.d_cost + x.a_cost) * 16 + (64 - __builtin_clzll(x.q | 1));
            int by = (y.d_cost + y.a_cost) * 16 + (64 - __builtin_clzll(y.q | 1));
            if (bx != by) return bx < by;
            return x.pen < y.pen;
        });

        struct MDHit { int sz, pen; std::vector<u64> h; };
        std::vector<MDHit> hits; hits.reserve(16);
        int nq = std::min((int)qc.size(), 160);
        auto add_unique = [&](std::vector<u64>& h, u64 v) {
            if (!v || v == T || avail(v)) return;
            if (std::find(h.begin(), h.end(), v) == h.end()) h.push_back(v);
        };
        for (int i = 0; i < nq && (int)hits.size() < max_c; ++i) {
            const auto& c = qc[i];
            if (c.q < 4 || c.P == T) continue;
            int base = c.d_cost + c.a_cost + (avail(c.P) ? 0 : 1);
            int rem = hmax - base;
            if (rem < 0) continue;
            if (avail(c.q)) {
                std::vector<u64> h; if (c.d_cost) add_unique(h, c.d); if (c.a_cost) add_unique(h, c.a); add_unique(h, c.P);
                if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), c.pen, std::move(h)}); ++md_hits; continue; }
            }
            if (rem >= 1 && d1(c.q)) {
                std::vector<u64> h; if (c.d_cost) add_unique(h, c.d); if (c.a_cost) add_unique(h, c.a); add_unique(h, c.q); add_unique(h, c.P);
                if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), c.pen + l1_pen(c.q, tpos), std::move(h)}); ++md_hits; continue; }
            }
            if (rem >= 2) {
                // Fast check q = a2 * s2 (a2 in A, s2 in L1 -> +2 helpers: s2, q!)
                bool got2 = false;
                for (u64 a2 : avVals) {
                    if (a2 < 2 || a2 > c.q || (c.q % a2) != 0) continue;
                    u64 s2 = c.q / a2;
                    if (s2 > 1 && s2 != T && !avail(s2) && d1(s2)) {
                        std::vector<u64> h; if (c.d_cost) add_unique(h, c.d); if (c.a_cost) add_unique(h, c.a);
                        add_unique(h, s2); add_unique(h, c.q); add_unique(h, c.P);
                        if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), c.pen + av_pen(a2, tpos) + l1_pen(s2, tpos), std::move(h)}); ++md_hits; got2 = true; break; }
                    }
                }
                if (got2) continue;
                std::vector<u64> sh;
                if (single1(c.q, sh)) {
                    std::vector<u64> h; if (c.d_cost) add_unique(h, c.d); if (c.a_cost) add_unique(h, c.a);
                    add_unique(h, sh[0]); add_unique(h, c.q); add_unique(h, c.P);
                    if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), c.pen + l1_pen(sh[0], tpos), std::move(h)}); ++md_hits; continue; }
                }
            }
            if (rem >= 3) {
                u64 u2 = 0, v2 = 0;
                if (exact_L1L1_prod(c.q, u2, v2) || exact_L1L1_sum(c.q, u2, v2)) {
                    std::vector<u64> h; if (c.d_cost) add_unique(h, c.d); if (c.a_cost) add_unique(h, c.a);
                    add_unique(h, u2); add_unique(h, v2); add_unique(h, c.q); add_unique(h, c.P);
                    if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), c.pen + l1_pen(u2, tpos) + l1_pen(v2, tpos), std::move(h)}); ++md_hits; continue; }
                }
            }
            if (rem >= 4 && i < 36) {
                std::vector<std::vector<u64>> sub;
                scan_L1L1(c.q, std::min(rem - 1, 4), tpos, sub, 2);
                for (auto& sh : sub) {
                    std::vector<u64> h; if (c.d_cost) add_unique(h, c.d); if (c.a_cost) add_unique(h, c.a);
                    for (u64 v : sh) add_unique(h, v);
                    add_unique(h, c.q); add_unique(h, c.P);
                    if ((int)h.size() <= hmax) { hits.push_back({(int)h.size(), c.pen, std::move(h)}); ++md_hits; break; }
                }
            }
        }
        std::sort(hits.begin(), hits.end(), [](const MDHit& a, const MDHit& b){ return a.sz != b.sz ? a.sz < b.sz : a.pen < b.pen; });
        for (auto& r : hits) { if ((int)out.size() >= max_c) break; out.push_back(std::move(r.h)); }
    }

    void solve_one(u64 r, int hmax, int tpos, std::vector<std::vector<u64>>& cands, bool deep, int max_c = 8) const {
        cands.clear();
        if (d1(r)) { cands.push_back({}); return; }
        std::vector<u64> h;
        if (hmax >= 1 && single1(r, h)) { cands.push_back(h); return; }
        if (hmax >= 2 && solve2(r, h, deep ? 160 : 64)) { cands.push_back(h); return; }
        if (hmax < 3) return;
        scan_L1L1(r, std::min(hmax, 4), tpos, cands, max_c);
        if (!cands.empty() && (int)cands[0].size() <= 3) return;
        // WAVE-2 DOUBLE-PRODUCT & MOD-DIV-L1L1: smash 6..8-op 60-bit cones!
        if (deep && hmax >= 3 && (int)cands.size() < max_c) {
            scan_moddiv_l1l1(r, std::min(hmax, 6), tpos, cands, max_c);
        }
        if (deep && hmax >= 3 && (int)cands.size() < max_c) {
            scan_double_prod(r, std::min(hmax, 6), tpos, cands, max_c);
        }
        if (!cands.empty() && (int)cands[0].size() <= 4) {
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b){ return a.size() < b.size(); });
            return;
        }
        if (!LC->vals.empty() && (int)cands.size() < max_c && (deep || (*rng)(3) == 0)) {
            size_t n = LC->vals.size(); std::vector<u64> h1; int samp = deep ? 350 : 120;
            for (int t = 0; t < samp && (int)cands.size() < max_c; ++t) {
                u64 y = LC->vals[(*rng)(n)]; if (y == r || avail(y) || !d1(y)) continue;
                u64 c[6]; int k = inv_ops(r, y, L, c);
                for (int i = 0; i < k; ++i) { u64 x = c[i]; if (x == y || x == r || avail(x) || d1(x)) continue; if (in_L2(x, h1, 64) && h1[0] != r && h1[0] != y) { cands.push_back({y, h1[0], x}); break; } }
            }
        }
        if (!deep || hmax < 4 || (!cands.empty() && (int)cands[0].size() <= 3)) return;
        std::vector<std::pair<int, u64>> lb; lb.reserve(avVals.size());
        for (u64 b : avVals) lb.push_back({av_pen(b, tpos) + (int)(*rng)(40), b});
        int nb = std::min<int>((int)lb.size(), hmax >= 5 ? 14 : 10);
        if (nb < (int)lb.size()) std::nth_element(lb.begin(), lb.begin() + nb, lb.end());
        for (int t = 0; t < nb && (int)cands.size() < max_c; ++t) {
            u64 b = lb[t].second; u64 c[6]; int k = inv_ops(r, b, L, c);
            for (int i = 0; i < k && (int)cands.size() < max_c; ++i) {
                u64 r1 = c[i]; if (r1 == r || avail(r1) || r1 < 16) continue;
                std::vector<std::vector<u64>> sub; scan_L1L1(r1, std::min(hmax - 1, 4), tpos, sub, 2);
                for (auto& sh : sub) {
                    if (std::find(sh.begin(), sh.end(), r) != sh.end()) continue;
                    if (std::find(sh.begin(), sh.end(), r1) == sh.end()) sh.push_back(r1);
                    if ((int)sh.size() <= hmax) cands.push_back(std::move(sh));
                }
            }
        }
        if ((int)cands.size() < max_c && r >= (1ULL << 26)) {
            std::vector<u64> divs;
            auto tf = [&](u64 N, bool hb) {
                if (N < 16 || (int)cands.size() >= max_c) return;
                factor_divs(N, divs, *rng, 192);
                for (u64 d : divs) {
                    if (d <= 1 || d == N || d == r) continue;
                    bool da = avail(d); if (!da && !d1(d)) continue;
                    u64 q = N / d; if (q <= 1 || q == r || q == d) continue;
                    int rem = hmax - ((da ? 0 : 1) + (hb && !avail(N) ? 1 : 0)); if (rem < 0) continue;
                    std::vector<u64> qh; bool qok = false;
                    if (avail(q)) qok = true;
                    else if (rem >= 1 && d1(q)) { qh = {q}; qok = true; }
                    else if (rem >= 2 && in_L2(q, qh, 96)) { qh.push_back(q); qok = true; }
                    else if (rem >= 3 && solve2(q, qh, 64)) { qh.push_back(q); qok = true; }
                    if (qok) {
                        std::vector<u64> pl; if (!da) pl.push_back(d);
                        for (u64 v : qh) if (v != r && !avail(v) && std::find(pl.begin(), pl.end(), v) == pl.end()) pl.push_back(v);
                        if (hb && !avail(N) && N != r && std::find(pl.begin(), pl.end(), N) == pl.end()) pl.push_back(N);
                        if ((int)pl.size() <= hmax) { cands.push_back(std::move(pl)); if ((int)cands.size() >= max_c) return; }
                    }
                }
            };
            tf(r, false);
            for (int t = 0; t < std::min(nb, 12) && (int)cands.size() < max_c; ++t) {
                u64 b = lb[t].second; if (r > b) tf(r - b, true); if (r <= L - b) tf(r + b, true);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b){ return a.size() < b.size(); });
    }
};

// ============================================================================
// RELAXED-PEAK HYPERCONE v3 SOLVER (WITH MULTI-LINEAGE CROSSOVER!)
// ============================================================================
struct RelaxedHyperCone {
    const Puzzle& P;
    ValueDAG A; HornClosure C, C2; ConeCtx X; L1Index LC; Rng rng;
    int slack = 3, max_H = 6;

    std::vector<u64> cur, cur_hint;
    std::unordered_map<u64, std::tuple<int, u64, u64>> cur_rec;
    int cur_cost = 0, best_valid_len = 0, start_len = 0, min_v_seen = 999999;
    std::vector<Inst> best_valid_prog;
    std::vector<int> refc, node_pos;
    std::vector<std::vector<int>> users;
    std::unordered_set<u64> tabu;
    std::vector<std::vector<u64>> plat_pool;

    i64 it = 0, n_rb = 0, n_fnd = 0, n_sdrop = 0, n_vdrop = 0, n_bank = 0, n_plat = 0, n_xover = 0;

    RelaxedHyperCone(const Puzzle& p, u64 seed, int sl) : P(p), rng(seed), slack(sl) {}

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
            std::vector<int> cand; for (int i = B.nS; i < B.n; ++i) if (!dead[i] && !B.isT[i]) cand.push_back(i);
            for (size_t i = cand.size(); i > 1; --i) std::swap(cand[i - 1], cand[rng(i)]);
            int rm = 0;
            for (int v : cand) { dead[v] = 1; if (c.run(B, dead.data()) == alive - 1) { --alive; ++rm; } else dead[v] = 0; }
            if (!rm) break;
        }
        std::vector<u64> W; W.reserve(alive);
        for (int i = B.nS; i < B.n; ++i) if (!dead[i]) W.push_back(B.val[i]);
        V.swap(W); return true;
    }

    // Biased multi-order union-prune for Clean-Room Multi-Lineage Crossover!
    std::vector<u64> multi_prune_biased(const std::vector<u64>& V_inc, const std::vector<u64>& V_alt, int tries) {
        std::vector<u64> uni = V_inc; uni.insert(uni.end(), V_alt.begin(), V_alt.end());
        ValueDAG B; B.build(P, uni);
        for (u64 t : P.targets) if (B.idx.get(t) < 0) return {};
        HornClosure c; if (c.run(B, nullptr) != B.n) return {};
        std::unordered_set<u64> inc_s(V_inc.begin(), V_inc.end());
        std::vector<int> cand; for (int i = B.nS; i < B.n; ++i) if (!B.isT[i]) cand.push_back(i);
        std::vector<int> deg(B.n, 0); for (const auto& r : B.recs) { deg[r.a]++; deg[r.b]++; }

        std::vector<u64> bestV; int best_sz = INT_MAX;
        for (int tr = 0; tr < tries; ++tr) {
            std::vector<u8> dead(B.n, 0); int alive = B.n;
            std::vector<std::pair<double, int>> o; o.reserve(cand.size());
            // Mode 0: prefer deleting alt nodes first (keeps incumbent backbone + splices strictly better alt cones!)
            // Mode 1: prefer deleting inc nodes first
            // Mode 2: low-degree first
            int mode = tr % 3;
            for (int v : cand) {
                bool in_inc = inc_s.count(B.val[v]) > 0;
                double key = (mode == 0) ? ((in_inc ? 10.0 : 0.0) + 4.0 * rng.u())
                           : (mode == 1) ? ((in_inc ? 0.0 : 10.0) + 4.0 * rng.u())
                                         : (deg[v] + 5.0 * rng.u());
                o.push_back({key, v});
            }
            std::sort(o.begin(), o.end());
            for (int pass = 0; pass < 2; ++pass) {
                int rm = 0;
                for (auto& [k, v] : o) {
                    if (dead[v]) continue; dead[v] = 1;
                    if (c.run(B, dead.data()) == alive - 1) { --alive; ++rm; } else dead[v] = 0;
                }
                if (!rm) break;
            }
            if (alive - B.nS < best_sz) {
                best_sz = alive - B.nS;
                bestV.clear(); bestV.reserve(best_sz);
                for (int i = B.nS; i < B.n; ++i) if (!dead[i]) bestV.push_back(B.val[i]);
            }
        }
        return bestV;
    }

    void analyze() {
        A.build(P, cur); C.run(A, nullptr, &rng); LC.build(A);
        refc.assign(A.n, 0); users.assign(A.n, {});
        for (int v = A.nS; v < A.n; ++v) {
            int s = C.sup[v]; if (s < 0) continue; const Rec& r = A.recs[s];
            refc[r.a]++; users[r.a].push_back(v); if (r.b != r.a) { refc[r.b]++; users[r.b].push_back(v); }
        }
        node_pos.assign(A.n, 9999);
        for (int i = 0; i < A.nS; ++i) node_pos[i] = 0;
        for (size_t p = 0; p < cur_hint.size(); ++p) {
            int k = A.idx.get(cur_hint[p]); if (k >= A.nS && node_pos[k] == 9999) node_pos[k] = (int)p + 1;
        }
    }
    void resupport() {
        C.run(A, nullptr, &rng);
        refc.assign(A.n, 0); users.assign(A.n, {});
        for (int v = A.nS; v < A.n; ++v) {
            int s = C.sup[v]; if (s < 0) continue; const Rec& r = A.recs[s];
            refc[r.a]++; users[r.a].push_back(v); if (r.b != r.a) { refc[r.b]++; users[r.b].push_back(v); }
        }
    }
    void peel_cone(const std::vector<int>& R, std::vector<u8>& mark, std::vector<int>& Xs) const {
        mark.assign(A.n, 0); Xs.clear(); std::vector<int> rc = refc, st;
        for (int r : R) mark[r] = 2;
        auto dec = [&](int u) { if (--rc[u] == 0 && u >= A.nS && !A.isT[u] && !mark[u]) { mark[u] = 1; Xs.push_back(u); st.push_back(u); } };
        for (int r : R) { int s = C.sup[r]; if (s < 0) continue; const Rec& q = A.recs[s]; dec(q.a); if (q.b != q.a) dec(q.b); }
        while (!st.empty()) { int u = st.back(); st.pop_back(); int s = C.sup[u]; if (s < 0) continue; const Rec& q = A.recs[s]; dec(q.a); if (q.b != q.a) dec(q.b); }
    }

    bool accept_relaxed_or_bank(std::vector<u64>& V, bool is_strict) {
        int vsz = (int)V.size();
        // 1. Check relaxed ceiling P.regs + slack FIRST!
        RelaxedSched S(P);
        std::vector<u64> nhint; std::unordered_map<u64, std::tuple<int, u64, u64>> nrec;
        if (!S.check_relaxed_walk(V, cur_hint, &cur_rec, slack, is_strict ? 22000 : 4000, nhint, nrec, rng)) {
            return false;
        }
        // 2. If strictly shorter than best_valid_len, IMMEDIATELY try banking into <= P.regs (Exact + Dynamic Live-Rebind Remat + Beam!)
        if (vsz < best_valid_len) {
            if (vsz < min_v_seen) min_v_seen = vsz;
            std::vector<Inst> cand;
            if (S.try_bank_exact(V, nhint, &nrec, best_valid_len, cand, rng, true) && (int)cand.size() < best_valid_len) {
                best_valid_len = (int)cand.size();
                best_valid_prog = std::move(cand);
                ++n_bank;
            }
        }
        // 3. Accept V into the relaxed walk!
        if (vsz < cur_cost) ++n_vdrop;
        tabu.insert(set_hash(V));
        cur.swap(V); cur_cost = vsz; cur_hint.swap(nhint); cur_rec.swap(nrec);
        analyze();
        return true;
    }

    void solve_set(const std::vector<u64>& R, int tpos, int hmax, bool deep, std::vector<std::vector<u64>>& out) {
        out.clear(); size_t k = R.size(); X.popE(0);
        if (k == 1) { X.solve_one(R[0], std::min(hmax, max_H), tpos, out, deep, 8); return; }
        int bt = hmax + 1; std::vector<std::vector<std::vector<u64>>> c0(k);
        for (size_t i = 0; i < k; ++i) X.solve_one(R[i], std::min(hmax, max_H), tpos, c0[i], deep && hmax >= 4, 4);
        std::vector<int> perm(k); std::iota(perm.begin(), perm.end(), 0); int pt = 0;
        do {
            if (++pt > 6) break;
            X.popE(0); std::vector<u64> H; bool ok = true;
            for (int pi : perm) {
                u64 r = R[pi]; if (X.avail(r)) continue;
                std::vector<u64> h; int rem = std::min(hmax, bt) - (int)H.size(); if (rem < 0) { ok = false; break; }
                if (X.d1(r)) {}
                else if (!X.E.empty() && rem >= 1 && X.single1(r, h)) {}
                else if (!c0[pi].empty() && (int)c0[pi][0].size() <= rem) h = c0[pi][0];
                else if (!X.E.empty() && rem >= 2 && X.solve2(r, h, 64)) {}
                else { ok = false; break; }
                for (u64 v : h) if (!X.avail(v)) { H.push_back(v); X.pushE(v); }
                X.pushE(r); if ((int)H.size() > hmax || (int)H.size() > bt) { ok = false; break; }
            }
            if (ok && (int)H.size() <= hmax) {
                if ((int)H.size() < bt) { bt = (int)H.size(); out.insert(out.begin(), H); }
                else if (out.size() < 6) out.push_back(H);
            }
        } while (std::next_permutation(perm.begin(), perm.end()));

        if (k >= 2 && hmax >= 1 && (out.empty() || bt > 1)) {
            for (size_t i = 0; i < k; ++i) for (size_t j = i + 1; j < k; ++j) {
                X.popE(0); FastSet Ii; Ii.reserve(X.avVals.size() * 6 + 16);
                X.for_avail([&](u64 b) { u64 c[6]; int kk = inv_ops(R[i], b, X.L, c); for (int t = 0; t < kk; ++t) if (!X.avail(c[t])) Ii.insert(c[t]); return false; });
                if ((R[i] & 1) == 0) Ii.insert(R[i] >> 1);
                { u64 s = isqrt64(R[i]); if (s > 1 && s * s == R[i]) Ii.insert(s); }
                std::vector<u64> sh; auto tk = [&](u64 x) { if (Ii.has(x) && x != R[i] && x != R[j]) sh.push_back(x); };
                X.for_avail([&](u64 b) { u64 c[6]; int kk = inv_ops(R[j], b, X.L, c); for (int t = 0; t < kk; ++t) tk(c[t]); return false; });
                if ((R[j] & 1) == 0) tk(R[j] >> 1);
                { u64 s = isqrt64(R[j]); if (s > 1 && s * s == R[j]) tk(s); }
                std::sort(sh.begin(), sh.end()); sh.erase(std::unique(sh.begin(), sh.end()), sh.end());
                for (u64 x : sh) {
                    std::vector<u64> H; int tot = 0;
                    if (X.d1(x)) { H = {x}; tot = 1; }
                    else { std::vector<u64> h1; if (hmax < 2 || !X.in_L2(x, h1, 100000) || h1[0] == R[i] || h1[0] == R[j]) continue; H = {h1[0], x}; tot = 2; }
                    if (tot > hmax || tot > bt) continue;
                    X.popE(0); for (u64 hv : H) X.pushE(hv); X.pushE(R[i]); X.pushE(R[j]);
                    bool ok = true;
                    for (size_t q = 0; q < k && ok; ++q) {
                        if (X.avail(R[q])) continue;
                        std::vector<std::vector<u64>> qc; X.solve_one(R[q], std::min(hmax - tot, max_H), tpos, qc, false, 1);
                        if (qc.empty()) { ok = false; break; }
                        for (u64 y : qc[0]) if (!X.avail(y)) { H.push_back(y); X.pushE(y); }
                        tot = (int)H.size(); X.pushE(R[q]);
                    }
                    if (ok && tot <= hmax) {
                        if (tot < bt) { bt = tot; out.insert(out.begin(), H); }
                        else if (out.size() < 6) out.push_back(H);
                    }
                }
            }
        }
        X.popE(0);
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b){ return a.size() < b.size(); });
    }

    int attempt(const std::vector<int>& R, double p_plat, bool allow_deep) {
        ++it; std::vector<u8> mark; std::vector<int> Xs; peel_cone(R, mark, Xs);
        if (Xs.empty()) return 0; ++n_rb;
        std::vector<u8> excl(A.n, 0); for (int r : R) excl[r] = 1; for (int x : Xs) excl[x] = 1;
        C2.run(A, excl.data()); std::vector<u8> rm(A.n, 0); for (int i = 0; i < A.n; ++i) rm[i] = !C2.known[i];
        X.setup(A, LC, rm.data(), rng, &node_pos);
        bool plat_try = (rng.u() < p_plat);
        bool deep = allow_deep && ((int)Xs.size() >= 3 || rng.u() < 0.25);
        int hmax = (int)Xs.size() - (plat_try ? 0 : 1); if (hmax < 0) return 0;
        int tpos = 0; std::vector<u64> Rv; for (int r : R) { Rv.push_back(A.val[r]); tpos += node_pos[r]; } tpos /= (int)R.size();
        std::vector<std::vector<u64>> plans; solve_set(Rv, tpos, hmax, deep, plans);
        if (plans.empty()) return 0; ++n_fnd;
        for (const auto& H : plans) {
            if ((int)H.size() == (int)Xs.size()) {
                bool fresh = false; for (u64 h : H) { int k = A.idx.get(h); if (k < 0 || mark[k] != 1) { fresh = true; break; } }
                if (!fresh) continue;
            }
            std::vector<u64> V; V.reserve(cur.size() + H.size());
            for (int i = A.nS; i < A.n; ++i) if (mark[i] != 1) V.push_back(A.val[i]);
            FastSet in; in.reserve(V.size() + H.size() + 8); for (u64 v : V) in.insert(v);
            for (u64 h : H) if (in.insert(h)) V.push_back(h);
            if (!normalize(V)) continue;
            int cost = (int)V.size();
            if (cost < cur_cost) { ++n_sdrop; if (accept_relaxed_or_bank(V, true)) return 2; continue; }
            if (cost == cur_cost) { u64 h = set_hash(V); if (!tabu.count(h) && plat_pool.size() < 64) { plat_pool.push_back(std::move(V)); return 1; } }
        }
        return 0;
    }

    void build_roots(std::vector<std::vector<int>>& out) {
        out.clear();
        // PRIORITY 1: ALL TARGET ROOTS FIRST (guaranteed deep L1-ModDiv + DoubleProd every sweep!)
        std::vector<int> tnodes;
        for (int v = A.nS; v < A.n; ++v) if (A.isT[v]) tnodes.push_back(v);
        std::vector<std::vector<int>> pri;
        for (int v : tnodes) pri.push_back({v});
        // Adjacent-timeline target pairs (enables 2-target cross-cone joint L1-ModDiv sharing!)
        std::sort(tnodes.begin(), tnodes.end(), [&](int a, int b){ return node_pos[a] < node_pos[b]; });
        for (size_t i = 0; i + 1 < tnodes.size(); ++i) pri.push_back({tnodes[i], tnodes[i + 1]});
        for (size_t i = pri.size(); i > 1; --i) std::swap(pri[i - 1], pri[rng(i)]);

        std::vector<std::vector<int>> rest;
        for (int v = A.nS; v < A.n; ++v) if (!A.isT[v]) rest.push_back({v});
        for (int s = A.nS; s < A.n; ++s) { int k = (int)users[s].size(); if (k >= 2 && k <= 4) rest.push_back(users[s]); }
        for (int v = A.nS; v < A.n; ++v) {
            int sp = C.sup[v]; if (sp < 0) continue; const Rec& q = A.recs[sp];
            for (int o : {q.a, q.b}) { if ((int)users[o].size() > 6) continue; for (int u : users[o]) if (u > v) rest.push_back({v, u}); }
        }
        for (size_t i = rest.size(); i > 1; --i) std::swap(rest[i - 1], rest[rng(i)]);
        out = std::move(pri);
        out.insert(out.end(), rest.begin(), rest.end());
    }

    bool add_kick() {
        int n = A.n; if (n - A.nS < 2) return false;
        int v = A.nS + (int)rng((u64)(n - A.nS));
        u64 r = A.val[v], b = A.val[rng((u64)n)];
        u64 c[6]; int k = inv_ops(r, b, P.vl, c); if (!k) return false;
        u64 w = c[rng((u64)k)]; if (A.idx.get(w) >= 0 || LC.map.get(w) < 0) return false;
        std::vector<u64> V = cur; V.push_back(w); if (!normalize(V)) return false;
        int cost = (int)V.size();
        if (cost < cur_cost) return accept_relaxed_or_bank(V, true);
        if (cost == cur_cost || (cost == cur_cost + 1 && cur_cost <= best_valid_len + 1 && rng(4) == 0)) {
            u64 h = set_hash(V); if (tabu.count(h)) return false;
            if (!accept_relaxed_or_bank(V, false)) { tabu.insert(h); return false; }
            ++n_plat; return true;
        }
        return false;
    }

    std::vector<Inst> run(const std::vector<Inst>& seed_prog,
                          const std::vector<std::vector<u64>>& extra_lineages,
                          double secs) {
        double t0 = now_sec();
        std::vector<u64> vals;
        if (!verify_prog(P, seed_prog, &vals)) return seed_prog;
        // Extract exact unique value set & initial order+recipes from seed_prog!
        FastSet seen; seen.reserve(vals.size() * 2 + 16);
        for (u64 s : P.starts) seen.insert(s);
        cur.clear(); cur_hint.clear(); cur_rec.clear();
        u64 Rreg[64] = {}; for (size_t i = 0; i < P.starts.size(); ++i) Rreg[i] = P.starts[i];
        for (const auto& ins : seed_prog) {
            u64 a = Rreg[ins.i], b = Rreg[ins.j], r = eval_op(op_to_id(ins.op), a, b, P.vl);
            Rreg[ins.k] = r;
            if (seen.insert(r)) { cur.push_back(r); cur_hint.push_back(r); cur_rec[r] = {op_to_id(ins.op), a, b}; }
        }

        start_len = (int)seed_prog.size();
        best_valid_len = start_len;
        best_valid_prog = seed_prog;
        normalize(cur);
        cur_cost = (int)cur.size();
        min_v_seen = cur_cost;

        // Ensure eff_slack >= initial peak excess so remat puzzles (e.g. pk=54) can walk freely & compress!
        {
            RelaxedSched S0(P);
            if (S0.build_template_seq(cur, cur_hint, &cur_rec)) {
                int ipk = 0; S0.eval_ov_pk(P.regs, ipk);
                if (ipk - P.regs > slack) slack = std::min(ipk - P.regs + 1, 10);
            }
        }
        // Stage 0a: If seed already had remats (cur_cost < start_len), immediately try Dynamic Live-Rebind Remat!
        if (cur_cost < best_valid_len) {
            RelaxedSched S(P); std::vector<Inst> cand;
            if (S.try_bank_exact(cur, cur_hint, &cur_rec, best_valid_len, cand, rng, true) && (int)cand.size() < best_valid_len) {
                best_valid_len = (int)cand.size(); best_valid_prog = std::move(cand); ++n_bank;
            }
        }

        // Stage 0b: Clean-Room Multi-Lineage Union-Prune Crossover across diverse 0-public-copy team lineages!
        for (const auto& alt_V : extra_lineages) {
            if (now_sec() - t0 > secs * 0.25) break;
            auto u_pr = multi_prune_biased(cur, alt_V, 12);
            if (!u_pr.empty() && (int)u_pr.size() < cur_cost) {
                ++n_xover;
                accept_relaxed_or_bank(u_pr, true);
            }
        }

        analyze(); tabu.insert(set_hash(cur));
        int stall = 0, sw = 0;
        std::vector<std::vector<int>> RS;
        while (now_sec() - t0 < secs) {
            ++sw; plat_pool.clear(); build_roots(RS);
            bool deep_sw = (sw % 3 == 0) || (stall >= 1);
            bool moved = false;
            for (size_t i = 0; i < RS.size(); ++i) {
                if ((i & 3) == 0 && now_sec() - t0 >= secs) break;
                int res = attempt(RS[i], 0.22, deep_sw && (i < 160));
                if (res == 2) { moved = true; stall = 0; break; }
                if (res == 1 && !plat_pool.empty() && rng.u() < 0.35) {
                    std::vector<u64> V = std::move(plat_pool.back()); plat_pool.pop_back();
                    u64 h = set_hash(V);
                    if ((int)V.size() == cur_cost && accept_relaxed_or_bank(V, false)) { ++n_plat; moved = true; break; }
                    tabu.insert(h);
                }
            }
            if (moved) continue;
            ++stall;
            bool pm = false;
            while (!plat_pool.empty() && !pm && now_sec() - t0 < secs) {
                size_t j = (size_t)rng(plat_pool.size());
                std::vector<u64> V = std::move(plat_pool[j]); plat_pool[j] = std::move(plat_pool.back()); plat_pool.pop_back();
                u64 h = set_hash(V);
                if ((int)V.size() == cur_cost && accept_relaxed_or_bank(V, false)) { ++n_plat; pm = true; }
                else tabu.insert(h);
            }
            if (!pm) {
                if (rng(2)) resupport();
                else { for (int t = 0; t < 24; ++t) if (add_kick()) break; }
            }
            if (stall > 20) { tabu.clear(); tabu.insert(set_hash(cur)); stall = 0; }
        }

        // Final deep repair attempt on final `cur` if cur_cost < best_valid_len!
        if (cur_cost < best_valid_len) {
            RelaxedSched S(P); std::vector<Inst> cand;
            if (S.try_bank_exact(cur, cur_hint, &cur_rec, best_valid_len, cand, rng, true) && (int)cand.size() < best_valid_len) {
                best_valid_len = (int)cand.size(); best_valid_prog = std::move(cand); ++n_bank;
            }
        }
        return best_valid_prog;
    }
};

// ============================================================================
// CSV & LINEAGE I/O
// ============================================================================
static std::vector<u64> parse_u64_list(const std::string& s) {
    std::vector<u64> out; u64 cur = 0; bool in = false;
    for (char c : s) { if (c >= '0' && c <= '9') { cur = cur * 10 + (u64)(c - '0'); in = true; } else if (in) { out.push_back(cur); cur = 0; in = false; } }
    if (in) out.push_back(cur); return out;
}
static std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> cols; std::string cur; bool q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') { if (q && i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; ++i; } else q = !q; }
        else if (c == ',' && !q) { cols.push_back(cur); cur.clear(); }
        else if (c != '\r' && c != '\n') cur += c;
    }
    cols.push_back(cur); return cols;
}
static std::vector<Puzzle> load_puzzles(const std::string& path) {
    std::ifstream in(path); std::string line; std::getline(in, line); std::vector<Puzzle> ps;
    while (std::getline(in, line)) {
        if (line.empty()) continue; auto cols = split_csv_line(line); if (cols.size() < 5) continue;
        Puzzle P; P.id = cols[0]; P.starts = parse_u64_list(cols[1]); P.targets = parse_u64_list(cols[2]); P.vl = std::stoull(cols[3]); P.regs = std::stoi(cols[4]);
        ps.push_back(std::move(P));
    }
    return ps;
}
static std::vector<Inst> parse_prog(const std::string& s) {
    std::vector<Inst> out; size_t i = 0, n = s.size();
    while (i < n) {
        while (i < n && s[i] != '+' && s[i] != '-' && s[i] != '*' && s[i] != '/') ++i;
        if (i >= n) break; char op = s[i++]; int nums[3] = {0, 0, 0};
        for (int k = 0; k < 3; ++k) { while (i < n && (s[i] < '0' || s[i] > '9')) ++i; int v = 0; while (i < n && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; } nums[k] = v; }
        out.push_back({op, (u8)nums[0], (u8)nums[1], (u8)nums[2]});
    }
    return out;
}
static std::string format_prog(const std::vector<Inst>& prog) {
    std::string s = "[";
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) s += ","; s += "[\""; s += prog[i].op; s += "\",";
        s += std::to_string((int)prog[i].i); s += ","; s += std::to_string((int)prog[i].j); s += ","; s += std::to_string((int)prog[i].k); s += "]";
    }
    s += "]"; return s;
}
static std::unordered_map<std::string, std::vector<Inst>> load_sub(const std::string& path) {
    std::unordered_map<std::string, std::vector<Inst>> mp; std::ifstream in(path); std::string line; std::getline(in, line);
    while (std::getline(in, line)) { if (line.empty()) continue; auto cols = split_csv_line(line); if (cols.size() >= 2) mp[cols[0]] = parse_prog(cols[1]); }
    return mp;
}
static void save_sub(const std::string& path, const std::vector<Puzzle>& ps, const std::unordered_map<std::string, std::vector<Inst>>& mp) {
    std::string tmp = path + ".tmp";
    { std::ofstream out(tmp); out << "id,program\n"; for (const auto& P : ps) { std::string s = format_prog(mp.at(P.id)); out << P.id << ",\""; for (char c : s) { if (c == '"') out << "\"\""; else out << c; } out << "\"\n"; } }
    std::remove(path.c_str()); std::rename(tmp.c_str(), path.c_str());
}
// Load clean-room multi-lineage pool: lines formatted as `pid v1 v2 v3 ...`
static std::unordered_map<std::string, std::vector<std::vector<u64>>> load_lineages(const std::string& path) {
    std::unordered_map<std::string, std::vector<std::vector<u64>>> mp;
    if (path.empty()) return mp;
    std::ifstream in(path); std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line); std::string pid; ss >> pid;
        std::vector<u64> vs; u64 x; while (ss >> x) vs.push_back(x);
        if (!vs.empty()) mp[pid].push_back(std::move(vs));
    }
    return mp;
}

int main(int argc, char** argv) {
    std::string puz_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string seed_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\wave2\\seed_wave2_init.csv";
    std::string out_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\wave2\\out_hc_relaxed.csv";
    std::string lin_path, ids_arg, ids_file, handoff_path;
    int threads = 3, slack = 3, max_H = 6;
    double sec = 20.0;
    u64 rng_seed = 20263001;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puz_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--lineages" && i + 1 < argc) lin_path = argv[++i];
        else if (a == "--handoff" && i + 1 < argc) handoff_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::clamp(std::stoi(argv[++i]), 1, 3);
        else if (a == "--sec" && i + 1 < argc) sec = std::stod(argv[++i]);
        else if (a == "--slack" && i + 1 < argc) slack = std::clamp(std::stoi(argv[++i]), 0, 8);
        else if (a == "--max-h" && i + 1 < argc) max_H = std::stoi(argv[++i]);
        else if (a == "--rng-seed" && i + 1 < argc) rng_seed = std::stoull(argv[++i]);
    }

    auto puzzles = load_puzzles(puz_path);
    auto sub = load_sub(seed_path);
    auto lins = load_lineages(lin_path);
    std::unordered_map<std::string, int> id2i;
    for (int i = 0; i < (int)puzzles.size(); ++i) id2i[puzzles[i].id] = i;

    std::vector<int> jobs;
    if (!ids_file.empty()) { std::ifstream fin(ids_file); std::string tok; while (fin >> tok) if (id2i.count(tok)) jobs.push_back(id2i[tok]); }
    else if (!ids_arg.empty()) { std::stringstream ss(ids_arg); std::string tok; while (std::getline(ss, tok, ',')) if (!tok.empty() && id2i.count(tok)) jobs.push_back(id2i[tok]); }
    else { for (int i = 0; i < (int)puzzles.size(); ++i) jobs.push_back(i); }

    int init_tot = 0; for (const auto& P : puzzles) init_tot += (int)sub[P.id].size();
    fprintf(stderr, "[HYPERCONE-v5-L1MODDIV] init_total=%d, jobs=%zu, threads=%d, sec=%.1f, slack=+%d, maxH=%d, lineages=%zu\n",
            init_tot, jobs.size(), threads, sec, slack, max_H, lins.size());

    std::atomic<size_t> nj{0}; std::atomic<int> tot_sav{0}, imp_cnt{0}, done{0};
    std::mutex mu;

    auto worker = [&](int tid) {
        while (true) {
            size_t ji = nj.fetch_add(1); if (ji >= jobs.size()) break;
            const auto& P = puzzles[jobs[ji]];
            std::vector<Inst> seed_p;
            { std::lock_guard<std::mutex> lk(mu); seed_p = sub[P.id]; }
            int orig = (int)seed_p.size();
            static const std::vector<std::vector<u64>> empty_l;
            const auto& ext = lins.count(P.id) ? lins.at(P.id) : empty_l;

            RelaxedHyperCone solver(P, rng_seed ^ mix64((u64)jobs[ji] * 1000003ULL + (u64)tid * 157 + 19), slack);
            solver.max_H = max_H;
            auto best_p = solver.run(seed_p, ext, sec);
            int nlen = (int)best_p.size(), sav = orig - nlen;
            int d = done.fetch_add(1) + 1;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (sav > 0 && verify_prog(P, best_p)) {
                    sub[P.id] = std::move(best_p);
                    tot_sav.fetch_add(sav); imp_cnt.fetch_add(1);
                    save_sub(out_path, puzzles, sub);
                }
                if (!handoff_path.empty() && solver.cur_cost < (int)sub[P.id].size() && !solver.cur_hint.empty()) {
                    std::ofstream hf(handoff_path, std::ios::app);
                    hf << P.id;
                    for (u64 v : solver.cur_hint) hf << ' ' << v;
                    hf << '\n';
                }
                fprintf(stderr, "[%d/%zu T%d %s] %d -> %d (sav=%d, minV=%d, sdrop=%lld, vdrop=%lld, bnk=%lld, dp=%lld, md=%lld, xo=%lld, pl=%lld, it=%lld, tot=%d, score=%d)\n",
                        d, jobs.size(), tid, P.id.c_str(), orig, orig - std::max(0, sav), std::max(0, sav),
                        solver.min_v_seen, (long long)solver.n_sdrop, (long long)solver.n_vdrop, (long long)solver.n_bank,
                        (long long)solver.X.dp_hits, (long long)solver.X.md_hits,
                        (long long)solver.n_xover,
                        (long long)solver.n_plat, (long long)solver.it, tot_sav.load(), init_tot - tot_sav.load());
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) ts.emplace_back(worker, t);
    for (auto& t : ts) t.join();
    save_sub(out_path, puzzles, sub);
    fprintf(stderr, "[HYPERCONE-v5-L1MODDIV DONE] %d -> %d (TOTAL SAVED = %d, improved=%d)\n",
            init_tot, init_tot - tot_sav.load(), tot_sav.load(), imp_cnt.load());
    return 0;
}
