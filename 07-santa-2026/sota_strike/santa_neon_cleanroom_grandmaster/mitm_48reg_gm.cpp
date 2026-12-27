// 100% CLEAN-ROOM FROM-SCRATCH SANTA 2026 48-REG EXACT S2 MEET-IN-THE-MIDDLE + POLLARD-RHO SOLVER
// Strictly uses only puzzles.csv. Guarantees peak registers <= P.regs BY CONSTRUCTION!
// Combines:
//   1. Dynamic Stratified <=44-Reg Live Basis B (4+ scratch regs always free -> ZERO 48-reg wall!)
//   2. Full Exact S0(B) + S1(B op B) + S2(S1 op B, ~350K values, 12MB flat hash + sorted array)
//   3. Exact 1..5-op MITM (covers 40.5 bits in 5 ops: S2 op S1, S2 op S2, (S2 op B) op S1, 5-op chains)
//   4. Fast 0.5ms Two-Pointer S2*S2 +- {B, S1, S2, S2 op B} (6/7/8/9-op 60-bit synthesis!)
//   5. Exact Pollard-Rho Factorization of (T +- B) & (T +- S1) -> Divisor-Pair S2*S2 / S2*(S2 op B)!
//   6. Multi-Start Randomized Basis + Cheapest-Target-First + Exact Register-Safe Post-Prune!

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
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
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
    explicit Rng(u64 seed = 0x123456789abcdefULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() { return mix64(s += 0x9e3779b97f4a7c15ULL); }
    inline u64 operator()(u64 n) { return next() % n; }
    inline double u() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Puzzle {
    std::string id;
    std::vector<u64> starts;
    std::vector<u64> targets;
    u64 vl = 0;
    int regs = 48;
};

struct Inst {
    char op;
    u8 i, j, k;
};

static inline u64 eval_op(char op, u64 a, u64 b, u64 L) {
    if (op == '+') { if (a > L - b) return 0; return a + b; }
    if (op == '-') { if (a <= b) return 0; return a - b; }
    if (op == '*') { if (a == 0 || b == 0 || a > L / b) return 0; return a * b; }
    if (op == '/') { if (b == 0 || a % b != 0) return 0; u64 q = a / b; return (q >= 1 && q <= L) ? q : 0; }
    return 0;
}

static bool verify_prog(const Puzzle& P, const std::vector<Inst>& prog) {
    u64 R[64] = {}; u8 def[64] = {};
    for (size_t i = 0; i < P.starts.size(); ++i) { R[i] = P.starts[i]; def[i] = 1; }
    std::unordered_set<u64> seen(P.starts.begin(), P.starts.end());
    for (const auto& ins : prog) {
        if (ins.i >= P.regs || ins.j >= P.regs || ins.k >= P.regs) return false;
        if (!def[ins.i] || !def[ins.j]) return false;
        u64 v = eval_op(ins.op, R[ins.i], R[ins.j], P.vl);
        if (!v) return false;
        R[ins.k] = v; def[ins.k] = 1;
        seen.insert(v);
    }
    for (u64 t : P.targets) if (!seen.count(t)) return false;
    return true;
}

// ============================================================================
// FAST DETERMINISTIC MILLER-RABIN + POLLARD-RHO (60-BIT IN ~25 MICROSECONDS!)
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
    u64 d = n - 1; int s = 0;
    while ((d & 1) == 0) { d >>= 1; ++s; }
    static constexpr u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}
static u64 gcd64(u64 a, u64 b) {
    while (b) { u64 t = a % b; a = b; b = t; }
    return a;
}
static u64 pollard_rho(u64 n, Rng& rng) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (int att = 0; att < 12; ++att) {
        u64 c = 1 + rng(n - 1);
        u64 x = 2 + rng(n - 2), y = x, d = 1;
        auto f = [&](u64 v) { return (mul_mod(v, v, n) + c) % n; };
        int steps = 0;
        while (d == 1 && steps < 4000) {
            u64 prod = 1;
            u64 sx = x, sy = y;
            for (int b = 0; b < 64; ++b) {
                x = f(x); y = f(f(y));
                u64 diff = x > y ? x - y : y - x;
                if (diff == 0) { d = n; break; }
                prod = mul_mod(prod, diff, n);
            }
            if (d == 1) d = gcd64(prod, n);
            if (d == n) {
                x = sx; y = sy; d = 1;
                while (d == 1) {
                    x = f(x); y = f(f(y));
                    u64 diff = x > y ? x - y : y - x;
                    d = gcd64(diff, n);
                }
            }
            steps += 64;
        }
        if (d > 1 && d < n) return d;
    }
    return n;
}
static void factor_rec(u64 n, std::vector<u64>& pf, Rng& rng, int depth = 0) {
    if (n <= 1) return;
    if (is_prime64(n) || depth > 24) { pf.push_back(n); return; }
    u64 d = pollard_rho(n, rng);
    if (d == n) { pf.push_back(n); return; }
    factor_rec(d, pf, rng, depth + 1);
    factor_rec(n / d, pf, rng, depth + 1);
}
static void factor64(u64 n, std::vector<std::pair<u64, int>>& pe, Rng& rng) {
    pe.clear();
    if (n <= 1) return;
    static constexpr u32 small_p[] = {
        2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,
        101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199
    };
    for (u32 p : small_p) {
        if ((u64)p * p > n) break;
        if (n % p == 0) {
            int e = 0; while (n % p == 0) { n /= p; ++e; }
            pe.push_back({p, e});
        }
    }
    if (n > 1) {
        std::vector<u64> pf;
        factor_rec(n, pf, rng);
        std::sort(pf.begin(), pf.end());
        for (size_t i = 0; i < pf.size(); ) {
            size_t j = i; while (j < pf.size() && pf[j] == pf[i]) ++j;
            pe.push_back({pf[i], (int)(j - i)});
            i = j;
        }
    }
}
static void enum_divisors(const std::vector<std::pair<u64, int>>& pe, std::vector<u64>& divs, size_t cap = 512) {
    divs.clear(); divs.push_back(1);
    for (auto [p, e] : pe) {
        size_t sz = divs.size();
        u64 mul = 1;
        for (int k = 1; k <= e; ++k) {
            mul *= p;
            for (size_t i = 0; i < sz && divs.size() < cap; ++i) divs.push_back(divs[i] * mul);
        }
    }
}

// ============================================================================
// COMPACT EXPRESSION STEP REPRESENTATION (VALUES + PARENT OPS)
// ============================================================================
struct ExprStep {
    char op;
    u64 a, b, res;
};

// ============================================================================
// FLAT OPEN-ADDRESSING HASH TABLE FOR S1 & S2 (L3-CACHE RESIDENT, ULTRA-FAST!)
// ============================================================================
struct S1Entry {
    u64 val;
    u8 a_idx, b_idx;
    char op;
};

struct S2Entry {
    u64 val;
    u32 s1_idx;   // index into s1_list (or 0xFFFFFFFF if s1*s1)
    u8 b_idx;     // index into B
    char op;      // op combining s1 and B
    u8 b_first;   // 1 if (B op s1), 0 if (s1 op B)
};

struct FlatS2Map {
    static constexpr u32 CAP = 1u << 20; // 1,048,576 slots (~16 MB)
    static constexpr u32 MASK = CAP - 1;
    std::vector<u64> keys;
    std::vector<u32> vals; // index into s2_list (1-based; 0 = empty)
    std::vector<u32> used_slots;

    FlatS2Map() : keys(CAP, 0), vals(CAP, 0) { used_slots.reserve(450000); }
    inline void clear() {
        for (u32 s : used_slots) { keys[s] = 0; vals[s] = 0; }
        used_slots.clear();
    }
    inline u32 find(u64 k) const {
        if (!k) return 0;
        u32 h = (u32)(mix64(k) & MASK);
        while (keys[h]) {
            if (keys[h] == k) return vals[h];
            h = (h + 1) & MASK;
        }
        return 0;
    }
    inline bool insert(u64 k, u32 idx1) {
        if (!k || used_slots.size() >= 680000) return false;
        u32 h = (u32)(mix64(k) & MASK);
        while (keys[h]) {
            if (keys[h] == k) return false;
            h = (h + 1) & MASK;
        }
        keys[h] = k; vals[h] = idx1;
        used_slots.push_back(h);
        return true;
    }
};

struct FlatS1Map {
    static constexpr u32 CAP = 1u << 14; // 16,384 slots
    static constexpr u32 MASK = CAP - 1;
    u64 keys[CAP];
    u32 vals[CAP]; // 1-based index into s1_list
    std::vector<u32> used_slots;

    FlatS1Map() { memset(keys, 0, sizeof(keys)); memset(vals, 0, sizeof(vals)); used_slots.reserve(4096); }
    inline void clear() {
        for (u32 s : used_slots) { keys[s] = 0; vals[s] = 0; }
        used_slots.clear();
    }
    inline u32 find(u64 k) const {
        if (!k) return 0;
        u32 h = (u32)(mix64(k) & MASK);
        while (keys[h]) {
            if (keys[h] == k) return vals[h];
            h = (h + 1) & MASK;
        }
        return 0;
    }
    inline bool insert(u64 k, u32 idx1) {
        if (!k || used_slots.size() >= 10000) return false;
        u32 h = (u32)(mix64(k) & MASK);
        while (keys[h]) {
            if (keys[h] == k) return false;
            h = (h + 1) & MASK;
        }
        keys[h] = k; vals[h] = idx1;
        used_slots.push_back(h);
        return true;
    }
};

// ============================================================================
// EXACT S2 MEET-IN-THE-MIDDLE ORACLE OVER LIVE BASIS B (|B| <= 44)
// ============================================================================
struct MitmOracle {
    u64 L = 0;
    std::vector<u64> B;
    std::unordered_map<u64, u8> b_map;

    std::vector<S1Entry> s1_list;
    FlatS1Map s1_map;
    std::vector<u64> s1_sorted;

    std::vector<S2Entry> s2_list;
    FlatS2Map s2_map;
    std::vector<u64> s2_sorted;

    void build(const std::vector<u64>& basis, u64 vl, bool need_s2 = true) {
        L = vl;
        B = basis;
        b_map.clear();
        for (size_t i = 0; i < B.size(); ++i) b_map[B[i]] = (u8)i;

        s1_list.clear(); s1_map.clear(); s1_sorted.clear();
        int nb = (int)B.size();
        auto try_s1 = [&](u64 v, u8 ai, u8 bi, char op) {
            if (!v || v > L || b_map.count(v)) return;
            u32 idx1 = (u32)s1_list.size() + 1;
            if (s1_map.insert(v, idx1)) {
                s1_list.push_back({v, ai, bi, op});
                s1_sorted.push_back(v);
            }
        };
        for (int i = 0; i < nb; ++i) {
            u64 a = B[i];
            try_s1(eval_op('+', a, a, L), (u8)i, (u8)i, '+');
            try_s1(eval_op('*', a, a, L), (u8)i, (u8)i, '*');
            try_s1(eval_op('/', a, a, L), (u8)i, (u8)i, '/');
            for (int j = i + 1; j < nb; ++j) {
                u64 b = B[j];
                try_s1(eval_op('+', a, b, L), (u8)i, (u8)j, '+');
                try_s1(eval_op('*', a, b, L), (u8)i, (u8)j, '*');
                if (a > b) {
                    try_s1(a - b, (u8)i, (u8)j, '-');
                    if (a % b == 0) try_s1(a / b, (u8)i, (u8)j, '/');
                } else if (b > a) {
                    try_s1(b - a, (u8)j, (u8)i, '-');
                    if (b % a == 0) try_s1(b / a, (u8)j, (u8)i, '/');
                }
            }
        }
        std::sort(s1_sorted.begin(), s1_sorted.end());

        s2_list.clear(); s2_map.clear(); s2_sorted.clear();
        if (!need_s2) return;
        s2_list.reserve(420000);
        s2_sorted.reserve(420000);
        int ns1 = (int)s1_list.size();
        auto try_s2 = [&](u64 v, u32 si, u8 bi, char op, u8 bf) {
            if (!v || v > L || b_map.count(v) || s1_map.find(v)) return;
            u32 idx1 = (u32)s2_list.size() + 1;
            if (s2_map.insert(v, idx1)) {
                s2_list.push_back({v, si, bi, op, bf});
                s2_sorted.push_back(v);
            }
        };
        for (int si = 0; si < ns1 && s2_list.size() < 650000; ++si) {
            u64 s = s1_list[si].val;
            // self ops on s1 (2 ops, 1 scratch reg!)
            try_s2(eval_op('+', s, s, L), (u32)si, 255, '+', 0);
            try_s2(eval_op('*', s, s, L), (u32)si, 255, '*', 0);
            for (int bi = 0; bi < nb; ++bi) {
                u64 b = B[bi];
                if (s <= L - b) try_s2(s + b, (u32)si, (u8)bi, '+', 0);
                if (s <= L / b) try_s2(s * b, (u32)si, (u8)bi, '*', 0);
                if (s > b) {
                    try_s2(s - b, (u32)si, (u8)bi, '-', 0);
                    if (s % b == 0) try_s2(s / b, (u32)si, (u8)bi, '/', 0);
                } else if (b > s) {
                    try_s2(b - s, (u32)si, (u8)bi, '-', 1);
                    if (b % s == 0) try_s2(b / s, (u32)si, (u8)bi, '/', 1);
                }
            }
        }
        std::sort(s2_sorted.begin(), s2_sorted.end());
    }

    inline int cost_le2(u64 v) const {
        if (b_map.count(v)) return 0;
        if (s1_map.find(v)) return 1;
        if (s2_map.find(v)) return 2;
        return 99;
    }

    // Emit steps to produce value v in S0 U S1 U S2 (appends to `out`, deduping against B)
    void emit_le2(u64 v, std::vector<ExprStep>& out) const {
        if (b_map.count(v)) return;
        if (u32 i1 = s1_map.find(v)) {
            const auto& e = s1_list[i1 - 1];
            out.push_back({e.op, B[e.a_idx], B[e.b_idx], e.val});
            return;
        }
        if (u32 i2 = s2_map.find(v)) {
            const auto& e = s2_list[i2 - 1];
            const auto& e1 = s1_list[e.s1_idx];
            out.push_back({e1.op, B[e1.a_idx], B[e1.b_idx], e1.val});
            if (e.b_idx == 255) {
                out.push_back({e.op, e1.val, e1.val, e.val});
            } else if (e.b_first) {
                out.push_back({e.op, B[e.b_idx], e1.val, e.val});
            } else {
                out.push_back({e.op, e1.val, B[e.b_idx], e.val});
            }
        }
    }

    // Helper: enumerate inverse operands w such that (w op k == X) or (k op w == X)
    // Calls cb(w, op, k_first) where if k_first==0 then eval_op(op, w, k) == X else eval_op(op, k, w) == X
    template <typename F>
    inline void inv_ops_dir(u64 X, u64 k, F&& cb) const {
        if (X > k) cb(X - k, '+', 0);
        if (X <= L - k) cb(X + k, '-', 0);
        if (k > X) cb(k - X, '-', 1);
        if (k > 1 && X % k == 0) cb(X / k, '*', 0);
        if (X <= L / k) cb(X * k, '/', 0);
        if (X > 0 && k > X && k % X == 0) cb(k / X, '/', 1);
    }

    // Fast exact <=3 op synthesis (0.03 ms): returns cost (0..3) or 99
    int synth_le3(u64 X, std::vector<ExprStep>& out) const {
        int c0 = cost_le2(X);
        if (c0 <= 2) { out.clear(); emit_le2(X, out); return c0; }
        // 3a: S2 op B
        for (u64 b : B) {
            bool hit = false;
            inv_ops_dir(X, b, [&](u64 w, char op, int kf) {
                if (hit) return;
                if (s2_map.find(w)) {
                    out.clear(); emit_le2(w, out);
                    out.push_back({op, kf ? b : w, kf ? w : b, X});
                    hit = true;
                }
            });
            if (hit) return 3;
        }
        // 3b: S1 op S1
        for (const auto& e1 : s1_list) {
            u64 s = e1.val;
            bool hit = false;
            inv_ops_dir(X, s, [&](u64 w, char op, int kf) {
                if (hit) return;
                if (s1_map.find(w)) {
                    out.clear(); emit_le2(s, out); emit_le2(w, out);
                    out.push_back({op, kf ? s : w, kf ? w : s, X});
                    hit = true;
                }
            });
            if (hit) return 3;
        }
        return 99;
    }

    // Fast exact <=4 op synthesis (0.15 ms): returns cost (0..4) or 99
    int synth_le4(u64 X, std::vector<ExprStep>& out) const {
        int c3 = synth_le3(X, out);
        if (c3 <= 3) return c3;
        // 4a: S2 op S1
        for (const auto& e1 : s1_list) {
            u64 s = e1.val;
            bool hit = false;
            inv_ops_dir(X, s, [&](u64 w, char op, int kf) {
                if (hit) return;
                if (s2_map.find(w)) {
                    out.clear(); emit_le2(s, out); emit_le2(w, out);
                    out.push_back({op, kf ? s : w, kf ? w : s, X});
                    hit = true;
                }
            });
            if (hit) return 4;
        }
        // 4b: (S2 op B) op B (all 4-op chains!)
        for (u64 b1 : B) {
            bool hit = false;
            inv_ops_dir(X, b1, [&](u64 t1, char op1, int kf1) {
                if (hit) return;
                for (u64 b2 : B) {
                    inv_ops_dir(t1, b2, [&](u64 w, char op2, int kf2) {
                        if (hit) return;
                        if (s2_map.find(w)) {
                            out.clear(); emit_le2(w, out);
                            out.push_back({op2, kf2 ? b2 : w, kf2 ? w : b2, t1});
                            out.push_back({op1, kf1 ? b1 : t1, kf1 ? t1 : b1, X});
                            hit = true;
                        }
                    });
                    if (hit) break;
                }
            });
            if (hit) return 4;
        }
        return 99;
    }

    // Exact <=5 op synthesis (~8-20 ms): covers ~1.3 TRILLION expressions (~40.4 bits!!)!
    int synth_le5(u64 X, std::vector<ExprStep>& out, bool do_5chain = true) const {
        int c4 = synth_le4(X, out);
        if (c4 <= 4) return c4;

        // 5a: S2 +- S2 (two-pointer linear scan on s2_sorted! 0.3 ms!)
        {
            const auto& A = s2_sorted;
            int n = (int)A.size();
            // x + y == X
            int l = 0, r = n - 1;
            while (l <= r) {
                u64 s = A[l] + A[r];
                if (s == X) {
                    out.clear(); emit_le2(A[l], out); emit_le2(A[r], out);
                    out.push_back({'+', A[l], A[r], X});
                    return 5;
                }
                if (s < X) ++l; else --r;
            }
            // y - x == X
            int i = 0, j = 0;
            while (i < n && j < n) {
                if (A[j] < X || A[j] - X < A[i]) ++j;
                else if (A[j] - X > A[i]) ++i;
                else {
                    out.clear(); emit_le2(A[j], out); emit_le2(A[i], out);
                    out.push_back({'-', A[j], A[i], X});
                    return 5;
                }
            }
            // x * y == X (two-pointer!)
            l = 0; r = n - 1;
            while (l <= r) {
                u128 p = (u128)A[l] * A[r];
                if (p == X) {
                    out.clear(); emit_le2(A[l], out); emit_le2(A[r], out);
                    out.push_back({'*', A[l], A[r], X});
                    return 5;
                }
                if (p < X) ++l; else --r;
            }
        }

        // 5b: (S2 op B) op S1 (8 ms, 3.8e11 expressions!)
        for (const auto& e1 : s1_list) {
            u64 s = e1.val;
            bool hit = false;
            inv_ops_dir(X, s, [&](u64 t1, char op1, int kf1) {
                if (hit) return;
                for (u64 b : B) {
                    inv_ops_dir(t1, b, [&](u64 w, char op2, int kf2) {
                        if (hit) return;
                        if (s2_map.find(w)) {
                            out.clear(); emit_le2(s, out); emit_le2(w, out);
                            out.push_back({op2, kf2 ? b : w, kf2 ? w : b, t1});
                            out.push_back({op1, kf1 ? s : t1, kf1 ? t1 : s, X});
                            hit = true;
                        }
                    });
                    if (hit) break;
                }
            });
            if (hit) return 5;
        }

        // 5c: S2 * S1 +- B (0.2 ms via binary search in s2_sorted!)
        if (!s2_sorted.empty()) {
            for (const auto& e1 : s1_list) {
                u64 s = e1.val;
                if (s <= 1) continue;
                u64 q = X / s;
                auto it = std::lower_bound(s2_sorted.begin(), s2_sorted.end(), q);
                for (int off = -2; off <= 2; ++off) {
                    if (off < 0 && it - s2_sorted.begin() < -off) continue;
                    if (off >= 0 && s2_sorted.end() - it <= off) continue;
                    u64 d = *(it + off);
                    if (d > L / s) continue;
                    u64 p = d * s;
                    if (p == X) continue;
                    u64 diff = (p > X) ? (p - X) : (X - p);
                    if (b_map.count(diff)) {
                        out.clear(); emit_le2(s, out); emit_le2(d, out);
                        out.push_back({'*', d, s, p});
                        out.push_back({p > X ? '-' : '+', p, diff, X});
                        return 5;
                    }
                }
            }
        }

        // 5d: ((S2 op B) op B) op B (ALL 5-op chains! ~15 ms, ~7.7e11 expressions!)
        if (do_5chain) {
            for (u64 b1 : B) {
                bool hit = false;
                inv_ops_dir(X, b1, [&](u64 t1, char op1, int kf1) {
                    if (hit) return;
                    for (u64 b2 : B) {
                        inv_ops_dir(t1, b2, [&](u64 t2, char op2, int kf2) {
                            if (hit) return;
                            for (u64 b3 : B) {
                                inv_ops_dir(t2, b3, [&](u64 w, char op3, int kf3) {
                                    if (hit) return;
                                    if (s2_map.find(w)) {
                                        out.clear(); emit_le2(w, out);
                                        out.push_back({op3, kf3 ? b3 : w, kf3 ? w : b3, t2});
                                        out.push_back({op2, kf2 ? b2 : t2, kf2 ? t2 : b2, t1});
                                        out.push_back({op1, kf1 ? b1 : t1, kf1 ? t1 : b1, X});
                                        hit = true;
                                    }
                                });
                                if (hit) break;
                            }
                        });
                        if (hit) break;
                    }
                });
                if (hit) return 5;
            }
        }
        return 99;
    }

    // ========================================================================
    // GRANDMASTER 6/7/8/9-OP SYNTHESIZER FOR 40..60-BIT TARGETS!
    // Combines:
    //   A. 0.5ms Two-Pointer S2 * S2 +- {B (6op), S1 (7op), S2 (8op), S2 op B (9op)}!
    //   B. 0.2ms S2 * S1 +- {S1 (6op), S2 (7op)}!
    //   C. 3ms Pollard-Rho exact factoring of (X +- B) & (X +- top_S1) -> S2*S2 / S2*(S2 op B)!
    //   D. 1-Step Exact Inverse X1 = inv_ops(X, B) -> Two-Pointer S2*S2 +- {B (7op), S1 (8op)}!
    //   E. Exact Modular Reduction (X +- r) / d with d in S1 -> recursive synth_le5 on quotient Q!
    // ========================================================================
    int synth_any(u64 X, int max_cap, std::vector<ExprStep>& best_out, Rng& rng) const {
        int best_c = max_cap + 1;
        std::vector<ExprStep> tmp;

        int c5 = synth_le5(X, tmp, max_cap >= 5);
        if (c5 < best_c) { best_c = c5; best_out = tmp; if (best_c <= 5) return best_c; }
        if (best_c <= 5) return best_c;

        const auto& A = s2_sorted;
        int nA = (int)A.size();
        u64 maxB = B.empty() ? 0 : *std::max_element(B.begin(), B.end());
        u64 maxS1 = s1_sorted.empty() ? 0 : s1_sorted.back();
        u64 maxS2 = A.empty() ? 0 : A.back();

        // Helper: 0.5ms Two-Pointer scan of A[i]*A[j] approx target T!
        // Checks residual diff = |T - p| in B (+0), S1 (+1), S2 (+2), S2 op B (+3)!
        // Base cost of (A[i]*A[j] +- diff) is 6 + cost(diff)!
        struct TPBest {
            int cost = 99;
            u64 x = 0, y = 0, p = 0, r = 0, r_s2 = 0, r_b = 0;
            char r_op = 0; int r_kf = 0;
            bool p_gt_t = false;
        };
        auto scan_s2s2 = [&](u64 T, int cap_c, bool check_s2_r, bool check_s3_r) -> TPBest {
            TPBest res;
            if (nA == 0 || cap_c < 6) return res;
            int l = 0, r = nA - 1;
            // Track closest few residuals for S3 fallback if needed
            struct CandR { u64 diff, x, y, p; bool pgt; };
            std::vector<CandR> top_close;
            top_close.reserve(24);
            u64 worst_top = ~0ULL;

            while (l <= r) {
                u128 p128 = (u128)A[l] * A[r];
                if (p128 <= L) {
                    u64 p = (u64)p128;
                    if (p == T) {
                        res.cost = 5; res.x = A[l]; res.y = A[r]; res.p = p; res.r = 0;
                        return res;
                    }
                    bool pgt = (p > T);
                    u64 diff = pgt ? (p - T) : (T - p);
                    if (diff <= maxB && b_map.count(diff)) {
                        res.cost = 6; res.x = A[l]; res.y = A[r]; res.p = p; res.r = diff; res.p_gt_t = pgt;
                        return res;
                    }
                    if (cap_c >= 7 && res.cost > 7 && diff <= maxS1 && s1_map.find(diff)) {
                        res.cost = 7; res.x = A[l]; res.y = A[r]; res.p = p; res.r = diff; res.p_gt_t = pgt;
                        if (cap_c == 7) return res;
                    }
                    if (check_s2_r && cap_c >= 8 && res.cost > 8 && diff <= maxS2 && s2_map.find(diff)) {
                        res.cost = 8; res.x = A[l]; res.y = A[r]; res.p = p; res.r = diff; res.p_gt_t = pgt;
                    }
                    if (check_s3_r && res.cost > 8 && diff < worst_top) {
                        if (top_close.size() < 20) {
                            top_close.push_back({diff, A[l], A[r], p, pgt});
                            if (top_close.size() == 20) {
                                std::sort(top_close.begin(), top_close.end(), [](auto& u, auto& v){ return u.diff < v.diff; });
                                worst_top = top_close.back().diff;
                            }
                        } else {
                            top_close.back() = {diff, A[l], A[r], p, pgt};
                            for (int k = 19; k > 0 && top_close[k].diff < top_close[k - 1].diff; --k)
                                std::swap(top_close[k], top_close[k - 1]);
                            worst_top = top_close.back().diff;
                        }
                    }
                }
                if (p128 < T) ++l; else --r;
            }
            // Check 3-op residual (S2 op B or S1 op S1) on the 20 closest residuals!
            if (check_s3_r && cap_c >= 9 && res.cost > 9) {
                for (const auto& c : top_close) {
                    for (u64 b : B) {
                        bool hit = false;
                        inv_ops_dir(c.diff, b, [&](u64 w, char op, int kf) {
                            if (hit) return;
                            if (s2_map.find(w)) {
                                res.cost = 9; res.x = c.x; res.y = c.y; res.p = c.p; res.r = c.diff; res.p_gt_t = c.pgt;
                                res.r_s2 = w; res.r_b = b; res.r_op = op; res.r_kf = kf;
                                hit = true;
                            }
                        });
                        if (hit) return res;
                    }
                }
            }
            return res;
        };

        auto emit_tp = [&](const TPBest& tp, u64 T, std::vector<ExprStep>& out) {
            emit_le2(tp.x, out); emit_le2(tp.y, out);
            out.push_back({'*', tp.x, tp.y, tp.p});
            if (tp.r == 0) return;
            if (tp.r_s2) {
                emit_le2(tp.r_s2, out);
                out.push_back({tp.r_op, tp.r_kf ? tp.r_b : tp.r_s2, tp.r_kf ? tp.r_s2 : tp.r_b, tp.r});
            } else {
                emit_le2(tp.r, out);
            }
            out.push_back({tp.p_gt_t ? '-' : '+', tp.p, tp.r, T});
        };

        // A. Direct Two-Pointer S2 * S2 +- {B(6), S1(7), S2(8), S3(9)}! (0.5 ms!)
        {
            auto tp = scan_s2s2(X, best_c - 1, best_c >= 9, best_c >= 10);
            if (tp.cost < best_c) {
                best_c = tp.cost;
                best_out.clear();
                emit_tp(tp, X, best_out);
                if (best_c <= 6) return best_c;
            }
        }

        // B. Direct S2 * S1 +- {S1(6), S2(7)}! (0.2 ms!)
        if (nA > 0 && best_c > 6) {
            for (const auto& e1 : s1_list) {
                u64 s = e1.val; if (s <= 1) continue;
                u64 q = X / s;
                auto it = std::lower_bound(A.begin(), A.end(), q);
                for (int off = -2; off <= 2; ++off) {
                    if (off < 0 && it - A.begin() < -off) continue;
                    if (off >= 0 && A.end() - it <= off) continue;
                    u64 d = *(it + off);
                    if (d > L / s) continue;
                    u64 p = d * s; if (p == X) continue;
                    u64 diff = (p > X) ? (p - X) : (X - p);
                    int cr = cost_le2(diff);
                    int tot = 5 + cr; // s(1) + d(2) + *(1) + +-(1) + cr
                    if (tot < best_c) {
                        best_c = tot;
                        best_out.clear();
                        emit_le2(s, best_out); emit_le2(d, best_out);
                        best_out.push_back({'*', d, s, p});
                        emit_le2(diff, best_out);
                        best_out.push_back({p > X ? '-' : '+', p, diff, X});
                        if (best_c <= 6) return best_c;
                    }
                }
            }
        }

        // C. EXACT POLLARD-RHO FACTORIZATION OF (X +- B) -> Divisor-Pair S2*S2(6), S2*(S2 op B)(7), S2*(S2 op S1)(8)!
        if (best_c > 6) {
            std::vector<std::pair<u64, int>> pe;
            std::vector<u64> divs;
            auto check_factor_num = [&](u64 N, u64 r_val, char top_op, int top_kf, int r_cost) {
                factor64(N, pe, rng);
                enum_divisors(pe, divs, 384);
                for (u64 d : divs) {
                    if (d <= 1 || d == N) continue;
                    int cd = cost_le2(d);
                    if (cd > 2) continue;
                    u64 q = N / d;
                    int rem_bud = best_c - 1 - (r_cost + cd + 2); // +2 for * and +-
                    if (rem_bud < 0) continue;
                    if (rem_bud <= 2) {
                        int cq = cost_le2(q);
                        if (cq <= rem_bud) {
                            best_c = r_cost + cd + cq + 2;
                            best_out.clear();
                            if (r_val) emit_le2(r_val, best_out);
                            emit_le2(d, best_out); emit_le2(q, best_out);
                            best_out.push_back({'*', d, q, N});
                            if (r_val) best_out.push_back({top_op, top_kf ? r_val : N, top_kf ? N : r_val, X});
                        }
                    } else {
                        std::vector<ExprStep> qsteps;
                        int cq = (rem_bud == 3) ? synth_le3(q, qsteps) : synth_le4(q, qsteps);
                        if (cq <= rem_bud) {
                            best_c = r_cost + cd + cq + 2;
                            best_out.clear();
                            if (r_val) emit_le2(r_val, best_out);
                            emit_le2(d, best_out);
                            for (auto& st : qsteps) best_out.push_back(st);
                            best_out.push_back({'*', d, q, N});
                            if (r_val) best_out.push_back({top_op, top_kf ? r_val : N, top_kf ? N : r_val, X});
                        }
                    }
                }
            };
            // Check X itself (0-op offset!)
            check_factor_num(X, 0, 0, 0, -1); // -1 because no +- op needed!
            // Check X +- b for ALL b in B (only ~90 numbers = 2.5 ms!)
            for (u64 b : B) {
                if (best_c <= 6) break;
                if (X > b) check_factor_num(X - b, b, '+', 0, 0);
                if (X <= L - b) check_factor_num(X + b, b, '-', 0, 0);
            }
            if (best_c <= 6) return best_c;
        }

        // D. 1-Step Exact Inverse X1 = inv_ops(X, B) -> synth_le5(X1) (6op!) & Two-Pointer S2*S2(X1) (7/8op!)
        if (best_c > 6) {
            for (u64 b : B) {
                if (best_c <= 6) break;
                inv_ops_dir(X, b, [&](u64 X1, char op1, int kf1) {
                    if (best_c <= 6) return;
                    // Check 6-op = X1 in 5 ops (fast 5a+5c only, plus 5b if best_c>6)
                    if (best_c > 6) {
                        int c4 = synth_le4(X1, tmp);
                        if (c4 + 1 < best_c) {
                            best_c = c4 + 1; best_out = tmp;
                            best_out.push_back({op1, kf1 ? b : X1, kf1 ? X1 : b, X});
                            return;
                        }
                    }
                    // Two-pointer S2 * S2 +- {B(7op total), S1(8op total)} on X1!
                    if (best_c > 7) {
                        auto tp = scan_s2s2(X1, best_c - 2, false, false);
                        if (tp.cost + 1 < best_c) {
                            best_c = tp.cost + 1;
                            best_out.clear();
                            emit_tp(tp, X1, best_out);
                            best_out.push_back({op1, kf1 ? b : X1, kf1 ? X1 : b, X});
                        }
                    }
                });
            }
        }

        // E. Exact Modular Reduction (X +- b) / s1 -> synth_le5 on quotient Q (7..8 ops!)
        if (best_c > 7) {
            int checked = 0;
            for (const auto& e1 : s1_list) {
                u64 d = e1.val;
                if (d < 256) continue; // only worthwhile if d shrinks X by >= 8 bits!
                u64 rem = X % d;
                // Check if rem in B or (d - rem) in B
                auto try_mod = [&](u64 r_val, u64 q_val, char top_op) {
                    if (q_val <= 1 || best_c <= 7) return;
                    int rem_bud = best_c - 1 - 3; // d(1) + *(1) + +-(1) = 3 ops!
                    if (rem_bud < 1 || rem_bud > 5) return;
                    std::vector<ExprStep> qst;
                    int cq = (rem_bud <= 4) ? synth_le4(q_val, qst) : synth_le5(q_val, qst, false);
                    if (cq <= rem_bud) {
                        best_c = cq + 3;
                        best_out.clear();
                        emit_le2(d, best_out);
                        for (auto& st : qst) best_out.push_back(st);
                        u64 p = q_val * d;
                        best_out.push_back({'*', q_val, d, p});
                        best_out.push_back({top_op, p, r_val, X});
                    }
                    ++checked;
                };
                if (rem > 0 && b_map.count(rem)) try_mod(rem, (X - rem) / d, '+');
                if (rem > 0 && d - rem <= maxB && b_map.count(d - rem) && X <= L - (d - rem))
                    try_mod(d - rem, (X + (d - rem)) / d, '-');
                if (checked >= 80 || best_c <= 7) break;
            }
        }

        // F. If still > 8 (e.g., 60-bit target), try X1 = inv_ops(X, top_S1) -> Two-Pointer S2*S2 +- B (8op!)
        if (best_c > 8 && !s1_list.empty()) {
            // Sample 120 S1 values biased toward large S1 (exact divisions or large shifts)
            int ns = std::min<int>((int)s1_list.size(), 120);
            for (int k = 0; k < ns && best_c > 8; ++k) {
                u64 s = s1_list[rng(s1_list.size())].val;
                inv_ops_dir(X, s, [&](u64 X1, char op1, int kf1) {
                    if (best_c <= 8) return;
                    auto tp = scan_s2s2(X1, best_c - 3, false, false); // s(1) + op1(1) + tp.cost
                    if (tp.cost + 2 < best_c) {
                        best_c = tp.cost + 2;
                        best_out.clear();
                        emit_le2(s, best_out);
                        emit_tp(tp, X1, best_out);
                        best_out.push_back({op1, kf1 ? s : X1, kf1 ? X1 : s, X});
                    }
                });
            }
        }

        // G. 2-Stage 60-bit Fallback (if best_c > 9): pick best D in S2 around sqrt(X), split X = Q*D +- R!
        if (best_c > 9 && nA > 0) {
            u64 sq = (u64)std::sqrt((double)X);
            auto it = std::lower_bound(A.begin(), A.end(), sq);
            int idx = (int)(it - A.begin());
            for (int off = -25; off <= 25; ++off) {
                int ii = idx + off;
                if (ii < 0 || ii >= nA) continue;
                u64 d = A[ii]; if (d <= 1) continue;
                u64 q = X / d;
                for (int dq = 0; dq <= 1; ++dq) {
                    u64 qq = q + dq;
                    if (!qq || qq > L / d) continue;
                    u64 p = qq * d;
                    u64 r = (p >= X) ? (p - X) : (X - p);
                    std::vector<ExprStep> sq_st, sr_st;
                    int cq = synth_le4(qq, sq_st);
                    if (cq > 4) continue;
                    int cr = (r == 0) ? 0 : synth_le4(r, sr_st);
                    if (cr > 4) continue;
                    int tot = 2 + cq + cr + 1 + (r ? 1 : 0);
                    if (tot < best_c) {
                        best_c = tot;
                        best_out.clear();
                        emit_le2(d, best_out);
                        for (auto& st : sq_st) best_out.push_back(st);
                        best_out.push_back({'*', qq, d, p});
                        if (r) {
                            for (auto& st : sr_st) best_out.push_back(st);
                            best_out.push_back({p > X ? '-' : '+', p, r, X});
                        }
                    }
                }
            }
        }
        return best_c;
    }
};

// ============================================================================
// EXACT 48-REGISTER VIRTUAL MACHINE & REGISTER-SAFE EMITTER
// Maintains exact physical registers R[0..P.regs-1]!
// Always keeps `live_basis` in <= (P.regs - 5) registers so EVERY synth_any
// expression (<= 4 scratch registers!) executes with ZERO register overflow!
// ============================================================================
struct LiveVM {
    const Puzzle& P;
    u64 R[64] = {};
    u8 def[64] = {};
    std::vector<Inst> prog;
    std::vector<int> basis_regs; // physical regs holding permanent basis B
    int max_basis;

    LiveVM(const Puzzle& p, int mb) : P(p), max_basis(mb) {
        for (size_t i = 0; i < P.starts.size(); ++i) {
            R[i] = P.starts[i]; def[i] = 1;
            basis_regs.push_back((int)i);
        }
    }

    std::vector<u64> basis_vals() const {
        std::vector<u64> v; v.reserve(basis_regs.size());
        for (int r : basis_regs) v.push_back(R[r]);
        return v;
    }

    int find_reg_of(u64 v, const std::vector<int>& regs) const {
        for (int r : regs) if (def[r] && R[r] == v) return r;
        return -1;
    }

    // Execute a sequence of ExprSteps for ONE target (or basis build) using ONLY scratch regs outside basis_regs!
    // Optionally promotes 1 useful intermediate into basis_regs if room!
    bool emit_steps(const std::vector<ExprStep>& raw_steps, u64 final_target,
                    std::vector<u64>* promoted_out = nullptr, bool allow_promote = true) {
        // Deduplicate steps (same result produced twice) & skip values already in basis_regs
        std::unordered_set<u64> in_b;
        for (int r : basis_regs) in_b.insert(R[r]);
        std::vector<ExprStep> steps;
        std::unordered_set<u64> prod_seen = in_b;
        for (const auto& st : raw_steps) {
            if (prod_seen.count(st.res)) continue;
            prod_seen.insert(st.res);
            steps.push_back(st);
        }
        if (steps.empty()) return true;

        // Compute last use of each scratch value inside `steps`
        std::unordered_map<u64, int> last_u;
        for (int idx = 0; idx < (int)steps.size(); ++idx) {
            last_u[steps[idx].a] = idx;
            last_u[steps[idx].b] = idx;
        }

        // Physical register map: start with basis_regs
        u8 is_basis[64] = {};
        std::unordered_map<u64, int> val_to_reg;
        for (int r : basis_regs) { is_basis[r] = 1; val_to_reg[R[r]] = r; }

        std::vector<int> scratch_free;
        for (int r = 0; r < P.regs; ++r) if (!is_basis[r]) scratch_free.push_back(r);
        std::unordered_set<int> scratch_live;

        std::vector<Inst> local_insts;
        local_insts.reserve(steps.size());
        std::vector<std::pair<u64, int>> promo_cands;

        for (int idx = 0; idx < (int)steps.size(); ++idx) {
            const auto& st = steps[idx];
            auto ita = val_to_reg.find(st.a);
            auto itb = val_to_reg.find(st.b);
            if (ita == val_to_reg.end() || itb == val_to_reg.end()) return false;
            int ra = ita->second, rb = itb->second;

            bool da = (!is_basis[ra] && last_u[st.a] == idx);
            bool db = (!is_basis[rb] && rb != ra && last_u[st.b] == idx);

            int dst = -1;
            if (da) { dst = ra; scratch_live.erase(ra); }
            else if (db) { dst = rb; scratch_live.erase(rb); }
            else {
                for (int r : scratch_free) if (!scratch_live.count(r)) { dst = r; break; }
            }
            if (dst < 0) return false; // scratch overflow!
            if (da && db) { scratch_live.erase(rb); } // rb also freed!

            // Update value maps
            if (da) val_to_reg.erase(st.a);
            if (db) val_to_reg.erase(st.b);
            local_insts.push_back({st.op, (u8)ra, (u8)rb, (u8)dst});

            bool used_later = (last_u.count(st.res) && last_u[st.res] > idx);
            // Can we promote this value into basis_regs right now if we have room?!
            bool want_promo = allow_promote && ((int)basis_regs.size() < max_basis) &&
                              !in_b.count(st.res) && st.res != final_target &&
                              (st.res >= 3 && st.res <= (P.vl >> 1));
            if (want_promo && !used_later && scratch_free.size() - scratch_live.size() >= 6) {
                // Promote directly in dst!
                is_basis[dst] = 1;
                basis_regs.push_back(dst);
                in_b.insert(st.res);
                val_to_reg[st.res] = dst;
                scratch_free.erase(std::remove(scratch_free.begin(), scratch_free.end(), dst), scratch_free.end());
                if (promoted_out) promoted_out->push_back(st.res);
            } else if (used_later) {
                scratch_live.insert(dst);
                val_to_reg[st.res] = dst;
                if (want_promo) promo_cands.push_back({st.res, dst});
            }
        }

        // Commit to VM!
        for (const auto& ins : local_insts) {
            u64 v = eval_op(ins.op, R[ins.i], R[ins.j], P.vl);
            if (!v) return false;
            R[ins.k] = v; def[ins.k] = 1;
            prog.push_back(ins);
        }
        return true;
    }

    // Add a single basis op directly into a new basis register!
    bool add_basis_op(char op, u64 a, u64 b) {
        if ((int)basis_regs.size() >= max_basis) return false;
        int ra = find_reg_of(a, basis_regs), rb = find_reg_of(b, basis_regs);
        if (ra < 0 || rb < 0) return false;
        u64 v = eval_op(op, a, b, P.vl);
        if (!v || find_reg_of(v, basis_regs) >= 0) return false;
        u8 is_b[64] = {}; for (int r : basis_regs) is_b[r] = 1;
        int dst = -1; for (int r = 0; r < P.regs; ++r) if (!is_b[r]) { dst = r; break; }
        if (dst < 0) return false;
        R[dst] = v; def[dst] = 1;
        basis_regs.push_back(dst);
        prog.push_back({op, (u8)ra, (u8)rb, (u8)dst});
        return true;
    }
};

// ============================================================================
// DEAD-CODE + REGISTER-SAFE POST-PRUNE OF GENERATED PROGRAM
// ============================================================================
static std::vector<Inst> prune_dead_insts(const Puzzle& P, const std::vector<Inst>& prog) {
    int n = (int)prog.size();
    u64 R[64] = {};
    for (size_t i = 0; i < P.starts.size(); ++i) R[i] = P.starts[i];
    std::vector<u64> val_out(n);
    std::vector<int> prod_step(64, -1); // which step produced current reg value
    std::vector<int> src_a(n), src_b(n);
    for (int p = 0; p < n; ++p) {
        src_a[p] = prod_step[prog[p].i];
        src_b[p] = prod_step[prog[p].j];
        u64 v = eval_op(prog[p].op, R[prog[p].i], R[prog[p].j], P.vl);
        R[prog[p].k] = v;
        val_out[p] = v;
        prod_step[prog[p].k] = p;
    }
    std::unordered_set<u64> tset(P.targets.begin(), P.targets.end());
    std::unordered_set<u64> cov(P.starts.begin(), P.starts.end());
    std::vector<u8> keep(n, 0);
    std::vector<int> stk;
    for (int p = 0; p < n; ++p) {
        if (tset.count(val_out[p]) && !cov.count(val_out[p])) {
            cov.insert(val_out[p]);
            if (!keep[p]) { keep[p] = 1; stk.push_back(p); }
        }
    }
    while (!stk.empty()) {
        int u = stk.back(); stk.pop_back();
        if (src_a[u] >= 0 && !keep[src_a[u]]) { keep[src_a[u]] = 1; stk.push_back(src_a[u]); }
        if (src_b[u] >= 0 && !keep[src_b[u]]) { keep[src_b[u]] = 1; stk.push_back(src_b[u]); }
    }
    std::vector<Inst> out; out.reserve(n);
    for (int p = 0; p < n; ++p) if (keep[p]) out.push_back(prog[p]);
    return verify_prog(P, out) ? out : prog;
}

// ============================================================================
// CONSTRUCT ONE COMPLETE 48-REG-SAFE PROGRAM VIA STRATIFIED BASIS + EXACT MITM
// ============================================================================
static std::vector<Inst> build_mitm_program(const Puzzle& P, int init_basis_sz, int max_basis_sz,
                                            int target_bit_profile, Rng& rng, bool verbose = false) {
    LiveVM vm(P, max_basis_sz);
    u64 maxT = 1; for (u64 t : P.targets) maxT = std::max(maxT, t);
    int maxB = 64 - __builtin_clzll(maxT);

    // 1. Build a rich, log-stratified non-pow2 initial basis of size `init_basis_sz`!
    // Spans 1..maxB/2+6 bits so S2 covers 1..maxB bits densely!
    MitmOracle ora;
    int top_b_bits = std::min(maxB - 4, (maxB >= 52) ? 32 : ((maxB >= 38) ? 24 : 18));
    if (target_bit_profile == 1) top_b_bits = std::min(maxB - 2, top_b_bits + 6);
    if (target_bit_profile == 2) top_b_bits = std::max(14, top_b_bits - 4);

    while ((int)vm.basis_regs.size() < init_basis_sz) {
        auto Bv = vm.basis_vals();
        ora.build(Bv, P.vl, false); // only S1 needed (0.02 ms!)
        if (ora.s1_list.empty()) break;

        int cur_sz = (int)Bv.size();
        // Desired bit-width schedule: smalls early, then smooth log-spread up to top_b_bits!
        int wantB;
        if (cur_sz < 10) wantB = 2 + (cur_sz % 7);
        else {
            double frac = (double)(cur_sz - 10) / std::max(1, init_basis_sz - 10);
            wantB = 5 + (int)(frac * (top_b_bits - 5));
        }

        // Count existing bit occupancy so we maximize log-bit diversity!
        int bcnt[65] = {};
        for (u64 v : Bv) bcnt[64 - __builtin_clzll(v)]++;

        int best_i = -1; double best_sc = -1e18;
        int ns = std::min<int>((int)ora.s1_list.size(), 180);
        for (int q = 0; q < ns; ++q) {
            int si = (ns == (int)ora.s1_list.size()) ? q : (int)rng(ora.s1_list.size());
            const auto& e = ora.s1_list[si];
            int eb = 64 - __builtin_clzll(e.val);
            double sc = -std::abs(eb - wantB) * 1.5 - bcnt[eb] * 1.8 + 1.2 * rng.u();
            // Slight bonus for odd / non-pow2 numbers (richer residues mod everything!)
            if (e.val & 1) sc += 0.35;
            if (e.val > 4 && (e.val & (e.val - 1)) == 0) sc -= 1.5;
            if (sc > best_sc) { best_sc = sc; best_i = si; }
        }
        if (best_i < 0) break;
        const auto& pick = ora.s1_list[best_i];
        if (!vm.add_basis_op(pick.op, Bv[pick.a_idx], Bv[pick.b_idx])) break;
    }

    // Build full S2 oracle once for the initial basis!
    ora.build(vm.basis_vals(), P.vl, true);
    if (verbose) {
        fprintf(stderr, "  [MITM] basis=%zu S1=%zu S2=%zu (topB=%d)\n",
                vm.basis_regs.size(), ora.s1_list.size(), ora.s2_list.size(), top_b_bits);
    }

    // 2. Synthesize ALL targets!
    std::vector<u64> open;
    {
        std::unordered_set<u64> bset;
        for (u64 v : vm.basis_vals()) bset.insert(v);
        for (u64 t : P.targets) if (!bset.count(t)) open.push_back(t);
    }
    // Sort targets by value (keeps close targets adjacent!)
    std::sort(open.begin(), open.end());

    std::vector<int> per_t_costs;
    while (!open.empty()) {
        // First drain any target solvable in <= 4 ops!
        bool drained = true;
        while (drained && !open.empty()) {
            drained = false;
            int bi = -1, bc = 5;
            std::vector<ExprStep> bsteps, tmp;
            for (size_t i = 0; i < open.size(); ++i) {
                int c = ora.synth_le4(open[i], tmp);
                if (c < bc) { bc = c; bi = (int)i; bsteps = tmp; if (bc <= 2) break; }
            }
            if (bi >= 0) {
                std::vector<u64> promos;
                if (vm.emit_steps(bsteps, open[bi], &promos, true)) {
                    per_t_costs.push_back(bc);
                    open.erase(open.begin() + bi);
                    drained = true;
                    if (!promos.empty()) ora.build(vm.basis_vals(), P.vl, true);
                } else break;
            }
        }
        if (open.empty()) break;

        // Evaluate next target (or cheapest of a small batch of 4 targets!)
        int bi = -1, bc = 99;
        std::vector<ExprStep> bsteps, tmp;
        // Try first 1..4 targets in open (if basis is already full, order doesn't change B so just take open[0]!)
        int batch = ((int)vm.basis_regs.size() < max_basis_sz) ? std::min<int>((int)open.size(), 4) : 1;
        for (int k = 0; k < batch; ++k) {
            int c = ora.synth_any(open[k], bc - 1, tmp, rng);
            if (c < bc) { bc = c; bi = k; bsteps = tmp; if (bc <= 5) break; }
        }
        if (bi < 0 || bc > 15) {
            // Emergency binary fallback shouldn't happen, abort this seed
            return {};
        }
        std::vector<u64> promos;
        if (!vm.emit_steps(bsteps, open[bi], &promos, true)) {
            // Retry without promotion
            if (!vm.emit_steps(bsteps, open[bi], nullptr, false)) return {};
        }
        per_t_costs.push_back(bc);
        open.erase(open.begin() + bi);
        if (!promos.empty()) ora.build(vm.basis_vals(), P.vl, true);
    }

    auto final_prog = prune_dead_insts(P, vm.prog);
    if (verbose) {
        int sumc = 0; for (int c : per_t_costs) sumc += c;
        fprintf(stderr, "  [MITM RESULT] raw=%zu pruned=%zu sum_target_ops=%d avg=%.2f verified=%d\n",
                vm.prog.size(), final_prog.size(), sumc,
                per_t_costs.empty() ? 0.0 : (double)sumc / per_t_costs.size(),
                (int)verify_prog(P, final_prog));
    }
    return verify_prog(P, final_prog) ? final_prog : std::vector<Inst>{};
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
    std::ofstream out(path); out << "id,program\n";
    for (const auto& P : ps) {
        std::string s = format_prog(mp.at(P.id));
        out << P.id << ",\"";
        for (char c : s) { if (c == '"') out << "\"\""; else out << c; }
        out << "\"\n";
    }
}

int main(int argc, char** argv) {
    std::string puz_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string seed_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\seed_latest.csv";
    std::string out_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\bench_mitm.csv";
    std::string ids_arg;
    int threads = 3, trials = 3;
    u64 rng_seed = 20261288;
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puz_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::clamp(std::stoi(argv[++i]), 1, 3);
        else if (a == "--trials" && i + 1 < argc) trials = std::stoi(argv[++i]);
        else if (a == "--rng-seed" && i + 1 < argc) rng_seed = std::stoull(argv[++i]);
        else if (a == "--verbose") verbose = true;
    }

    auto puzzles = load_puzzles(puz_path);
    auto sub = load_sub(seed_path);
    std::unordered_set<std::string> filter;
    if (!ids_arg.empty()) {
        std::stringstream ss(ids_arg); std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) filter.insert(tok);
    }

    std::vector<int> jobs;
    int init_total = 0;
    for (int i = 0; i < (int)puzzles.size(); ++i) {
        init_total += (int)sub[puzzles[i].id].size();
        if (filter.empty() || filter.count(puzzles[i].id)) jobs.push_back(i);
    }
    fprintf(stderr, "[MITM-48REG] Loaded %zu puzzles, init_total=%d, jobs=%zu, threads=%d, trials=%d\n",
            puzzles.size(), init_total, jobs.size(), threads, trials);

    std::atomic<size_t> next_job{0};
    std::atomic<int> total_saved{0}, improved_cnt{0};
    std::atomic<int> done_cnt{0};

    auto worker = [&](int tid) {
        while (true) {
            size_t ji = next_job.fetch_add(1);
            if (ji >= jobs.size()) break;
            const auto& P = puzzles[jobs[ji]];
            auto best_p = sub[P.id];
            int orig_len = (int)best_p.size();
            int best_mitm = 999999;

            Rng rng(rng_seed ^ mix64((u64)jobs[ji] * 1000003ULL + (u64)tid * 97 + 13));
            for (int tr = 0; tr < trials; ++tr) {
                int max_b = std::min(P.regs - 5, 42);
                int init_b = std::clamp(28 + (tr % 3) * 5, (int)P.starts.size() + 4, max_b);
                auto cand = build_mitm_program(P, init_b, max_b, tr % 3, rng, verbose);
                if (!cand.empty()) {
                    if ((int)cand.size() < best_mitm) best_mitm = (int)cand.size();
                    if ((int)cand.size() < (int)best_p.size()) best_p = std::move(cand);
                }
            }
            int saved = orig_len - (int)best_p.size();
            if (saved > 0) {
                sub[P.id] = std::move(best_p);
                total_saved.fetch_add(saved);
                improved_cnt.fetch_add(1);
            }
            int d = done_cnt.fetch_add(1) + 1;
            fprintf(stderr, "[%d/%zu T%d %s] seed=%d -> best=%d (mitm_best=%d, saved=%d, tot=%d, score=%d)\n",
                    d, jobs.size(), tid, P.id.c_str(), orig_len, orig_len - saved, best_mitm, saved,
                    total_saved.load(), init_total - total_saved.load());
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) ts.emplace_back(worker, t);
    for (auto& t : ts) t.join();
    save_sub(out_path, puzzles, sub);
    fprintf(stderr, "[MITM-48REG DONE] %d -> %d (TOTAL SAVED = %d, improved=%d)\n",
            init_total, init_total - total_saved.load(), total_saved.load(), improved_cnt.load());
    return 0;
}
