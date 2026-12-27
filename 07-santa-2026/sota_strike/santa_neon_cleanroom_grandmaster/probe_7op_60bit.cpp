// Clean-room 46-register F2*F2+-F2 Two-Pointer + Factor + Mod-Div + Bilinear Constructor Probe
// 100% clean-room C++20, <= 3 threads.
#include <algorithm>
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
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8  = uint8_t;
using u128 = unsigned __int128;

enum : u8 { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3 };
static constexpr char OP_CH[4] = {'+', '-', '*', '/'};

struct Rng {
    u64 s;
    explicit Rng(u64 x = 123456789ULL) : s(x ? x : 1ULL) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u32 next_u32(u32 m) { return (u32)(((u128)next() * m) >> 64); }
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

struct Inst { u8 op, i, j, k; };
struct Puzzle {
    std::string id;
    std::vector<u64> starts, targets;
    u64 vl = 0;
    int regs = 48;
};

static bool verify_prog(const Puzzle& p, const std::vector<Inst>& prog) {
    u64 R[64] = {}; bool def[64] = {};
    std::unordered_set<u64> seen;
    for (size_t i = 0; i < p.starts.size(); ++i) { R[i] = p.starts[i]; def[i] = true; seen.insert(R[i]); }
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

// Fast Miller-Rabin + Pollard-Rho for factoring 60-bit U = T +- v
static inline u64 mul_mod(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static u64 pow_mod(u64 a, u64 e, u64 m) {
    u64 r = 1; a %= m;
    while (e) { if (e & 1) r = mul_mod(r, a, m); a = mul_mod(a, a, m); e >>= 1; }
    return r;
}
static bool is_prime(u64 n) {
    if (n < 2) return false;
    for (u64 p : {2ULL,3ULL,5ULL,7ULL,11ULL,13ULL,17ULL,19ULL,23ULL,29ULL,31ULL,37ULL}) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1; int s = 0;
    while ((d & 1) == 0) { d >>= 1; ++s; }
    for (u64 a : {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL}) {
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
static u64 pollard_rho(u64 n) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (u64 c = 1; c < 32; ++c) {
        u64 x = 2, y = 2, d = 1;
        auto f = [&](u64 v) { return (mul_mod(v, v, n) + c) % n; };
        u64 q = 1;
        int it = 0;
        while (d == 1 && it < 2000) {
            u64 sx = x, sy = y;
            for (int k = 0; k < 32; ++k) {
                x = f(x); y = f(f(y));
                u64 diff = x > y ? x - y : y - x;
                if (diff) q = mul_mod(q, diff, n);
            }
            d = std::gcd(q, n);
            if (d == n) {
                x = sx; y = sy; d = 1;
                while (d == 1) {
                    x = f(x); y = f(f(y));
                    u64 diff = x > y ? x - y : y - x;
                    d = std::gcd(diff, n);
                }
            }
            ++it;
        }
        if (d > 1 && d < n) return d;
    }
    return n;
}
static void factorize(u64 n, std::vector<u64>& pf) {
    pf.clear();
    if (n <= 1) return;
    static constexpr u64 SP[] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127};
    for (u64 p : SP) while (n % p == 0) { pf.push_back(p); n /= p; }
    std::vector<u64> st;
    if (n > 1) st.push_back(n);
    while (!st.empty()) {
        u64 x = st.back(); st.pop_back();
        if (x <= 1) continue;
        if (is_prime(x)) { pf.push_back(x); continue; }
        u64 d = pollard_rho(x);
        if (d == x || d == 1) { pf.push_back(x); continue; }
        st.push_back(d); st.push_back(x / d);
    }
    std::sort(pf.begin(), pf.end());
}
static void get_divisors(u64 n, std::vector<u64>& divs, int max_divs = 512) {
    static thread_local std::vector<u64> pf;
    factorize(n, pf);
    divs.clear(); divs.push_back(1);
    size_t i = 0;
    while (i < pf.size()) {
        size_t j = i;
        while (j < pf.size() && pf[j] == pf[i]) ++j;
        u64 p = pf[i]; int e = (int)(j - i);
        size_t cur_sz = divs.size();
        u64 pk = 1;
        for (int k = 1; k <= e; ++k) {
            pk *= p;
            for (size_t m = 0; m < cur_sz; ++m) {
                if ((int)divs.size() >= max_divs) break;
                divs.push_back(divs[m] * pk);
            }
            if ((int)divs.size() >= max_divs) break;
        }
        i = j;
    }
}

// Flat open-addressing hash map u64 -> u32 (index into pool)
struct FlatMap {
    std::vector<u64> keys;
    std::vector<u32> vals;
    u64 mask = 0;
    void init(size_t cap_pow2) {
        keys.assign(cap_pow2, 0);
        vals.assign(cap_pow2, 0);
        mask = cap_pow2 - 1;
    }
    void clear() { std::fill(keys.begin(), keys.end(), 0); }
    static inline u64 h64(u64 x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    inline bool insert_if_absent(u64 k, u32 v) {
        u64 idx = h64(k) & mask;
        while (true) {
            u64 ck = keys[idx];
            if (ck == 0) { keys[idx] = k; vals[idx] = v; return true; }
            if (ck == k) return false;
            idx = (idx + 1) & mask;
        }
    }
    inline int find(u64 k) const {
        u64 idx = h64(k) & mask;
        while (true) {
            u64 ck = keys[idx];
            if (ck == 0) return -1;
            if (ck == k) return (int)vals[idx];
            idx = (idx + 1) & mask;
        }
    }
};

struct Node2 {
    u64 val;
    u32 pa, pb; // indices into nodes[] (for dep=0: pa=reg_idx; for dep=1,2: indices into nodes[])
    u8 op;
    u8 dep;     // 0, 1, or 2
};

struct SynthStep { u64 val, a, b; u8 op; };

// Build F0, F1, F2 (ALL dep<=2 values with 1-scratch-reg execution!)
struct TableF012 {
    std::vector<Node2> nodes;
    std::vector<std::pair<u64, u32>> sorted; // (val, node_idx)
    FlatMap hmap;
    int n0 = 0, n1 = 0, n2 = 0;

    TableF012() { hmap.init(1 << 20); nodes.reserve(550000); sorted.reserve(550000); }

    void build(const std::vector<std::pair<u64, int>>& reg_vals, u64 vl, int max_f2 = 450000) {
        hmap.clear();
        nodes.clear();
        // F0
        for (auto [v, r] : reg_vals) {
            if (!v || v > vl) continue;
            u32 idx = (u32)nodes.size();
            if (hmap.insert_if_absent(v, idx)) {
                nodes.push_back({v, (u32)r, 0, 0, 0});
            }
        }
        n0 = (int)nodes.size();
        // F1 = F0 op F0
        for (int i = 0; i < n0; ++i) {
            u64 a = nodes[i].val;
            for (int j = i; j < n0; ++j) {
                u64 b = nodes[j].val;
                auto add1 = [&](u64 v, u8 op, u32 ia, u32 ib) {
                    if (!v || v > vl) return;
                    u32 idx = (u32)nodes.size();
                    if (hmap.insert_if_absent(v, idx)) nodes.push_back({v, ia, ib, op, 1});
                };
                if (a <= vl - b) add1(a + b, OP_ADD, i, j);
                if (a > b) add1(a - b, OP_SUB, i, j);
                else if (b > a) add1(b - a, OP_SUB, j, i);
                if (a > 1 && b > 1 && a <= vl / b) add1(a * b, OP_MUL, i, j);
                if (b > 1 && a % b == 0 && a > b) add1(a / b, OP_DIV, i, j);
                if (a > 1 && b % a == 0 && b > a) add1(b / a, OP_DIV, j, i);
                if (a == b && a > 1) add1(1, OP_DIV, i, j);
            }
        }
        n1 = (int)nodes.size();
        // F2 = F1 op F0 (always executable in 1 scratch reg!)
        // Shuffle/stride if needed, or fill all (usually ~300K-450K fits completely in 550K!)
        for (int i = n0; i < n1 && (int)nodes.size() < n1 + max_f2; ++i) {
            u64 a = nodes[i].val;
            for (int j = 0; j < n0 && (int)nodes.size() < n1 + max_f2; ++j) {
                u64 b = nodes[j].val;
                auto add2 = [&](u64 v, u8 op, u32 ia, u32 ib) {
                    if (!v || v > vl) return;
                    u32 idx = (u32)nodes.size();
                    if (hmap.insert_if_absent(v, idx)) nodes.push_back({v, ia, ib, op, 2});
                };
                if (a <= vl - b) add2(a + b, OP_ADD, i, j);
                if (a > b) add2(a - b, OP_SUB, i, j);
                else if (b > a) add2(b - a, OP_SUB, j, i);
                if (a > 1 && b > 1 && a <= vl / b) add2(a * b, OP_MUL, i, j);
                if (b > 1 && a % b == 0 && a > b) add2(a / b, OP_DIV, i, j);
                if (a > 1 && b % a == 0 && b > a) add2(b / a, OP_DIV, j, i);
            }
        }
        n2 = (int)nodes.size();
        sorted.resize(n2);
        for (int i = 0; i < n2; ++i) sorted[i] = {nodes[i].val, (u32)i};
        std::sort(sorted.begin(), sorted.end(), [](const auto& x, const auto& y){ return x.first < y.first; });
    }

    // Emit instructions to compute node `idx` into `dest_reg` using ONLY `dest_reg` (all F0 are in fixed regs!)
    void emit_into(u32 idx, int dest_reg, std::vector<Inst>& out) const {
        const Node2& nd = nodes[idx];
        if (nd.dep == 0) return; // already in reg nd.pa!
        if (nd.dep == 1) {
            out.push_back({nd.op, (u8)nodes[nd.pa].pa, (u8)nodes[nd.pb].pa, (u8)dest_reg});
            return;
        }
        // dep == 2: one of pa, pb is dep 1 and the other is dep 0!
        if (nodes[nd.pa].dep == 1) {
            emit_into(nd.pa, dest_reg, out);
            out.push_back({nd.op, (u8)dest_reg, (u8)nodes[nd.pb].pa, (u8)dest_reg});
        } else {
            emit_into(nd.pb, dest_reg, out);
            out.push_back({nd.op, (u8)nodes[nd.pa].pa, (u8)dest_reg, (u8)dest_reg});
        }
    }
    inline int reg_of(u32 idx, int scratch) const {
        return nodes[idx].dep == 0 ? (int)nodes[idx].pa : scratch;
    }
};

// Plan to compute target T into scratch reg `s0` using at most 2 scratch regs (`s0`, `s1`)!
struct Plan {
    int cost = 999;
    std::vector<Inst> insts;
    u64 intermediate_to_keep = 0; // optional valuable intermediate
};

// Search T using ONLY F0..F2 with 2 scratch regs (s0, s1), returning <= 8-op plans!
// Checks:
//  A) Direct F0/F1/F2 (0..2 ops)
//  B) 1-op combine: u op v with u, v in F012 (<= 5 ops)
//  C) 2-op combine: (u * v) +- w with u, v, w in F012 using TWO-POINTER SCAN (<= 8 ops!)
//  D) 2-op combine with F3 residual: (u * v) +- (w op f) with cost(u)+cost(v) <= 3, w in F2, f in F0 (<= 8 ops!)
//  E) Factor T +- f (f in F0): T +- f = u * v with u in F012, v in F012 or F3 (<= 7 ops!)
//  F) Mod-div by d in F01: T = q*d +- r with r in F012 and q in F012 or F3 (<= 8 ops!)
//  G) Target-diff shift: T = L +- X (L in F0 near T!) where X is solved by A/B/C/E/F in <= best-2 ops!
static Plan solve_one_target(const TableF012& tbl, u64 T, u64 vl, int s0, int s1, int max_cost, bool do_factor, bool do_shift) {
    Plan best; best.cost = max_cost + 1;
    const auto& nds = tbl.nodes;
    const auto& srt = tbl.sorted;
    int N = (int)srt.size();

    // Helper: emit (u op1 v) op2 w into s0 using s0, s1 (where u, v, w are in F012)
    auto try_uv_w = [&](u32 iu, u32 iv, u8 op1, bool has_w, u32 iw, u8 op2, bool uv_first) {
        int c = nds[iu].dep + nds[iv].dep + 1 + (has_w ? nds[iw].dep + 1 : 0);
        if (c >= best.cost) return;
        std::vector<Inst> ops; ops.reserve(c);
        int ru = (nds[iu].dep == 0) ? (int)nds[iu].pa : s0;
        if (nds[iu].dep > 0) tbl.emit_into(iu, s0, ops);
        int rv;
        if (iv == iu) rv = ru;
        else if (nds[iv].dep == 0) rv = (int)nds[iv].pa;
        else { rv = (ru == s0) ? s1 : s0; tbl.emit_into(iv, rv, ops); }
        ops.push_back({op1, (u8)ru, (u8)rv, (u8)s0}); // s0 = u op1 v, s1 is FREE!
        if (has_w) {
            int rw = (nds[iw].dep == 0) ? (int)nds[iw].pa : s1;
            if (nds[iw].dep > 0) tbl.emit_into(iw, s1, ops);
            if (uv_first) ops.push_back({op2, (u8)s0, (u8)rw, (u8)s0});
            else          ops.push_back({op2, (u8)rw, (u8)s0, (u8)s0});
        }
        best.cost = (int)ops.size();
        best.insts = std::move(ops);
    };

    // Helper: emit (u op1 v) op2 (w op3 f) into s0 using s0, s1 (f in F0, w in F012 -> w op3 f is F3 in s1!)
    auto try_uv_wf = [&](u32 iu, u32 iv, u8 op1, u32 iw, u32 if0, u8 op3, bool w_first3, u8 op2, bool uv_first2) {
        int c = nds[iu].dep + nds[iv].dep + 1 + nds[iw].dep + 1 + 1;
        if (c >= best.cost) return;
        std::vector<Inst> ops; ops.reserve(c);
        int ru = (nds[iu].dep == 0) ? (int)nds[iu].pa : s0;
        if (nds[iu].dep > 0) tbl.emit_into(iu, s0, ops);
        int rv;
        if (iv == iu) rv = ru;
        else if (nds[iv].dep == 0) rv = (int)nds[iv].pa;
        else { rv = (ru == s0) ? s1 : s0; tbl.emit_into(iv, rv, ops); }
        ops.push_back({op1, (u8)ru, (u8)rv, (u8)s0}); // s0 = u op1 v, s1 is FREE!
        int rw = (nds[iw].dep == 0) ? (int)nds[iw].pa : s1;
        if (nds[iw].dep > 0) tbl.emit_into(iw, s1, ops);
        int rf = (int)nds[if0].pa;
        if (w_first3) ops.push_back({op3, (u8)rw, (u8)rf, (u8)s1});
        else          ops.push_back({op3, (u8)rf, (u8)rw, (u8)s1});
        if (uv_first2) ops.push_back({op2, (u8)s0, (u8)s1, (u8)s0});
        else           ops.push_back({op2, (u8)s1, (u8)s0, (u8)s0});
        best.cost = (int)ops.size();
        best.insts = std::move(ops);
    };

    // A) Direct lookup in F012
    int hit = tbl.hmap.find(T);
    if (hit >= 0) {
        best.cost = nds[hit].dep;
        best.insts.clear();
        tbl.emit_into((u32)hit, s0, best.insts);
        return best;
    }

    // B) 1-op combine: T = u op v (u in F01, v in F012 -> <= 4 ops; or u,v in F2 -> 5 ops via two-pointer)
    for (int i = 0; i < tbl.n1; ++i) {
        u64 a = nds[i].val; int da = nds[i].dep;
        if (da + 1 >= best.cost) continue;
        auto chk = [&](u64 need, u8 op, bool af) {
            int j = tbl.hmap.find(need);
            if (j >= 0) {
                if (af) try_uv_w((u32)i, (u32)j, op, false, 0, 0, true);
                else    try_uv_w((u32)j, (u32)i, op, false, 0, 0, true);
            }
        };
        if (T > a) chk(T - a, OP_ADD, true);
        if (T <= vl - a) chk(T + a, OP_SUB, false);
        if (a > T) chk(a - T, OP_SUB, true);
        if (a > 1 && T % a == 0) chk(T / a, OP_MUL, true);
        if (a > 1 && (u128)T * a <= vl) chk(T * a, OP_DIV, false);
    }
    if (best.cost <= 3) return best;

    // C + D) TWO-POINTER SCAN over sorted F012 for T = u * v +- w (AND u * v +- (w op f))!
    // Scan u ascending from 2 up to sqrt(T) (and slightly above for exact nearness)
    int r_ptr = N - 1;
    // Find first u >= 2
    int l_start = 0;
    while (l_start < N && srt[l_start].first < 2) ++l_start;

    for (int l = l_start; l < N; ++l) {
        u64 u = srt[l].first;
        if ((u128)u * u > (u128)T + (u128)(T >> 2)) break; // u <= ~1.12 * sqrt(T)
        u32 iu = srt[l].second;
        int du = nds[iu].dep;
        if (du + 2 >= best.cost) continue;

        u64 v_want = T / u;
        while (r_ptr > l && srt[r_ptr].first > v_want) --r_ptr;
        // Check a window around r_ptr: [r_ptr - 2 .. r_ptr + 2]
        int r_lo = std::max(l, r_ptr - 2);
        int r_hi = std::min(N - 1, r_ptr + 3);
        for (int r = r_lo; r <= r_hi; ++r) {
            u64 v = srt[r].first;
            u128 prod = (u128)u * v;
            if (prod > vl) continue;
            u32 iv = srt[r].second;
            int duv = du + nds[iv].dep;
            if (duv + 1 >= best.cost) continue;
            if (prod == T) {
                try_uv_w(iu, iv, OP_MUL, false, 0, 0, true);
                continue;
            }
            if (duv + 2 >= best.cost) continue;
            u64 rem = (prod < T) ? (T - (u64)prod) : ((u64)prod - T);
            u8 op2 = (prod < T) ? OP_ADD : OP_SUB;
            int iw = tbl.hmap.find(rem);
            if (iw >= 0) {
                try_uv_w(iu, iv, OP_MUL, true, (u32)iw, op2, true);
            } else if (duv + 4 < best.cost || (duv + 3 < best.cost)) {
                // Check if rem = w op3 f (w in F012, f in F0) -> costs duv + dep(w) + 3!
                // Only do this if rem is small enough or duv <= 3!
                if (duv + 3 < best.cost) {
                    int max_dw = best.cost - duv - 4;
                    if (max_dw >= 0) {
                        for (int fi = 0; fi < tbl.n0; ++fi) {
                            u64 f = nds[fi].val;
                            // rem = w + f => w = rem - f
                            if (rem > f) {
                                int j = tbl.hmap.find(rem - f);
                                if (j >= 0 && nds[j].dep <= max_dw)
                                    try_uv_wf(iu, iv, OP_MUL, (u32)j, (u32)fi, OP_ADD, true, op2, true);
                            }
                            if (rem <= vl - f) {
                                int j = tbl.hmap.find(rem + f);
                                if (j >= 0 && nds[j].dep <= max_dw)
                                    try_uv_wf(iu, iv, OP_MUL, (u32)j, (u32)fi, OP_SUB, true, op2, true);
                            }
                            if (f > rem) {
                                int j = tbl.hmap.find(f - rem);
                                if (j >= 0 && nds[j].dep <= max_dw)
                                    try_uv_wf(iu, iv, OP_MUL, (u32)j, (u32)fi, OP_SUB, false, op2, true);
                            }
                            if (f > 1 && rem % f == 0) {
                                int j = tbl.hmap.find(rem / f);
                                if (j >= 0 && nds[j].dep <= max_dw)
                                    try_uv_wf(iu, iv, OP_MUL, (u32)j, (u32)fi, OP_MUL, true, op2, true);
                            }
                        }
                    }
                }
            }
        }
    }

    // E) Exact Factoring of U = T +- f (only T itself + 6 small f in F0 so it's instant!)
    if (do_factor && best.cost > 6) {
        std::vector<u64> divs;
        auto check_U = [&](u64 U, bool has_f, u32 if0, u8 fop, bool U_first) {
            int fcost = has_f ? 1 : 0;
            if (fcost + 2 >= best.cost) return;
            get_divisors(U, divs, 256);
            for (u64 d : divs) {
                if (d < 2 || d * d > U) continue;
                u64 q = U / d;
                int id = tbl.hmap.find(d);
                int iq = tbl.hmap.find(q);
                if (id >= 0 && iq >= 0) {
                    if (!has_f) try_uv_w((u32)id, (u32)iq, OP_MUL, false, 0, 0, true);
                    else        try_uv_w((u32)id, (u32)iq, OP_MUL, true, if0, fop, U_first);
                } else if (id >= 0 || iq >= 0) {
                    u32 ik = (id >= 0) ? (u32)id : (u32)iq;
                    u64 oth = (id >= 0) ? q : d;
                    int dk = nds[ik].dep;
                    if (dk + fcost + 3 < best.cost) {
                        int max_dw = best.cost - dk - fcost - 3;
                        for (int fi = 0; fi < tbl.n0 && max_dw >= 0; ++fi) {
                            u64 f = nds[fi].val;
                            auto hit_oth = [&](int j, u8 op3, bool w_first) {
                                if (j < 0 || nds[j].dep > max_dw) return;
                                int c = nds[j].dep + 1 + dk + 1 + fcost;
                                if (c >= best.cost) return;
                                std::vector<Inst> ops; ops.reserve(c);
                                int rw = (nds[j].dep == 0) ? (int)nds[j].pa : s0;
                                if (nds[j].dep > 0) tbl.emit_into((u32)j, s0, ops);
                                int rf = (int)nds[fi].pa;
                                if (w_first) ops.push_back({op3, (u8)rw, (u8)rf, (u8)s0});
                                else         ops.push_back({op3, (u8)rf, (u8)rw, (u8)s0});
                                int rk = (dk == 0) ? (int)nds[ik].pa : s1;
                                if (dk > 0) tbl.emit_into(ik, s1, ops);
                                ops.push_back({OP_MUL, (u8)s0, (u8)rk, (u8)s0});
                                if (has_f) {
                                    int r0 = (int)nds[if0].pa;
                                    if (U_first) ops.push_back({fop, (u8)s0, (u8)r0, (u8)s0});
                                    else         ops.push_back({fop, (u8)r0, (u8)s0, (u8)s0});
                                }
                                best.cost = (int)ops.size();
                                best.insts = std::move(ops);
                                max_dw = best.cost - dk - fcost - 3;
                            };
                            if (oth > f) hit_oth(tbl.hmap.find(oth - f), OP_ADD, true);
                            if (oth <= vl - f) hit_oth(tbl.hmap.find(oth + f), OP_SUB, true);
                            if (f > oth) hit_oth(tbl.hmap.find(f - oth), OP_SUB, false);
                            if (f > 1 && oth % f == 0) hit_oth(tbl.hmap.find(oth / f), OP_MUL, true);
                        }
                    }
                }
            }
        };
        check_U(T, false, 0, 0, true);
        int flim = std::min(tbl.n0, 6);
        for (int fi = 0; fi < flim && best.cost > 5; ++fi) {
            u64 f = nds[fi].val;
            if (T > f) check_U(T - f, true, (u32)fi, OP_ADD, true);
            if (T <= vl - f) check_U(T + f, true, (u32)fi, OP_SUB, true);
        }
    }

    // F) Target-Shift: T = L +- X for the 2 closest L in F0 (so X is smaller than T!), solved recursively in <= best.cost - 2!
    if (do_shift && best.cost > 6) {
        std::vector<std::pair<u64, int>> near;
        for (int fi = 0; fi < tbl.n0; ++fi) {
            u64 L = nds[fi].val;
            if (L == T) continue;
            u64 diff = (L > T) ? (L - T) : (T - L);
            if (diff < (T >> 1)) near.push_back({diff, fi});
        }
        std::sort(near.begin(), near.end());
        int lim = std::min<int>((int)near.size(), 2);
        for (int k = 0; k < lim; ++k) {
            int fi = near[k].second; u64 L = nds[fi].val;
            u64 X = near[k].first;
            Plan sub = solve_one_target(tbl, X, vl, s0, s1, best.cost - 2, false, false);
            if (sub.cost + 1 < best.cost) {
                if (L > T) sub.insts.push_back({OP_SUB, (u8)nds[fi].pa, (u8)s0, (u8)s0});
                else       sub.insts.push_back({OP_ADD, (u8)nds[fi].pa, (u8)s0, (u8)s0});
                best.cost = (int)sub.insts.size();
                best.insts = std::move(sub.insts);
            }
        }
    }

    // G) Mod-div by m in F01: T = q*m +- r (only if still > 7 ops!)
    if (do_shift && best.cost > 7) {
        struct QCand { u64 q; int base_c; u32 im, ir; u8 op_r; };
        std::vector<QCand> qc;
        for (int im = 0; im < tbl.n1; ++im) {
            u64 m = nds[im].val;
            if (m < 100 || m >= T) continue;
            int dm = nds[im].dep;
            if (dm + 3 >= best.cost) continue;
            u64 q0 = T / m, r0 = T % m;
            if (r0 == 0) {
                qc.push_back({q0, dm + 1, (u32)im, 0xFFFFFFFFu, OP_ADD});
                continue;
            }
            int ir0 = tbl.hmap.find(r0);
            if (ir0 >= 0 && nds[ir0].dep <= 1 && dm + nds[ir0].dep + 3 < best.cost) {
                qc.push_back({q0, dm + nds[ir0].dep + 2, (u32)im, (u32)ir0, OP_ADD});
            }
            u64 r1 = m - r0;
            if ((u128)(q0 + 1) * m <= vl) {
                int ir1 = tbl.hmap.find(r1);
                if (ir1 >= 0 && nds[ir1].dep <= 1 && dm + nds[ir1].dep + 3 < best.cost) {
                    qc.push_back({q0 + 1, dm + nds[ir1].dep + 2, (u32)im, (u32)ir1, OP_SUB});
                }
            }
        }
        std::sort(qc.begin(), qc.end(), [](const QCand& a, const QCand& b) {
            double sa = a.base_c + 0.14 * std::log2((double)a.q + 1.0);
            double sb = b.base_c + 0.14 * std::log2((double)b.q + 1.0);
            return sa < sb;
        });
        int lim = std::min<int>((int)qc.size(), 5);
        for (int k = 0; k < lim; ++k) {
            const auto& c = qc[k];
            int cap = best.cost - 1 - c.base_c;
            if (cap < 1) continue;
            Plan sub = solve_one_target(tbl, c.q, vl, s0, s1, cap, false, false);
            if (sub.cost <= cap) {
                std::vector<Inst> ops = std::move(sub.insts);
                int rm = (nds[c.im].dep == 0) ? (int)nds[c.im].pa : s1;
                if (nds[c.im].dep > 0) tbl.emit_into(c.im, s1, ops);
                ops.push_back({OP_MUL, (u8)s0, (u8)rm, (u8)s0});
                if (c.ir != 0xFFFFFFFFu) {
                    int rr = (nds[c.ir].dep == 0) ? (int)nds[c.ir].pa : s1;
                    if (nds[c.ir].dep > 0) tbl.emit_into(c.ir, s1, ops);
                    ops.push_back({c.op_r, (u8)s0, (u8)rr, (u8)s0});
                }
                if ((int)ops.size() < best.cost) {
                    best.cost = (int)ops.size();
                    best.insts = std::move(ops);
                }
            }
        }
    }

    return best;
}

static std::vector<std::string> parse_csv(const std::string& line) {
    std::vector<std::string> cols; std::string cur; bool q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (q) { if (c == '"') { if (i+1 < line.size() && line[i+1] == '"') { cur.push_back('"'); ++i; } else q = false; } else cur.push_back(c); }
        else { if (c == '"') q = true; else if (c == ',') { cols.push_back(cur); cur.clear(); } else if (c != '\r' && c != '\n') cur.push_back(c); }
    }
    cols.push_back(cur); return cols;
}
static std::vector<u64> parse_arr(const std::string& s) {
    std::vector<u64> v; u64 c = 0; bool in = false;
    for (char ch : s) { if (ch >= '0' && ch <= '9') { c = c*10 + (u64)(ch-'0'); in = true; } else if (in) { v.push_back(c); c = 0; in = false; } }
    if (in) v.push_back(c); return v;
}

static std::vector<Inst> run_constructor(const Puzzle& P, int n_setup, u64 seed) {
    Rng rng(seed);
    int s0 = P.regs - 2, s1 = P.regs - 1;
    int max_base = P.regs - 2; // 46 live registers!
    std::vector<u64> R(P.regs, 0);
    std::vector<bool> def(P.regs, false);
    std::vector<Inst> prog;
    std::unordered_set<u64> live_set;
    std::unordered_set<u64> rem_t(P.targets.begin(), P.targets.end());
    int n_regs_used = 0;
    for (size_t i = 0; i < P.starts.size(); ++i) {
        R[i] = P.starts[i]; def[i] = true; live_set.insert(R[i]); rem_t.erase(R[i]);
        n_regs_used = (int)i + 1;
    }

    // Determine target bit scale
    u64 max_t = *std::max_element(P.targets.begin(), P.targets.end());
    int max_bits = 64 - __builtin_clzll(max_t);
    int half_bits = max_bits / 2; // ~30b for 60b targets, ~25b for 50b targets, ~15b for 30b targets

    // Phase 1: Build a rich, multi-scale base table of `n_setup` registers spanning 1..half_bits!
    // Target bucket counts: ~40% in [1..half_bits/2], ~60% in [half_bits/2..half_bits+2]!
    for (int step = 0; step < n_setup && n_regs_used < max_base; ++step) {
        // Pick best 1-op candidate from current regs to maximize bit-scale coverage
        int want_bits = 3 + ((step * (half_bits + 2)) / std::max(1, n_setup));
        u64 best_v = 0; Inst best_ins = {0,0,0,0}; double best_sc = -1e9;
        for (int i = 0; i < n_regs_used; ++i) {
            for (int j = i; j < n_regs_used; ++j) {
                auto cand = [&](u8 op, int ia, int ib) {
                    u64 v = eval_op(op, R[ia], R[ib], P.vl);
                    if (!v || live_set.count(v)) return;
                    int b = 64 - __builtin_clzll(v);
                    // Prefer hitting exact want_bits, slightly randomize for diversity, huge bonus if v is a target!
                    double sc = -std::abs(b - want_bits) * 2.0 + (rng.next_u32(1000) * 0.001);
                    if (rem_t.count(v)) sc += 1000.0;
                    // Prefer odd / coprime-ish numbers for richer products
                    if (v & 1) sc += 0.3;
                    if (sc > best_sc) { best_sc = sc; best_v = v; best_ins = {op, (u8)ia, (u8)ib, (u8)n_regs_used}; }
                };
                cand(OP_ADD, i, j);
                if (R[i] > R[j]) cand(OP_SUB, i, j);
                else if (R[j] > R[i]) cand(OP_SUB, j, i);
                if (R[i] > 1 && R[j] > 1) cand(OP_MUL, i, j);
                if (R[j] > 1 && R[i] % R[j] == 0) cand(OP_DIV, i, j);
                if (R[i] > 1 && R[j] % R[i] == 0) cand(OP_DIV, j, i);
            }
        }
        if (!best_v) break;
        prog.push_back(best_ins);
        R[n_regs_used] = best_v; def[n_regs_used] = true;
        live_set.insert(best_v); rem_t.erase(best_v);
        ++n_regs_used;
    }

    TableF012 tbl;
    int t_idx = 0;
    std::vector<int> per_t_costs;
    while (!rem_t.empty()) {
        std::vector<std::pair<u64, int>> rvals;
        for (int r = 0; r < max_base; ++r) if (def[r]) rvals.push_back({R[r], r});
        tbl.build(rvals, P.vl, 280000);

        // Two-pass target selection: fast pass (no factor/mod-div) across ALL remaining targets,
        // then full pass on top-6 targets ONLY if fast pass didn't beat 7 ops!
        Plan best_p; best_p.cost = 999; u64 best_t = 0;
        std::vector<u64> todo(rem_t.begin(), rem_t.end());
        std::sort(todo.begin(), todo.end());
        for (u64 T : todo) {
            int cap = std::min(10, best_p.cost - 1);
            if (cap < 1) break;
            Plan p = solve_one_target(tbl, T, P.vl, s0, s1, cap, false, false);
            if (p.cost < best_p.cost) {
                best_p = std::move(p);
                best_t = T;
                if (best_p.cost <= 6) break;
            }
        }
        if (best_p.cost > 7) {
            for (u64 T : todo) {
                int cap = std::min(12, best_p.cost - 1);
                if (cap < 1) break;
                Plan p = solve_one_target(tbl, T, P.vl, s0, s1, cap, true, true);
                if (p.cost < best_p.cost) {
                    best_p = std::move(p);
                    best_t = T;
                    if (best_p.cost <= 7) break;
                }
            }
        }
        if (best_p.cost > 200) {
            std::cerr << "  [WARN] Failed to solve remaining " << rem_t.size() << " targets within 12 ops!\n";
            return {};
        }
        per_t_costs.push_back(best_p.cost);
        // Execute best_p and ALSO optionally save `best_t` (or a useful intermediate) into a free/victim register!
        // Choose destination register for final op of best_p!
        int dest = -1;
        if (n_regs_used < max_base) {
            dest = n_regs_used++;
        } else {
            // Replace an older large-bit target reg if we already have >= 6 large regs, keeping small/mid base intact!
            int best_vic = -1;
            int big_cnt = 0;
            for (int r = 0; r < max_base; ++r) if (64 - __builtin_clzll(R[r]) >= max_bits - 6) ++big_cnt;
            if (big_cnt >= 10) {
                // Evict one of the big regs (round-robin)
                int pick = rng.next_u32((u32)big_cnt), seen_b = 0;
                for (int r = 0; r < max_base; ++r) {
                    if (64 - __builtin_clzll(R[r]) >= max_bits - 6) {
                        if (seen_b++ == pick) { best_vic = r; break; }
                    }
                }
            } else {
                // Keep first 36 base regs, rotate regs [36..45]
                best_vic = 36 + (t_idx % (max_base - 36));
            }
            dest = best_vic;
        }
        if (!best_p.insts.empty()) {
            best_p.insts.back().k = (u8)dest;
            for (const auto& ins : best_p.insts) {
                u64 v = eval_op(ins.op, R[ins.i], R[ins.j], P.vl);
                R[ins.k] = v; def[ins.k] = true;
                rem_t.erase(v);
                prog.push_back(ins);
            }
            // Also keep `R[s1]` if it was a fresh mid-size value and we still have free base regs!
            if (n_regs_used < max_base && def[s1] && R[s1] > 1 && !live_set.count(R[s1])) {
                // Wait: s1 is already in s1, we can't move without an op, so ignore
            }
        }
        live_set.insert(best_t);
        rem_t.erase(best_t);
        ++t_idx;
    }
    return prog;
}

int main() {
    std::string puz_path = "D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv";
    std::unordered_set<std::string> want = {"scored_0121", "scored_0252", "scored_0182", "scored_0369", "scored_0594", "scored_0941", "scored_0744"};
    std::vector<Puzzle> puzs;
    std::ifstream f(puz_path);
    std::string line; std::getline(f, line);
    while (std::getline(f, line)) {
        auto c = parse_csv(line);
        if (c.size() >= 5 && want.count(c[0])) {
            Puzzle p; p.id = c[0]; p.starts = parse_arr(c[1]); p.targets = parse_arr(c[2]);
            p.vl = std::stoull(c[3]); p.regs = std::stoi(c[4]);
            puzs.push_back(std::move(p));
        }
    }
    for (const auto& P : puzs) {
        auto t0 = std::chrono::steady_clock::now();
        int best_len = 999999;
        for (int n_setup : {18, 28}) {
            auto prog = run_constructor(P, n_setup, 42 + n_setup * 17);
            if (!prog.empty() && verify_prog(P, prog)) {
                if ((int)prog.size() < best_len) best_len = (int)prog.size();
                std::cout << "  " << P.id << " setup=" << n_setup << " -> len=" << prog.size() << " (VALID)\n" << std::flush;
            } else {
                std::cout << "  " << P.id << " setup=" << n_setup << " -> FAILED\n" << std::flush;
            }
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "==> " << P.id << " BEST_SCRATCH=" << best_len << " (" << el << "s)\n" << std::flush;
    }
    return 0;
}
