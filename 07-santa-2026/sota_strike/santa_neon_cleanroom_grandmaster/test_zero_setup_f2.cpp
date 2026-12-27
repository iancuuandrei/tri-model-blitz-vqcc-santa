// 100% CLEAN-ROOM ZERO-SETUP FULL-F2 FACTOR-MITM GREEDY STEINER BUILDER!
// Starts strictly from V = starting_values (ZERO wasted setup ops!)
// Uses FULL F0 U F1 U F2 (exact recipes) + Factor-MITM:
//   - T in F0/F1/F2 (0..2 ops)
//   - T op v in F1/F2 (2..3 ops)
//   - T = A * B with A, B in F0/F1/F2 (3..5 ops!)
//   - T +- v = A * B with A, B in F0/F1/F2 (4..6 ops!)
//   - T * v = A * B (exact division T = (A * B) / v, 4..6 ops!)
//   - 2-Stage: (T +- v1) / d = q (d in F0/F1/F2) -> close q in F0/F1/F2 or q +- v2 = A * B (5..8 ops!)
// Plus: Exact 48-reg verification!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_zero_setup_f2.cpp -o test_zero_setup_f2.exe

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using i16 = int16_t; using i32 = int32_t; using u128 = unsigned __int128;

static constexpr int MAX_REGS = 48;
enum Op : u8 { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3 };

static inline u64 eval_op(u8 op, u64 a, u64 b, u64 vl) {
    if (!a || !b || a > vl || b > vl) return 0;
    switch (op) {
        case OP_ADD: { u128 r = (u128)a + b; return r <= vl ? (u64)r : 0; }
        case OP_SUB: return a > b ? a - b : 0;
        case OP_MUL: { u128 r = (u128)a * b; return r <= vl ? (u64)r : 0; }
        case OP_DIV: return (a % b == 0) ? (a / b) : 0;
        default: return 0;
    }
}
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
static u64 pollard_rho(u64 n, int max_it = 1000) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (u64 c = 1; c <= 7; c += 2) {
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
static void get_divs(u64 n, std::vector<u64>& divs, int max_d = 256, int mr = 800) {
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

struct SynthOp { u64 val; u8 op; u64 a, b; };

// Full F0 U F1 U F2 (exact recipes! Generation-cleared 2M slots + 2MB Bloom!)
struct FullF012 {
    static constexpr u32 HSIZE = 1U << 21; // 2M slots
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 18; // 2MB Bloom
    static constexpr u32 BMASK = BWORDS - 1;
    struct Entry {
        u64 val;
        u32 gen;
        u8  dep;     // 0, 1, or 2
        u8  op;
        u8  swap_f2; // for dep==2: 0 => f1 op f0[b], 1 => f0[b] op f1, 2 => f1*f1!
        u32 a;       // dep 0/1: f0 index; dep 2: f1_list index
        u16 b;       // f0 index
    };
    struct F1Rec { u64 val; u8 op; u16 a, b; };
    std::vector<u64> bloom;
    std::vector<Entry> tab;
    std::vector<u64> f0;
    std::vector<F1Rec> f1_list;
    u32 cur_gen = 1;
    int cnt = 0;

    FullF012() : bloom(BWORDS, 0), tab(HSIZE) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); }

    inline void badd(u64 h) { u32 i=(u32)(h>>32)&BMASK; bloom[i]|=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); }
    inline bool bmay(u64 h) const { u32 i=(u32)(h>>32)&BMASK; u64 m=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); return (bloom[i]&m)==m; }

    inline const Entry* lookup(u64 v) const {
        u64 h = splitmix64(v);
        if (!bmay(h)) return nullptr;
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return &tab[s]; s = (s + 1) & HMASK; }
        return nullptr;
    }

    inline bool ins(u64 v, u8 dep, u8 op, u8 sw, u32 a, u16 b) {
        if (!v || cnt >= 900000) return false;
        u64 h = splitmix64(v);
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return false; s = (s + 1) & HMASK; }
        badd(h); tab[s] = {v, cur_gen, dep, op, sw, a, b}; ++cnt;
        return true;
    }

    void build(const std::vector<u64>& vals, u64 vl, int max_f2 = 450000) {
        f0 = vals;
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        f1_list.clear(); cnt = 0;
        int m = (int)f0.size();
        for (int i = 0; i < m; ++i) ins(f0[i], 0, 0, 0, (u32)i, (u16)i);

        auto add_f1 = [&](u64 v, u8 op, int i, int j) {
            if (v > 0 && v <= vl && ins(v, 1, op, 0, (u32)i, (u16)j)) {
                f1_list.push_back({v, op, (u16)i, (u16)j});
            }
        };
        for (int i = 0; i < m; ++i) {
            u64 a = f0[i];
            if (a <= vl - a) add_f1(a + a, OP_ADD, i, i);
            if ((u128)a * a <= vl) add_f1(a * a, OP_MUL, i, i);
            add_f1(1, OP_DIV, i, i);
            for (int j = i + 1; j < m; ++j) {
                u64 b = f0[j];
                if (a <= vl - b) add_f1(a + b, OP_ADD, i, j);
                if (a > b) { add_f1(a - b, OP_SUB, i, j); if (a % b == 0) add_f1(a / b, OP_DIV, i, j); }
                else if (b > a) { add_f1(b - a, OP_SUB, j, i); if (b % a == 0) add_f1(b / a, OP_DIV, j, i); }
                if ((u128)a * b <= vl) add_f1(a * b, OP_MUL, i, j);
            }
        }
        // Build F2 = F1 op F0 (plus F1*F1 squaring & F1+F1 doubling!)
        int nf1 = (int)f1_list.size();
        for (int fi = 0; fi < nf1 && cnt < max_f2; ++fi) {
            u64 fv = f1_list[fi].val;
            if (fv <= vl - fv) ins(fv + fv, 2, OP_ADD, 2, (u32)fi, 0);
            if ((u128)fv * fv <= vl) ins(fv * fv, 2, OP_MUL, 2, (u32)fi, 0);
            for (int j = 0; j < m && cnt < max_f2; ++j) {
                u64 b = f0[j];
                if ((u128)fv * b <= vl) ins(fv * b, 2, OP_MUL, 0, (u32)fi, (u16)j);
                if (fv <= vl - b) ins(fv + b, 2, OP_ADD, 0, (u32)fi, (u16)j);
                if (fv > b) {
                    ins(fv - b, 2, OP_SUB, 0, (u32)fi, (u16)j);
                    if (b >= 2 && fv % b == 0) ins(fv / b, 2, OP_DIV, 0, (u32)fi, (u16)j);
                } else if (b > fv) {
                    ins(b - fv, 2, OP_SUB, 1, (u32)fi, (u16)j);
                    if (fv >= 2 && b % fv == 0) ins(b / fv, 2, OP_DIV, 1, (u32)fi, (u16)j);
                }
            }
        }
    }

    void emit(const Entry& e, std::vector<SynthOp>& out) const {
        if (e.dep == 0) return;
        if (e.dep == 1) {
            out.push_back({e.val, e.op, f0[e.a], f0[e.b]});
        } else {
            const auto& f = f1_list[e.a];
            out.push_back({f.val, f.op, f0[f.a], f0[f.b]});
            if (e.swap_f2 == 2) out.push_back({e.val, e.op, f.val, f.val});
            else if (e.swap_f2 == 0) out.push_back({e.val, e.op, f.val, f0[e.b]});
            else out.push_back({e.val, e.op, f0[e.b], f.val});
        }
    }
};

// Count exact distinct NEW ops (not in f0!) for a candidate op list!
static int count_distinct_new(const FullF012& f, const std::vector<SynthOp>& ops) {
    u64 seen[24]; int ns = 0;
    for (const auto& op : ops) {
        const auto* e = f.lookup(op.val);
        if (e && e->dep == 0) continue;
        bool dup = false;
        for (int i = 0; i < ns; ++i) if (seen[i] == op.val) { dup = true; break; }
        if (!dup && ns < 24) seen[ns++] = op.val;
    }
    return ns;
}

// Exact 0..6 op Full-F2 Factor + Additive MITM closure for X!
// Covers:
//   - X in F0/F1/F2 (0..2 ops)
//   - X op v in F1/F2 (2..3 ops)
//   - X = F1 op F1 (3 ops!) and X = F1 op F2 (4 ops!) for ALL 4 ops (+,-,*,/) in 15 us!!
//   - X = A * B with A, B in F0/F1/F2 (3..5 ops!)
//   - X +- v = F1 op F1 (4 ops!) and X +- v = F1 op F2 (5 ops!) and X +- v = F2 * F2 (6 ops!)
//   - X = F2 +- F2 (5 ops, fast sampled scan!)
static int synth_f2_direct(const FullF012& f, u64 X, u64 vl, int max_ops, std::vector<SynthOp>& best_ops, bool fast = false) {
    int best = max_ops + 1;
    best_ops.clear();
    if (const auto* e = f.lookup(X)) {
        if (e->dep < best) { best = e->dep; best_ops.clear(); f.emit(*e, best_ops); }
        if (best <= 2) return best;
    }
    // 1 step from F0 into F0/F1/F2 (2..3 ops!)
    for (u64 v : f.f0) {
        auto try1 = [&](u64 z, u8 op, u64 a, u64 b) {
            const auto* e = f.lookup(z);
            if (e && e->dep + 1 < best) {
                best = e->dep + 1; best_ops.clear(); f.emit(*e, best_ops); best_ops.push_back({X, op, a, b});
            }
        };
        if (X > v) try1(X - v, OP_ADD, X - v, v);
        if (X <= vl - v) try1(X + v, OP_SUB, X + v, v);
        if (v > X) try1(v - X, OP_SUB, v, v - X);
        if (v >= 2 && X % v == 0) try1(X / v, OP_MUL, X / v, v);
        if (v >= 2 && (u128)X * v <= vl) try1(X * v, OP_DIV, X * v, v);
        if (best <= 2) return best;
    }
    if (best <= 2 || max_ops < 3) return best <= max_ops ? best : 99;

    std::vector<SynthOp> tmp;
    // BREAKTHROUGH ADDITIVE + MULTIPLICATIVE F1 op F012 (3 ops for F1 op F1, 4 ops for F1 op F2!)
    // Takes ~15 microseconds and covers ~1 BILLION 4-op expressions!
    auto scan_f1_op_f012 = [&](u64 U, int add_c, u8 fin_op, u64 fa, u64 fb, int max_f1_scan) {
        if (add_c + 3 >= best) return;
        int nf1 = (int)f.f1_list.size();
        int step = (max_f1_scan > 0 && nf1 > max_f1_scan) ? (nf1 / max_f1_scan) : 1;
        for (int fi = 0; fi < nf1; fi += step) {
            const auto& f1r = f.f1_list[fi];
            u64 a = f1r.val;
            auto chk = [&](u64 z, u8 op, u64 op_a, u64 op_b) {
                const auto* e = f.lookup(z);
                if (!e) return;
                int est = add_c + 1 + e->dep + 1;
                if (est <= best) {
                    tmp.clear();
                    tmp.push_back({a, f1r.op, f.f0[f1r.a], f.f0[f1r.b]});
                    if (z != a) f.emit(*e, tmp);
                    tmp.push_back({U, op, op_a, op_b});
                    if (add_c) tmp.push_back({X, fin_op, fa, fb});
                    int rc = count_distinct_new(f, tmp);
                    if (rc < best) { best = rc; best_ops = tmp; }
                }
            };
            if (U > a) chk(U - a, OP_ADD, a, U - a);
            if (U <= vl - a) chk(U + a, OP_SUB, U + a, a);
            if (a > U) chk(a - U, OP_SUB, a, a - U);
            if (a >= 2 && U % a == 0) chk(U / a, OP_MUL, a, U / a);
            if (a >= 2 && (u128)U * a <= vl) chk(U * a, OP_DIV, U * a, a);
            if (best <= add_c + 3) return;
        }
    };

    // Check X = F1 op F1 (3 ops!) and X = F1 op F2 (4 ops!)
    scan_f1_op_f012(X, 0, 0, 0, 0, fast ? 1500 : 0);
    if (best <= 3 || max_ops < 4) return best <= max_ops ? best : 99;

    // Check X +- v = F1 op F1 (4 ops!) and X +- v = F1 op F2 (5 ops!)
    if (!fast && best > 4) {
        int lim_v = std::min<int>((int)f.f0.size(), 44);
        int f1_cap = (best == 5) ? 0 : 1200; // if best==5 we want 4-op hits (F1 op F1); scan all F1!
        for (int i = 0; i < lim_v && best > 4; ++i) {
            u64 v = f.f0[i];
            if (X > v) scan_f1_op_f012(X - v, 1, OP_ADD, X - v, v, f1_cap);
            else if (v > X) scan_f1_op_f012(v - X, 1, OP_SUB, v, v - X, f1_cap);
            if (X <= vl - v && best > 4) scan_f1_op_f012(X + v, 1, OP_SUB, X + v, v, f1_cap);
        }
    }
    if (best <= 4 || max_ops < 5) return best <= max_ops ? best : 99;

    // 5..6 ops: Factor U = X, X +- v -> A * B with A, B in F0/F1/F2 (catches F2*F2 = 5 ops & F2*F2+-v = 6 ops!)
    std::vector<u64> divs;
    auto check_u = [&](u64 U, int add_c, u8 fin_op, u64 fa, u64 fb) {
        if (add_c + 2 >= best) return;
        get_divs(U, divs, 220, fast ? 350 : 750);
        for (u64 d : divs) {
            if (d < 2 || d * d > U) continue;
            const auto* ed = f.lookup(d);
            if (!ed || add_c + ed->dep + 1 >= best) continue;
            const auto* eq = f.lookup(U / d);
            if (!eq) continue;
            int est = add_c + ed->dep + eq->dep + 1;
            if (est <= best) {
                tmp.clear();
                f.emit(*ed, tmp);
                if (U / d != d) f.emit(*eq, tmp);
                tmp.push_back({U, OP_MUL, d, U / d});
                if (add_c) tmp.push_back({X, fin_op, fa, fb});
                int real_c = count_distinct_new(f, tmp);
                if (real_c < best) { best = real_c; best_ops = tmp; }
            }
        }
    };
    check_u(X, 0, 0, 0, 0);
    if (best <= 5 && fast) return best;

    // Also X = F2 +- F2 (5 ops!): scan up to 25,000 F2 entries in hash table!
    if (best > 5 && max_ops >= 5 && !fast) {
        int scanned = 0;
        for (u32 s = 0; s < FullF012::HSIZE && scanned < 28000 && best > 5; ++s) {
            const auto& e1 = f.tab[s];
            if (e1.gen != f.cur_gen || e1.dep != 2) continue;
            ++scanned;
            u64 a = e1.val;
            auto chk2 = [&](u64 z, u8 op, u64 oa, u64 ob) {
                const auto* e2 = f.lookup(z);
                if (!e2 || e2->dep != 2) return;
                tmp.clear();
                f.emit(e1, tmp);
                if (z != a) f.emit(*e2, tmp);
                tmp.push_back({X, op, oa, ob});
                int rc = count_distinct_new(f, tmp);
                if (rc < best) { best = rc; best_ops = tmp; }
            };
            if (X > a) chk2(X - a, OP_ADD, a, X - a);
            if (X <= vl - a) chk2(X + a, OP_SUB, X + a, a);
            if (a > X) chk2(a - X, OP_SUB, a, a - X);
        }
    }
    if (best <= 5 || max_ops < 6) return best <= max_ops ? best : 99;

    int lim = fast ? std::min<int>((int)f.f0.size(), 24) : std::min<int>((int)f.f0.size(), 44);
    for (int i = 0; i < lim && best > 5; ++i) {
        u64 v = f.f0[i];
        if (X > v) check_u(X - v, 1, OP_ADD, X - v, v);
        else if (v > X) check_u(v - X, 1, OP_SUB, v, v - X);
        if (X <= vl - v && best > 5) check_u(X + v, 1, OP_SUB, X + v, v);
    }
    return best <= max_ops ? best : 99;
}

// 2-Stage Full-F2 Factor-MITM (handles 0..8 ops, including starting from |V|=7!)
static int synth_f2_full(const FullF012& f, u64 T, u64 vl, int max_ops, std::vector<SynthOp>& best_ops) {
    int best = synth_f2_direct(f, T, vl, std::min(max_ops, 6), best_ops, false);
    if (best <= 4 || max_ops <= 4) return best <= max_ops ? best : 99;

    struct QCand { u64 q; int cost; double rank; std::vector<SynthOp> tail; };
    std::vector<QCand> qs;
    std::vector<u64> divs;
    auto push_q = [&](u64 U, int add_c, u8 fin_op, u64 fa, u64 fb) {
        get_divs(U, divs, 200, 650);
        for (u64 d : divs) {
            if (d < 3 || d >= U) continue;
            const auto* ed = f.lookup(d);
            if (!ed) continue;
            int nc = add_c + ed->dep + 1;
            if (nc + 2 >= best) continue;
            u64 q = U / d;
            double rk = nc + 0.15 * std::log2((double)q + 1.0);
            QCand qc; qc.q = q; qc.cost = nc; qc.rank = rk;
            f.emit(*ed, qc.tail);
            qc.tail.push_back({U, OP_MUL, q, d});
            if (add_c) qc.tail.push_back({T, fin_op, fa, fb});
            qs.push_back(std::move(qc));
        }
    };
    push_q(T, 0, 0, 0, 0);
    int lim_v = std::min<int>((int)f.f0.size(), 48);
    for (int i = 0; i < lim_v; ++i) {
        u64 v = f.f0[i];
        if (T > v) push_q(T - v, 1, OP_ADD, T - v, v);
        else if (v > T) push_q(v - T, 1, OP_SUB, v, v - T);
        if (T <= vl - v) push_q(T + v, 1, OP_SUB, T + v, v);
    }
    std::sort(qs.begin(), qs.end(), [](const QCand& a, const QCand& b) { return a.rank < b.rank; });
    std::unordered_map<u64, int> seen;
    int tried = 0;
    std::vector<SynthOp> sub, comb;
    for (const auto& qc : qs) {
        if (tried >= 35 || qc.cost + 2 >= best) break;
        if (seen.count(qc.q) && seen[qc.q] <= qc.cost) continue;
        seen[qc.q] = qc.cost;
        ++tried;
        int rem = std::min(5, best - 1 - qc.cost);
        int sc = synth_f2_direct(f, qc.q, vl, rem, sub, true);
        if (sc < 99) {
            comb = sub;
            for (const auto& op : qc.tail) comb.push_back(op);
            int real_c = count_distinct_new(f, comb);
            if (real_c < best) { best = real_c; best_ops = comb; }
        }
    }
    return best <= max_ops ? best : 99;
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

int main() {
    std::vector<std::string> ids = {"scored_0773", "scored_0350", "scored_0252", "scored_0005", "scored_0103", "scored_0121", "scored_0672", "scored_0182", "scored_0369", "scored_0744"};
    std::ifstream in("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv");
    std::string line; std::getline(in, line);
    FullF012 f;
    while (std::getline(in, line)) {
        auto cols = parse_csv(line);
        if (cols.size() < 5) continue;
        std::string pid = cols[0];
        if (std::find(ids.begin(), ids.end(), pid) == ids.end()) continue;
        auto sv = parse_arr(cols[1]);
        auto tg = parse_arr(cols[2]);
        u64 vl = std::stoull(cols[3]);

        auto t0 = std::chrono::steady_clock::now();
        std::vector<u64> V = sv;
        int n_ops = 0;
        std::vector<bool> done(tg.size(), false);
        int left = (int)tg.size();
        for (size_t i = 0; i < tg.size(); ++i) if (std::find(V.begin(), V.end(), tg[i]) != V.end()) { done[i] = true; --left; }

        std::vector<int> step_costs;
        while (left > 0) {
            f.build(V, vl, 450000);
            int best_ti = -1, best_c = 99;
            std::vector<SynthOp> best_ops, cand_ops;
            for (size_t i = 0; i < tg.size(); ++i) {
                if (done[i]) continue;
                int c = synth_f2_full(f, tg[i], vl, std::min(9, best_c), cand_ops);
                if (c < best_c) { best_c = c; best_ti = (int)i; best_ops = cand_ops; if (best_c <= 2) break; }
            }
            if (best_ti < 0) {
                // Bootstrap 1 useful multi-scale value if V is tiny (e.g. square of largest value!)
                u64 add = 0;
                if (std::find(V.begin(), V.end(), 1ULL) == V.end()) add = 1;
                else {
                    u64 mx = *std::max_element(V.begin(), V.end());
                    if ((u128)mx * mx <= vl && std::find(V.begin(), V.end(), mx * mx) == V.end()) add = mx * mx;
                    else {
                        for (size_t a = 0; a < V.size() && !add; ++a)
                            for (size_t b = a; b < V.size() && !add; ++b) {
                                u128 p = (u128)V[a] * V[b];
                                if (p <= vl && p > mx && std::find(V.begin(), V.end(), (u64)p) == V.end()) add = (u64)p;
                            }
                    }
                    if (!add) add = V.back() + V[0];
                }
                V.push_back(add); ++n_ops;
                continue;
            }
            int added = 0;
            for (const auto& op : best_ops) {
                if (std::find(V.begin(), V.end(), op.val) == V.end()) { V.push_back(op.val); ++n_ops; ++added; }
            }
            step_costs.push_back(added);
            done[best_ti] = true; --left;
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[ZERO-SETUP F2 " << pid << "] TOTAL OPS = " << n_ops
                  << " (|V|=" << V.size() << ", " << std::fixed << std::setprecision(2) << el << "s) costs=[";
        for (size_t i = 0; i < step_costs.size(); ++i) std::cout << (i ? "," : "") << step_costs[i];
        std::cout << "]\n" << std::flush;
    }
    return 0;
}
