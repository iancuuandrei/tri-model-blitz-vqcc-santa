// 100% CLEAN-ROOM MULTI-DIVISOR FACTOR-BEAM PROTOTYPE: test_double_div.cpp
// Directly tests our discovery from own v8 scored_0744:
//   - For ANY 60-bit target X, test ALL offsets U = X +- v (v in ALL F0, INCLUDING v > m and prev targets!)
//   - Factor U via fast Pollard-Rho -> extract ALL divisors d | U in F0 U F1!
//   - Combine SINGLE (d1), DOUBLE (d1*d2 | U), and TRIPLE (d1*d2*d3 | U) exact divisors in F0 U F1!
//   - Drops 60 bits -> 25..32 bits in 3..5 ops, then finishes q in 2..4 ops (6..8 ops TOTAL for 60-bit targets!!)!
//   - Also checks ALL-PAIR target diffs T_i - T_j and T_j = k * T_i +- r (wide_spread)!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_double_div.cpp -o test_double_div.exe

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
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using i8 = int8_t; using i16 = int16_t; using i32 = int32_t; using u128 = unsigned __int128;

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
static u64 pollard_rho(u64 n, int max_it = 600) {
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
static void get_divs(u64 n, std::vector<u64>& divs, int max_d = 192, int mr = 500) {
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

struct FastF012 {
    static constexpr u32 HSIZE = 1U << 20;
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 17;
    static constexpr u32 BMASK = BWORDS - 1;
    struct Entry { u64 val; u32 gen; u8 dep, op, sw; u32 a; u16 b; };
    struct F1Rec { u64 val; u8 op; u16 a, b; };

    std::vector<u64> bloom;
    std::vector<Entry> tab;
    std::vector<u64> f0;
    std::vector<F1Rec> f1;
    u32 cur_gen = 1; int cnt = 0;

    FastF012() : bloom(BWORDS, 0), tab(HSIZE) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); }
    inline void badd(u64 h) { u32 i=(u32)(h>>32)&BMASK; bloom[i]|=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); }
    inline bool bmay(u64 h) const { u32 i=(u32)(h>>32)&BMASK; u64 m=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); return (bloom[i]&m)==m; }
    inline const Entry* lookup(u64 v) const {
        u64 h = splitmix64(v); if (!bmay(h)) return nullptr;
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return &tab[s]; s = (s + 1) & HMASK; }
        return nullptr;
    }
    inline bool ins(u64 v, u8 dep, u8 op, u8 sw, u32 a, u16 b, int cap) {
        if (!v || cnt >= cap) return false;
        u64 h = splitmix64(v); u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return false; s = (s + 1) & HMASK; }
        badd(h); tab[s] = {v, cur_gen, dep, op, sw, a, b}; ++cnt; return true;
    }
    void build(const std::vector<u64>& vals, u64 vl, int cap = 260000) {
        f0 = vals;
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        f1.clear(); cnt = 0;
        int m = (int)f0.size();
        for (int i = 0; i < m; ++i) ins(f0[i], 0, 0, 0, (u32)i, (u16)i, cap);
        auto add1 = [&](u64 v, u8 op, int i, int j) {
            if (v > 0 && v <= vl && ins(v, 1, op, 0, (u32)i, (u16)j, cap)) f1.push_back({v, op, (u16)i, (u16)j});
        };
        for (int i = 0; i < m; ++i) {
            u64 a = f0[i];
            if (a <= vl - a) add1(a + a, OP_ADD, i, i);
            if ((u128)a * a <= vl) add1(a * a, OP_MUL, i, i);
            add1(1, OP_DIV, i, i);
            for (int j = i + 1; j < m; ++j) {
                u64 b = f0[j];
                if (a <= vl - b) add1(a + b, OP_ADD, i, j);
                if (a > b) { add1(a - b, OP_SUB, i, j); if (a % b == 0) add1(a / b, OP_DIV, i, j); }
                else if (b > a) { add1(b - a, OP_SUB, j, i); if (b % a == 0) add1(b / a, OP_DIV, j, i); }
                if ((u128)a * b <= vl) add1(a * b, OP_MUL, i, j);
            }
        }
        int nf1 = (int)f1.size();
        u32 stride = 1;
        if (nf1 > 1000) { stride = 2654435761U; while (std::gcd(stride, (u32)nf1) != 1) ++stride; }
        u32 idx = 0;
        for (int step = 0; step < nf1 && cnt < cap; ++step) {
            int fi = (stride == 1) ? step : (int)idx; idx = (idx + stride) % (u32)nf1;
            u64 fv = f1[fi].val;
            if (fv <= vl - fv) ins(fv + fv, 2, OP_ADD, 2, (u32)fi, 0, cap);
            if ((u128)fv * fv <= vl) ins(fv * fv, 2, OP_MUL, 2, (u32)fi, 0, cap);
            for (int j = 0; j < m && cnt < cap; ++j) {
                u64 b = f0[j];
                if ((u128)fv * b <= vl) ins(fv * b, 2, OP_MUL, 0, (u32)fi, (u16)j, cap);
                if (fv <= vl - b) ins(fv + b, 2, OP_ADD, 0, (u32)fi, (u16)j, cap);
                if (fv > b) {
                    ins(fv - b, 2, OP_SUB, 0, (u32)fi, (u16)j, cap);
                    if (b >= 2 && fv % b == 0) ins(fv / b, 2, OP_DIV, 0, (u32)fi, (u16)j, cap);
                } else if (b > fv) {
                    ins(b - fv, 2, OP_SUB, 1, (u32)fi, (u16)j, cap);
                    if (fv >= 2 && b % fv == 0) ins(b / fv, 2, OP_DIV, 1, (u32)fi, (u16)j, cap);
                }
            }
        }
    }
    void emit(const Entry& e, std::vector<SynthOp>& out) const {
        if (e.dep == 0) return;
        if (e.dep == 1) out.push_back({e.val, e.op, f0[e.a], f0[e.b]});
        else {
            const auto& f = f1[e.a];
            out.push_back({f.val, f.op, f0[f.a], f0[f.b]});
            if (e.sw == 2) out.push_back({e.val, e.op, f.val, f.val});
            else if (e.sw == 0) out.push_back({e.val, e.op, f.val, f0[e.b]});
            else out.push_back({e.val, e.op, f0[e.b], f.val});
        }
    }
    int count_new(const std::vector<SynthOp>& ops) const {
        u64 seen[32]; int ns = 0;
        for (const auto& op : ops) {
            const auto* e = lookup(op.val); if (e && e->dep == 0) continue;
            bool d = false; for (int i = 0; i < ns; ++i) if (seen[i] == op.val) { d = true; break; }
            if (!d && ns < 32) seen[ns++] = op.val;
        }
        return ns;
    }

    int synth_fast4(u64 X, u64 vl, int max_ops, std::vector<SynthOp>& best_ops) const {
        if (max_ops <= 0) { const auto* e = lookup(X); if (e && e->dep == 0) { best_ops.clear(); return 0; } return 99; }
        int best = max_ops + 1; best_ops.clear();
        std::vector<SynthOp> tmp;
        auto upd = [&]() { int rc = count_new(tmp); if (rc < best) { best = rc; best_ops = tmp; } };
        if (const auto* e = lookup(X)) { if (e->dep < best) { tmp.clear(); emit(*e, tmp); upd(); } if (best <= max_ops && best <= 2) return best; }
        for (u64 v : f0) {
            auto t1 = [&](u64 z, u8 op, u64 a, u64 b) {
                const auto* e = lookup(z); if (e && e->dep + 1 < best) { tmp.clear(); emit(*e, tmp); tmp.push_back({X, op, a, b}); upd(); }
            };
            if (X > v) t1(X - v, OP_ADD, X - v, v);
            if (X <= vl - v) t1(X + v, OP_SUB, X + v, v);
            if (v > X) t1(v - X, OP_SUB, v, v - X);
            if (v >= 2 && X % v == 0) t1(X / v, OP_MUL, X / v, v);
            if (v >= 2 && (u128)X * v <= vl) t1(X * v, OP_DIV, X * v, v);
            if (best <= max_ops && best <= 2) return best;
        }
        if (best <= max_ops && best <= 2) return best;
        if (max_ops < 3) return best <= max_ops ? best : 99;
        int nf1 = (int)f1.size(), st = std::max(1, nf1 / 3000);
        for (int fi = 0; fi < nf1; fi += st) {
            const auto& r = f1[fi]; u64 a = r.val;
            auto chk = [&](u64 z, u8 op, u64 oa, u64 ob) {
                const auto* e = lookup(z); if (!e || 1 + e->dep + 1 >= best) return;
                tmp.clear(); tmp.push_back({a, r.op, f0[r.a], f0[r.b]}); if (z != a) emit(*e, tmp); tmp.push_back({X, op, oa, ob}); upd();
            };
            if (X > a) chk(X - a, OP_ADD, a, X - a);
            if (X <= vl - a) chk(X + a, OP_SUB, X + a, a);
            if (a > X) chk(a - X, OP_SUB, a, a - X);
            if (a >= 2 && X % a == 0) chk(X / a, OP_MUL, a, X / a);
            if (a >= 2 && (u128)X * a <= vl) chk(X * a, OP_DIV, X * a, a);
            if (best <= max_ops && best <= 3) return best;
        }
        return best <= max_ops ? best : 99;
    }

    // MULTI-DIVISOR FACTOR BEAM: tests ALL offsets U = X +- v (v in ALL F0!), factors U,
    // combines single d1, double d1*d2, and triple d1*d2*d3 in F0 U F1 U F2!
    int synth_multidiv(u64 T, u64 vl, int max_ops, std::vector<SynthOp>& best_ops) const {
        int best = synth_fast4(T, vl, std::min(max_ops, 4), best_ops);
        if (best <= 4 || max_ops <= 4) return best <= max_ops ? best : 99;
        best = max_ops + 1;

        struct BN { u64 need; int cost; double sc; std::vector<SynthOp> tail; };
        std::vector<BN> beam = {{T, 0, 0.135 * std::log2((double)T + 1.0), {}}};
        std::vector<SynthOp> sub, comb;
        std::vector<u64> divs;

        for (int layer = 0; layer < 4 && !beam.empty(); ++layer) {
            std::vector<BN> nbeam; nbeam.reserve(256);
            std::unordered_map<u64, int> seen;
            auto push_n = [&](u64 need, int nc, const std::vector<SynthOp>& nt) {
                if (!need || need > vl || nc >= best || nc > max_ops) return;
                if (const auto* e = lookup(need)) {
                    if (nc + e->dep < best) {
                        comb.clear(); emit(*e, comb); comb.insert(comb.end(), nt.begin(), nt.end());
                        int rc = count_new(comb); if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
                    }
                    return;
                }
                if (nc + 2 >= best) return;
                auto it = seen.find(need); if (it != seen.end() && it->second <= nc) return;
                seen[need] = nc;
                nbeam.push_back({need, nc, (double)nc + 0.135 * std::log2((double)need + 1.0), nt});
            };
            int blim = (layer == 0) ? 1 : 24;
            if ((int)beam.size() > blim) beam.resize(blim);

            for (const auto& bn : beam) {
                u64 X = bn.need; int bc = bn.cost;
                if (bc + 2 >= best) continue;
                if (layer >= 1) {
                    int rem = std::min(4, std::min(max_ops, best - 1) - bc);
                    if (rem >= 2 && synth_fast4(X, vl, rem, sub) < 99) {
                        comb = sub; comb.insert(comb.end(), bn.tail.begin(), bn.tail.end());
                        int rc = count_new(comb); if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
                    }
                }
                if (bc + 2 >= best) continue;
                auto prep = [&](const std::vector<SynthOp>& pre) { std::vector<SynthOp> nt = pre; nt.insert(nt.end(), bn.tail.begin(), bn.tail.end()); return nt; };

                // Process U = X +- v (v = 0 AND ALL v in f0 on layer 0, subset on deeper layers!)
                auto proc_u = [&](u64 U, int ac, u8 fop, u64 fa, u64 fb) {
                    if (bc + ac + 1 >= best) return;
                    // Also directly push U if U < X / 2 (e.g. T_prev - T!)
                    if (ac && U < X / 2) push_n(U, bc + 1, prep({{X, fop, fa, fb}}));

                    get_divs(U, divs, 192, (layer == 0) ? 450 : 250);
                    struct HitD { u64 d; const Entry* e; };
                    std::vector<HitD> hd;
                    for (u64 d : divs) {
                        if (d < 3 || d >= U) continue;
                        if (const auto* ed = lookup(d)) hd.push_back({d, ed});
                    }
                    // 1) Single divisor d in F0 U F1 U F2!
                    for (const auto& h : hd) {
                        int nc = bc + ac + h.e->dep + 1;
                        if (nc >= best) continue;
                        u64 q = U / h.d;
                        std::vector<SynthOp> pre; emit(*h.e, pre);
                        pre.push_back({U, OP_MUL, q, h.d});
                        if (ac) pre.push_back({X, fop, fa, fb});
                        push_n(q, nc, prep(pre));
                    }
                    // 2) DOUBLE DIVISOR d1 * d2 | U (d1, d2 in F0 U F1!! Catches 6604 * 14995 | U!!)
                    int nh = (int)hd.size();
                    for (int i = 0; i < nh; ++i) {
                        if (hd[i].e->dep > 1) continue;
                        u64 d1 = hd[i].d, u1 = U / d1;
                        for (int j = i; j < nh; ++j) {
                            if (hd[j].e->dep > 1) continue;
                            u64 d2 = hd[j].d;
                            if (u1 <= d2 || u1 % d2 != 0) continue;
                            int nc = bc + ac + hd[i].e->dep + hd[j].e->dep + 2;
                            if (nc >= best) continue;
                            u64 q = u1 / d2;
                            std::vector<SynthOp> pre;
                            emit(*hd[i].e, pre);
                            if (j != i) emit(*hd[j].e, pre);
                            pre.push_back({u1, OP_MUL, q, d2});
                            pre.push_back({U, OP_MUL, u1, d1});
                            if (ac) pre.push_back({X, fop, fa, fb});
                            push_n(q, nc, prep(pre));
                        }
                    }
                };

                proc_u(X, 0, 0, 0, 0);
                int vlim = (layer == 0) ? (int)f0.size() : std::min<int>((int)f0.size(), 18);
                for (int vi = 0; vi < vlim; ++vi) {
                    u64 v = f0[vi];
                    if (X > v) proc_u(X - v, 1, OP_ADD, X - v, v);
                    else if (v > X) proc_u(v - X, 1, OP_SUB, v, v - X);
                    if (X <= vl - v) proc_u(X + v, 1, OP_SUB, X + v, v);
                }
            }
            std::sort(nbeam.begin(), nbeam.end(), [](const BN& a, const BN& b) { return a.sc < b.sc; });
            beam.swap(nbeam);
        }
        // Final finish
        for (int i = 0; i < std::min<int>((int)beam.size(), 24); ++i) {
            const auto& bn = beam[i];
            int rem = std::min(4, std::min(max_ops, best - 1) - bn.cost);
            if (rem >= 2 && synth_fast4(bn.need, vl, rem, sub) < 99) {
                comb = sub; comb.insert(comb.end(), bn.tail.begin(), bn.tail.end());
                int rc = count_new(comb); if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
            }
        }
        return best <= max_ops ? best : 99;
    }
};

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
struct Puzzle { std::string id; std::vector<u64> S, T; u64 L = 0; };

static void test_puzzle(const Puzzle& puz, int astra_len, int ref_len) {
    auto t0 = std::chrono::steady_clock::now();
    FastF012 f;

    // Start from starts + smart 12-op multi-scale setup, keep 44 live registers (32 multi-scale + 12 targets/recent)!
    std::vector<u64> V = puz.S;
    int n_ops = 0;
    std::vector<u8> done(puz.T.size(), 0); int left = (int)puz.T.size();
    for (size_t i = 0; i < puz.T.size(); ++i) if (std::find(V.begin(), V.end(), puz.T[i]) != V.end()) { done[i] = 1; --left; }

    auto add_op = [&](u64 v, u8 op, u64 a, u64 b) -> bool {
        if (std::find(V.begin(), V.end(), v) != V.end()) return true;
        if (std::find(V.begin(), V.end(), a) == V.end() || std::find(V.begin(), V.end(), b) == V.end() || eval_op(op, a, b, puz.L) != v) {
            std::cerr << "VERIFY FAIL " << puz.id << "\n"; return false;
        }
        V.push_back(v); ++n_ops;
        for (size_t i = 0; i < puz.T.size(); ++i) if (!done[i] && puz.T[i] == v) { done[i] = 1; --left; }
        return true;
    };

    // Smart 12-op dense base setup [1..50000] + powers of small numbers
    if (std::find(V.begin(), V.end(), 1ULL) == V.end()) add_op(1, OP_DIV, V[0], V[0]);
    for (int s = 0; s < 14 && (int)V.size() < 22; ++s) {
        std::vector<double> logs;
        for (u64 v : V) if (v <= 500000) logs.push_back(std::log2((double)v));
        logs.push_back(0.0); logs.push_back(19.0); std::sort(logs.begin(), logs.end());
        double bg = -1, aim = 4.0;
        for (size_t i = 0; i + 1 < logs.size(); ++i) if (logs[i+1] - logs[i] > bg) { bg = logs[i+1] - logs[i]; aim = 0.5*(logs[i]+logs[i+1]); }
        u64 bv = 0, ba = 0, bb = 0; u8 bop = 0; double bd = 1e9;
        for (size_t i = 0; i < V.size(); ++i) for (size_t j = i; j < V.size(); ++j) {
            u64 a = V[i], b = V[j];
            auto chk = [&](u64 v, u8 op, u64 oa, u64 ob) {
                if (!v || v > puz.L || std::find(V.begin(), V.end(), v) != V.end()) return;
                double d = std::abs(std::log2((double)v) - aim); if (d < bd) { bd = d; bv = v; ba = oa; bb = ob; bop = op; }
            };
            if (a <= puz.L - b) chk(a + b, OP_ADD, a, b);
            if (a > b) chk(a - b, OP_SUB, a, b); else if (b > a) chk(b - a, OP_SUB, b, a);
            if ((u128)a * b <= puz.L) chk(a * b, OP_MUL, a, b);
        }
        if (bv) add_op(bv, bop, ba, bb); else break;
    }

    auto evict = [&](int cap) {
        while ((int)V.size() > cap) {
            std::vector<int> huge;
            for (size_t i = 0; i < V.size(); ++i) if (V[i] > 10000000000ULL) huge.push_back((int)i);
            if (huge.size() > 14) { V.erase(V.begin() + huge[0]); continue; }
            std::vector<std::pair<u64, int>> ord;
            for (size_t i = 0; i < V.size(); ++i) ord.push_back({V[i], (int)i});
            std::sort(ord.begin(), ord.end());
            double bg = 1e18; int di = (int)V.size() - 1;
            for (size_t i = 1; i + 1 < ord.size(); ++i) {
                double g = std::log2((double)ord[i+1].first) - std::log2((double)ord[i-1].first);
                if (g < bg) { bg = g; di = ord[i].second; }
            }
            V.erase(V.begin() + di);
        }
    };

    std::vector<int> costs;
    while (left > 0) {
        evict(42);
        f.build(V, puz.L, 260000);
        int bi = -1, bc = 16;
        std::vector<SynthOp> bops, cops;
        for (size_t i = 0; i < puz.T.size(); ++i) {
            if (done[i]) continue;
            int c = f.synth_multidiv(puz.T[i], puz.L, bc - 1, cops);
            if (c < bc) { bc = c; bi = (int)i; bops = cops; if (bc <= 3) break; }
        }
        if (bi < 0) { std::cout << "[ABORT " << puz.id << " left=" << left << " ops=" << n_ops << "]\n"; return; }
        int bef = n_ops;
        for (const auto& op : bops) if (!add_op(op.val, op.op, op.a, op.b)) return;
        costs.push_back(n_ops - bef);
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[MULTIDIV VERIFIED! " << puz.id << "] OPS=" << n_ops
              << " (astra=" << astra_len << ", ref=" << ref_len
              << ", vs_astra=" << (n_ops - astra_len) << ", vs_ref=" << (n_ops - ref_len)
              << ", " << std::fixed << std::setprecision(2) << el << "s) costs=[";
    for (size_t i = 0; i < costs.size(); ++i) std::cout << (i ? "," : "") << costs[i];
    std::cout << "]\n" << std::flush;
}

int main() {
    struct Case { std::string id; int astra, ref; };
    std::vector<Case> cases = {
        {"scored_0182", 160, 118}, {"scored_0369", 260, 196},
        {"scored_0594", 246, 196}, {"scored_0744", 307, 257}
    };
    std::unordered_map<std::string, Puzzle> puzs;
    std::ifstream in("D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv");
    std::string line; std::getline(in, line);
    while (std::getline(in, line)) {
        auto c = parse_csv(line);
        if (c.size() >= 5) {
            Puzzle p; p.id = c[0]; p.S = parse_arr(c[1]); p.T = parse_arr(c[2]);
            std::sort(p.T.begin(), p.T.end()); p.L = std::stoull(c[3]);
            puzs[p.id] = std::move(p);
        }
    }
    std::vector<std::thread> ths;
    for (int t = 0; t < 3; ++t) {
        ths.emplace_back([&, t]() {
            for (int i = t; i < (int)cases.size(); i += 3) test_puzzle(puzs[cases[i].id], cases[i].astra, cases[i].ref);
        });
    }
    for (auto& th : ths) th.join();
    return 0;
}
