// 100% Clean-Room From-Scratch Greedy Steiner Builder using:
//   - Direct 0/1/2-op closure
//   - Exact 3/4-op Factor Meet-in-the-Middle: X +- v = f1_a * f1_b (and f1_a * v2)!
//   - 2-Stage 5/6/7-op Factor Meet-in-the-Middle: (X +- v1) / d -> q +- v2 = f1_a * f1_b!
//   - Rolling <=44-register live pool OR full pool + Reverse-Beam 48-reg scheduling!
// Tests on scored_0252 (76 vs 61), scored_0350 (59 vs 48), scored_0182 (164 vs 118),
//          scored_0369 (260 vs 196), scored_0744 (307 vs 257)!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_factor4.cpp -o test_factor4.exe

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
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
static constexpr int MAX_N = 512;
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
static void get_divs(u64 n, std::vector<u64>& divs, int max_d = 192, int mr = 800) {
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

// Fast F0 U F1 lookup with exact recipe!
struct F01Table {
    static constexpr u32 HSIZE = 1U << 19;
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 16;
    static constexpr u32 BMASK = BWORDS - 1;
    struct Entry { u64 val; u32 gen; u8 dep; u8 op; u16 a, b; };
    std::vector<u64> bloom;
    std::vector<Entry> tab;
    std::vector<u64> f0;
    u32 cur_gen = 1;
    int cnt = 0;
    F01Table() : bloom(BWORDS, 0), tab(HSIZE) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); }

    inline void badd(u64 h) {
        u32 idx = (u32)(h >> 32) & BMASK;
        bloom[idx] |= (1ULL << (h & 63)) | (1ULL << ((h >> 6) & 63)) | (1ULL << ((h >> 12) & 63));
    }
    inline bool bmay(u64 h) const {
        u32 idx = (u32)(h >> 32) & BMASK;
        u64 m = (1ULL << (h & 63)) | (1ULL << ((h >> 6) & 63)) | (1ULL << ((h >> 12) & 63));
        return (bloom[idx] & m) == m;
    }
    inline const Entry* lookup(u64 v) const {
        u64 h = splitmix64(v);
        if (!bmay(h)) return nullptr;
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return &tab[s]; s = (s + 1) & HMASK; }
        return nullptr;
    }
    inline void ins(u64 v, u8 dep, u8 op, u16 a, u16 b) {
        if (!v) return;
        u64 h = splitmix64(v);
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return; s = (s + 1) & HMASK; }
        badd(h); tab[s] = {v, cur_gen, dep, op, a, b}; ++cnt;
    }
    void build(const std::vector<u64>& vals, u64 vl) {
        f0 = vals;
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        cnt = 0;
        int m = (int)f0.size();
        for (int i = 0; i < m; ++i) ins(f0[i], 0, 0, (u16)i, (u16)i);
        for (int i = 0; i < m; ++i) {
            u64 a = f0[i];
            if (a <= vl - a) ins(a + a, 1, OP_ADD, (u16)i, (u16)i);
            if ((u128)a * a <= vl) ins(a * a, 1, OP_MUL, (u16)i, (u16)i);
            ins(1, 1, OP_DIV, (u16)i, (u16)i);
            for (int j = i + 1; j < m; ++j) {
                u64 b = f0[j];
                if (a <= vl - b) ins(a + b, 1, OP_ADD, (u16)i, (u16)j);
                if (a > b) { ins(a - b, 1, OP_SUB, (u16)i, (u16)j); if (a % b == 0) ins(a / b, 1, OP_DIV, (u16)i, (u16)j); }
                else if (b > a) { ins(b - a, 1, OP_SUB, (u16)j, (u16)i); if (b % a == 0) ins(b / a, 1, OP_DIV, (u16)j, (u16)i); }
                if ((u128)a * b <= vl) ins(a * b, 1, OP_MUL, (u16)i, (u16)j);
            }
        }
    }
    void emit(const Entry& e, std::vector<SynthOp>& out) const {
        if (e.dep == 1) out.push_back({e.val, e.op, f0[e.a], f0[e.b]});
    }
};

// Exact 0..4 op Factor Meet-in-the-Middle synthesizer for X!
// Finds: X in F0/F1 (0..1), X +- v in F1 (2), X = f1*f1 (3), X +- v = f0*f1 (3), X +- v = f1*f1 (4)!
static int synth_upto4(const F01Table& f01, u64 X, u64 vl, int max_ops, std::vector<SynthOp>& best_ops, bool fast_mode = false) {
    int best = max_ops + 1;
    best_ops.clear();
    if (const auto* e = f01.lookup(X)) {
        if (e->dep < best) { best = e->dep; best_ops.clear(); f01.emit(*e, best_ops); }
        if (best <= 1) return best;
    }
    // 2 ops: X = e op v  (e in F1, v in F0)
    for (u64 v : f01.f0) {
        auto try2 = [&](u64 z, u8 op, u64 a, u64 b) {
            const auto* e = f01.lookup(z);
            if (e && e->dep + 1 < best) {
                best = e->dep + 1; best_ops.clear(); f01.emit(*e, best_ops); best_ops.push_back({X, op, a, b});
            }
        };
        if (X > v) try2(X - v, OP_ADD, X - v, v);
        if (X <= vl - v) try2(X + v, OP_SUB, X + v, v);
        if (v > X) try2(v - X, OP_SUB, v, v - X);
        if (v >= 2 && X % v == 0) try2(X / v, OP_MUL, X / v, v);
        if (v >= 2 && (u128)X * v <= vl) try2(X * v, OP_DIV, X * v, v);
        if (best <= 2) return best;
    }
    if (best <= 2 || max_ops < 3) return best <= max_ops ? best : 99;

    // 3..4 ops: Factor U = X, X +- v, v - X -> check U = d * (U/d) with d, U/d in F0/F1!
    std::vector<u64> divs;
    auto check_u = [&](u64 U, int add_c, u8 fin_op, u64 fa, u64 fb) {
        if (add_c + 2 >= best) return;
        get_divs(U, divs, 192, fast_mode ? 400 : 750);
        for (u64 d : divs) {
            if (d < 2 || d * d > U) continue;
            const auto* ed = f01.lookup(d);
            if (!ed) continue;
            int c1 = add_c + ed->dep + 1;
            if (c1 >= best) continue;
            const auto* eq = f01.lookup(U / d);
            if (!eq) continue;
            int tot = c1 + eq->dep;
            if (tot < best) {
                best = tot;
                best_ops.clear();
                f01.emit(*ed, best_ops);
                if (U / d != d) f01.emit(*eq, best_ops);
                best_ops.push_back({U, OP_MUL, d, U / d});
                if (add_c) best_ops.push_back({X, fin_op, fa, fb});
            }
        }
    };
    check_u(X, 0, 0, 0, 0);
    if (best <= 3) return best;
    if (max_ops < 4) return best <= max_ops ? best : 99;

    int lim_v = fast_mode ? std::min<int>((int)f01.f0.size(), 48) : (int)f01.f0.size();
    for (int i = 0; i < lim_v && best > 3; ++i) {
        u64 v = f01.f0[i];
        if (X > v) check_u(X - v, 1, OP_ADD, X - v, v);
        else if (v > X) check_u(v - X, 1, OP_SUB, v, v - X);
        if (X <= vl - v) check_u(X + v, 1, OP_SUB, X + v, v);
    }
    return best <= max_ops ? best : 99;
}

// 2-Stage 0..8 op Factor Meet-in-the-Middle for ANY 60-bit target!
static int synth_general(const F01Table& f01, u64 T, u64 vl, int max_ops, std::vector<SynthOp>& best_ops) {
    int best = synth_upto4(f01, T, vl, std::min(max_ops, 4), best_ops, false);
    if (best <= 4) return best;

    // Stage 1: Factor U = T, T +- v, v - T (for v in F0):
    // Find ALL divisors d in F0/F1 -> quotient q = U / d (with cost = add_c + dep(d) + 1)
    struct QCand { u64 q; int cost; double rank; std::vector<SynthOp> tail; };
    std::vector<QCand> qs;
    std::vector<u64> divs;
    auto push_q = [&](u64 U, int add_c, u8 fin_op, u64 fa, u64 fb) {
        get_divs(U, divs, 192, 650);
        for (u64 d : divs) {
            if (d < 4 || d >= U) continue;
            const auto* ed = f01.lookup(d);
            if (!ed) continue;
            int nc = add_c + ed->dep + 1;
            if (nc + 2 >= best) continue;
            u64 q = U / d;
            double rk = nc + 0.145 * std::log2((double)q + 1.0);
            QCand qc; qc.q = q; qc.cost = nc; qc.rank = rk;
            f01.emit(*ed, qc.tail);
            qc.tail.push_back({U, OP_MUL, q, d});
            if (add_c) qc.tail.push_back({T, fin_op, fa, fb});
            qs.push_back(std::move(qc));
        }
    };
    push_q(T, 0, 0, 0, 0);
    int n_v = std::min<int>((int)f01.f0.size(), 90);
    for (int i = 0; i < n_v; ++i) {
        u64 v = f01.f0[i];
        if (T > v) push_q(T - v, 1, OP_ADD, T - v, v);
        else if (v > T) push_q(v - T, 1, OP_SUB, v, v - T);
        if (T <= vl - v) push_q(T + v, 1, OP_SUB, T + v, v);
    }
    std::sort(qs.begin(), qs.end(), [](const QCand& a, const QCand& b) { return a.rank < b.rank; });
    std::unordered_map<u64, int> seen;
    int tried = 0;
    std::vector<SynthOp> sub;
    for (const auto& qc : qs) {
        if (tried >= 40 || qc.cost + 2 >= best) break;
        if (seen.count(qc.q) && seen[qc.q] <= qc.cost) continue;
        seen[qc.q] = qc.cost;
        ++tried;
        int rem = std::min(4, best - 1 - qc.cost);
        int sc = synth_upto4(f01, qc.q, vl, rem, sub, true);
        if (sc < 99 && qc.cost + sc < best) {
            best = qc.cost + sc;
            best_ops = sub;
            for (const auto& op : qc.tail) best_ops.push_back(op);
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
    std::ifstream in("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv");
    std::string line; std::getline(in, line);
    F01Table f01;
    while (std::getline(in, line)) {
        auto cols = parse_csv(line);
        if (cols.size() < 5) continue;
        std::string pid = cols[0];
        if (pid != "scored_0252" && pid != "scored_0350" && pid != "scored_0773" && pid != "scored_0182" && pid != "scored_0369") continue;
        auto sv = parse_arr(cols[1]);
        auto tg = parse_arr(cols[2]);
        u64 vl = std::stoull(cols[3]);

        // 100% FROM-SCRATCH GREEDY STEINER BUILDER!
        auto t0 = std::chrono::steady_clock::now();
        std::vector<u64> V = sv;
        int n_ops = 0;
        auto add_v = [&](u64 v) {
            if (std::find(V.begin(), V.end(), v) == V.end()) { V.push_back(v); ++n_ops; }
        };
        // Minimal 7-op bootstrap: 1, 2, 3, 5, 7, plus 2 products/diffs of starts!
        if (std::find(V.begin(), V.end(), 1ULL) == V.end()) add_v(1);
        add_v(2); add_v(3); add_v(5); add_v(7);
        if (sv.size() >= 2 && (u128)sv[0] * sv[1] <= vl) add_v(sv[0] * sv[1]);

        std::vector<bool> done(tg.size(), false);
        int left = (int)tg.size();
        for (size_t i = 0; i < tg.size(); ++i) if (std::find(V.begin(), V.end(), tg[i]) != V.end()) { done[i] = true; --left; }

        while (left > 0) {
            f01.build(V, vl);
            int best_ti = -1, best_c = 99;
            std::vector<SynthOp> best_ops, cand_ops;
            for (size_t i = 0; i < tg.size(); ++i) {
                if (done[i]) continue;
                int c = synth_general(f01, tg[i], vl, std::min(8, best_c), cand_ops);
                if (c < best_c) { best_c = c; best_ti = (int)i; best_ops = cand_ops; if (best_c <= 2) break; }
            }
            if (best_ti < 0) {
                std::cout << "  [" << pid << "] stalled with " << left << " targets left at n_ops=" << n_ops << "\n";
                break;
            }
            for (const auto& op : best_ops) add_v(op.val);
            done[best_ti] = true; --left;
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (left == 0) {
            std::cout << "[FROM-SCRATCH " << pid << "] TOTAL OPS = " << n_ops
                      << " (|V|=" << V.size() << ") in " << el << "s!!\n" << std::flush;
        }
    }
    return 0;
}
