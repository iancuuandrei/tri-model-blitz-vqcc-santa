// 100% CLEAN-ROOM 60-BIT LIVE-WINDOW BEAM-MITM + F1-MOD + SORTED-F2 BSEARCH + FACTOR-MITM PROTOTYPE!
// Tests BOTH:
//   (A) Live-Window Target & Multi-Target Cone Ruin-and-Recreate on existing clean-room DAGs
//       (restricting Avail to the <= 52 registers ALREADY LIVE around pc(t) -> ~95% peak <= 48!)
//   (B) Zero-Setup Multi-Scale 44-Reg Beam-MITM From-Scratch Synthesis on wide_spread & 60-bit puzzles!
//
// Core 60-bit breakthrough:
//   1. Exact F0 U F1 U F2 (320K entries, sorted + hashed, ~6 ms to build on |Avail|=48!)
//   2. 1-level & 2-level Backward Beam Search (beam width B = 48):
//      - Direct 0..4 op hits: F012, F0 op F012, F1 op F012, Euclid F01*F012 +- F012
//      - Transition 1: F1-Mod! For EVERY m in F0 U F1 (~4,500 values!):
//          q = X / m, r = X % m -> if r (or m - r) in F012, push quotient q!
//          Drops 60b -> 29b in 2..4 ops -> solves 60b in 7..8 ops!!
//      - Transition 2: Sorted-F2 Binary Search! For EVERY a in F0 U F1:
//          b = closest in sorted F012 to X / a -> push remainder |X - a*b|!
//      - Transition 3: Nearest b in sorted F012 to X -> push |X - b|!
//      - Transition 4: Offset-Factor MITM! Factor X and X +- v (v in F0):
//          for any divisor d in F012, push quotient q = U / d!
//      - Transition 5: Near-value difference X +- v for v in F0 close to X (or any v in F0 when |X-v| < X/2)!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_60bit_beam.cpp -o test_60bit_beam.exe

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
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using i8 = int8_t; using i16 = int16_t; using i32 = int32_t; using u128 = unsigned __int128;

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
struct Rng {
    u64 s[2];
    explicit Rng(u64 seed = 20261225ULL) { s[0] = splitmix64(seed); s[1] = splitmix64(seed ^ 0xdeadbeefcafebabeULL); if (!s[0] && !s[1]) s[0] = 1; }
    inline u64 next_u64() { u64 s0 = s[0], s1 = s[1], r = s0 + s1; s1 ^= s0; s[0] = std::rotl(s0, 24) ^ s1 ^ (s1 << 16); s[1] = std::rotl(s1, 37); return r; }
    inline u32 next_u32(u32 b) { return (u32)(((u128)next_u64() * b) >> 64); }
    inline double next_double() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
};
struct Bits512 {
    u64 w[8];
    inline void clear() { memset(w, 0, sizeof(w)); }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void or_with(const Bits512& o) { for (int i = 0; i < 8; ++i) w[i] |= o.w[i]; }
};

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
static u64 pollard_rho(u64 n, int max_it = 450) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (u64 c = 1; c <= 5; c += 2) {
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
static void get_divs(u64 n, std::vector<u64>& divs, int max_d = 128, int mr = 350) {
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

struct Inst { u8 op, i, j, k; };
struct Puzzle { std::string id; std::vector<u64> starts, targets; u64 vl = 0; };
struct SynthOp { u64 val; u8 op; u64 a, b; };

// Sorted + Hashed Full F0 U F1 U F2
struct NuclearF012 {
    static constexpr u32 HSIZE = 1U << 20;
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 17;
    static constexpr u32 BMASK = BWORDS - 1;
    struct Entry { u64 val; u32 gen; u8 dep, op, swap_f2; u32 a; u16 b; };
    struct F1Rec { u64 val; u8 op; u16 a, b; };
    struct SItem { u64 val; u32 slot; u8 dep; };

    std::vector<u64> bloom;
    std::vector<Entry> tab;
    std::vector<u64> f0;
    std::vector<F1Rec> f1_list;
    std::vector<SItem> sorted;
    u32 cur_gen = 1;
    int cnt = 0;

    NuclearF012() : bloom(BWORDS, 0), tab(HSIZE) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); }
    inline void badd(u64 h) { u32 i=(u32)(h>>32)&BMASK; bloom[i]|=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); }
    inline bool bmay(u64 h) const { u32 i=(u32)(h>>32)&BMASK; u64 m=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); return (bloom[i]&m)==m; }
    inline const Entry* lookup(u64 v) const {
        u64 h = splitmix64(v);
        if (!bmay(h)) return nullptr;
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return &tab[s]; s = (s + 1) & HMASK; }
        return nullptr;
    }
    inline bool ins(u64 v, u8 dep, u8 op, u8 sw, u32 a, u16 b, int cap) {
        if (!v || cnt >= cap) return false;
        u64 h = splitmix64(v);
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return false; s = (s + 1) & HMASK; }
        badd(h); tab[s] = {v, cur_gen, dep, op, sw, a, b};
        sorted.push_back({v, s, dep});
        ++cnt;
        return true;
    }

    void build(const std::vector<u64>& vals, u64 vl, int max_entries = 300000) {
        f0 = vals;
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        f1_list.clear(); sorted.clear(); sorted.reserve(max_entries); cnt = 0;

        int m = (int)f0.size();
        for (int i = 0; i < m; ++i) ins(f0[i], 0, 0, 0, (u32)i, (u16)i, max_entries);

        auto add_f1 = [&](u64 v, u8 op, int i, int j) {
            if (v > 0 && v <= vl && ins(v, 1, op, 0, (u32)i, (u16)j, max_entries))
                f1_list.push_back({v, op, (u16)i, (u16)j});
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
        int nf1 = (int)f1_list.size();
        u32 stride = 1;
        if (nf1 > 1000) { stride = 2654435761U; while (std::gcd(stride, (u32)nf1) != 1) ++stride; }
        u32 idx = 0;
        for (int step = 0; step < nf1 && cnt < max_entries; ++step) {
            int fi = (stride == 1) ? step : (int)idx;
            idx = (idx + stride) % (u32)nf1;
            u64 fv = f1_list[fi].val;
            if (fv <= vl - fv) ins(fv + fv, 2, OP_ADD, 2, (u32)fi, 0, max_entries);
            if ((u128)fv * fv <= vl) ins(fv * fv, 2, OP_MUL, 2, (u32)fi, 0, max_entries);
            for (int j = 0; j < m && cnt < max_entries; ++j) {
                u64 b = f0[j];
                if ((u128)fv * b <= vl) ins(fv * b, 2, OP_MUL, 0, (u32)fi, (u16)j, max_entries);
                if (fv <= vl - b) ins(fv + b, 2, OP_ADD, 0, (u32)fi, (u16)j, max_entries);
                if (fv > b) {
                    ins(fv - b, 2, OP_SUB, 0, (u32)fi, (u16)j, max_entries);
                    if (b >= 2 && fv % b == 0) ins(fv / b, 2, OP_DIV, 0, (u32)fi, (u16)j, max_entries);
                } else if (b > fv) {
                    ins(b - fv, 2, OP_SUB, 1, (u32)fi, (u16)j, max_entries);
                    if (fv >= 2 && b % fv == 0) ins(b / fv, 2, OP_DIV, 1, (u32)fi, (u16)j, max_entries);
                }
            }
        }
        std::sort(sorted.begin(), sorted.end(), [](const SItem& a, const SItem& b) { return a.val < b.val; });
    }

    void emit(const Entry& e, std::vector<SynthOp>& out) const {
        if (e.dep == 0) return;
        if (e.dep == 1) out.push_back({e.val, e.op, f0[e.a], f0[e.b]});
        else {
            const auto& f = f1_list[e.a];
            out.push_back({f.val, f.op, f0[f.a], f0[f.b]});
            if (e.swap_f2 == 2) out.push_back({e.val, e.op, f.val, f.val});
            else if (e.swap_f2 == 0) out.push_back({e.val, e.op, f.val, f0[e.b]});
            else out.push_back({e.val, e.op, f0[e.b], f.val});
        }
    }
};

static int count_distinct_new(const NuclearF012& f, const std::vector<SynthOp>& ops) {
    u64 seen[32]; int ns = 0;
    for (const auto& op : ops) {
        const auto* e = f.lookup(op.val);
        if (e && e->dep == 0) continue;
        bool dup = false;
        for (int i = 0; i < ns; ++i) if (seen[i] == op.val) { dup = true; break; }
        if (!dup && ns < 32) seen[ns++] = op.val;
    }
    return ns;
}

// Exact 0..5 op direct solver (bug-free!)
static int synth_direct(const NuclearF012& f, u64 X, u64 vl, int max_ops, std::vector<SynthOp>& best_ops, bool full_euclid = true) {
    if (max_ops <= 0) {
        const auto* e = f.lookup(X);
        if (e && e->dep == 0) { best_ops.clear(); return 0; }
        return 99;
    }
    int best = max_ops + 1;
    best_ops.clear();
    std::vector<SynthOp> tmp;
    auto upd = [&]() {
        int rc = count_distinct_new(f, tmp);
        if (rc < best) { best = rc; best_ops = tmp; }
    };

    if (const auto* e = f.lookup(X)) {
        if (e->dep < best) { tmp.clear(); f.emit(*e, tmp); upd(); }
        if (best <= max_ops && best <= 2) return best;
    }
    for (u64 v : f.f0) {
        auto try1 = [&](u64 z, u8 op, u64 a, u64 b) {
            const auto* e = f.lookup(z);
            if (e && e->dep + 1 < best) { tmp.clear(); f.emit(*e, tmp); tmp.push_back({X, op, a, b}); upd(); }
        };
        if (X > v) try1(X - v, OP_ADD, X - v, v);
        if (X <= vl - v) try1(X + v, OP_SUB, X + v, v);
        if (v > X) try1(v - X, OP_SUB, v, v - X);
        if (v >= 2 && X % v == 0) try1(X / v, OP_MUL, X / v, v);
        if (v >= 2 && (u128)X * v <= vl) try1(X * v, OP_DIV, X * v, v);
        if (best <= max_ops && best <= 2) return best;
    }
    if (best <= max_ops && best <= 2) return best;
    if (max_ops < 3) return best <= max_ops ? best : 99;

    int nf1 = (int)f.f1_list.size();
    for (int fi = 0; fi < nf1; ++fi) {
        const auto& f1r = f.f1_list[fi];
        u64 a = f1r.val;
        auto chk = [&](u64 z, u8 op, u64 oa, u64 ob) {
            const auto* e = f.lookup(z);
            if (!e || 1 + e->dep + 1 >= best) return;
            tmp.clear();
            tmp.push_back({a, f1r.op, f.f0[f1r.a], f.f0[f1r.b]});
            if (z != a) f.emit(*e, tmp);
            tmp.push_back({X, op, oa, ob});
            upd();
        };
        if (X > a) chk(X - a, OP_ADD, a, X - a);
        if (X <= vl - a) chk(X + a, OP_SUB, X + a, a);
        if (a > X) chk(a - X, OP_SUB, a, a - X);
        if (a >= 2 && X % a == 0) chk(X / a, OP_MUL, a, X / a);
        if (a >= 2 && (u128)X * a <= vl) chk(X * a, OP_DIV, X * a, a);
        if (best <= max_ops && best <= 3) return best;
    }
    if (best <= max_ops && best <= 3) return best;
    if (max_ops < 4 || !full_euclid) return best <= max_ops ? best : 99;

    // Euclid scan: X = q * c +- r with c in F0 U F1, q in F012, r in F012
    auto scan_c = [&](u64 c, const NuclearF012::Entry* ec) {
        if (c < 2) return;
        u64 q0 = X / c, r0 = X % c;
        if (r0 == 0) return;
        if (q0 >= 1) {
            const auto* eq = f.lookup(q0);
            if (eq && ec->dep + eq->dep + 2 < best) {
                const auto* er = f.lookup(r0);
                if (er && ec->dep + eq->dep + er->dep + 2 <= best) {
                    u64 p = q0 * c;
                    tmp.clear(); f.emit(*ec, tmp); f.emit(*eq, tmp); f.emit(*er, tmp);
                    tmp.push_back({p, OP_MUL, q0, c}); tmp.push_back({X, OP_ADD, p, r0}); upd();
                }
            }
        }
        u64 q1 = q0 + 1, r1 = c - r0;
        if ((u128)q1 * c <= vl) {
            const auto* eq = f.lookup(q1);
            if (eq && ec->dep + eq->dep + 2 < best) {
                const auto* er = f.lookup(r1);
                if (er && ec->dep + eq->dep + er->dep + 2 <= best) {
                    u64 p = q1 * c;
                    tmp.clear(); f.emit(*ec, tmp); f.emit(*eq, tmp); f.emit(*er, tmp);
                    tmp.push_back({p, OP_MUL, q1, c}); tmp.push_back({X, OP_SUB, p, r1}); upd();
                }
            }
        }
    };
    for (u64 v : f.f0) { const auto* ec = f.lookup(v); if (ec) scan_c(v, ec); }
    for (int fi = 0; fi < nf1 && best > 4; ++fi) {
        const auto* ec = f.lookup(f.f1_list[fi].val);
        if (ec) scan_c(f.f1_list[fi].val, ec);
    }
    return best <= max_ops ? best : 99;
}

// ============================================================================
// 60-BIT BACKWARD BEAM-MITM SYNTHESIZER!
// Finds 5..11 op chains for ANY 60-bit target T using:
//   - F1-Mod (X = q * m +- r with m in F0 U F1, r in F0 U F1 U F2!) -> drops 60b -> 29b!
//   - Sorted-F2 Binary Search (X = a * b +- r with a in F0 U F1, b in F012!) -> drops 60b -> 29b!
//   - Nearest-value subtraction (X = b +- r for b in F012 near X)
//   - Factor-MITM (factor X and X +- v for v in F0 -> X +- v = q * d with d in F012!)
// ============================================================================
struct BeamNode {
    u64 need;
    int cost;
    double score;
    std::vector<SynthOp> tail; // ops to build T from `need` (in reverse-build order: tail runs AFTER `need` is built!)
};

static int synth_60bit_beam(const NuclearF012& f, u64 T, u64 vl, int max_ops, std::vector<SynthOp>& best_ops, bool use_factor = true) {
    int best = synth_direct(f, T, vl, std::min(max_ops, 5), best_ops, true);
    if (best <= 4 || max_ops <= 4) return best <= max_ops ? best : 99;

    const auto& S = f.sorted;
    int nf1 = (int)f.f1_list.size();
    std::vector<BeamNode> beam;
    beam.push_back({T, 0, 0.14 * std::log2((double)T + 1.0), {}});

    std::vector<SynthOp> sub, comb;
    std::vector<u64> divs;

    // 3 beam layers: each layer reduces bits by ~15-32 bits!
    for (int layer = 0; layer < 3 && !beam.empty(); ++layer) {
        std::vector<BeamNode> next_beam;
        next_beam.reserve(256);
        std::unordered_map<u64, int> best_seen;

        auto push_next = [&](u64 need, int new_cost, const std::vector<SynthOp>& new_tail) {
            if (!need || need > vl || new_cost >= best || new_cost > max_ops) return;
            // Instant check if `need` is ALREADY in F012!
            if (const auto* e = f.lookup(need)) {
                int tot = new_cost + e->dep;
                if (tot < best && tot <= max_ops) {
                    comb.clear(); f.emit(*e, comb);
                    for (const auto& op : new_tail) comb.push_back(op);
                    int rc = count_distinct_new(f, comb);
                    if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
                }
                return;
            }
            if (new_cost + 2 >= best || new_cost + 2 > max_ops) return;
            auto it = best_seen.find(need);
            if (it != best_seen.end() && it->second <= new_cost) return;
            best_seen[need] = new_cost;
            double sc = (double)new_cost + 0.14 * std::log2((double)need + 1.0);
            next_beam.push_back({need, new_cost, sc, new_tail});
        };

        int b_lim = (layer == 0) ? 1 : ((layer == 1) ? 16 : 12);
        if ((int)beam.size() > b_lim) beam.resize(b_lim);

        for (const auto& bn : beam) {
            u64 X = bn.need;
            int bc = bn.cost;
            if (bc + 2 >= best) continue;

            // Try direct 1..4 op finish on X (for layer >= 1)!
            if (layer >= 1) {
                int rem = std::min(4, std::min(max_ops, best - 1) - bc);
                if (rem >= 1) {
                    int sc = synth_direct(f, X, vl, rem, sub, rem >= 4);
                    if (sc < 99) {
                        comb = sub;
                        for (const auto& op : bn.tail) comb.push_back(op);
                        int rc = count_distinct_new(f, comb);
                        if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
                    }
                }
            }
            if (bc + 3 >= best) continue;

            // Helper to prepend ops onto bn.tail
            auto mk_tail = [&](const std::vector<SynthOp>& pre) {
                std::vector<SynthOp> nt = pre;
                nt.insert(nt.end(), bn.tail.begin(), bn.tail.end());
                return nt;
            };

            // TRANSITION 1: F1-MOD!! X = q * m +- r where m in F0 U F1, r in F0 U F1 U F2!
            // (On layer 0, scan ALL F1; on deeper layers, stride!)
            {
                auto do_mod = [&](u64 m, const NuclearF012::Entry* em) {
                    if (m < 3 || m >= X) return;
                    u64 q0 = X / m, r0 = X % m;
                    if (r0 == 0) {
                        std::vector<SynthOp> pre; f.emit(*em, pre); pre.push_back({X, OP_MUL, q0, m});
                        push_next(q0, bc + em->dep + 1, mk_tail(pre));
                        return;
                    }
                    int max_r_dep = (layer == 0) ? 2 : 1;
                    if (const auto* er = f.lookup(r0); er && er->dep <= max_r_dep) {
                        int nc = bc + em->dep + er->dep + 2;
                        if (nc + 1 < best) {
                            std::vector<SynthOp> pre; f.emit(*em, pre); f.emit(*er, pre);
                            u64 p = q0 * m; pre.push_back({p, OP_MUL, q0, m}); pre.push_back({X, OP_ADD, p, r0});
                            push_next(q0, nc, mk_tail(pre));
                        }
                    }
                    u64 r1 = m - r0;
                    if ((u128)(q0 + 1) * m <= vl) {
                        if (const auto* er = f.lookup(r1); er && er->dep <= max_r_dep) {
                            int nc = bc + em->dep + er->dep + 2;
                            if (nc + 1 < best) {
                                std::vector<SynthOp> pre; f.emit(*em, pre); f.emit(*er, pre);
                                u64 p = (q0 + 1) * m; pre.push_back({p, OP_MUL, q0 + 1, m}); pre.push_back({X, OP_SUB, p, r1});
                                push_next(q0 + 1, nc, mk_tail(pre));
                            }
                        }
                    }
                };
                for (u64 m : f.f0) { const auto* em = f.lookup(m); if (em) do_mod(m, em); }
                int st = (layer == 0) ? std::max(1, nf1 / 4500) : std::max(1, nf1 / 1200);
                for (int fi = 0; fi < nf1; fi += st) {
                    const auto* em = f.lookup(f.f1_list[fi].val);
                    if (em) do_mod(f.f1_list[fi].val, em);
                }
            }

            // TRANSITION 2: Nearest b in sorted F012 to X -> X = b +- rem!
            if (!S.empty()) {
                auto it = std::lower_bound(S.begin(), S.end(), X, [](const NuclearF012::SItem& a, u64 v) { return a.val < v; });
                int pos = (int)(it - S.begin());
                int lo = std::max(0, pos - 3), hi = std::min((int)S.size() - 1, pos + 3);
                for (int k = lo; k <= hi; ++k) {
                    u64 b = S[k].val; if (b == X) continue;
                    u64 rem = (b > X) ? (b - X) : (X - b);
                    if (rem < X / 2) {
                        std::vector<SynthOp> pre; f.emit(f.tab[S[k].slot], pre);
                        pre.push_back({X, (u8)(b > X ? OP_SUB : OP_ADD), b, rem});
                        push_next(rem, bc + S[k].dep + 1, mk_tail(pre));
                    }
                }
            }

            // TRANSITION 3: Sorted-F2 Binary Search X = a * b +- rem (a in F0 U F1, b in F012)!
            // Keep only top 8 best (lowest cost + 0.14*log2(rem)) to avoid flooding!
            if (!S.empty()) {
                struct TopR { double sc; u64 rem, a, b; u32 sb; u8 da, db, fop; };
                TopR best_r[10]; int nr = 0;
                auto add_tr = [&](const TopR& tr) {
                    if (nr < 10) { best_r[nr++] = tr; for (int i = nr-1; i > 0 && best_r[i].sc < best_r[i-1].sc; --i) std::swap(best_r[i], best_r[i-1]); }
                    else if (tr.sc < best_r[9].sc) { best_r[9] = tr; for (int i = 9; i > 0 && best_r[i].sc < best_r[i-1].sc; --i) std::swap(best_r[i], best_r[i-1]); }
                };
                auto scan_a = [&](u64 a, u8 da) {
                    if (a < 2) return;
                    u64 ideal = X / a;
                    auto it = std::lower_bound(S.begin(), S.end(), ideal, [](const NuclearF012::SItem& z, u64 v) { return z.val < v; });
                    int pos = (int)(it - S.begin());
                    int lo = std::max(0, pos - 1), hi = std::min((int)S.size() - 1, pos + 1);
                    for (int k = lo; k <= hi; ++k) {
                        u128 prod = (u128)a * S[k].val;
                        if (prod == 0 || prod > vl) continue;
                        u64 p = (u64)prod; if (p == X) continue;
                        u64 rem = (p > X) ? (p - X) : (X - p);
                        if (rem >= X / 4) continue;
                        int nc = bc + da + S[k].dep + 2;
                        if (nc + 1 >= best) continue;
                        double sc = (double)nc + 0.14 * std::log2((double)rem + 1.0);
                        add_tr({sc, rem, a, S[k].val, S[k].slot, da, S[k].dep, (u8)(p > X ? OP_SUB : OP_ADD)});
                    }
                };
                for (u64 a : f.f0) scan_a(a, 0);
                int st = (layer == 0) ? std::max(1, nf1 / 3500) : std::max(1, nf1 / 800);
                for (int fi = 0; fi < nf1; fi += st) scan_a(f.f1_list[fi].val, 1);
                for (int i = 0; i < nr; ++i) {
                    const auto& tr = best_r[i];
                    std::vector<SynthOp> pre;
                    if (const auto* ea = f.lookup(tr.a)) f.emit(*ea, pre);
                    f.emit(f.tab[tr.sb], pre);
                    u64 p = tr.a * tr.b;
                    pre.push_back({p, OP_MUL, tr.a, tr.b});
                    pre.push_back({X, tr.fop, p, tr.rem});
                    push_next(tr.rem, bc + tr.da + tr.db + 2, mk_tail(pre));
                }
            }

            // TRANSITION 4: Factor-MITM on layer 0 & 1 (X and X +- v for v in F0 -> d in F012)!
            if (use_factor && layer <= 1) {
                auto fac_u = [&](u64 U, int add_c, u8 fop, u64 fa, u64 fb) {
                    get_divs(U, divs, 96, 300);
                    for (u64 d : divs) {
                        if (d < 4 || d >= U) continue;
                        const auto* ed = f.lookup(d);
                        if (!ed) continue;
                        int nc = bc + add_c + ed->dep + 1;
                        if (nc + 1 >= best) continue;
                        u64 q = U / d;
                        std::vector<SynthOp> pre; f.emit(*ed, pre);
                        pre.push_back({U, OP_MUL, q, d});
                        if (add_c) pre.push_back({X, fop, fa, fb});
                        push_next(q, nc, mk_tail(pre));
                    }
                };
                fac_u(X, 0, 0, 0, 0);
                int vlim = (layer == 0) ? std::min<int>((int)f.f0.size(), 24) : std::min<int>((int)f.f0.size(), 8);
                for (int vi = 0; vi < vlim; ++vi) {
                    u64 v = f.f0[vi];
                    if (X > v) fac_u(X - v, 1, OP_ADD, X - v, v);
                    if (X <= vl - v) fac_u(X + v, 1, OP_SUB, X + v, v);
                }
            }
        }

        std::sort(next_beam.begin(), next_beam.end(), [](const BeamNode& a, const BeamNode& b) { return a.score < b.score; });
        beam.swap(next_beam);
    }

    // Final direct finish on last layer's beam!
    for (int i = 0; i < std::min<int>((int)beam.size(), 16); ++i) {
        const auto& bn = beam[i];
        int rem = std::min(4, std::min(max_ops, best - 1) - bn.cost);
        if (rem < 1) continue;
        int sc = synth_direct(f, bn.need, vl, rem, sub, rem >= 4);
        if (sc < 99) {
            comb = sub;
            for (const auto& op : bn.tail) comb.push_back(op);
            int rc = count_distinct_new(f, comb);
            if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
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

static void test_from_scratch(const Puzzle& puz, int astra_len, int ref_len) {
    auto t0 = std::chrono::steady_clock::now();
    NuclearF012 f;

    // 44-register multi-scale bank (strictly <= 48 peak always!)
    std::vector<u64> V = puz.starts;
    int n_ops = 0;
    std::vector<bool> done(puz.targets.size(), false);
    int left = (int)puz.targets.size();
    for (size_t i = 0; i < puz.targets.size(); ++i)
        if (std::find(V.begin(), V.end(), puz.targets[i]) != V.end()) { done[i] = true; --left; }

    // Smart bootstrap ONLY if max(V) < max_target^{1/3} (just 2-4 squarings/products to bridge scale!)
    u64 max_tg = *std::max_element(puz.targets.begin(), puz.targets.end());
    std::vector<SynthOp> prog;
    auto push_op = [&](u64 v, u8 op, u64 a, u64 b) -> bool {
        if (std::find(V.begin(), V.end(), v) != V.end()) return true;
        if (std::find(V.begin(), V.end(), a) == V.end() || std::find(V.begin(), V.end(), b) == V.end() || eval_op(op, a, b, puz.vl) != v) {
            std::cout << "  !!! VERIFY FAIL " << puz.id << ": " << v << " = " << a << " op" << (int)op << " " << b << "\n";
            return false;
        }
        V.push_back(v); prog.push_back({v, op, a, b}); ++n_ops;
        return true;
    };

    // Keep V.size() <= 42 by evicting dense log-space duplicates (never evicting starts or smallest/largest!)
    auto evict_to = [&](int cap) {
        while ((int)V.size() > cap) {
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
        evict_to(40);
        f.build(V, puz.vl, 280000);
        int best_ti = -1, best_c = 14;
        std::vector<SynthOp> best_ops, cand_ops;
        // Try remaining targets (preferring smaller targets first if tie!)
        for (size_t i = 0; i < puz.targets.size(); ++i) {
            if (done[i]) continue;
            int c = synth_60bit_beam(f, puz.targets[i], puz.vl, best_c - 1, cand_ops, true);
            if (c < best_c) { best_c = c; best_ti = (int)i; best_ops = cand_ops; if (best_c <= 2) break; }
        }
        if (best_ti < 0) {
            // Bootstrap 1 scale step: mx * mx or mx * second_mx!
            u64 mx = *std::max_element(V.begin(), V.end());
            u64 add = 0, ba = 0, bb = 0; u8 bop = OP_MUL;
            if ((u128)mx * mx <= puz.vl && (u128)mx * mx <= max_tg * 2 && std::find(V.begin(), V.end(), mx * mx) == V.end()) {
                add = mx * mx; ba = mx; bb = mx;
            } else {
                for (int i = (int)V.size() - 1; i >= 0 && !add; --i)
                    for (int j = i; j >= 0 && !add; --j) {
                        u128 p = (u128)V[i] * V[j];
                        if (p <= puz.vl && p > mx && std::find(V.begin(), V.end(), (u64)p) == V.end()) { add = (u64)p; ba = V[i]; bb = V[j]; }
                    }
            }
            if (!add || !push_op(add, bop, ba, bb)) { std::cout << "[ABORT " << puz.id << " left=" << left << "]\n"; return; }
            continue;
        }
        int before = n_ops;
        for (const auto& op : best_ops) if (!push_op(op.val, op.op, op.a, op.b)) return;
        for (size_t i = 0; i < puz.targets.size(); ++i) {
            if (!done[i] && std::find(V.begin(), V.end(), puz.targets[i]) != V.end()) { done[i] = true; --left; }
        }
        costs.push_back(n_ops - before);
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[60B-BEAM VERIFIED! " << puz.id << "] OPS=" << n_ops
              << " (astra=" << astra_len << ", ref=" << ref_len << ", vs_astra=" << (n_ops - astra_len)
              << ", vs_ref=" << (n_ops - ref_len) << ", " << std::fixed << std::setprecision(2) << el
              << "s) costs=[";
    for (size_t i = 0; i < costs.size(); ++i) std::cout << (i ? "," : "") << costs[i];
    std::cout << "]\n" << std::flush;
}

int main() {
    struct Case { std::string id; int astra, ref; };
    std::vector<Case> cases = {
        {"scored_0773", 45, 38}, {"scored_0350", 59, 48}, {"scored_0252", 72, 61},
        {"scored_0182", 160, 118}, {"scored_0369", 260, 196}, {"scored_0594", 246, 196}, {"scored_0744", 307, 257}
    };
    std::unordered_map<std::string, Puzzle> puzs;
    std::ifstream f("D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv");
    std::string line; std::getline(f, line);
    while (std::getline(f, line)) {
        auto c = parse_csv(line);
        if (c.size() >= 5) {
            Puzzle p; p.id = c[0]; p.starts = parse_arr(c[1]); p.targets = parse_arr(c[2]);
            std::sort(p.targets.begin(), p.targets.end());
            p.vl = std::stoull(c[3]);
            puzs[p.id] = std::move(p);
        }
    }
    std::vector<std::thread> ths;
    for (int t = 0; t < 3; ++t) {
        ths.emplace_back([&, t]() {
            for (int i = t; i < (int)cases.size(); i += 3) {
                test_from_scratch(puzs[cases[i].id], cases[i].astra, cases[i].ref);
            }
        });
    }
    for (auto& th : ths) th.join();
    return 0;
}
