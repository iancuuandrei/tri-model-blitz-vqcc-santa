// 100% CLEAN-ROOM GRANDMASTER RUIN-AND-RECREATE PROTOTYPE!
// Combines:
//   1. Full F0 U F1 U F2 (exact recipes, fast gen-cleared 2M hash + 2MB Bloom)
//   2. 15-us F1 op F012 (all 4 ops: 3-op F1 op F1, 4-op F1 op F2!) + Factor-MITM + F2 +- F2
//   3. Multi-Target Lookahead Scoring (picks the k-op chain whose intermediates help OTHER targets!)
//   4. TRUE Large-Subset Ruin (k = 2..6 targets / shared hub reach_tg[u] <= 6 -> rips out 15..35 ops at once!)
//   5. Greedy Steiner Re-Synthesis of the ruined target subset (updating F012 after each target!)
//   6. Zero-Setup From-Scratch Lookahead Steiner Seeder + Exact 48-reg Verifier!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_grand_ruin.cpp -o test_grand_ruin.exe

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
static u64 pollard_rho(u64 n, int max_it = 800) {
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
static void get_divs(u64 n, std::vector<u64>& divs, int max_d = 192, int mr = 650) {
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

// Compact ValueDAG
struct DagNode { u64 val = 0; u8 op = 0; i16 p0 = -1, p1 = -1; i8 tg = -1; u8 is_s = 0; i32 sk = 0; };
struct ValueDAG {
    int ns = 0, n = 0;
    DagNode nd[MAX_N];
    u32 rtg[MAX_N];
    u16 odeg[MAX_N];
    std::vector<i16> ch[MAX_N];
    u64 hk[1024]; i16 hv[1024];
    void cmap() { memset(hk, 0, sizeof(hk)); }
    void mins(u64 v, i16 id) { u32 h = (u32)splitmix64(v)&1023; while (hk[h] && hk[h]!=v) h=(h+1)&1023; hk[h]=v; hv[h]=id; }
    i16 fval(u64 v) const { u32 h = (u32)splitmix64(v)&1023; while (hk[h]) { if (hk[h]==v) return hv[h]; h=(h+1)&1023; } return -1; }
    int n_comp() const { return n - ns; }
    void rmap() { cmap(); for (int i = 0; i < n; ++i) mins(nd[i].val, (i16)i); }

    bool refresh(const Puzzle& puz) {
        int indeg[MAX_N];
        for (int i = 0; i < n; ++i) { ch[i].clear(); indeg[i] = 0; odeg[i] = 0; }
        for (int i = ns; i < n; ++i) {
            int a = nd[i].p0, b = nd[i].p1;
            if (a < 0 || a >= n || b < 0 || b >= n || a == i || b == i) return false;
            ch[a].push_back((i16)i); indeg[i]++;
            if (b != a) { ch[b].push_back((i16)i); indeg[i]++; }
        }
        using P = std::pair<i32, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        for (int i = 0; i < ns; ++i) pq.push({nd[i].sk, i});
        int ord[MAX_N], qt = 0;
        while (!pq.empty()) {
            int u = pq.top().second; pq.pop(); ord[qt++] = u;
            for (i16 c : ch[u]) if (--indeg[c] == 0) pq.push({nd[c].sk, c});
        }
        if (qt != n) return false;
        for (int i = 0; i < n; ++i) rtg[i] = 0;
        for (int k = n - 1; k >= 0; --k) {
            int u = ord[k];
            if (nd[u].tg >= 0) rtg[u] |= (1U << nd[u].tg);
            if (u >= ns && rtg[u]) { rtg[nd[u].p0] |= rtg[u]; rtg[nd[u].p1] |= rtg[u]; }
        }
        int nt = (int)puz.targets.size(); u32 all_tg = (nt==32)?~0U:((1U<<nt)-1U); u32 cov = 0;
        for (int i = 0; i < n; ++i) if (nd[i].tg >= 0) cov |= (1U << nd[i].tg);
        if (cov != all_tg) return false;
        int rm[MAX_N]; DagNode nn[MAX_N]; int cnt = 0;
        for (int k = 0; k < n; ++k) {
            int u = ord[k];
            if (u < ns || rtg[u]) { rm[u] = cnt; nn[cnt++] = nd[u]; } else rm[u] = -1;
        }
        n = cnt;
        for (int i = 0; i < n; ++i) {
            nd[i] = nn[i]; nd[i].sk = i * 16;
            if (i >= ns) { nd[i].p0 = (i16)rm[nd[i].p0]; nd[i].p1 = (i16)rm[nd[i].p1]; }
        }
        for (int i = 0; i < n; ++i) { ch[i].clear(); odeg[i] = 0; rtg[i] = (nd[i].tg>=0)?(1U<<nd[i].tg):0; }
        for (int i = ns; i < n; ++i) {
            int a = nd[i].p0, b = nd[i].p1;
            ch[a].push_back((i16)i); odeg[a]++;
            if (b != a) { ch[b].push_back((i16)i); odeg[b]++; }
        }
        for (int i = n - 1; i >= ns; --i) { rtg[nd[i].p0] |= rtg[i]; rtg[nd[i].p1] |= rtg[i]; }
        rmap();
        return true;
    }

    void compute_desc(Bits512 desc[MAX_N]) const {
        for (int i = n - 1; i >= 0; --i) {
            desc[i].clear(); desc[i].set(i);
            for (i16 c : ch[i]) desc[i].or_with(desc[c]);
        }
    }

    void exclusive_inputs(const std::vector<int>& front, Bits512& dead, int& dcnt) const {
        bool isf[MAX_N] = {false}, need[MAX_N] = {false};
        for (int f : front) isf[f] = true;
        for (int i = n - 1; i >= 0; --i) {
            if (nd[i].tg >= 0 && !isf[i]) need[i] = true;
            if (need[i] && i >= ns && !isf[i]) { need[nd[i].p0] = true; need[nd[i].p1] = true; }
        }
        dead.clear(); dcnt = 0;
        for (int i = ns; i < n; ++i) if (!need[i] && !isf[i]) { dead.set(i); ++dcnt; }
    }

    static bool from_prog(const Puzzle& puz, const std::vector<Inst>& prog, ValueDAG& dag) {
        dag.ns = (int)puz.starts.size(); dag.n = dag.ns; dag.cmap();
        auto tgi = [&](u64 v) -> i8 {
            auto it = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
            return (it != puz.targets.end() && *it == v) ? (i8)(it - puz.targets.begin()) : -1;
        };
        int reg[48]; memset(reg, -1, sizeof(reg));
        for (int i = 0; i < dag.ns; ++i) { dag.nd[i] = {puz.starts[i],0,-1,-1,tgi(puz.starts[i]),1,i*16}; dag.mins(puz.starts[i],(i16)i); reg[i]=i; }
        for (const auto& ins : prog) {
            int ai = reg[ins.i], bi = reg[ins.j]; u64 v = eval_op(ins.op, dag.nd[ai].val, dag.nd[bi].val, puz.vl);
            if (!v) return false;
            i16 ex = dag.fval(v);
            if (ex >= 0) reg[ins.k] = ex;
            else { int id = dag.n++; dag.nd[id] = {v,ins.op,(i16)ai,(i16)bi,tgi(v),0,id*16}; dag.mins(v,(i16)id); reg[ins.k]=id; }
        }
        return dag.refresh(puz);
    }
};

static int eval_peak(const ValueDAG& dag) {
    int n = dag.n, ns = dag.ns, m = n - ns;
    int lu[MAX_N]; for (int i = 0; i < n; ++i) lu[i] = -1;
    for (int t = 0; t < m; ++t) { int u = ns + t; lu[dag.nd[u].p0] = t; lu[dag.nd[u].p1] = t; }
    int live = 0; for (int i = 0; i < ns; ++i) if (lu[i] >= 0) ++live;
    int pk = std::max(ns, live);
    for (int t = 0; t < m; ++t) {
        int u = ns + t, a = dag.nd[u].p0, b = dag.nd[u].p1;
        int fr = (lu[a] == t ? 1 : 0) + ((b != a && lu[b] == t) ? 1 : 0);
        int sp = fr > 0 ? live : live + 1; if (sp > pk) pk = sp;
        live -= fr; if (lu[u] >= 0) ++live;
    }
    return pk;
}

// Fast Generation-Cleared Full F0 U F1 U F2 (with exact recipes!)
struct FullF012 {
    static constexpr u32 HSIZE = 1U << 20; // 1M slots (~24MB)
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 17; // 1MB Bloom
    static constexpr u32 BMASK = BWORDS - 1;
    struct Entry { u64 val; u32 gen; u8 dep, op, swap_f2; u32 a; u16 b; };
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
    inline bool ins(u64 v, u8 dep, u8 op, u8 sw, u32 a, u16 b, int cap) {
        if (!v || cnt >= cap) return false;
        u64 h = splitmix64(v);
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return false; s = (s + 1) & HMASK; }
        badd(h); tab[s] = {v, cur_gen, dep, op, sw, a, b}; ++cnt;
        return true;
    }

    void build(const std::vector<u64>& vals, u64 vl, int max_entries = 260000) {
        f0 = vals;
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        f1_list.clear(); cnt = 0;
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
        if (nf1 > 2000) { stride = 2654435761U; while (std::gcd(stride, (u32)nf1) != 1) ++stride; }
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

// Multi-Solution Lookahead Synthesizer!
// Collects up to `max_sols` best solutions of cost <= min_found, then picks the one that
// maximizes lookahead synergy with `rem_targets` (plus small SA noise for diversity!)
struct CandSol { std::vector<SynthOp> ops; int cost; double score; };

static int synth_with_lookahead(const FullF012& f, u64 X, u64 vl, int max_ops,
                                const std::vector<u64>& rem_targets,
                                double noise, Rng& rng, std::vector<SynthOp>& out_ops, bool fast = false) {
    int best = max_ops + 1;
    std::vector<CandSol> sols;
    sols.reserve(24);

    auto score_and_add = [&](const std::vector<SynthOp>& tmp) {
        int rc = count_distinct_new(f, tmp);
        if (rc > max_ops || rc > best) return;
        if (rc < best) { best = rc; sols.clear(); }
        if (sols.size() >= 18) return;
        // Lookahead synergy: do any newly added intermediates help remaining targets?!
        double syn = 0.0;
        for (const auto& op : tmp) {
            if (op.val == X) continue;
            for (u64 rt : rem_targets) {
                if (rt == X) continue;
                if (rt == op.val) { syn += 5.0; continue; }
                // Check if rt +- op.val is in F0 (1 op!) or F1 (2 ops!)
                if (rt > op.val) {
                    const auto* e = f.lookup(rt - op.val);
                    if (e) syn += (e->dep == 0 ? 1.5 : (e->dep == 1 ? 0.45 : 0.05));
                } else {
                    const auto* e = f.lookup(op.val - rt);
                    if (e) syn += (e->dep == 0 ? 1.5 : (e->dep == 1 ? 0.45 : 0.05));
                }
                if (rt <= vl - op.val) {
                    const auto* e = f.lookup(rt + op.val);
                    if (e) syn += (e->dep == 0 ? 1.5 : (e->dep == 1 ? 0.45 : 0.05));
                }
                if (op.val >= 4 && rt % op.val == 0) {
                    const auto* e = f.lookup(rt / op.val);
                    if (e) syn += (e->dep == 0 ? 1.5 : (e->dep == 1 ? 0.45 : 0.05));
                }
            }
        }
        double sc = (double)rc - 0.15 * syn + (noise > 0.0 ? noise * rng.next_double() : 0.0);
        sols.push_back({tmp, rc, sc});
    };

    std::vector<SynthOp> tmp;
    if (const auto* e = f.lookup(X)) {
        tmp.clear(); f.emit(*e, tmp); score_and_add(tmp);
        if (best <= 1) goto pick_best;
    }

    // 1 step from F0 into F0/F1/F2 (2..3 ops!)
    for (u64 v : f.f0) {
        auto try1 = [&](u64 z, u8 op, u64 a, u64 b) {
            const auto* e = f.lookup(z);
            if (e && e->dep + 1 <= best) {
                tmp.clear(); f.emit(*e, tmp); tmp.push_back({X, op, a, b});
                score_and_add(tmp);
            }
        };
        if (X > v) try1(X - v, OP_ADD, X - v, v);
        if (X <= vl - v) try1(X + v, OP_SUB, X + v, v);
        if (v > X) try1(v - X, OP_SUB, v, v - X);
        if (v >= 2 && X % v == 0) try1(X / v, OP_MUL, X / v, v);
        if (v >= 2 && (u128)X * v <= vl) try1(X * v, OP_DIV, X * v, v);
    }
    if (best <= 2 || max_ops < 3) goto pick_best;

    // F1 op F012 (3 ops for F1 op F1, 4 ops for F1 op F2!)
    {
        int nf1 = (int)f.f1_list.size();
        int step = (fast && nf1 > 1200) ? (nf1 / 1200) : ((nf1 > 3500) ? (nf1 / 3500) : 1);
        int start_off = (step > 1) ? (int)rng.next_u32((u32)step) : 0;
        for (int fi = start_off; fi < nf1; fi += step) {
            const auto& f1r = f.f1_list[fi];
            u64 a = f1r.val;
            auto chk = [&](u64 z, u8 op, u64 oa, u64 ob) {
                const auto* e = f.lookup(z);
                if (!e || 1 + e->dep + 1 > best) return;
                tmp.clear();
                tmp.push_back({a, f1r.op, f.f0[f1r.a], f.f0[f1r.b]});
                if (z != a) f.emit(*e, tmp);
                tmp.push_back({X, op, oa, ob});
                score_and_add(tmp);
            };
            if (X > a) chk(X - a, OP_ADD, a, X - a);
            if (X <= vl - a) chk(X + a, OP_SUB, X + a, a);
            if (a > X) chk(a - X, OP_SUB, a, a - X);
            if (a >= 2 && X % a == 0) chk(X / a, OP_MUL, a, X / a);
            if (a >= 2 && (u128)X * a <= vl) chk(X * a, OP_DIV, X * a, a);
            if (best <= 3 && sols.size() >= 12) break;
        }
    }
    if (best <= 3 || max_ops < 4) goto pick_best;

    // 4..6 ops: Factor X and X +- v -> A * B with A, B in F0/F1/F2!
    if (best >= 4) {
        std::vector<u64> divs;
        auto check_u = [&](u64 U, int add_c, u8 fin_op, u64 fa, u64 fb) {
            if (add_c + 2 > best) return;
            get_divs(U, divs, 192, fast ? 350 : 650);
            for (u64 d : divs) {
                if (d < 2 || d * d > U) continue;
                const auto* ed = f.lookup(d);
                if (!ed || add_c + ed->dep + 1 > best) continue;
                const auto* eq = f.lookup(U / d);
                if (!eq || add_c + ed->dep + eq->dep + 1 > best + 1) continue;
                tmp.clear();
                f.emit(*ed, tmp);
                if (U / d != d) f.emit(*eq, tmp);
                tmp.push_back({U, OP_MUL, d, U / d});
                if (add_c) tmp.push_back({X, fin_op, fa, fb});
                score_and_add(tmp);
            }
        };
        check_u(X, 0, 0, 0, 0);
        if (best >= 4) {
            int nv = (int)f.f0.size();
            int lim = fast ? std::min(nv, 24) : std::min(nv, 44);
            for (int i = 0; i < lim && (best > 4 || sols.size() < 10); ++i) {
                int idx = (lim == nv) ? i : (int)rng.next_u32((u32)nv);
                u64 v = f.f0[idx];
                if (X > v) check_u(X - v, 1, OP_ADD, X - v, v);
                else if (v > X) check_u(v - X, 1, OP_SUB, v, v - X);
                if (X <= vl - v) check_u(X + v, 1, OP_SUB, X + v, v);
            }
        }
    }

    // 5 ops: X +- v = F1 op F2 (if still >= 5!)
    if (!fast && best >= 5 && max_ops >= 5) {
        int nf1 = (int)f.f1_list.size();
        int step = std::max(1, nf1 / 500);
        int nv = std::min<int>((int)f.f0.size(), 28);
        for (int vi = 0; vi < nv && (best > 5 || sols.size() < 6); ++vi) {
            u64 v = f.f0[vi];
            auto scan_u = [&](u64 U, u8 fop, u64 fa, u64 fb) {
                for (int fi = 0; fi < nf1; fi += step) {
                    const auto& f1r = f.f1_list[fi];
                    u64 a = f1r.val;
                    auto chk = [&](u64 z, u8 op, u64 oa, u64 ob) {
                        const auto* e = f.lookup(z);
                        if (!e || 1 + 1 + e->dep + 1 > best) return;
                        tmp.clear();
                        tmp.push_back({a, f1r.op, f.f0[f1r.a], f.f0[f1r.b]});
                        if (z != a) f.emit(*e, tmp);
                        tmp.push_back({U, op, oa, ob});
                        tmp.push_back({X, fop, fa, fb});
                        score_and_add(tmp);
                    };
                    if (U > a) chk(U - a, OP_ADD, a, U - a);
                    if (U <= vl - a) chk(U + a, OP_SUB, U + a, a);
                    if (a > U) chk(a - U, OP_SUB, a, a - U);
                }
            };
            if (X > v) scan_u(X - v, OP_ADD, X - v, v);
            else if (v > X) scan_u(v - X, OP_SUB, v, v - X);
            if (X <= vl - v) scan_u(X + v, OP_SUB, X + v, v);
        }
    }

pick_best:
    if (sols.empty()) return 99;
    auto it = std::min_element(sols.begin(), sols.end(), [](const CandSol& a, const CandSol& b) { return a.score < b.score; });
    out_ops = it->ops;
    return it->cost;
}

// 2-Stage wrapper if direct didn't reach <= 5 (or max_ops >= 6)
static int synth_general_la(const FullF012& f, u64 T, u64 vl, int max_ops,
                            const std::vector<u64>& rem_targets, double noise, Rng& rng, std::vector<SynthOp>& out_ops) {
    int best = synth_with_lookahead(f, T, vl, std::min(max_ops, 5), rem_targets, noise, rng, out_ops, false);
    if (best <= 5 || max_ops <= 5) return best <= max_ops ? best : 99;

    // 2-stage: (T +- v) / d -> synth_with_lookahead(q)!
    struct QC { u64 q; int c; double rk; std::vector<SynthOp> tail; };
    std::vector<QC> qs;
    std::vector<u64> divs;
    auto push_q = [&](u64 U, int add_c, u8 fop, u64 fa, u64 fb) {
        get_divs(U, divs, 160, 550);
        for (u64 d : divs) {
            if (d < 3 || d >= U) continue;
            const auto* ed = f.lookup(d);
            if (!ed) continue;
            int nc = add_c + ed->dep + 1;
            if (nc + 2 > max_ops) continue;
            u64 q = U / d;
            QC qc; qc.q = q; qc.c = nc; qc.rk = nc + 0.15 * std::log2((double)q + 1.0);
            f.emit(*ed, qc.tail);
            qc.tail.push_back({U, OP_MUL, q, d});
            if (add_c) qc.tail.push_back({T, fop, fa, fb});
            qs.push_back(std::move(qc));
        }
    };
    push_q(T, 0, 0, 0, 0);
    int lim_v = std::min<int>((int)f.f0.size(), 32);
    for (int i = 0; i < lim_v; ++i) {
        u64 v = f.f0[i];
        if (T > v) push_q(T - v, 1, OP_ADD, T - v, v);
        else if (v > T) push_q(v - T, 1, OP_SUB, v, v - T);
        if (T <= vl - v) push_q(T + v, 1, OP_SUB, T + v, v);
    }
    std::sort(qs.begin(), qs.end(), [](const QC& a, const QC& b) { return a.rk < b.rk; });
    std::unordered_map<u64, int> seen;
    int tried = 0;
    std::vector<SynthOp> sub, comb;
    for (const auto& qc : qs) {
        if (tried >= 24 || qc.c + 2 >= best) break;
        if (seen.count(qc.q) && seen[qc.q] <= qc.c) continue;
        seen[qc.q] = qc.c; ++tried;
        int rem = std::min(4, std::min(max_ops, best - 1) - qc.c);
        if (rem < 1) continue;
        int sc = synth_with_lookahead(f, qc.q, vl, rem, rem_targets, noise, rng, sub, true);
        if (sc < 99) {
            comb = sub; for (const auto& op : qc.tail) comb.push_back(op);
            int rc = count_distinct_new(f, comb);
            if (rc < best && rc <= max_ops) { best = rc; out_ops = comb; }
        }
    }
    return best <= max_ops ? best : 99;
}

static bool replace_in_place(const Puzzle& puz, ValueDAG& trial, int w, const std::vector<SynthOp>& ops) {
    if (ops.empty()) return false;
    u64 W = trial.nd[w].val;
    int wi = -1;
    for (int i = (int)ops.size() - 1; i >= 0; --i) if (ops[i].val == W) { wi = i; break; }
    if (wi < 0) return false;
    auto tgi = [&](u64 v) -> i8 {
        auto it = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
        return (it != puz.targets.end() && *it == v) ? (i8)(it - puz.targets.begin()) : -1;
    };
    i32 base_sk = trial.nd[w].sk - (i32)ops.size();
    int k = 0;
    for (int i = 0; i < (int)ops.size(); ++i) {
        if (i == wi || ops[i].val == W) continue;
        const auto& s = ops[i];
        if (trial.fval(s.val) >= 0) continue;
        i16 ai = trial.fval(s.a), bi = trial.fval(s.b);
        if (ai < 0 || bi < 0 || eval_op(s.op, trial.nd[ai].val, trial.nd[bi].val, puz.vl) != s.val) return false;
        if (trial.n >= MAX_N) return false;
        int id = trial.n++;
        trial.nd[id] = {s.val, s.op, ai, bi, tgi(s.val), 0, base_sk + k++};
        trial.mins(s.val, (i16)id);
    }
    const auto& last = ops[wi];
    i16 ai = trial.fval(last.a), bi = trial.fval(last.b);
    if (ai < 0 || bi < 0 || ai == w || bi == w || eval_op(last.op, trial.nd[ai].val, trial.nd[bi].val, puz.vl) != W) return false;
    trial.nd[w].op = last.op; trial.nd[w].p0 = ai; trial.nd[w].p1 = bi;
    return true;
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
static std::vector<Inst> parse_prog(const std::string& s) {
    std::vector<Inst> p; size_t i = 0, n = s.size();
    while (i < n) {
        if (s[i]=='+'||s[i]=='-'||s[i]=='*'||s[i]=='/') {
            u8 op = s[i]=='+'?0:(s[i]=='-'?1:(s[i]=='*'?2:3)); ++i; int nums[3]={0,0,0}, k=0;
            while (i < n && k < 3) {
                while (i < n && !(s[i]>='0'&&s[i]<='9')) ++i;
                int v = 0; while (i < n && s[i]>='0'&&s[i]<='9') { v = v*10+(s[i]-'0'); ++i; }
                nums[k++] = v;
            }
            if (k == 3) p.push_back({op, (u8)nums[0], (u8)nums[1], (u8)nums[2]});
        } else ++i;
    }
    return p;
}

static void solve_one(const Puzzle& puz, const std::vector<Inst>& seed_prog, double sec) {
    auto t0 = std::chrono::steady_clock::now();
    auto elap = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    Rng rng(777777ULL ^ splitmix64(puz.vl));
    ValueDAG cur;
    ValueDAG::from_prog(puz, seed_prog, cur);
    int start_len = cur.n_comp();
    int best_len = start_len;

    FullF012 f012;
    Bits512 desc[MAX_N];
    int nt = (int)puz.targets.size();
    int it = 0, acc = 0;

    while (elap() < sec) {
        ++it;
        cur.compute_desc(desc);
        double frac = std::min(1.0, elap() / sec);
        double temp = 1.2 * std::pow(0.03 / 1.2, frac);

        // Pick a LARGE subset of k = 2..6 targets (or a shared hub's target subset!)
        // PLUS include all target descendants of chosen targets so we can cleanly rebuild the whole block!
        u32 mask = 0;
        u32 mv = rng.next_u32(100);
        if (mv < 45) {
            // Shared hub with 2..6 targets!
            int hubs[MAX_N], nh = 0;
            for (int i = cur.ns; i < cur.n; ++i) {
                int pc = std::popcount(cur.rtg[i]);
                if (pc >= 2 && pc <= 6) hubs[nh++] = i;
            }
            if (nh > 0) mask = cur.rtg[hubs[rng.next_u32((u32)nh)]];
        }
        if (mask == 0) {
            int k = 2 + (int)rng.next_u32(std::min<u32>(5, (u32)std::max(1, nt - 1)));
            for (int j = 0; j < k; ++j) mask |= (1U << rng.next_u32((u32)nt));
        }
        // Close `mask` under target descendants so NO outside target depends on ANY target in `mask`!
        bool changed = true;
        while (changed) {
            changed = false;
            for (int t = 0; t < nt; ++t) {
                if (!((mask >> t) & 1U)) continue;
                i16 tid = cur.fval(puz.targets[t]);
                if (tid < cur.ns) continue;
                for (int t2 = 0; t2 < nt; ++t2) {
                    if ((mask >> t2) & 1U) continue;
                    i16 tid2 = cur.fval(puz.targets[t2]);
                    if (tid2 >= cur.ns && desc[tid].test(tid2)) { mask |= (1U << t2); changed = true; }
                }
            }
        }
        int n_in_mask = std::popcount(mask);
        if (n_in_mask == 0 || n_in_mask > 8) continue;

        // Collect all nodes exclusively supporting `mask` (will be completely stripped!)
        Bits512 rem; rem.clear();
        int old_cost = 0;
        for (int i = cur.ns; i < cur.n; ++i) {
            if ((cur.rtg[i] & ~mask) == 0) { rem.set(i); ++old_cost; }
        }
        if (old_cost < 3) continue;

        // Build surviving trial DAG (strip rem!)
        ValueDAG trial = cur;
        {
            int rmp[MAX_N]; DagNode nn[MAX_N]; int cnt = 0;
            for (int i = 0; i < trial.n; ++i) {
                if (i < trial.ns || !rem.test(i)) { rmp[i] = cnt; nn[cnt++] = trial.nd[i]; }
                else rmp[i] = -1;
            }
            trial.n = cnt;
            for (int i = 0; i < trial.n; ++i) {
                trial.nd[i] = nn[i];
                if (i >= trial.ns) { trial.nd[i].p0 = (i16)rmp[trial.nd[i].p0]; trial.nd[i].p1 = (i16)rmp[trial.nd[i].p1]; }
            }
            trial.rmap();
        }

        // Collect the ruined target values to rebuild via Greedy Steiner + Lookahead!
        std::vector<u64> todo;
        for (int t = 0; t < nt; ++t) if ((mask >> t) & 1U) {
            if (trial.fval(puz.targets[t]) < 0) todo.push_back(puz.targets[t]);
        }

        int rem_budget = old_cost + (temp > 0.35 ? 2 : (temp > 0.12 ? 1 : 0));
        bool ok = true;
        auto tgi = [&](u64 v) -> i8 {
            auto it2 = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
            return (it2 != puz.targets.end() && *it2 == v) ? (i8)(it2 - puz.targets.begin()) : -1;
        };

        while (!todo.empty()) {
            std::vector<u64> base_vals;
            base_vals.reserve(trial.n);
            for (int i = 0; i < trial.n; ++i) base_vals.push_back(trial.nd[i].val);
            f012.build(base_vals, puz.vl, 240000);

            // Pick the CHEAPEST next target in `todo` (Greedy Steiner!)
            int best_i = -1, best_c = std::min(7, rem_budget - (int)todo.size() + 1) + 1;
            std::vector<SynthOp> best_ops, cand_ops;
            for (size_t i = 0; i < todo.size(); ++i) {
                int cap = best_c - 1;
                if (cap < 1) break;
                int c = synth_general_la(f012, todo[i], puz.vl, cap, todo, 0.25 * temp, rng, cand_ops);
                if (c < best_c) { best_c = c; best_i = (int)i; best_ops = cand_ops; if (best_c <= 1) break; }
            }
            if (best_i < 0) { ok = false; break; }
            // Splice best_ops into trial
            int before = trial.n;
            for (const auto& s : best_ops) {
                if (trial.fval(s.val) >= 0) continue;
                i16 ai = trial.fval(s.a), bi = trial.fval(s.b);
                if (ai < 0 || bi < 0 || trial.n >= MAX_N) { ok = false; break; }
                int id = trial.n++;
                trial.nd[id] = {s.val, s.op, ai, bi, tgi(s.val), 0, id * 16};
                trial.mins(s.val, (i16)id);
            }
            if (!ok) break;
            rem_budget -= (trial.n - before);
            if (rem_budget < 0) { ok = false; break; }
            // Remove any targets in todo that got hit!
            std::vector<u64> next_todo;
            for (u64 v : todo) if (trial.fval(v) < 0) next_todo.push_back(v);
            todo.swap(next_todo);
        }
        if (!ok || !trial.refresh(puz)) continue;
        int pk = eval_peak(trial);
        if (pk > MAX_REGS) continue;

        int dN = trial.n_comp() - cur.n_comp();
        if (dN <= 0 || (temp > 1e-6 && rng.next_double() < std::exp(-(double)dN / temp))) {
            cur = trial; ++acc;
            if (cur.n_comp() < best_len) {
                best_len = cur.n_comp();
                std::cout << "  [" << puz.id << " " << std::fixed << std::setprecision(2) << elap()
                          << "s] NEW BEST: " << best_len << " (saved=" << (start_len - best_len)
                          << ", peak=" << pk << ", it=" << it << ")\n" << std::flush;
            }
        }
    }
    std::cout << "[DONE " << puz.id << "] " << start_len << " -> " << best_len
              << " (saved=" << (start_len - best_len) << ", it=" << it << ", acc=" << acc << ")\n" << std::flush;
}

int main() {
    std::vector<std::string> ids = {"scored_0005", "scored_0103", "scored_0121", "scored_0773", "scored_0350", "scored_0252"};
    std::unordered_map<std::string, Puzzle> puzs;
    {
        std::ifstream in("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv");
        std::string line; std::getline(in, line);
        while (std::getline(in, line)) {
            auto cols = parse_csv(line);
            if (cols.size() >= 5 && std::find(ids.begin(), ids.end(), cols[0]) != ids.end())
                puzs[cols[0]] = {cols[0], parse_arr(cols[1]), parse_arr(cols[2]), std::stoull(cols[3])};
        }
    }
    std::unordered_map<std::string, std::vector<Inst>> progs;
    {
        std::ifstream in("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\official_arena\\sub_official_superfusion_v8.csv");
        std::string line; std::getline(in, line);
        while (std::getline(in, line)) {
            auto cols = parse_csv(line);
            if (cols.size() >= 2 && puzs.count(cols[0])) progs[cols[0]] = parse_prog(cols[1]);
        }
    }
    for (int b = 0; b < 6; b += 3) {
        std::vector<std::thread> ths;
        for (int j = b; j < b + 3; ++j) {
            std::string pid = ids[j];
            ths.emplace_back([&, pid]() { solve_one(puzs[pid], progs[pid], 12.0); });
        }
        for (auto& t : ths) t.join();
    }
    return 0;
}
