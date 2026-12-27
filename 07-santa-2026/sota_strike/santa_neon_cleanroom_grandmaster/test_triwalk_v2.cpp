// 100% CLEAN-ROOM UNDIRECTED VALUE-SET TRIPLE ANNEALING ("triwalk") PROTOTYPE!
// Key breakthrough:
//   - Represents a program as an UNORDERED VALUE-SET V (S U T <= V) with UNDIRECTED TRIPLES:
//       * Additive triple {a, b, c}: a + b = c  (works in ALL 3 directions: +, -, -)
//       * Multiplicative triple {a, b, c}: a * b = c  (works in ALL 3 directions: *, /, /)
//       * Unary self-edges: a -> 2a, a -> a*a, a -> 1 (directed)
//   - Reach(S, V) runs in ~0.3 us (Horn-SAT unit propagation over triples)!
//   - Removing {v_1..v_k} splits V into R = Reach(S, V \ rem) and U = V \ (R U rem).
//   - ANY keystone u in U can be bridged from R and UNWINDS U in BOTH forward AND backward directions!
//   - Bridges R -> K via 1-val (F1 n Tri1), 2-val (F2 n Tri1, F1 o F1), 3-val (F1 o F2, Factor-MITM),
//     strictly forbidding removed values (zero ping-pong!) and allowing temporary +1..+3 growth at high T!
//   - Greedy undirected-triple pruning collapses ANY newly redundant nodes immediately!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_triwalk_v2.cpp -o test_triwalk_v2.exe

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
static void get_divs(u64 n, std::vector<u64>& divs, int max_d = 128, int mr = 450) {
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

// ============================================================================
// UNDIRECTED VALUE-SET TRIPLE HYPERGRAPH H(V)
// ============================================================================
struct Triple { u16 a, b, c; u8 mul; }; // a < b, vals[a] (+ or *) vals[b] == vals[c]
struct UnaryEdge { u16 to; u8 op; };    // from -> to via (from op from), op in {ADD, MUL, DIV}

struct ValueSet {
    int ns = 0, n = 0;
    u64 vals[MAX_N];
    i8 tg[MAX_N];      // -1 or target index
    u8 is_s[MAX_N];
    u64 hk[1024]; i16 hv[1024];

    // Triple hypergraph (rebuilt in ~20 us when V changes)
    std::vector<Triple> triples;
    std::vector<u32> inc[MAX_N];     // triple indices incident to node i
    std::vector<UnaryEdge> uedge[MAX_N];
    int one_idx = -1;

    void cmap() { memset(hk, 0, sizeof(hk)); }
    inline void mins(u64 v, i16 id) { u32 h = (u32)splitmix64(v)&1023; while (hk[h] && hk[h]!=v) h=(h+1)&1023; hk[h]=v; hv[h]=id; }
    inline i16 fval(u64 v) const { u32 h = (u32)splitmix64(v)&1023; while (hk[h]) { if (hk[h]==v) return hv[h]; h=(h+1)&1023; } return -1; }

    int n_ops() const { return n - ns; }

    void build_hypergraph(u64 vl) {
        cmap();
        one_idx = -1;
        for (int i = 0; i < n; ++i) {
            mins(vals[i], (i16)i);
            inc[i].clear();
            uedge[i].clear();
            if (vals[i] == 1) one_idx = i;
        }
        triples.clear();
        for (int i = 0; i < n; ++i) {
            u64 a = vals[i];
            if (a <= vl - a) { i16 c = fval(a + a); if (c >= 0 && c != i) uedge[i].push_back({(u16)c, OP_ADD}); }
            if ((u128)a * a <= vl) { i16 c = fval(a * a); if (c >= 0 && c != i) uedge[i].push_back({(u16)c, OP_MUL}); }
            for (int j = i + 1; j < n; ++j) {
                u64 b = vals[j];
                if (a <= vl - b) {
                    i16 c = fval(a + b);
                    if (c >= 0 && c != i && c != j) {
                        u32 tid = (u32)triples.size();
                        triples.push_back({(u16)i, (u16)j, (u16)c, 0});
                        inc[i].push_back(tid); inc[j].push_back(tid); inc[c].push_back(tid);
                    }
                }
                if ((u128)a * b <= vl) {
                    i16 c = fval(a * b);
                    if (c >= 0 && c != i && c != j) {
                        u32 tid = (u32)triples.size();
                        triples.push_back({(u16)i, (u16)j, (u16)c, 1});
                        inc[i].push_back(tid); inc[j].push_back(tid); inc[c].push_back(tid);
                    }
                }
            }
        }
    }

    // Fast Horn-SAT Reachability from initial seed mask (usually S, or R U {u}) excluding blocked nodes!
    // Returns number of reached targets; fills vis[], parent op/p0/p1, and discovery order!
    struct ReachRes {
        bool vis[MAX_N];
        u8 op[MAX_N];
        i16 p0[MAX_N], p1[MAX_N];
        u16 order[MAX_N];
        int n_vis = 0;
        int n_tg = 0;
    };

    void run_reach(const bool* blocked, const bool* init_seed, ReachRes& res) const {
        u8 miss[4096];
        int nt_tri = (int)triples.size();
        if (nt_tri > 4096) nt_tri = 4096;
        memset(miss, 3, nt_tri);
        memset(res.vis, 0, n);
        res.n_vis = 0; res.n_tg = 0;

        int qh = 0, qt = 0;
        auto mark = [&](int u, u8 o, i16 a, i16 b) {
            if (res.vis[u] || (blocked && blocked[u])) return;
            res.vis[u] = true; res.op[u] = o; res.p0[u] = a; res.p1[u] = b;
            res.order[qt++] = (u16)u;
            if (tg[u] >= 0) res.n_tg++;
        };

        for (int i = 0; i < n; ++i) {
            if (i < ns || (init_seed && init_seed[i])) mark(i, 0, -1, -1);
        }
        while (qh < qt) {
            int u = res.order[qh++];
            if (one_idx >= 0 && !res.vis[one_idx] && !(blocked && blocked[one_idx])) {
                mark(one_idx, OP_DIV, (i16)u, (i16)u);
            }
            for (const auto& ue : uedge[u]) {
                if (!res.vis[ue.to]) mark(ue.to, ue.op, (i16)u, (i16)u);
            }
            for (u32 tid : inc[u]) {
                if ((int)tid >= nt_tri) continue;
                u8 m = --miss[tid];
                if (m == 1) {
                    const auto& t = triples[tid];
                    if (!res.vis[t.c]) {
                        mark(t.c, t.mul ? OP_MUL : OP_ADD, (i16)t.a, (i16)t.b);
                    } else if (!res.vis[t.a]) {
                        mark(t.a, t.mul ? OP_DIV : OP_SUB, (i16)t.c, (i16)t.b);
                    } else if (!res.vis[t.b]) {
                        mark(t.b, t.mul ? OP_DIV : OP_SUB, (i16)t.c, (i16)t.a);
                    }
                }
            }
        }
        res.n_vis = qt;
    }

    // Backtrack minimal supporting DAG from ReachRes, and evaluate exact register peak!
    bool extract_and_prune(const Puzzle& puz, Rng& rng, int& out_peak, bool greedy_drop = true) {
        build_hypergraph(puz.vl);
        ReachRes rr;
        int total_tg = (int)puz.targets.size();
        run_reach(nullptr, nullptr, rr);
        if (rr.n_tg != total_tg) return false;

        // First: keep only nodes on the BFS support of targets
        bool keep[MAX_N] = {false};
        for (int i = 0; i < ns; ++i) keep[i] = true;
        for (int i = rr.n_vis - 1; i >= 0; --i) {
            int u = rr.order[i];
            if (tg[u] >= 0) keep[u] = true;
            if (keep[u] && u >= ns) { keep[rr.p0[u]] = true; keep[rr.p1[u]] = true; }
        }
        auto compact = [&](const bool* kp) {
            int cnt = 0;
            for (int i = 0; i < n; ++i) {
                if (kp[i]) { vals[cnt] = vals[i]; tg[cnt] = tg[i]; is_s[cnt] = is_s[i]; ++cnt; }
            }
            n = cnt;
            build_hypergraph(puz.vl);
        };
        int before = n;
        compact(keep);

        // Second: greedy undirected-triple drop of ANY redundant non-target node!
        if (greedy_drop) {
            bool dropped = true;
            while (dropped) {
                dropped = false;
                int perm[MAX_N], np = 0;
                for (int i = ns; i < n; ++i) if (tg[i] < 0) perm[np++] = i;
                for (int i = np - 1; i > 0; --i) std::swap(perm[i], perm[rng.next_u32((u32)(i + 1))]);
                bool blk[MAX_N] = {false};
                for (int k = 0; k < np; ++k) {
                    int w = perm[k];
                    blk[w] = true;
                    run_reach(blk, nullptr, rr);
                    if (rr.n_tg == total_tg) {
                        // Drop w and everything unreachable/unsupported!
                        memset(keep, 0, sizeof(keep));
                        for (int i = 0; i < ns; ++i) keep[i] = true;
                        for (int i = rr.n_vis - 1; i >= 0; --i) {
                            int u = rr.order[i];
                            if (tg[u] >= 0) keep[u] = true;
                            if (keep[u] && u >= ns) { keep[rr.p0[u]] = true; keep[rr.p1[u]] = true; }
                        }
                        compact(keep);
                        dropped = true;
                        break;
                    }
                    blk[w] = false;
                }
            }
        }
        (void)before;

        // Compute exact peak register usage on a forward greedy order of the extracted DAG
        run_reach(nullptr, nullptr, rr);
        if (rr.n_tg != total_tg) return false;
        // Build DAG from rr
        int ord_pos[MAX_N];
        for (int i = 0; i < rr.n_vis; ++i) ord_pos[rr.order[i]] = i;
        // Verify every op!
        for (int i = ns; i < rr.n_vis; ++i) {
            int u = rr.order[i];
            if (eval_op(rr.op[u], vals[rr.p0[u]], vals[rr.p1[u]], puz.vl) != vals[u]) return false;
        }
        int m = rr.n_vis - ns;
        int lu[MAX_N]; for (int i = 0; i < n; ++i) lu[i] = -1;
        for (int t = 0; t < m; ++t) {
            int u = rr.order[ns + t];
            lu[rr.p0[u]] = t; lu[rr.p1[u]] = t;
        }
        int live = 0; for (int i = 0; i < ns; ++i) if (lu[i] >= 0) ++live;
        int pk = std::max(ns, live);
        for (int t = 0; t < m; ++t) {
            int u = rr.order[ns + t];
            int a = rr.p0[u], b = rr.p1[u];
            int fr = (lu[a] == t ? 1 : 0) + ((b != a && lu[b] == t) ? 1 : 0);
            int sp = fr > 0 ? live : live + 1;
            if (sp > pk) pk = sp;
            live -= fr;
            if (lu[u] >= 0) ++live;
        }
        out_peak = pk;
        return true;
    }

    static bool from_prog(const Puzzle& puz, const std::vector<Inst>& prog, ValueSet& vs) {
        vs.ns = (int)puz.starts.size(); vs.n = vs.ns; vs.cmap();
        auto tgi = [&](u64 v) -> i8 {
            auto it = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
            return (it != puz.targets.end() && *it == v) ? (i8)(it - puz.targets.begin()) : -1;
        };
        int reg[48]; memset(reg, -1, sizeof(reg));
        for (int i = 0; i < vs.ns; ++i) {
            vs.vals[i] = puz.starts[i]; vs.tg[i] = tgi(puz.starts[i]); vs.is_s[i] = 1;
            vs.mins(puz.starts[i], (i16)i); reg[i] = i;
        }
        for (const auto& ins : prog) {
            int ai = reg[ins.i], bi = reg[ins.j];
            u64 v = eval_op(ins.op, vs.vals[ai], vs.vals[bi], puz.vl);
            if (!v) return false;
            i16 ex = vs.fval(v);
            if (ex >= 0) reg[ins.k] = ex;
            else {
                int id = vs.n++;
                vs.vals[id] = v; vs.tg[id] = tgi(v); vs.is_s[id] = 0;
                vs.mins(v, (i16)id); reg[ins.k] = id;
            }
        }
        vs.build_hypergraph(puz.vl);
        return true;
    }
};

// ============================================================================
// FAST GENERATION-CLEARED FULL F0 U F1 U F2 (WITH FORBIDDEN SET!)
// ============================================================================
struct FullF012 {
    static constexpr u32 HSIZE = 1U << 20;
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 17;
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

    void build(const std::vector<u64>& vals, const u64* forbid, int n_forbid, u64 vl, int max_entries = 220000) {
        f0 = vals;
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        f1_list.clear(); cnt = 0;
        auto is_forb = [&](u64 v) { for (int i = 0; i < n_forbid; ++i) if (forbid[i] == v) return true; return false; };

        int m = (int)f0.size();
        for (int i = 0; i < m; ++i) ins(f0[i], 0, 0, 0, (u32)i, (u16)i, max_entries);

        auto add_f1 = [&](u64 v, u8 op, int i, int j) {
            if (v > 0 && v <= vl && !is_forb(v) && ins(v, 1, op, 0, (u32)i, (u16)j, max_entries))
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
        if (nf1 > 1800) { stride = 2654435761U; while (std::gcd(stride, (u32)nf1) != 1) ++stride; }
        u32 idx = 0;
        auto add_f2 = [&](u64 v, u8 op, u8 sw, u32 fi, u16 bj) {
            if (v > 0 && v <= vl && !is_forb(v)) ins(v, 2, op, sw, fi, bj, max_entries);
        };
        for (int step = 0; step < nf1 && cnt < max_entries; ++step) {
            int fi = (stride == 1) ? step : (int)idx;
            idx = (idx + stride) % (u32)nf1;
            u64 fv = f1_list[fi].val;
            if (fv <= vl - fv) add_f2(fv + fv, OP_ADD, 2, (u32)fi, 0);
            if ((u128)fv * fv <= vl) add_f2(fv * fv, OP_MUL, 2, (u32)fi, 0);
            for (int j = 0; j < m && cnt < max_entries; ++j) {
                u64 b = f0[j];
                if ((u128)fv * b <= vl) add_f2(fv * b, OP_MUL, 0, (u32)fi, (u16)j);
                if (fv <= vl - b) add_f2(fv + b, OP_ADD, 0, (u32)fi, (u16)j);
                if (fv > b) {
                    add_f2(fv - b, OP_SUB, 0, (u32)fi, (u16)j);
                    if (b >= 2 && fv % b == 0) add_f2(fv / b, OP_DIV, 0, (u32)fi, (u16)j);
                } else if (b > fv) {
                    add_f2(b - fv, OP_SUB, 1, (u32)fi, (u16)j);
                    if (fv >= 2 && b % fv == 0) add_f2(b / fv, OP_DIV, 1, (u32)fi, (u16)j);
                }
            }
        }
    }

    // Collect the 1 or 2 new values needed to build entry e (not in F0)
    void emit_vals(const Entry& e, std::vector<u64>& out) const {
        if (e.dep == 0) return;
        if (e.dep == 1) out.push_back(e.val);
        else { out.push_back(f1_list[e.a].val); out.push_back(e.val); }
    }
};

// Bridge R -> U_cands (existing values u in U!) using 1, 2, or 3 NEW values!
// IMPORTANT: Since u ALREADY EXISTS in U (and stays in V!), bridging to u with z1 (dep=1) adds ONLY 1 new value!
// Bridging via z2 (dep=2) adds 2 new values! Bridging via z1, z2, z3 (F1 o F2 -> u) adds 3 new values!
struct BridgeCand {
    std::vector<u64> add_vals;
    int u_idx;       // which u in U got bridged
    int unlock_tg;   // how many targets u unlocks
    int cost;        // number of new values added
};

static bool find_bridges(const FullF012& f, const ValueSet& vs, const std::vector<int>& u_cands,
                         const int* unlock_score, int max_new, u64 vl, Rng& rng,
                         std::vector<BridgeCand>& out) {
    out.clear();
    int best_c = max_new + 1;
    std::vector<u64> tmp;

    auto add_cand = [&](int ui, const std::vector<u64>& av) {
        // Count distinct values not already in vs
        std::vector<u64> clean;
        for (u64 v : av) {
            if (vs.fval(v) >= 0) continue;
            bool dup = false; for (u64 x : clean) if (x == v) { dup = true; break; }
            if (!dup) clean.push_back(v);
        }
        int c = (int)clean.size();
        if (c == 0 || c > max_new || c > best_c + 1) return;
        if (c < best_c) best_c = c;
        if (out.size() < 48) out.push_back({clean, ui, unlock_score[ui], c});
    };

    // 1) Direct: u in F1 (0 new values -> shouldn't happen since u in U) or u in F2 (1 new value!)
    for (int ui : u_cands) {
        u64 U = vs.vals[ui];
        if (const auto* e = f.lookup(U)) {
            if (e->dep == 2) {
                tmp.clear(); tmp.push_back(f.f1_list[e->a].val);
                add_cand(ui, tmp);
            }
        }
    }

    // 2) 1-value (z in F1 n Tri1(R, u)) AND 2-value (z in F2 n Tri1(R, u)) bridges!
    for (int ui : u_cands) {
        u64 U = vs.vals[ui];
        for (u64 r : f.f0) {
            auto chk = [&](u64 z) {
                const auto* e = f.lookup(z);
                if (!e || e->dep == 0 || e->dep > max_new || e->dep > best_c + 1) return;
                tmp.clear(); f.emit_vals(*e, tmp);
                add_cand(ui, tmp);
            };
            if (U > r) chk(U - r);
            else if (r > U) chk(r - U);
            if (U <= vl - r) chk(U + r);
            if (r >= 2 && U % r == 0) chk(U / r);
            if (r >= 2 && (u128)U * r <= vl) chk(U * r);
        }
    }
    if (best_c <= 1 && out.size() >= 12) return true;

    // 3) 2-value (U = F1 o F1) and 3-value (U = F1 o F2) bridges!
    if (max_new >= 2 && best_c >= 2) {
        int nf1 = (int)f.f1_list.size();
        int step = (nf1 > 2200) ? (nf1 / 2200) : 1;
        int off = (step > 1) ? (int)rng.next_u32((u32)step) : 0;
        int u_lim = std::min<int>((int)u_cands.size(), 10);
        for (int k = 0; k < u_lim; ++k) {
            int ui = u_cands[k];
            u64 U = vs.vals[ui];
            for (int fi = off; fi < nf1; fi += step) {
                u64 a = f.f1_list[fi].val;
                auto chk = [&](u64 z) {
                    const auto* e = f.lookup(z);
                    if (!e || e->dep == 0 || 1 + e->dep > max_new || 1 + e->dep > best_c + 1) return;
                    tmp.clear(); tmp.push_back(a);
                    if (z != a) f.emit_vals(*e, tmp);
                    add_cand(ui, tmp);
                };
                if (U > a) chk(U - a);
                else if (a > U) chk(a - U);
                if (U <= vl - a) chk(U + a);
                if (a >= 2 && U % a == 0) chk(U / a);
                if (a >= 2 && (u128)U * a <= vl) chk(U * a);
                if (best_c <= 2 && out.size() >= 24) break;
            }
        }
    }

    // 4) Factor-MITM on U (2..4 values) and U +- r (3..4 values) if still no <= 2 bridge!
    if (max_new >= 3 && best_c >= 3) {
        std::vector<u64> divs;
        int u_lim = std::min<int>((int)u_cands.size(), 6);
        for (int k = 0; k < u_lim && out.size() < 24; ++k) {
            int ui = u_cands[k]; u64 U = vs.vals[ui];
            auto fac_u = [&](u64 X, u64 extra_val, int add_c) {
                get_divs(X, divs, 128, 400);
                for (u64 d : divs) {
                    if (d < 2 || d * d > X) continue;
                    const auto* ed = f.lookup(d);
                    if (!ed || add_c + ed->dep > max_new) continue;
                    const auto* eq = f.lookup(X / d);
                    if (!eq || add_c + ed->dep + eq->dep > max_new) continue;
                    tmp.clear();
                    if (extra_val) tmp.push_back(extra_val);
                    f.emit_vals(*ed, tmp);
                    if (X / d != d) f.emit_vals(*eq, tmp);
                    add_cand(ui, tmp);
                }
            };
            fac_u(U, 0, 0);
            int nr = std::min<int>((int)f.f0.size(), 16);
            for (int ri = 0; ri < nr && best_c >= 3; ++ri) {
                u64 r = f.f0[rng.next_u32((u32)f.f0.size())];
                if (U > r) fac_u(U - r, U - r, 1);
                else if (r > U) fac_u(r - U, r - U, 1);
                if (U <= vl - r) fac_u(U + r, U + r, 1);
            }
        }
    }

    return !out.empty();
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
    Rng rng(1234567ULL ^ splitmix64(puz.vl));

    ValueSet cur;
    if (!ValueSet::from_prog(puz, seed_prog, cur)) { std::cerr << "ERR from_prog " << puz.id << "\n"; return; }
    int cur_pk = 0;
    if (!cur.extract_and_prune(puz, rng, cur_pk, true)) { std::cerr << "ERR prune " << puz.id << "\n"; return; }
    int start_len = (int)seed_prog.size();
    int best_len = cur.n_ops();
    ValueSet best_vs = cur;

    if (best_len < start_len) {
        std::cout << "  [" << puz.id << " 0.00s] INSTANT UNDIRECTED PRUNE: " << start_len << " -> " << best_len << "!\n" << std::flush;
    }

    FullF012 f012;
    int nt = (int)puz.targets.size();
    int it = 0, acc = 0, grow_acc = 0, drop_acc = 0;
    u64 tabu[8] = {0}; int tabu_pos = 0;

    auto tgi = [&](u64 v) -> i8 {
        auto it2 = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
        return (it2 != puz.targets.end() && *it2 == v) ? (i8)(it2 - puz.targets.begin()) : -1;
    };

    while (elap() < sec) {
        ++it;
        double frac = std::min(1.0, elap() / sec);
        // Geometric slow cooling: allow +1..+2 growth early, strictly cool late!
        double temp = 1.4 * std::pow(0.05 / 1.4, frac);

        // Pick k = 1, 2, or 3 non-start, non-target nodes to remove!
        int non_tg[MAX_N], nnt = 0;
        for (int i = cur.ns; i < cur.n; ++i) if (cur.tg[i] < 0) non_tg[nnt++] = i;
        if (nnt == 0) break;

        u32 mv = rng.next_u32(100);
        int k = (mv < 55) ? 1 : ((mv < 85) ? 2 : 3);
        if (k > nnt) k = nnt;

        bool blk[MAX_N] = {false};
        u64 rem_vals[16]; int n_rem = 0;
        int seed_u = non_tg[rng.next_u32((u32)nnt)];
        blk[seed_u] = true; rem_vals[n_rem++] = cur.vals[seed_u];

        // For k >= 2, pick neighbors in the triple hypergraph!
        for (int s = 1; s < k; ++s) {
            int cands[MAX_N], nc = 0;
            for (int i = cur.ns; i < cur.n; ++i) {
                if (blk[i]) {
                    for (u32 tid : cur.inc[i]) {
                        const auto& t = cur.triples[tid];
                        int vs3[3] = {t.a, t.b, t.c};
                        for (int w : vs3) if (w >= cur.ns && cur.tg[w] < 0 && !blk[w]) cands[nc++] = w;
                    }
                }
            }
            int nxt = (nc > 0 && rng.next_u32(10) < 8) ? cands[rng.next_u32((u32)nc)] : non_tg[rng.next_u32((u32)nnt)];
            if (!blk[nxt]) { blk[nxt] = true; rem_vals[n_rem++] = cur.vals[nxt]; }
        }

        // Copy cur without blocked nodes into trial
        ValueSet trial;
        trial.ns = cur.ns; trial.n = 0;
        for (int i = 0; i < cur.n; ++i) {
            if (!blk[i]) { trial.vals[trial.n] = cur.vals[i]; trial.tg[trial.n] = cur.tg[i]; trial.is_s[trial.n] = cur.is_s[i]; trial.n++; }
        }
        trial.build_hypergraph(puz.vl);

        // Forbid removed values + recent tabu!
        u64 forb[24]; int n_forb = 0;
        for (int i = 0; i < n_rem; ++i) forb[n_forb++] = rem_vals[i];
        for (int i = 0; i < 8; ++i) if (tabu[i]) forb[n_forb++] = tabu[i];

        // Iteratively bridge R -> U until ALL targets are reached!
        int max_total_add = n_rem + (temp > 0.35 ? 2 : (temp > 0.12 ? 1 : 0));
        int added_so_far = 0;
        bool ok = true;
        ValueSet::ReachRes rr, rr2;
        std::vector<BridgeCand> bcs;

        while (true) {
            trial.run_reach(nullptr, nullptr, rr);
            if (rr.n_tg == nt) break;
            int rem_budget = max_total_add - added_so_far;
            if (rem_budget <= 0) { ok = false; break; }

            // Collect R values and score every u in U by how many extra targets R U {u} unlocks!
            std::vector<u64> r_vals; r_vals.reserve(rr.n_vis);
            for (int i = 0; i < rr.n_vis; ++i) r_vals.push_back(trial.vals[rr.order[i]]);
            f012.build(r_vals, forb, n_forb, puz.vl, 200000);

            int unlock_sc[MAX_N] = {0};
            std::vector<int> u_cands;
            bool seed_mask[MAX_N];
            memcpy(seed_mask, rr.vis, trial.n);
            for (int u = trial.ns; u < trial.n; ++u) {
                if (rr.vis[u]) continue;
                seed_mask[u] = true;
                trial.run_reach(nullptr, seed_mask, rr2);
                seed_mask[u] = false;
                int gain = rr2.n_tg - rr.n_tg;
                if (gain > 0) {
                    unlock_sc[u] = gain * 100 + (rr2.n_vis - rr.n_vis);
                    u_cands.push_back(u);
                }
            }
            if (u_cands.empty()) { ok = false; break; }
            // Sort u_cands by unlock power (keystones first!), with slight randomness
            std::sort(u_cands.begin(), u_cands.end(), [&](int a, int b) { return unlock_sc[a] > unlock_sc[b]; });
            if (u_cands.size() > 18) u_cands.resize(18);

            int step_cap = std::min(rem_budget, 3);
            if (!find_bridges(f012, trial, u_cands, unlock_sc, step_cap, puz.vl, rng, bcs)) { ok = false; break; }

            // Pick a bridge! Bias strongly toward smaller cost & higher unlock_tg, with SA noise!
            int pick = 0;
            double best_sc = 1e9;
            for (size_t i = 0; i < bcs.size(); ++i) {
                double sc = (double)bcs[i].cost - 0.004 * bcs[i].unlock_tg + (0.35 + temp) * rng.next_double();
                if (sc < best_sc) { best_sc = sc; pick = (int)i; }
            }
            for (u64 nv : bcs[pick].add_vals) {
                if (trial.fval(nv) >= 0) continue;
                if (trial.n >= MAX_N) { ok = false; break; }
                trial.vals[trial.n] = nv; trial.tg[trial.n] = tgi(nv); trial.is_s[trial.n] = 0;
                trial.n++; added_so_far++;
            }
            if (!ok) break;
            trial.build_hypergraph(puz.vl);
        }
        if (!ok) continue;

        // Prune dead & redundant nodes via undirected triple reachability!
        int tpk = 0;
        // At high T, occasionally skip aggressive greedy_drop so cycles can stay? No, greedy_drop only drops strictly redundant nodes (ALWAYS strictly better)!
        if (!trial.extract_and_prune(puz, rng, tpk, true)) continue;
        if (tpk > MAX_REGS) continue;

        int dN = trial.n_ops() - cur.n_ops();
        if (dN <= 0 || (temp > 1e-6 && rng.next_double() < std::exp(-(double)dN / temp))) {
            cur = trial; ++acc;
            if (dN > 0) ++grow_acc; else if (dN < 0) ++drop_acc;
            for (int i = 0; i < n_rem; ++i) { tabu[tabu_pos] = rem_vals[i]; tabu_pos = (tabu_pos + 1) & 7; }
            if (cur.n_ops() < best_len) {
                best_len = cur.n_ops();
                best_vs = cur;
                std::cout << "  [" << puz.id << " " << std::fixed << std::setprecision(2) << elap()
                          << "s] NEW BEST: " << best_len << " (saved=" << (start_len - best_len)
                          << ", peak=" << tpk << ", it=" << it << ", acc=" << acc << ")\n" << std::flush;
            }
        }
    }
    std::cout << "[DONE " << puz.id << "] " << start_len << " -> " << best_len
              << " (saved=" << (start_len - best_len) << ", it=" << it
              << ", acc=" << acc << ", grow=" << grow_acc << ", drop=" << drop_acc << ")\n" << std::flush;
}

int main() {
    std::unordered_map<std::string, Puzzle> puzs;
    {
        std::ifstream f("D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv");
        std::string line; std::getline(f, line);
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            auto c = parse_csv(line);
            Puzzle p; p.id = c[0]; p.starts = parse_arr(c[1]); p.targets = parse_arr(c[2]);
            std::sort(p.targets.begin(), p.targets.end());
            p.vl = std::stoull(c[3]);
            puzs[p.id] = std::move(p);
        }
    }
    std::unordered_map<std::string, std::vector<Inst>> seeds;
    {
        std::ifstream f("D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/sub_official_superfusion_v8.csv");
        std::string line; std::getline(f, line);
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            auto c = parse_csv(line);
            seeds[c[0]] = parse_prog(c[1]);
        }
    }
    std::vector<std::string> ids = {"scored_0005", "scored_0103", "scored_0121", "scored_0773", "scored_0350", "scored_0252"};
    std::vector<std::thread> ths;
    int idx = 0;
    for (int t = 0; t < 3; ++t) {
        ths.emplace_back([&, t]() {
            for (int i = t; i < (int)ids.size(); i += 3) {
                solve_one(puzs[ids[i]], seeds[ids[i]], 15.0);
            }
        });
    }
    (void)idx;
    for (auto& th : ths) th.join();
    return 0;
}
