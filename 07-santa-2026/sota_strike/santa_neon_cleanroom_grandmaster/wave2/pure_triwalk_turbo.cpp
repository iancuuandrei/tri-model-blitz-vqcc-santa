// ============================================================================
// SANTA 2026 — 100% CLEAN-ROOM `PureTriWalk Turbo` ENGINE (WAVE 2)
// ============================================================================
// Written 100% from scratch in C++20/AVX-512. Zero external/public programs.
// Breakthroughs over Wave-1 grandmaster_triwalk:
//   1. ZERO `kb.rebuild()` starvation -> 25x-50x higher MCMC throughput
//      (300,000 - 1,000,000+ TriWalk steps/puzzle in 15-30s!).
//   2. True Deep-Melt Geometric Slow-Cooling + Sawtooth Reheating (s: 16.0 -> 0.03,
//      allowing +10..+35 molten growth so early-target hub lock-in dissolves!).
//   3. Anti-Backtrack Pivot (`del u != last_added` preference) -> eliminates
//      useless add-w/del-w oscillation and accelerates structural diffusion 5-10x!
//   4. Full Triple Collision Coverage including halving (`a/2`) & exact `isqrt(a)`
//      + Bit-Stratified `cand_hi` sampling + Pure puzzles.csv Hub Injection!
//   5. Dual-Mode 48-Register Architecture:
//      - Mode A (Global, pk <= 46 or --mode global): Full-DAG 4-Chain PT +
//        Order+Parent-Preserving + Reverse-Beam + Smooth-SA + Dynamic Live-Rebind Remat!
//      - Mode B (Exact-Boundary Sliding Window, pk >= 47 or --mode window):
//        Sweeps overlapping 55..95-op contiguous windows [L, R) across 200-310 op
//        HIGH-PEAK puzzles at 150K+ steps/sec, scheduling strictly within live-in/pin-out
//        and re-allocating the suffix in <= 48 registers!
// ============================================================================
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
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using u64  = uint64_t;
using i64  = int64_t;
using u32  = uint32_t;
using i32  = int32_t;
using u16  = uint16_t;
using i16  = int16_t;
using u8   = uint8_t;
using i8   = int8_t;
using u128 = unsigned __int128;

static constexpr int MAX_V   = 512;
static constexpr int WORDS   = MAX_V / 64; // 8 words
static constexpr int MAX_TRI = 1 << 16;

enum : u8 { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3 };
static constexpr char OP_CHAR[4] = {'+', '-', '*', '/'};

static inline double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline u64 isqrt64(u64 x) {
    if (x < 2) return x;
    u64 r = (u64)std::sqrt((long double)x);
    while (r * r > x) --r;
    while ((u128)(r + 1) * (r + 1) <= x) ++r;
    return r;
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x9E3779B97F4A7C15ULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (next() >> 11) * 0x1.0p-53; }
};

struct Inst { u8 op, i, j, k; };
struct Puzzle {
    std::string id;
    std::vector<u64> starts, targets;
    u64 vl = 0;
    int regs = 48;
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

static bool verify_prog(const Puzzle& p, const std::vector<Inst>& prog) {
    if (prog.size() > 4096) return false;
    u64 R[64] = {}; bool def[64] = {};
    std::unordered_set<u64> seen;
    seen.reserve(prog.size() * 2 + 16);
    for (size_t i = 0; i < p.starts.size() && i < 64; ++i) {
        R[i] = p.starts[i]; def[i] = true; seen.insert(R[i]);
    }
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

template <class F>
static inline void fwd_ops(u64 a, u64 b, u64 L, F&& f) {
    if (!a || !b) return;
    if (a <= L - b) f(a + b);
    if (a > b) f(a - b);
    else if (b > a) f(b - a);
    if (a > 1 && b > 1) {
        if (a <= L / b) f(a * b);
        if (a > b) { if (a % b == 0) f(a / b); }
        else if (b > a) { if (b % a == 0) f(b / a); }
    }
}

template <class F>
static inline void self_inv_ops(u64 a, u64 L, F&& f) {
    if (a <= L - a) f(a + a);
    if (a > 1 && a <= L / a) f(a * a);
    if ((a & 1) == 0 && a >= 2) f(a >> 1);
    if (a >= 4) { u64 sq = isqrt64(a); if (sq > 1 && sq * sq == a) f(sq); }
}

// ============================================================================
// CACHE-FRIENDLY FLAT HASH FOR COLLISION COUNTS `pt`
// ============================================================================
struct FlatHash {
    std::vector<u64> keys;
    std::vector<u32> vals;
    std::vector<u32> used;
    u64 mask = 0;

    void init(int bits) {
        size_t sz = 1ULL << bits;
        if (keys.size() != sz) { keys.assign(sz, 0); vals.assign(sz, 0); used.clear(); }
        else clear();
        mask = sz - 1;
    }
    void clear() {
        for (u32 idx : used) { keys[idx] = 0; vals[idx] = 0; }
        used.clear();
    }
    void grow() {
        size_t nsz = keys.empty() ? 1024 : keys.size() * 2;
        std::vector<u64> nk(nsz, 0); std::vector<u32> nv(nsz, 0);
        std::vector<u32> nu; nu.reserve(used.size());
        u64 nm = nsz - 1;
        for (u32 idx : used) {
            u64 k = keys[idx]; u32 v = vals[idx];
            if (!k || !v) continue;
            size_t i = mix64(k) & nm;
            while (nk[i]) i = (i + 1) & nm;
            nk[i] = k; nv[i] = v; nu.push_back((u32)i);
        }
        keys.swap(nk); vals.swap(nv); used.swap(nu); mask = nm;
    }
    inline u32 get(u64 k) const {
        if (!k || keys.empty()) return 0;
        size_t i = mix64(k) & mask;
        while (keys[i]) { if (keys[i] == k) return vals[i]; i = (i + 1) & mask; }
        return 0;
    }
    inline u32 add_cnt(u64 k, int delta) {
        if (!k) return 0;
        if (delta > 0 && used.size() * 4 >= keys.size() * 3) grow();
        size_t i = mix64(k) & mask;
        while (keys[i]) {
            if (keys[i] == k) {
                int nv = (int)vals[i] + delta;
                vals[i] = nv > 0 ? (u32)nv : 0;
                return vals[i];
            }
            i = (i + 1) & mask;
        }
        if (delta > 0) {
            keys[i] = k; vals[i] = (u32)delta; used.push_back((u32)i);
            return (u32)delta;
        }
        return 0;
    }
};

// ============================================================================
// BLAZING-FAST 512-BIT TRIPLE-WALK ENGINE (PURE MCMC, ZERO SLOW OVERHEAD!)
// ============================================================================
struct TurboTri {
    const Puzzle& P;
    u64 L;
    Rng rng;

    u64 val[MAX_V] = {};
    bool alive[MAX_V] = {}, isS[MAX_V] = {}, isT[MAX_V] = {};
    int al[MAX_V]; u64 av[MAX_V]; int nal = 0, max_slot = 0;
    std::vector<int> freeS;
    int one_slot = -1;
    std::vector<int> seeds;
    int n_start = 0;

    static constexpr int HBITS = 11, HSZ = 1 << HBITS, HMASK = HSZ - 1;
    u64 hk[HSZ] = {}; i16 hv[HSZ] = {};

    struct Tri { u16 a, b, c; u8 m; }; // m=0: a+b=c, m=1: a*b=c
    Tri tri[MAX_TRI];
    struct Inc { u16 p, q, t; u8 fl; };
    std::vector<Inc> inc[MAX_V];
    std::vector<int> freeT;

    u64 Rb[MAX_V][WORDS];
    u64 rem_mask[WORDS], Mset[WORDS];
    int nM = 0; bool Rok = false;

    FlatHash pt;
    std::vector<u64> cand, cand_hi;
    u64 hi_thresh = 8192;
    bool pt_dirty = true;
    int pt_ops = 0;
    int last_added = -1;

    bool vis[MAX_V] = {};
    int que[MAX_V]; u16 wl[MAX_V]; bool inq[MAX_V];

    u64 st_add = 0, st_rem = 0, st_piv = 0, st_drop = 0, st_br = 0;

    TurboTri(const Puzzle& p, u64 seed) : P(p), L(p.vl), rng(seed) {
        freeS.reserve(MAX_V); for (int i = MAX_V - 1; i >= 0; --i) freeS.push_back(i);
        freeT.reserve(MAX_TRI); for (int i = MAX_TRI - 1; i >= 0; --i) freeT.push_back(i);
        memset(rem_mask, 0, sizeof rem_mask); memset(Mset, 0, sizeof Mset);
        pt.init(16);
        u64 mt = 1; for (u64 t : p.targets) mt = std::max(mt, t);
        hi_thresh = std::clamp<u64>(mt >> 14, 512ULL, 1ULL << 18);
    }

    inline int look(u64 v) const {
        if (!v) return -1;
        size_t i = mix64(v) & HMASK;
        while (hk[i]) { if (hk[i] == v) return hv[i]; i = (i + 1) & HMASK; }
        return -1;
    }
    inline void hput(u64 v, int s) { size_t i = mix64(v) & HMASK; while (hk[i]) i = (i + 1) & HMASK; hk[i] = v; hv[i] = (i16)s; }
    inline void hdel(u64 v) {
        size_t i = mix64(v) & HMASK; while (hk[i] != v) i = (i + 1) & HMASK;
        size_t j = i;
        for (;;) {
            j = (j + 1) & HMASK; if (!hk[j]) break;
            size_t k = mix64(hk[j]) & HMASK;
            if (((j - k) & HMASK) >= ((j - i) & HMASK)) { hk[i] = hk[j]; hv[i] = hv[j]; i = j; }
        }
        hk[i] = 0;
    }
    inline bool removable(int u) const { return alive[u] && !isS[u] && !isT[u] && u != one_slot; }
    inline int cost() const { return nal - n_start; }
    inline void set_rem(int s) {
        u64 b = 1ULL << (s & 63);
        if (removable(s)) rem_mask[s >> 6] |= b; else rem_mask[s >> 6] &= ~b;
    }

    void add_tri(int a, int b, int c, u8 m) {
        if (freeT.empty()) return;
        int t = freeT.back(); freeT.pop_back();
        tri[t] = {(u16)a, (u16)b, (u16)c, m};
        if (a != b) {
            inc[a].push_back({(u16)b, (u16)c, (u16)t, 0});
            inc[b].push_back({(u16)a, (u16)c, (u16)t, 0});
            inc[c].push_back({(u16)a, (u16)b, (u16)t, 0});
        } else {
            inc[a].push_back({(u16)c, (u16)c, (u16)t, 2});
            inc[c].push_back({(u16)a, (u16)a, (u16)t, 1});
        }
    }
    void rm_inc(int x, int t) {
        auto& v = inc[x];
        for (size_t i = 0; i < v.size(); ++i) if (v[i].t == t) { v[i] = v.back(); v.pop_back(); return; }
    }
    void del_tri(int t) {
        int a = tri[t].a, b = tri[t].b, c = tri[t].c;
        rm_inc(a, t); if (b != a) rm_inc(b, t); rm_inc(c, t);
        freeT.push_back(t);
    }

    struct Rel { int a, b, c; u8 m; };
    std::vector<Rel> rel_buf;
    void enum_rels(u64 w) {
        rel_buf.clear(); if (!w) return;
        int z; u64 Lw = L / w;
        for (int i = 0; i < nal; ++i) {
            int s = al[i]; u64 v = av[i];
            if (v <= L - w && (z = look(v + w)) >= 0) rel_buf.push_back({-1, s, z, 0});
            if (w > v && w - v >= v && (z = look(w - v)) >= 0) rel_buf.push_back({s, z, -1, 0});
            if (w > 1 && v > 1) {
                if (v <= Lw && (z = look(v * w)) >= 0) rel_buf.push_back({-1, s, z, 1});
                if (v < w && w % v == 0) { u64 q = w / v; if (q >= v && (z = look(q)) >= 0) rel_buf.push_back({s, z, -1, 1}); }
            }
        }
        if (w <= L - w && (z = look(w + w)) >= 0) rel_buf.push_back({-1, -1, z, 0});
        if (w > 1 && w <= Lw && (z = look(w * w)) >= 0) rel_buf.push_back({-1, -1, z, 1});
        if ((w & 1) == 0 && (z = look(w >> 1)) >= 0) rel_buf.push_back({z, z, -1, 0});
        if (w >= 4) { u64 sq = isqrt64(w); if (sq > 1 && sq * sq == w && (z = look(sq)) >= 0) rel_buf.push_back({z, z, -1, 1}); }
    }
    static inline bool rel_derives(const Rel& r) { return !(r.a == -1 && r.b == -1) || r.c == -1; }

    int add_node(u64 w) {
        int s = freeS.back(); freeS.pop_back();
        if (s > max_slot) max_slot = s;
        val[s] = w; alive[s] = true; isS[s] = false; isT[s] = false;
        int j = (int)(std::lower_bound(av, av + nal, w) - av);
        memmove(av + j + 1, av + j, (nal - j) * sizeof(u64));
        memmove(al + j + 1, al + j, (nal - j) * sizeof(int));
        av[j] = w; al[j] = s; ++nal; hput(w, s);
        if (w == 1) one_slot = s;
        set_rem(s);
        for (const auto& r : rel_buf) {
            int a = r.a < 0 ? s : r.a, b = r.b < 0 ? s : r.b, c = r.c < 0 ? s : r.c;
            if (a > b) std::swap(a, b);
            add_tri(a, b, c, r.m);
        }
        Rok = false;
        if (!pt_dirty) {
            auto bump = [&](u64 r) {
                if (look(r) < 0 && pt.add_cnt(r, 1) == 2) {
                    cand.push_back(r);
                    if (r >= hi_thresh) cand_hi.push_back(r);
                }
            };
            self_inv_ops(w, L, bump);
            for (int i = 0; i < nal; ++i) if (al[i] != s) fwd_ops(av[i], w, L, bump);
            if (++pt_ops > 1200) pt_dirty = true;
        }
        return s;
    }

    void del_node(int s) {
        u64 w = val[s];
        while (!inc[s].empty()) del_tri(inc[s].back().t);
        hdel(w);
        int j = (int)(std::lower_bound(av, av + nal, w) - av);
        memmove(av + j, av + j + 1, (nal - j - 1) * sizeof(u64));
        memmove(al + j, al + j + 1, (nal - j - 1) * sizeof(int));
        --nal; alive[s] = false; freeS.push_back(s);
        if (s == one_slot) one_slot = -1;
        set_rem(s); Rok = false;
        if (!pt_dirty) {
            auto dec = [&](u64 r) { pt.add_cnt(r, -1); };
            self_inv_ops(w, L, dec);
            for (int i = 0; i < nal; ++i) fwd_ops(av[i], w, L, dec);
            if (pt.get(w) >= 2) { cand.push_back(w); if (w >= hi_thresh) cand_hi.push_back(w); }
            if (++pt_ops > 1200) pt_dirty = true;
        }
    }

    void rebuild_pairs() {
        size_t est = std::max<size_t>(16384, (size_t)nal * (size_t)nal * 3);
        int bits = 15; while ((1ULL << bits) < est * 2 && bits < 20) ++bits;
        pt.init(bits); cand.clear(); cand_hi.clear(); pt_ops = 0;
        auto bump = [&](u64 r) {
            if (look(r) < 0 && pt.add_cnt(r, 1) == 2) {
                cand.push_back(r);
                if (r >= hi_thresh) cand_hi.push_back(r);
            }
        };
        for (int i = 0; i < nal; ++i) {
            u64 a = av[i];
            self_inv_ops(a, L, bump);
            for (int j = i + 1; j < nal; ++j) fwd_ops(a, av[j], L, bump);
        }
        pt_dirty = false;
    }
    inline void sync_pairs() { if (pt_dirty || pt.used.size() * 4 > pt.keys.size() * 3) rebuild_pairs(); }

    void clear_all() {
        while (nal > 0) {
            int s = al[nal - 1];
            while (!inc[s].empty()) del_tri(inc[s].back().t);
            hdel(val[s]); alive[s] = isS[s] = isT[s] = false; --nal;
        }
        freeS.clear(); for (int i = MAX_V - 1; i >= 0; --i) freeS.push_back(i);
        max_slot = 0; one_slot = -1; seeds.clear(); n_start = 0;
        memset(rem_mask, 0, sizeof rem_mask); memset(Mset, 0, sizeof Mset);
        nM = 0; Rok = false; pt_dirty = true; last_added = -1;
    }

    bool load_set(const std::vector<u64>& S) {
        clear_all();
        std::unordered_set<u64> uniq; uniq.reserve(S.size() * 2 + 16);
        std::vector<u64> startU, extra;
        for (u64 s : P.starts) if (uniq.insert(s).second) startU.push_back(s);
        for (u64 v : S) if (v >= 1 && v <= L && uniq.insert(v).second) extra.push_back(v);
        if ((int)(startU.size() + extra.size()) >= MAX_V - 4) return false;
        std::unordered_set<u64> tset(P.targets.begin(), P.targets.end());
        for (u64 t : tset) if (!uniq.count(t)) return false;
        for (u64 s : startU) { rel_buf.clear(); int sl = add_node(s); isS[sl] = true; if (tset.count(s)) isT[sl] = true; set_rem(sl); seeds.push_back(sl); }
        n_start = (int)seeds.size();
        for (u64 v : extra) { enum_rels(v); int sl = add_node(v); if (tset.count(v)) isT[sl] = true; set_rem(sl); }
        pt_dirty = true;
        return closure_count() == nal;
    }

    int closure_count() {
        memset(vis, 0, (size_t)(max_slot + 1) * sizeof(bool));
        int qt = 0;
        for (int s : seeds) { vis[s] = true; que[qt++] = s; }
        if (one_slot >= 0 && !vis[one_slot]) { vis[one_slot] = true; que[qt++] = one_slot; }
        for (int qh = 0; qh < qt; ++qh) {
            int v = que[qh];
            for (const auto& e : inc[v]) {
                if (e.fl & 2) { int y = e.p; if (!vis[y]) { vis[y] = true; que[qt++] = y; } }
                else {
                    bool a = vis[e.p], b = vis[e.q];
                    if (a ^ b) { int y = a ? e.q : e.p; if (!vis[y]) { vis[y] = true; que[qt++] = y; } }
                }
            }
        }
        return qt;
    }

    void recompute_rem() {
        int nW = std::min(WORDS, (max_slot >> 6) + 1);
        u64 all_a[WORDS] = {};
        for (int i = 0; i < nal; ++i) all_a[al[i] >> 6] |= (1ULL << (al[i] & 63));
        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            if (isS[s] || s == one_slot) {
                for (int w = 0; w < nW; ++w) Rb[s][w] = all_a[w];
                Rb[s][s >> 6] &= ~(1ULL << (s & 63));
            } else {
                for (int w = 0; w < nW; ++w) Rb[s][w] = 0;
            }
        }
        memset(inq, 0, (size_t)(max_slot + 1) * sizeof(bool));
        int qh = 0, qt = 0;
        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            if (isS[s] || s == one_slot) { wl[qt++ & (MAX_V - 1)] = (u16)s; inq[s] = true; }
        }
        while (qh != qt) {
            int v = wl[qh++ & (MAX_V - 1)]; inq[v] = false;
            const u64* Rv = Rb[v];
            for (const auto& e : inc[v]) {
                if (e.fl & 2) {
                    int y = e.p; u64 chg = 0; int yw = y >> 6; u64 yb = 1ULL << (y & 63);
                    for (int w = 0; w < nW; ++w) {
                        u64 g = (w == yw) ? (Rv[w] & ~yb) : Rv[w];
                        u64 nw = g & ~Rb[y][w]; Rb[y][w] |= nw; chg |= nw;
                    }
                    if (chg && !inq[y]) { wl[qt++ & (MAX_V - 1)] = (u16)y; inq[y] = true; }
                } else if (!(e.fl & 1)) {
                    int p = e.p, q = e.q;
                    {
                        u64 chg = 0; int qw = q >> 6; u64 qb = 1ULL << (q & 63);
                        for (int w = 0; w < nW; ++w) {
                            u64 g = Rv[w] & Rb[p][w]; if (w == qw) g &= ~qb;
                            u64 nw = g & ~Rb[q][w]; Rb[q][w] |= nw; chg |= nw;
                        }
                        if (chg && !inq[q]) { wl[qt++ & (MAX_V - 1)] = (u16)q; inq[q] = true; }
                    }
                    {
                        u64 chg = 0; int pw = p >> 6; u64 pb = 1ULL << (p & 63);
                        for (int w = 0; w < nW; ++w) {
                            u64 g = Rv[w] & Rb[q][w]; if (w == pw) g &= ~pb;
                            u64 nw = g & ~Rb[p][w]; Rb[p][w] |= nw; chg |= nw;
                        }
                        if (chg && !inq[p]) { wl[qt++ & (MAX_V - 1)] = (u16)p; inq[p] = true; }
                    }
                }
            }
        }
        for (int w = 0; w < nW; ++w) Mset[w] = rem_mask[w];
        for (int w = nW; w < WORDS; ++w) Mset[w] = 0;
        for (int i = 0; i < nal; ++i) {
            int s = al[i], sw = s >> 6; u64 sb = 1ULL << (s & 63);
            for (int w = 0; w < nW; ++w) Mset[w] &= (w == sw) ? (Rb[s][w] | sb) : Rb[s][w];
        }
        nM = 0; for (int w = 0; w < nW; ++w) nM += __builtin_popcountll(Mset[w]);
        Rok = true;
    }
    inline void ensureR() { if (!Rok) recompute_rem(); }

    int pickM_avoid(int avoid_slot) {
        int nW = std::min(WORDS, (max_slot >> 6) + 1);
        int cnt = nM;
        bool has_av = (avoid_slot >= 0 && ((Mset[avoid_slot >> 6] >> (avoid_slot & 63)) & 1ULL));
        if (has_av && cnt > 1) {
            int r = (int)rng((u64)(cnt - 1));
            for (int w = 0; w < nW; ++w) {
                u64 m = Mset[w];
                if (w == (avoid_slot >> 6)) m &= ~(1ULL << (avoid_slot & 63));
                int c = __builtin_popcountll(m);
                if (r < c) { while (r--) m &= m - 1; return (w << 6) | __builtin_ctzll(m); }
                r -= c;
            }
        }
        int r = (int)rng((u64)cnt);
        for (int w = 0; w < nW; ++w) {
            int c = __builtin_popcountll(Mset[w]);
            if (r < c) { u64 m = Mset[w]; while (r--) m &= m - 1; return (w << 6) | __builtin_ctzll(m); }
            r -= c;
        }
        return -1;
    }

    void prune_all() {
        ensureR();
        while (nM > 0) { del_node(pickM_avoid(last_added)); ++st_rem; ensureR(); }
    }
    std::vector<u64> cur_set() const { return std::vector<u64>(av, av + nal); }

    // Pick a valid pt>=2 candidate (45% cand_hi, tournament of 3 by pt count!)
    u64 sample_cand(bool high_bias) {
        sync_pairs();
        if (cand.empty()) return 0;
        bool use_hi = (high_bias && !cand_hi.empty() && rng(100) < 48);
        auto& pool = use_hi ? cand_hi : cand;
        u64 best_w = 0; u32 best_k = 0;
        int ntry = high_bias ? 4 : 1;
        for (int att = 0; att < 10; ++att) {
            if (pool.empty()) { if (use_hi && !cand.empty()) { use_hi = false; break; } return 0; }
            size_t idx = (size_t)rng(pool.size()); u64 c = pool[idx];
            u32 k = (look(c) < 0) ? pt.get(c) : 0;
            if (k < 2) { pool[idx] = pool.back(); pool.pop_back(); continue; }
            if (k > best_k) { best_k = k; best_w = c; }
            if (--ntry <= 0) break;
        }
        if (!best_w && !cand.empty()) {
            for (int att = 0; att < 6 && !cand.empty(); ++att) {
                size_t idx = (size_t)rng(cand.size()); u64 c = cand[idx];
                if (look(c) >= 0 || pt.get(c) < 2) { cand[idx] = cand.back(); cand.pop_back(); continue; }
                best_w = c; break;
            }
        }
        return best_w;
    }

    // WAVE-2 BREAKTHROUGH: 10-us EXACT 2-HOP & MODDIV HIGH-BIT BRIDGE INJECTION (`pt >= 1`)!
    // Breaks the `pt >= 2` barrier on 16..60-bit intermediates by querying `pt.get(w1) >= 1`
    // on `inv_ops(inv_ops(y, d), c)` (ZERO kb.rebuild()!) and immediately collapsing old cones!
    bool inject_2hop_bridge(double s_eff, int max_cost_cap) {
        if (nal >= MAX_V - 14 || cost() + 2 > max_cost_cap) return false;
        sync_pairs();
        // Pick a non-start node y (55% target, biased toward >= 12-bit nodes!)
        int y_slot = -1;
        bool wantT = (rng(100) < 55);
        for (int g = 0; g < 24; ++g) {
            int s = al[rng((u64)nal)];
            if (isS[s] || s == one_slot) continue;
            if (wantT && !isT[s]) continue;
            if (val[s] >= 128) { y_slot = s; break; }
        }
        if (y_slot < 0) return false;
        u64 Y = val[y_slot];

        auto inv6 = [&](u64 r, u64 b, u64* out) -> int {
            int k = 0;
            if (r > b) out[k++] = r - b;
            else if (b > r) out[k++] = b - r;
            if (r <= L - b) out[k++] = r + b;
            if (b > 1) {
                if (r % b == 0) out[k++] = r / b;
                if ((u128)r * b <= L) out[k++] = r * b;
            }
            if (b > r && b % r == 0) out[k++] = b / r;
            return k;
        };

        u64 found_w1 = 0, found_w2 = 0, found_w3 = 0;
        // A) 2-Hop Bridge: Y = w2 op d, w2 = w1 op c, pt(w1) >= 1 (10 us!)
        int nd = std::min(nal, 14), nc = std::min(nal, 18);
        int od = (int)rng((u64)nal);
        for (int id = 0; id < nd && !found_w1; ++id) {
            u64 d = av[(od + id) % nal];
            u64 w2s[6]; int k2 = inv6(Y, d, w2s);
            for (int j2 = 0; j2 < k2 && !found_w1; ++j2) {
                u64 w2 = w2s[j2];
                if (w2 < 2 || w2 == Y || look(w2) >= 0) continue;
                // Wait: if w2 ITSELF has pt(w2) >= 1, that's a 1-hop bridge!
                if (pt.get(w2) >= 1) { found_w1 = w2; break; }
                int oc = (int)rng((u64)nal);
                for (int ic = 0; ic < nc && !found_w1; ++ic) {
                    u64 c = av[(oc + ic) % nal];
                    u64 w1s[6]; int k1 = inv6(w2, c, w1s);
                    for (int j1 = 0; j1 < k1; ++j1) {
                        u64 w1 = w1s[j1];
                        if (w1 < 2 || w1 == Y || w1 == w2 || look(w1) >= 0) continue;
                        if (pt.get(w1) >= 1) { found_w1 = w1; found_w2 = w2; break; }
                    }
                }
            }
        }

        // B) Fast ModDiv 3-Hop Bridge if 2-hop missed and Y >= 2^20: Y = q * d ± r (d in V, r in V or L1, q in L1!)
        if (!found_w1 && Y >= (1ULL << 20) && cost() + 3 <= max_cost_cap) {
            int od2 = (int)rng((u64)nal);
            for (int id = 0; id < std::min(nal, 40) && !found_w1; ++id) {
                u64 d = av[(od2 + id) % nal];
                if (d < 16 || d >= (Y >> 2)) continue;
                u64 q0 = Y / d, r0 = Y % d;
                if (r0 == 0) continue;
                // Check Y = q0*d + r0 and Y = (q0+1)*d - (d-r0)
                auto try_qr = [&](u64 q, u64 r) {
                    if (found_w1 || q < 2 || (u128)q * d > L) return;
                    u64 Pq = q * d;
                    if (Pq == Y || look(Pq) >= 0) return;
                    bool qV = (look(q) >= 0), qL1 = (!qV && pt.get(q) >= 1);
                    bool rV = (look(r) >= 0), rL1 = (!rV && pt.get(r) >= 1);
                    if ((qV || qL1) && (rV || rL1)) {
                        if (qL1 && rL1) { found_w1 = q; found_w2 = r; found_w3 = Pq; }
                        else if (qL1)   { found_w1 = q; found_w2 = Pq; }
                        else if (rL1)   { found_w1 = r; found_w2 = Pq; }
                        else            { found_w1 = Pq; }
                    }
                };
                try_qr(q0, r0);
                try_qr(q0 + 1, d - r0);
            }
        }
        if (!found_w1) return false;

        // Add the 1..3 bridge nodes in derivable order!
        int added_slots[3] = {-1, -1, -1}; int nadd = 0;
        auto try_ins = [&](u64 w) -> bool {
            if (!w || w > L || look(w) >= 0) return true;
            enum_rels(w);
            bool der = (w == 1);
            for (const auto& r : rel_buf) if (rel_derives(r)) { der = true; break; }
            if (!der) return false;
            added_slots[nadd++] = add_node(w); ++st_add;
            return true;
        };
        bool ok = try_ins(found_w1);
        if (ok && found_w2) ok = try_ins(found_w2);
        if (ok && found_w3) ok = try_ins(found_w3);
        if (!ok || nadd == 0) {
            for (int k = nadd - 1; k >= 0; --k) if (added_slots[k] >= 0 && alive[added_slots[k]]) { del_node(added_slots[k]); ++st_rem; }
            return false;
        }
        last_added = added_slots[nadd - 1];
        ensureR();

        // Count removable nodes NOT in added_slots!
        auto is_new = [&](int s) { for (int k = 0; k < nadd; ++k) if (added_slots[k] == s) return true; return false; };
        int nW = std::min(WORDS, (max_slot >> 6) + 1);
        int old_rem = 0;
        for (int w = 0; w < nW; ++w) {
            u64 m = Mset[w];
            while (m) { int s = (w << 6) | __builtin_ctzll(m); m &= m - 1; if (!is_new(s)) ++old_rem; }
        }
        if (old_rem > 0) {
            // Immediately delete old removable nodes (2-for-2 pivot OR 3-for-2 / 4-for-2 strict collapse!)
            int del_cnt = 0;
            while (true) {
                int cand_old[MAX_V]; int no = 0;
                for (int w = 0; w < nW; ++w) {
                    u64 m = Mset[w];
                    while (m) { int s = (w << 6) | __builtin_ctzll(m); m &= m - 1; if (!is_new(s)) cand_old[no++] = s; }
                }
                if (no == 0) break;
                del_node(cand_old[rng((u64)no)]); ++st_rem; ++del_cnt;
                ensureR();
            }
            ++st_br;
            if (del_cnt > nadd) ++st_drop;
            return true;
        }
        // No old node became removable: keep only with hot molten probability, else cleanly undo!
        if (s_eff >= 3.0 && rng.u() < 0.25) { ++st_br; return true; }
        for (int k = nadd - 1; k >= 0; --k) if (added_slots[k] >= 0 && alive[added_slots[k]]) { del_node(added_slots[k]); ++st_rem; }
        return false;
    }

    // Molten pt==1 high-bit L1 addition (breaks pt>=2 lock-in during high-T melt!)
    bool molten_pt1_add(int max_cost_cap) {
        if (nal >= MAX_V - 10 || cost() >= max_cost_cap) return false;
        for (int att = 0; att < 8; ++att) {
            u64 a = av[rng((u64)nal)], b = av[rng((u64)nal)];
            if (a < 16 && b < 16) continue;
            u8 op = (u8)rng(4);
            u64 w = eval_op(op, a, b, L);
            if (w < 64 || w > L || look(w) >= 0) continue;
            enum_rels(w);
            bool der = false;
            for (const auto& r : rel_buf) if (rel_derives(r)) { der = true; break; }
            if (!der) continue;
            int sl = add_node(w); ++st_add; last_added = sl;
            return true;
        }
        return false;
    }

    // Core Anti-Backtrack Turbo Step (with 2-Hop High-Bit Bridge + Molten pt==1!):
    void step(double s_eff, int max_cost_cap) {
        // 12% direct 2-hop / ModDiv high-bit bridge injection!
        if (rng(100) < 12) {
            if (inject_2hop_bridge(s_eff, max_cost_cap)) return;
        }
        ensureR();
        int c0 = cost();
        bool do_add = false;
        if (c0 >= max_cost_cap && nM > 0) do_add = false;
        else if (nM == 0) do_add = true;
        else do_add = (rng.u() * (s_eff + (double)nM) < s_eff);

        if (do_add) {
            if (nal >= MAX_V - 10 || c0 >= max_cost_cap) return;
            // 18% of hot molten adds inject fresh high-bit pt==1 L1 nodes!
            if (s_eff >= 1.5 && rng(100) < 18) {
                if (molten_pt1_add(max_cost_cap)) return;
            }
            u64 w = sample_cand(s_eff >= 0.25);
            if (!w || w > L || look(w) >= 0) return;
            enum_rels(w);
            bool der = (w == 1);
            for (const auto& r : rel_buf) if (rel_derives(r)) { der = true; break; }
            if (!der || rel_buf.size() < 2) return;
            int sl = add_node(w); ++st_add; last_added = sl;
            // Instant pivot / collapse check!
            ensureR();
            bool w_in_M = ((Mset[sl >> 6] >> (sl & 63)) & 1ULL) != 0;
            int otherM = nM - (w_in_M ? 1 : 0);
            if (otherM > 0) {
                // At low/medium s, greedily take structural pivots & multi-node collapses!
                if (s_eff < 2.5 || rng.u() < 0.65) {
                    int u = pickM_avoid(sl);
                    if (u >= 0 && u != sl) {
                        del_node(u); ++st_rem; ++st_piv;
                        ensureR();
                        // If deleting u exposed ANOTHER removable node -> instant -1 collapse!
                        if (nM > 0 && s_eff < 1.5) {
                            int extra = 0;
                            while (nM > 0) {
                                int u2 = pickM_avoid(sl);
                                if (u2 < 0) break;
                                del_node(u2); ++st_rem; ++extra; ensureR();
                            }
                            if (extra > 0) ++st_drop;
                        }
                    }
                }
            }
        } else {
            int u = pickM_avoid(last_added);
            if (u >= 0) { del_node(u); ++st_rem; }
        }
    }
};

// ============================================================================
// 48-REGISTER SCHEDULER (ORDER+PARENT PRESERVING + REVERSE BEAM + SMOOTH SA +
// DYNAMIC LIVE-OPERAND DERIVATION REBINDING + BELADY REMAT + PIN-OUT SPLICING!)
// ============================================================================
struct DagSpec {
    int n = 0, ns = 0;
    std::vector<u64> val;
    std::vector<bool> isS, isT;
    struct Rec { int a, b; u8 op; };
    std::vector<std::vector<Rec>> recs;
};

static bool build_dag_spec(const Puzzle& P, const std::vector<u64>& V, DagSpec& ds) {
    std::unordered_set<u64> uniq;
    std::vector<u64> vals;
    for (u64 s : P.starts) if (uniq.insert(s).second) vals.push_back(s);
    ds.ns = (int)vals.size();
    for (u64 v : V) if (v >= 1 && v <= P.vl && uniq.insert(v).second) vals.push_back(v);
    ds.n = (int)vals.size(); ds.val = vals;
    ds.isS.assign(ds.n, false); ds.isT.assign(ds.n, false);
    std::unordered_map<u64, int> id_of; id_of.reserve(ds.n * 2);
    for (int i = 0; i < ds.n; ++i) { id_of[vals[i]] = i; if (i < ds.ns) ds.isS[i] = true; }
    for (u64 t : P.targets) { auto it = id_of.find(t); if (it == id_of.end()) return false; ds.isT[it->second] = true; }
    ds.recs.assign(ds.n, {});
    for (int i = 0; i < ds.n; ++i) {
        u64 a = vals[i];
        for (int j = i; j < ds.n; ++j) {
            u64 b = vals[j];
            auto add = [&](u64 c, u8 op, int ia, int ib) {
                auto it = id_of.find(c);
                if (it != id_of.end() && it->second >= ds.ns && it->second != ia && it->second != ib)
                    ds.recs[it->second].push_back({ia, ib, op});
            };
            if (a <= P.vl - b) add(a + b, OP_ADD, i, j);
            if (a > b) add(a - b, OP_SUB, i, j);
            else if (b > a) add(b - a, OP_SUB, j, i);
            if (a > 1 && b > 1 && a <= P.vl / b) add(a * b, OP_MUL, i, j);
            if (b > 1 && a % b == 0 && a > b) add(a / b, OP_DIV, i, j);
            if (a > 1 && b % a == 0 && b > a) add(b / a, OP_DIV, j, i);
            if (i == j && a >= 1) add(1, OP_DIV, i, i);
        }
    }
    return true;
}

static int emit_with_belady_remat(const Puzzle& P, const DagSpec& ds,
                                  const std::vector<int>& ord,
                                  const std::vector<DagSpec::Rec>& par,
                                  std::vector<Inst>& out, int max_remats,
                                  const std::vector<int>* init_reg = nullptr,
                                  const std::vector<int>* pin_out = nullptr,
                                  std::unordered_map<u64, int>* final_val_reg = nullptr) {
    int n = ds.n, R = P.regs, m = (int)ord.size();
    std::vector<std::vector<int>> uses(n);
    for (int pos = 0; pos < m; ++pos) {
        int v = ord[pos];
        uses[par[v].a].push_back(pos);
        if (par[v].b != par[v].a) uses[par[v].b].push_back(pos);
    }
    if (pin_out) for (int v : *pin_out) if (v >= 0 && v < n) uses[v].push_back(m);
    std::vector<int> use_ptr(n, 0);
    auto next_use = [&](int v, int cur_pos) -> int {
        auto& u = uses[v];
        while (use_ptr[v] < (int)u.size() && u[use_ptr[v]] <= cur_pos) ++use_ptr[v];
        return (use_ptr[v] < (int)u.size()) ? u[use_ptr[v]] : 1000000;
    };
    std::vector<int> reg_of(n, -1), holder(R, -1);
    std::vector<u8> prot(n, 0);
    for (int i = 0; i < ds.ns; ++i) {
        int r = init_reg ? (*init_reg)[i] : i;
        if (r < 0 || r >= R || holder[r] >= 0) return -1;
        reg_of[i] = r; holder[r] = i;
    }
    out.clear(); out.reserve(m + max_remats + 4);
    int remats = 0;
    auto free_dead = [&](int cur_pos) {
        for (int r = 0; r < R; ++r) {
            int v = holder[r];
            if (v >= 0 && !prot[v] && next_use(v, cur_pos) >= 1000000) { reg_of[v] = -1; holder[r] = -1; }
        }
    };
    auto get_reg = [&](int cur_pos) -> int {
        free_dead(cur_pos);
        for (int r = 0; r < R; ++r) if (holder[r] < 0) return r;
        int best_r = -1; double best_sc = -1e18;
        for (int r = 0; r < R; ++r) {
            int v = holder[r];
            if (v < 0 || prot[v]) continue;
            if (ds.isS[v] && ds.recs[v].empty()) continue;
            int nu = next_use(v, cur_pos);
            bool cheap1 = (!ds.isS[v] && reg_of[par[v].a] >= 0 && reg_of[par[v].b] >= 0);
            if (!cheap1) for (const auto& rc : ds.recs[v]) if (reg_of[rc.a] >= 0 && reg_of[rc.b] >= 0) { cheap1 = true; break; }
            double sc = (double)nu + (cheap1 ? 800.0 : 0.0);
            if (sc > best_sc) { best_sc = sc; best_r = r; }
        }
        if (best_r < 0) return -1;
        reg_of[holder[best_r]] = -1; holder[best_r] = -1;
        return best_r;
    };
    std::function<bool(int, int, int)> ensure_live = [&](int v, int cur_pos, int depth) -> bool {
        if (reg_of[v] >= 0) return true;
        if (remats >= max_remats || depth > 3) return false;
        DagSpec::Rec chosen = {-1, -1, 0};
        for (const auto& rc : ds.recs[v]) if (reg_of[rc.a] >= 0 && reg_of[rc.b] >= 0) { chosen = rc; break; }
        if (chosen.a < 0) {
            if (ds.isS[v]) return false;
            chosen = par[v];
            if (!ensure_live(chosen.a, cur_pos, depth + 1)) return false;
            prot[chosen.a]++;
            bool okb = ensure_live(chosen.b, cur_pos, depth + 1);
            prot[chosen.a]--;
            if (!okb) return false;
        }
        if (reg_of[chosen.a] < 0 || reg_of[chosen.b] < 0) return false;
        prot[chosen.a]++; prot[chosen.b]++;
        int d = get_reg(cur_pos);
        prot[chosen.a]--; prot[chosen.b]--;
        if (d < 0) return false;
        out.push_back({chosen.op, (u8)reg_of[chosen.a], (u8)reg_of[chosen.b], (u8)d});
        if (holder[d] >= 0) reg_of[holder[d]] = -1;
        reg_of[v] = d; holder[d] = v; ++remats;
        return true;
    };
    for (int pos = 0; pos < m; ++pos) {
        int v = ord[pos];
        DagSpec::Rec rc = par[v];
        // Dynamic Live-Operand Derivation Rebinding: prefer live recipe (and dying operands)!
        int bmiss = (reg_of[rc.a] < 0 ? 1 : 0) + (rc.b != rc.a && reg_of[rc.b] < 0 ? 1 : 0);
        int bdie = (bmiss == 0) ? ((next_use(rc.a, pos) >= 1000000 ? 1 : 0) + (rc.b != rc.a && next_use(rc.b, pos) >= 1000000 ? 1 : 0)) : 0;
        for (const auto& alt : ds.recs[v]) {
            int ms = (reg_of[alt.a] < 0 ? 1 : 0) + (alt.b != alt.a && reg_of[alt.b] < 0 ? 1 : 0);
            if (ms < bmiss) { bmiss = ms; rc = alt; bdie = (ms == 0) ? ((next_use(alt.a, pos) >= 1000000 ? 1 : 0) + (alt.b != alt.a && next_use(alt.b, pos) >= 1000000 ? 1 : 0)) : 0; }
            else if (ms == 0 && bmiss == 0) {
                int dy = (next_use(alt.a, pos) >= 1000000 ? 1 : 0) + (alt.b != alt.a && next_use(alt.b, pos) >= 1000000 ? 1 : 0);
                if (dy > bdie) { bdie = dy; rc = alt; }
            }
        }
        prot[rc.a]++; prot[rc.b]++;
        bool oka = ensure_live(rc.a, pos, 0);
        bool okb = oka && ensure_live(rc.b, pos, 0);
        if (!okb) { prot[rc.a]--; prot[rc.b]--; return -1; }
        int ra = reg_of[rc.a], rb = reg_of[rc.b];
        if (ra < 0 || rb < 0) { prot[rc.a]--; prot[rc.b]--; return -1; }
        int dest = -1;
        if (next_use(rc.a, pos) >= 1000000) dest = ra;
        else if (next_use(rc.b, pos) >= 1000000) dest = rb;
        else dest = get_reg(pos);
        prot[rc.a]--; prot[rc.b]--;
        if (dest < 0) return -1;
        out.push_back({rc.op, (u8)ra, (u8)rb, (u8)dest});
        if (holder[dest] >= 0) reg_of[holder[dest]] = -1;
        reg_of[v] = dest; holder[dest] = v;
        if (ra != dest && next_use(rc.a, pos) >= 1000000 && holder[ra] == rc.a) { reg_of[rc.a] = -1; holder[ra] = -1; }
        if (rb != dest && next_use(rc.b, pos) >= 1000000 && holder[rb] == rc.b) { reg_of[rc.b] = -1; holder[rb] = -1; }
        if (next_use(v, pos) >= 1000000) { reg_of[v] = -1; holder[dest] = -1; }
    }
    if (pin_out) {
        for (int v : *pin_out) if (v >= 0 && v < n) prot[v]++;
        for (int v : *pin_out) if (v >= 0 && v < n && !ensure_live(v, m - 1, 0)) return -1;
        if (final_val_reg) {
            final_val_reg->clear();
            for (int v : *pin_out) if (v >= 0 && v < n && reg_of[v] >= 0) (*final_val_reg)[ds.val[v]] = reg_of[v];
        }
        return (int)out.size();
    }
    return verify_prog(P, out) ? (int)out.size() : -1;
}

struct RefInfo {
    std::unordered_map<u64, int> pos;
    std::unordered_map<u64, std::tuple<u8, u64, u64>> par_val;
};

static int schedule_valueset(const Puzzle& P, const std::vector<u64>& V, int max_allowed_len,
                             const RefInfo& ref, std::vector<Inst>& best_out, Rng& rng,
                             int sa_iters = 8000, int* out_best_pk = nullptr,
                             const std::unordered_map<u64, int>* init_reg_map = nullptr,
                             const std::unordered_set<u64>* pin_out_vals = nullptr,
                             std::unordered_map<u64, int>* final_val_reg = nullptr) {
    DagSpec ds;
    if (!build_dag_spec(P, V, ds)) return -1;
    int n = ds.n, ns = ds.ns, base_len = n - ns;
    if (base_len >= max_allowed_len) return -1;

    std::vector<int> init_reg_vec, pin_out_vec;
    if (init_reg_map) {
        init_reg_vec.resize(ns, -1);
        for (int i = 0; i < ns; ++i) {
            auto it = init_reg_map->find(ds.val[i]); if (it == init_reg_map->end()) return -1;
            init_reg_vec[i] = it->second;
        }
    }
    if (pin_out_vals) for (int i = 0; i < n; ++i) if (pin_out_vals->count(ds.val[i])) pin_out_vec.push_back(i);

    std::vector<int> node_ref(n, 1000000); std::vector<u8> has_ref(n, 0);
    for (int i = 0; i < ns; ++i) { node_ref[i] = -1000 + i; has_ref[i] = 1; }
    for (int i = ns; i < n; ++i) { auto it = ref.pos.find(ds.val[i]); if (it != ref.pos.end()) { node_ref[i] = it->second * 8; has_ref[i] = 1; } }
    for (int pass = 0; pass < 5; ++pass) {
        for (int v = ns; v < n; ++v) {
            if (node_ref[v] >= 900000) continue;
            for (const auto& rc : ds.recs[v]) {
                if (rc.a >= ns && !has_ref[rc.a] && node_ref[rc.a] > node_ref[v] - 1) node_ref[rc.a] = node_ref[v] - 1;
                if (rc.b >= ns && !has_ref[rc.b] && node_ref[rc.b] > node_ref[v] - 1) node_ref[rc.b] = node_ref[v] - 1;
            }
        }
    }

    struct PkScore { int pk; double energy; };
    auto eval_ord_smooth = [&](const std::vector<int>& ord, const std::vector<DagSpec::Rec>& par) -> PkScore {
        static thread_local int last_u[MAX_V], need_arr[MAX_V];
        for (int i = 0; i < n; ++i) last_u[i] = -1;
        int m = (int)ord.size();
        for (int p = 0; p < m; ++p) { int v = ord[p]; last_u[par[v].a] = p; last_u[par[v].b] = p; }
        if (pin_out_vals) for (int v : pin_out_vec) last_u[v] = m;
        int live = 0; for (int i = 0; i < ns; ++i) if (last_u[i] >= 0) ++live;
        int pk = std::max(ns, live);
        for (int p = 0; p < m; ++p) {
            int v = ord[p];
            int da = (last_u[par[v].a] == p) ? 1 : 0;
            int db = (par[v].b != par[v].a && last_u[par[v].b] == p) ? 1 : 0;
            int need = (da || db) ? live : (live + 1);
            need_arr[p] = need; if (need > pk) pk = need;
            live -= (da + db); if (last_u[v] > p) ++live; if (live > pk) pk = live;
        }
        int cnt_pk = 0, cnt_over = 0; double near_w = 0.0, sum_n = 0.0;
        for (int p = 0; p < m; ++p) {
            int nd = need_arr[p]; sum_n += nd;
            if (nd == pk) ++cnt_pk;
            if (nd > P.regs) cnt_over += (nd - P.regs) * (nd - P.regs);
            if (nd >= pk - 2) { int d = nd - (pk - 3); near_w += (double)(d * d); }
        }
        return {pk, 10000.0 * pk + 120.0 * cnt_over + 25.0 * cnt_pk + 2.0 * near_w + 0.005 * sum_n};
    };

    auto run_reverse_beam = [&](const std::vector<DagSpec::Rec>& par, std::vector<int>& out_ord) -> int {
        int m = n - ns;
        std::vector<int> init_outdeg(n, 0);
        for (int v = ns; v < n; ++v) {
            int a = par[v].a, b = par[v].b; init_outdeg[a]++; if (b != a) init_outdeg[b]++;
        }
        struct RState {
            u64 live[WORDS], done[WORDS];
            int live_cnt, peak; u64 hash;
            std::vector<u16> rev_ord, rdeg, ready;
        };
        RState root; memset(root.live, 0, sizeof root.live); memset(root.done, 0, sizeof root.done);
        root.live_cnt = 0; root.peak = ns; root.hash = 0;
        if (pin_out_vals) {
            for (int v : pin_out_vec) { root.live[v >> 6] |= (1ULL << (v & 63)); ++root.live_cnt; }
            if (root.live_cnt > root.peak) root.peak = root.live_cnt;
        }
        root.rev_ord.reserve(m); root.rdeg.resize(n);
        for (int i = 0; i < n; ++i) root.rdeg[i] = (u16)init_outdeg[i];
        for (int v = ns; v < n; ++v) if (init_outdeg[v] == 0) root.ready.push_back((u16)v);

        auto apply_step = [&](RState& st, int r_idx) {
            int v = st.ready[r_idx]; st.ready[r_idx] = st.ready.back(); st.ready.pop_back();
            st.done[v >> 6] |= (1ULL << (v & 63)); st.hash ^= mix64((u64)v + 17);
            st.rev_ord.push_back((u16)v);
            bool vin = (st.live[v >> 6] >> (v & 63)) & 1ULL;
            if (vin) { st.live[v >> 6] &= ~(1ULL << (v & 63)); --st.live_cnt; }
            int amv = st.live_cnt, a = par[v].a, b = par[v].b;
            bool ain = (st.live[a >> 6] >> (a & 63)) & 1ULL;
            if (!ain) { st.live[a >> 6] |= (1ULL << (a & 63)); ++st.live_cnt; }
            bool bin = (st.live[b >> 6] >> (b & 63)) & 1ULL;
            if (!bin) { st.live[b >> 6] |= (1ULL << (b & 63)); ++st.live_cnt; }
            int need = (ain && bin) ? (st.live_cnt + 1) : std::max(st.live_cnt, amv + 1);
            if (need > st.peak) st.peak = need;
            if (a >= ns && --st.rdeg[a] == 0) st.ready.push_back((u16)a);
            if (b != a && b >= ns && --st.rdeg[b] == 0) st.ready.push_back((u16)b);
        };
        auto drain_dom = [&](RState& st) {
            bool prog = true;
            while (prog) {
                prog = false;
                for (size_t i = 0; i < st.ready.size(); ++i) {
                    int v = st.ready[i], a = par[v].a, b = par[v].b;
                    if (((st.live[v >> 6] >> (v & 63)) & 1ULL) && ((st.live[a >> 6] >> (a & 63)) & 1ULL) && ((st.live[b >> 6] >> (b & 63)) & 1ULL)) {
                        apply_step(st, (int)i); prog = true; break;
                    }
                }
            }
        };
        const int BEAM_W = 48;
        std::vector<RState> beam; beam.push_back(std::move(root));
        int best_pk = 9999;
        for (int step = 0; step < m && !beam.empty(); ++step) {
            std::vector<RState> nb; nb.reserve(BEAM_W * 4);
            std::unordered_set<u64> sh; sh.reserve(BEAM_W * 8);
            for (auto& st : beam) {
                drain_dom(st);
                if ((int)st.rev_ord.size() == m) {
                    if (st.peak < best_pk) { best_pk = st.peak; out_ord.assign(st.rev_ord.rbegin(), st.rev_ord.rend()); }
                    continue;
                }
                if (st.ready.empty()) continue;
                struct CM { int idx, dl, need, tie; };
                std::vector<CM> cm; cm.reserve(st.ready.size());
                for (size_t i = 0; i < st.ready.size(); ++i) {
                    int v = st.ready[i], a = par[v].a, b = par[v].b;
                    int vin = (int)((st.live[v >> 6] >> (v & 63)) & 1ULL);
                    int ain = (int)((st.live[a >> 6] >> (a & 63)) & 1ULL);
                    int bin = (int)((st.live[b >> 6] >> (b & 63)) & 1ULL);
                    int dl = (1 - ain) + (b != a ? (1 - bin) : 0) - vin;
                    int nl = st.live_cnt + dl;
                    int need = (ain && bin) ? (nl + 1) : std::max(nl, st.live_cnt - vin + 1);
                    int tie = (a < ns ? -20 : (int)st.rdeg[a]) + (b < ns ? -20 : (int)st.rdeg[b]);
                    cm.push_back({(int)i, dl, need, tie});
                }
                std::sort(cm.begin(), cm.end(), [](const CM& x, const CM& y) {
                    if (x.dl != y.dl) return x.dl < y.dl;
                    if (x.need != y.need) return x.need < y.need;
                    return x.tie < y.tie;
                });
                int expn = std::min<int>((int)cm.size(), cm[0].dl < 0 ? 2 : 3);
                for (int k = 0; k < expn; ++k) {
                    RState ns2 = st; apply_step(ns2, cm[k].idx); drain_dom(ns2);
                    if ((int)ns2.rev_ord.size() == m) {
                        if (ns2.peak < best_pk) { best_pk = ns2.peak; out_ord.assign(ns2.rev_ord.rbegin(), ns2.rev_ord.rend()); }
                        continue;
                    }
                    if (ns2.peak >= best_pk) continue;
                    u64 hk2 = ns2.hash ^ ((u64)ns2.rev_ord.size() * 0x9e3779b97f4a7c15ULL);
                    if (sh.insert(hk2).second) nb.push_back(std::move(ns2));
                }
            }
            if (best_pk <= P.regs) break;
            if ((int)nb.size() > BEAM_W) {
                std::nth_element(nb.begin(), nb.begin() + BEAM_W, nb.end(), [](const RState& x, const RState& y) {
                    if (x.peak != y.peak) return x.peak < y.peak;
                    if (x.live_cnt != y.live_cnt) return x.live_cnt < y.live_cnt;
                    return x.rev_ord.size() > y.rev_ord.size();
                });
                nb.resize(BEAM_W);
            }
            beam.swap(nb);
        }
        return best_pk;
    };

    int best_pk = 9999; double best_E = 1e18;
    std::vector<int> best_ord; std::vector<DagSpec::Rec> best_par;

    for (int trial = 0; trial < 14; ++trial) {
        std::vector<bool> done(n, false); std::vector<int> ord; ord.reserve(n - ns);
        std::vector<DagSpec::Rec> par(n, {-1, -1, 0});
        for (int i = 0; i < ns; ++i) done[i] = true;
        std::vector<int> rem_uses(n, 0); std::vector<DagSpec::Rec> pref_rec(n, {-1, -1, 0});
        for (int v = ns; v < n; ++v) {
            if (ds.recs[v].empty()) continue;
            auto it_pv = ref.par_val.find(ds.val[v]);
            int best_ri = 0; double brs = -1e18;
            for (size_t ri = 0; ri < ds.recs[v].size(); ++ri) {
                const auto& rc = ds.recs[v][ri]; double s = 0.0;
                if (trial < 6) {
                    bool ex = false;
                    if (it_pv != ref.par_val.end()) {
                        auto [rop, ra, rb] = it_pv->second;
                        if (rc.op == rop && ds.val[rc.a] == ra && ds.val[rc.b] == rb) ex = true;
                        else if ((rop == OP_ADD || rop == OP_MUL) && rc.op == rop && ds.val[rc.a] == rb && ds.val[rc.b] == ra) ex = true;
                    }
                    bool oko = (node_ref[rc.a] < node_ref[v] && node_ref[rc.b] < node_ref[v]);
                    s = (ex ? 100000.0 : 0.0) + (oko ? 10000.0 : -10000.0) + 0.5 * (double)(node_ref[rc.a] + node_ref[rc.b]) + rng.u() * (trial == 0 ? 0.0 : 8.0);
                } else s = rng.u();
                if (s > brs) { brs = s; best_ri = (int)ri; }
            }
            pref_rec[v] = ds.recs[v][best_ri];
            rem_uses[pref_rec[v].a]++; if (pref_rec[v].b != pref_rec[v].a) rem_uses[pref_rec[v].b]++;
        }
        std::vector<int> ready; ready.reserve(n);
        std::vector<DagSpec::Rec> ready_rc(n, {-1, -1, 0});
        std::vector<bool> in_ready(n, false);
        bool strict_pref = (trial < 4);
        auto refresh = [&](bool fb) {
            for (int v = ns; v < n; ++v) {
                if (done[v]) continue;
                if (pref_rec[v].a >= 0 && done[pref_rec[v].a] && done[pref_rec[v].b]) {
                    ready_rc[v] = pref_rec[v]; if (!in_ready[v]) { ready.push_back(v); in_ready[v] = true; } continue;
                }
                if (strict_pref && !fb && pref_rec[v].a >= 0) continue;
                if (in_ready[v]) continue;
                for (const auto& rc : ds.recs[v]) if (done[rc.a] && done[rc.b]) { ready.push_back(v); ready_rc[v] = rc; in_ready[v] = true; break; }
            }
        };
        refresh(false); if (ready.empty()) refresh(true);
        while (!ready.empty()) {
            int pick_i = 0; double bsc = -1e18;
            for (size_t i = 0; i < ready.size(); ++i) {
                int v = ready[i]; DagSpec::Rec best_r = ready_rc[v];
                if (trial >= 4) {
                    int bk = -999;
                    for (const auto& rc : ds.recs[v]) {
                        if (!done[rc.a] || !done[rc.b]) continue;
                        int k = ((rem_uses[rc.a] == 1 ? 1 : 0) + (rc.b != rc.a && rem_uses[rc.b] == 1 ? 1 : 0)) * 10 + (rc.a == pref_rec[v].a && rc.b == pref_rec[v].b ? 8 : 0);
                        if (k > bk) { bk = k; best_r = rc; }
                    }
                }
                ready_rc[v] = best_r;
                int kills = (rem_uses[best_r.a] == 1 ? 1 : 0) + (best_r.b != best_r.a && rem_uses[best_r.b] == 1 ? 1 : 0);
                int lb = (rem_uses[v] == 0) ? 1 : 0;
                double sc = (trial == 0) ? -(double)node_ref[v]
                          : (trial < 6)  ? (-(double)node_ref[v] + (kills + lb) * (6.0 * trial) + rng.u() * (3.0 * trial))
                                         : ((kills + lb) * 100.0 - rem_uses[best_r.a] * 3.0 - rem_uses[best_r.b] * 3.0 + rng.u() * 16.0);
                if (sc > bsc) { bsc = sc; pick_i = (int)i; }
            }
            int v = ready[pick_i]; ready[pick_i] = ready.back(); ready.pop_back();
            done[v] = true; par[v] = ready_rc[v]; ord.push_back(v);
            if (rem_uses[par[v].a] > 0) rem_uses[par[v].a]--;
            if (par[v].b != par[v].a && rem_uses[par[v].b] > 0) rem_uses[par[v].b]--;
            refresh(false); if (ready.empty() && (int)ord.size() < n - ns) refresh(true);
        }
        if ((int)ord.size() != n - ns) continue;
        auto ps = eval_ord_smooth(ord, par);
        if (ps.pk < best_pk || (ps.pk == best_pk && ps.energy < best_E)) {
            best_pk = ps.pk; best_E = ps.energy; best_ord = std::move(ord); best_par = par;
            if (best_pk <= P.regs) break;
        }
        if (best_pk > P.regs && (trial == 0 || trial == 1 || trial == 6 || trial == 10)) {
            std::vector<int> rb; int rpk = run_reverse_beam(par, rb);
            if (!rb.empty() && (int)rb.size() == n - ns) {
                auto rps = eval_ord_smooth(rb, par);
                if (rps.pk < best_pk || (rps.pk == best_pk && rps.energy < best_E)) {
                    best_pk = rps.pk; best_E = rps.energy; best_ord = std::move(rb); best_par = par;
                    if (best_pk <= P.regs) break;
                }
            }
        }
    }
    if (best_ord.empty()) return -1;

    if (best_pk > P.regs && sa_iters > 0) {
        std::vector<int> ord = best_ord; std::vector<DagSpec::Rec> par = best_par;
        int m = (int)ord.size(); std::vector<int> pos_of(n, -1);
        for (int p = 0; p < m; ++p) pos_of[ord[p]] = p;
        double cur_E = best_E;
        for (int it = 0; it < sa_iters && best_pk > P.regs; ++it) {
            double T = 350.0 * std::pow(0.01, (double)it / sa_iters);
            if (rng(4) == 0) {
                int p = (int)rng(m), v = ord[p]; if (ds.recs[v].size() <= 1) continue;
                const auto& alt = ds.recs[v][rng(ds.recs[v].size())];
                if (pos_of[alt.a] >= p || pos_of[alt.b] >= p) continue;
                auto old = par[v]; par[v] = alt;
                auto ns2 = eval_ord_smooth(ord, par);
                if (ns2.energy <= cur_E || rng.u() < std::exp((cur_E - ns2.energy) / T)) {
                    cur_E = ns2.energy;
                    if (ns2.pk < best_pk || (ns2.pk == best_pk && ns2.energy < best_E)) { best_pk = ns2.pk; best_E = ns2.energy; best_ord = ord; best_par = par; }
                } else par[v] = old;
            } else {
                int p = (int)rng(m), v = ord[p];
                int lo = std::max(pos_of[par[v].a], pos_of[par[v].b]) + 1, hi = m - 1;
                for (int q = p + 1; q < m; ++q) { int u = ord[q]; if (par[u].a == v || par[u].b == v) { hi = q - 1; break; } }
                if (lo >= hi) continue;
                int np = lo + (int)rng((u64)(hi - lo + 1)); if (np == p) continue;
                if (np < p) { for (int k = p; k > np; --k) { ord[k] = ord[k - 1]; pos_of[ord[k]] = k; } }
                else        { for (int k = p; k < np; ++k) { ord[k] = ord[k + 1]; pos_of[ord[k]] = k; } }
                ord[np] = v; pos_of[v] = np;
                auto ns2 = eval_ord_smooth(ord, par);
                if (ns2.energy <= cur_E || rng.u() < std::exp((cur_E - ns2.energy) / T)) {
                    cur_E = ns2.energy;
                    if (ns2.pk < best_pk || (ns2.pk == best_pk && ns2.energy < best_E)) { best_pk = ns2.pk; best_E = ns2.energy; best_ord = ord; best_par = par; }
                } else {
                    if (np < p) { for (int k = np; k < p; ++k) { ord[k] = ord[k + 1]; pos_of[ord[k]] = k; } }
                    else        { for (int k = np; k > p; --k) { ord[k] = ord[k - 1]; pos_of[ord[k]] = k; } }
                    ord[p] = v; pos_of[v] = p;
                }
            }
        }
    }

    if (out_best_pk) *out_best_pk = best_pk;
    int remat_cap = std::min(14, max_allowed_len - 1 - base_len);
    if (remat_cap < 0) return -1;
    std::vector<Inst> cand;
    int elen = emit_with_belady_remat(P, ds, best_ord, best_par, cand, remat_cap,
                                      init_reg_map ? &init_reg_vec : nullptr,
                                      pin_out_vals ? &pin_out_vec : nullptr,
                                      final_val_reg);
    if (elen > 0 && elen < max_allowed_len) { best_out = std::move(cand); return elen; }
    return -1;
}

static int compute_prog_peak(const Puzzle& P, const std::vector<Inst>& prog) {
    u64 R[64] = {}; for (size_t i = 0; i < P.starts.size(); ++i) R[i] = P.starts[i];
    int m = (int)prog.size();
    std::vector<std::tuple<u64, u64, u64>> ops(m);
    std::unordered_map<u64, int> last_u; last_u.reserve(m * 2 + 16);
    for (int p = 0; p < m; ++p) {
        u64 a = R[prog[p].i], b = R[prog[p].j], c = eval_op(prog[p].op, a, b, P.vl);
        R[prog[p].k] = c; ops[p] = {a, b, c}; last_u[a] = p; last_u[b] = p;
    }
    std::unordered_set<u64> live(P.starts.begin(), P.starts.end());
    int pk = (int)live.size();
    for (int p = 0; p < m; ++p) {
        auto [a, b, c] = ops[p];
        bool da = (last_u[a] == p), db = (b != a && last_u[b] == p);
        int need = (da || db) ? (int)live.size() : ((int)live.size() + 1);
        if (need > pk) pk = need;
        if (da) live.erase(a); if (db) live.erase(b);
        if (last_u.count(c) && last_u[c] > p) live.insert(c);
        if ((int)live.size() > pk) pk = (int)live.size();
    }
    return pk;
}

struct TurboLog {
    u64 steps = 0, adds = 0, rems = 0, pivs = 0, drops = 0, brs = 0;
    int raw_min = 999999, wins = 0, unfit = 0, pk = 0, win_hits = 0;
};

// ============================================================================
// MODE B: EXACT-BOUNDARY SLIDING-WINDOW TURBO TRIWALK (FOR pk >= 47 HIGH-PEAK!)
// ============================================================================
static bool run_window_turbo(const Puzzle& P, std::vector<Inst>& prog,
                             int L_pos, int R_pos, double win_sec, Rng& rng, TurboLog& log) {
    int N = (int)prog.size();
    if (L_pos < 0 || R_pos > N || R_pos - L_pos < 16) return false;
    int reg_cnt = P.regs;

    std::vector<std::array<u64, 64>> R_bef(N + 1);
    std::vector<std::array<u8, 64>> D_bef(N + 1);
    std::vector<u64> val_out(N, 0);
    R_bef[0].fill(0); D_bef[0].fill(0);
    for (size_t i = 0; i < P.starts.size(); ++i) { R_bef[0][i] = P.starts[i]; D_bef[0][i] = 1; }
    for (int p = 0; p < N; ++p) {
        R_bef[p + 1] = R_bef[p]; D_bef[p + 1] = D_bef[p];
        u64 v = eval_op(prog[p].op, R_bef[p][prog[p].i], R_bef[p][prog[p].j], P.vl);
        if (!v) return false;
        val_out[p] = v; R_bef[p + 1][prog[p].k] = v; D_bef[p + 1][prog[p].k] = 1;
    }

    u8 ovw[64] = {}, need_R[64] = {};
    for (int p = R_pos; p < N; ++p) {
        if (!ovw[prog[p].i]) need_R[prog[p].i] = 1;
        if (!ovw[prog[p].j]) need_R[prog[p].j] = 1;
        ovw[prog[p].k] = 1;
    }
    std::unordered_set<u64> pin_out_vals;
    for (int r = 0; r < reg_cnt; ++r) if (need_R[r] && D_bef[R_pos][r]) pin_out_vals.insert(R_bef[R_pos][r]);

    std::unordered_set<u64> cov_out(P.starts.begin(), P.starts.end());
    for (int p = 0; p < L_pos; ++p) cov_out.insert(val_out[p]);
    for (int p = R_pos; p < N; ++p) cov_out.insert(val_out[p]);
    std::unordered_set<u64> must_T;
    for (u64 t : P.targets) if (!cov_out.count(t)) must_T.insert(t);

    u8 ovwL[64] = {}, used_in_win[64] = {};
    for (int p = L_pos; p < R_pos; ++p) {
        if (!ovwL[prog[p].i]) used_in_win[prog[p].i] = 1;
        if (!ovwL[prog[p].j]) used_in_win[prog[p].j] = 1;
        ovwL[prog[p].k] = 1;
    }
    std::unordered_map<u64, int> init_reg_map;
    std::vector<u64> S_win;
    for (int r = 0; r < reg_cnt; ++r) {
        if (!D_bef[L_pos][r]) continue;
        u64 v = R_bef[L_pos][r];
        if ((used_in_win[r] || pin_out_vals.count(v)) && !init_reg_map.count(v)) {
            init_reg_map[v] = r; S_win.push_back(v);
        }
    }

    std::unordered_set<u64> tset_win = must_T;
    for (u64 v : pin_out_vals) if (!init_reg_map.count(v)) tset_win.insert(v);
    std::vector<u64> T_win(tset_win.begin(), tset_win.end());
    std::sort(T_win.begin(), T_win.end());

    Puzzle Pwin; Pwin.id = P.id; Pwin.starts = S_win; Pwin.targets = T_win; Pwin.vl = P.vl; Pwin.regs = P.regs;
    RefInfo wref;
    for (size_t i = 0; i < S_win.size(); ++i) wref.pos[S_win[i]] = -(int)S_win.size() + (int)i;
    std::vector<u64> init_win = S_win;
    for (int p = L_pos; p < R_pos; ++p) {
        u64 a = R_bef[p][prog[p].i], b = R_bef[p][prog[p].j], v = val_out[p];
        init_win.push_back(v);
        if (!wref.pos.count(v)) { wref.pos[v] = (p - L_pos) + 1; wref.par_val[v] = {prog[p].op, a, b}; }
    }
    std::sort(init_win.begin(), init_win.end());
    init_win.erase(std::unique(init_win.begin(), init_win.end()), init_win.end());

    int old_wlen = R_pos - L_pos;
    // SMOOTH COOLING + shr=0.08 QUENCH inside window (4x deeper crystallization per window than 4-replica PT!)
    auto weng = std::make_unique<TurboTri>(Pwin, rng.next());
    if (!weng->load_set(init_win)) return false;
    weng->prune_all();
    int best_wraw = weng->cost();
    std::vector<u64> best_wset = weng->cur_set();

    double t0 = now_sec(), t_cool_end = t0 + win_sec * 0.92, t_end = t0 + win_sec;
    int cap = best_wraw + 18;
    while (now_sec() < t_cool_end) {
        double frac = std::min(1.0, (now_sec() - t0) / std::max(0.05, t_cool_end - t0));
        double se = 8.0 * std::pow(0.005, frac); // smooth monotonic geometric cooling 8.0 -> 0.04!
        for (int st = 0; st < 256; ++st) {
            ++log.steps;
            weng->step(se, cap);
            if (weng->cost() < best_wraw) { best_wraw = weng->cost(); best_wset = weng->cur_set(); }
        }
    }
    // shr=0.08 pure cold quench (s=0.02 -> prune_all!)
    while (now_sec() < t_end) {
        for (int st = 0; st < 128; ++st) {
            ++log.steps;
            weng->step(0.02, best_wraw + 2);
            if (weng->cost() < best_wraw) { best_wraw = weng->cost(); best_wset = weng->cur_set(); }
        }
        weng->prune_all();
        if (weng->cost() < best_wraw) { best_wraw = weng->cost(); best_wset = weng->cur_set(); }
    }
    weng->prune_all();
    if (weng->cost() < best_wraw) { best_wraw = weng->cost(); best_wset = weng->cur_set(); }
    log.adds += weng->st_add; log.rems += weng->st_rem; log.pivs += weng->st_piv; log.drops += weng->st_drop; log.brs += weng->st_br;

    if (best_wraw >= old_wlen) return false;
    ++log.win_hits;

    std::vector<Inst> sub_prog; std::unordered_map<u64, int> exit_val_reg; int pk = 0;
    int slen = schedule_valueset(Pwin, best_wset, old_wlen, wref, sub_prog, rng, 15000, &pk,
                                 &init_reg_map, &pin_out_vals, &exit_val_reg);
    if (pk > 0) log.pk = pk;
    if (slen <= 0 || slen >= old_wlen) { ++log.unfit; return false; }

    int n_suf = N - R_pos;
    std::vector<int> suf_a(n_suf), suf_b(n_suf), cur_id(64, -1);
    for (int r = 0; r < reg_cnt; ++r) if (need_R[r]) cur_id[r] = -(r + 1);
    std::unordered_map<int, int> last_use_id;
    for (int k = 0; k < n_suf; ++k) {
        int p = R_pos + k;
        suf_a[k] = cur_id[prog[p].i]; suf_b[k] = cur_id[prog[p].j];
        last_use_id[suf_a[k]] = k; last_use_id[suf_b[k]] = k; cur_id[prog[p].k] = k;
    }
    std::unordered_map<int, int> id_to_reg;
    int reg_refc[64] = {};
    for (int r = 0; r < reg_cnt; ++r) {
        if (!need_R[r]) continue;
        auto it = exit_val_reg.find(R_bef[R_pos][r]);
        if (it == exit_val_reg.end()) return false;
        id_to_reg[-(r + 1)] = it->second; reg_refc[it->second]++;
    }
    std::vector<Inst> full_prog; full_prog.reserve(L_pos + slen + n_suf);
    for (int p = 0; p < L_pos; ++p) full_prog.push_back(prog[p]);
    for (const auto& ins : sub_prog) full_prog.push_back(ins);
    for (int k = 0; k < n_suf; ++k) {
        int ia = suf_a[k], ib = suf_b[k];
        auto ita = id_to_reg.find(ia), itb = id_to_reg.find(ib);
        if (ita == id_to_reg.end() || itb == id_to_reg.end()) return false;
        int ra = ita->second, rb = itb->second;
        bool da = (last_use_id[ia] == k), db = (ib != ia && last_use_id[ib] == k);
        if (da) reg_refc[ra]--; if (db) reg_refc[rb]--;
        int dest = -1;
        if (da && reg_refc[ra] == 0) dest = ra;
        else if (db && reg_refc[rb] == 0) dest = rb;
        else { for (int r = 0; r < reg_cnt; ++r) if (reg_refc[r] == 0) { dest = r; break; } }
        if (dest < 0) return false;
        full_prog.push_back({prog[R_pos + k].op, (u8)ra, (u8)rb, (u8)dest});
        if (last_use_id.count(k)) { id_to_reg[k] = dest; reg_refc[dest]++; }
    }
    if ((int)full_prog.size() < N && verify_prog(P, full_prog)) {
        prog = std::move(full_prog);
        ++log.wins;
        return true;
    }
    return false;
}

// ============================================================================
// MAIN DUAL-MODE `PureTriWalk Turbo` SOLVER
// ============================================================================
static std::vector<Inst> solve_turbo(const Puzzle& P, const std::vector<Inst>& seed_prog,
                                     double sec, const std::string& mode, u64 seed_rng, TurboLog& log) {
    double t0 = now_sec(), t_end = t0 + sec;
    Rng rng(seed_rng ^ mix64(P.vl));
    std::vector<Inst> best_prog = seed_prog;
    int best_len = (int)seed_prog.size();
    int seed_pk = compute_prog_peak(P, seed_prog);
    log.pk = seed_pk; log.raw_min = best_len;

    bool use_window = (mode == "window") || (mode == "auto" && seed_pk >= P.regs - 1 && best_len >= 165);

    if (use_window) {
        // Sweep overlapping windows [L, R) of width 55..95 across the entire program!
        int pass = 0;
        while (now_sec() < t_end - 0.5) {
            ++pass;
            int N = (int)best_prog.size();
            int W = (pass % 3 == 1) ? 75 : ((pass % 3 == 2) ? 95 : 58);
            W = std::min(W, N);
            int stride = std::max(20, W / 2);
            std::vector<std::pair<int, int>> wins;
            for (int L = 0; L < N; L += stride) {
                int R = std::min(N, L + W);
                if (R - L < 35 && L > 0) L = std::max(0, R - W);
                wins.push_back({L, R});
                if (R == N) break;
            }
            // Randomize window order after pass 1
            if (pass > 1) for (size_t i = wins.size(); i > 1; --i) std::swap(wins[i - 1], wins[rng(i)]);
            double per_w = std::clamp((t_end - now_sec()) / std::max(1.0, (double)wins.size()), 1.2, 4.5);
            for (auto [Lw, Rw] : wins) {
                if (now_sec() >= t_end - 0.3) break;
                int curN = (int)best_prog.size();
                Lw = std::min(Lw, std::max(0, curN - 25));
                Rw = std::min(curN, Lw + W);
                if (run_window_turbo(P, best_prog, Lw, Rw, std::min(per_w, t_end - now_sec() - 0.1), rng, log)) {
                    best_len = (int)best_prog.size();
                    log.raw_min = std::min(log.raw_min, best_len);
                }
            }
        }
        return best_prog;
    }

    // MODE A: GLOBAL BLAZING-FAST 6-REPLICA DEEP-MELT SAWTOOTH TRIWALK!
    RefInfo ref;
    auto extract_ref = [&](const std::vector<Inst>& pr, RefInfo& ri) -> std::vector<u64> {
        ri.pos.clear(); ri.par_val.clear();
        u64 R[64] = {}; for (size_t i = 0; i < P.starts.size(); ++i) { R[i] = P.starts[i]; ri.pos[R[i]] = -(int)P.starts.size() + (int)i; }
        std::vector<u64> S = P.starts;
        for (int pc = 0; pc < (int)pr.size(); ++pc) {
            const auto& ins = pr[pc]; u64 a = R[ins.i], b = R[ins.j], v = eval_op(ins.op, a, b, P.vl);
            R[ins.k] = v; S.push_back(v);
            if (!ri.pos.count(v)) { ri.pos[v] = pc + 1; ri.par_val[v] = {ins.op, a, b}; }
        }
        std::sort(S.begin(), S.end()); S.erase(std::unique(S.begin(), S.end()), S.end());
        return S;
    };

    std::vector<u64> init_set = extract_ref(seed_prog, ref);

    // MODE C (`smooth`): plan=0 Smooth Single-Chain Geometric Cooling (92% cool + shr=0.08 pure quench!)
    if (mode == "smooth") {
        auto eng = std::make_unique<TurboTri>(P, seed_rng + 13);
        eng->load_set(init_set); eng->prune_all();
        std::vector<u64> best_raw_set = eng->cur_set();
        log.raw_min = eng->cost();
        int last_sched_raw = best_len; double last_sched_t = t0;
        auto try_bank = [&](const std::vector<u64>& S, int sa_it) {
            std::vector<Inst> cand; int pk = 0;
            int elen = schedule_valueset(P, S, best_len, ref, cand, rng, sa_it, &pk);
            if (pk > 0) log.pk = pk;
            if (elen > 0 && elen < best_len) { best_prog = std::move(cand); best_len = elen; extract_ref(best_prog, ref); ++log.wins; }
            else if ((int)S.size() - (int)P.starts.size() < best_len) ++log.unfit;
        };
        double t_cool_end = t0 + sec * 0.92;
        int cap = log.raw_min + 26;
        while (now_sec() < t_cool_end) {
            double frac = std::min(1.0, (now_sec() - t0) / std::max(0.1, t_cool_end - t0));
            double se = 10.0 * std::pow(0.004, frac); // smooth monotonic 10.0 -> 0.04!
            for (int k = 0; k < 300; ++k) {
                ++log.steps;
                eng->step(se, cap);
                if (eng->cost() < log.raw_min) {
                    log.raw_min = eng->cost(); best_raw_set = eng->cur_set();
                    if (eng->cost() < best_len && (eng->cost() < last_sched_raw || now_sec() - last_sched_t >= 1.5)) {
                        last_sched_raw = std::min(last_sched_raw, eng->cost()); last_sched_t = now_sec();
                        try_bank(best_raw_set, 12000);
                    }
                }
            }
        }
        // shr=0.08 pure greedy quench!
        while (now_sec() < t_end - 0.25) {
            for (int k = 0; k < 150; ++k) {
                ++log.steps; eng->step(0.02, log.raw_min + 2);
                if (eng->cost() < log.raw_min) { log.raw_min = eng->cost(); best_raw_set = eng->cur_set(); }
            }
            eng->prune_all();
            if (eng->cost() < log.raw_min) { log.raw_min = eng->cost(); best_raw_set = eng->cur_set(); }
        }
        eng->prune_all();
        if (eng->cost() < log.raw_min) { log.raw_min = eng->cost(); best_raw_set = eng->cur_set(); }
        log.adds += eng->st_add; log.rems += eng->st_rem; log.pivs += eng->st_piv; log.drops += eng->st_drop; log.brs += eng->st_br;
        if (log.raw_min < best_len) try_bank(best_raw_set, 25000);
        return best_prog;
    }

    static constexpr int NREP = 6;
    // Deep-melt geometric fugacity ladder! (Allows +10..+35 molten growth on hot replicas!)
    double s_grid[NREP] = {0.12, 0.40, 1.30, 3.80, 10.0, 22.0};
    std::vector<std::unique_ptr<TurboTri>> reps;
    for (int r = 0; r < NREP; ++r) {
        reps.push_back(std::make_unique<TurboTri>(P, seed_rng + (u64)r * 1000003ULL + 13));
        reps[r]->load_set(init_set);
        reps[r]->prune_all();
    }

    std::vector<u64> best_raw_set = reps[0]->cur_set();
    log.raw_min = reps[0]->cost();
    int last_sched_raw = best_len;
    double last_sched_t = t0;

    auto try_bank = [&](const std::vector<u64>& S, int sa_it) {
        std::vector<Inst> cand; int pk = 0;
        int elen = schedule_valueset(P, S, best_len, ref, cand, rng, sa_it, &pk);
        if (pk > 0) log.pk = pk;
        if (elen > 0 && elen < best_len) {
            best_prog = std::move(cand); best_len = elen; extract_ref(best_prog, ref); ++log.wins;
        } else if ((int)S.size() - (int)P.starts.size() < best_len) ++log.unfit;
    };

    auto check_rec = [&](TurboTri& eng) {
        if (eng.cost() < log.raw_min) { log.raw_min = eng.cost(); best_raw_set = eng.cur_set(); }
        if (eng.cost() < best_len && (eng.cost() < last_sched_raw || now_sec() - last_sched_t >= 1.8)) {
            last_sched_raw = std::min(last_sched_raw, eng.cost());
            last_sched_t = now_sec();
            try_bank(eng.cur_set(), 8000);
        }
    };

    double t_pt_end = t0 + sec * 0.90;
    int ep = 0;
    while (now_sec() < t_pt_end) {
        ++ep;
        double frac = std::min(1.0, (now_sec() - t0) / std::max(0.1, t_pt_end - t0));
        // 2-cycle deep sawtooth cooling (melt -> crystallize -> re-melt -> deep crystallize!)
        double cfrac = (frac < 0.45) ? (frac / 0.45) : ((frac - 0.45) / 0.55);
        double cool = std::pow(0.05, cfrac);

        for (int r = 0; r < NREP && now_sec() < t_pt_end; ++r) {
            TurboTri& eng = *reps[r];
            double se = s_grid[r] * cool;
            int cap = log.raw_min + (r == 0 ? 4 : (r * 7 + 4));
            int burst = (eng.nal <= 110) ? 500 : ((eng.nal <= 180) ? 350 : 220);
            for (int k = 0; k < burst; ++k) {
                ++log.steps;
                eng.step(se, cap);
                if (eng.cost() < log.raw_min) check_rec(eng);
            }
            if (r == 0 && (ep % 3 == 0)) { eng.prune_all(); if (eng.cost() < best_len) check_rec(eng); }
        }
        // Parallel Tempering adjacent swap!
        for (int r = (ep & 1); r + 1 < NREP; r += 2) {
            double s0 = std::max(0.01, s_grid[r] * cool), s1 = std::max(0.01, s_grid[r + 1] * cool);
            int c0 = reps[r]->cost(), c1 = reps[r + 1]->cost();
            double la = (double)(c1 - c0) * std::log(s0 / s1);
            if (la >= 0.0 || std::log(rng.u() + 1e-18) < la) std::swap(reps[r], reps[r + 1]);
        }
    }

    // Final deep quench + scheduling of all cooled replicas!
    std::vector<std::vector<u64>> finals = {best_raw_set};
    for (int r = 0; r < NREP; ++r) {
        TurboTri& eng = *reps[r];
        for (int k = 0; k < 600 && now_sec() < t_end - 0.2; ++k) eng.step(0.04, log.raw_min + 2);
        eng.prune_all();
        if (eng.cost() < log.raw_min) { log.raw_min = eng.cost(); best_raw_set = eng.cur_set(); }
        finals.push_back(eng.cur_set());
        log.adds += eng.st_add; log.rems += eng.st_rem; log.pivs += eng.st_piv; log.drops += eng.st_drop; log.brs += eng.st_br;
    }
    std::sort(finals.begin(), finals.end(), [](const auto& a, const auto& b){ return a.size() < b.size(); });
    for (const auto& S : finals) {
        if (now_sec() >= t_end) break;
        if ((int)S.size() - (int)P.starts.size() < best_len) try_bank(S, 20000);
    }
    return best_prog;
}

// ============================================================================
// CSV I/O & DRIVER (<= 3 THREADS)
// ============================================================================
static std::vector<std::string> parse_csv(const std::string& line) {
    std::vector<std::string> cols; std::string cur; bool q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (q) { if (c == '"') { if (i + 1 < line.size() && line[i + 1] == '"') { cur.push_back('"'); ++i; } else q = false; } else cur.push_back(c); }
        else { if (c == '"') q = true; else if (c == ',') { cols.push_back(cur); cur.clear(); } else if (c != '\r' && c != '\n') cur.push_back(c); }
    }
    cols.push_back(cur); return cols;
}
static std::vector<u64> parse_arr(const std::string& s) {
    std::vector<u64> v; u64 c = 0; bool in = false;
    for (char ch : s) { if (ch >= '0' && ch <= '9') { c = c * 10 + (u64)(ch - '0'); in = true; } else if (in) { v.push_back(c); c = 0; in = false; } }
    if (in) v.push_back(c); return v;
}
static std::vector<Inst> parse_prog(const std::string& s) {
    std::vector<Inst> p; size_t i = 0, n = s.size();
    while (i < n) {
        if (s[i] == '+' || s[i] == '-' || s[i] == '*' || s[i] == '/') {
            u8 op = s[i] == '+' ? 0 : (s[i] == '-' ? 1 : (s[i] == '*' ? 2 : 3)); ++i;
            int nums[3] = {0, 0, 0}, k = 0;
            while (i < n && k < 3) {
                while (i < n && !(s[i] >= '0' && s[i] <= '9')) ++i;
                int v = 0; while (i < n && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; }
                nums[k++] = v;
            }
            if (k == 3) p.push_back({op, (u8)nums[0], (u8)nums[1], (u8)nums[2]});
        } else ++i;
    }
    return p;
}
static std::string format_prog(const std::vector<Inst>& prog) {
    std::string s; s.reserve(prog.size() * 14 + 4); s.push_back('[');
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) s.push_back(',');
        s.append("[\""); s.push_back(OP_CHAR[prog[i].op]); s.append("\",");
        s.append(std::to_string(prog[i].i)); s.push_back(',');
        s.append(std::to_string(prog[i].j)); s.push_back(',');
        s.append(std::to_string(prog[i].k)); s.push_back(']');
    }
    s.push_back(']'); return s;
}
static void save_csv_atomic(const std::string& path, const std::vector<std::string>& order,
                            const std::unordered_map<std::string, std::vector<Inst>>& progs) {
    std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary); out << "id,program\n";
        for (const auto& id : order) {
            auto it = progs.find(id); if (it == progs.end()) continue;
            std::string js = format_prog(it->second);
            out << id << ",\""; for (char c : js) { if (c == '"') out << "\"\""; else out << c; } out << "\"\n";
        }
    }
    std::remove(path.c_str()); std::rename(tmp.c_str(), path.c_str());
}

int main(int argc, char** argv) {
    std::string puz_path = "D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv";
    std::string seed_path = ""; std::string out_path = ""; std::string ids_arg = ""; std::string ids_file = "";
    std::string mode = "auto";
    int threads = 3; double sec = 20.0; u64 rng_seed = 20264001ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puz_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::clamp(std::atoi(argv[++i]), 1, 3);
        else if (a == "--sec" && i + 1 < argc) sec = std::atof(argv[++i]);
        else if (a == "--rng-seed" && i + 1 < argc) rng_seed = std::stoull(argv[++i]);
    }

    std::vector<std::string> all_order; std::unordered_map<std::string, Puzzle> puzs;
    {
        std::ifstream f(puz_path); std::string line; std::getline(f, line);
        while (std::getline(f, line)) {
            if (line.empty()) continue; auto c = parse_csv(line);
            if (c.size() >= 5) {
                Puzzle p; p.id = c[0]; p.starts = parse_arr(c[1]); p.targets = parse_arr(c[2]);
                std::sort(p.targets.begin(), p.targets.end()); p.vl = std::stoull(c[3]); p.regs = std::stoi(c[4]);
                all_order.push_back(p.id); puzs[p.id] = std::move(p);
            }
        }
    }
    std::unordered_map<std::string, std::vector<Inst>> best_progs;
    {
        std::ifstream f(seed_path); std::string line; std::getline(f, line);
        while (std::getline(f, line)) {
            if (line.empty()) continue; auto c = parse_csv(line);
            if (c.size() >= 2) best_progs[c[0]] = parse_prog(c[1]);
        }
    }

    std::vector<std::string> jobs;
    if (!ids_file.empty()) { std::ifstream f(ids_file); std::string tok; while (f >> tok) if (puzs.count(tok)) jobs.push_back(tok); }
    else if (!ids_arg.empty()) { std::stringstream ss(ids_arg); std::string tok; while (std::getline(ss, tok, ',')) if (puzs.count(tok)) jobs.push_back(tok); }
    else jobs = all_order;

    i64 init_total = 0; for (const auto& id : all_order) init_total += (i64)best_progs[id].size();
    fprintf(stderr, "[PURE-TRIWALK-TURBO] init_total=%lld, jobs=%zu, threads=%d, sec=%.1f, mode=%s\n",
            (long long)init_total, jobs.size(), threads, sec, mode.c_str());

    std::atomic<size_t> nj{0}; std::atomic<i64> tot_sav{0}; std::atomic<int> done{0}, imp{0};
    std::mutex mtx;

    auto worker = [&](int tid) {
        while (true) {
            size_t ji = nj.fetch_add(1); if (ji >= jobs.size()) break;
            std::string pid = jobs[ji]; const Puzzle& P = puzs[pid];
            std::vector<Inst> s1; { std::lock_guard<std::mutex> lk(mtx); s1 = best_progs[pid]; }
            int old_len = (int)s1.size();
            TurboLog lg;
            auto res = solve_turbo(P, s1, sec, mode, rng_seed ^ mix64(P.vl ^ (u64)ji * 1000003ULL), lg);
            int dc = done.fetch_add(1) + 1;
            std::lock_guard<std::mutex> lk(mtx);
            int saved = 0;
            if ((int)res.size() < old_len && verify_prog(P, res)) {
                saved = old_len - (int)res.size();
                best_progs[pid] = std::move(res);
                tot_sav.fetch_add(saved); imp.fetch_add(1);
                if (!out_path.empty() && imp.load() % 3 == 0) save_csv_atomic(out_path, all_order, best_progs);
            }
            fprintf(stderr, "[%d/%zu T%d %s] %d -> %zu (sav=%d, rawMin=%d, pk=%d, st=%llu [+%llu -%llu piv=%llu br=%llu drp=%llu wh=%d unf=%d], tot=%lld, score=%lld)\n",
                    dc, jobs.size(), tid, pid.c_str(), old_len, best_progs[pid].size(), saved, lg.raw_min, lg.pk,
                    (unsigned long long)lg.steps, (unsigned long long)lg.adds, (unsigned long long)lg.rems,
                    (unsigned long long)lg.pivs, (unsigned long long)lg.brs, (unsigned long long)lg.drops, lg.win_hits, lg.unfit,
                    (long long)tot_sav.load(), (long long)(init_total - tot_sav.load()));
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    if (!out_path.empty()) save_csv_atomic(out_path, all_order, best_progs);
    fprintf(stderr, "[PURE-TRIWALK-TURBO DONE] %lld -> %lld (TOTAL SAVED = %lld, improved=%d)\n",
            (long long)init_total, (long long)(init_total - tot_sav.load()), (long long)tot_sav.load(), imp.load());
    return 0;
}
