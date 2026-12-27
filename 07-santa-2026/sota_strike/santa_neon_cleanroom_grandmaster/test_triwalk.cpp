// 100% Clean-Room Value-Set Triple Walk (Triwalk-SA) + Breakthrough #5 Global Bridge Collapse!
// Tests:
//  1. Undirected Triple Hypergraph ({a,b,c}: a+b=c and a*b=c) with 5-us flood-fill reachability!
//  2. Breakthrough #5: Global Inv1(w) ∩ F1(V) -> instant (2->1) & (3->1) shared-bridge collapse!
//  3. Fast Inv1(w) ∩ F1(V) lateral (1->1) value swaps + Inv2(w) ∩ F1(V) (k->3) cone rewrites!
//  4. Controlled Value-Set Growth (+1/+2) + Geometric Slow-Cooling SA + Soft Register Penalty + Reverse-Beam!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_triwalk.cpp -o test_triwalk.exe

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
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

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i8  = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;
using u128 = unsigned __int128;

static constexpr int MAX_REGS = 48;
static constexpr int MAX_OPS  = 4096;
static constexpr int MAX_N    = 512;

enum Op : u8 { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3 };
static inline const char* op_str(u8 op) { static const char* s[4] = {"+","-","*","/"}; return s[op&3]; }

static inline u64 eval_op(u8 op, u64 a, u64 b, u64 vl) {
    if (!a || !b || a > vl || b > vl) return 0;
    switch (op) {
        case OP_ADD: { u128 r = (u128)a + b; return r <= vl ? (u64)r : 0; }
        case OP_SUB: return a > b ? (a - b) : 0;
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
    explicit Rng(u64 seed = 20261225ULL) {
        s[0] = splitmix64(seed); s[1] = splitmix64(seed ^ 0xdeadbeefcafebabeULL);
        if (!s[0] && !s[1]) s[0] = 1;
    }
    inline u64 next_u64() {
        u64 s0 = s[0], s1 = s[1], r = s0 + s1; s1 ^= s0;
        s[0] = std::rotl(s0, 24) ^ s1 ^ (s1 << 16); s[1] = std::rotl(s1, 37);
        return r;
    }
    inline u32 next_u32(u32 b) { return (u32)(((u128)next_u64() * b) >> 64); }
    inline double next_double() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Bits512 {
    u64 w[8];
    inline void clear() { memset(w, 0, sizeof(w)); }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline void reset(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
    inline bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void or_with(const Bits512& o) { for (int i = 0; i < 8; ++i) w[i] |= o.w[i]; }
    inline int popcount() const { int c = 0; for (int i = 0; i < 8; ++i) c += std::popcount(w[i]); return c; }
    inline int and_popcount(const Bits512& o) const { int c = 0; for (int i = 0; i < 8; ++i) c += std::popcount(w[i] & o.w[i]); return c; }
};

struct Inst { u8 op, i, j, k; };
struct Puzzle { std::string id; std::vector<u64> starts, targets; u64 vl = 0; int regs = 48; };

static bool verify_program(const Puzzle& puz, const std::vector<Inst>& prog) {
    if ((int)prog.size() > MAX_OPS) return false;
    u64 reg[MAX_REGS] = {0};
    for (size_t i = 0; i < puz.starts.size(); ++i) reg[i] = puz.starts[i];
    u32 hit = 0; int nt = (int)puz.targets.size();
    u32 full = (nt == 32) ? ~0U : ((1U << nt) - 1U);
    auto mark = [&](u64 v) {
        auto it = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
        if (it != puz.targets.end() && *it == v) hit |= (1U << (int)(it - puz.targets.begin()));
    };
    for (u64 v : puz.starts) mark(v);
    for (const auto& ins : prog) {
        if (ins.i >= MAX_REGS || ins.j >= MAX_REGS || ins.k >= MAX_REGS) return false;
        u64 v = eval_op(ins.op, reg[ins.i], reg[ins.j], puz.vl);
        if (!v) return false;
        reg[ins.k] = v; mark(v);
    }
    return hit == full;
}

// ============================================================================
// ValueDAG + Undirected Triple Flood-Fill + Order-Preserving Refresh
// ============================================================================
struct DagNode {
    u64 val = 0; u8 op = 0; i16 p0 = -1, p1 = -1; i8 tg_idx = -1; u8 is_start = 0; i32 sort_key = 0;
};

struct ValueDAG {
    int n_start = 0, n = 0;
    DagNode nodes[MAX_N];
    u32 reach_tg[MAX_N];
    u16 out_deg[MAX_N];
    std::vector<i16> children[MAX_N];
    static constexpr int HMASK = 1023;
    u64 hkey[1024]; i16 hval[1024];

    inline void clear_map() { memset(hkey, 0, sizeof(hkey)); }
    inline void map_insert(u64 v, i16 id) {
        u32 h = (u32)splitmix64(v) & HMASK;
        while (hkey[h] != 0 && hkey[h] != v) h = (h + 1) & HMASK;
        hkey[h] = v; hval[h] = id;
    }
    inline i16 find_val(u64 v) const {
        u32 h = (u32)splitmix64(v) & HMASK;
        while (hkey[h] != 0) { if (hkey[h] == v) return hval[h]; h = (h + 1) & HMASK; }
        return -1;
    }
    inline int n_comp() const { return n - n_start; }
    void rebuild_map() { clear_map(); for (int i = 0; i < n; ++i) map_insert(nodes[i].val, (i16)i); }

    double hub_potential() const {
        double s = 0.0;
        for (int i = n_start; i < n; ++i) if (out_deg[i] > 0) s += std::sqrt((double)out_deg[i]);
        return s;
    }

    void apply_order(const int* order, int m) {
        if (m != n - n_start) return;
        int remap[MAX_N]; DagNode nn[MAX_N];
        for (int i = 0; i < n_start; ++i) { remap[i] = i; nn[i] = nodes[i]; }
        for (int t = 0; t < m; ++t) { int u = order[t]; remap[u] = n_start + t; nn[n_start + t] = nodes[u]; }
        for (int i = 0; i < n; ++i) {
            nodes[i] = nn[i]; nodes[i].sort_key = i * 16;
            if (i >= n_start) {
                nodes[i].p0 = (i16)remap[nodes[i].p0]; nodes[i].p1 = (i16)remap[nodes[i].p1];
                if ((nodes[i].op == OP_ADD || nodes[i].op == OP_MUL) && nodes[i].p0 > nodes[i].p1)
                    std::swap(nodes[i].p0, nodes[i].p1);
            }
        }
        for (int i = 0; i < n; ++i) { children[i].clear(); out_deg[i] = 0; reach_tg[i] = (nodes[i].tg_idx >= 0) ? (1U << nodes[i].tg_idx) : 0; }
        for (int i = n_start; i < n; ++i) {
            int a = nodes[i].p0, b = nodes[i].p1;
            children[a].push_back((i16)i); out_deg[a]++;
            if (b != a) { children[b].push_back((i16)i); out_deg[b]++; }
        }
        for (int i = n - 1; i >= n_start; --i) { reach_tg[nodes[i].p0] |= reach_tg[i]; reach_tg[nodes[i].p1] |= reach_tg[i]; }
        rebuild_map();
    }

    bool refresh(const Puzzle& puz) {
        int indeg[MAX_N];
        for (int i = 0; i < n; ++i) { children[i].clear(); indeg[i] = 0; out_deg[i] = 0; }
        for (int i = n_start; i < n; ++i) {
            int a = nodes[i].p0, b = nodes[i].p1;
            if (a < 0 || a >= n || b < 0 || b >= n || a == i || b == i) return false;
            children[a].push_back((i16)i); indeg[i]++;
            if (b != a) { children[b].push_back((i16)i); indeg[i]++; }
        }
        using P = std::pair<i32, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        for (int i = 0; i < n_start; ++i) pq.push({nodes[i].sort_key, i});
        int order[MAX_N], qt = 0;
        while (!pq.empty()) {
            int u = pq.top().second; pq.pop();
            order[qt++] = u;
            for (i16 c : children[u]) if (--indeg[c] == 0) pq.push({nodes[c].sort_key, c});
        }
        if (qt != n) return false;
        for (int i = 0; i < n; ++i) reach_tg[i] = 0;
        for (int k = n - 1; k >= 0; --k) {
            int u = order[k];
            if (nodes[u].tg_idx >= 0) reach_tg[u] |= (1U << nodes[u].tg_idx);
            if (u >= n_start && reach_tg[u] != 0) {
                reach_tg[nodes[u].p0] |= reach_tg[u]; reach_tg[nodes[u].p1] |= reach_tg[u];
            }
        }
        int nt = (int)puz.targets.size();
        u32 all_tg = (nt == 32) ? ~0U : ((1U << nt) - 1U);
        u32 cov = 0;
        for (int i = 0; i < n; ++i) if (nodes[i].tg_idx >= 0) cov |= (1U << nodes[i].tg_idx);
        if (cov != all_tg) return false;

        int remap[MAX_N]; DagNode nn[MAX_N]; int cnt = 0;
        for (int k = 0; k < n; ++k) {
            int u = order[k];
            if (u < n_start || reach_tg[u] != 0) { remap[u] = cnt; nn[cnt++] = nodes[u]; }
            else remap[u] = -1;
        }
        n = cnt;
        for (int i = 0; i < n; ++i) {
            nodes[i] = nn[i]; nodes[i].sort_key = i * 16;
            if (i >= n_start) {
                nodes[i].p0 = (i16)remap[nodes[i].p0]; nodes[i].p1 = (i16)remap[nodes[i].p1];
                if ((nodes[i].op == OP_ADD || nodes[i].op == OP_MUL) && nodes[i].p0 > nodes[i].p1)
                    std::swap(nodes[i].p0, nodes[i].p1);
            }
        }
        for (int i = 0; i < n; ++i) { children[i].clear(); out_deg[i] = 0; reach_tg[i] = (nodes[i].tg_idx >= 0) ? (1U << nodes[i].tg_idx) : 0; }
        for (int i = n_start; i < n; ++i) {
            int a = nodes[i].p0, b = nodes[i].p1;
            children[a].push_back((i16)i); out_deg[a]++;
            if (b != a) { children[b].push_back((i16)i); out_deg[b]++; }
        }
        for (int i = n - 1; i >= n_start; --i) { reach_tg[nodes[i].p0] |= reach_tg[i]; reach_tg[nodes[i].p1] |= reach_tg[i]; }
        rebuild_map();
        return true;
    }

    void compute_descendants(Bits512 desc[MAX_N]) const {
        for (int i = n - 1; i >= 0; --i) {
            desc[i].clear(); desc[i].set(i);
            for (i16 c : children[i]) desc[i].or_with(desc[c]);
        }
    }

    // UNDIRECTED VALUE-SET FLOOD-FILL:
    // Given an arbitrary set of values `vals` (starts 0..n_start-1 first!), discover ALL undirected triples
    // {a,b,c} (a+b=c and a*b=c) and derive a valid DAG reaching ALL targets if one exists!
    // Uses existing sort_key hint so order stays register-friendly!
    static bool derive_from_valueset(const Puzzle& puz, const std::vector<std::pair<u64, i32>>& vals_with_key, ValueDAG& out) {
        int m = (int)vals_with_key.size();
        if (m >= MAX_N) return false;
        out.n_start = (int)puz.starts.size();
        out.n = m;
        out.clear_map();
        auto tg_idx = [&](u64 v) -> i8 {
            auto it = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
            return (it != puz.targets.end() && *it == v) ? (i8)(it - puz.targets.begin()) : -1;
        };
        for (int i = 0; i < m; ++i) {
            out.nodes[i] = {vals_with_key[i].first, 0, -1, -1, tg_idx(vals_with_key[i].first), (u8)(i < out.n_start ? 1 : 0), vals_with_key[i].second};
            out.map_insert(vals_with_key[i].first, (i16)i);
        }
        // Flood-fill from starts using priority queue by sort_key!
        bool reached[MAX_N] = {false};
        int rlist[MAX_N], nr = 0;
        // Track ready unreached nodes
        bool in_pq[MAX_N] = {false};
        using P = std::pair<i32, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        auto mark_ready = [&](int id, u8 op, int a, int b) {
            if (id < out.n_start || reached[id] || in_pq[id]) return;
            out.nodes[id].op = op; out.nodes[id].p0 = (i16)a; out.nodes[id].p1 = (i16)b;
            in_pq[id] = true;
            pq.push({out.nodes[id].sort_key, id});
        };
        for (int i = 0; i < out.n_start; ++i) { reached[i] = true; rlist[nr++] = i; }
        // Seed self-ops and start-start ops!
        auto expand_new = [&](int u) {
            u64 a = out.nodes[u].val;
            // Self ops
            if (a <= puz.vl - a) { i16 c = out.find_val(a + a); if (c >= 0) mark_ready(c, OP_ADD, u, u); }
            if ((u128)a * a <= puz.vl) { i16 c = out.find_val(a * a); if (c >= 0) mark_ready(c, OP_MUL, u, u); }
            { i16 c = out.find_val(1); if (c >= 0) mark_ready(c, OP_DIV, u, u); }
            for (int ii = 0; ii < nr - 1; ++ii) {
                int v = rlist[ii];
                u64 b = out.nodes[v].val;
                if (a <= puz.vl - b) { i16 c = out.find_val(a + b); if (c >= 0) mark_ready(c, OP_ADD, u, v); }
                if (a > b) {
                    i16 c = out.find_val(a - b); if (c >= 0) mark_ready(c, OP_SUB, u, v);
                    if (a % b == 0) { i16 d = out.find_val(a / b); if (d >= 0) mark_ready(d, OP_DIV, u, v); }
                } else if (b > a) {
                    i16 c = out.find_val(b - a); if (c >= 0) mark_ready(c, OP_SUB, v, u);
                    if (b % a == 0) { i16 d = out.find_val(b / a); if (d >= 0) mark_ready(d, OP_DIV, v, u); }
                }
                if ((u128)a * b <= puz.vl) { i16 c = out.find_val(a * b); if (c >= 0) mark_ready(c, OP_MUL, u, v); }
            }
        };
        // Initial pairs among starts
        for (int i = 0; i < out.n_start; ++i) {
            u64 a = out.nodes[i].val;
            if (a <= puz.vl - a) { i16 c = out.find_val(a + a); if (c >= 0) mark_ready(c, OP_ADD, i, i); }
            if ((u128)a * a <= puz.vl) { i16 c = out.find_val(a * a); if (c >= 0) mark_ready(c, OP_MUL, i, i); }
            { i16 c = out.find_val(1); if (c >= 0) mark_ready(c, OP_DIV, i, i); }
            for (int j = i + 1; j < out.n_start; ++j) {
                u64 b = out.nodes[j].val;
                if (a <= puz.vl - b) { i16 c = out.find_val(a + b); if (c >= 0) mark_ready(c, OP_ADD, i, j); }
                if (a > b) {
                    i16 c = out.find_val(a - b); if (c >= 0) mark_ready(c, OP_SUB, i, j);
                    if (a % b == 0) { i16 d = out.find_val(a / b); if (d >= 0) mark_ready(d, OP_DIV, i, j); }
                } else if (b > a) {
                    i16 c = out.find_val(b - a); if (c >= 0) mark_ready(c, OP_SUB, j, i);
                    if (b % a == 0) { i16 d = out.find_val(b / a); if (d >= 0) mark_ready(d, OP_DIV, j, i); }
                }
                if ((u128)a * b <= puz.vl) { i16 c = out.find_val(a * b); if (c >= 0) mark_ready(c, OP_MUL, i, j); }
            }
        }
        while (!pq.empty()) {
            int u = pq.top().second; pq.pop();
            if (reached[u]) continue;
            reached[u] = true;
            rlist[nr++] = u;
            expand_new(u);
        }
        // Check all targets reached!
        for (u64 t : puz.targets) {
            i16 id = out.find_val(t);
            if (id < 0 || !reached[id]) return false;
        }
        // Strip unreached nodes cleanly before refresh
        int remap[MAX_N]; DagNode nn[MAX_N]; int cnt = 0;
        for (int i = 0; i < m; ++i) {
            if (reached[i]) { remap[i] = cnt; nn[cnt++] = out.nodes[i]; }
            else remap[i] = -1;
        }
        out.n = cnt;
        for (int i = 0; i < cnt; ++i) {
            out.nodes[i] = nn[i];
            if (i >= out.n_start) {
                out.nodes[i].p0 = (i16)remap[out.nodes[i].p0];
                out.nodes[i].p1 = (i16)remap[out.nodes[i].p1];
            }
        }
        return out.refresh(puz);
    }

    static bool from_program(const Puzzle& puz, const std::vector<Inst>& prog, ValueDAG& dag) {
        dag.n_start = (int)puz.starts.size(); dag.n = dag.n_start; dag.clear_map();
        auto tg_idx = [&](u64 v) -> i8 {
            auto it = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
            return (it != puz.targets.end() && *it == v) ? (i8)(it - puz.targets.begin()) : -1;
        };
        int reg[MAX_REGS]; memset(reg, -1, sizeof(reg));
        for (int i = 0; i < dag.n_start; ++i) {
            dag.nodes[i] = {puz.starts[i], 0, -1, -1, tg_idx(puz.starts[i]), 1, i * 16};
            dag.map_insert(puz.starts[i], (i16)i); reg[i] = i;
        }
        for (const auto& ins : prog) {
            int ai = reg[ins.i], bi = reg[ins.j]; if (ai < 0 || bi < 0) return false;
            u64 v = eval_op(ins.op, dag.nodes[ai].val, dag.nodes[bi].val, puz.vl); if (!v) return false;
            i16 ex = dag.find_val(v);
            if (ex >= 0) reg[ins.k] = ex;
            else {
                if (dag.n >= MAX_N) return false;
                int id = dag.n++;
                dag.nodes[id] = {v, ins.op, (i16)ai, (i16)bi, tg_idx(v), 0, id * 16};
                dag.map_insert(v, (i16)id); reg[ins.k] = id;
            }
        }
        return dag.refresh(puz);
    }
};

// ============================================================================
// Fast Register Scheduler (Identity + Forward Confluent + Reverse Confluent)
// ============================================================================
struct SchedResult { int peak = 999; int order[MAX_N]; int m = 0; };

static int eval_order_peak(const ValueDAG& dag, const int* order, int m, std::vector<Inst>* out_prog = nullptr) {
    int n = dag.n, last_use[MAX_N];
    for (int i = 0; i < n; ++i) last_use[i] = -1;
    for (int t = 0; t < m; ++t) { int u = order[t]; last_use[dag.nodes[u].p0] = t; last_use[dag.nodes[u].p1] = t; }
    int live = 0;
    for (int i = 0; i < dag.n_start; ++i) if (last_use[i] >= 0) ++live;
    int peak = std::max(dag.n_start, live);
    for (int t = 0; t < m; ++t) {
        int u = order[t], a = dag.nodes[u].p0, b = dag.nodes[u].p1;
        int freed = (last_use[a] == t ? 1 : 0) + ((b != a && last_use[b] == t) ? 1 : 0);
        int sp = freed > 0 ? live : live + 1;
        if (sp > peak) peak = sp;
        live -= freed;
        if (last_use[u] >= 0) ++live;
    }
    if (out_prog && peak <= MAX_REGS) {
        out_prog->clear(); out_prog->reserve(m);
        u64 fm = (1ULL << MAX_REGS) - 1ULL;
        int reg_of[MAX_N]; memset(reg_of, -1, n * sizeof(int));
        for (int i = 0; i < dag.n_start; ++i) { reg_of[i] = i; if (last_use[i] >= 0) fm &= ~(1ULL << i); }
        for (int t = 0; t < m; ++t) {
            int u = order[t], a = dag.nodes[u].p0, b = dag.nodes[u].p1;
            int ra = reg_of[a], rb = reg_of[b];
            if (last_use[a] == t) fm |= (1ULL << ra);
            if (b != a && last_use[b] == t) fm |= (1ULL << rb);
            if (!fm) return MAX_REGS + 1;
            int rk = std::countr_zero(fm);
            out_prog->push_back({dag.nodes[u].op, (u8)ra, (u8)rb, (u8)rk});
            if (last_use[u] >= 0) { fm &= ~(1ULL << rk); reg_of[u] = rk; }
        }
    }
    return peak;
}

static SchedResult schedule_fwd(const ValueDAG& dag, int mode) {
    SchedResult res; int n = dag.n, ns = dag.n_start, m = n - ns; res.m = m;
    if (!m) { res.peak = ns; return res; }
    int indeg[MAX_N]; u16 rc[MAX_N];
    for (int i = 0; i < n; ++i) { indeg[i] = 0; rc[i] = dag.out_deg[i]; }
    int ready[MAX_N], nr = 0;
    for (int i = ns; i < n; ++i) {
        int a = dag.nodes[i].p0, b = dag.nodes[i].p1;
        if (a >= ns) indeg[i]++; if (b != a && b >= ns) indeg[i]++;
        if (indeg[i] == 0) ready[nr++] = i;
    }
    int live = 0; for (int i = 0; i < ns; ++i) if (rc[i] > 0) ++live;
    int peak = std::max(ns, live), op = 0;
    auto place = [&](int ri) {
        int u = ready[ri]; ready[ri] = ready[--nr];
        int a = dag.nodes[u].p0, b = dag.nodes[u].p1;
        int freed = (--rc[a] == 0 ? 1 : 0) + ((b != a && --rc[b] == 0) ? 1 : 0);
        int sp = freed > 0 ? live : live + 1; if (sp > peak) peak = sp;
        live -= freed; if (rc[u] > 0) ++live;
        res.order[op++] = u;
        for (i16 c : dag.children[u]) if (--indeg[c] == 0) ready[nr++] = c;
    };
    while (nr > 0) {
        int fi = -1;
        for (int i = 0; i < nr; ++i) {
            int u = ready[i], a = dag.nodes[u].p0, b = dag.nodes[u].p1;
            int fr = (rc[a]==1?1:0) + ((b!=a && rc[b]==1)?1:0);
            int dL = -fr + (rc[u]>0?1:0);
            if (dL < 0 || (dL == 0 && rc[u] == 0 && live + 1 <= peak)) { fi = i; break; }
        }
        if (fi >= 0) { place(fi); continue; }
        int bi = 0; double bsc = 1e18;
        for (int i = 0; i < nr; ++i) {
            int u = ready[i], a = dag.nodes[u].p0, b = dag.nodes[u].p1;
            int fr = (rc[a]==1?1:0) + ((b!=a && rc[b]==1)?1:0);
            int sp = fr > 0 ? live : live + 1;
            int dL = -fr + (rc[u]>0?1:0);
            double sc = std::max(0, sp - peak) * 1000.0 + dL * (mode == 0 ? 40.0 : 20.0)
                        + std::min((int)rc[a], (int)rc[b]) * (mode == 0 ? 2.0 : 0.5) + u * (mode == 0 ? 0.08 : 1.0);
            if (sc < bsc) { bsc = sc; bi = i; }
        }
        place(bi);
    }
    res.peak = eval_order_peak(dag, res.order, m);
    return res;
}

static SchedResult schedule_fast(const ValueDAG& dag) {
    SchedResult best; best.m = dag.n_comp();
    for (int i = 0; i < best.m; ++i) best.order[i] = dag.n_start + i;
    best.peak = eval_order_peak(dag, best.order, best.m);
    if (best.peak <= MAX_REGS) return best;
    for (int fm = 0; fm < 2; ++fm) {
        SchedResult r = schedule_fwd(dag, fm);
        if (r.peak < best.peak) { best = r; if (best.peak <= MAX_REGS) return best; }
    }
    return best;
}

// ============================================================================
// Fast F1 Hash Table storing up to TWO disjoint producers per value!
// ============================================================================
struct F1Prod {
    u32 raw = 0;
    static inline F1Prod pack(u8 op, int a, int b) { return { (1U<<31)|((u32)op<<20)|((u32)a<<10)|(u32)b }; }
    inline bool valid() const { return (raw >> 31) != 0; }
    inline u8 op() const { return (raw >> 20) & 3U; }
    inline int a() const { return (raw >> 10) & 1023U; }
    inline int b() const { return raw & 1023U; }
};

struct FastF1 {
    static constexpr u32 HSIZE = 1U << 19;
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 16;
    static constexpr u32 BMASK = BWORDS - 1;
    std::vector<u64> bloom, key;
    std::vector<u32> gen;
    std::vector<F1Prod> p1, p2;
    u32 cur_gen = 1;
    FastF1() : bloom(BWORDS, 0), key(HSIZE, 0), gen(HSIZE, 0), p1(HSIZE), p2(HSIZE) {}

    inline void badd(u64 h) {
        u32 idx = (u32)(h >> 32) & BMASK;
        bloom[idx] |= (1ULL << (h & 63)) | (1ULL << ((h >> 6) & 63)) | (1ULL << ((h >> 12) & 63));
    }
    inline bool bmay(u64 h) const {
        u32 idx = (u32)(h >> 32) & BMASK;
        u64 m = (1ULL << (h & 63)) | (1ULL << ((h >> 6) & 63)) | (1ULL << ((h >> 12) & 63));
        return (bloom[idx] & m) == m;
    }
    inline bool lookup(u64 v, const Bits512& forb, F1Prod& out) const {
        u64 h = splitmix64(v);
        if (!bmay(h)) return false;
        u32 s = (u32)h & HMASK;
        while (gen[s] == cur_gen) {
            if (key[s] == v) {
                if (p1[s].valid() && !forb.test(p1[s].a()) && !forb.test(p1[s].b())) { out = p1[s]; return true; }
                if (p2[s].valid() && !forb.test(p2[s].a()) && !forb.test(p2[s].b())) { out = p2[s]; return true; }
                return false;
            }
            s = (s + 1) & HMASK;
        }
        return false;
    }
    void build(const ValueDAG& dag, u64 vl) {
        if (++cur_gen == 0) { memset(gen.data(), 0, HSIZE * sizeof(u32)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        auto ins = [&](u64 v, u8 op, int a, int b) {
            if (!v || v > vl) return;
            u64 h = splitmix64(v);
            u32 s = (u32)h & HMASK;
            while (gen[s] == cur_gen) {
                if (key[s] == v) {
                    if (!p2[s].valid() && a != p1[s].a() && a != p1[s].b() && b != p1[s].a() && b != p1[s].b())
                        p2[s] = F1Prod::pack(op, a, b);
                    return;
                }
                s = (s + 1) & HMASK;
            }
            badd(h); gen[s] = cur_gen; key[s] = v; p1[s] = F1Prod::pack(op, a, b); p2[s] = {0};
        };
        int n = dag.n;
        for (int i = 0; i < n; ++i) {
            u64 a = dag.nodes[i].val;
            if (a <= vl - a) ins(a + a, OP_ADD, i, i);
            if ((u128)a * a <= vl) ins(a * a, OP_MUL, i, i);
            ins(1, OP_DIV, i, i);
            for (int j = i + 1; j < n; ++j) {
                u64 b = dag.nodes[j].val;
                if (a <= vl - b) ins(a + b, OP_ADD, i, j);
                if (a > b) { ins(a - b, OP_SUB, i, j); if (a % b == 0) ins(a / b, OP_DIV, i, j); }
                else if (b > a) { ins(b - a, OP_SUB, j, i); if (b % a == 0) ins(b / a, OP_DIV, j, i); }
                if ((u128)a * b <= vl) ins(a * b, OP_MUL, i, j);
            }
        }
    }
};

// Enumerate Inv1(W, V \ forb) ∩ F1(V \ forb)!
struct Inv1Hit {
    u64 z;
    F1Prod z_prod;
    u8 w_op;
    bool z_left;
    int partner;
};

static void find_inv1_f1_hits(const ValueDAG& dag, const FastF1& f1, const Bits512& forb, u64 W, u64 vl,
                              std::vector<Inv1Hit>& hits, int max_hits = 64) {
    hits.clear();
    int n = dag.n;
    F1Prod zp;
    auto chk = [&](u64 z, u8 op, bool z_left, int partner) {
        if (z == 0 || z == W || z > vl) return;
        if (f1.lookup(z, forb, zp)) {
            hits.push_back({z, zp, op, z_left, partner});
        }
    };
    for (int a = 0; a < n && (int)hits.size() < max_hits; ++a) {
        if (forb.test(a)) continue;
        u64 va = dag.nodes[a].val;
        if (W > va) chk(W - va, OP_ADD, true, a);
        if (W <= vl - va) chk(W + va, OP_SUB, true, a);
        if (va > W) chk(va - W, OP_SUB, false, a);
        if (va >= 2 && W % va == 0) chk(W / va, OP_MUL, true, a);
        if (va >= 2 && (u128)W * va <= vl) chk(W * va, OP_DIV, true, a);
        if (va > W && va % W == 0) chk(va / W, OP_DIV, false, a);
    }
}

// ============================================================================
// CSV Loaders
// ============================================================================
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

// ============================================================================
// Run Triwalk-SA + Breakthrough #5 on ONE puzzle!
// ============================================================================
static void run_triwalk(const Puzzle& puz, const std::vector<Inst>& seed_prog, double budget_sec) {
    auto t0 = std::chrono::steady_clock::now();
    auto elap = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    Rng rng(20261225ULL ^ splitmix64(puz.vl));
    ValueDAG best_dag;
    ValueDAG::from_program(puz, seed_prog, best_dag);
    std::vector<Inst> best_prog = seed_prog;

    ValueDAG cur = best_dag;
    SchedResult cur_sr = schedule_fast(cur);
    int cur_peak = cur_sr.peak;
    double cur_hub = cur.hub_potential();

    FastF1 f1;
    bool f1_dirty = true;
    Bits512 desc[MAX_N];
    bool desc_dirty = true;
    auto ensure_f1 = [&]() { if (f1_dirty) { f1.build(cur, puz.vl); f1_dirty = false; } };
    auto ensure_desc = [&]() { if (desc_dirty) { cur.compute_descendants(desc); desc_dirty = false; } };

    int iters = 0, acc = 0, b5_hits = 0, flood_hits = 0, swap_hits = 0, grow_hits = 0;
    int min_unconstrained = cur.n_comp();
    int min_peak_at_best = cur_peak;

    auto try_commit = [&](ValueDAG& trial, double temp, double w_reg) -> bool {
        if (!trial.refresh(puz)) return false;
        SchedResult tsr = schedule_fast(trial);
        if (trial.n_comp() < min_unconstrained) {
            min_unconstrained = trial.n_comp();
            min_peak_at_best = tsr.peak;
            std::cout << "  [" << puz.id << " " << std::fixed << std::setprecision(2) << elap()
                      << "s] UNCONSTRAINED BEST: " << min_unconstrained << " (peak=" << tsr.peak << ", it=" << iters << ")\n" << std::flush;
        }
        if (trial.n_comp() < (int)best_prog.size() && tsr.peak <= MAX_REGS) {
            std::vector<Inst> prog;
            if (eval_order_peak(trial, tsr.order, tsr.m, &prog) <= MAX_REGS && verify_program(puz, prog)) {
                best_prog = std::move(prog);
                trial.apply_order(tsr.order, tsr.m);
                best_dag = trial;
                std::cout << "  [" << puz.id << " " << std::fixed << std::setprecision(2) << elap()
                          << "s] FEASIBLE BEST: " << best_prog.size() << " (it=" << iters << ", peak=" << tsr.peak << ")\n" << std::flush;
            }
        }
        // Temporarily disable reg constraint to isolate pure arithmetic compression power!
        double thub = trial.hub_potential();
        auto E = [&](int nc, double hp, int pk) {
            (void)pk;
            return (double)nc + 0.05 * hp;
        };
        double dE = E(trial.n_comp(), thub, tsr.peak) - E(cur.n_comp(), cur_hub, cur_peak);
        if (dE <= 0.0 || (temp > 1e-6 && rng.next_double() < std::exp(-dE / temp))) {
            cur = trial; cur_sr = tsr; cur_peak = tsr.peak; cur_hub = thub;
            f1_dirty = true; desc_dirty = true; ++acc;
            return true;
        }
        return false;
    };

    // Breakthrough #5: Global Shared-Bridge Collapse Sweep!
    auto do_bridge_collapse = [&](double temp, double w_reg) -> bool {
        ensure_f1(); ensure_desc();
        struct Use { int w; int partner; u8 op; bool z_left; F1Prod zp; };
        std::unordered_map<u64, std::vector<Use>> users;
        users.reserve(4096);
        std::vector<Inv1Hit> hits;

        for (int w = cur.n_start; w < cur.n; ++w) {
            int p0 = cur.nodes[w].p0, p1 = cur.nodes[w].p1;
            int excl_p = 0;
            if (p0 >= cur.n_start && cur.nodes[p0].tg_idx < 0 && cur.out_deg[p0] == 1) ++excl_p;
            if (p1 != p0 && p1 >= cur.n_start && cur.nodes[p1].tg_idx < 0 && cur.out_deg[p1] == 1) ++excl_p;
            if (excl_p == 0) continue;

            find_inv1_f1_hits(cur, f1, desc[w], cur.nodes[w].val, puz.vl, hits, 48);
            for (const auto& h : hits) {
                // Skip if z is already in cur as one of w's current parents!
                if (h.z == cur.nodes[p0].val || h.z == cur.nodes[p1].val) continue;
                // Instant (2->1) single-node collapse if w has 2 exclusive parents (or 1 exclusive parent with exclusive grandparent)!
                bool big_save = (excl_p >= 2);
                if (!big_save && excl_p == 1) {
                    int ep = (p0 >= cur.n_start && cur.nodes[p0].tg_idx < 0 && cur.out_deg[p0] == 1) ? p0 : p1;
                    int gp0 = cur.nodes[ep].p0, gp1 = cur.nodes[ep].p1;
                    if ((gp0 >= cur.n_start && cur.nodes[gp0].tg_idx < 0 && cur.out_deg[gp0] == 1) ||
                        (gp1 >= cur.n_start && cur.nodes[gp1].tg_idx < 0 && cur.out_deg[gp1] == 1)) big_save = true;
                }
                if (big_save && cur.find_val(h.z) < 0 && cur.n < MAX_N - 2) {
                    ValueDAG trial = cur;
                    int zid = trial.n++;
                    trial.nodes[zid] = {h.z, h.z_prod.op(), (i16)h.z_prod.a(), (i16)h.z_prod.b(), -1, 0, trial.nodes[w].sort_key - 1};
                    trial.map_insert(h.z, (i16)zid);
                    trial.nodes[w].op = h.w_op;
                    trial.nodes[w].p0 = h.z_left ? (i16)zid : (i16)h.partner;
                    trial.nodes[w].p1 = h.z_left ? (i16)h.partner : (i16)zid;
                    if (try_commit(trial, temp, w_reg)) { ++b5_hits; return true; }
                }
                if (cur.find_val(h.z) < 0) {
                    users[h.z].push_back({w, h.partner, h.w_op, h.z_left, h.z_prod});
                }
            }
        }
        // Check ALL bridges z used by >= 2 distinct nodes w1, w2!
        for (const auto& [z, vec] : users) {
            if (vec.size() < 2) continue;
            // Pick up to 3 mutually compatible uses (not creating cycle with z_prod!)
            F1Prod zp = vec[0].zp;
            std::vector<Use> good;
            for (const auto& u : vec) {
                if (desc[u.w].test(zp.a()) || desc[u.w].test(zp.b())) continue;
                bool dup_w = false;
                for (const auto& g : good) if (g.w == u.w) { dup_w = true; break; }
                if (!dup_w) good.push_back(u);
                if (good.size() >= 3) break;
            }
            if (good.size() < 2 || cur.n >= MAX_N - 2) continue;
            ValueDAG trial = cur;
            int zid = trial.n++;
            i32 min_sk = 1000000;
            for (const auto& g : good) min_sk = std::min(min_sk, trial.nodes[g.w].sort_key);
            trial.nodes[zid] = {z, zp.op(), (i16)zp.a(), (i16)zp.b(), -1, 0, min_sk - 1};
            trial.map_insert(z, (i16)zid);
            for (const auto& g : good) {
                trial.nodes[g.w].op = g.op;
                trial.nodes[g.w].p0 = g.z_left ? (i16)zid : (i16)g.partner;
                trial.nodes[g.w].p1 = g.z_left ? (i16)g.partner : (i16)zid;
            }
            if (try_commit(trial, temp, w_reg)) { ++b5_hits; return true; }
        }
        return false;
    };

    // Initial Breakthrough #5 sweep!
    while (do_bridge_collapse(0.0, 20.0) && elap() < budget_sec * 0.25) {}

    std::vector<Inv1Hit> hits;
    while (elap() < budget_sec) {
        ++iters;
        double frac = std::min(1.0, elap() / budget_sec);
        double temp = 1.1 * std::pow(0.03 / 1.1, frac);
        double w_reg = (frac < 0.4) ? 0.6 : (frac < 0.75 ? 2.5 : 15.0);

        u32 mv = rng.next_u32(100);
        if (mv < 5) {
            do_bridge_collapse(temp, w_reg);
        } else if (mv < 65) {
            // FAST (1->1) / (2->1) Value-Set Swap via Inv1(w) ∩ F1(V)!
            // Also permits GROW (+1) when w had 0 exclusive parents at high T!
            ensure_f1(); ensure_desc();
            int w = cur.n_start + (int)rng.next_u32((u32)cur.n_comp());
            find_inv1_f1_hits(cur, f1, desc[w], cur.nodes[w].val, puz.vl, hits, 32);
            if (hits.empty()) continue;
            // Filter out current parents so we ALWAYS make a genuine non-trivial move!
            int p0 = cur.nodes[w].p0, p1 = cur.nodes[w].p1;
            int pick = -1;
            // First check if any hit z is ALREADY in cur (free 1-op rewire!)
            for (int i = 0; i < (int)hits.size(); ++i) {
                if (hits[i].z != cur.nodes[p0].val && hits[i].z != cur.nodes[p1].val) {
                    i16 ex = cur.find_val(hits[i].z);
                    if (ex >= 0 && !desc[w].test(ex)) { pick = i; break; }
                }
            }
            if (pick < 0) {
                for (int tries = 0; tries < 4; ++tries) {
                    int idx = (int)rng.next_u32((u32)hits.size());
                    if (hits[idx].z != cur.nodes[p0].val && hits[idx].z != cur.nodes[p1].val) { pick = idx; break; }
                }
            }
            if (pick < 0) continue;
            const auto& h = hits[pick];
            ValueDAG trial = cur;
            i16 zid = trial.find_val(h.z);
            if (zid < 0) {
                if (trial.n >= MAX_N - 2) continue;
                zid = (i16)(trial.n++);
                trial.nodes[zid] = {h.z, h.z_prod.op(), (i16)h.z_prod.a(), (i16)h.z_prod.b(), -1, 0, trial.nodes[w].sort_key - 1};
                trial.map_insert(h.z, zid);
            }
            trial.nodes[w].op = h.w_op;
            trial.nodes[w].p0 = h.z_left ? zid : (i16)h.partner;
            trial.nodes[w].p1 = h.z_left ? (i16)h.partner : zid;
            int old_n = cur.n_comp();
            if (try_commit(trial, temp, w_reg)) {
                if (cur.n_comp() > old_n) ++grow_hits;
                else ++swap_hits;
            }
        } else {
            // UNDIRECTED VALUE-SET DELETE-1 / FLOOD-FILL REVERSAL!
            // Try deleting a random non-target node u and re-deriving V \ {u} in ANY triple orientation!
            int cands[MAX_N], nc = 0;
            for (int i = cur.n_start; i < cur.n; ++i) if (cur.nodes[i].tg_idx < 0) cands[nc++] = i;
            if (!nc) continue;
            int u = cands[rng.next_u32((u32)nc)];
            std::vector<std::pair<u64, i32>> vs;
            vs.reserve(cur.n - 1);
            for (int i = 0; i < cur.n; ++i) if (i != u) vs.push_back({cur.nodes[i].val, cur.nodes[i].sort_key});
            ValueDAG trial;
            if (ValueDAG::derive_from_valueset(puz, vs, trial)) {
                if (try_commit(trial, temp, w_reg)) ++flood_hits;
            }
        }
    }
    std::cout << "[DONE " << puz.id << "] " << seed_prog.size() << " -> " << best_prog.size()
              << " (saved=" << ((int)seed_prog.size() - (int)best_prog.size())
              << ", it=" << iters << ", acc=" << acc << ", b5=" << b5_hits
              << ", swap=" << swap_hits << ", grow=" << grow_hits << ", flood=" << flood_hits << ")\n" << std::flush;
}

int main() {
    std::unordered_map<std::string, Puzzle> puzs;
    {
        std::ifstream in("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv");
        std::string line; std::getline(in, line);
        while (std::getline(in, line)) {
            auto cols = parse_csv(line);
            if (cols.size() >= 5 && (cols[0]=="scored_0182" || cols[0]=="scored_0369" || cols[0]=="scored_0744")) {
                puzs[cols[0]] = {cols[0], parse_arr(cols[1]), parse_arr(cols[2]), std::stoull(cols[3]), 48};
            }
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
    std::vector<std::thread> ths;
    for (std::string pid : {"scored_0182", "scored_0369", "scored_0744"}) {
        ths.emplace_back([&, pid]() { run_triwalk(puzs[pid], progs[pid], 10.0); });
    }
    for (auto& t : ths) t.join();
    return 0;
}
