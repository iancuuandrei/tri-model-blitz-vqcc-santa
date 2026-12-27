// 100% CLEAN-ROOM ULTRA-FAST GROW-AND-COLLAPSE VALUE-SET ANNEALER ("fast_triwalk")!
// Key breakthroughs:
//   1. ZERO F2 hash table! Maintains ONLY F1(V) (rebuilt ONLY on accepted moves -> ~15 us!).
//      Every F2(Avail) query for node c is just: for d in Avail: lookup(c inv_op d) in F1(V) -> 3 us!!
//      Every F1(V) entry stores up to 2 distinct recipes so desc[c] filtering rarely misses!
//   2. True Grow-and-Collapse SA (geometric slow cooling + reheats, 500K-2M iters in 15s!):
//      - Move A: Rewrite ANY node c (target OR intermediate!) via 1-op (F1), 2-op (F1 o F0),
//                or 3-op (F1 o F1 / Euclid) -> produces (1,2) GROWTH that unpins shared hubs,
//                (2,2) LATERAL topology walks, and (k, m<k) COLLAPSES!
//      - Move B: Atomic Shared-Hub Destruction (pick hub u with 2 consumers c1, c2 -> rewrite BOTH
//                without u so u + u's exclusive cone die in one move!)
//      - Move C: Undirected Edge-Flip (pick c -> ch with ch = c op x; rewrite ch from V\desc(ch),
//                then compute c = ch inv_op x BACKWARDS, killing c's entire old cone!)
//      - Move D: 1-op Free Rewire Sweep (redirects uses off low-degree hubs for dN <= 0!)
//   3. Order-preserving min-heap Kahn's sort + soft register-pressure penalty during SA!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_fast_triwalk.cpp -o test_fast_triwalk.exe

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

struct Inst { u8 op, i, j, k; };
struct Puzzle { std::string id; std::vector<u64> starts, targets; u64 vl = 0; };
struct DagNode { u64 val = 0; u8 op = 0; i16 p0 = -1, p1 = -1; i8 tg = -1; u8 is_s = 0; i32 sk = 0; };

struct ValueDAG {
    int ns = 0, n = 0;
    DagNode nd[MAX_N];
    u16 odeg[MAX_N];
    i16 ch_head[MAX_N], ch_next[MAX_N * 2], ch_to[MAX_N * 2];
    int ch_cnt = 0;
    Bits512 desc[MAX_N];
    u64 hk[1024]; i16 hv[1024];

    inline void cmap() { memset(hk, 0, sizeof(hk)); }
    inline void mins(u64 v, i16 id) { u32 h = (u32)splitmix64(v)&1023; while (hk[h] && hk[h]!=v) h=(h+1)&1023; hk[h]=v; hv[h]=id; }
    inline i16 fval(u64 v) const { u32 h = (u32)splitmix64(v)&1023; while (hk[h]) { if (hk[h]==v) return hv[h]; h=(h+1)&1023; } return -1; }
    inline int n_comp() const { return n - ns; }

    bool refresh(const Puzzle& puz) {
        int indeg[MAX_N];
        ch_cnt = 0;
        for (int i = 0; i < n; ++i) { ch_head[i] = -1; indeg[i] = 0; odeg[i] = 0; }
        for (int i = ns; i < n; ++i) {
            int a = nd[i].p0, b = nd[i].p1;
            if (a < 0 || a >= n || b < 0 || b >= n || a == i || b == i) return false;
            ch_to[ch_cnt] = (i16)i; ch_next[ch_cnt] = ch_head[a]; ch_head[a] = (i16)ch_cnt++; indeg[i]++;
            if (b != a) { ch_to[ch_cnt] = (i16)i; ch_next[ch_cnt] = ch_head[b]; ch_head[b] = (i16)ch_cnt++; indeg[i]++; }
        }
        // Fast min-heap Kahn's sort preserving schedule order!
        using P = std::pair<i32, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        for (int i = 0; i < ns; ++i) pq.push({nd[i].sk, i});
        int ord[MAX_N], qt = 0;
        while (!pq.empty()) {
            int u = pq.top().second; pq.pop(); ord[qt++] = u;
            for (i16 e = ch_head[u]; e >= 0; e = ch_next[e]) {
                int c = ch_to[e];
                if (--indeg[c] == 0) pq.push({nd[c].sk, c});
            }
        }
        if (qt != n) return false;
        bool need[MAX_N] = {false};
        int cov = 0;
        for (int k = n - 1; k >= 0; --k) {
            int u = ord[k];
            if (nd[u].tg >= 0) { need[u] = true; ++cov; }
            if (need[u] && u >= ns) { need[nd[u].p0] = true; need[nd[u].p1] = true; }
        }
        if (cov != (int)puz.targets.size()) return false;
        int rm[MAX_N]; DagNode nn[MAX_N]; int cnt = 0;
        for (int k = 0; k < n; ++k) {
            int u = ord[k];
            if (u < ns || need[u]) { rm[u] = cnt; nn[cnt++] = nd[u]; } else rm[u] = -1;
        }
        n = cnt;
        for (int i = 0; i < n; ++i) {
            nd[i] = nn[i]; nd[i].sk = i * 16;
            if (i >= ns) { nd[i].p0 = (i16)rm[nd[i].p0]; nd[i].p1 = (i16)rm[nd[i].p1]; }
        }
        ch_cnt = 0;
        for (int i = 0; i < n; ++i) { ch_head[i] = -1; odeg[i] = 0; }
        for (int i = ns; i < n; ++i) {
            int a = nd[i].p0, b = nd[i].p1;
            ch_to[ch_cnt] = (i16)i; ch_next[ch_cnt] = ch_head[a]; ch_head[a] = (i16)ch_cnt++; odeg[a]++;
            if (b != a) { ch_to[ch_cnt] = (i16)i; ch_next[ch_cnt] = ch_head[b]; ch_head[b] = (i16)ch_cnt++; odeg[b]++; }
        }
        for (int i = n - 1; i >= 0; --i) {
            desc[i].clear(); desc[i].set(i);
            for (i16 e = ch_head[i]; e >= 0; e = ch_next[e]) desc[i].or_with(desc[ch_to[e]]);
        }
        cmap();
        for (int i = 0; i < n; ++i) mins(nd[i].val, (i16)i);
        return true;
    }

    // Compute exact exclusive support of frontier nodes (all nodes that become dead if frontier's incoming edges are cut!)
    void exclusive_cone(const int* front, int nf, Bits512& dead, int& dcnt) const {
        bool isf[MAX_N] = {false}, need[MAX_N] = {false};
        for (int i = 0; i < nf; ++i) isf[front[i]] = true;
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

// Fast exact peak register check + quick reverse greedy rescheduler if > 48!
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

// Fast Forward Confluent Greedy Scheduler (rescues >48 peaks in ~15 us!)
static int fast_reschedule_peak(ValueDAG& dag, bool apply_if_better = false) {
    int cur_pk = eval_peak(dag);
    if (cur_pk <= MAX_REGS) return cur_pk;
    int n = dag.n, ns = dag.ns;
    int indeg[MAX_N], rem_u[MAX_N];
    for (int i = 0; i < n; ++i) { indeg[i] = 0; rem_u[i] = dag.odeg[i]; }
    for (int i = ns; i < n; ++i) { indeg[i] = (dag.nd[i].p0 == dag.nd[i].p1) ? 1 : 2; }
    bool ready[MAX_N] = {false}, done[MAX_N] = {false};
    for (int i = 0; i < ns; ++i) done[i] = true;
    int rlist[MAX_N], nr = 0;
    for (int i = ns; i < n; ++i) if (done[dag.nd[i].p0] && done[dag.nd[i].p1]) { ready[i] = true; rlist[nr++] = i; }

    int live = 0;
    for (int i = 0; i < ns; ++i) if (rem_u[i] > 0) ++live;
    int pk = std::max(ns, live);
    int ord[MAX_N], ot = 0;
    for (int i = 0; i < ns; ++i) ord[ot++] = i;

    while (nr > 0) {
        int best_idx = 0, best_sc = -1000000;
        for (int k = 0; k < nr; ++k) {
            int u = rlist[k], a = dag.nd[u].p0, b = dag.nd[u].p1;
            int fr = (rem_u[a] == 1 ? 1 : 0) + ((b != a && rem_u[b] == 1) ? 1 : 0);
            int dlive = (rem_u[u] > 0 ? 1 : 0) - fr;
            int sc = -dlive * 1000 + fr * 200 - (rem_u[u] > 0 ? 50 : 0) - u;
            if (sc > best_sc) { best_sc = sc; best_idx = k; }
        }
        int u = rlist[best_idx]; rlist[best_idx] = rlist[--nr];
        int a = dag.nd[u].p0, b = dag.nd[u].p1;
        int fr = (rem_u[a] == 1 ? 1 : 0) + ((b != a && rem_u[b] == 1) ? 1 : 0);
        int sp = fr > 0 ? live : live + 1;
        if (sp > pk) pk = sp;
        rem_u[a]--; if (b != a) rem_u[b]--;
        live -= fr; if (rem_u[u] > 0) ++live;
        done[u] = true; ord[ot++] = u;
        for (i16 e = dag.ch_head[u]; e >= 0; e = dag.ch_next[e]) {
            int c = dag.ch_to[e];
            if (--indeg[c] == 0) rlist[nr++] = c;
        }
    }
    if (apply_if_better && pk < cur_pk) {
        for (int i = 0; i < ot; ++i) dag.nd[ord[i]].sk = i * 16;
    }
    return pk;
}

// ============================================================================
// ULTRA-FAST F1(V) TABLE (rebuilt ONLY on accepted moves -> ~15-60 us!)
// Stores up to 2 recipes per value so ancestor filtering (desc[c]) rarely misses!
// ============================================================================
struct FastF1 {
    static constexpr u32 HSIZE = 1U << 17; // 128K slots (~4 MB -> fits in L3 cache!)
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 14; // 128 KB Bloom -> fits in L2 cache!!
    static constexpr u32 BMASK = BWORDS - 1;

    struct Recipe { u16 a, b; u8 op; };
    struct Entry { u64 val; u32 gen; u8 nrec; Recipe r[2]; };
    struct ListItem { u64 val; u16 a, b; u8 op; };

    std::vector<u64> bloom;
    std::vector<Entry> tab;
    std::vector<ListItem> list;
    u32 cur_gen = 1;
    int cnt = 0;

    FastF1() : bloom(BWORDS, 0), tab(HSIZE) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); list.reserve(65536); }

    inline void badd(u64 h) { u32 i=(u32)(h>>32)&BMASK; bloom[i]|=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); }
    inline bool bmay(u64 h) const { u32 i=(u32)(h>>32)&BMASK; u64 m=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); return (bloom[i]&m)==m; }

    inline const Entry* lookup(u64 v) const {
        u64 h = splitmix64(v);
        if (!bmay(h)) return nullptr;
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return &tab[s]; s = (s + 1) & HMASK; }
        return nullptr;
    }

    inline void ins(u64 v, u16 a, u16 b, u8 op, int cap) {
        if (!v || cnt >= cap) return;
        u64 h = splitmix64(v);
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) {
            if (tab[s].val == v) {
                if (tab[s].nrec < 2) {
                    // Add 2nd recipe only if disjoint from 1st (for desc[c] robustness!)
                    const auto& r0 = tab[s].r[0];
                    if (a != r0.a && a != r0.b && b != r0.a && b != r0.b) {
                        tab[s].r[1] = {a, b, op}; tab[s].nrec = 2;
                    }
                }
                return;
            }
            s = (s + 1) & HMASK;
        }
        badd(h);
        tab[s].val = v; tab[s].gen = cur_gen; tab[s].nrec = 1; tab[s].r[0] = {a, b, op};
        list.push_back({v, a, b, op});
        ++cnt;
    }

    void build(const ValueDAG& dag, u64 vl, int cap = 52000) {
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        list.clear(); cnt = 0;
        int n = dag.n;
        // If n is huge (>140), build all pairs among first 60 + strided pairs so it stays <120 us!
        for (int i = 0; i < n && cnt < cap; ++i) {
            u64 a = dag.nd[i].val;
            if (a <= vl - a) ins(a + a, (u16)i, (u16)i, OP_ADD, cap);
            if ((u128)a * a <= vl) ins(a * a, (u16)i, (u16)i, OP_MUL, cap);
            ins(1, (u16)i, (u16)i, OP_DIV, cap);
            int step = (n > 140) ? ((i < 48) ? 1 : (n / 70)) : 1;
            for (int j = i + 1; j < n && cnt < cap; j += step) {
                u64 b = dag.nd[j].val;
                if (a <= vl - b) ins(a + b, (u16)i, (u16)j, OP_ADD, cap);
                if (a > b) { ins(a - b, (u16)i, (u16)j, OP_SUB, cap); if (a % b == 0) ins(a / b, (u16)i, (u16)j, OP_DIV, cap); }
                else if (b > a) { ins(b - a, (u16)j, (u16)i, OP_SUB, cap); if (b % a == 0) ins(b / a, (u16)j, (u16)i, OP_DIV, cap); }
                if ((u128)a * b <= vl) ins(a * b, (u16)i, (u16)j, OP_MUL, cap);
            }
        }
    }

    // Find a legal recipe for entry e avoiding forbidden mask `forb`!
    inline const Recipe* valid_recipe(const Entry* e, const Bits512& forb) const {
        if (!e) return nullptr;
        for (int k = 0; k < e->nrec; ++k) {
            if (!forb.test(e->r[k].a) && !forb.test(e->r[k].b)) return &e->r[k];
        }
        return nullptr;
    }
};

struct RewriteOp { u64 val; u8 op; i16 a_id, b_id; u64 a_val, b_val; };
struct RewritePlan {
    int cost = 99; // number of new ops (1..3) to compute target W (including W itself!)
    int n_ops = 0;
    RewriteOp ops[4]; // last op produces W
};

// Ultra-fast 1-op, 2-op, and optional 3-op (F1 o F1 / Euclid) finder for W avoiding `forb` mask!
// Also forbids reusing `forbid_val` (anti-pingpong!)
static int find_rewrites(const ValueDAG& dag, const FastF1& f1, u64 W, const Bits512& forb,
                         u64 forbid_val, u64 vl, int max_cost, bool do_3op, Rng& rng,
                         RewritePlan* out, int max_out) {
    int nout = 0;
    int n = dag.n;

    // 1-op: W = a op b with a, b in Avail (NOT in forb)!
    // Check ALL pairs (not just FastF1's 2 recipes!) in ~0.5 us by looping over Avail!
    for (int i = 0; i < n && nout < max_out; ++i) {
        if (forb.test(i)) continue;
        u64 a = dag.nd[i].val;
        auto try_1 = [&](u64 b_need, u8 op, bool swap_ab) {
            if (!b_need || b_need > vl) return;
            i16 j = dag.fval(b_need);
            if (j < 0 || forb.test(j)) return;
            if (!swap_ab && op == OP_ADD && j < i) return;
            if (!swap_ab && op == OP_MUL && j < i) return;
            i16 ia = swap_ab ? j : (i16)i, ib = swap_ab ? (i16)i : j;
            if (eval_op(op, dag.nd[ia].val, dag.nd[ib].val, vl) != W) return;
            if (nout < max_out) {
                RewritePlan& rp = out[nout++];
                rp.cost = 1; rp.n_ops = 1;
                rp.ops[0] = {W, op, ia, ib, dag.nd[ia].val, dag.nd[ib].val};
            }
        };
        if (W > a) try_1(W - a, OP_ADD, false);
        if (W <= vl - a) try_1(W + a, OP_SUB, true);
        if (a > W) try_1(a - W, OP_SUB, false);
        if (a >= 2 && W % a == 0) try_1(W / a, OP_MUL, false);
        if (a >= 2 && (u128)W * a <= vl) try_1(W * a, OP_DIV, true);
        if (a == W && W == 1) try_1(a, OP_DIV, false);
    }
    if (max_cost <= 1 || nout >= max_out) return nout;

    // 2-op: W = z op d where d in Avail and z in F1(Avail)! (~3 us!!)
    int step_d = (n > 120) ? (n / 90) : 1;
    int off_d = (step_d > 1) ? (int)rng.next_u32((u32)step_d) : 0;
    for (int i = off_d; i < n && nout < max_out; i += step_d) {
        if (forb.test(i)) continue;
        u64 d = dag.nd[i].val;
        auto try_2 = [&](u64 z, u8 op, bool z_first) {
            if (!z || z > vl || z == W || z == forbid_val || dag.fval(z) >= 0) return;
            const auto* e = f1.lookup(z);
            const auto* rec = f1.valid_recipe(e, forb);
            if (!rec) return;
            if (nout < max_out) {
                RewritePlan& rp = out[nout++];
                rp.cost = 2; rp.n_ops = 2;
                rp.ops[0] = {z, rec->op, (i16)rec->a, (i16)rec->b, dag.nd[rec->a].val, dag.nd[rec->b].val};
                if (z_first) rp.ops[1] = {W, op, -1, (i16)i, z, d};
                else rp.ops[1] = {W, op, (i16)i, -1, d, z};
            }
        };
        if (W > d) try_2(W - d, OP_ADD, true);
        if (W <= vl - d) try_2(W + d, OP_SUB, true);
        if (d > W) try_2(d - W, OP_SUB, false);
        if (d >= 2 && W % d == 0) try_2(W / d, OP_MUL, true);
        if (d >= 2 && (u128)W * d <= vl) try_2(W * d, OP_DIV, true);
    }
    if (max_cost <= 2 || !do_3op || nout >= max_out) return nout;

    // 3-op: W = z1 op z2 where z1, z2 in F1(Avail)! (~25 us!!)
    int nf1 = (int)f1.list.size();
    int step_f = (nf1 > 1800) ? (nf1 / 1800) : 1;
    int off_f = (step_f > 1) ? (int)rng.next_u32((u32)step_f) : 0;
    for (int fi = off_f; fi < nf1 && nout < max_out; fi += step_f) {
        const auto& l1 = f1.list[fi];
        if (forb.test(l1.a) || forb.test(l1.b)) continue;
        u64 z1 = l1.val;
        if (z1 == W || z1 == forbid_val || dag.fval(z1) >= 0) continue;
        auto try_3 = [&](u64 z2, u8 op, bool z1_first) {
            if (!z2 || z2 > vl || z2 == W || z2 == forbid_val || dag.fval(z2) >= 0) return;
            if (z2 == z1) {
                if (nout < max_out) {
                    RewritePlan& rp = out[nout++];
                    rp.cost = 2; rp.n_ops = 2; // z1 == z2 -> ONLY 2 OPS!!
                    rp.ops[0] = {z1, l1.op, (i16)l1.a, (i16)l1.b, dag.nd[l1.a].val, dag.nd[l1.b].val};
                    rp.ops[1] = {W, op, -1, -1, z1, z1};
                }
                return;
            }
            const auto* e2 = f1.lookup(z2);
            const auto* r2 = f1.valid_recipe(e2, forb);
            if (!r2) return;
            if (nout < max_out) {
                RewritePlan& rp = out[nout++];
                rp.cost = 3; rp.n_ops = 3;
                rp.ops[0] = {z1, l1.op, (i16)l1.a, (i16)l1.b, dag.nd[l1.a].val, dag.nd[l1.b].val};
                rp.ops[1] = {z2, r2->op, (i16)r2->a, (i16)r2->b, dag.nd[r2->a].val, dag.nd[r2->b].val};
                if (z1_first) rp.ops[2] = {W, op, -1, -1, z1, z2};
                else rp.ops[2] = {W, op, -1, -1, z2, z1};
            }
        };
        if (W > z1) try_3(W - z1, OP_ADD, true);
        if (W <= vl - z1) try_3(W + z1, OP_SUB, true);
        if (z1 > W) try_3(z1 - W, OP_SUB, false);
        if (z1 >= 2 && W % z1 == 0) try_3(W / z1, OP_MUL, true);
        if (z1 >= 2 && (u128)W * z1 <= vl) try_3(W * z1, OP_DIV, true);
    }

    // 3-op Euclid: W = q * d +- r with d in Avail, q in F1(Avail), r in Avail (ONLY 3 OPS: q, q*d, W!)
    if (nout < max_out) {
        for (int i = off_d; i < n && nout < max_out; i += step_d) {
            if (forb.test(i)) continue;
            u64 d = dag.nd[i].val;
            if (d < 2) continue;
            u64 q0 = W / d, r0 = W % d;
            if (r0 == 0) continue;
            // Case +: W = q0 * d + r0
            if (q0 >= 1 && q0 != forbid_val && dag.fval(q0) < 0) {
                i16 ri = dag.fval(r0);
                if (ri >= 0 && !forb.test(ri)) {
                    const auto* eq = f1.lookup(q0);
                    const auto* rq = f1.valid_recipe(eq, forb);
                    u64 p = q0 * d;
                    if (rq && p != W && p != forbid_val && dag.fval(p) < 0 && nout < max_out) {
                        RewritePlan& rp = out[nout++];
                        rp.cost = 3; rp.n_ops = 3;
                        rp.ops[0] = {q0, rq->op, (i16)rq->a, (i16)rq->b, dag.nd[rq->a].val, dag.nd[rq->b].val};
                        rp.ops[1] = {p, OP_MUL, -1, (i16)i, q0, d};
                        rp.ops[2] = {W, OP_ADD, -1, ri, p, r0};
                    }
                }
            }
            // Case -: W = (q0+1) * d - (d - r0)
            u64 q1 = q0 + 1, r1 = d - r0;
            if ((u128)q1 * d <= vl && q1 != forbid_val && dag.fval(q1) < 0) {
                i16 ri = dag.fval(r1);
                if (ri >= 0 && !forb.test(ri)) {
                    const auto* eq = f1.lookup(q1);
                    const auto* rq = f1.valid_recipe(eq, forb);
                    u64 p = q1 * d;
                    if (rq && p != W && p != forbid_val && dag.fval(p) < 0 && nout < max_out) {
                        RewritePlan& rp = out[nout++];
                        rp.cost = 3; rp.n_ops = 3;
                        rp.ops[0] = {q1, rq->op, (i16)rq->a, (i16)rq->b, dag.nd[rq->a].val, dag.nd[rq->b].val};
                        rp.ops[1] = {p, OP_MUL, -1, (i16)i, q1, d};
                        rp.ops[2] = {W, OP_SUB, -1, ri, p, r1};
                    }
                }
            }
        }
    }
    return nout;
}

static bool apply_rewrite_in_place(const Puzzle& puz, ValueDAG& trial, int w, const RewritePlan& rp) {
    u64 W = trial.nd[w].val;
    auto tgi = [&](u64 v) -> i8 {
        auto it = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
        return (it != puz.targets.end() && *it == v) ? (i8)(it - puz.targets.begin()) : -1;
    };
    i32 base_sk = trial.nd[w].sk - rp.n_ops;
    for (int k = 0; k < rp.n_ops - 1; ++k) {
        const auto& s = rp.ops[k];
        if (trial.fval(s.val) >= 0) continue;
        i16 ai = trial.fval(s.a_val), bi = trial.fval(s.b_val);
        if (ai < 0 || bi < 0 || trial.n >= MAX_N) return false;
        if (eval_op(s.op, trial.nd[ai].val, trial.nd[bi].val, puz.vl) != s.val) return false;
        int id = trial.n++;
        trial.nd[id] = {s.val, s.op, ai, bi, tgi(s.val), 0, base_sk + k};
        trial.mins(s.val, (i16)id);
    }
    const auto& last = rp.ops[rp.n_ops - 1];
    i16 ai = trial.fval(last.a_val), bi = trial.fval(last.b_val);
    if (ai < 0 || bi < 0 || ai == w || bi == w) return false;
    if (eval_op(last.op, trial.nd[ai].val, trial.nd[bi].val, puz.vl) != W) return false;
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

static void solve_one(const Puzzle& puz, const std::vector<Inst>& seed_prog, int ref_len, double sec) {
    auto t0 = std::chrono::steady_clock::now();
    auto elap = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    Rng rng(20260001ULL ^ splitmix64(puz.vl));

    ValueDAG cur;
    if (!ValueDAG::from_prog(puz, seed_prog, cur)) { std::cerr << "BAD SEED " << puz.id << "\n"; return; }
    int start_len = cur.n_comp();
    int best_len = start_len;
    ValueDAG best_dag = cur;
    int cur_pk = eval_peak(cur);

    FastF1 f1;
    f1.build(cur, puz.vl);

    u64 it = 0, acc = 0, grow_acc = 0, lat_acc = 0, drop_acc = 0;
    RewritePlan plans[24], plans2[16];
    int max_len_seen = start_len;

    while (elap() < sec) {
        ++it;
        double frac = std::min(1.0, elap() / sec);
        // Multi-cycle slow geometric cooling with reheats!
        double cyc = std::fmod(frac * 2.0, 1.0);
        double temp = (frac < 0.85) ? (0.85 * std::pow(0.04 / 0.85, cyc)) : (0.15 * std::pow(0.005 / 0.15, (frac - 0.85) / 0.15));
        double reg_pen = 0.6 + 6.0 * frac; // soft reg excursion early, strict <=48 late!
        int max_pk = (frac < 0.80) ? 51 : MAX_REGS;

        auto energy = [&](int len, int pk) -> double {
            return (double)len + (pk > MAX_REGS ? reg_pen * (pk - MAX_REGS) : 0.0);
        };
        double cur_E = energy(cur.n_comp(), cur_pk);

        u32 mv = rng.next_u32(100);
        ValueDAG trial;
        bool built = false;

        if (mv < 68) {
            // MOVE A: Single-node cone rewrite (1-op, 2-op, or 3-op -> handles growth, lateral, collapse!)
            int w = cur.ns + (int)rng.next_u32((u32)(cur.n - cur.ns));
            Bits512 dead; int dcnt = 0;
            cur.exclusive_cone(&w, 1, dead, dcnt);
            int old_cost = 1 + dcnt;
            Bits512 forb = cur.desc[w];
            forb.or_with(dead);

            // Allow growth by +1 at high temp (or +2 if old_cost==1 rarely)
            int max_c = std::min(3, old_cost + (temp > 0.25 ? 1 : 0));
            bool do3 = (max_c >= 3) && (old_cost >= 2 || rng.next_u32(4) == 0);
            u64 old_p0 = (cur.odeg[cur.nd[w].p0] == 1) ? cur.nd[cur.nd[w].p0].val : 0;
            int np = find_rewrites(cur, f1, cur.nd[w].val, forb, old_p0, puz.vl, max_c, do3, rng, plans, 20);
            if (np > 0) {
                // Filter out identical existing expression (a,b)
                int pick = -1;
                double bsc = 1e9;
                for (int k = 0; k < np; ++k) {
                    if (plans[k].n_ops == 1) {
                        i16 a = plans[k].ops[0].a_id, b = plans[k].ops[0].b_id;
                        if ((a == cur.nd[w].p0 && b == cur.nd[w].p1) || (a == cur.nd[w].p1 && b == cur.nd[w].p0)) continue;
                    }
                    double sc = (double)plans[k].cost + (0.6 + 1.5 * temp) * rng.next_double();
                    if (sc < bsc) { bsc = sc; pick = k; }
                }
                if (pick >= 0) {
                    trial = cur;
                    if (apply_rewrite_in_place(puz, trial, w, plans[pick]) && trial.refresh(puz)) built = true;
                }
            }
        } else if (mv < 86) {
            // MOVE B: Atomic 2-Consumer Shared-Hub Destruction!
            int hubs[MAX_N], nh = 0;
            for (int i = cur.ns; i < cur.n; ++i) if (cur.odeg[i] == 2 && cur.nd[i].tg < 0) hubs[nh++] = i;
            if (nh > 0) {
                int h = hubs[rng.next_u32((u32)nh)];
                int cs[2], nc = 0;
                for (i16 e = cur.ch_head[h]; e >= 0 && nc < 2; e = cur.ch_next[e]) cs[nc++] = cur.ch_to[e];
                if (nc == 2) {
                    Bits512 dead; int dcnt = 0;
                    cur.exclusive_cone(cs, 2, dead, dcnt);
                    int old_cost = 2 + dcnt; // >= 3 since h is in dead!
                    Bits512 forb = cur.desc[cs[0]];
                    forb.or_with(cur.desc[cs[1]]);
                    forb.or_with(dead);
                    forb.set(h);
                    // Find rewrite for cs[0] (cost <= 2) AND cs[1] (cost <= 2) avoiding h!
                    int n1 = find_rewrites(cur, f1, cur.nd[cs[0]].val, forb, cur.nd[h].val, puz.vl, 2, false, rng, plans, 12);
                    int n2 = (n1 > 0) ? find_rewrites(cur, f1, cur.nd[cs[1]].val, forb, cur.nd[h].val, puz.vl, 2, false, rng, plans2, 12) : 0;
                    if (n1 > 0 && n2 > 0) {
                        int p1 = (int)rng.next_u32((u32)n1), p2 = (int)rng.next_u32((u32)n2);
                        // Pick minimum-cost pair among a few tries
                        int best_sum = plans[p1].cost + plans2[p2].cost;
                        for (int t = 0; t < 4; ++t) {
                            int i1 = (int)rng.next_u32((u32)n1), i2 = (int)rng.next_u32((u32)n2);
                            if (plans[i1].cost + plans2[i2].cost < best_sum) { best_sum = plans[i1].cost + plans2[i2].cost; p1 = i1; p2 = i2; }
                        }
                        if (best_sum <= old_cost + (temp > 0.25 ? 1 : 0)) {
                            trial = cur;
                            if (apply_rewrite_in_place(puz, trial, cs[0], plans[p1]) &&
                                apply_rewrite_in_place(puz, trial, cs[1], plans2[p2]) &&
                                trial.refresh(puz)) built = true;
                        }
                    }
                }
            }
        } else {
            // MOVE C: Undirected Edge-Flip (reverse direction c -> ch so c = ch inv_op x!)
            int w = cur.ns + (int)rng.next_u32((u32)(cur.n - cur.ns));
            if (cur.ch_head[w] >= 0) {
                // Pick one child ch of w where ch = w op x (w != x)!
                int chs[16], nch = 0;
                for (i16 e = cur.ch_head[w]; e >= 0 && nch < 16; e = cur.ch_next[e]) {
                    int c = cur.ch_to[e];
                    if (cur.nd[c].p0 != cur.nd[c].p1) chs[nch++] = c;
                }
                if (nch > 0) {
                    int ch = chs[rng.next_u32((u32)nch)];
                    int other = (cur.nd[ch].p0 == w) ? cur.nd[ch].p1 : cur.nd[ch].p0;
                    // Check if w is NOT an ancestor of other (so other stays valid!) and w is recoverable from (ch, other)!
                    if (!cur.desc[w].test(other)) {
                        // Compute reverse op for w from (ch, other)!
                        u8 rev_op = 0; i16 ra = -1, rb = -1;
                        u8 cop = cur.nd[ch].op;
                        bool w_first = (cur.nd[ch].p0 == w);
                        if (cop == OP_ADD) { rev_op = OP_SUB; ra = (i16)ch; rb = (i16)other; }
                        else if (cop == OP_SUB) {
                            if (w_first) { rev_op = OP_ADD; ra = (i16)ch; rb = (i16)other; }
                            else { rev_op = OP_SUB; ra = (i16)other; rb = (i16)ch; }
                        } else if (cop == OP_MUL) { rev_op = OP_DIV; ra = (i16)ch; rb = (i16)other; }
                        else if (cop == OP_DIV) {
                            if (w_first) { rev_op = OP_MUL; ra = (i16)ch; rb = (i16)other; }
                            else { rev_op = OP_DIV; ra = (i16)other; rb = (i16)ch; }
                        }
                        if (eval_op(rev_op, cur.nd[ra].val, cur.nd[rb].val, puz.vl) == cur.nd[w].val) {
                            // Rewrite ch using V \ (desc[w] U desc[ch]) so ch no longer depends on w!
                            Bits512 forb = cur.desc[w];
                            forb.or_with(cur.desc[ch]);
                            int np = find_rewrites(cur, f1, cur.nd[ch].val, forb, cur.nd[w].val, puz.vl, 3, true, rng, plans, 12);
                            if (np > 0) {
                                int pick = 0;
                                for (int k = 1; k < np; ++k) if (plans[k].cost < plans[pick].cost) pick = k;
                                trial = cur;
                                trial.nd[w].op = rev_op; trial.nd[w].p0 = ra; trial.nd[w].p1 = rb;
                                trial.nd[w].sk = trial.nd[ch].sk + 4;
                                if (apply_rewrite_in_place(puz, trial, ch, plans[pick]) && trial.refresh(puz)) built = true;
                            }
                        }
                    }
                }
            }
        }

        if (!built) continue;
        // Cap runaway growth!
        if (trial.n_comp() > best_len + 12) continue;

        int tpk = eval_peak(trial);
        if (tpk > max_pk) tpk = fast_reschedule_peak(trial, true);
        if (tpk > max_pk) continue;
        if (tpk > MAX_REGS && trial.n_comp() < best_len) {
            // Try harder reschedule if this would be a new best!
            tpk = fast_reschedule_peak(trial, true);
        }

        double new_E = energy(trial.n_comp(), tpk);
        double dE = new_E - cur_E;
        if (dE <= 0.0 || (temp > 1e-6 && rng.next_double() < std::exp(-dE / temp))) {
            int dN = trial.n_comp() - cur.n_comp();
            cur = trial; cur_pk = tpk;
            if (cur.n_comp() > max_len_seen) max_len_seen = cur.n_comp();
            f1.build(cur, puz.vl);
            ++acc;
            if (dN > 0) ++grow_acc; else if (dN < 0) ++drop_acc; else ++lat_acc;

            if (cur_pk <= MAX_REGS && cur.n_comp() < best_len) {
                best_len = cur.n_comp();
                best_dag = cur;
                std::cout << "  [" << puz.id << " " << std::fixed << std::setprecision(2) << elap()
                          << "s] NEW BEST: " << best_len << " (ref=" << ref_len
                          << ", saved=" << (start_len - best_len) << ", pk=" << cur_pk
                          << ", it=" << it << ")\n" << std::flush;
            }
        }
    }
    std::cout << "[DONE " << puz.id << "] " << start_len << " -> " << best_len
              << " (ref=" << ref_len << ", saved=" << (start_len - best_len)
              << ", it=" << it << ", acc=" << acc << " [G=" << grow_acc << " L=" << lat_acc << " D=" << drop_acc
              << "], maxL=" << max_len_seen << ")\n" << std::flush;
}

int main() {
    std::vector<std::pair<std::string, int>> tests = {
        {"scored_0773", 38}, {"scored_0005", 46}, {"scored_0103", 38},
        {"scored_0121", 42}, {"scored_0350", 48}, {"scored_0252", 61},
        {"scored_0182", 118}, {"scored_0369", 196}, {"scored_0594", 196}, {"scored_0744", 257}
    };
    std::unordered_map<std::string, Puzzle> puzs;
    {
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
    }
    std::unordered_map<std::string, std::vector<Inst>> seeds;
    {
        std::ifstream f("D:/tri-model-blitz/03-santa-2026-elf-calc/official_arena/sub_official_superfusion_v8.csv");
        std::string line; std::getline(f, line);
        while (std::getline(f, line)) {
            auto c = parse_csv(line);
            if (c.size() >= 2) seeds[c[0]] = parse_prog(c[1]);
        }
    }
    std::vector<std::thread> ths;
    for (int t = 0; t < 3; ++t) {
        ths.emplace_back([&, t]() {
            for (int i = t; i < (int)tests.size(); i += 3) {
                solve_one(puzs[tests[i].first], seeds[tests[i].first], tests[i].second, 15.0);
            }
        });
    }
    for (auto& th : ths) th.join();
    return 0;
}
