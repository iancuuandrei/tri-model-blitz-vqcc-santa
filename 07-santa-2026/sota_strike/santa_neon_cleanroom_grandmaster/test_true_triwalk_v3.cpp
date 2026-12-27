// 100% CLEAN-ROOM GRANDMASTER HYBRID: test_true_triwalk_v3.cpp
// Combines ALL verified winners that BEAT astra (138,930):
//   1. Ultra-Fast Grow-and-Collapse Value-Set DAG SA (500K+ iters, fixed random-offset reservoir,
//      sweet-spot T = 0.28 -> 0.025, max_grow = best + 5, soft peak <= 52 + Schedule-Anneal rescue!)
//      - Move A: 1/2/3-op node-cone rewrite (including old_cost=1 -> +1 GROWTH to unpin shared hubs!)
//      - Move B: Atomic 2-Consumer Hub Destruction + Cross-Cone Shared Helper (Inv1(c1) n Inv1(c2))!
//      - Move C: Undirected Edge-Flip (reverses c -> ch into c = ch inv_op x, killing c's cone!)
//   2. SA-Guided Large-Subset Target Ruin (k = 2..6 targets, Full F012 + F1 o F012 + Factor-MITM,
//      allowing +1/+2 SA growth at high T — already beat astra on scored_0773: 45 -> 43!)
//   3. Live-Window 60-Bit Mod-Beam + Factor-MITM Cone Rebuilder (attacks the 50..96 cones with
//      old_cost >= 4 on scored_0182, scored_0369, scored_0594, scored_0744 in ~3 ms each!)
//   4. Schedule-Anneal (exact instruction moves minimizing register overflow) + Exact Official Verifier!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_true_triwalk_v3.cpp -o test_true_triwalk_v3.exe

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
#include <unordered_set>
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

// Fast Pollard-Rho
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
static u64 pollard_rho(u64 n, int max_it = 350) {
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
static void get_divs(u64 n, std::vector<u64>& divs, int max_d = 96, int mr = 280) {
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
struct DagNode { u64 val = 0; u8 op = 0; i16 p0 = -1, p1 = -1; i8 tg = -1; u8 is_s = 0; i32 sk = 0; };

struct ValueDAG {
    int ns = 0, n = 0;
    DagNode nd[MAX_N];
    u16 odeg[MAX_N];
    u32 rtg[MAX_N];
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
        using P = std::pair<i32, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        for (int i = 0; i < ns; ++i) pq.push({nd[i].sk, i});
        int ord[MAX_N], qt = 0;
        while (!pq.empty()) {
            int u = pq.top().second; pq.pop(); ord[qt++] = u;
            for (i16 e = ch_head[u]; e >= 0; e = ch_next[e]) { int c = ch_to[e]; if (--indeg[c] == 0) pq.push({nd[c].sk, c}); }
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
        for (int i = 0; i < n; ++i) { ch_head[i] = -1; odeg[i] = 0; rtg[i] = (nd[i].tg >= 0) ? (1U << nd[i].tg) : 0; }
        for (int i = ns; i < n; ++i) {
            int a = nd[i].p0, b = nd[i].p1;
            ch_to[ch_cnt] = (i16)i; ch_next[ch_cnt] = ch_head[a]; ch_head[a] = (i16)ch_cnt++; odeg[a]++;
            if (b != a) { ch_to[ch_cnt] = (i16)i; ch_next[ch_cnt] = ch_head[b]; ch_head[b] = (i16)ch_cnt++; odeg[b]++; }
        }
        for (int i = n - 1; i >= 0; --i) {
            desc[i].clear(); desc[i].set(i);
            for (i16 e = ch_head[i]; e >= 0; e = ch_next[e]) desc[i].or_with(desc[ch_to[e]]);
            if (i >= ns) { rtg[nd[i].p0] |= rtg[i]; rtg[nd[i].p1] |= rtg[i]; }
        }
        cmap();
        for (int i = 0; i < n; ++i) mins(nd[i].val, (i16)i);
        return true;
    }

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

// Exact peak + Schedule-Anneal rescue for ValueDAG!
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

static int anneal_dag_peak(ValueDAG& dag, const Puzzle& puz, Rng& rng, int iters) {
    int cur_pk = eval_peak(dag);
    if (cur_pk <= MAX_REGS) return cur_pk;
    int n = dag.n, ns = dag.ns, m = n - ns;
    std::vector<int> seq(m);
    for (int i = 0; i < m; ++i) seq[i] = ns + i;
    int idxOf[MAX_N];
    for (int i = 0; i < ns; ++i) idxOf[i] = -1;
    for (int i = 0; i < m; ++i) idxOf[seq[i]] = i;

    auto calc_ov = [&](int& out_pk) -> int {
        int lu[MAX_N]; for (int i = 0; i < n; ++i) lu[i] = -1;
        for (int t = 0; t < m; ++t) { int u = seq[t]; lu[dag.nd[u].p0] = t; lu[dag.nd[u].p1] = t; }
        int live = 0; for (int i = 0; i < ns; ++i) if (lu[i] >= 0) ++live;
        int pk = std::max(ns, live), ov = 0;
        for (int t = 0; t < m; ++t) {
            int u = seq[t], a = dag.nd[u].p0, b = dag.nd[u].p1;
            int fr = (lu[a] == t ? 1 : 0) + ((b != a && lu[b] == t) ? 1 : 0);
            int sp = fr > 0 ? live : live + 1;
            if (sp > pk) pk = sp;
            if (sp > MAX_REGS) ov += sp - MAX_REGS;
            live -= fr; if (lu[u] >= 0) ++live;
        }
        out_pk = pk; return ov;
    };
    int best_pk = cur_pk;
    int cur_ov = calc_ov(best_pk);
    std::vector<int> best_seq = seq;

    for (int it = 0; it < iters && cur_ov > 0; ++it) {
        double T = 1.2 * (1.0 - (double)it / iters) + 0.04;
        int i = (int)rng.next_u32((u32)m);
        int x = seq[i];
        int lo = std::max(idxOf[dag.nd[x].p0], idxOf[dag.nd[x].p1]) + 1;
        int hi = m - 1;
        for (i16 e = dag.ch_head[x]; e >= 0; e = dag.ch_next[e]) hi = std::min(hi, idxOf[dag.ch_to[e]] - 1);
        if (hi <= lo) continue;
        int j = lo + (int)rng.next_u32((u32)(hi - lo + 1));
        if (j == i) continue;
        auto mv = [&](int f, int t) {
            if (f < t) std::rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1);
            else std::rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1);
        };
        mv(i, j);
        int npk = 0; int nov = calc_ov(npk);
        if (nov <= cur_ov || rng.next_double() < std::exp((cur_ov - nov) / T)) {
            cur_ov = nov;
            for (int k = std::min(i, j); k <= std::max(i, j); ++k) idxOf[seq[k]] = k;
            if (npk < best_pk) { best_pk = npk; best_seq = seq; }
        } else mv(j, i);
    }
    if (best_pk < cur_pk) {
        for (int i = 0; i < m; ++i) dag.nd[best_seq[i]].sk = (ns + i) * 16;
        dag.refresh(puz);
        return eval_peak(dag);
    }
    return cur_pk;
}

// ============================================================================
// FAST F1(V) TABLE (up to 2 disjoint recipes per value -> 15-80 us build!)
// ============================================================================
struct FastF1 {
    static constexpr u32 HSIZE = 1U << 17;
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 14;
    static constexpr u32 BMASK = BWORDS - 1;
    struct Recipe { u16 a, b; u8 op; };
    struct Entry { u64 val; u32 gen; u8 nrec; Recipe r[2]; };
    struct ListItem { u64 val; u16 a, b; u8 op; };

    std::vector<u64> bloom;
    std::vector<Entry> tab;
    std::vector<ListItem> list;
    u32 cur_gen = 1; int cnt = 0;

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
                    const auto& r0 = tab[s].r[0];
                    if (a != r0.a && a != r0.b && b != r0.a && b != r0.b) { tab[s].r[1] = {a, b, op}; tab[s].nrec = 2; }
                }
                return;
            }
            s = (s + 1) & HMASK;
        }
        badd(h); tab[s].val = v; tab[s].gen = cur_gen; tab[s].nrec = 1; tab[s].r[0] = {a, b, op};
        list.push_back({v, a, b, op}); ++cnt;
    }
    void build(const ValueDAG& dag, u64 vl, int cap = 56000) {
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        list.clear(); cnt = 0;
        int n = dag.n;
        for (int i = 0; i < n && cnt < cap; ++i) {
            u64 a = dag.nd[i].val;
            if (a <= vl - a) ins(a + a, (u16)i, (u16)i, OP_ADD, cap);
            if ((u128)a * a <= vl) ins(a * a, (u16)i, (u16)i, OP_MUL, cap);
            ins(1, (u16)i, (u16)i, OP_DIV, cap);
            int step = (n > 150) ? ((i < 52) ? 1 : (n / 80)) : 1;
            for (int j = i + 1; j < n && cnt < cap; j += step) {
                u64 b = dag.nd[j].val;
                if (a <= vl - b) ins(a + b, (u16)i, (u16)j, OP_ADD, cap);
                if (a > b) { ins(a - b, (u16)i, (u16)j, OP_SUB, cap); if (a % b == 0) ins(a / b, (u16)i, (u16)j, OP_DIV, cap); }
                else if (b > a) { ins(b - a, (u16)j, (u16)i, OP_SUB, cap); if (b % a == 0) ins(b / a, (u16)j, (u16)i, OP_DIV, cap); }
                if ((u128)a * b <= vl) ins(a * b, (u16)i, (u16)j, OP_MUL, cap);
            }
        }
    }
    inline const Recipe* valid_recipe(const Entry* e, const Bits512& forb) const {
        if (!e) return nullptr;
        for (int k = 0; k < e->nrec; ++k) if (!forb.test(e->r[k].a) && !forb.test(e->r[k].b)) return &e->r[k];
        return nullptr;
    }
};

// ============================================================================
// FULL F012 + 3-LAYER LIVE-WINDOW MOD-BEAM + FACTOR-MITM (for Large-Subset Ruin & 60b Cones!)
// ============================================================================
struct FullF012 {
    static constexpr u32 HSIZE = 1U << 19;
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 16;
    static constexpr u32 BMASK = BWORDS - 1;
    struct Entry { u64 val; u32 gen; u8 dep, op, sw; u32 a; u16 b; };
    struct F1Rec { u64 val; u8 op; u16 a, b; };

    std::vector<u64> bloom;
    std::vector<Entry> tab;
    std::vector<u64> f0;
    std::vector<F1Rec> f1;
    u32 cur_gen = 1; int cnt = 0;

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
        badd(h); tab[s] = {v, cur_gen, dep, op, sw, a, b}; ++cnt; return true;
    }
    void build(const std::vector<u64>& vals, u64 vl, int cap = 200000) {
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
            int fi = (stride == 1) ? step : (int)idx;
            idx = (idx + stride) % (u32)nf1;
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

    // Fast 1..5 op synthesizer (F012 + F0 op F012 + F1 op F012 + Euclid + Factor-MITM)!
    int synth_direct(u64 X, u64 vl, int max_ops, std::vector<SynthOp>& best_ops, Rng& rng, bool do_factor = true) const {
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

        int nf1 = (int)f1.size();
        int step = (nf1 > 2800) ? (nf1 / 2800) : 1;
        int off = (step > 1) ? (int)rng.next_u32((u32)step) : 0;
        for (int fi = off; fi < nf1; fi += step) {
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
        if (best <= max_ops && best <= 3) return best;
        if (max_ops < 4) return best <= max_ops ? best : 99;

        // Euclid: X = q * c +- r (c in F0 U F1, q, r in F012)
        auto sc = [&](u64 c, const Entry* ec) {
            if (c < 2) return;
            u64 q0 = X / c, r0 = X % c; if (r0 == 0) return;
            if (q0 >= 1) {
                if (const auto* eq = lookup(q0); eq && ec->dep + eq->dep + 2 < best) {
                    if (const auto* er = lookup(r0); er && ec->dep + eq->dep + er->dep + 2 <= best) {
                        u64 p = q0 * c; tmp.clear(); emit(*ec, tmp); emit(*eq, tmp); emit(*er, tmp);
                        tmp.push_back({p, OP_MUL, q0, c}); tmp.push_back({X, OP_ADD, p, r0}); upd();
                    }
                }
            }
            u64 q1 = q0 + 1, r1 = c - r0;
            if ((u128)q1 * c <= vl) {
                if (const auto* eq = lookup(q1); eq && ec->dep + eq->dep + 2 < best) {
                    if (const auto* er = lookup(r1); er && ec->dep + eq->dep + er->dep + 2 <= best) {
                        u64 p = q1 * c; tmp.clear(); emit(*ec, tmp); emit(*eq, tmp); emit(*er, tmp);
                        tmp.push_back({p, OP_MUL, q1, c}); tmp.push_back({X, OP_SUB, p, r1}); upd();
                    }
                }
            }
        };
        for (u64 v : f0) if (const auto* ec = lookup(v)) sc(v, ec);
        for (int fi = off; fi < nf1 && best > 4; fi += step) if (const auto* ec = lookup(f1[fi].val)) sc(f1[fi].val, ec);
        if (best <= max_ops && best <= 4) return best;

        // Factor X and X +- v -> d * q (d, q in F012)
        if (do_factor && best >= 5) {
            std::vector<u64> divs;
            auto fu = [&](u64 U, int ac, u8 fop, u64 fa, u64 fb) {
                if (ac + 2 >= best) return;
                get_divs(U, divs, 96, 260);
                for (u64 d : divs) {
                    if (d < 2 || d * d > U) continue;
                    const auto* ed = lookup(d); if (!ed || ac + ed->dep + 1 >= best) continue;
                    const auto* eq = lookup(U / d); if (!eq || ac + ed->dep + eq->dep + 1 >= best) continue;
                    tmp.clear(); emit(*ed, tmp); if (U / d != d) emit(*eq, tmp);
                    tmp.push_back({U, OP_MUL, d, U / d}); if (ac) tmp.push_back({X, fop, fa, fb}); upd();
                }
            };
            fu(X, 0, 0, 0, 0);
            int vl2 = std::min<int>((int)f0.size(), 20);
            for (int i = 0; i < vl2 && best >= 5; ++i) {
                u64 v = f0[rng.next_u32((u32)f0.size())];
                if (X > v) fu(X - v, 1, OP_ADD, X - v, v);
                if (X <= vl - v) fu(X + v, 1, OP_SUB, X + v, v);
            }
        }
        return best <= max_ops ? best : 99;
    }

    // 4-Layer Mod-Beam + Factor-MITM for 40..60-bit cones (<= 8 ops)!
    int synth_60bit(u64 T, u64 vl, int max_ops, std::vector<SynthOp>& best_ops, Rng& rng) const {
        int best = synth_direct(T, vl, std::min(max_ops, 5), best_ops, rng, true);
        if (best <= 4 || max_ops <= 4) return best <= max_ops ? best : 99;

        struct BNode { u64 need; int cost; double sc; std::vector<SynthOp> tail; };
        std::vector<BNode> beam = {{T, 0, 0.135 * std::log2((double)T + 1.0), {}}};
        std::vector<u64> f0s = f0; std::sort(f0s.begin(), f0s.end());
        std::vector<SynthOp> sub, comb; std::vector<u64> divs;
        int nf1 = (int)f1.size();

        for (int layer = 0; layer < 4 && !beam.empty(); ++layer) {
            std::vector<BNode> nbeam; nbeam.reserve(256);
            std::unordered_map<u64, int> seen;
            auto push_n = [&](u64 need, int nc, const std::vector<SynthOp>& nt) {
                if (!need || need > vl || nc >= best || nc > max_ops) return;
                if (const auto* e = lookup(need)) {
                    if (nc + e->dep < best) {
                        comb.clear(); emit(*e, comb);
                        for (const auto& op : nt) comb.push_back(op);
                        int rc = count_new(comb);
                        if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
                    }
                    return;
                }
                if (nc + 2 >= best) return;
                auto it = seen.find(need); if (it != seen.end() && it->second <= nc) return;
                seen[need] = nc;
                nbeam.push_back({need, nc, (double)nc + 0.135 * std::log2((double)need + 1.0), nt});
            };
            int blim = (layer == 0) ? 1 : 28;
            if ((int)beam.size() > blim) beam.resize(blim);
            for (const auto& bn : beam) {
                u64 X = bn.need; int bc = bn.cost;
                if (bc + 2 >= best) continue;
                if (layer >= 1) {
                    int rem = std::min(4, std::min(max_ops, best - 1) - bc);
                    if (rem >= 2) {
                        int sc = synth_direct(X, vl, rem, sub, rng, false);
                        if (sc < 99) {
                            comb = sub; for (const auto& op : bn.tail) comb.push_back(op);
                            int rc = count_new(comb);
                            if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
                        }
                    }
                }
                if (bc + 2 >= best) continue;
                auto prep = [&](const std::vector<SynthOp>& pre) {
                    std::vector<SynthOp> nt = pre; nt.insert(nt.end(), bn.tail.begin(), bn.tail.end()); return nt;
                };
                // 1) Near-value diff X = v +- rem
                auto it = std::lower_bound(f0s.begin(), f0s.end(), X);
                int pos = (int)(it - f0s.begin());
                for (int k = std::max(0, pos - 2); k <= std::min((int)f0s.size() - 1, pos + 2); ++k) {
                    u64 v = f0s[k]; if (v == X) continue;
                    u64 rem = (v > X) ? (v - X) : (X - v);
                    if (rem < X / 2) push_n(rem, bc + 1, prep({{X, (u8)(v > X ? OP_SUB : OP_ADD), v, rem}}));
                }
                // 2) F0 U F1 Mod-Division: X = q*m +- r (r in F0 U F1!)
                auto sm = [&](u64 m, const Entry* em) {
                    if (m < 3 || m >= X) return;
                    u64 q0 = X / m, r0 = X % m;
                    if (r0 == 0) {
                        if (bc + em->dep + 1 < best) { std::vector<SynthOp> pre; emit(*em, pre); pre.push_back({X, OP_MUL, q0, m}); push_n(q0, bc + em->dep + 1, prep(pre)); }
                        return;
                    }
                    if (const auto* er = lookup(r0); er && er->dep <= 1 && bc + em->dep + er->dep + 2 < best) {
                        std::vector<SynthOp> pre; emit(*em, pre); emit(*er, pre);
                        u64 p = q0 * m; pre.push_back({p, OP_MUL, q0, m}); pre.push_back({X, OP_ADD, p, r0});
                        push_n(q0, bc + em->dep + er->dep + 2, prep(pre));
                    }
                    u64 r1 = m - r0;
                    if ((u128)(q0 + 1) * m <= vl) {
                        if (const auto* er = lookup(r1); er && er->dep <= 1 && bc + em->dep + er->dep + 2 < best) {
                            std::vector<SynthOp> pre; emit(*em, pre); emit(*er, pre);
                            u64 p = (q0 + 1) * m; pre.push_back({p, OP_MUL, q0 + 1, m}); pre.push_back({X, OP_SUB, p, r1});
                            push_n(q0 + 1, bc + em->dep + er->dep + 2, prep(pre));
                        }
                    }
                };
                for (u64 m : f0) if (const auto* em = lookup(m)) sm(m, em);
                int st = (layer == 0) ? std::max(1, nf1 / 2500) : std::max(1, nf1 / 700);
                for (int fi = 0; fi < nf1; fi += st) if (const auto* em = lookup(f1[fi].val)) sm(f1[fi].val, em);
                // 3) Factor X and X +- v on layer 0 -> exact divisor d in F012!
                if (layer == 0) {
                    auto fu = [&](u64 U, int ac, u8 fop, u64 fa, u64 fb) {
                        get_divs(U, divs, 80, 260);
                        for (u64 d : divs) {
                            if (d < 4 || d >= U) continue;
                            const auto* ed = lookup(d); if (!ed || bc + ac + ed->dep + 1 >= best) continue;
                            std::vector<SynthOp> pre; emit(*ed, pre);
                            pre.push_back({U, OP_MUL, U / d, d}); if (ac) pre.push_back({X, fop, fa, fb});
                            push_n(U / d, bc + ac + ed->dep + 1, prep(pre));
                        }
                    };
                    fu(X, 0, 0, 0, 0);
                    int vlim = std::min<int>((int)f0.size(), 16);
                    for (int vi = 0; vi < vlim; ++vi) {
                        u64 v = f0[vi];
                        if (X > v) fu(X - v, 1, OP_ADD, X - v, v);
                        if (X <= vl - v) fu(X + v, 1, OP_SUB, X + v, v);
                    }
                }
            }
            std::sort(nbeam.begin(), nbeam.end(), [](const BNode& a, const BNode& b) { return a.sc < b.sc; });
            beam.swap(nbeam);
        }
        return best <= max_ops ? best : 99;
    }
};

// ============================================================================
// FAST REWRITE FINDER WITH RANDOM-OFFSET RESERVOIRS (FIXES off_d=0 CROWDING BUG!)
// ============================================================================
struct RewriteOp { u64 val; u8 op; u64 a_val, b_val; };
struct RewritePlan { int cost = 99, n_ops = 0; RewriteOp ops[4]; };

static int find_rewrites_balanced(const ValueDAG& dag, const FastF1& f1, u64 W, const Bits512& forb,
                                  u64 forbid_val, u64 vl, int max_cost, bool do_3op, Rng& rng,
                                  RewritePlan* out, int max_out) {
    int nout = 0, c1 = 0, c2 = 0, c3 = 0;
    int cap1 = 6, cap2 = 8, cap3 = 8;
    int n = dag.n;
    int start_n = (int)rng.next_u32((u32)n);

    // 1-op: W = a op b (a, b in Avail)
    for (int t = 0; t < n && c1 < cap1 && nout < max_out; ++t) {
        int i = (start_n + t) % n;
        if (forb.test(i)) continue;
        u64 a = dag.nd[i].val;
        auto t1 = [&](u64 bn, u8 op, bool sw) {
            if (!bn || bn > vl || c1 >= cap1 || nout >= max_out) return;
            i16 j = dag.fval(bn); if (j < 0 || forb.test(j)) return;
            i16 ia = sw ? j : (i16)i, ib = sw ? (i16)i : j;
            if (eval_op(op, dag.nd[ia].val, dag.nd[ib].val, vl) != W) return;
            RewritePlan& rp = out[nout++]; rp.cost = 1; rp.n_ops = 1;
            rp.ops[0] = {W, op, dag.nd[ia].val, dag.nd[ib].val}; ++c1;
        };
        if (W > a) t1(W - a, OP_ADD, false);
        if (W <= vl - a) t1(W + a, OP_SUB, true);
        if (a > W) t1(a - W, OP_SUB, false);
        if (a >= 2 && W % a == 0) t1(W / a, OP_MUL, false);
        if (a >= 2 && (u128)W * a <= vl) t1(W * a, OP_DIV, true);
        if (a == W && W == 1) t1(a, OP_DIV, false);
    }
    if (max_cost <= 1) return nout;

    // 2-op: W = z op d (d in Avail, z in F1(Avail)) — RANDOM START OFFSET!
    int lim_d = std::min(n, 96);
    int step_d = std::max(1, n / lim_d);
    for (int t = 0; t < n && c2 < cap2 && nout < max_out; t += step_d) {
        int i = (start_n + t) % n;
        if (forb.test(i)) continue;
        u64 d = dag.nd[i].val;
        auto t2 = [&](u64 z, u8 op, bool zf) {
            if (c2 >= cap2 || nout >= max_out || !z || z > vl || z == W || z == forbid_val || dag.fval(z) >= 0) return;
            const auto* rec = f1.valid_recipe(f1.lookup(z), forb); if (!rec) return;
            RewritePlan& rp = out[nout++]; rp.cost = 2; rp.n_ops = 2;
            rp.ops[0] = {z, rec->op, dag.nd[rec->a].val, dag.nd[rec->b].val};
            rp.ops[1] = zf ? RewriteOp{W, op, z, d} : RewriteOp{W, op, d, z};
            ++c2;
        };
        if (W > d) t2(W - d, OP_ADD, true);
        if (W <= vl - d) t2(W + d, OP_SUB, true);
        if (d > W) t2(d - W, OP_SUB, false);
        if (d >= 2 && W % d == 0) t2(W / d, OP_MUL, true);
        if (d >= 2 && (u128)W * d <= vl) t2(W * d, OP_DIV, true);
    }
    if (max_cost <= 2 || !do_3op) return nout;

    // 3-op: W = z1 op z2 (z1, z2 in F1(Avail)) + 3-op Euclid W = q*d +- r!
    int nf1 = (int)f1.list.size();
    if (nf1 > 0) {
        int start_f = (int)rng.next_u32((u32)nf1);
        int lim_f = std::min(nf1, 1600);
        int step_f = std::max(1, nf1 / lim_f);
        for (int t = 0; t < nf1 && c3 < cap3 && nout < max_out; t += step_f) {
            const auto& l1 = f1.list[(start_f + t) % nf1];
            if (forb.test(l1.a) || forb.test(l1.b)) continue;
            u64 z1 = l1.val; if (z1 == W || z1 == forbid_val || dag.fval(z1) >= 0) continue;
            auto t3 = [&](u64 z2, u8 op, bool z1f) {
                if (c3 >= cap3 || nout >= max_out || !z2 || z2 > vl || z2 == W || z2 == forbid_val || dag.fval(z2) >= 0) return;
                if (z2 == z1) {
                    RewritePlan& rp = out[nout++]; rp.cost = 2; rp.n_ops = 2;
                    rp.ops[0] = {z1, l1.op, dag.nd[l1.a].val, dag.nd[l1.b].val};
                    rp.ops[1] = {W, op, z1, z1}; ++c3; return;
                }
                const auto* r2 = f1.valid_recipe(f1.lookup(z2), forb); if (!r2) return;
                RewritePlan& rp = out[nout++]; rp.cost = 3; rp.n_ops = 3;
                rp.ops[0] = {z1, l1.op, dag.nd[l1.a].val, dag.nd[l1.b].val};
                rp.ops[1] = {z2, r2->op, dag.nd[r2->a].val, dag.nd[r2->b].val};
                rp.ops[2] = z1f ? RewriteOp{W, op, z1, z2} : RewriteOp{W, op, z2, z1};
                ++c3;
            };
            if (W > z1) t3(W - z1, OP_ADD, true);
            if (W <= vl - z1) t3(W + z1, OP_SUB, true);
            if (z1 > W) t3(z1 - W, OP_SUB, false);
            if (z1 >= 2 && W % z1 == 0) t3(W / z1, OP_MUL, true);
            if (z1 >= 2 && (u128)W * z1 <= vl) t3(W * z1, OP_DIV, true);
        }
    }
    // 3-op Euclid: W = q * d +- r
    for (int t = 0; t < n && c3 < cap3 && nout < max_out; t += step_d) {
        int i = (start_n + t) % n;
        if (forb.test(i)) continue;
        u64 d = dag.nd[i].val; if (d < 2) continue;
        u64 q0 = W / d, r0 = W % d; if (r0 == 0) continue;
        if (q0 >= 1 && q0 != forbid_val && dag.fval(q0) < 0) {
            i16 ri = dag.fval(r0);
            if (ri >= 0 && !forb.test(ri)) {
                const auto* rq = f1.valid_recipe(f1.lookup(q0), forb);
                u64 p = q0 * d;
                if (rq && p != W && p != forbid_val && dag.fval(p) < 0 && c3 < cap3 && nout < max_out) {
                    RewritePlan& rp = out[nout++]; rp.cost = 3; rp.n_ops = 3;
                    rp.ops[0] = {q0, rq->op, dag.nd[rq->a].val, dag.nd[rq->b].val};
                    rp.ops[1] = {p, OP_MUL, q0, d}; rp.ops[2] = {W, OP_ADD, p, r0}; ++c3;
                }
            }
        }
        u64 q1 = q0 + 1, r1 = d - r0;
        if ((u128)q1 * d <= vl && q1 != forbid_val && dag.fval(q1) < 0) {
            i16 ri = dag.fval(r1);
            if (ri >= 0 && !forb.test(ri)) {
                const auto* rq = f1.valid_recipe(f1.lookup(q1), forb);
                u64 p = q1 * d;
                if (rq && p != W && p != forbid_val && dag.fval(p) < 0 && c3 < cap3 && nout < max_out) {
                    RewritePlan& rp = out[nout++]; rp.cost = 3; rp.n_ops = 3;
                    rp.ops[0] = {q1, rq->op, dag.nd[rq->a].val, dag.nd[rq->b].val};
                    rp.ops[1] = {p, OP_MUL, q1, d}; rp.ops[2] = {W, OP_SUB, p, r1}; ++c3;
                }
            }
        }
    }
    return nout;
}

static bool apply_ops_in_place(const Puzzle& puz, ValueDAG& trial, int w, const SynthOp* ops, int nops) {
    if (nops <= 0) return false;
    u64 W = trial.nd[w].val;
    int wi = -1;
    for (int i = nops - 1; i >= 0; --i) if (ops[i].val == W) { wi = i; break; }
    if (wi < 0) return false;
    auto tgi = [&](u64 v) -> i8 {
        auto it = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
        return (it != puz.targets.end() && *it == v) ? (i8)(it - puz.targets.begin()) : -1;
    };
    i32 base_sk = trial.nd[w].sk - nops;
    int k = 0;
    for (int i = 0; i < nops; ++i) {
        if (i == wi || ops[i].val == W) continue;
        const auto& s = ops[i];
        if (trial.fval(s.val) >= 0) continue;
        i16 ai = trial.fval(s.a), bi = trial.fval(s.b);
        if (ai < 0 || bi < 0 || trial.n >= MAX_N || eval_op(s.op, trial.nd[ai].val, trial.nd[bi].val, puz.vl) != s.val) return false;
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

static bool apply_rp(const Puzzle& puz, ValueDAG& trial, int w, const RewritePlan& rp) {
    SynthOp tmp[4];
    for (int i = 0; i < rp.n_ops; ++i) tmp[i] = {rp.ops[i].val, rp.ops[i].op, rp.ops[i].a_val, rp.ops[i].b_val};
    return apply_ops_in_place(puz, trial, w, tmp, rp.n_ops);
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
    Rng rng(314159265ULL ^ splitmix64(puz.vl));

    ValueDAG cur;
    if (!ValueDAG::from_prog(puz, seed_prog, cur)) { std::cerr << "BAD SEED " << puz.id << "\n"; return; }
    int start_len = cur.n_comp();
    int best_len = start_len;
    ValueDAG best_dag = cur;
    int cur_pk = eval_peak(cur);

    FastF1 f1; f1.build(cur, puz.vl);
    FullF012 f012;

    u64 it = 0, acc = 0, grow_acc = 0, drop_acc = 0, ruin_hits = 0, cone60_hits = 0, shared_hits = 0;
    RewritePlan plans[24], plans2[16];
    int nt = (int)puz.targets.size();
    double last_heavy = -1.0;

    while (elap() < sec) {
        ++it;
        double frac = std::min(1.0, elap() / sec);
        // Sweet-spot slow cooling with gentle reheat at 55%!
        double cyc = (frac < 0.55) ? (frac / 0.55) : ((frac - 0.55) / 0.45);
        double temp = (frac < 0.88) ? (0.30 * std::pow(0.025 / 0.30, cyc)) : (0.06 * std::pow(0.004 / 0.06, (frac - 0.88) / 0.12));
        double reg_pen = 0.5 + 8.0 * frac;
        int max_pk = (frac < 0.82) ? 51 : MAX_REGS;
        int max_len_cap = best_len + ((frac < 0.82) ? 5 : 1);

        auto energy = [&](int len, int pk) -> double {
            return (double)len + (pk > MAX_REGS ? reg_pen * (pk - MAX_REGS) : 0.0);
        };
        double cur_E = energy(cur.n_comp(), cur_pk);

        ValueDAG trial;
        bool built = false;
        int move_kind = 0; // 0=fast, 1=shared, 2=ruin, 3=cone60

        // Periodic heavy surgical move (every ~0.18s -> ~35% of wall time):
        //   - Small/medium (n <= 130): SA-Guided Large-Subset Target Ruin (k=2..6 targets, allowing +1/+2 growth!)
        //   - Large/60-bit (n > 80): Live-Window 60-bit Mod-Beam + Factor-MITM on cones with old_cost >= 4!
        if (elap() - last_heavy >= 0.18) {
            last_heavy = elap();
            if (cur.n_comp() <= 120 && rng.next_u32(10) < 7) {
                move_kind = 2;
                // SA-Guided Large-Subset Target Ruin (exact test_grand_ruin winner!)
                u32 mask = 0;
                if (rng.next_u32(100) < 50) {
                    int hubs[MAX_N], nh = 0;
                    for (int i = cur.ns; i < cur.n; ++i) {
                        int pc = std::popcount(cur.rtg[i]);
                        if (pc >= 2 && pc <= 7) hubs[nh++] = i;
                    }
                    if (nh > 0) mask = cur.rtg[hubs[rng.next_u32((u32)nh)]];
                }
                if (!mask) {
                    int k = 2 + (int)rng.next_u32(std::min<u32>(5, (u32)std::max(1, nt - 1)));
                    for (int j = 0; j < k; ++j) mask |= (1U << rng.next_u32((u32)nt));
                }
                bool ch = true;
                while (ch) {
                    ch = false;
                    for (int t = 0; t < nt; ++t) if ((mask >> t) & 1U) {
                        i16 tid = cur.fval(puz.targets[t]); if (tid < cur.ns) continue;
                        for (int t2 = 0; t2 < nt; ++t2) if (!((mask >> t2) & 1U)) {
                            i16 tid2 = cur.fval(puz.targets[t2]);
                            if (tid2 >= cur.ns && cur.desc[tid].test(tid2)) { mask |= (1U << t2); ch = true; }
                        }
                    }
                }
                int nim = std::popcount(mask);
                if (nim >= 1 && nim <= 9) {
                    Bits512 rem; rem.clear(); int old_cost = 0;
                    for (int i = cur.ns; i < cur.n; ++i) if ((cur.rtg[i] & ~mask) == 0) { rem.set(i); ++old_cost; }
                    if (old_cost >= 3) {
                        trial = cur;
                        int rmp[MAX_N]; DagNode nn[MAX_N]; int cnt = 0;
                        for (int i = 0; i < trial.n; ++i) {
                            if (i < trial.ns || !rem.test(i)) { rmp[i] = cnt; nn[cnt++] = trial.nd[i]; } else rmp[i] = -1;
                        }
                        trial.n = cnt;
                        for (int i = 0; i < trial.n; ++i) {
                            trial.nd[i] = nn[i];
                            if (i >= trial.ns) { trial.nd[i].p0 = (i16)rmp[trial.nd[i].p0]; trial.nd[i].p1 = (i16)rmp[trial.nd[i].p1]; }
                        }
                        trial.cmap(); for (int i = 0; i < trial.n; ++i) trial.mins(trial.nd[i].val, (i16)i);

                        std::vector<u64> todo;
                        for (int t = 0; t < nt; ++t) if (((mask >> t) & 1U) && trial.fval(puz.targets[t]) < 0) todo.push_back(puz.targets[t]);
                        int rem_b = old_cost + (temp > 0.14 ? 2 : (temp > 0.05 ? 1 : 0));
                        bool ok = !todo.empty();
                        auto tgi = [&](u64 v) -> i8 {
                            auto it2 = std::lower_bound(puz.targets.begin(), puz.targets.end(), v);
                            return (it2 != puz.targets.end() && *it2 == v) ? (i8)(it2 - puz.targets.begin()) : -1;
                        };
                        while (ok && !todo.empty()) {
                            std::vector<u64> bv; bv.reserve(trial.n);
                            for (int i = 0; i < trial.n; ++i) bv.push_back(trial.nd[i].val);
                            f012.build(bv, puz.vl, 200000);
                            int bi = -1, bc = std::min(7, rem_b - (int)todo.size() + 1) + 1;
                            std::vector<SynthOp> bops, cops;
                            for (size_t i = 0; i < todo.size(); ++i) {
                                int cap = bc - 1; if (cap < 1) break;
                                int c = f012.synth_60bit(todo[i], puz.vl, cap, cops, rng);
                                if (c < bc) { bc = c; bi = (int)i; bops = cops; if (bc <= 1) break; }
                            }
                            if (bi < 0) { ok = false; break; }
                            int bef = trial.n;
                            for (const auto& s : bops) {
                                if (trial.fval(s.val) >= 0) continue;
                                i16 ai = trial.fval(s.a), bi2 = trial.fval(s.b);
                                if (ai < 0 || bi2 < 0 || trial.n >= MAX_N) { ok = false; break; }
                                int id = trial.n++;
                                trial.nd[id] = {s.val, s.op, ai, bi2, tgi(s.val), 0, id * 16};
                                trial.mins(s.val, (i16)id);
                            }
                            if (!ok) break;
                            rem_b -= (trial.n - bef); if (rem_b < 0) { ok = false; break; }
                            std::vector<u64> nxt; for (u64 v : todo) if (trial.fval(v) < 0) nxt.push_back(v); todo.swap(nxt);
                        }
                        if (ok && trial.refresh(puz)) built = true;
                    }
                }
            } else {
                // Live-Window 60-bit Mod-Beam + Factor-MITM on a big cone (old_cost >= 4)!
                move_kind = 3;
                int bigs[MAX_N], nb = 0, big_c[MAX_N];
                for (int w = cur.ns; w < cur.n; ++w) {
                    Bits512 dead; int dc = 0; cur.exclusive_cone(&w, 1, dead, dc);
                    if (1 + dc >= 4) { bigs[nb] = w; big_c[nb] = 1 + dc; ++nb; }
                }
                if (nb > 0) {
                    int bi = (int)rng.next_u32((u32)nb);
                    int w = bigs[bi], old_cost = big_c[bi];
                    Bits512 dead; int dc = 0; cur.exclusive_cone(&w, 1, dead, dc);
                    Bits512 forb = cur.desc[w]; forb.or_with(dead);
                    // Build LIVE-WINDOW pool (values actually live at pc = w - ns, plus multi-scale avail!)
                    int lu[MAX_N]; for (int i = 0; i < cur.n; ++i) lu[i] = -1;
                    for (int i = cur.ns; i < cur.n; ++i) { lu[cur.nd[i].p0] = i; lu[cur.nd[i].p1] = i; }
                    std::vector<u64> pool;
                    std::unordered_set<u64> pset;
                    for (int i = 0; i < w; ++i) {
                        if (!forb.test(i) && (i < cur.ns || lu[i] >= w)) { pool.push_back(cur.nd[i].val); pset.insert(cur.nd[i].val); }
                    }
                    // Add nearby available nodes [w-30..w+30] + diverse scales up to 58 values
                    for (int dist = 1; dist < cur.n && (int)pool.size() < 56; ++dist) {
                        for (int sgn : {-1, 1}) {
                            int j = w + sgn * dist;
                            if (j >= 0 && j < cur.n && !forb.test(j) && pset.insert(cur.nd[j].val).second) pool.push_back(cur.nd[j].val);
                        }
                    }
                    f012.build(pool, puz.vl, 180000);
                    std::vector<SynthOp> ops;
                    int cap = old_cost + (temp > 0.15 ? 0 : -1); // strict or lateral on 60-bit cones!
                    if (cap >= 2) {
                        int c = f012.synth_60bit(cur.nd[w].val, puz.vl, cap, ops, rng);
                        if (c <= cap && !ops.empty()) {
                            trial = cur;
                            if (apply_ops_in_place(puz, trial, w, ops.data(), (int)ops.size()) && trial.refresh(puz)) built = true;
                        }
                    }
                }
            }
        }

        if (!built && move_kind == 0) {
            u32 mv = rng.next_u32(100);
            if (mv < 62) {
                // MOVE A: Single-node cone rewrite (1/2/3-op, handles +1 GROWTH to unpin shared hubs!)
                int w = cur.ns + (int)rng.next_u32((u32)(cur.n - cur.ns));
                Bits512 dead; int dcnt = 0;
                cur.exclusive_cone(&w, 1, dead, dcnt);
                int old_cost = 1 + dcnt;
                Bits512 forb = cur.desc[w]; forb.or_with(dead);
                int max_c = std::min(3, old_cost + ((cur.n_comp() < max_len_cap && temp > 0.08) ? 1 : 0));
                bool do3 = (max_c >= 3) && (old_cost >= 2 || rng.next_u32(4) == 0);
                u64 old_p0 = (cur.odeg[cur.nd[w].p0] == 1) ? cur.nd[cur.nd[w].p0].val : 0;
                int np = find_rewrites_balanced(cur, f1, cur.nd[w].val, forb, old_p0, puz.vl, max_c, do3, rng, plans, 22);
                if (np > 0) {
                    int pick = -1; double bsc = 1e9;
                    for (int k = 0; k < np; ++k) {
                        if (plans[k].n_ops == 1) {
                            u64 a = plans[k].ops[0].a_val, b = plans[k].ops[0].b_val;
                            u64 pa = cur.nd[cur.nd[w].p0].val, pb = cur.nd[cur.nd[w].p1].val;
                            if ((a == pa && b == pb) || (a == pb && b == pa)) continue;
                        }
                        double sc = (double)plans[k].cost + (0.4 + 2.0 * temp) * rng.next_double();
                        if (sc < bsc) { bsc = sc; pick = k; }
                    }
                    if (pick >= 0) {
                        trial = cur;
                        if (apply_rp(puz, trial, w, plans[pick]) && trial.refresh(puz)) built = true;
                    }
                }
            } else if (mv < 86) {
                // MOVE B: Atomic 2-Consumer Hub Destruction + Cross-Cone Shared Helper (Inv1(c1) n Inv1(c2))!
                int hubs[MAX_N], nh = 0;
                for (int i = cur.ns; i < cur.n; ++i) if (cur.odeg[i] == 2 && cur.nd[i].tg < 0) hubs[nh++] = i;
                if (nh > 0) {
                    int h = hubs[rng.next_u32((u32)nh)];
                    int cs[2], nc = 0;
                    for (i16 e = cur.ch_head[h]; e >= 0 && nc < 2; e = cur.ch_next[e]) cs[nc++] = cur.ch_to[e];
                    if (nc == 2) {
                        Bits512 dead; int dcnt = 0;
                        cur.exclusive_cone(cs, 2, dead, dcnt);
                        int old_cost = 2 + dcnt;
                        Bits512 forb = cur.desc[cs[0]]; forb.or_with(cur.desc[cs[1]]); forb.or_with(dead); forb.set(h);
                        u64 W1 = cur.nd[cs[0]].val, W2 = cur.nd[cs[1]].val;
                        // B1: Check SHARED HELPER x in Inv1(W1) n Inv1(W2) n F1(Avail)! (ONLY 3 ops for BOTH cs[0] & cs[1]!)
                        std::unordered_map<u64, std::pair<u8, u64>> inv1;
                        inv1.reserve(cur.n * 4);
                        for (int i = 0; i < cur.n; ++i) {
                            if (forb.test(i)) continue;
                            u64 b = cur.nd[i].val;
                            auto put1 = [&](u64 x, u8 op) { if (x && x <= puz.vl && x != cur.nd[h].val && cur.fval(x) < 0) inv1.emplace(x, std::make_pair(op, b)); };
                            if (W1 > b) put1(W1 - b, OP_ADD);
                            if (W1 <= puz.vl - b) put1(W1 + b, OP_SUB);
                            if (b > W1) put1(b - W1, OP_SUB); // W1 = b - x
                            if (b >= 2 && W1 % b == 0) put1(W1 / b, OP_MUL);
                            if (b >= 2 && (u128)W1 * b <= puz.vl) put1(W1 * b, OP_DIV);
                        }
                        bool did_shared = false;
                        for (int i = 0; i < cur.n && !did_shared; ++i) {
                            if (forb.test(i)) continue;
                            u64 b2 = cur.nd[i].val;
                            auto chk2 = [&](u64 x, u8 op2, bool x_first2) {
                                if (did_shared || !x || x > puz.vl) return;
                                auto it1 = inv1.find(x); if (it1 == inv1.end()) return;
                                const auto* rec = f1.valid_recipe(f1.lookup(x), forb);
                                if (!rec) return;
                                // Build W1 and W2 using single shared helper x!
                                u64 b1 = it1->second.second; u8 op1 = it1->second.first;
                                u64 a1 = x, c1_b = b1;
                                if (eval_op(op1, x, b1, puz.vl) != W1) { a1 = b1; c1_b = x; }
                                if (eval_op(op1, a1, c1_b, puz.vl) != W1) return;
                                u64 a2 = x_first2 ? x : b2, c2_b = x_first2 ? b2 : x;
                                if (eval_op(op2, a2, c2_b, puz.vl) != W2) return;
                                SynthOp ops1[2] = {{x, rec->op, cur.nd[rec->a].val, cur.nd[rec->b].val}, {W1, op1, a1, c1_b}};
                                SynthOp ops2[1] = {{W2, op2, a2, c2_b}};
                                trial = cur;
                                if (apply_ops_in_place(puz, trial, cs[0], ops1, 2) &&
                                    apply_ops_in_place(puz, trial, cs[1], ops2, 1) && trial.refresh(puz)) {
                                    built = true; did_shared = true; move_kind = 1;
                                }
                            };
                            if (W2 > b2) chk2(W2 - b2, OP_ADD, true);
                            if (W2 <= puz.vl - b2) chk2(W2 + b2, OP_SUB, true);
                            if (b2 > W2) chk2(b2 - W2, OP_SUB, false);
                            if (b2 >= 2 && W2 % b2 == 0) chk2(W2 / b2, OP_MUL, true);
                            if (b2 >= 2 && (u128)W2 * b2 <= puz.vl) chk2(W2 * b2, OP_DIV, true);
                        }
                        if (!did_shared) {
                            // B2: Independent rewrite of cs[0] & cs[1] avoiding h
                            int n1 = find_rewrites_balanced(cur, f1, W1, forb, cur.nd[h].val, puz.vl, 2, false, rng, plans, 12);
                            int n2 = (n1 > 0) ? find_rewrites_balanced(cur, f1, W2, forb, cur.nd[h].val, puz.vl, 2, false, rng, plans2, 12) : 0;
                            if (n1 > 0 && n2 > 0) {
                                int p1 = 0, p2 = 0, bs = 99;
                                for (int i1 = 0; i1 < n1; ++i1) for (int i2 = 0; i2 < n2; ++i2) {
                                    if (plans[i1].cost + plans2[i2].cost < bs) { bs = plans[i1].cost + plans2[i2].cost; p1 = i1; p2 = i2; }
                                }
                                if (bs <= old_cost + (temp > 0.14 ? 1 : 0)) {
                                    trial = cur;
                                    if (apply_rp(puz, trial, cs[0], plans[p1]) && apply_rp(puz, trial, cs[1], plans2[p2]) && trial.refresh(puz)) built = true;
                                }
                            }
                        }
                    }
                }
            } else {
                // MOVE C: Undirected Edge-Flip (reverse c -> ch into c = ch inv_op other!)
                int w = cur.ns + (int)rng.next_u32((u32)(cur.n - cur.ns));
                int chs[16], nch = 0;
                for (i16 e = cur.ch_head[w]; e >= 0 && nch < 16; e = cur.ch_next[e]) {
                    int c = cur.ch_to[e]; if (cur.nd[c].p0 != cur.nd[c].p1) chs[nch++] = c;
                }
                if (nch > 0) {
                    int ch = chs[rng.next_u32((u32)nch)];
                    int other = (cur.nd[ch].p0 == w) ? cur.nd[ch].p1 : cur.nd[ch].p0;
                    if (!cur.desc[w].test(other)) {
                        u8 rev_op = 0; i16 ra = -1, rb = -1; u8 cop = cur.nd[ch].op; bool wf = (cur.nd[ch].p0 == w);
                        if (cop == OP_ADD) { rev_op = OP_SUB; ra = (i16)ch; rb = (i16)other; }
                        else if (cop == OP_SUB) { rev_op = wf ? OP_ADD : OP_SUB; ra = wf ? (i16)ch : (i16)other; rb = wf ? (i16)other : (i16)ch; }
                        else if (cop == OP_MUL) { rev_op = OP_DIV; ra = (i16)ch; rb = (i16)other; }
                        else if (cop == OP_DIV) { rev_op = wf ? OP_MUL : OP_DIV; ra = wf ? (i16)ch : (i16)other; rb = wf ? (i16)other : (i16)ch; }
                        if (eval_op(rev_op, cur.nd[ra].val, cur.nd[rb].val, puz.vl) == cur.nd[w].val) {
                            Bits512 forb = cur.desc[w]; forb.or_with(cur.desc[ch]);
                            int np = find_rewrites_balanced(cur, f1, cur.nd[ch].val, forb, cur.nd[w].val, puz.vl, 3, true, rng, plans, 12);
                            if (np > 0) {
                                int pick = 0; for (int k = 1; k < np; ++k) if (plans[k].cost < plans[pick].cost) pick = k;
                                trial = cur;
                                trial.nd[w].op = rev_op; trial.nd[w].p0 = ra; trial.nd[w].p1 = rb;
                                trial.nd[w].sk = trial.nd[ch].sk + 4;
                                if (apply_rp(puz, trial, ch, plans[pick]) && trial.refresh(puz)) built = true;
                            }
                        }
                    }
                }
            }
        }

        if (!built) continue;
        if (trial.n_comp() > max_len_cap) continue;

        int tpk = eval_peak(trial);
        if (tpk > MAX_REGS) {
            if (trial.n_comp() < best_len) tpk = anneal_dag_peak(trial, puz, rng, 15000);
            else if (tpk > max_pk) tpk = anneal_dag_peak(trial, puz, rng, 1500);
        }
        if (tpk > max_pk) continue;

        double new_E = energy(trial.n_comp(), tpk);
        double dE = new_E - cur_E;
        if (dE <= 0.0 || (temp > 1e-6 && rng.next_double() < std::exp(-dE / temp))) {
            int dN = trial.n_comp() - cur.n_comp();
            cur = trial; cur_pk = tpk;
            f1.build(cur, puz.vl);
            ++acc;
            if (dN > 0) ++grow_acc; else if (dN < 0) ++drop_acc;
            if (dN < 0) {
                if (move_kind == 1) ++shared_hits;
                else if (move_kind == 2) ++ruin_hits;
                else if (move_kind == 3) ++cone60_hits;
            }
            if (cur_pk <= MAX_REGS && cur.n_comp() < best_len) {
                best_len = cur.n_comp();
                best_dag = cur;
                std::cout << "  [" << puz.id << " " << std::fixed << std::setprecision(2) << elap()
                          << "s] NEW BEST: " << best_len << " (astra=" << start_len << ", ref=" << ref_len
                          << ", saved=" << (start_len - best_len) << ", pk=" << cur_pk
                          << ", mk=" << move_kind << ", it=" << it << ")\n" << std::flush;
            }
        }
    }
    std::cout << "[DONE " << puz.id << "] " << start_len << " -> " << best_len
              << " (ref=" << ref_len << ", saved=" << (start_len - best_len)
              << ", it=" << it << ", acc=" << acc << " [G=" << grow_acc << " D=" << drop_acc
              << " sh=" << shared_hits << " ruin=" << ruin_hits << " c60=" << cone60_hits << "])\n" << std::flush;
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
                std::sort(p.targets.begin(), p.targets.end()); p.vl = std::stoull(c[3]);
                puzs[p.id] = std::move(p);
            }
        }
    }
    std::unordered_map<std::string, std::vector<Inst>> seeds;
    {
        std::ifstream f("D:/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_astra_cleanroom_grandmaster/submission_cleanroom_astra.csv");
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
                solve_one(puzs[tests[i].first], seeds[tests[i].first], tests[i].second, 25.0);
            }
        });
    }
    for (auto& th : ths) th.join();
    return 0;
}
