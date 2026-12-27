// Breakthrough Test: Factor-MITM (X +- v = f1*f1 & 2-stage (X +- v1)/d -> q +- v2 = f1*f1)
// BOTH as From-Scratch Greedy Steiner Builder AND as k=1..4 Target/Hub Ruin-and-Recreate Optimizer!
// Tests on scored_0252 (76 vs 61), scored_0350 (59 vs 48), scored_0773 (47 vs 38),
//          scored_0182 (164 vs 118), scored_0369 (260 vs 196), scored_0744 (307 vs 257)!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_factor4_v2.cpp -o test_factor4_v2.exe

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

// Fast F0 U F1 table (stores 2 disjoint producers per F1 value!)
struct F01Table {
    static constexpr u32 HSIZE = 1U << 19;
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 16;
    static constexpr u32 BMASK = BWORDS - 1;
    struct Entry { u64 val; u32 gen; u8 dep; u8 op, op2; u16 a, b, a2, b2; u8 has2; };
    std::vector<u64> bloom;
    std::vector<Entry> tab;
    std::vector<u64> f0;
    std::vector<int> f0_id;
    u32 cur_gen = 1;
    F01Table() : bloom(BWORDS, 0), tab(HSIZE) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); }

    inline void badd(u64 h) { u32 i=(u32)(h>>32)&BMASK; bloom[i]|=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); }
    inline bool bmay(u64 h) const { u32 i=(u32)(h>>32)&BMASK; u64 m=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); return (bloom[i]&m)==m; }

    inline bool lookup(u64 v, const Bits512& forb, int& dep_out, u8& op_out, u64& a_out, u64& b_out) const {
        u64 h = splitmix64(v);
        if (!bmay(h)) return false;
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) {
            if (tab[s].val == v) {
                const auto& e = tab[s];
                if (e.dep == 0) {
                    if (!forb.test(e.a)) { dep_out = 0; return true; }
                    // Could also be formed in F1 via e.has2?
                    if (e.has2 && !forb.test(e.a2) && !forb.test(e.b2)) {
                        dep_out = 1; op_out = e.op2; a_out = f0_by_id(e.a2); b_out = f0_by_id(e.b2); return true;
                    }
                    return false;
                } else {
                    if (!forb.test(e.a) && !forb.test(e.b)) {
                        dep_out = 1; op_out = e.op; a_out = f0_by_id(e.a); b_out = f0_by_id(e.b); return true;
                    }
                    if (e.has2 && !forb.test(e.a2) && !forb.test(e.b2)) {
                        dep_out = 1; op_out = e.op2; a_out = f0_by_id(e.a2); b_out = f0_by_id(e.b2); return true;
                    }
                    return false;
                }
            }
            s = (s + 1) & HMASK;
        }
        return false;
    }
    u64 id_val[MAX_N];
    inline u64 f0_by_id(int id) const { return id_val[id]; }

    void build_from_dag(const ValueDAG& dag, const Bits512& forb, u64 vl) {
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        f0.clear(); f0_id.clear();
        for (int i = 0; i < dag.n; ++i) {
            id_val[i] = dag.nd[i].val;
            if (!forb.test(i)) { f0.push_back(dag.nd[i].val); f0_id.push_back(i); }
        }
        auto ins = [&](u64 v, u8 dep, u8 op, int a, int b) {
            if (!v || v > vl) return;
            u64 h = splitmix64(v);
            u32 s = (u32)h & HMASK;
            while (tab[s].gen == cur_gen) {
                if (tab[s].val == v) {
                    if (!tab[s].has2 && dep == 1 && a != tab[s].a && a != tab[s].b && b != tab[s].a && b != tab[s].b) {
                        tab[s].has2 = 1; tab[s].op2 = op; tab[s].a2 = (u16)a; tab[s].b2 = (u16)b;
                    }
                    return;
                }
                s = (s + 1) & HMASK;
            }
            badd(h); tab[s] = {v, cur_gen, dep, op, 0, (u16)a, (u16)b, 0, 0, 0};
        };
        int m = (int)f0.size();
        for (int i = 0; i < m; ++i) ins(f0[i], 0, 0, f0_id[i], f0_id[i]);
        for (int i = 0; i < m; ++i) {
            u64 a = f0[i]; int aid = f0_id[i];
            if (a <= vl - a) ins(a + a, 1, OP_ADD, aid, aid);
            if ((u128)a * a <= vl) ins(a * a, 1, OP_MUL, aid, aid);
            ins(1, 1, OP_DIV, aid, aid);
            for (int j = i + 1; j < m; ++j) {
                u64 b = f0[j]; int bid = f0_id[j];
                if (a <= vl - b) ins(a + b, 1, OP_ADD, aid, bid);
                if (a > b) { ins(a - b, 1, OP_SUB, aid, bid); if (a % b == 0) ins(a / b, 1, OP_DIV, aid, bid); }
                else if (b > a) { ins(b - a, 1, OP_SUB, bid, aid); if (b % a == 0) ins(b / a, 1, OP_DIV, bid, aid); }
                if ((u128)a * b <= vl) ins(a * b, 1, OP_MUL, aid, bid);
            }
        }
    }
};

// Exact 0..4 op Factor-MITM: X in F0/F1, X +- v in F1, X = f1*f1, X +- v = f1*f1 (and f0*f1)!
static int synth_upto4(const F01Table& f01, const Bits512& forb, u64 X, u64 vl, int max_ops,
                       std::vector<SynthOp>& best_ops, bool fast_mode) {
    int best = max_ops + 1;
    best_ops.clear();
    int dep; u8 op; u64 oa, ob;
    if (f01.lookup(X, forb, dep, op, oa, ob) && dep < best) {
        best = dep; best_ops.clear();
        if (dep == 1) best_ops.push_back({X, op, oa, ob});
        if (best <= 1) return best;
    }
    for (size_t i = 0; i < f01.f0.size(); ++i) {
        u64 v = f01.f0[i];
        auto try2 = [&](u64 z, u8 o2, u64 a2, u64 b2) {
            if (f01.lookup(z, forb, dep, op, oa, ob) && dep + 1 < best) {
                best = dep + 1; best_ops.clear();
                if (dep == 1) best_ops.push_back({z, op, oa, ob});
                best_ops.push_back({X, o2, a2, b2});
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

    std::vector<u64> divs;
    auto check_u = [&](u64 U, int add_c, u8 fin_op, u64 fa, u64 fb) {
        if (add_c + 2 >= best) return;
        get_divs(U, divs, 160, fast_mode ? 350 : 700);
        for (u64 d : divs) {
            if (d < 2 || d * d > U) continue;
            int dd; u8 od; u64 da, db;
            if (!f01.lookup(d, forb, dd, od, da, db)) continue;
            if (add_c + dd + 1 >= best) continue;
            int dq; u8 oq; u64 qa, qb;
            if (!f01.lookup(U / d, forb, dq, oq, qa, qb)) continue;
            int tot = add_c + dd + dq + 1 - (U / d == d && dd == 1 ? 1 : 0);
            if (tot < best) {
                best = tot; best_ops.clear();
                if (dd == 1) best_ops.push_back({d, od, da, db});
                if (dq == 1 && U / d != d) best_ops.push_back({U / d, oq, qa, qb});
                best_ops.push_back({U, OP_MUL, d, U / d});
                if (add_c) best_ops.push_back({X, fin_op, fa, fb});
            }
        }
    };
    check_u(X, 0, 0, 0, 0);
    if (best <= 3 || max_ops < 4) return best <= max_ops ? best : 99;

    int lim_v = fast_mode ? std::min<int>((int)f01.f0.size(), 44) : (int)f01.f0.size();
    for (int i = 0; i < lim_v && best > 3; ++i) {
        u64 v = f01.f0[i];
        if (X > v) check_u(X - v, 1, OP_ADD, X - v, v);
        else if (v > X) check_u(v - X, 1, OP_SUB, v, v - X);
        if (X <= vl - v) check_u(X + v, 1, OP_SUB, X + v, v);
    }
    return best <= max_ops ? best : 99;
}

// 2-Stage 0..8 op Factor-MITM: (T +- v1) / d -> synth_upto4(q)!
static int synth_general(const F01Table& f01, const Bits512& forb, u64 T, u64 vl, int max_ops,
                         std::vector<SynthOp>& best_ops, Rng& rng, int max_q_try = 32) {
    int best = synth_upto4(f01, forb, T, vl, std::min(max_ops, 4), best_ops, false);
    if (best <= 4 || max_ops <= 4) return best <= max_ops ? best : 99;

    struct QCand { u64 q; int cost; double rank; std::vector<SynthOp> tail; };
    std::vector<QCand> qs;
    std::vector<u64> divs;
    auto push_q = [&](u64 U, int add_c, u8 fin_op, u64 fa, u64 fb) {
        get_divs(U, divs, 160, 550);
        for (u64 d : divs) {
            if (d < 4 || d >= U) continue;
            int dd; u8 od; u64 da, db;
            if (!f01.lookup(d, forb, dd, od, da, db)) continue;
            int nc = add_c + dd + 1;
            if (nc + 2 >= best) continue;
            u64 q = U / d;
            double rk = nc + 0.145 * std::log2((double)q + 1.0);
            QCand qc; qc.q = q; qc.cost = nc; qc.rank = rk;
            if (dd == 1) qc.tail.push_back({d, od, da, db});
            qc.tail.push_back({U, OP_MUL, q, d});
            if (add_c) qc.tail.push_back({T, fin_op, fa, fb});
            qs.push_back(std::move(qc));
        }
    };
    push_q(T, 0, 0, 0, 0);
    int nv = (int)f01.f0.size();
    int k_v = std::min(nv, 56);
    for (int i = 0; i < k_v; ++i) {
        int idx = (i < k_v / 2) ? i : (int)rng.next_u32((u32)nv);
        u64 v = f01.f0[idx];
        if (T > v) push_q(T - v, 1, OP_ADD, T - v, v);
        else if (v > T) push_q(v - T, 1, OP_SUB, v, v - T);
        if (T <= vl - v) push_q(T + v, 1, OP_SUB, T + v, v);
    }
    std::sort(qs.begin(), qs.end(), [](const QCand& a, const QCand& b) { return a.rank < b.rank; });
    std::unordered_map<u64, int> seen;
    int tried = 0;
    std::vector<SynthOp> sub;
    for (const auto& qc : qs) {
        if (tried >= max_q_try || qc.cost + 2 >= best) break;
        if (seen.count(qc.q) && seen[qc.q] <= qc.cost) continue;
        seen[qc.q] = qc.cost;
        ++tried;
        int rem = std::min(4, best - 1 - qc.cost);
        int sc = synth_upto4(f01, forb, qc.q, vl, rem, sub, true);
        if (sc < 99 && qc.cost + sc < best) {
            best = qc.cost + sc;
            best_ops = sub;
            for (const auto& op : qc.tail) best_ops.push_back(op);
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

static void run_one(const Puzzle& puz, const std::vector<Inst>& seed_prog, double sec) {
    auto t0 = std::chrono::steady_clock::now();
    auto elap = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    Rng rng(99991ULL ^ splitmix64(puz.vl));
    ValueDAG cur;
    ValueDAG::from_prog(puz, seed_prog, cur);
    int start_len = cur.n_comp();
    int best_len = start_len;

    F01Table f01;
    Bits512 desc[MAX_N];
    int nt = (int)puz.targets.size();
    int it = 0, acc = 0;

    while (elap() < sec) {
        ++it;
        cur.compute_desc(desc);
        double frac = std::min(1.0, elap() / sec);
        double temp = 0.8 * std::pow(0.02 / 0.8, frac);

        // Pick a subset of k = 1, 2, or 3 targets (or a shared hub's target set <= 4!)
        std::vector<int> frontier;
        u32 mv = rng.next_u32(100);
        if (mv < 45) {
            int t = (int)rng.next_u32((u32)nt);
            i16 tid = cur.fval(puz.targets[t]);
            if (tid >= cur.ns) frontier.push_back(tid);
        } else if (mv < 80 && nt >= 2) {
            int hubs[MAX_N], nh = 0;
            for (int i = cur.ns; i < cur.n; ++i) {
                int pc = std::popcount(cur.rtg[i]);
                if (pc >= 2 && pc <= 4) hubs[nh++] = i;
            }
            u32 mask = 0;
            if (nh > 0 && rng.next_u32(3) < 2) mask = cur.rtg[hubs[rng.next_u32((u32)nh)]];
            else {
                int t1 = (int)rng.next_u32((u32)nt);
                int t2 = (int)rng.next_u32((u32)(nt - 1));
                if (t2 >= t1) ++t2;
                mask = (1U << t1) | (1U << t2);
            }
            for (int t = 0; t < nt; ++t) if ((mask >> t) & 1U) {
                i16 tid = cur.fval(puz.targets[t]);
                if (tid >= cur.ns) frontier.push_back(tid);
            }
        } else {
            // Pick ANY internal node u (out_deg 1..3), trace to frontier!
            int cands[MAX_N], nc = 0;
            for (int i = cur.ns; i < cur.n; ++i) if (cur.nd[i].tg < 0 && cur.odeg[i] >= 1 && cur.odeg[i] <= 3) cands[nc++] = i;
            if (!nc) continue;
            int u = cands[rng.next_u32((u32)nc)];
            std::queue<int> q; for (i16 c : cur.ch[u]) q.push(c);
            while (!q.empty() && frontier.size() <= 3) {
                int c = q.front(); q.pop();
                if (cur.nd[c].tg >= 0 || cur.odeg[c] >= 2) {
                    if (std::find(frontier.begin(), frontier.end(), c) == frontier.end()) frontier.push_back(c);
                } else for (i16 cc : cur.ch[c]) q.push(cc);
            }
            if (frontier.size() > 3) continue;
        }
        if (frontier.empty()) continue;

        // Sort frontier so any ancestor comes BEFORE its descendant? Better: reject if one is desc of another!
        bool nested = false;
        for (size_t i = 0; i < frontier.size(); ++i)
            for (size_t j = 0; j < frontier.size(); ++j)
                if (i != j && desc[frontier[i]].test(frontier[j])) nested = true;
        if (nested) continue;

        Bits512 dead; int dcnt = 0;
        cur.exclusive_inputs(frontier, dead, dcnt);
        int old_cost = dcnt + (int)frontier.size();
        if (old_cost <= (int)frontier.size()) continue; // skip 1-op-per-frontier unless >1

        Bits512 forb = dead;
        for (int f : frontier) forb.or_with(desc[f]);

        // Shuffle frontier order
        for (int i = (int)frontier.size() - 1; i > 0; --i) std::swap(frontier[i], frontier[rng.next_u32((u32)(i + 1))]);

        ValueDAG trial = cur;
        int rem_budget = old_cost + (temp > 0.25 ? 1 : 0);
        bool ok = true;
        std::vector<SynthOp> sops;
        for (size_t fi = 0; fi < frontier.size(); ++fi) {
            int f = frontier[fi];
            f01.build_from_dag(trial, forb, puz.vl);
            int cap = std::min(8, rem_budget - (int)(frontier.size() - 1 - fi));
            if (cap <= 0) { ok = false; break; }
            int c = synth_general(f01, forb, cur.nd[f].val, puz.vl, cap, sops, rng, 24);
            if (c >= 99) { ok = false; break; }
            int bn = trial.n;
            if (!replace_in_place(puz, trial, f, sops)) { ok = false; break; }
            rem_budget -= ((trial.n - bn) + 1);
            if (rem_budget < 0) { ok = false; break; }
        }
        if (!ok || !trial.refresh(puz)) continue;
        int dN = trial.n_comp() - cur.n_comp();
        if (dN <= 0 || (temp > 1e-6 && rng.next_double() < std::exp(-(double)dN / temp))) {
            cur = trial; ++acc;
            if (cur.n_comp() < best_len) {
                best_len = cur.n_comp();
                std::cout << "  [" << puz.id << " " << std::fixed << std::setprecision(2) << elap()
                          << "s] NEW BEST: " << best_len << " (saved=" << (start_len - best_len) << ", it=" << it << ")\n" << std::flush;
            }
        }
    }
    std::cout << "[DONE " << puz.id << "] " << start_len << " -> " << best_len
              << " (saved=" << (start_len - best_len) << ", it=" << it << ", acc=" << acc << ")\n" << std::flush;
}

int main() {
    std::vector<std::string> ids = {"scored_0252", "scored_0350", "scored_0773", "scored_0182", "scored_0369", "scored_0744"};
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
    // Run 3 at a time (<= 3 threads!)
    for (int b = 0; b < 6; b += 3) {
        std::vector<std::thread> ths;
        for (int j = b; j < b + 3; ++j) {
            std::string pid = ids[j];
            ths.emplace_back([&, pid]() { run_one(puzs[pid], progs[pid], 12.0); });
        }
        for (auto& t : ths) t.join();
    }
    return 0;
}
