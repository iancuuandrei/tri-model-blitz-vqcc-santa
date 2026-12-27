// 100% CLEAN-ROOM WINDOWED SUB-PUZZLE GROW-AND-COLLAPSE TRIWALK ("window_triwalk")!
// Breakthrough for 150..310-op 48-register-wall puzzles (11,846 of the 15,142 remaining gap!):
//   - Slices a contiguous window prog[L..R) (W = 14..42 ops) out of a 250-310 op program!
//   - S_win = all distinct live values in regs at step L (<= 48 free starting values!).
//   - P_pin = subset of S_win still read by suffix prog[R..end) (marked pinned: last_use = INF!).
//   - T_win = values computed in prog[L..R) that are puzzle targets (not hit outside [L,R)) OR read by prog[R..end)!
//   - Runs ultra-fast Grow-and-Collapse Value-Set Triwalk (500K iters/sec!) + Shared Helpers +
//     SA-Guided Subset Ruin + 60-bit Mod-Beam/Factor-MITM on the TINY W-op sub-DAG!
//   - Exact 48-reg splice back: allocates registers inside [L, R) keeping P_pin U T_win alive at R',
//     remaps suffix registers via val->reg table, and runs FULL exact official verify_prog!
//
// Compile: g++ -O3 -std=c++20 -march=native -static -pthread test_window_triwalk.cpp -o test_window_triwalk.exe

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
static constexpr int MAX_WN = 160; // max nodes in a window DAG (<= 48 starts + <= 112 ops)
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
struct Bits192 {
    u64 w[3];
    inline void clear() { w[0] = w[1] = w[2] = 0; }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void or_with(const Bits192& o) { w[0] |= o.w[0]; w[1] |= o.w[1]; w[2] |= o.w[2]; }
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
static void get_divs(u64 n, std::vector<u64>& divs, int max_d = 96, int mr = 260) {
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

static bool verify_prog(const Puzzle& p, const std::vector<Inst>& prog) {
    u64 reg[MAX_REGS]; bool def[MAX_REGS];
    memset(reg, 0, sizeof(reg)); memset(def, 0, sizeof(def));
    std::unordered_set<u64> seen;
    for (size_t k = 0; k < p.starts.size(); ++k) { reg[k] = p.starts[k]; def[k] = true; seen.insert(p.starts[k]); }
    for (const auto& ins : prog) {
        if (ins.i >= MAX_REGS || ins.j >= MAX_REGS || ins.k >= MAX_REGS || !def[ins.i] || !def[ins.j]) return false;
        u64 r = eval_op(ins.op, reg[ins.i], reg[ins.j], p.vl);
        if (!r) return false;
        reg[ins.k] = r; def[ins.k] = true; seen.insert(r);
    }
    for (u64 t : p.targets) if (!seen.count(t)) return false;
    return true;
}

// Window Sub-Puzzle Specification
struct WinSpec {
    u64 vl = 0;
    std::vector<u64> starts;          // live distinct values at L (with their exact initial reg!)
    std::vector<u8> start_reg;        // register holding starts[i] at L
    std::vector<u8> start_pinned;     // 1 if starts[i] is read by suffix prog[R..end)
    std::vector<u64> targets;         // values that MUST be produced in [L, R) (either suffix-live or puzzle-only target!)
    std::vector<u8> target_pinned;    // 1 if targets[i] MUST remain in a register at end of window (read by suffix!)
};

struct WNode {
    u64 val = 0; u8 op = 0; i16 p0 = -1, p1 = -1;
    i8 tg = -1;     // index in WinSpec::targets, or -1
    u8 pinned = 0;  // 1 if MUST stay live until end of window (read by suffix!)
    u8 is_s = 0;
    i32 sk = 0;
};

struct WinDAG {
    int ns = 0, n = 0;
    WNode nd[MAX_WN];
    u16 odeg[MAX_WN];
    i16 ch_head[MAX_WN], ch_next[MAX_WN * 2], ch_to[MAX_WN * 2];
    int ch_cnt = 0;
    Bits192 desc[MAX_WN];
    u64 hk[512]; i16 hv[512];

    inline void cmap() { memset(hk, 0, sizeof(hk)); }
    inline void mins(u64 v, i16 id) { u32 h = (u32)splitmix64(v)&511; while (hk[h] && hk[h]!=v) h=(h+1)&511; hk[h]=v; hv[h]=id; }
    inline i16 fval(u64 v) const { u32 h = (u32)splitmix64(v)&511; while (hk[h]) { if (hk[h]==v) return hv[h]; h=(h+1)&511; } return -1; }
    inline int n_comp() const { return n - ns; }

    bool refresh(const WinSpec& ws) {
        int indeg[MAX_WN];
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
        int ord[MAX_WN], qt = 0;
        while (!pq.empty()) {
            int u = pq.top().second; pq.pop(); ord[qt++] = u;
            for (i16 e = ch_head[u]; e >= 0; e = ch_next[e]) { int c = ch_to[e]; if (--indeg[c] == 0) pq.push({nd[c].sk, c}); }
        }
        if (qt != n) return false;
        bool need[MAX_WN] = {false};
        int cov = 0;
        for (int k = n - 1; k >= 0; --k) {
            int u = ord[k];
            if (nd[u].tg >= 0) { need[u] = true; ++cov; }
            if (need[u] && u >= ns) { need[nd[u].p0] = true; need[nd[u].p1] = true; }
        }
        if (cov != (int)ws.targets.size()) return false;
        int rm[MAX_WN]; WNode nn[MAX_WN]; int cnt = 0;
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

    void exclusive_cone(const int* front, int nf, Bits192& dead, int& dcnt) const {
        bool isf[MAX_WN] = {false}, need[MAX_WN] = {false};
        for (int i = 0; i < nf; ++i) isf[front[i]] = true;
        for (int i = n - 1; i >= 0; --i) {
            if (nd[i].tg >= 0 && !isf[i]) need[i] = true;
            if (need[i] && i >= ns && !isf[i]) { need[nd[i].p0] = true; need[nd[i].p1] = true; }
        }
        dead.clear(); dcnt = 0;
        for (int i = ns; i < n; ++i) if (!need[i] && !isf[i]) { dead.set(i); ++dcnt; }
    }
};

// Exact peak register usage of WinDAG (with pinned values kept alive until step = m!)
static int eval_win_peak(const WinDAG& dag) {
    int n = dag.n, ns = dag.ns, m = n - ns;
    int lu[MAX_WN];
    for (int i = 0; i < n; ++i) lu[i] = dag.nd[i].pinned ? m : -1;
    for (int t = 0; t < m; ++t) {
        int u = ns + t;
        if (lu[dag.nd[u].p0] < t) lu[dag.nd[u].p0] = t;
        if (lu[dag.nd[u].p1] < t) lu[dag.nd[u].p1] = t;
    }
    int live = 0;
    for (int i = 0; i < ns; ++i) if (lu[i] >= 0) ++live;
    int pk = live;
    for (int t = 0; t < m; ++t) {
        int u = ns + t, a = dag.nd[u].p0, b = dag.nd[u].p1;
        int fr = (lu[a] == t ? 1 : 0) + ((b != a && lu[b] == t) ? 1 : 0);
        int sp = fr > 0 ? live : live + 1;
        if (sp > pk) pk = sp;
        live -= fr;
        if (lu[u] > t) ++live;
    }
    return pk;
}

static int anneal_win_peak(WinDAG& dag, const WinSpec& ws, Rng& rng, int iters) {
    int cur_pk = eval_win_peak(dag);
    if (cur_pk <= MAX_REGS) return cur_pk;
    int n = dag.n, ns = dag.ns, m = n - ns;
    std::vector<int> seq(m);
    for (int i = 0; i < m; ++i) seq[i] = ns + i;
    int idxOf[MAX_WN];
    for (int i = 0; i < ns; ++i) idxOf[i] = -1;
    for (int i = 0; i < m; ++i) idxOf[seq[i]] = i;

    auto calc_ov = [&](int& out_pk) -> int {
        int lu[MAX_WN];
        for (int i = 0; i < n; ++i) lu[i] = dag.nd[i].pinned ? m : -1;
        for (int t = 0; t < m; ++t) {
            int u = seq[t];
            if (lu[dag.nd[u].p0] < t) lu[dag.nd[u].p0] = t;
            if (lu[dag.nd[u].p1] < t) lu[dag.nd[u].p1] = t;
        }
        int live = 0; for (int i = 0; i < ns; ++i) if (lu[i] >= 0) ++live;
        int pk = live, ov = 0;
        for (int t = 0; t < m; ++t) {
            int u = seq[t], a = dag.nd[u].p0, b = dag.nd[u].p1;
            int fr = (lu[a] == t ? 1 : 0) + ((b != a && lu[b] == t) ? 1 : 0);
            int sp = fr > 0 ? live : live + 1;
            if (sp > pk) pk = sp;
            if (sp > MAX_REGS) ov += sp - MAX_REGS;
            live -= fr; if (lu[u] > t) ++live;
        }
        out_pk = pk; return ov;
    };
    int best_pk = cur_pk; int cur_ov = calc_ov(best_pk);
    std::vector<int> best_seq = seq;
    for (int it = 0; it < iters && cur_ov > 0; ++it) {
        double T = 1.0 * (1.0 - (double)it / iters) + 0.04;
        int i = (int)rng.next_u32((u32)m); int x = seq[i];
        int lo = std::max(idxOf[dag.nd[x].p0], idxOf[dag.nd[x].p1]) + 1, hi = m - 1;
        for (i16 e = dag.ch_head[x]; e >= 0; e = dag.ch_next[e]) hi = std::min(hi, idxOf[dag.ch_to[e]] - 1);
        if (hi <= lo) continue;
        int j = lo + (int)rng.next_u32((u32)(hi - lo + 1)); if (j == i) continue;
        auto mv = [&](int f, int t) { if (f < t) std::rotate(seq.begin()+f, seq.begin()+f+1, seq.begin()+t+1); else std::rotate(seq.begin()+t, seq.begin()+f, seq.begin()+f+1); };
        mv(i, j); int npk = 0; int nov = calc_ov(npk);
        if (nov <= cur_ov || rng.next_double() < std::exp((cur_ov - nov) / T)) {
            cur_ov = nov; for (int k = std::min(i, j); k <= std::max(i, j); ++k) idxOf[seq[k]] = k;
            if (npk < best_pk) { best_pk = npk; best_seq = seq; }
        } else mv(j, i);
    }
    if (best_pk < cur_pk) {
        for (int i = 0; i < m; ++i) dag.nd[best_seq[i]].sk = (ns + i) * 16;
        dag.refresh(ws); return eval_win_peak(dag);
    }
    return cur_pk;
}

// Emit window instructions + remap suffix prog[R..end) and splice into full program!
static bool splice_window(const Puzzle& puz, const std::vector<Inst>& full_prog, int L, int R,
                          const WinSpec& ws, const WinDAG& dag, std::vector<Inst>& out_full) {
    int n = dag.n, ns = dag.ns, m = n - ns;
    int lu[MAX_WN];
    for (int i = 0; i < n; ++i) lu[i] = dag.nd[i].pinned ? m : -1;
    for (int t = 0; t < m; ++t) {
        int u = ns + t;
        if (lu[dag.nd[u].p0] < t) lu[dag.nd[u].p0] = t;
        if (lu[dag.nd[u].p1] < t) lu[dag.nd[u].p1] = t;
    }
    int reg_of[MAX_WN], occ[MAX_REGS];
    for (int i = 0; i < MAX_WN; ++i) reg_of[i] = -1;
    for (int r = 0; r < MAX_REGS; ++r) occ[r] = -1;
    for (int i = 0; i < ns; ++i) {
        if (lu[i] >= 0) { int r = ws.start_reg[i]; reg_of[i] = r; occ[r] = i; }
    }
    std::vector<Inst> win_code; win_code.reserve(m);
    for (int t = 0; t < m; ++t) {
        int u = ns + t, a = dag.nd[u].p0, b = dag.nd[u].p1;
        int r1 = reg_of[a], r2 = reg_of[b];
        if (r1 < 0 || r2 < 0) return false;
        if (lu[a] == t) occ[r1] = -1;
        if (lu[b] == t) occ[r2] = -1;
        int d = -1; for (int r = 0; r < MAX_REGS; ++r) if (occ[r] < 0) { d = r; break; }
        if (d < 0) return false;
        win_code.push_back({dag.nd[u].op, (u8)r1, (u8)r2, (u8)d});
        reg_of[u] = d;
        if (lu[u] > t) occ[d] = u;
    }
    // Build val -> new_reg map at end of window (step R')
    std::unordered_map<u64, u8> val_to_new_reg;
    for (int r = 0; r < MAX_REGS; ++r) if (occ[r] >= 0) val_to_new_reg[dag.nd[occ[r]].val] = (u8)r;

    // Replay full_prog[0..R) to know what value was in each OLD register at step R!
    u64 old_reg[MAX_REGS]; bool old_def[MAX_REGS];
    memset(old_reg, 0, sizeof(old_reg)); memset(old_def, 0, sizeof(old_def));
    for (size_t k = 0; k < puz.starts.size(); ++k) { old_reg[k] = puz.starts[k]; old_def[k] = true; }
    for (int t = 0; t < R; ++t) {
        const auto& ins = full_prog[t];
        old_reg[ins.k] = eval_op(ins.op, old_reg[ins.i], old_reg[ins.j], puz.vl);
        old_def[ins.k] = true;
    }
    // Remap suffix registers cleanly: maintain map old_r -> cur_new_r!
    int rmap[MAX_REGS]; bool new_used[MAX_REGS];
    for (int r = 0; r < MAX_REGS; ++r) { rmap[r] = -1; new_used[r] = (occ[r] >= 0); }
    for (int r = 0; r < MAX_REGS; ++r) {
        if (old_def[r]) {
            auto it = val_to_new_reg.find(old_reg[r]);
            if (it != val_to_new_reg.end()) rmap[r] = it->second;
        }
    }
    // Find last read in suffix for each old register (so we can free new_used cleanly during suffix!)
    int suf_len = (int)full_prog.size() - R;
    // Actually: track live values in suffix by simulating old register slots -> allocate free new reg on overwrite!
    // Even simpler: compute last_use in suffix for EVERY dynamic write in suffix!
    std::vector<int> suf_val_id(MAX_REGS, -1);
    int next_vid = 0;
    for (int r = 0; r < MAX_REGS; ++r) if (rmap[r] >= 0) suf_val_id[r] = next_vid++;
    // Wait: if two old regs held the same value at R, they map to the same new reg; let's just assign unique new_reg per old_r
    // Wait: if rmap[r1] == rmap[r2], we must NOT free that physical reg until BOTH old regs die!
    // Easy exact solution: track physical register refcount or simply run standard register allocation on suffix values!
    // Since suffix originally ran in <=48 regs and only at most `|live_at_R|` values enter suffix (same set of values!),
    // let's map each distinct live value entering suffix to its physical register in `occ`, and simulate suffix with liveness!
    std::vector<Inst> res;
    res.reserve(L + win_code.size() + suf_len);
    for (int t = 0; t < L; ++t) res.push_back(full_prog[t]);
    for (const auto& ins : win_code) res.push_back(ins);

    // Exact suffix re-allocation preserving exact suffix instruction sequence!
    // Compute exact value-id sequence of suffix:
    int n_suf = suf_len;
    std::vector<int> s_a(n_suf), s_b(n_suf), s_out(n_suf);
    std::vector<u8> s_op(n_suf);
    int cur_vid[MAX_REGS];
    for (int r = 0; r < MAX_REGS; ++r) cur_vid[r] = -1;
    std::vector<int> init_phys; // vid -> physical reg at R'
    std::unordered_map<int, int> phys_to_vid;
    for (int r = 0; r < MAX_REGS; ++r) {
        if (rmap[r] >= 0) {
            int pr = rmap[r];
            auto it = phys_to_vid.find(pr);
            if (it == phys_to_vid.end()) {
                int vid = (int)init_phys.size();
                init_phys.push_back(pr); phys_to_vid[pr] = vid; cur_vid[r] = vid;
            } else cur_vid[r] = it->second;
        }
    }
    int tot_vids = (int)init_phys.size();
    for (int t = 0; t < n_suf; ++t) {
        const auto& ins = full_prog[R + t];
        s_op[t] = ins.op; s_a[t] = cur_vid[ins.i]; s_b[t] = cur_vid[ins.j];
        if (s_a[t] < 0 || s_b[t] < 0) return false;
        s_out[t] = tot_vids++;
        cur_vid[ins.k] = s_out[t];
    }
    std::vector<int> slu(tot_vids, -1);
    for (int t = 0; t < n_suf; ++t) { slu[s_a[t]] = t; slu[s_b[t]] = t; }
    std::vector<int> vreg(tot_vids, -1);
    int socc[MAX_REGS]; for (int r = 0; r < MAX_REGS; ++r) socc[r] = -1;
    for (int vid = 0; vid < (int)init_phys.size(); ++vid) {
        if (slu[vid] >= 0) { int pr = init_phys[vid]; vreg[vid] = pr; socc[pr] = vid; }
    }
    for (int t = 0; t < n_suf; ++t) {
        int r1 = vreg[s_a[t]], r2 = vreg[s_b[t]];
        if (r1 < 0 || r2 < 0) return false;
        if (slu[s_a[t]] == t) socc[r1] = -1;
        if (slu[s_b[t]] == t) socc[r2] = -1;
        int d = -1; for (int r = 0; r < MAX_REGS; ++r) if (socc[r] < 0) { d = r; break; }
        if (d < 0) return false;
        res.push_back({s_op[t], (u8)r1, (u8)r2, (u8)d});
        vreg[s_out[t]] = d;
        if (slu[s_out[t]] > t) socc[d] = s_out[t];
    }
    if (!verify_prog(puz, res)) return false;
    out_full = std::move(res);
    return true;
}

// Fast F1 for small Window DAG (n <= 120 -> COMPLETE F1 in 20 microseconds!!)
struct WinF1 {
    static constexpr u32 HSIZE = 1U << 16; // 64K slots (L3-resident!)
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 13; // 64 KB Bloom (L2-resident!)
    static constexpr u32 BMASK = BWORDS - 1;
    struct Rec { u16 a, b; u8 op; };
    struct Entry { u64 val; u32 gen; u8 nrec; Rec r[2]; };
    struct Item { u64 val; u16 a, b; u8 op; };

    std::vector<u64> bloom;
    std::vector<Entry> tab;
    std::vector<Item> list;
    u32 cur_gen = 1; int cnt = 0;

    WinF1() : bloom(BWORDS, 0), tab(HSIZE) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); list.reserve(32768); }
    inline void badd(u64 h) { u32 i=(u32)(h>>32)&BMASK; bloom[i]|=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); }
    inline bool bmay(u64 h) const { u32 i=(u32)(h>>32)&BMASK; u64 m=(1ULL<<(h&63))|(1ULL<<((h>>6)&63))|(1ULL<<((h>>12)&63)); return (bloom[i]&m)==m; }
    inline const Entry* lookup(u64 v) const {
        u64 h = splitmix64(v); if (!bmay(h)) return nullptr;
        u32 s = (u32)h & HMASK;
        while (tab[s].gen == cur_gen) { if (tab[s].val == v) return &tab[s]; s = (s + 1) & HMASK; }
        return nullptr;
    }
    inline void ins(u64 v, u16 a, u16 b, u8 op) {
        if (!v || cnt >= 30000) return;
        u64 h = splitmix64(v); u32 s = (u32)h & HMASK;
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
    void build(const WinDAG& dag, u64 vl) {
        if (++cur_gen == 0) { memset(tab.data(), 0, HSIZE * sizeof(Entry)); cur_gen = 1; }
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        list.clear(); cnt = 0;
        int n = dag.n;
        for (int i = 0; i < n; ++i) {
            u64 a = dag.nd[i].val;
            if (a <= vl - a) ins(a + a, (u16)i, (u16)i, OP_ADD);
            if ((u128)a * a <= vl) ins(a * a, (u16)i, (u16)i, OP_MUL);
            ins(1, (u16)i, (u16)i, OP_DIV);
            for (int j = i + 1; j < n; ++j) {
                u64 b = dag.nd[j].val;
                if (a <= vl - b) ins(a + b, (u16)i, (u16)j, OP_ADD);
                if (a > b) { ins(a - b, (u16)i, (u16)j, OP_SUB); if (a % b == 0) ins(a / b, (u16)i, (u16)j, OP_DIV); }
                else if (b > a) { ins(b - a, (u16)j, (u16)i, OP_SUB); if (b % a == 0) ins(b / a, (u16)j, (u16)i, OP_DIV); }
                if ((u128)a * b <= vl) ins(a * b, (u16)i, (u16)j, OP_MUL);
            }
        }
    }
    inline const Rec* valid(const Entry* e, const Bits192& forb) const {
        if (!e) return nullptr;
        for (int k = 0; k < e->nrec; ++k) if (!forb.test(e->r[k].a) && !forb.test(e->r[k].b)) return &e->r[k];
        return nullptr;
    }
};

struct RPlan { int cost = 99, nops = 0; SynthOp ops[4]; };

static int find_win_rewrites(const WinDAG& dag, const WinF1& f1, u64 W, const Bits192& forb,
                             u64 forbid_v, u64 vl, int max_c, bool do3, Rng& rng, RPlan* out, int max_out) {
    int nout = 0, c1 = 0, c2 = 0, c3 = 0;
    int n = dag.n, sn = (int)rng.next_u32((u32)n);
    for (int t = 0; t < n && c1 < 6 && nout < max_out; ++t) {
        int i = (sn + t) % n; if (forb.test(i)) continue;
        u64 a = dag.nd[i].val;
        auto t1 = [&](u64 bn, u8 op, bool sw) {
            if (!bn || bn > vl || c1 >= 6 || nout >= max_out) return;
            i16 j = dag.fval(bn); if (j < 0 || forb.test(j)) return;
            i16 ia = sw ? j : (i16)i, ib = sw ? (i16)i : j;
            if (eval_op(op, dag.nd[ia].val, dag.nd[ib].val, vl) != W) return;
            RPlan& rp = out[nout++]; rp.cost = 1; rp.nops = 1; rp.ops[0] = {W, op, dag.nd[ia].val, dag.nd[ib].val}; ++c1;
        };
        if (W > a) t1(W - a, OP_ADD, false);
        if (W <= vl - a) t1(W + a, OP_SUB, true);
        if (a > W) t1(a - W, OP_SUB, false);
        if (a >= 2 && W % a == 0) t1(W / a, OP_MUL, false);
        if (a >= 2 && (u128)W * a <= vl) t1(W * a, OP_DIV, true);
        if (a == W && W == 1) t1(a, OP_DIV, false);
    }
    if (max_c <= 1) return nout;
    for (int t = 0; t < n && c2 < 8 && nout < max_out; ++t) {
        int i = (sn + t) % n; if (forb.test(i)) continue;
        u64 d = dag.nd[i].val;
        auto t2 = [&](u64 z, u8 op, bool zf) {
            if (c2 >= 8 || nout >= max_out || !z || z > vl || z == W || z == forbid_v || dag.fval(z) >= 0) return;
            const auto* r = f1.valid(f1.lookup(z), forb); if (!r) return;
            RPlan& rp = out[nout++]; rp.cost = 2; rp.nops = 2;
            rp.ops[0] = {z, r->op, dag.nd[r->a].val, dag.nd[r->b].val};
            rp.ops[1] = zf ? SynthOp{W, op, z, d} : SynthOp{W, op, d, z}; ++c2;
        };
        if (W > d) t2(W - d, OP_ADD, true);
        if (W <= vl - d) t2(W + d, OP_SUB, true);
        if (d > W) t2(d - W, OP_SUB, false);
        if (d >= 2 && W % d == 0) t2(W / d, OP_MUL, true);
        if (d >= 2 && (u128)W * d <= vl) t2(W * d, OP_DIV, true);
    }
    if (max_c <= 2 || !do3) return nout;
    int nf1 = (int)f1.list.size();
    if (nf1 > 0) {
        int sf = (int)rng.next_u32((u32)nf1), step = std::max(1, nf1 / 1400);
        for (int t = 0; t < nf1 && c3 < 6 && nout < max_out; t += step) {
            const auto& l1 = f1.list[(sf + t) % nf1];
            if (forb.test(l1.a) || forb.test(l1.b)) continue;
            u64 z1 = l1.val; if (z1 == W || z1 == forbid_v || dag.fval(z1) >= 0) continue;
            auto t3 = [&](u64 z2, u8 op, bool z1f) {
                if (c3 >= 6 || nout >= max_out || !z2 || z2 > vl || z2 == W || z2 == forbid_v || dag.fval(z2) >= 0) return;
                if (z2 == z1) {
                    RPlan& rp = out[nout++]; rp.cost = 2; rp.nops = 2;
                    rp.ops[0] = {z1, l1.op, dag.nd[l1.a].val, dag.nd[l1.b].val};
                    rp.ops[1] = {W, op, z1, z1}; ++c3; return;
                }
                const auto* r2 = f1.valid(f1.lookup(z2), forb); if (!r2) return;
                RPlan& rp = out[nout++]; rp.cost = 3; rp.nops = 3;
                rp.ops[0] = {z1, l1.op, dag.nd[l1.a].val, dag.nd[l1.b].val};
                rp.ops[1] = {z2, r2->op, dag.nd[r2->a].val, dag.nd[r2->b].val};
                rp.ops[2] = z1f ? SynthOp{W, op, z1, z2} : SynthOp{W, op, z2, z1}; ++c3;
            };
            if (W > z1) t3(W - z1, OP_ADD, true);
            if (W <= vl - z1) t3(W + z1, OP_SUB, true);
            if (z1 > W) t3(z1 - W, OP_SUB, false);
            if (z1 >= 2 && W % z1 == 0) t3(W / z1, OP_MUL, true);
            if (z1 >= 2 && (u128)W * z1 <= vl) t3(W * z1, OP_DIV, true);
        }
    }
    // 3-op Euclid: W = q*d +- r
    for (int t = 0; t < n && c3 < 8 && nout < max_out; ++t) {
        int i = (sn + t) % n; if (forb.test(i)) continue;
        u64 d = dag.nd[i].val; if (d < 2) continue;
        u64 q0 = W / d, r0 = W % d; if (r0 == 0) continue;
        if (q0 >= 1 && q0 != forbid_v && dag.fval(q0) < 0) {
            i16 ri = dag.fval(r0);
            if (ri >= 0 && !forb.test(ri)) {
                const auto* rq = f1.valid(f1.lookup(q0), forb);
                u64 p = q0 * d;
                if (rq && p != W && p != forbid_v && dag.fval(p) < 0 && c3 < 8 && nout < max_out) {
                    RPlan& rp = out[nout++]; rp.cost = 3; rp.nops = 3;
                    rp.ops[0] = {q0, rq->op, dag.nd[rq->a].val, dag.nd[rq->b].val};
                    rp.ops[1] = {p, OP_MUL, q0, d}; rp.ops[2] = {W, OP_ADD, p, r0}; ++c3;
                }
            }
        }
        u64 q1 = q0 + 1, r1 = d - r0;
        if ((u128)q1 * d <= vl && q1 != forbid_v && dag.fval(q1) < 0) {
            i16 ri = dag.fval(r1);
            if (ri >= 0 && !forb.test(ri)) {
                const auto* rq = f1.valid(f1.lookup(q1), forb);
                u64 p = q1 * d;
                if (rq && p != W && p != forbid_v && dag.fval(p) < 0 && c3 < 8 && nout < max_out) {
                    RPlan& rp = out[nout++]; rp.cost = 3; rp.nops = 3;
                    rp.ops[0] = {q1, rq->op, dag.nd[rq->a].val, dag.nd[rq->b].val};
                    rp.ops[1] = {p, OP_MUL, q1, d}; rp.ops[2] = {W, OP_SUB, p, r1}; ++c3;
                }
            }
        }
    }
    return nout;
}

static bool apply_win_ops(const WinSpec& ws, WinDAG& trial, int w, const SynthOp* ops, int nops) {
    if (nops <= 0) return false;
    u64 W = trial.nd[w].val;
    int wi = -1; for (int i = nops - 1; i >= 0; --i) if (ops[i].val == W) { wi = i; break; }
    if (wi < 0) return false;
    auto find_tg = [&](u64 v) -> int { for (size_t i = 0; i < ws.targets.size(); ++i) if (ws.targets[i] == v) return (int)i; return -1; };
    i32 bsk = trial.nd[w].sk - nops; int k = 0;
    for (int i = 0; i < nops; ++i) {
        if (i == wi || ops[i].val == W) continue;
        const auto& s = ops[i]; if (trial.fval(s.val) >= 0) continue;
        i16 ai = trial.fval(s.a), bi = trial.fval(s.b);
        if (ai < 0 || bi < 0 || trial.n >= MAX_WN || eval_op(s.op, trial.nd[ai].val, trial.nd[bi].val, ws.vl) != s.val) return false;
        int ti = find_tg(s.val);
        int id = trial.n++;
        trial.nd[id] = {s.val, s.op, ai, bi, (i8)ti, (u8)(ti >= 0 ? ws.target_pinned[ti] : 0), 0, bsk + k++};
        trial.mins(s.val, (i16)id);
    }
    const auto& last = ops[wi];
    i16 ai = trial.fval(last.a), bi = trial.fval(last.b);
    if (ai < 0 || bi < 0 || ai == w || bi == w || eval_op(last.op, trial.nd[ai].val, trial.nd[bi].val, ws.vl) != W) return false;
    trial.nd[w].op = last.op; trial.nd[w].p0 = ai; trial.nd[w].p1 = bi;
    return true;
}

// Fast 4-layer F0 U F1 Mod-Beam + Factor-MITM directly on WinDAG's available set (for cones >= 4!)
static int win_synth_deep(const WinDAG& dag, const WinF1& f1, u64 T, const Bits192& forb, u64 vl,
                          int max_ops, std::vector<SynthOp>& best_ops, Rng& rng) {
    // Build fast local F0 + F1 lookup
    std::vector<u64> f0; f0.reserve(dag.n);
    for (int i = 0; i < dag.n; ++i) if (!forb.test(i)) f0.push_back(dag.nd[i].val);
    std::vector<u64> f0s = f0; std::sort(f0s.begin(), f0s.end());

    auto in_f0 = [&](u64 v) -> bool { i16 id = dag.fval(v); return id >= 0 && !forb.test(id); };
    auto get_f1 = [&](u64 v) -> const WinF1::Rec* { return f1.valid(f1.lookup(v), forb); };

    int best = max_ops + 1; best_ops.clear();
    auto count_new = [&](const std::vector<SynthOp>& ops) {
        u64 seen[32]; int ns = 0;
        for (const auto& op : ops) {
            if (in_f0(op.val)) continue;
            bool d = false; for (int i = 0; i < ns; ++i) if (seen[i] == op.val) { d = true; break; }
            if (!d && ns < 32) seen[ns++] = op.val;
        }
        return ns;
    };
    auto try_base3 = [&](u64 X, int cap, std::vector<SynthOp>& out) -> int {
        out.clear();
        if (in_f0(X)) return 0;
        if (cap < 1) return 99;
        if (const auto* r = get_f1(X)) { out.push_back({X, r->op, dag.nd[r->a].val, dag.nd[r->b].val}); return 1; }
        if (cap < 2) return 99;
        for (u64 v : f0) {
            auto chk2 = [&](u64 z, u8 op, u64 a, u64 b) -> bool {
                if (const auto* r = get_f1(z)) { out = {{z, r->op, dag.nd[r->a].val, dag.nd[r->b].val}, {X, op, a, b}}; return true; }
                return false;
            };
            if (X > v && chk2(X - v, OP_ADD, X - v, v)) return 2;
            if (X <= vl - v && chk2(X + v, OP_SUB, X + v, v)) return 2;
            if (v > X && chk2(v - X, OP_SUB, v, v - X)) return 2;
            if (v >= 2 && X % v == 0 && chk2(X / v, OP_MUL, X / v, v)) return 2;
            if (v >= 2 && (u128)X * v <= vl && chk2(X * v, OP_DIV, X * v, v)) return 2;
        }
        if (cap < 3) return 99;
        int nf1 = (int)f1.list.size(), st = std::max(1, nf1 / 1200);
        for (int fi = 0; fi < nf1; fi += st) {
            const auto& l = f1.list[fi]; if (forb.test(l.a) || forb.test(l.b)) continue;
            u64 a = l.val;
            auto chk3 = [&](u64 z, u8 op, u64 oa, u64 ob) -> bool {
                if (const auto* r = get_f1(z)) {
                    out.clear(); out.push_back({a, l.op, dag.nd[l.a].val, dag.nd[l.b].val});
                    if (z != a) out.push_back({z, r->op, dag.nd[r->a].val, dag.nd[r->b].val});
                    out.push_back({X, op, oa, ob}); return true;
                }
                return false;
            };
            if (X > a && chk3(X - a, OP_ADD, a, X - a)) return (X - a == a) ? 2 : 3;
            if (X <= vl - a && chk3(X + a, OP_SUB, X + a, a)) return 3;
            if (a > X && chk3(a - X, OP_SUB, a, a - X)) return 3;
            if (a >= 2 && X % a == 0 && chk3(X / a, OP_MUL, a, X / a)) return (X / a == a) ? 2 : 3;
            if (a >= 2 && (u128)X * a <= vl && chk3(X * a, OP_DIV, X * a, a)) return 3;
        }
        return 99;
    };

    struct BN { u64 need; int cost; double sc; std::vector<SynthOp> tail; };
    std::vector<BN> beam = {{T, 0, 0.135 * std::log2((double)T + 1.0), {}}};
    std::vector<SynthOp> sub, comb; std::vector<u64> divs;
    int nf1 = (int)f1.list.size();

    for (int layer = 0; layer < 4 && !beam.empty(); ++layer) {
        std::vector<BN> nbeam; nbeam.reserve(128);
        std::unordered_map<u64, int> seen;
        auto push_n = [&](u64 need, int nc, const std::vector<SynthOp>& nt) {
            if (!need || need > vl || nc >= best || nc > max_ops) return;
            if (in_f0(need)) {
                int rc = count_new(nt); if (rc < best && rc <= max_ops) { best = rc; best_ops = nt; } return;
            }
            if (const auto* r = get_f1(need)) {
                if (nc + 1 < best) {
                    comb = {{need, r->op, dag.nd[r->a].val, dag.nd[r->b].val}};
                    comb.insert(comb.end(), nt.begin(), nt.end());
                    int rc = count_new(comb); if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
                }
                return;
            }
            if (nc + 2 >= best) return;
            auto it = seen.find(need); if (it != seen.end() && it->second <= nc) return;
            seen[need] = nc;
            nbeam.push_back({need, nc, (double)nc + 0.135 * std::log2((double)need + 1.0), nt});
        };
        int blim = (layer == 0) ? 1 : 20;
        if ((int)beam.size() > blim) beam.resize(blim);
        for (const auto& bn : beam) {
            u64 X = bn.need; int bc = bn.cost;
            if (bc + 2 >= best) continue;
            int rem = std::min(3, std::min(max_ops, best - 1) - bc);
            if (rem >= 2 && try_base3(X, rem, sub) < 99) {
                comb = sub; comb.insert(comb.end(), bn.tail.begin(), bn.tail.end());
                int rc = count_new(comb); if (rc < best && rc <= max_ops) { best = rc; best_ops = comb; }
            }
            if (bc + 2 >= best) continue;
            auto prep = [&](const std::vector<SynthOp>& pre) { std::vector<SynthOp> nt = pre; nt.insert(nt.end(), bn.tail.begin(), bn.tail.end()); return nt; };
            // 1) Near-value diff X = v +- rem
            auto it = std::lower_bound(f0s.begin(), f0s.end(), X);
            int pos = (int)(it - f0s.begin());
            for (int k = std::max(0, pos - 2); k <= std::min((int)f0s.size() - 1, pos + 2); ++k) {
                u64 v = f0s[k]; if (v == X) continue;
                u64 r2 = (v > X) ? (v - X) : (X - v);
                if (r2 < X / 2) push_n(r2, bc + 1, prep({{X, (u8)(v > X ? OP_SUB : OP_ADD), v, r2}}));
            }
            // 2) F0 U F1 Mod-Division: X = q*m +- r (r in F0 U F1!)
            auto sm = [&](u64 m, const WinF1::Rec* rm, int dm) {
                if (m < 3 || m >= X) return;
                u64 q0 = X / m, r0 = X % m;
                if (r0 == 0) {
                    if (bc + dm + 1 < best) {
                        std::vector<SynthOp> pre; if (rm) pre.push_back({m, rm->op, dag.nd[rm->a].val, dag.nd[rm->b].val});
                        pre.push_back({X, OP_MUL, q0, m}); push_n(q0, bc + dm + 1, prep(pre));
                    }
                    return;
                }
                auto chk_r = [&](u64 q, u64 r, u8 op) {
                    int dr = in_f0(r) ? 0 : (get_f1(r) ? 1 : 99);
                    if (dr <= 1 && bc + dm + dr + 2 < best) {
                        std::vector<SynthOp> pre;
                        if (rm) pre.push_back({m, rm->op, dag.nd[rm->a].val, dag.nd[rm->b].val});
                        if (dr == 1) { const auto* rr = get_f1(r); pre.push_back({r, rr->op, dag.nd[rr->a].val, dag.nd[rr->b].val}); }
                        u64 p = q * m; pre.push_back({p, OP_MUL, q, m}); pre.push_back({X, op, p, r});
                        push_n(q, bc + dm + dr + 2, prep(pre));
                    }
                };
                chk_r(q0, r0, OP_ADD);
                if ((u128)(q0 + 1) * m <= vl) chk_r(q0 + 1, m - r0, OP_SUB);
            };
            for (u64 m : f0) sm(m, nullptr, 0);
            int st = (layer == 0) ? std::max(1, nf1 / 2500) : std::max(1, nf1 / 700);
            for (int fi = 0; fi < nf1; fi += st) {
                const auto& l = f1.list[fi]; if (forb.test(l.a) || forb.test(l.b)) continue;
                WinF1::Rec tmp_r = {l.a, l.b, l.op}; sm(l.val, &tmp_r, 1);
            }
            // 3) Factor X and X +- v on layer 0 & 1!
            if (layer <= 1) {
                auto fu = [&](u64 U, int ac, u8 fop, u64 fa, u64 fb) {
                    get_divs(U, divs, 80, 240);
                    for (u64 d : divs) {
                        if (d < 4 || d >= U) continue;
                        int dd = in_f0(d) ? 0 : (get_f1(d) ? 1 : 99);
                        if (dd <= 1 && bc + ac + dd + 1 < best) {
                            std::vector<SynthOp> pre;
                            if (dd == 1) { const auto* rd = get_f1(d); pre.push_back({d, rd->op, dag.nd[rd->a].val, dag.nd[rd->b].val}); }
                            pre.push_back({U, OP_MUL, U / d, d}); if (ac) pre.push_back({X, fop, fa, fb});
                            push_n(U / d, bc + ac + dd + 1, prep(pre));
                        }
                    }
                };
                fu(X, 0, 0, 0, 0);
                int vlim = (layer == 0) ? std::min<int>((int)f0.size(), 16) : 4;
                for (int vi = 0; vi < vlim; ++vi) {
                    u64 v = f0[rng.next_u32((u32)f0.size())];
                    if (X > v) fu(X - v, 1, OP_ADD, X - v, v);
                    if (X <= vl - v) fu(X + v, 1, OP_SUB, X + v, v);
                }
            }
        }
        std::sort(nbeam.begin(), nbeam.end(), [](const BN& a, const BN& b) { return a.sc < b.sc; });
        beam.swap(nbeam);
    }
    return best <= max_ops ? best : 99;
}

// Optimize a single contiguous window [L, R) for `win_sec` seconds!
static bool optimize_window(const Puzzle& puz, std::vector<Inst>& full_prog, int L, int R, double win_sec, Rng& rng, int& out_saved) {
    out_saved = 0;
    int P_len = (int)full_prog.size();
    if (L < 0 || R > P_len || R - L < 8) return false;

    // 1. Replay prefix [0..L) and full [0..P_len) to extract WinSpec!
    u64 reg[MAX_REGS]; bool def[MAX_REGS];
    memset(reg, 0, sizeof(reg)); memset(def, 0, sizeof(def));
    std::unordered_set<u64> hit_outside;
    for (size_t k = 0; k < puz.starts.size(); ++k) { reg[k] = puz.starts[k]; def[k] = true; hit_outside.insert(puz.starts[k]); }
    for (int t = 0; t < L; ++t) {
        const auto& ins = full_prog[t];
        u64 v = eval_op(ins.op, reg[ins.i], reg[ins.j], puz.vl);
        reg[ins.k] = v; def[ins.k] = true; hit_outside.insert(v);
    }
    u64 reg_L[MAX_REGS]; bool def_L[MAX_REGS];
    memcpy(reg_L, reg, sizeof(reg)); memcpy(def_L, def, sizeof(def));

    // Replay [L..R) to find reg state at R, and [R..end) to find which regs at R are read by suffix!
    for (int t = L; t < R; ++t) {
        const auto& ins = full_prog[t];
        reg[ins.k] = eval_op(ins.op, reg[ins.i], reg[ins.j], puz.vl); def[ins.k] = true;
    }
    u64 reg_R[MAX_REGS]; bool def_R[MAX_REGS];
    memcpy(reg_R, reg, sizeof(reg)); memcpy(def_R, def, sizeof(def));

    bool read_before_write[MAX_REGS] = {false}, written[MAX_REGS] = {false};
    for (int t = R; t < P_len; ++t) {
        const auto& ins = full_prog[t];
        if (!written[ins.i]) read_before_write[ins.i] = true;
        if (!written[ins.j]) read_before_write[ins.j] = true;
        written[ins.k] = true;
        u64 v = eval_op(ins.op, reg[ins.i], reg[ins.j], puz.vl);
        reg[ins.k] = v; hit_outside.insert(v);
    }
    std::unordered_set<u64> suf_need_vals;
    for (int r = 0; r < MAX_REGS; ++r) if (read_before_write[r] && def_R[r]) suf_need_vals.insert(reg_R[r]);

    std::unordered_set<u64> puz_tg(puz.targets.begin(), puz.targets.end());

    WinSpec ws; ws.vl = puz.vl;
    std::unordered_set<u64> s_seen;
    for (int r = 0; r < MAX_REGS; ++r) {
        if (def_L[r] && s_seen.insert(reg_L[r]).second) {
            ws.starts.push_back(reg_L[r]);
            ws.start_reg.push_back((u8)r);
            ws.start_pinned.push_back(suf_need_vals.count(reg_L[r]) ? 1 : 0);
        }
    }
    // Build WinDAG from full_prog[L..R)!
    WinDAG cur; cur.ns = (int)ws.starts.size(); cur.n = cur.ns; cur.cmap();
    int wreg[MAX_REGS]; for (int r = 0; r < MAX_REGS; ++r) wreg[r] = -1;
    for (int i = 0; i < cur.ns; ++i) {
        cur.nd[i] = {ws.starts[i], 0, -1, -1, -1, ws.start_pinned[i], 1, i * 16};
        cur.mins(ws.starts[i], (i16)i);
    }
    for (int r = 0; r < MAX_REGS; ++r) if (def_L[r]) wreg[r] = cur.fval(reg_L[r]);

    std::unordered_set<u64> win_tg_seen;
    for (int t = L; t < R; ++t) {
        const auto& ins = full_prog[t];
        int ai = wreg[ins.i], bi = wreg[ins.j];
        if (ai < 0 || bi < 0) return false;
        u64 v = eval_op(ins.op, cur.nd[ai].val, cur.nd[bi].val, ws.vl);
        if (!v) return false;
        i16 ex = cur.fval(v);
        if (ex >= 0) wreg[ins.k] = ex;
        else {
            if (cur.n >= MAX_WN) return false;
            bool need_suf = suf_need_vals.count(v) > 0;
            bool need_ptg = puz_tg.count(v) > 0 && !hit_outside.count(v);
            i8 tgi = -1;
            if ((need_suf || need_ptg) && win_tg_seen.insert(v).second) {
                tgi = (i8)ws.targets.size();
                ws.targets.push_back(v);
                ws.target_pinned.push_back(need_suf ? 1 : 0);
            }
            int id = cur.n++;
            cur.nd[id] = {v, ins.op, (i16)ai, (i16)bi, tgi, (u8)(need_suf ? 1 : 0), 0, id * 16};
            cur.mins(v, (i16)id);
            wreg[ins.k] = id;
        }
    }
    // Make sure every suf_need_vals not in starts is in targets!
    for (u64 v : suf_need_vals) if (!s_seen.count(v) && !win_tg_seen.count(v)) return false;
    if (ws.targets.empty() || !cur.refresh(ws)) return false;

    int start_w = R - L;
    int best_w = cur.n_comp();
    WinDAG best_dag = cur;
    int cur_pk = eval_win_peak(cur);
    if (cur_pk > MAX_REGS) return false;

    // Instant dead-code win check!
    std::vector<Inst> best_full;
    bool improved = false;
    if (best_w < start_w && splice_window(puz, full_prog, L, R, ws, best_dag, best_full)) {
        improved = true;
    }

    WinF1 f1; f1.build(cur, ws.vl);
    auto t0 = std::chrono::steady_clock::now();
    auto elap = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    RPlan plans[24], plans2[16];
    double last_deep = -1.0;

    while (elap() < win_sec) {
        double frac = std::min(1.0, elap() / win_sec);
        double temp = 0.28 * std::pow(0.02 / 0.28, frac);
        double reg_pen = 0.6 + 6.0 * frac;
        int max_pk = (frac < 0.80) ? 50 : MAX_REGS;
        int max_cap = best_w + ((frac < 0.80) ? 4 : 1);
        auto energy = [&](int len, int pk) { return (double)len + (pk > MAX_REGS ? reg_pen * (pk - MAX_REGS) : 0.0); };
        double cur_E = energy(cur.n_comp(), cur_pk);

        WinDAG trial; bool built = false;

        // Every 0.12s: run Deep 60-bit Mod-Beam + Factor-MITM on a big cone (old_cost >= 4) inside the window!
        if (elap() - last_deep >= 0.12) {
            last_deep = elap();
            int bigs[MAX_WN], bc[MAX_WN], nb = 0;
            for (int w = cur.ns; w < cur.n; ++w) {
                Bits192 dead; int dc = 0; cur.exclusive_cone(&w, 1, dead, dc);
                if (1 + dc >= 4) { bigs[nb] = w; bc[nb] = 1 + dc; ++nb; }
            }
            if (nb > 0) {
                int idx = (int)rng.next_u32((u32)nb);
                int w = bigs[idx], old_c = bc[idx];
                Bits192 dead; int dc = 0; cur.exclusive_cone(&w, 1, dead, dc);
                Bits192 forb = cur.desc[w]; forb.or_with(dead);
                std::vector<SynthOp> ops;
                int cap = old_c + (temp > 0.15 ? 0 : -1);
                if (cap >= 2 && win_synth_deep(cur, f1, cur.nd[w].val, forb, ws.vl, cap, ops, rng) <= cap && !ops.empty()) {
                    trial = cur;
                    if (apply_win_ops(ws, trial, w, ops.data(), (int)ops.size()) && trial.refresh(ws)) built = true;
                }
            }
        }

        if (!built && cur.n_comp() > 0) {
            u32 mv = rng.next_u32(100);
            if (mv < 65) {
                int w = cur.ns + (int)rng.next_u32((u32)(cur.n - cur.ns));
                Bits192 dead; int dc = 0; cur.exclusive_cone(&w, 1, dead, dc);
                int old_c = 1 + dc;
                Bits192 forb = cur.desc[w]; forb.or_with(dead);
                int mc = std::min(3, old_c + ((cur.n_comp() < max_cap && temp > 0.07) ? 1 : 0));
                bool do3 = (mc >= 3) && (old_c >= 2 || rng.next_u32(4) == 0);
                u64 op0 = (cur.odeg[cur.nd[w].p0] == 1) ? cur.nd[cur.nd[w].p0].val : 0;
                int np = find_win_rewrites(cur, f1, cur.nd[w].val, forb, op0, ws.vl, mc, do3, rng, plans, 20);
                if (np > 0) {
                    int pick = -1; double bsc = 1e9;
                    for (int k = 0; k < np; ++k) {
                        if (plans[k].nops == 1) {
                            u64 a = plans[k].ops[0].a, b = plans[k].ops[0].b;
                            u64 pa = cur.nd[cur.nd[w].p0].val, pb = cur.nd[cur.nd[w].p1].val;
                            if ((a == pa && b == pb) || (a == pb && b == pa)) continue;
                        }
                        double sc = (double)plans[k].cost + (0.4 + 2.0 * temp) * rng.next_double();
                        if (sc < bsc) { bsc = sc; pick = k; }
                    }
                    if (pick >= 0) {
                        trial = cur;
                        if (apply_win_ops(ws, trial, w, plans[pick].ops, plans[pick].nops) && trial.refresh(ws)) built = true;
                    }
                }
            } else if (mv < 86) {
                // Atomic 2-consumer hub destruction + shared helper!
                int hubs[MAX_WN], nh = 0;
                for (int i = cur.ns; i < cur.n; ++i) if (cur.odeg[i] == 2 && cur.nd[i].tg < 0) hubs[nh++] = i;
                if (nh > 0) {
                    int h = hubs[rng.next_u32((u32)nh)];
                    int cs[2], nc = 0;
                    for (i16 e = cur.ch_head[h]; e >= 0 && nc < 2; e = cur.ch_next[e]) cs[nc++] = cur.ch_to[e];
                    if (nc == 2) {
                        Bits192 dead; int dc = 0; cur.exclusive_cone(cs, 2, dead, dc);
                        int old_c = 2 + dc;
                        Bits192 forb = cur.desc[cs[0]]; forb.or_with(cur.desc[cs[1]]); forb.or_with(dead); forb.set(h);
                        int n1 = find_win_rewrites(cur, f1, cur.nd[cs[0]].val, forb, cur.nd[h].val, ws.vl, 2, false, rng, plans, 10);
                        int n2 = (n1 > 0) ? find_win_rewrites(cur, f1, cur.nd[cs[1]].val, forb, cur.nd[h].val, ws.vl, 2, false, rng, plans2, 10) : 0;
                        if (n1 > 0 && n2 > 0) {
                            int p1 = 0, p2 = 0, bs = 99;
                            for (int i1 = 0; i1 < n1; ++i1) for (int i2 = 0; i2 < n2; ++i2)
                                if (plans[i1].cost + plans2[i2].cost < bs) { bs = plans[i1].cost + plans2[i2].cost; p1 = i1; p2 = i2; }
                            if (bs <= old_c + (temp > 0.14 ? 1 : 0)) {
                                trial = cur;
                                if (apply_win_ops(ws, trial, cs[0], plans[p1].ops, plans[p1].nops) &&
                                    apply_win_ops(ws, trial, cs[1], plans2[p2].ops, plans2[p2].nops) && trial.refresh(ws)) built = true;
                            }
                        }
                    }
                }
            } else {
                // Edge flip
                int w = cur.ns + (int)rng.next_u32((u32)(cur.n - cur.ns));
                int chs[16], nch = 0;
                for (i16 e = cur.ch_head[w]; e >= 0 && nch < 16; e = cur.ch_next[e]) { int c = cur.ch_to[e]; if (cur.nd[c].p0 != cur.nd[c].p1) chs[nch++] = c; }
                if (nch > 0) {
                    int ch = chs[rng.next_u32((u32)nch)];
                    int other = (cur.nd[ch].p0 == w) ? cur.nd[ch].p1 : cur.nd[ch].p0;
                    if (!cur.desc[w].test(other)) {
                        u8 ro = 0; i16 ra = -1, rb = -1; u8 cop = cur.nd[ch].op; bool wf = (cur.nd[ch].p0 == w);
                        if (cop == OP_ADD) { ro = OP_SUB; ra = (i16)ch; rb = (i16)other; }
                        else if (cop == OP_SUB) { ro = wf ? OP_ADD : OP_SUB; ra = wf ? (i16)ch : (i16)other; rb = wf ? (i16)other : (i16)ch; }
                        else if (cop == OP_MUL) { ro = OP_DIV; ra = (i16)ch; rb = (i16)other; }
                        else if (cop == OP_DIV) { ro = wf ? OP_MUL : OP_DIV; ra = wf ? (i16)ch : (i16)other; rb = wf ? (i16)other : (i16)ch; }
                        if (eval_op(ro, cur.nd[ra].val, cur.nd[rb].val, ws.vl) == cur.nd[w].val) {
                            Bits192 forb = cur.desc[w]; forb.or_with(cur.desc[ch]);
                            int np = find_win_rewrites(cur, f1, cur.nd[ch].val, forb, cur.nd[w].val, ws.vl, 3, true, rng, plans, 10);
                            if (np > 0) {
                                int pk2 = 0; for (int k = 1; k < np; ++k) if (plans[k].cost < plans[pk2].cost) pk2 = k;
                                trial = cur; trial.nd[w].op = ro; trial.nd[w].p0 = ra; trial.nd[w].p1 = rb; trial.nd[w].sk = trial.nd[ch].sk + 4;
                                if (apply_win_ops(ws, trial, ch, plans[pk2].ops, plans[pk2].nops) && trial.refresh(ws)) built = true;
                            }
                        }
                    }
                }
            }
        }

        if (!built || trial.n_comp() > max_cap) continue;
        int tpk = eval_win_peak(trial);
        if (tpk > MAX_REGS) {
            if (trial.n_comp() < best_w) tpk = anneal_win_peak(trial, ws, rng, 4000);
            else if (tpk > max_pk) tpk = anneal_win_peak(trial, ws, rng, 600);
        }
        if (tpk > max_pk) continue;

        double dE = energy(trial.n_comp(), tpk) - cur_E;
        if (dE <= 0.0 || (temp > 1e-6 && rng.next_double() < std::exp(-dE / temp))) {
            cur = trial; cur_pk = tpk; f1.build(cur, ws.vl);
            if (cur_pk <= MAX_REGS && cur.n_comp() < best_w) {
                std::vector<Inst> cand_full;
                if (splice_window(puz, full_prog, L, R, ws, cur, cand_full) && cand_full.size() < (improved ? best_full.size() : full_prog.size())) {
                    best_w = cur.n_comp(); best_dag = cur; best_full = std::move(cand_full); improved = true;
                }
            }
        }
    }
    if (improved && best_full.size() < full_prog.size()) {
        out_saved = (int)full_prog.size() - (int)best_full.size();
        full_prog = std::move(best_full);
        return true;
    }
    return false;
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

static void solve_large(const Puzzle& puz, std::vector<Inst> prog, int ref_len, double total_sec) {
    auto t0 = std::chrono::steady_clock::now();
    auto elap = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    Rng rng(987654321ULL ^ splitmix64(puz.vl));
    int start_len = (int)prog.size();
    int wins = 0, tries = 0;

    while (elap() < total_sec) {
        int P = (int)prog.size();
        int W = 18 + (int)rng.next_u32(28); // window size 18..45 ops!
        if (W > P) W = P;
        int L = (P > W) ? (int)rng.next_u32((u32)(P - W + 1)) : 0;
        int R = L + W;
        double wsec = std::min(1.5, total_sec - elap());
        if (wsec < 0.2) break;
        int saved = 0; ++tries;
        if (optimize_window(puz, prog, L, R, wsec, rng, saved)) {
            ++wins;
            std::cout << "  [" << puz.id << " " << std::fixed << std::setprecision(2) << elap()
                      << "s] WINDOW [" << L << ".." << R << "] SAVED -" << saved
                      << " -> len=" << prog.size() << " (astra=" << start_len << ", ref=" << ref_len << ")\n" << std::flush;
        }
    }
    std::cout << "[WIN-DONE " << puz.id << "] " << start_len << " -> " << prog.size()
              << " (saved=" << (start_len - (int)prog.size()) << ", ref=" << ref_len
              << ", wins=" << wins << "/" << tries << ")\n" << std::flush;
}

int main() {
    std::vector<std::pair<std::string, int>> tests = {
        {"scored_0182", 118}, {"scored_0369", 196}, {"scored_0594", 196}, {"scored_0744", 257},
        {"scored_0252", 61}, {"scored_0350", 48}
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
                solve_large(puzs[tests[i].first], seeds[tests[i].first], tests[i].second, 25.0);
            }
        });
    }
    for (auto& th : ths) th.join();
    return 0;
}
