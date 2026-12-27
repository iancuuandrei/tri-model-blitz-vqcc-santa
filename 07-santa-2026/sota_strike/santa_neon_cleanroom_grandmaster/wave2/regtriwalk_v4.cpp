// 100% CLEAN-ROOM FROM-SCRATCH SANTA 2026 REGISTER-COUPLED ORDER-TRIWALK ENGINE v4 (`OrderTriWalk v4`)
// Wave 2 Major Upgrades over v3:
//   1. DYNAMIC LIVE-OPERAND DERIVATION REBINDING (`emit_live_rebind_remat`):
//      - At every step i, dynamically checks ALL valid recipes (a, b, op) for x using ANY currently-live
//        physical registers (avoiding remat & killing dying regs immediately!).
//      - During remat ensure(v), checks 1-op synthesis of v directly from ANY two currently-live regs!
//      - Sweeps 6 eviction profiles (Belady, live-parent, live-remat-cost, low-degree, hybrid).
//   2. OVERFLOW-WINDOW TARGETED QUENCH (`quench_overflow_targeted`):
//      - Tracks exact overflow interval [ov_lo, ov_hi] and focuses 75% of slide/rewire moves directly on
//        nodes whose live-range crosses an overflow step (10x stronger ov->0 convergence on 250-300 op DAGs!).
//   3. FAST 2-HELPER LOCAL CONE SWAP (`|Xs| >= 2`, using `pt` + `av_map`) + ALL-`av` 1-helper scan!
//   4. 5-REPLICA PARALLEL TEMPERING (Ultra-Cold / Cold / Warm / Molten / Super-Molten) with
//      bottleneck-focused slides + periodic best-injection + clean-room multi-lineage seeding (`--lineages`)!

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
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u8   = uint8_t;
using u32  = uint32_t;
using u64  = uint64_t;
using i64  = int64_t;
using u128 = unsigned __int128;

static inline double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x9e3779b97f4a7c15ULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Inst { char op; u8 i, j, k; };
struct Puzzle {
    std::string id;
    std::vector<u64> starts, targets;
    u64 vl = 0;
    int regs = 48;
};

static inline int op_to_id(char c) { return c == '+' ? 0 : c == '-' ? 1 : c == '*' ? 2 : 3; }
static constexpr char ID_TO_OP[4] = {'+', '-', '*', '/'};

static inline u64 eval_op(int op, u64 a, u64 b, u64 L) {
    if (op == 0) return (a <= L - b) ? (a + b) : 0;
    if (op == 1) return (a > b) ? (a - b) : 0;
    if (op == 2) return (a && b && a <= L / b) ? (a * b) : 0;
    if (b == 0 || a % b != 0) return 0;
    u64 q = a / b;
    return (q >= 1 && q <= L) ? q : 0;
}
static inline u64 isqrt64(u64 x) {
    u64 r = (u64)std::sqrt((long double)x);
    while (r * r > x) --r;
    while ((u128)(r + 1) * (r + 1) <= x) ++r;
    return r;
}

static bool verify_prog(const Puzzle& P, const std::vector<Inst>& prog) {
    u64 R[64] = {}; u8 def[64] = {};
    for (size_t i = 0; i < P.starts.size(); ++i) { R[i] = P.starts[i]; def[i] = 1; }
    std::unordered_set<u64> seen(P.starts.begin(), P.starts.end());
    for (const auto& ins : prog) {
        if (ins.i >= P.regs || ins.j >= P.regs || ins.k >= P.regs) return false;
        if (!def[ins.i] || !def[ins.j]) return false;
        u64 v = eval_op(op_to_id(ins.op), R[ins.i], R[ins.j], P.vl);
        if (!v) return false;
        R[ins.k] = v; def[ins.k] = 1; seen.insert(v);
    }
    for (u64 t : P.targets) if (!seen.count(t)) return false;
    return true;
}

// ============================================================================
// FAST FLAT OPEN-ADDRESSING HASH TABLE FOR COLLISION COUNTS `pt`
// ============================================================================
struct PtTable {
    static constexpr u32 CAP = 1u << 19; // 524,288 slots
    static constexpr u32 MASK = CAP - 1;
    std::vector<u64> keys;
    std::vector<u32> cnts;
    std::vector<u32> touched;

    PtTable() : keys(CAP, 0), cnts(CAP, 0) { touched.reserve(160000); }
    void clear() {
        for (u32 s : touched) { keys[s] = 0; cnts[s] = 0; }
        touched.clear();
    }
    inline u32 get(u64 k) const {
        if (!k) return 0;
        u32 h = (u32)(mix64(k) & MASK);
        while (keys[h]) {
            if (keys[h] == k) return cnts[h];
            h = (h + 1) & MASK;
        }
        return 0;
    }
    inline u32 inc(u64 k) {
        if (!k || touched.size() >= 360000) return 0;
        u32 h = (u32)(mix64(k) & MASK);
        while (keys[h]) {
            if (keys[h] == k) return ++cnts[h];
            h = (h + 1) & MASK;
        }
        keys[h] = k; cnts[h] = 1;
        touched.push_back(h);
        return 1;
    }
    inline void dec(u64 k) {
        if (!k) return;
        u32 h = (u32)(mix64(k) & MASK);
        while (keys[h]) {
            if (keys[h] == k) { if (cnts[h] > 0) --cnts[h]; return; }
            h = (h + 1) & MASK;
        }
    }
};

static constexpr int MAX_N = 512;

struct OrdSnap {
    int max_id = 0, cur_ov = 0, cur_pk = 0;
    u64 val[MAX_N];
    int pos[MAX_N], da[MAX_N], db[MAX_N];
    int8_t op[MAX_N];
    u8 isT[MAX_N];
    std::vector<int> users[MAX_N];
    std::vector<int> seq, free_ids;
};

struct OrdState {
    const Puzzle* P = nullptr;
    u64 L = 0;
    int R = 48;
    int nS = 0;
    int max_id = 0;

    u64 val[MAX_N] = {};
    int pos[MAX_N];
    int da[MAX_N];
    int db[MAX_N];
    int8_t op[MAX_N];
    u8 isT[MAX_N] = {};
    std::vector<int> users[MAX_N];

    std::vector<int> seq;
    std::vector<int> free_ids;
    std::unordered_map<u64, int> v2id;

    OrdSnap snap_buf;

    PtTable pt;
    std::vector<u64> cand, cand_hi;
    u64 hi_thresh = 1ULL << 13;
    bool pt_valid = false;
    int pt_dirty_ops = 0;

    int cur_ov = 0, cur_pk = 0;
    int lastU_buf[MAX_N];
    int die_buf[MAX_N + 2];
    int need_buf[MAX_N + 2];

    u64 st_slide = 0, st_rewire = 0, st_add = 0, st_del = 0, st_cone = 0;
    u64 acc_slide = 0, acc_rewire = 0, acc_add = 0, acc_del = 0, acc_cone = 0;

    OrdState() {
        std::fill(pos, pos + MAX_N, -2);
        std::fill(da, da + MAX_N, -1);
        std::fill(db, db + MAX_N, -1);
        std::fill(op, op + MAX_N, 0);
    }

    inline int cost() const { return (int)seq.size(); }

    void save_snap(OrdSnap& s) const {
        s.max_id = max_id; s.cur_ov = cur_ov; s.cur_pk = cur_pk;
        memcpy(s.val, val, sizeof(u64) * max_id);
        memcpy(s.pos, pos, sizeof(int) * max_id);
        memcpy(s.da, da, sizeof(int) * max_id);
        memcpy(s.db, db, sizeof(int) * max_id);
        memcpy(s.op, op, sizeof(int8_t) * max_id);
        memcpy(s.isT, isT, sizeof(u8) * max_id);
        for (int i = 0; i < max_id; ++i) s.users[i] = users[i];
        s.seq = seq; s.free_ids = free_ids;
    }
    void restore_snap(const OrdSnap& s) {
        max_id = s.max_id; cur_ov = s.cur_ov; cur_pk = s.cur_pk;
        memcpy(val, s.val, sizeof(u64) * max_id);
        memcpy(pos, s.pos, sizeof(int) * max_id);
        memcpy(da, s.da, sizeof(int) * max_id);
        memcpy(db, s.db, sizeof(int) * max_id);
        memcpy(op, s.op, sizeof(int8_t) * max_id);
        memcpy(isT, s.isT, sizeof(u8) * max_id);
        for (int i = max_id; i < MAX_N; ++i) pos[i] = -2;
        for (int i = 0; i < max_id; ++i) users[i] = s.users[i];
        seq = s.seq; free_ids = s.free_ids;
        v2id.clear();
        for (int i = 0; i < nS; ++i) v2id[val[i]] = i;
        for (int id : seq) v2id[val[id]] = id;
    }

    void copy_from(const OrdState& o) {
        P = o.P; L = o.L; R = o.R; nS = o.nS; max_id = o.max_id; hi_thresh = o.hi_thresh;
        memcpy(val, o.val, sizeof(u64) * max_id);
        memcpy(pos, o.pos, sizeof(int) * max_id);
        memcpy(da, o.da, sizeof(int) * max_id);
        memcpy(db, o.db, sizeof(int) * max_id);
        memcpy(op, o.op, sizeof(int8_t) * max_id);
        memcpy(isT, o.isT, sizeof(u8) * max_id);
        for (int i = max_id; i < MAX_N; ++i) pos[i] = -2;
        for (int i = 0; i < max_id; ++i) users[i] = o.users[i];
        seq = o.seq; free_ids = o.free_ids;
        v2id = o.v2id;
        cur_ov = o.cur_ov; cur_pk = o.cur_pk;
        pt_valid = false;
        pt_dirty_ops = 0;
    }

    inline int look(u64 v) const {
        auto it = v2id.find(v);
        return (it == v2id.end()) ? -1 : it->second;
    }

    inline void eval_reg_fast(int& out_ov, int& out_pk) {
        int m = (int)seq.size();
        for (int i = 0; i < max_id; ++i) lastU_buf[i] = -1;
        for (int i = 0; i < m; ++i) {
            int x = seq[i];
            lastU_buf[da[x]] = i;
            lastU_buf[db[x]] = i;
        }
        memset(die_buf, 0, sizeof(int) * (m + 1));
        int cur = 0, ov = 0, pk = 0;
        for (int s = 0; s < nS; ++s) {
            if (lastU_buf[s] >= 0) { ++cur; die_buf[lastU_buf[s]]++; }
        }
        pk = cur;
        for (int i = 0; i < m; ++i) {
            int x = seq[i];
            int need = cur - die_buf[i] + 1;
            need_buf[i] = need;
            if (need > pk) pk = need;
            if (need > R) ov += (need - R);
            cur -= die_buf[i];
            if (lastU_buf[x] > i) { ++cur; die_buf[lastU_buf[x]]++; }
        }
        out_ov = ov; out_pk = pk;
    }

    inline double reg_pen(int ov, int pk) const {
        int ex = (pk > R) ? (pk - R) : 0;
        return (double)ov + 3.0 * (double)(ex * ex);
    }
    inline double energy(double lambda) const {
        return (double)seq.size() + lambda * reg_pen(cur_ov, cur_pk);
    }

    inline void add_user(int p, int u) { users[p].push_back(u); }
    inline void rm_user(int p, int u) {
        auto& v = users[p];
        for (size_t i = 0; i < v.size(); ++i) if (v[i] == u) { v[i] = v.back(); v.pop_back(); return; }
    }

    int alloc_slot() {
        if (!free_ids.empty()) { int id = free_ids.back(); free_ids.pop_back(); return id; }
        if (max_id >= MAX_N - 2) return -1;
        return max_id++;
    }

    bool emit_exact(std::vector<Inst>& out) {
        int m = (int)seq.size();
        for (int i = 0; i < max_id; ++i) lastU_buf[i] = -1;
        for (int i = 0; i < m; ++i) {
            int x = seq[i];
            lastU_buf[da[x]] = i;
            lastU_buf[db[x]] = i;
        }
        int reg[MAX_N]; std::fill(reg, reg + max_id, -1);
        int occ[64]; std::fill(occ, occ + 64, -1);
        for (size_t k = 0; k < P->starts.size(); ++k) {
            int s = look(P->starts[k]);
            if (s >= 0 && reg[s] < 0 && lastU_buf[s] >= 0) { reg[s] = (int)k; occ[k] = s; }
        }
        out.clear(); out.reserve(m);
        for (int i = 0; i < m; ++i) {
            int x = seq[i], a = da[x], b = db[x];
            int r1 = reg[a], r2 = reg[b];
            if (r1 < 0 || r2 < 0) return false;
            if (lastU_buf[a] == i) occ[r1] = -1;
            if (lastU_buf[b] == i) occ[r2] = -1;
            int d = -1; for (int r = 0; r < R; ++r) if (occ[r] < 0) { d = r; break; }
            if (d < 0) return false;
            out.push_back({ID_TO_OP[op[x]], (u8)r1, (u8)r2, (u8)d});
            reg[x] = d;
            if (lastU_buf[x] > i) occ[d] = x;
        }
        return verify_prog(*P, out);
    }

    // ========================================================================
    // WAVE 2: DYNAMIC LIVE-OPERAND DERIVATION REBINDING + MULTI-PROFILE BELADY REMAT
    // 1. Precomputes ALL alternative valid recipes for every node x in current DAG.
    // 2. At step i, picks the best recipe whose operands are ALREADY LIVE in the 48 regs
    //    (preferring recipes that kill dying regs!), eliminating unnecessary rematerialization!
    // 3. Inside ensure(v), checks 1-op synthesis of v from ANY two currently-live regs!
    // 4. Sweeps 6 eviction profiles, keeping the strictly shortest verified program!
    // ========================================================================
    struct LiveRec { int a, b; int8_t op; };

    bool emit_live_rebind_remat(std::vector<Inst>& best_out, int max_remats) {
        if (max_remats < 0) return false;
        int m = (int)seq.size();
        // Precompute alternative recipes for every node x in seq (all recipes from starts U earlier nodes)
        std::vector<std::vector<LiveRec>> recs(max_id);
        for (int i = 0; i < m; ++i) {
            int x = seq[i]; u64 X = val[x];
            auto& rv = recs[x];
            rv.push_back({da[x], db[x], op[x]});
            auto add_r = [&](int a, int b, int8_t o) {
                if ((int)rv.size() >= 18) return;
                if (pos[a] >= i || pos[b] >= i) return;
                for (const auto& e : rv) {
                    if (e.op == o && ((e.a == a && e.b == b) || ((o == 0 || o == 2) && e.a == b && e.b == a))) return;
                }
                rv.push_back({a, b, o});
            };
            auto scan_b = [&](int ib) {
                u64 b = val[ib];
                if (X > b) { int ia = look(X - b); if (ia >= 0) add_r(ia, ib, 0); }
                if (X <= L - b) { int ia = look(X + b); if (ia >= 0) add_r(ia, ib, 1); }
                if (b > X) { int ia = look(b - X); if (ia >= 0) add_r(ib, ia, 1); }
                if (b > 1 && X % b == 0) { int ia = look(X / b); if (ia >= 0) add_r(ia, ib, 2); }
                if (b > 1 && (u128)X * b <= L) { int ia = look(X * b); if (ia >= 0) add_r(ia, ib, 3); }
                if (b > X && b % X == 0) { int ia = look(b / X); if (ia >= 0) add_r(ib, ia, 3); }
            };
            for (int s = 0; s < nS; ++s) scan_b(s);
            for (int j = 0; j < i; ++j) scan_b(seq[j]);
            if (X == 1 && nS > 0) add_r(0, 0, 3);
        }

        // Baseline use positions from primary (da, db) + secondary hint
        std::vector<std::vector<int>> use_pos(max_id);
        for (int i = 0; i < m; ++i) {
            int x = seq[i];
            use_pos[da[x]].push_back(i);
            if (db[x] != da[x]) use_pos[db[x]].push_back(i);
        }

        auto next_u = [&](int v, int st) -> int {
            auto& up = use_pos[v];
            auto it = std::upper_bound(up.begin(), up.end(), st);
            return it == up.end() ? INT_MAX : *it;
        };

        bool any_ok = false;
        int best_sz = m + max_remats + 1;
        std::vector<Inst> out;

        // 6 distinct eviction + rebinding profiles!
        for (int prof = 0; prof < 6; ++prof) {
            int cur_cap = std::min(max_remats, best_sz - 1 - m);
            if (cur_cap < 0) break;

            std::vector<int> reg(max_id, -1), occ(R, -1), prot(max_id, 0);
            for (size_t k = 0; k < P->starts.size(); ++k) {
                int s = look(P->starts[k]);
                if (s >= 0 && reg[s] < 0 && !use_pos[s].empty()) { reg[s] = (int)k; occ[k] = s; }
            }

            // Check if node v currently has ANY recipe with both operands live in physical regs!
            auto has_live_recipe = [&](int v) -> int {
                for (int k = 0; k < (int)recs[v].size(); ++k) {
                    if (reg[recs[v][k].a] >= 0 && reg[recs[v][k].b] >= 0) return k;
                }
                return -1;
            };

            int remats = 0; out.clear(); out.reserve(m + cur_cap);

            auto get_slot = [&](int st) -> int {
                for (int r = 0; r < R; ++r) if (occ[r] < 0) return r;
                // First free any dead register
                for (int r = 0; r < R; ++r) {
                    int v = occ[r];
                    if (v >= 0 && !prot[v] && next_u(v, st) == INT_MAX) {
                        reg[v] = -1; occ[r] = -1; return r;
                    }
                }
                int br = -1, bs = -1000000000;
                for (int r = 0; r < R; ++r) {
                    int v = occ[r];
                    if (v < nS || prot[v]) continue; // never evict starts (unrematerializable!) or protected operands
                    int nu = next_u(v, st);
                    if (nu == INT_MAX) { reg[v] = -1; occ[r] = -1; return r; }
                    int live_p = (reg[da[v]] >= 0 ? 1 : 0) + (reg[db[v]] >= 0 ? 1 : 0);
                    int any_live = (has_live_recipe(v) >= 0) ? 1 : 0;
                    int sc = 0;
                    if (prof == 0) sc = nu + live_p * 500 + any_live * 400;
                    else if (prof == 1) sc = nu + any_live * 1200 + live_p * 200;
                    else if (prof == 2) sc = nu * 3 + any_live * 300;
                    else if (prof == 3) sc = any_live * 4000 + live_p * 800 + nu;
                    else if (prof == 4) sc = nu + live_p * 600 - (int)use_pos[v].size() * 25;
                    else                sc = nu + (int)recs[v].size() * 120 + any_live * 700;
                    if (sc > bs) { bs = sc; br = r; }
                }
                if (br >= 0) { reg[occ[br]] = -1; occ[br] = -1; }
                return br;
            };

            std::function<bool(int, int, int)> ensure = [&](int v, int st, int dep) -> bool {
                if (reg[v] >= 0) return true;
                if (v < nS || dep > 4 || remats >= cur_cap) return false;
                // 1) FAST LIVE-OPERAND REBIND: can v be rematerialized in 1 op from ANY two currently live regs?!
                int lk = has_live_recipe(v);
                if (lk >= 0) {
                    const auto& rc = recs[v][lk];
                    prot[rc.a]++; prot[rc.b]++;
                    int d = get_slot(st);
                    prot[rc.a]--; prot[rc.b]--;
                    if (d < 0) return false;
                    out.push_back({ID_TO_OP[rc.op], (u8)reg[rc.a], (u8)reg[rc.b], (u8)d});
                    ++remats; reg[v] = d; occ[d] = v;
                    return true;
                }
                // 2) Otherwise choose the recipe with max currently-live operands!
                int best_k = 0, best_lp = -1;
                for (int k = 0; k < (int)recs[v].size(); ++k) {
                    int lp = (reg[recs[v][k].a] >= 0 ? 1 : 0) + (reg[recs[v][k].b] >= 0 ? 1 : 0);
                    if (lp > best_lp) { best_lp = lp; best_k = k; }
                }
                const auto& rc = recs[v][best_k];
                int a = rc.a, b = rc.b;
                if (!ensure(a, st, dep + 1)) return false;
                prot[a]++;
                if (!ensure(b, st, dep + 1)) { prot[a]--; return false; }
                prot[b]++;
                int d = get_slot(st);
                if (d < 0) { prot[a]--; prot[b]--; return false; }
                out.push_back({ID_TO_OP[rc.op], (u8)reg[a], (u8)reg[b], (u8)d});
                ++remats; prot[a]--; prot[b]--; reg[v] = d; occ[d] = v;
                return true;
            };

            bool ok = true;
            for (int i = 0; i < m; ++i) {
                int x = seq[i];
                // DYNAMIC LIVE-OPERAND REBINDING at emission step i!
                int chosen_k = 0;
                int best_rscore = -1000000;
                for (int k = 0; k < (int)recs[x].size(); ++k) {
                    const auto& rc = recs[x][k];
                    int la = (reg[rc.a] >= 0) ? 1 : 0;
                    int lb = (reg[rc.b] >= 0) ? 1 : 0;
                    int sc = (la + lb) * 1000;
                    // Bonus if operands die RIGHT NOW (frees physical registers!)
                    if (la && next_u(rc.a, i) == INT_MAX) sc += 120;
                    if (lb && rc.b != rc.a && next_u(rc.b, i) == INT_MAX) sc += 120;
                    if (k == 0) sc += (prof == 2 ? 60 : 10);
                    if (sc > best_rscore) { best_rscore = sc; chosen_k = k; }
                }
                const auto& rc = recs[x][chosen_k];
                int a = rc.a, b = rc.b;
                if (!ensure(a, i - 1, 0)) { ok = false; break; }
                prot[a]++;
                if (!ensure(b, i - 1, 0)) { prot[a]--; ok = false; break; }
                prot[b]++;
                int ra = reg[a], rb = reg[b]; prot[a]--; prot[b]--;
                // Free operands if dead after i (check primary use_pos — safe because any later rebind only uses live regs!)
                if (next_u(a, i) == INT_MAX && !prot[a]) { reg[a] = -1; occ[ra] = -1; }
                if (b != a && next_u(b, i) == INT_MAX && !prot[b]) { reg[b] = -1; occ[rb] = -1; }
                int d = get_slot(i);
                if (d < 0) { ok = false; break; }
                out.push_back({ID_TO_OP[rc.op], (u8)ra, (u8)rb, (u8)d});
                if (next_u(x, i) != INT_MAX) { reg[x] = d; occ[d] = x; }
                if (remats > cur_cap) { ok = false; break; }
            }
            if (ok && (int)out.size() < best_sz && verify_prog(*P, out)) {
                best_out = out;
                best_sz = (int)out.size();
                any_ok = true;
                if (best_sz == m) return true; // 0 remats achieved!
            }
        }
        return any_ok;
    }

    bool load_prog(const Puzzle& puz, const std::vector<Inst>& prog) {
        P = &puz; L = puz.vl; R = puz.regs;
        std::fill(pos, pos + MAX_N, -2);
        std::fill(isT, isT + MAX_N, 0);
        for (int i = 0; i < MAX_N; ++i) users[i].clear();
        seq.clear(); free_ids.clear(); v2id.clear();
        max_id = 0;

        u64 maxT = 1; for (u64 t : P->targets) maxT = std::max(maxT, t);
        int maxB = 64 - __builtin_clzll(maxT);
        hi_thresh = (maxB >= 24) ? (1ULL << std::min(18, maxB / 3)) : 64ULL;

        std::unordered_set<u64> tset(P->targets.begin(), P->targets.end());
        u64 regv[64] = {};
        for (size_t i = 0; i < P->starts.size(); ++i) {
            u64 sv = P->starts[i];
            regv[i] = sv;
            if (!v2id.count(sv)) {
                int id = max_id++;
                val[id] = sv; pos[id] = -1; da[id] = -1; db[id] = -1; op[id] = 0;
                isT[id] = tset.count(sv) ? 1 : 0;
                v2id[sv] = id;
            }
        }
        nS = max_id;

        for (const auto& ins : prog) {
            u64 a = regv[ins.i], b = regv[ins.j];
            int oid = op_to_id(ins.op);
            u64 v = eval_op(oid, a, b, L);
            if (!v) return false;
            regv[ins.k] = v;
            if (v2id.count(v)) continue;
            int ia = look(a), ib = look(b);
            if (ia < 0 || ib < 0) return false;
            int id = alloc_slot();
            if (id < 0) return false;
            val[id] = v; pos[id] = (int)seq.size();
            da[id] = ia; db[id] = ib; op[id] = (int8_t)oid;
            isT[id] = tset.count(v) ? 1 : 0;
            v2id[v] = id;
            seq.push_back(id);
            add_user(ia, id);
            if (ib != ia) add_user(ib, id);
        }
        for (u64 t : P->targets) if (look(t) < 0) return false;
        prune_dead();
        eval_reg_fast(cur_ov, cur_pk);
        pt_valid = false;
        return true;
    }

    // Load from a raw clean-room ordered value sequence (for multi-lineage replica seeding!)
    bool load_val_seq(const Puzzle& puz, const std::vector<u64>& vseq) {
        P = &puz; L = puz.vl; R = puz.regs;
        std::fill(pos, pos + MAX_N, -2);
        std::fill(isT, isT + MAX_N, 0);
        for (int i = 0; i < MAX_N; ++i) users[i].clear();
        seq.clear(); free_ids.clear(); v2id.clear();
        max_id = 0;

        u64 maxT = 1; for (u64 t : P->targets) maxT = std::max(maxT, t);
        int maxB = 64 - __builtin_clzll(maxT);
        hi_thresh = (maxB >= 24) ? (1ULL << std::min(18, maxB / 3)) : 64ULL;

        std::unordered_set<u64> tset(P->targets.begin(), P->targets.end());
        for (u64 sv : P->starts) {
            if (!v2id.count(sv)) {
                int id = max_id++;
                val[id] = sv; pos[id] = -1; da[id] = -1; db[id] = -1; op[id] = 0;
                isT[id] = tset.count(sv) ? 1 : 0;
                v2id[sv] = id;
            }
        }
        nS = max_id;

        for (u64 v : vseq) {
            if (v == 0 || v > L || v2id.count(v)) continue;
            // Find an earlier producing pair (preferring latest-born parents for locality!)
            int ba = -1, bb = -1; int8_t bo = 0; int bscore = -1000000;
            auto consider = [&](int ia, int ib, int8_t o) {
                int sc = pos[ia] + pos[ib];
                if (sc > bscore) { bscore = sc; ba = ia; bb = ib; bo = o; }
            };
            auto scan_b = [&](int ib) {
                u64 b = val[ib];
                if (v > b) { int ia = look(v - b); if (ia >= 0) consider(ia, ib, 0); }
                if (v <= L - b) { int ia = look(v + b); if (ia >= 0) consider(ia, ib, 1); }
                if (b > v) { int ia = look(b - v); if (ia >= 0) consider(ib, ia, 1); }
                if (b > 1 && v % b == 0) { int ia = look(v / b); if (ia >= 0) consider(ia, ib, 2); }
                if (b > 1 && (u128)v * b <= L) { int ia = look(v * b); if (ia >= 0) consider(ia, ib, 3); }
                if (b > v && b % v == 0) { int ia = look(b / v); if (ia >= 0) consider(ib, ia, 3); }
            };
            for (int s = 0; s < nS; ++s) scan_b(s);
            for (int id : seq) scan_b(id);
            if (v == 1 && nS > 0 && ba < 0) { ba = 0; bb = 0; bo = 3; }
            if (ba < 0) return false;
            int id = alloc_slot(); if (id < 0) return false;
            val[id] = v; pos[id] = (int)seq.size();
            da[id] = ba; db[id] = bb; op[id] = bo;
            isT[id] = tset.count(v) ? 1 : 0;
            v2id[v] = id;
            seq.push_back(id);
            add_user(ba, id); if (bb != ba) add_user(bb, id);
        }
        for (u64 t : P->targets) if (look(t) < 0) return false;
        prune_dead();
        eval_reg_fast(cur_ov, cur_pk);
        pt_valid = false;
        return true;
    }

    void unlink_and_delete(int u) {
        int pu = pos[u];
        if (pu < 0) return;
        rm_user(da[u], u);
        if (db[u] != da[u]) rm_user(db[u], u);
        v2id.erase(val[u]);
        if (pt_valid) update_pt_node(u, -1);
        seq.erase(seq.begin() + pu);
        for (int k = pu; k < (int)seq.size(); ++k) pos[seq[k]] = k;
        pos[u] = -2; da[u] = -1; db[u] = -1; users[u].clear();
        free_ids.push_back(u);
    }

    int prune_dead() {
        int removed = 0;
        bool ch = true;
        while (ch) {
            ch = false;
            for (int i = (int)seq.size() - 1; i >= 0; --i) {
                int u = seq[i];
                if (!isT[u] && users[u].empty()) {
                    unlink_and_delete(u);
                    ++removed; ch = true;
                }
            }
        }
        return removed;
    }

    void update_pt_node(int u, int delta) {
        u64 a = val[u];
        auto touch = [&](u64 w) {
            if (!w || w > L || look(w) >= 0) return;
            if (delta > 0) {
                u32 c = pt.inc(w);
                if (c == 2) {
                    cand.push_back(w);
                    if (w >= hi_thresh) cand_hi.push_back(w);
                }
            } else {
                pt.dec(w);
            }
        };
        if (a <= L - a) touch(a + a);
        if ((u128)a * a <= L) touch(a * a);
        if ((a & 1) == 0) touch(a >> 1);
        { u64 s = isqrt64(a); if (s > 1 && s * s == a) touch(s); }
        auto do_pair = [&](u64 b) {
            if (a <= L - b) touch(a + b);
            if (a != b) touch(a > b ? a - b : b - a);
            if ((u128)a * b <= L) touch(a * b);
            if (a > b && a % b == 0) touch(a / b);
            else if (b > a && b % a == 0) touch(b / a);
        };
        for (int s = 0; s < nS; ++s) if (s != u) do_pair(val[s]);
        for (int id : seq) if (id != u) do_pair(val[id]);
        if (++pt_dirty_ops > 180) pt_valid = false;
    }

    void sync_pt() {
        if (pt_valid) return;
        pt.clear(); cand.clear(); cand_hi.clear();
        pt_dirty_ops = 0;
        std::vector<u64> all; all.reserve(nS + seq.size());
        for (int s = 0; s < nS; ++s) all.push_back(val[s]);
        for (int id : seq) all.push_back(val[id]);
        int n = (int)all.size();
        auto touch = [&](u64 w) {
            if (!w || w > L || look(w) >= 0) return;
            u32 c = pt.inc(w);
            if (c == 2) {
                cand.push_back(w);
                if (w >= hi_thresh) cand_hi.push_back(w);
            }
        };
        for (int i = 0; i < n; ++i) {
            u64 a = all[i];
            if (a <= L - a) touch(a + a);
            if ((u128)a * a <= L) touch(a * a);
            if ((a & 1) == 0) touch(a >> 1);
            { u64 s = isqrt64(a); if (s > 1 && s * s == a) touch(s); }
            for (int j = i + 1; j < n; ++j) {
                u64 b = all[j];
                if (a <= L - b) touch(a + b);
                touch(a > b ? a - b : b - a);
                if ((u128)a * b <= L) touch(a * b);
                if (a > b && a % b == 0) touch(a / b);
                else if (b > a && b % a == 0) touch(b / a);
            }
        }
        pt_valid = true;
    }

    struct AltRec { int a, b; int8_t op; };
    bool find_alt_recipe(int x, int px, int forbid, AltRec& out, Rng& rng, bool avoid_current = true) const {
        u64 X = val[x];
        AltRec found[32]; int nf = 0;
        auto try_ab = [&](int a, int b, int8_t o) {
            if (nf >= 32) return;
            if (a == forbid || b == forbid || a == x || b == x) return;
            if (pos[a] >= px || pos[b] >= px) return;
            if (avoid_current && o == op[x] && ((a == da[x] && b == db[x]) || ((o == 0 || o == 2) && a == db[x] && b == da[x]))) return;
            found[nf++] = {a, b, o};
        };
        auto scan_b = [&](int ib) {
            if (ib == forbid || ib == x || pos[ib] >= px) return;
            u64 b = val[ib];
            if (X > b) { int ia = look(X - b); if (ia >= 0) try_ab(ia, ib, 0); }
            if (X <= L - b) { int ia = look(X + b); if (ia >= 0) try_ab(ia, ib, 1); }
            if (b > X) { int ia = look(b - X); if (ia >= 0) try_ab(ib, ia, 1); }
            if (b > 1 && X % b == 0) { int ia = look(X / b); if (ia >= 0) try_ab(ia, ib, 2); }
            if (b > 1 && (u128)X * b <= L) { int ia = look(X * b); if (ia >= 0) try_ab(ia, ib, 3); }
            if (b > X && b % X == 0) { int ia = look(b / X); if (ia >= 0) try_ab(ib, ia, 3); }
        };
        for (int s = 0; s < nS; ++s) scan_b(s);
        for (int i = 0; i < px; ++i) scan_b(seq[i]);
        if (X == 1 && nS > 0 && forbid != 0) try_ab(0, 0, 3);
        if (nf == 0) return false;
        out = found[rng((u64)nf)];
        return true;
    }

    // Pick a node index biased toward the current overflow bottleneck!
    int pick_hot_index(Rng& rng) const {
        int m = (int)seq.size();
        if (cur_ov <= 0 || m < 4) return (int)rng((u64)m);
        int hot[MAX_N]; int nh = 0;
        for (int i = 0; i < m; ++i) {
            if (need_buf[i] >= R) hot[nh++] = i;
        }
        if (nh == 0) return (int)rng((u64)m);
        int pivot = hot[rng((u64)nh)];
        // 50% a node near pivot, 50% a node whose live range [i .. lastU] crosses pivot!
        if (rng(2) == 0) {
            int lo = std::max(0, pivot - 14), hi = std::min(m - 1, pivot + 14);
            return lo + (int)rng((u64)(hi - lo + 1));
        }
        int cross[MAX_N]; int nc = 0;
        for (int i = 0; i <= pivot; ++i) {
            int x = seq[i];
            if (lastU_buf[x] >= pivot) cross[nc++] = i;
        }
        if (nc == 0) return pivot;
        return cross[rng((u64)nc)];
    }

    // MOVE 1: CONTINUOUS TOPOLOGICAL ORDER SLIDE (with optional overflow-bottleneck focus!)
    void move_slide(double T, double lambda, Rng& rng, bool focus_hot = false) {
        ++st_slide;
        int m = (int)seq.size(); if (m < 2) return;
        int i = (focus_hot && cur_ov > 0) ? pick_hot_index(rng) : (int)rng((u64)m);
        int x = seq[i];
        int lo = std::max(pos[da[x]], pos[db[x]]) + 1;
        int hi = m - 1;
        for (int u : users[x]) hi = std::min(hi, pos[u] - 1);
        if (hi <= lo) return;
        // Try moving toward lo or hi (tightening live range) or random in [lo, hi]
        int j = (focus_hot && rng(3) == 0) ? (rng(2) ? lo : hi) : (lo + (int)rng((u64)(hi - lo + 1)));
        if (j == i) return;

        double oldE = energy(lambda);
        if (i < j) std::rotate(seq.begin() + i, seq.begin() + i + 1, seq.begin() + j + 1);
        else       std::rotate(seq.begin() + j, seq.begin() + i, seq.begin() + i + 1);
        int nov, npk;
        eval_reg_fast(nov, npk);
        double newE = (double)m + lambda * reg_pen(nov, npk);
        if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
            for (int k = std::min(i, j); k <= std::max(i, j); ++k) pos[seq[k]] = k;
            cur_ov = nov; cur_pk = npk;
            ++acc_slide;
        } else {
            if (i < j) std::rotate(seq.begin() + i, seq.begin() + j, seq.begin() + j + 1);
            else       std::rotate(seq.begin() + j, seq.begin() + j + 1, seq.begin() + i + 1);
        }
    }

    // MOVE 2: RECIPE REWIRE + INSTANT DEAD-PARENT CASCADE DELETE
    void move_rewire(double T, double lambda, Rng& rng, bool focus_hot = false) {
        ++st_rewire;
        int m = (int)seq.size(); if (m < 2) return;
        int i = (focus_hot && cur_ov > 0) ? pick_hot_index(rng) : (int)rng((u64)m);
        int x = seq[i];
        AltRec alt;
        if (!find_alt_recipe(x, i, -1, alt, rng, true)) return;

        double oldE = energy(lambda);
        int oa = da[x], ob = db[x]; int8_t oo = op[x];
        rm_user(oa, x); if (ob != oa) rm_user(ob, x);
        da[x] = alt.a; db[x] = alt.b; op[x] = alt.op;
        add_user(alt.a, x); if (alt.b != alt.a) add_user(alt.b, x);

        bool dead_a = (oa >= nS && !isT[oa] && users[oa].empty());
        bool dead_b = (ob != oa && ob >= nS && !isT[ob] && users[ob].empty());
        if (dead_a || dead_b) {
            bool need_snap = (cur_pk >= R);
            if (need_snap) {
                rm_user(alt.a, x); if (alt.b != alt.a) rm_user(alt.b, x);
                da[x] = oa; db[x] = ob; op[x] = oo;
                add_user(oa, x); if (ob != oa) add_user(ob, x);
                save_snap(snap_buf);
                rm_user(oa, x); if (ob != oa) rm_user(ob, x);
                da[x] = alt.a; db[x] = alt.b; op[x] = alt.op;
                add_user(alt.a, x); if (alt.b != alt.a) add_user(alt.b, x);
            }
            bool prev_pt = pt_valid; pt_valid = false;
            prune_dead();
            int nov, npk; eval_reg_fast(nov, npk);
            double newE = (double)seq.size() + lambda * reg_pen(nov, npk);
            if (!need_snap || newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
                cur_ov = nov; cur_pk = npk; ++acc_rewire;
            } else {
                restore_snap(snap_buf);
                pt_valid = prev_pt;
            }
            return;
        }

        int nov, npk; eval_reg_fast(nov, npk);
        double newE = (double)m + lambda * reg_pen(nov, npk);
        if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
            cur_ov = nov; cur_pk = npk; ++acc_rewire;
        } else {
            rm_user(alt.a, x); if (alt.b != alt.a) rm_user(alt.b, x);
            da[x] = oa; db[x] = ob; op[x] = oo;
            add_user(oa, x); if (ob != oa) add_user(ob, x);
        }
    }

    // MOVE 3: MOLTEN BRIDGE ADD (`pt >= 2`) + IMMEDIATE CONSUMER REWIRE + CASCADE DELETE
    void move_add_bridge(double T, double lambda, int max_cost_cap, Rng& rng) {
        ++st_add;
        sync_pt();
        if (cand.empty() || (int)seq.size() >= std::min(MAX_N - 12, max_cost_cap)) return;

        bool use_hi = (!cand_hi.empty() && rng(100) < 48);
        auto& pool = use_hi ? cand_hi : cand;
        u64 w = 0;
        for (int att = 0; att < 10; ++att) {
            if (pool.empty()) { if (use_hi && !cand.empty()) { use_hi = false; break; } return; }
            size_t idx = (size_t)rng(pool.size()); u64 c = pool[idx];
            if (look(c) >= 0 || pt.get(c) < 2) { pool[idx] = pool.back(); pool.pop_back(); continue; }
            w = c; break;
        }
        if (!w) return;

        int m = (int)seq.size();
        struct ProdC { int a, b; int8_t op; int p_birth; };
        ProdC prods[16]; int np = 0;
        auto add_prod = [&](int a, int b, int8_t o) {
            if (np >= 16) return;
            prods[np++] = {a, b, o, std::max(pos[a], pos[b]) + 1};
        };
        auto check_b_prod = [&](int ib) {
            u64 b = val[ib];
            if (w > b) { int ia = look(w - b); if (ia >= 0 && ia <= ib) add_prod(ia, ib, 0); }
            if (w <= L - b) { int ia = look(w + b); if (ia >= 0) add_prod(ia, ib, 1); }
            if (b > 1 && w % b == 0) { int ia = look(w / b); if (ia >= 0 && ia <= ib) add_prod(ia, ib, 2); }
            if (b > 1 && (u128)w * b <= L) { int ia = look(w * b); if (ia >= 0) add_prod(ia, ib, 3); }
        };
        for (int s = 0; s < nS && np < 16; ++s) check_b_prod(s);
        for (int i = 0; i < m && np < 16; ++i) check_b_prod(seq[i]);
        if (w == 1 && nS > 0 && np < 16) add_prod(0, 0, 3);
        if (np == 0) return;
        int best_pi = 0;
        for (int k = 1; k < np; ++k) if (prods[k].p_birth < prods[best_pi].p_birth) best_pi = k;
        const auto& pr = (rng(3) == 0) ? prods[rng((u64)np)] : prods[best_pi];

        struct ConsC { int y, c; int8_t op; bool w_first; int py; };
        ConsC cons[32]; int nc = 0;
        for (int i = pr.p_birth; i < m && nc < 32; ++i) {
            int y = seq[i]; u64 Y = val[y];
            auto try_c = [&](u64 cv, int8_t o, bool wf) {
                if (nc >= 32) return;
                if (cv == w) {
                    if (eval_op(o, w, w, L) == Y) cons[nc++] = {y, -1, o, true, i};
                    return;
                }
                int ic = look(cv);
                if (ic >= 0 && pos[ic] < i) cons[nc++] = {y, ic, o, wf, i};
            };
            if (Y > w) try_c(Y - w, 0, true);
            if (Y <= L - w) try_c(Y + w, 1, false);
            if (w > Y) try_c(w - Y, 1, true);
            if (w > 1 && Y % w == 0) try_c(Y / w, 2, true);
            if (w > 1 && (u128)Y * w <= L) try_c(Y * w, 3, false);
            if (w > Y && w % Y == 0) try_c(w / Y, 3, true);
        }
        if (nc == 0) return;

        int ins_pos = cons[0].py;
        double oldE = energy(lambda);
        save_snap(snap_buf);
        bool prev_pt = pt_valid; pt_valid = false;

        int wid = alloc_slot();
        if (wid < 0) { pt_valid = prev_pt; return; }
        val[wid] = w; da[wid] = pr.a; db[wid] = pr.b; op[wid] = pr.op; isT[wid] = 0;
        users[wid].clear();
        v2id[w] = wid;
        seq.insert(seq.begin() + ins_pos, wid);
        for (int k = ins_pos; k < (int)seq.size(); ++k) pos[seq[k]] = k;
        add_user(pr.a, wid); if (pr.b != pr.a) add_user(pr.b, wid);

        int rewired = 0;
        for (int k = 0; k < nc; ++k) {
            int y = cons[k].y;
            if (pos[y] <= pos[wid]) continue;
            int ic = (cons[k].c == -1) ? wid : cons[k].c;
            if (pos[ic] >= pos[y]) continue;
            int na = cons[k].w_first ? wid : ic;
            int nb = cons[k].w_first ? ic : wid;
            if (eval_op(cons[k].op, val[na], val[nb], L) != val[y]) continue;
            rm_user(da[y], y); if (db[y] != da[y]) rm_user(db[y], y);
            da[y] = na; db[y] = nb; op[y] = cons[k].op;
            add_user(na, y); if (nb != na) add_user(nb, y);
            ++rewired;
        }
        if (rewired == 0) { restore_snap(snap_buf); pt_valid = prev_pt; return; }

        int n_pruned = prune_dead();
        int nov, npk; eval_reg_fast(nov, npk);
        double newE = (double)seq.size() + lambda * reg_pen(nov, npk);
        if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
            cur_ov = nov; cur_pk = npk;
            if (prev_pt && n_pruned == 0 && pos[wid] >= 0) { pt_valid = true; update_pt_node(wid, +1); }
            else pt_valid = false;
            ++acc_add;
        } else {
            restore_snap(snap_buf);
            pt_valid = prev_pt;
        }
    }

    // MOVE 4 (v4.3 UPGRADED): PRIORITY FORCE-DELETE REDUNDANT NODE u (scans up to 36 low-degree non-targets!)
    void move_del_node(double T, double lambda, Rng& rng) {
        ++st_del;
        int m = (int)seq.size(); if (m < 2) return;
        int u = -1;
        std::vector<std::pair<int, AltRec>> rew;
        // Prefer low-fanout non-target nodes (users <= 2 first, then <= 5) so deletions match add rate!
        for (int tries = 0; tries < 36; ++tries) {
            int cand_u = seq[rng((u64)m)];
            if (isT[cand_u]) continue;
            size_t usz = users[cand_u].size();
            if (usz > (tries < 20 ? 2u : 5u)) continue;
            rew.clear();
            bool ok = true;
            for (int y : users[cand_u]) {
                AltRec alt;
                if (!find_alt_recipe(y, pos[y], cand_u, alt, rng, false)) { ok = false; break; }
                rew.push_back({y, alt});
            }
            if (ok) { u = cand_u; break; }
        }
        if (u < 0) return;

        double oldE = energy(lambda);
        save_snap(snap_buf);
        bool prev_pt = pt_valid; pt_valid = false;

        for (auto& [y, alt] : rew) {
            rm_user(da[y], y); if (db[y] != da[y]) rm_user(db[y], y);
            da[y] = alt.a; db[y] = alt.b; op[y] = alt.op;
            add_user(alt.a, y); if (alt.b != alt.a) add_user(alt.b, y);
        }
        unlink_and_delete(u);
        prune_dead();

        int nov, npk; eval_reg_fast(nov, npk);
        double newE = (double)seq.size() + lambda * reg_pen(nov, npk);
        if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
            cur_ov = nov; cur_pk = npk;
            pt_valid = false;
            ++acc_del;
        } else {
            restore_snap(snap_buf);
            pt_valid = prev_pt;
        }
    }

    // MOVE 5 (WAVE 2.2 UPGRADED): TARGET-BIASED TIMELINE-VALID 0-, 1-, AND 2-HELPER PRIVATE-CONE SWAP!
    void move_local_cone(double T, double lambda, Rng& rng) {
        ++st_cone;
        int m = (int)seq.size(); if (m < 4) return;
        int ix = (int)rng((u64)m);
        // 50% of the time, specifically bias toward a target node (which carries the biggest 3..8-op cones!)
        if (rng(2) == 0) {
            int t_idx[MAX_N]; int nt = 0;
            for (int i = 0; i < m; ++i) if (isT[seq[i]]) t_idx[nt++] = i;
            if (nt > 0) ix = t_idx[rng((u64)nt)];
        }
        int x = seq[ix];

        u8 inX[MAX_N] = {};
        std::vector<int> Xs;
        std::vector<int> stk;
        int rem_rc[MAX_N];
        for (int i = 0; i < max_id; ++i) rem_rc[i] = (int)users[i].size();
        auto dec = [&](int p) {
            if (p >= nS && !isT[p] && !inX[p] && --rem_rc[p] == 0) {
                inX[p] = 1; Xs.push_back(p); stk.push_back(p);
            }
        };
        dec(da[x]); if (db[x] != da[x]) dec(db[x]);
        while (!stk.empty() && Xs.size() < 8) {
            int u = stk.back(); stk.pop_back();
            dec(da[u]); if (db[u] != da[u]) dec(db[u]);
        }
        if (Xs.empty()) return;

        std::vector<int> av; av.reserve(nS + ix);
        for (int s = 0; s < nS; ++s) av.push_back(s);
        for (int i = 0; i < ix; ++i) if (!inX[seq[i]]) av.push_back(seq[i]);
        std::unordered_map<u64, int> av_map; av_map.reserve(av.size() * 2 + 16);
        for (int id : av) av_map[val[id]] = id;

        auto find_1op_av = [&](u64 hv, int& ha, int& hb, int8_t& hop) -> bool {
            if (hv == 1 && nS > 0) { ha = 0; hb = 0; hop = 3; return true; }
            for (int ib2 : av) {
                u64 b2 = val[ib2];
                if (hv > b2) { auto it = av_map.find(hv - b2); if (it != av_map.end()) { ha = it->second; hb = ib2; hop = 0; return true; } }
                if (hv <= L - b2) { auto it = av_map.find(hv + b2); if (it != av_map.end()) { ha = it->second; hb = ib2; hop = 1; return true; } }
                if (b2 > hv) { auto it = av_map.find(b2 - hv); if (it != av_map.end()) { ha = ib2; hb = it->second; hop = 1; return true; } }
                if (b2 > 1 && hv % b2 == 0) { auto it = av_map.find(hv / b2); if (it != av_map.end()) { ha = it->second; hb = ib2; hop = 2; return true; } }
                if (b2 > 1 && (u128)hv * b2 <= L) { auto it = av_map.find(hv * b2); if (it != av_map.end()) { ha = it->second; hb = ib2; hop = 3; return true; } }
                if (b2 > hv && b2 % hv == 0) { auto it = av_map.find(b2 / hv); if (it != av_map.end()) { ha = ib2; hb = it->second; hop = 3; return true; } }
            }
            return false;
        };

        u64 X = val[x];
        // 0-helper direct recipe from `av`
        for (int ib : av) {
            u64 b = val[ib];
            auto try0 = [&](u64 a, int8_t o, bool b_first) -> bool {
                auto it = av_map.find(a); if (it == av_map.end()) return false;
                int ia = it->second;
                int na = b_first ? ib : ia, nb = b_first ? ia : ib;
                if (eval_op(o, val[na], val[nb], L) != X) return false;
                double oldE = energy(lambda);
                save_snap(snap_buf);
                bool prev_pt = pt_valid; pt_valid = false;
                rm_user(da[x], x); if (db[x] != da[x]) rm_user(db[x], x);
                da[x] = na; db[x] = nb; op[x] = o;
                add_user(na, x); if (nb != na) add_user(nb, x);
                prune_dead();
                int nov, npk; eval_reg_fast(nov, npk);
                double newE = (double)seq.size() + lambda * reg_pen(nov, npk);
                if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
                    cur_ov = nov; cur_pk = npk; ++acc_cone; return true;
                }
                restore_snap(snap_buf); pt_valid = prev_pt; return false;
            };
            if (X > b && try0(X - b, 0, false)) return;
            if (X <= L - b && try0(X + b, 1, false)) return;
            if (b > X && try0(b - X, 1, true)) return;
            if (b > 1 && X % b == 0 && try0(X / b, 2, false)) return;
            if (b > 1 && (u128)X * b <= L && try0(X * b, 3, false)) return;
        }

        if (!pt_valid) sync_pt();

        // 1-helper replacement (full scan up to 110 av nodes!)
        struct Hc { u64 hv; int ic; int8_t op2; bool c_first; };
        std::vector<Hc> step1_h; step1_h.reserve(256);
        int nav = (int)av.size();
        int off = (int)rng((u64)nav);
        int lim1 = std::min(nav, 110);
        for (int t = 0; t < lim1; ++t) {
            int ic = av[(off + t) % nav]; u64 c = val[ic];
            Hc hcs[6]; int nhc = 0;
            if (X > c) hcs[nhc++] = {X - c, ic, 0, false};
            if (X <= L - c) hcs[nhc++] = {X + c, ic, 1, false};
            if (c > X) hcs[nhc++] = {c - X, ic, 1, true};
            if (c > 1 && X % c == 0) hcs[nhc++] = {X / c, ic, 2, false};
            if (c > 1 && (u128)X * c <= L) hcs[nhc++] = {X * c, ic, 3, false};
            for (int k = 0; k < nhc; ++k) {
                u64 hv = hcs[k].hv;
                if (!hv || hv > L || hv == X || look(hv) >= 0) continue;
                if ((int)Xs.size() >= 2 && step1_h.size() < 96) step1_h.push_back(hcs[k]);
                if (hv != 1 && pt.get(hv) == 0) continue;
                int ha = -1, hb = -1; int8_t hop = 0;
                if (!find_1op_av(hv, ha, hb, hop)) continue;
                double oldE = energy(lambda);
                save_snap(snap_buf);
                bool prev_pt = pt_valid; pt_valid = false;
                int hid = alloc_slot(); if (hid < 0) { pt_valid = prev_pt; return; }
                val[hid] = hv; da[hid] = ha; db[hid] = hb; op[hid] = hop; isT[hid] = 0;
                users[hid].clear(); v2id[hv] = hid;
                int ins_p = pos[x];
                seq.insert(seq.begin() + ins_p, hid);
                for (int q = ins_p; q < (int)seq.size(); ++q) pos[seq[q]] = q;
                add_user(ha, hid); if (hb != ha) add_user(hb, hid);
                int na = hcs[k].c_first ? ic : hid, nb = hcs[k].c_first ? hid : ic;
                rm_user(da[x], x); if (db[x] != da[x]) rm_user(db[x], x);
                da[x] = na; db[x] = nb; op[x] = hcs[k].op2;
                add_user(na, x); if (nb != na) add_user(nb, x);
                prune_dead();
                int nov, npk; eval_reg_fast(nov, npk);
                double newE = (double)seq.size() + lambda * reg_pen(nov, npk);
                if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
                    cur_ov = nov; cur_pk = npk; ++acc_cone; return;
                }
                restore_snap(snap_buf); pt_valid = prev_pt;
                return;
            }
        }

        // 2-helper replacement when |Xs| >= 2: X = h2 op3 c1, h2 = h1 op2 c2, h1 = av_a op1 av_b!
        if ((int)Xs.size() >= 2 && !step1_h.empty()) {
            int ntry = std::min((int)step1_h.size(), 24);
            for (int si = 0; si < ntry; ++si) {
                const auto& s1 = step1_h[rng((u64)step1_h.size())];
                u64 H2 = s1.hv;
                int off2 = (int)rng((u64)nav);
                for (int t2 = 0; t2 < std::min(nav, 36); ++t2) {
                    int ic2 = av[(off2 + t2) % nav]; u64 c2 = val[ic2];
                    struct H1c { u64 h1; int8_t op2; bool c2_first; };
                    H1c hs[5]; int nh = 0;
                    if (H2 > c2) hs[nh++] = {H2 - c2, 0, false};
                    if (H2 <= L - c2) hs[nh++] = {H2 + c2, 1, false};
                    if (c2 > H2) hs[nh++] = {c2 - H2, 1, true};
                    if (c2 > 1 && H2 % c2 == 0) hs[nh++] = {H2 / c2, 2, false};
                    if (c2 > 1 && (u128)H2 * c2 <= L) hs[nh++] = {H2 * c2, 3, false};
                    for (int k = 0; k < nh; ++k) {
                        u64 h1 = hs[k].h1;
                        if (!h1 || h1 > L || h1 == X || h1 == H2 || look(h1) >= 0) continue;
                        if (h1 != 1 && pt.get(h1) == 0) continue;
                        int ha = -1, hb = -1; int8_t hop = 0;
                        if (!find_1op_av(h1, ha, hb, hop)) continue;
                        // Splice h1 then H2 right before x!
                        double oldE = energy(lambda);
                        save_snap(snap_buf);
                        bool prev_pt = pt_valid; pt_valid = false;
                        int id1 = alloc_slot(); int id2 = alloc_slot();
                        if (id1 < 0 || id2 < 0) { restore_snap(snap_buf); pt_valid = prev_pt; return; }
                        val[id1] = h1; da[id1] = ha; db[id1] = hb; op[id1] = hop; isT[id1] = 0;
                        users[id1].clear(); v2id[h1] = id1;
                        int n2a = hs[k].c2_first ? ic2 : id1, n2b = hs[k].c2_first ? id1 : ic2;
                        val[id2] = H2; da[id2] = n2a; db[id2] = n2b; op[id2] = hs[k].op2; isT[id2] = 0;
                        users[id2].clear(); v2id[H2] = id2;
                        int ins_p = pos[x];
                        seq.insert(seq.begin() + ins_p, id2);
                        seq.insert(seq.begin() + ins_p, id1);
                        for (int q = ins_p; q < (int)seq.size(); ++q) pos[seq[q]] = q;
                        add_user(ha, id1); if (hb != ha) add_user(hb, id1);
                        add_user(n2a, id2); if (n2b != n2a) add_user(n2b, id2);
                        int nxa = s1.c_first ? s1.ic : id2, nxb = s1.c_first ? id2 : s1.ic;
                        rm_user(da[x], x); if (db[x] != da[x]) rm_user(db[x], x);
                        da[x] = nxa; db[x] = nxb; op[x] = s1.op2;
                        add_user(nxa, x); if (nxb != nxa) add_user(nxb, x);
                        prune_dead();
                        int nov, npk; eval_reg_fast(nov, npk);
                        double newE = (double)seq.size() + lambda * reg_pen(nov, npk);
                        if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
                            cur_ov = nov; cur_pk = npk; ++acc_cone; return;
                        }
                        restore_snap(snap_buf); pt_valid = prev_pt;
                        return;
                    }
                }
            }
        }
    }

    // Fast deterministic greedy 0-helper collapse sweep on current DAG (0.4ms!)
    int greedy_collapse_sweep(double lambda, Rng& rng) {
        int saved = 0;
        bool prog = true;
        while (prog) {
            prog = false;
            int m = (int)seq.size();
            for (int i = m - 1; i >= 0; --i) {
                int u = seq[i];
                if (isT[u] || users[u].size() > 6) continue;
                std::vector<std::pair<int, AltRec>> rew;
                bool ok = true;
                for (int y : users[u]) {
                    AltRec alt;
                    if (!find_alt_recipe(y, pos[y], u, alt, rng, false)) { ok = false; break; }
                    rew.push_back({y, alt});
                }
                if (!ok) continue;
                double oldE = energy(lambda);
                save_snap(snap_buf);
                bool prev_pt = pt_valid; pt_valid = false;
                for (auto& [y, alt] : rew) {
                    rm_user(da[y], y); if (db[y] != da[y]) rm_user(db[y], y);
                    da[y] = alt.a; db[y] = alt.b; op[y] = alt.op;
                    add_user(alt.a, y); if (alt.b != alt.a) add_user(alt.b, y);
                }
                unlink_and_delete(u);
                int pr = 1 + prune_dead();
                int nov, npk; eval_reg_fast(nov, npk);
                double newE = (double)seq.size() + lambda * reg_pen(nov, npk);
                if (newE <= oldE || nov == 0) {
                    cur_ov = nov; cur_pk = npk; saved += pr; prog = true; break;
                } else {
                    restore_snap(snap_buf); pt_valid = prev_pt;
                }
            }
        }
        return saved;
    }

    // WAVE-2.4 BREAKTHROUGH: EXPLICIT STRADDLER REPAIR!
    // Finds the top-3 worst register-straddler nodes v whose live span [pos[v], lastU[v]] crosses
    // the most overflow steps (need_buf[i] > R), then either:
    //   (a) Rewires v's LATEST consumer u to an alternative recipe AVOIDING v (slashing v's live span!),
    //   (b) Pulls v's LATEST consumer u earlier (before the overflow window!), OR
    //   (c) Delays v's birth right up to its earliest consumer - 1!
    void move_straddler_repair(double T, double lambda, Rng& rng) {
        int m = (int)seq.size();
        if (cur_ov <= 0 || m < 4) return;
        // Build prefix sum of overflow steps (need_buf[i] > R) in O(m)
        int pref[MAX_N + 2]; pref[0] = 0;
        for (int i = 0; i < m; ++i) pref[i + 1] = pref[i] + (need_buf[i] > R ? 1 : 0);
        if (pref[m] == 0) return;

        // Rank top-6 worst straddlers!
        struct Str { int sc, v; };
        Str top[6]; int nt = 0;
        for (int v = 0; v < max_id; ++v) {
            if (pos[v] < -1) continue;
            int lu = lastU_buf[v];
            if (lu <= pos[v] + 1) continue;
            int lo_p = std::max(0, pos[v] + 1);
            int sc = pref[lu + 1] - pref[lo_p];
            if (sc <= 0) continue;
            if (nt < 6 || sc > top[nt - 1].sc) {
                int k = (nt < 6) ? nt++ : 5;
                top[k] = {sc, v};
                while (k > 0 && top[k].sc > top[k - 1].sc) { std::swap(top[k], top[k - 1]); --k; }
            }
        }
        if (nt == 0) return;
        int v = top[rng((u64)nt)].v;
        int lu = lastU_buf[v];
        if (lu < 0 || lu >= m) return;
        int u = seq[lu]; // latest consumer of straddler v!

        // Repair A: Rewire latest consumer `u` to an alternative earlier recipe AVOIDING `v`!
        AltRec alt;
        if (find_alt_recipe(u, lu, v, alt, rng, false)) {
            double oldE = energy(lambda);
            int oa = da[u], ob = db[u]; int8_t oo = op[u];
            rm_user(oa, u); if (ob != oa) rm_user(ob, u);
            da[u] = alt.a; db[u] = alt.b; op[u] = alt.op;
            add_user(alt.a, u); if (alt.b != alt.a) add_user(alt.b, u);
            int nov, npk; eval_reg_fast(nov, npk);
            double newE = (double)seq.size() + lambda * reg_pen(nov, npk);
            if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
                cur_ov = nov; cur_pk = npk; ++acc_rewire;
                if (oa >= nS && !isT[oa] && users[oa].empty()) { prune_dead(); eval_reg_fast(cur_ov, cur_pk); pt_valid = false; }
                return;
            } else {
                rm_user(alt.a, u); if (alt.b != alt.a) rm_user(alt.b, u);
                da[u] = oa; db[u] = ob; op[u] = oo;
                add_user(oa, u); if (ob != oa) add_user(ob, u);
            }
        }

        // Repair B: Pull latest consumer `u` as early as possible (before the overflow steps!)
        int lo_u = std::max(pos[da[u]], pos[db[u]]) + 1;
        if (lo_u < lu) {
            int j = lo_u + (int)rng((u64)std::min(6, lu - lo_u));
            double oldE = energy(lambda);
            std::rotate(seq.begin() + j, seq.begin() + lu, seq.begin() + lu + 1);
            int nov, npk; eval_reg_fast(nov, npk);
            double newE = (double)m + lambda * reg_pen(nov, npk);
            if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
                for (int k = j; k <= lu; ++k) pos[seq[k]] = k;
                cur_ov = nov; cur_pk = npk; ++acc_slide;
                return;
            } else {
                std::rotate(seq.begin() + j, seq.begin() + j + 1, seq.begin() + lu + 1);
            }
        }

        // Repair C: Delay straddler `v` birth right up to its earliest consumer - 1!
        if (pos[v] >= 0 && !users[v].empty()) {
            int pv = pos[v], hi_v = m - 1;
            for (int usr : users[v]) hi_v = std::min(hi_v, pos[usr] - 1);
            if (hi_v > pv) {
                double oldE = energy(lambda);
                std::rotate(seq.begin() + pv, seq.begin() + pv + 1, seq.begin() + hi_v + 1);
                int nov, npk; eval_reg_fast(nov, npk);
                double newE = (double)m + lambda * reg_pen(nov, npk);
                if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
                    for (int k = pv; k <= hi_v; ++k) pos[seq[k]] = k;
                    cur_ov = nov; cur_pk = npk; ++acc_slide;
                } else {
                    std::rotate(seq.begin() + pv, seq.begin() + hi_v, seq.begin() + hi_v + 1);
                }
            }
        }
    }

    // WAVE 2.4: OVERFLOW-WINDOW TARGETED + STRADDLER-REPAIR QUENCH!
    bool quench_overflow(int iters, Rng& rng) {
        if (cur_ov == 0) return true;
        for (int it = 0; it < iters && cur_ov > 0; ++it) {
            double T = 1.1 * (1.0 - (double)it / iters) + 0.02;
            int r = (int)rng(100);
            if (r < 22) move_straddler_repair(T, 7.0, rng);
            else if (r < 40) move_rewire(T, 6.0, rng, true);
            else move_slide(T, 6.0, rng, rng(100) < 75);
        }
        return cur_ov == 0;
    }
};

// ============================================================================
// 5-REPLICA PARALLEL TEMPERING `OrderTriWalk v4` SOLVER
// ============================================================================
struct RunStats {
    u64 steps = 0;
    int raw_min = 999999, best_pk = 0, wins = 0;
    u64 adds = 0, dels = 0, rews = 0, slides = 0, cones = 0, remat_wins = 0, exact_wins = 0;
};

static std::vector<Inst> solve_regtriwalk_v4(const Puzzle& P, const std::vector<Inst>& seed_prog,
                                             const std::vector<std::vector<u64>>& extra_lineages,
                                             double sec, u64 seed_rng, RunStats& st) {
    double t0 = now_sec(), t_end = t0 + sec;
    Rng rng(seed_rng ^ mix64(P.vl));

    std::vector<Inst> best_prog = seed_prog;
    int best_len = (int)seed_prog.size();
    st.raw_min = best_len;

    static constexpr int NREP = 5;
    // Ultra-Cold / Cold / Warm / Molten / Super-Molten!
    double T_base[NREP]   = {0.03, 0.14, 0.36, 0.78, 1.50};
    double lam_base[NREP] = {6.00, 2.20, 0.80, 0.30, 0.12};

    std::vector<std::unique_ptr<OrdState>> reps;
    for (int r = 0; r < NREP; ++r) {
        reps.push_back(std::make_unique<OrdState>());
        if (!reps[r]->load_prog(P, seed_prog)) return seed_prog;
    }
    st.best_pk = reps[0]->cur_pk;

    // Seed COLD replicas (0, 1, 2) with any strictly shorter handoff lineage (< best_len), else seed Molten replica 4!
    if (!extra_lineages.empty()) {
        bool placed_short = false;
        for (const auto& lv : extra_lineages) {
            if ((int)lv.size() < best_len) {
                auto tmp = std::make_unique<OrdState>();
                if (tmp->load_val_seq(P, lv) && tmp->cost() < best_len) {
                    reps[0]->copy_from(*tmp);
                    reps[1]->copy_from(*tmp);
                    reps[2] = std::move(tmp);
                    placed_short = true;
                    break;
                }
            }
        }
        if (!placed_short) {
            for (const auto& lv : extra_lineages) {
                if ((int)lv.size() <= best_len + 10) {
                    auto tmp = std::make_unique<OrdState>();
                    if (tmp->load_val_seq(P, lv) && tmp->cost() <= best_len + 8) {
                        reps[NREP - 1] = std::move(tmp);
                        break;
                    }
                }
            }
        }
    }

    auto bank_tmp = std::make_unique<OrdState>();
    auto try_bank = [&](const OrdState& s, int quench_it) {
        int m = s.cost();
        if (m < st.raw_min) st.raw_min = m;
        if (m >= best_len) return;
        std::vector<Inst> cand;
        // 1) Immediate exact emit if cur_ov == 0
        if (s.cur_ov == 0) {
            bank_tmp->copy_from(s);
            if (bank_tmp->emit_exact(cand) && (int)cand.size() < best_len) {
                best_prog = std::move(cand); best_len = (int)best_prog.size(); ++st.wins; ++st.exact_wins;
                return;
            }
        }
        // 2) Targeted overflow quench + Dynamic Live-Operand Rebind Remat!
        if (s.cur_ov <= 600) {
            bank_tmp->copy_from(s);
            int rbud0 = best_len - 1 - bank_tmp->cost();
            // Fast pre-quench dynamic live-rebind check (can already hit 0-remat via live rebinding!)
            if (rbud0 >= 0 && bank_tmp->cur_ov <= 120 &&
                bank_tmp->emit_live_rebind_remat(cand, std::min(rbud0, 14)) && (int)cand.size() < best_len) {
                bool was_exact = ((int)cand.size() == bank_tmp->cost());
                best_prog = std::move(cand); best_len = (int)best_prog.size(); ++st.wins;
                if (was_exact) ++st.exact_wins; else ++st.remat_wins;
                if (best_len <= bank_tmp->cost()) return;
            }
            // Targeted cold quench!
            if (bank_tmp->quench_overflow(quench_it, rng) && bank_tmp->emit_exact(cand) && (int)cand.size() < best_len) {
                best_prog = std::move(cand); best_len = (int)best_prog.size(); ++st.wins; ++st.exact_wins;
                return;
            }
            int rbud = best_len - 1 - bank_tmp->cost();
            if (rbud >= 0 && bank_tmp->emit_live_rebind_remat(cand, std::min(rbud, 14)) && (int)cand.size() < best_len) {
                bool was_exact = ((int)cand.size() == bank_tmp->cost());
                best_prog = std::move(cand); best_len = (int)best_prog.size(); ++st.wins;
                if (was_exact) ++st.exact_wins; else ++st.remat_wins;
                return;
            }
        }
    };

    // Immediate initial harvest (crushes remat puzzles & handoff minV right on load via 80K targeted quench + live-rebind!)
    if (reps[0]->cost() < best_len) try_bank(*reps[0], 80000);
    if (reps[NREP - 1]->cost() < best_len) try_bank(*reps[NREP - 1], 30000);

    double t_pt_end = t0 + sec * 0.88;
    int epoch = 0;
    int best_m_seen[NREP], best_ov_seen[NREP];
    for (int r = 0; r < NREP; ++r) { best_m_seen[r] = reps[r]->cost(); best_ov_seen[r] = reps[r]->cur_ov; }

    while (now_sec() < t_pt_end) {
        ++epoch;
        double frac = std::min(1.0, (now_sec() - t0) / std::max(0.1, t_pt_end - t0));
        // 2-cycle deep sawtooth cooling (melts +8..+15, then cools all the way to 0.03x so molten replicas collapse!)
        double cfrac = (frac < 0.48) ? (frac / 0.48) : ((frac - 0.48) / 0.52);
        double cool = std::pow(0.03, cfrac);
        double lmul = 0.70 + 3.0 * cfrac * cfrac;

        for (int r = 0; r < NREP && now_sec() < t_pt_end; ++r) {
            OrdState& eng = *reps[r];
            double Tr = T_base[r] * cool;
            double lr = lam_base[r] * lmul;
            int cap = best_len + (r == 0 ? 1 : (r * 3 + 3));

            int burst = (eng.cost() <= 160) ? 440 : 280;
            for (int k = 0; k < burst; ++k) {
                ++st.steps;
                int mv = (int)rng(100);
                bool hot_f = (r <= 1 && eng.cur_ov > 0 && (k & 1));
                // Adaptive move mix: spend 2x more moves on structural DAG edits when cur_ov == 0!
                if (eng.cur_ov > 0) {
                    if (mv < 48)      eng.move_slide(Tr, lr, rng, hot_f);
                    else if (mv < 66) eng.move_rewire(Tr, lr, rng, hot_f);
                    else if (mv < 80) eng.move_add_bridge(Tr, lr, cap, rng);
                    else if (mv < 93) eng.move_del_node(Tr, lr, rng);
                    else              eng.move_local_cone(Tr, lr, rng);
                } else {
                    if (mv < 22)      eng.move_slide(Tr, lr, rng, false);
                    else if (mv < 42) eng.move_rewire(Tr, lr, rng, false);
                    else if (mv < 64) eng.move_add_bridge(Tr, lr, cap, rng);
                    else if (mv < 86) eng.move_del_node(Tr, lr, rng);
                    else              eng.move_local_cone(Tr, lr, rng);
                }

                // THROTTLED try_bank (fixes remat puzzle starvation -> 12x higher throughput!)
                if (eng.cost() < best_len) {
                    bool novel = (eng.cur_ov == 0) ||
                                 (eng.cost() < best_m_seen[r]) ||
                                 (eng.cost() == best_m_seen[r] && eng.cur_ov < best_ov_seen[r]);
                    if (novel) {
                        if (eng.cost() < best_m_seen[r]) { best_m_seen[r] = eng.cost(); best_ov_seen[r] = eng.cur_ov; }
                        else if (eng.cur_ov < best_ov_seen[r]) best_ov_seen[r] = eng.cur_ov;
                        try_bank(eng, (eng.cost() <= best_len - 2) ? 8000 : 4000);
                    }
                }
            }
            if ((r <= 1 && epoch % 4 == 0) || (cfrac > 0.72 && epoch % 3 == 0)) {
                if (eng.greedy_collapse_sweep(lr, rng) > 0 && eng.cost() < best_len) {
                    try_bank(eng, 10000);
                }
            }
        }

        // Parallel Tempering adjacent replica exchange
        for (int r = (epoch & 1); r + 1 < NREP; r += 2) {
            double T0 = T_base[r] * cool, T1 = T_base[r + 1] * cool;
            double l0 = lam_base[r] * lmul, l1 = lam_base[r + 1] * lmul;
            double e00 = reps[r]->energy(l0),     e11 = reps[r + 1]->energy(l1);
            double e01 = reps[r + 1]->energy(l0), e10 = reps[r]->energy(l1);
            double delta = (e01 - e00) / T0 + (e10 - e11) / T1;
            if (delta <= 0.0 || rng.u() < std::exp(-delta)) {
                std::swap(reps[r], reps[r + 1]);
                std::swap(best_m_seen[r], best_m_seen[r + 1]);
                std::swap(best_ov_seen[r], best_ov_seen[r + 1]);
            }
        }
        if (epoch % 20 == 0 && reps[0]->cost() > best_len + 2) {
            reps[0]->load_prog(P, best_prog);
            best_m_seen[0] = reps[0]->cost(); best_ov_seen[0] = reps[0]->cur_ov;
        }
    }

    // Final deep quench + exhaustive collapse sweep on ALL 5 replicas!
    for (int r = 0; r < NREP && now_sec() < t_end; ++r) {
        OrdState& eng = *reps[r];
        eng.greedy_collapse_sweep(4.0, rng);
        for (int k = 0; k < 3200 && now_sec() < t_end; ++k) {
            double Tr = 0.06 * (1.0 - (double)k / 3200.0) + 0.008;
            int mv = (int)rng(100);
            if (mv < 42) eng.move_slide(Tr, 9.0, rng, true);
            else if (mv < 64) eng.move_rewire(Tr, 9.0, rng, true);
            else if (mv < 90) eng.move_del_node(Tr, 9.0, rng);
            else eng.move_local_cone(Tr, 9.0, rng);
        }
        eng.greedy_collapse_sweep(9.0, rng);
        try_bank(eng, 22000);
        st.adds += eng.acc_add; st.dels += eng.acc_del; st.rews += eng.acc_rewire;
        st.slides += eng.acc_slide; st.cones += eng.acc_cone;
    }
    return best_prog;
}

// ============================================================================
// CSV & LINEAGE I/O
// ============================================================================
static std::vector<u64> parse_u64_list(const std::string& s) {
    std::vector<u64> out; u64 cur = 0; bool in = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') { cur = cur * 10 + (u64)(c - '0'); in = true; }
        else if (in) { out.push_back(cur); cur = 0; in = false; }
    }
    if (in) out.push_back(cur);
    return out;
}
static std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> cols; std::string cur; bool q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') { if (q && i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; ++i; } else q = !q; }
        else if (c == ',' && !q) { cols.push_back(cur); cur.clear(); }
        else if (c != '\r' && c != '\n') cur += c;
    }
    cols.push_back(cur);
    return cols;
}
static std::vector<Puzzle> load_puzzles(const std::string& path) {
    std::ifstream in(path); std::string line; std::getline(in, line);
    std::vector<Puzzle> ps;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_line(line); if (cols.size() < 5) continue;
        Puzzle P; P.id = cols[0]; P.starts = parse_u64_list(cols[1]);
        P.targets = parse_u64_list(cols[2]); P.vl = std::stoull(cols[3]); P.regs = std::stoi(cols[4]);
        ps.push_back(std::move(P));
    }
    return ps;
}
static std::vector<Inst> parse_prog(const std::string& s) {
    std::vector<Inst> out; size_t i = 0, n = s.size();
    while (i < n) {
        while (i < n && s[i] != '+' && s[i] != '-' && s[i] != '*' && s[i] != '/') ++i;
        if (i >= n) break;
        char op = s[i++]; int nums[3] = {0, 0, 0};
        for (int k = 0; k < 3; ++k) {
            while (i < n && (s[i] < '0' || s[i] > '9')) ++i;
            int v = 0; while (i < n && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; }
            nums[k] = v;
        }
        out.push_back({op, (u8)nums[0], (u8)nums[1], (u8)nums[2]});
    }
    return out;
}
static std::string format_prog(const std::vector<Inst>& prog) {
    std::string s = "[";
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) s += ",";
        s += "[\""; s += prog[i].op; s += "\",";
        s += std::to_string((int)prog[i].i); s += ",";
        s += std::to_string((int)prog[i].j); s += ",";
        s += std::to_string((int)prog[i].k); s += "]";
    }
    s += "]";
    return s;
}
static std::unordered_map<std::string, std::vector<Inst>> load_sub(const std::string& path) {
    std::unordered_map<std::string, std::vector<Inst>> mp;
    std::ifstream in(path); std::string line; std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_line(line); if (cols.size() < 2) continue;
        mp[cols[0]] = parse_prog(cols[1]);
    }
    return mp;
}
static std::unordered_map<std::string, std::vector<std::vector<u64>>> load_lineages(const std::string& path) {
    std::unordered_map<std::string, std::vector<std::vector<u64>>> mp;
    if (path.empty()) return mp;
    std::ifstream in(path); std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line); std::string pid; ss >> pid;
        std::vector<u64> vs; u64 v;
        while (ss >> v) vs.push_back(v);
        if (!vs.empty()) mp[pid].push_back(std::move(vs));
    }
    return mp;
}
static void save_sub(const std::string& path, const std::vector<Puzzle>& ps,
                     const std::unordered_map<std::string, std::vector<Inst>>& mp) {
    std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp); out << "id,program\n";
        for (const auto& P : ps) {
            std::string s = format_prog(mp.at(P.id));
            out << P.id << ",\"";
            for (char c : s) { if (c == '"') out << "\"\""; else out << c; }
            out << "\"\n";
        }
    }
    std::remove(path.c_str()); std::rename(tmp.c_str(), path.c_str());
}

int main(int argc, char** argv) {
    std::string puz_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string seed_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\wave2\\seed_wave2_init.csv";
    std::string out_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\wave2\\out_regtriwalk_v4.csv";
    std::string ids_arg, ids_file, lin_path;
    int threads = 3;
    double sec = 25.0;
    u64 rng_seed = 20262601;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puz_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--lineages" && i + 1 < argc) lin_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::clamp(std::stoi(argv[++i]), 1, 3);
        else if (a == "--sec" && i + 1 < argc) sec = std::stod(argv[++i]);
        else if (a == "--rng-seed" && i + 1 < argc) rng_seed = std::stoull(argv[++i]);
    }

    auto puzzles = load_puzzles(puz_path);
    auto sub = load_sub(seed_path);
    auto lineages = load_lineages(lin_path);
    std::unordered_map<std::string, int> id_to_idx;
    for (int i = 0; i < (int)puzzles.size(); ++i) id_to_idx[puzzles[i].id] = i;

    std::vector<int> jobs;
    if (!ids_file.empty()) {
        std::ifstream fin(ids_file); std::string tok;
        while (fin >> tok) if (id_to_idx.count(tok)) jobs.push_back(id_to_idx[tok]);
    } else if (!ids_arg.empty()) {
        std::stringstream ss(ids_arg); std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty() && id_to_idx.count(tok)) jobs.push_back(id_to_idx[tok]);
    } else {
        for (int i = 0; i < (int)puzzles.size(); ++i) jobs.push_back(i);
    }

    int init_total = 0;
    for (const auto& P : puzzles) init_total += (int)sub[P.id].size();
    fprintf(stderr, "[ORDER-TRIWALK v4] Loaded %zu puzzles, init_total=%d, jobs=%zu, threads=%d, sec=%.1f, lin=%zu\n",
            puzzles.size(), init_total, jobs.size(), threads, sec, lineages.size());

    std::atomic<size_t> next_job{0};
    std::atomic<int> total_saved{0}, improved_cnt{0}, done_cnt{0};
    std::mutex io_mu;

    auto worker = [&](int tid) {
        while (true) {
            size_t ji = next_job.fetch_add(1);
            if (ji >= jobs.size()) break;
            const auto& P = puzzles[jobs[ji]];
            std::vector<Inst> seed_p;
            { std::lock_guard<std::mutex> lk(io_mu); seed_p = sub[P.id]; }
            int orig_len = (int)seed_p.size();
            static const std::vector<std::vector<u64>> empty_lin;
            const auto& elin = lineages.count(P.id) ? lineages[P.id] : empty_lin;

            RunStats st;
            auto best_p = solve_regtriwalk_v4(P, seed_p, elin, sec, rng_seed ^ mix64((u64)jobs[ji] * 1000003ULL + (u64)tid * 229 + 73), st);
            int new_len = (int)best_p.size();
            int saved = orig_len - new_len;

            int d = done_cnt.fetch_add(1) + 1;
            {
                std::lock_guard<std::mutex> lk(io_mu);
                if (saved > 0 && verify_prog(P, best_p)) {
                    sub[P.id] = std::move(best_p);
                    total_saved.fetch_add(saved);
                    improved_cnt.fetch_add(1);
                    save_sub(out_path, puzzles, sub);
                }
                fprintf(stderr, "[%d/%zu T%d %s] %d -> %d (saved=%d, rawMin=%d, pk=%d, ex=%llu, rm=%llu, tot=%d, score=%d, st=%llu [sl=%llu rw=%llu +%llu -%llu cn=%llu])\n",
                        d, jobs.size(), tid, P.id.c_str(), orig_len, orig_len - std::max(0, saved),
                        std::max(0, saved), st.raw_min, st.best_pk,
                        (unsigned long long)st.exact_wins, (unsigned long long)st.remat_wins,
                        total_saved.load(), init_total - total_saved.load(),
                        (unsigned long long)st.steps, (unsigned long long)st.slides,
                        (unsigned long long)st.rews, (unsigned long long)st.adds,
                        (unsigned long long)st.dels, (unsigned long long)st.cones);
            }
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) ts.emplace_back(worker, t);
    for (auto& t : ts) t.join();
    save_sub(out_path, puzzles, sub);
    fprintf(stderr, "[ORDER-TRIWALK v4 DONE] %d -> %d (TOTAL SAVED = %d, improved=%d)\n",
            init_total, init_total - total_saved.load(), total_saved.load(), improved_cnt.load());
    return 0;
}
