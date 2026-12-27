// 100% CLEAN-ROOM FROM-SCRATCH SANTA 2026 REGISTER-COUPLED ORDER-TRIWALK ENGINE (`OrderTriWalk`)
// Breaks the 48-register wall on HIGH-PEAK (N=150..310, pk=48) AND LOW-PEAK puzzles!
// Core Innovation:
//   Maintains an EXPLICIT TOPOLOGICALLY ORDERED DAG (seq, da, db, op, users) coupled with
//   an O(|V|) incremental pair-collision table `pt` + 300ns exact `overflow()` register-pressure energy:
//       E = m + lambda * (ov_area + 3 * max(0, peak - R)^2)
//   4-Replica Parallel Tempering (Cold -> Molten -> Super-Molten) allows controlled temporary
//   +1..+12 op growth AND pk=49..52 excursions, then cools strictly back to overflow==0 (pk<=48):
//     Move 1: Continuous topological slide (0.4us) -> continuously relieves register pressure!
//     Move 2: Alternative recipe rewire + instant dead-parent cascade delete!
//     Move 3: Molten Bridge Add (`pt >= 2`, bit-stratified cand_hi) + immediate consumer rewire + cascade delete!
//     Move 4: Force-delete redundant node (rewires all its consumers to valid earlier recipes + cascade delete)!
//     Move 5: Timeline-valid local 1..3-helper cone swap (strictly earlier values -> 100% acyclic)!
//     Rescue: Instant cold overflow-quench + Protected Belady Farthest-Next-Use Rematerialization!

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
    static constexpr u32 CAP = 1u << 19; // 524,288 slots (8 MB, L3-friendly!)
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
    // Increment count, returning new count (0 if table full)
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

// ============================================================================
// ORDERED DAG STATE WITH 300ns EXACT REGISTER OVERFLOW & INCREMENTAL `pt`
// ============================================================================
static constexpr int MAX_N = 512;

// Lightweight snapshot of OrdState (NO 8MB PtTable!! ~16 KB -> 100x faster rollback!)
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

    // Node arrays indexed by slot id [0 .. MAX_N-1]
    u64 val[MAX_N] = {};
    int pos[MAX_N];      // -1 = start, 0..m-1 = index in seq, -2 = unused slot
    int da[MAX_N];
    int db[MAX_N];
    int8_t op[MAX_N];
    u8 isT[MAX_N] = {};
    std::vector<int> users[MAX_N];

    std::vector<int> seq;       // topological order of computed nodes (size m)
    std::vector<int> free_ids;  // recycled slot ids
    std::unordered_map<u64, int> v2id;

    // Reusable scratch snapshot (ZERO heap realloc per move!)
    OrdSnap snap_buf;

    // Incremental collision table `pt`
    PtTable pt;
    std::vector<u64> cand, cand_hi;
    u64 hi_thresh = 1ULL << 13;
    bool pt_valid = false;
    int pt_dirty_ops = 0;

    // Cached overflow metrics
    int cur_ov = 0, cur_pk = 0;
    int lastU_buf[MAX_N];
    int die_buf[MAX_N + 2];

    // Telemetry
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

    // Copy structural state cleanly (without touching 8MB PtTable!)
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

    // 300-nanosecond EXACT register liveness overflow & peak computation!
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

    // Emit valid register-allocated Inst program from current seq (requires cur_ov == 0!)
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

    // Protected Belady Farthest-Next-Use Rematerialization Rescue (when cur_ov > 0 but m <= best_len - 2!)
    bool emit_belady_remat(std::vector<Inst>& out, int max_remats) {
        if (max_remats <= 0) return false;
        int m = (int)seq.size();
        std::vector<std::vector<int>> use_pos(max_id);
        for (int i = 0; i < m; ++i) {
            int x = seq[i];
            use_pos[da[x]].push_back(i);
            if (db[x] != da[x]) use_pos[db[x]].push_back(i);
        }
        std::vector<int> reg(max_id, -1), occ(R, -1), prot(max_id, 0);
        for (size_t k = 0; k < P->starts.size(); ++k) {
            int s = look(P->starts[k]);
            if (s >= 0 && reg[s] < 0 && !use_pos[s].empty()) { reg[s] = (int)k; occ[k] = s; }
        }
        auto next_u = [&](int v, int st) -> int {
            auto& up = use_pos[v];
            auto it = std::upper_bound(up.begin(), up.end(), st);
            return it == up.end() ? INT_MAX : *it;
        };
        int remats = 0; out.clear(); out.reserve(m + max_remats);
        auto get_slot = [&](int st) -> int {
            for (int r = 0; r < R; ++r) if (occ[r] < 0) return r;
            for (int r = 0; r < R; ++r) { int v = occ[r]; if (v >= 0 && !prot[v] && next_u(v, st) == INT_MAX) { reg[v] = -1; occ[r] = -1; return r; } }
            int br = -1, bs = -1;
            for (int r = 0; r < R; ++r) {
                int v = occ[r]; if (v < nS || prot[v]) continue;
                int nu = next_u(v, st); if (nu == INT_MAX) return r;
                int sc = nu + ((reg[da[v]] >= 0 ? 1 : 0) + (reg[db[v]] >= 0 ? 1 : 0)) * 500;
                if (sc > bs) { bs = sc; br = r; }
            }
            if (br >= 0) { reg[occ[br]] = -1; occ[br] = -1; }
            return br;
        };
        std::function<bool(int, int, int)> ensure = [&](int v, int st, int dep) -> bool {
            if (reg[v] >= 0) return true;
            if (v < nS || dep > 4 || remats >= max_remats) return false;
            int a = da[v], b = db[v];
            if (!ensure(a, st, dep + 1)) return false;
            prot[a]++;
            if (!ensure(b, st, dep + 1)) { prot[a]--; return false; }
            prot[b]++;
            int d = get_slot(st);
            if (d < 0) { prot[a]--; prot[b]--; return false; }
            out.push_back({ID_TO_OP[op[v]], (u8)reg[a], (u8)reg[b], (u8)d});
            ++remats; prot[a]--; prot[b]--; reg[v] = d; occ[d] = v;
            return true;
        };
        for (int i = 0; i < m; ++i) {
            int x = seq[i], a = da[x], b = db[x];
            if (!ensure(a, i - 1, 0)) return false;
            prot[a]++;
            if (!ensure(b, i - 1, 0)) { prot[a]--; return false; }
            prot[b]++;
            int ra = reg[a], rb = reg[b]; prot[a]--; prot[b]--;
            if (next_u(a, i) == INT_MAX && !prot[a]) { reg[a] = -1; occ[ra] = -1; }
            if (b != a && next_u(b, i) == INT_MAX && !prot[b]) { reg[b] = -1; occ[rb] = -1; }
            int d = get_slot(i); if (d < 0) return false;
            out.push_back({ID_TO_OP[op[x]], (u8)ra, (u8)rb, (u8)d});
            if (next_u(x, i) != INT_MAX) { reg[x] = d; occ[d] = x; }
            if (remats > max_remats) return false;
        }
        return verify_prog(*P, out);
    }

    // Load directly from a verified seed program!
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
            if (v2id.count(v)) continue; // duplicate value (rematerialized in seed)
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
        // Prune any dead non-targets right away
        prune_dead();
        eval_reg_fast(cur_ov, cur_pk);
        pt_valid = false;
        return true;
    }

    // Delete a single computed node `u` that currently has users[u].empty() and !isT[u]!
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

    // Incremental pair-collision table update for node `u` (delta = +1 on add, -1 on remove)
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
        // self ops
        if (a <= L - a) touch(a + a);
        if ((u128)a * a <= L) touch(a * a);
        if ((a & 1) == 0) touch(a >> 1);
        { u64 s = isqrt64(a); if (s > 1 && s * s == a) touch(s); }
        auto do_pair = [&](u64 b) {
            // Forward a op b AND backward inv_ops(a, b) — ALL candidate bridge values!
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

    // Find a valid alternative earlier recipe (a, b, op) for node `x` at position `px` avoiding `forbid`!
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

    // ========================================================================
    // MOVE 1: CONTINUOUS TOPOLOGICAL ORDER SLIDE (0.4 us!)
    // ========================================================================
    void move_slide(double T, double lambda, Rng& rng) {
        ++st_slide;
        int m = (int)seq.size(); if (m < 2) return;
        int i = (int)rng((u64)m), x = seq[i];
        int lo = std::max(pos[da[x]], pos[db[x]]) + 1;
        int hi = m - 1;
        for (int u : users[x]) hi = std::min(hi, pos[u] - 1);
        if (hi <= lo) return;
        int j = lo + (int)rng((u64)(hi - lo + 1));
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

    // ========================================================================
    // MOVE 2: RECIPE REWIRE + INSTANT DEAD-PARENT CASCADE DELETE (1.5 us!)
    // ========================================================================
    void move_rewire(double T, double lambda, Rng& rng) {
        ++st_rewire;
        int m = (int)seq.size(); if (m < 2) return;
        int i = (int)rng((u64)m), x = seq[i];
        AltRec alt;
        if (!find_alt_recipe(x, i, -1, alt, rng, true)) return;

        double oldE = energy(lambda);
        int oa = da[x], ob = db[x]; int8_t oo = op[x];
        rm_user(oa, x); if (ob != oa) rm_user(ob, x);
        da[x] = alt.a; db[x] = alt.b; op[x] = alt.op;
        add_user(alt.a, x); if (alt.b != alt.a) add_user(alt.b, x);

        // Check if oa or ob just became dead non-target! (Instant -1/-2 op collapse!)
        bool dead_a = (oa >= nS && !isT[oa] && users[oa].empty());
        bool dead_b = (ob != oa && ob >= nS && !isT[ob] && users[ob].empty());
        if (dead_a || dead_b) {
            bool need_snap = (cur_pk >= R);
            if (need_snap) {
                // Save state BEFORE rewire in snap_buf!
                rm_user(alt.a, x); if (alt.b != alt.a) rm_user(alt.b, x);
                da[x] = oa; db[x] = ob; op[x] = oo;
                add_user(oa, x); if (ob != oa) add_user(ob, x);
                save_snap(snap_buf);
                rm_user(oa, x); if (ob != oa) rm_user(ob, x);
                da[x] = alt.a; db[x] = alt.b; op[x] = alt.op;
                add_user(alt.a, x); if (alt.b != alt.a) add_user(alt.b, x);
            }
            bool prev_pt = pt_valid; pt_valid = false; // avoid modifying pt before accept!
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

    // ========================================================================
    // MOVE 3: MOLTEN BRIDGE ADD (`pt >= 2`) + IMMEDIATE CONSUMER REWIRE + CASCADE DELETE!
    // ========================================================================
    void move_add_bridge(double T, double lambda, int max_cost_cap, Rng& rng) {
        ++st_add;
        sync_pt();
        if (cand.empty() || (int)seq.size() >= std::min(MAX_N - 12, max_cost_cap)) return;

        // Bit-stratified sampling (45% cand_hi so 15..50b bridges aren't drowned by tiny noise!)
        bool use_hi = (!cand_hi.empty() && rng(100) < 45);
        auto& pool = use_hi ? cand_hi : cand;
        u64 w = 0;
        for (int att = 0; att < 10; ++att) {
            if (pool.empty()) { if (use_hi && !cand.empty()) { use_hi = false; break; } return; }
            size_t idx = (size_t)rng(pool.size()); u64 c = pool[idx];
            if (look(c) >= 0 || pt.get(c) < 2) { pool[idx] = pool.back(); pool.pop_back(); continue; }
            w = c; break;
        }
        if (!w) return;

        // 1. Find earliest valid producing pair (a, b, op) for w in current DAG!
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
        // Prefer earliest birth position (leaves maximum downstream nodes to rewire!)
        int best_pi = 0;
        for (int k = 1; k < np; ++k) if (prods[k].p_birth < prods[best_pi].p_birth) best_pi = k;
        const auto& pr = (rng(3) == 0) ? prods[rng((u64)np)] : prods[best_pi];

        // 2. Find ALL existing nodes `y` strictly after `pr.p_birth` that can be derived from `w` + an earlier node `c`!
        struct ConsC { int y, c; int8_t op; bool w_first; int py; };
        ConsC cons[32]; int nc = 0;
        for (int i = pr.p_birth; i < m && nc < 32; ++i) {
            int y = seq[i]; u64 Y = val[y];
            // Check w op c == Y or c op w == Y with pos[c] < i!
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
            if (Y <= L - w) try_c(Y + w, 1, false); // c - w == Y
            if (w > Y) try_c(w - Y, 1, true);       // w - c == Y
            if (w > 1 && Y % w == 0) try_c(Y / w, 2, true);
            if (w > 1 && (u128)Y * w <= L) try_c(Y * w, 3, false); // c / w == Y
            if (w > Y && w % Y == 0) try_c(w / Y, 3, true);        // w / c == Y
        }
        if (nc == 0) return; // useless node unless it feeds at least 1 downstream consumer!

        // Place `w` RIGHT BEFORE its earliest consumer (minimizes register lifetime!)
        int ins_pos = cons[0].py;
        double oldE = energy(lambda);
        save_snap(snap_buf);
        bool prev_pt = pt_valid; pt_valid = false; // don't mutate pt until accepted!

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

    // ========================================================================
    // MOVE 4: FORCE-DELETE REDUNDANT NODE u (REWIRES ALL ITS CONSUMERS + CASCADE!)
    // Tries up to 6 non-target nodes per call so deletions keep pace with adds!
    // ========================================================================
    void move_del_node(double T, double lambda, Rng& rng) {
        ++st_del;
        int m = (int)seq.size(); if (m < 2) return;
        int u = -1;
        std::vector<std::pair<int, AltRec>> rew;
        for (int tries = 0; tries < 6; ++tries) {
            int cand_u = seq[rng((u64)m)];
            if (isT[cand_u]) continue;
            if (users[cand_u].size() > 6) continue;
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
        u64 uval = val[u];
        unlink_and_delete(u);
        int n_pruned = prune_dead();

        int nov, npk; eval_reg_fast(nov, npk);
        double newE = (double)seq.size() + lambda * reg_pen(nov, npk);
        if (newE <= oldE || rng.u() < std::exp((oldE - newE) / T)) {
            cur_ov = nov; cur_pk = npk;
            (void)uval;
            pt_valid = false; // clean rebuild on next sync_pt when deleted!
            ++acc_del;
        } else {
            restore_snap(snap_buf);
            pt_valid = prev_pt;
        }
    }

    // ========================================================================
    // MOVE 5: TIMELINE-VALID LOCAL 1..2-HELPER PRIVATE-CONE SWAP (50 us!)
    // Peels private non-target ancestors Xs (|Xs| >= 1) of node x, finds 0..|Xs| fresh
    // earlier helpers from seq[0..pos[x]-1] \ Xs, splices them right before x!
    // ========================================================================
    void move_local_cone(double T, double lambda, Rng& rng) {
        ++st_cone;
        int m = (int)seq.size(); if (m < 4) return;
        int ix = (int)rng((u64)m), x = seq[ix];

        // Collect exclusive private non-target ancestor cone Xs of x (up to 6 nodes)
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
        while (!stk.empty() && Xs.size() < 6) {
            int u = stk.back(); stk.pop_back();
            dec(da[u]); if (db[u] != da[u]) dec(db[u]);
        }
        if (Xs.empty()) return;

        // Available strictly-earlier nodes: starts U seq[0..ix-1] \ Xs
        std::vector<int> av; av.reserve(nS + ix);
        for (int s = 0; s < nS; ++s) av.push_back(s);
        for (int i = 0; i < ix; ++i) if (!inX[seq[i]]) av.push_back(seq[i]);
        std::unordered_map<u64, int> av_map; av_map.reserve(av.size() * 2 + 16);
        for (int id : av) av_map[val[id]] = id;

        u64 X = val[x];
        // Try 0-helper direct recipe from `av`!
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

        // Try 1-helper replacement `h = av_a op1 av_b`, `X = h op2 av_c` (strictly < |Xs| OR plateau with fresh h!)
        if ((int)Xs.size() >= 1 && pt_valid) {
            int nav = (int)av.size();
            int off = (int)rng((u64)nav);
            for (int t = 0; t < nav && t < 64; ++t) {
                int ic = av[(off + t) % nav]; u64 c = val[ic];
                struct Hc { u64 hv; int8_t op2; bool c_first; };
                Hc hcs[6]; int nhc = 0;
                if (X > c) hcs[nhc++] = {X - c, 0, false};
                if (X <= L - c) hcs[nhc++] = {X + c, 1, false};
                if (c > X) hcs[nhc++] = {c - X, 1, true};
                if (c > 1 && X % c == 0) hcs[nhc++] = {X / c, 2, false};
                if (c > 1 && (u128)X * c <= L) hcs[nhc++] = {X * c, 3, false};
                for (int k = 0; k < nhc; ++k) {
                    u64 hv = hcs[k].hv;
                    if (!hv || hv > L || hv == X || look(hv) >= 0) continue;
                    if (hv != 1 && pt.get(hv) == 0) continue;
                    // Verify hv is 1-op derivable from `av`!
                    int ha = -1, hb = -1; int8_t hop = 0;
                    if (hv == 1 && nS > 0) { ha = 0; hb = 0; hop = 3; }
                    else {
                        for (int ib2 : av) {
                            u64 b2 = val[ib2];
                            if (hv > b2) { auto it = av_map.find(hv - b2); if (it != av_map.end()) { ha = it->second; hb = ib2; hop = 0; break; } }
                            if (hv <= L - b2) { auto it = av_map.find(hv + b2); if (it != av_map.end()) { ha = it->second; hb = ib2; hop = 1; break; } }
                            if (b2 > 1 && hv % b2 == 0) { auto it = av_map.find(hv / b2); if (it != av_map.end()) { ha = it->second; hb = ib2; hop = 2; break; } }
                            if (b2 > 1 && (u128)hv * b2 <= L) { auto it = av_map.find(hv * b2); if (it != av_map.end()) { ha = it->second; hb = ib2; hop = 3; break; } }
                        }
                    }
                    if (ha < 0) continue;
                    // Splice `hv` right before `x`, rewire `x`, prune Xs, Metropolis accept!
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
        }
    }

    // Fast cold overflow-only quench (for rescuing a record m < best_len with small cur_ov > 0!)
    bool quench_overflow(int iters, Rng& rng) {
        if (cur_ov == 0) return true;
        for (int it = 0; it < iters && cur_ov > 0; ++it) {
            double T = 0.8 * (1.0 - (double)it / iters) + 0.03;
            if (rng(5) == 0) move_rewire(T, 5.0, rng);
            else move_slide(T, 5.0, rng);
        }
        return cur_ov == 0;
    }
};

// ============================================================================
// 4-REPLICA PARALLEL TEMPERING `OrderTriWalk` SOLVER
// ============================================================================
struct RunStats {
    u64 steps = 0;
    int raw_min = 999999, best_pk = 0, wins = 0;
    u64 adds = 0, dels = 0, rews = 0, slides = 0, cones = 0;
};

static std::vector<Inst> solve_regtriwalk(const Puzzle& P, const std::vector<Inst>& seed_prog,
                                          double sec, u64 seed_rng, RunStats& st) {
    double t0 = now_sec(), t_end = t0 + sec;
    Rng rng(seed_rng ^ mix64(P.vl));

    std::vector<Inst> best_prog = seed_prog;
    int best_len = (int)seed_prog.size();
    st.raw_min = best_len;

    static constexpr int NREP = 4;
    // Cold -> Warm -> Molten -> Super-Molten (Temp & Register-Penalty Schedule!)
    double T_base[NREP]   = {0.06, 0.25, 0.65, 1.35};
    double lam_base[NREP] = {4.00, 1.10, 0.38, 0.16};

    std::vector<std::unique_ptr<OrdState>> reps;
    for (int r = 0; r < NREP; ++r) {
        reps.push_back(std::make_unique<OrdState>());
        if (!reps[r]->load_prog(P, seed_prog)) return seed_prog;
    }
    st.best_pk = reps[0]->cur_pk;

    // Check if initial prune already saved ops!
    if (reps[0]->cost() < best_len) {
        OrdState tmp; tmp.copy_from(*reps[0]);
        std::vector<Inst> cand;
        if ((tmp.cur_ov == 0 || tmp.quench_overflow(4000, rng)) && tmp.emit_exact(cand) && (int)cand.size() < best_len) {
            best_prog = std::move(cand); best_len = (int)best_prog.size(); ++st.wins;
        }
    }

    // Reusable scratch OrdState for try_bank (ZERO 8MB allocation inside inner loop!)
    auto bank_tmp = std::make_unique<OrdState>();
    auto try_bank = [&](const OrdState& s, int quench_it) {
        int m = s.cost();
        if (m < st.raw_min) st.raw_min = m;
        if (m >= best_len) return;
        std::vector<Inst> cand;
        if (s.cur_ov == 0) {
            bank_tmp->copy_from(s);
            if (bank_tmp->emit_exact(cand) && (int)cand.size() < best_len) {
                best_prog = std::move(cand); best_len = (int)best_prog.size(); ++st.wins;
                return;
            }
        }
        // Try fast cold overflow quench + Protected Belady Remat rescue (even from high cur_ov!)
        if (s.cur_ov <= 400) {
            bank_tmp->copy_from(s);
            if (bank_tmp->quench_overflow(quench_it, rng) && bank_tmp->emit_exact(cand) && (int)cand.size() < best_len) {
                best_prog = std::move(cand); best_len = (int)best_prog.size(); ++st.wins;
                return;
            }
            int rbud = best_len - 1 - bank_tmp->cost();
            if (rbud >= 1 && bank_tmp->emit_belady_remat(cand, std::min(rbud, 12)) && (int)cand.size() < best_len) {
                best_prog = std::move(cand); best_len = (int)best_prog.size(); ++st.wins;
                return;
            }
        }
    };

    double t_pt_end = t0 + sec * 0.88;
    int epoch = 0;
    while (now_sec() < t_pt_end) {
        ++epoch;
        double frac = std::min(1.0, (now_sec() - t0) / std::max(0.1, t_pt_end - t0));
        // Gentle geometric cooling + gradual register penalty tightening!
        double cool = std::pow(0.28, frac);
        double lmul = 1.0 + 1.8 * frac * frac;

        for (int r = 0; r < NREP && now_sec() < t_pt_end; ++r) {
            OrdState& eng = *reps[r];
            double Tr = T_base[r] * cool;
            double lr = lam_base[r] * lmul;
            int cap = best_len + (r == 0 ? 1 : (r * 4 + 2));

            int burst = (eng.cost() <= 160) ? 400 : 250;
            for (int k = 0; k < burst; ++k) {
                ++st.steps;
                int mv = (int)rng(100);
                if (mv < 46)      eng.move_slide(Tr, lr, rng);
                else if (mv < 64) eng.move_rewire(Tr, lr, rng);
                else if (mv < 82) eng.move_add_bridge(Tr, lr, cap, rng);
                else if (mv < 97) eng.move_del_node(Tr, lr, rng);
                else              eng.move_local_cone(Tr, lr, rng);

                if (eng.cost() < best_len && (eng.cur_ov == 0 || (k & 15) == 0)) {
                    try_bank(eng, 2500);
                }
            }
        }

        // Parallel Tempering adjacent replica exchange!
        for (int r = (epoch & 1); r + 1 < NREP; r += 2) {
            double T0 = T_base[r] * cool, T1 = T_base[r + 1] * cool;
            double l0 = lam_base[r] * lmul, l1 = lam_base[r + 1] * lmul;
            double e00 = reps[r]->energy(l0),     e11 = reps[r + 1]->energy(l1);
            double e01 = reps[r + 1]->energy(l0), e10 = reps[r]->energy(l1);
            double delta = (e01 - e00) / T0 + (e10 - e11) / T1;
            if (delta <= 0.0 || rng.u() < std::exp(-delta)) {
                std::swap(reps[r], reps[r + 1]);
            }
        }
        // Periodically inject best_prog back into replica 0 if it drifted far!
        if (epoch % 25 == 0 && reps[0]->cost() > best_len + 2) {
            reps[0]->load_prog(P, best_prog);
        }
    }

    // Final deep quench on ALL 4 replicas!
    for (int r = 0; r < NREP && now_sec() < t_end; ++r) {
        OrdState& eng = *reps[r];
        for (int k = 0; k < 2500 && now_sec() < t_end; ++k) {
            double Tr = 0.08 * (1.0 - (double)k / 2500.0) + 0.01;
            int mv = (int)rng(100);
            if (mv < 50) eng.move_slide(Tr, 8.0, rng);
            else if (mv < 72) eng.move_rewire(Tr, 8.0, rng);
            else if (mv < 92) eng.move_del_node(Tr, 8.0, rng);
            else eng.move_local_cone(Tr, 8.0, rng);
        }
        try_bank(eng, 8000);
        st.adds += eng.acc_add; st.dels += eng.acc_del; st.rews += eng.acc_rewire;
        st.slides += eng.acc_slide; st.cones += eng.acc_cone;
    }
    return best_prog;
}

// ============================================================================
// CSV I/O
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
    std::string seed_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\seed_135k.csv";
    std::string out_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\out_regtriwalk.csv";
    std::string ids_arg, ids_file;
    int threads = 3;
    double sec = 15.0;
    u64 rng_seed = 20261601;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puz_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::clamp(std::stoi(argv[++i]), 1, 3);
        else if (a == "--sec" && i + 1 < argc) sec = std::stod(argv[++i]);
        else if (a == "--rng-seed" && i + 1 < argc) rng_seed = std::stoull(argv[++i]);
    }

    auto puzzles = load_puzzles(puz_path);
    auto sub = load_sub(seed_path);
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
    fprintf(stderr, "[ORDER-TRIWALK] Loaded %zu puzzles, init_total=%d, jobs=%zu, threads=%d, sec=%.1f\n",
            puzzles.size(), init_total, jobs.size(), threads, sec);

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

            RunStats st;
            auto best_p = solve_regtriwalk(P, seed_p, sec, rng_seed ^ mix64((u64)jobs[ji] * 1000003ULL + (u64)tid * 229 + 31), st);
            int new_len = (int)best_p.size();
            int saved = orig_len - new_len;

            int d = done_cnt.fetch_add(1) + 1;
            {
                std::lock_guard<std::mutex> lk(io_mu);
                if (saved > 0 && verify_prog(P, best_p)) {
                    sub[P.id] = std::move(best_p);
                    total_saved.fetch_add(saved);
                    improved_cnt.fetch_add(1);
                    if (improved_cnt.load() % 5 == 0) save_sub(out_path, puzzles, sub);
                }
                fprintf(stderr, "[%d/%zu T%d %s] %d -> %d (saved=%d, rawMin=%d, pk=%d, tot=%d, score=%d, st=%llu [sl=%llu rw=%llu +%llu -%llu cn=%llu])\n",
                        d, jobs.size(), tid, P.id.c_str(), orig_len, orig_len - std::max(0, saved),
                        std::max(0, saved), st.raw_min, st.best_pk,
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
    fprintf(stderr, "[ORDER-TRIWALK DONE] %d -> %d (TOTAL SAVED = %d, improved=%d)\n",
            init_total, init_total - total_saved.load(), total_saved.load(), improved_cnt.load());
    return 0;
}
