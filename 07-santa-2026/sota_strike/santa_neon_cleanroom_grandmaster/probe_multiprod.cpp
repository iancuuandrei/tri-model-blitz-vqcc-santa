// 100% Clean-Room Multi-Product Modulo Beam (F0^2, F0^3, F0*F1, F0^4) 46-Register Constructor!
// Tests if 32 random 60-bit targets (scored_0744) & 50-bit targets (scored_0941) can be solved in 6-8 ops/target!
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8  = uint8_t;
using u128 = unsigned __int128;

enum : u8 { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3 };

struct Rng {
    u64 s;
    explicit Rng(u64 x = 123456789ULL) : s(x ? x : 1ULL) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u32 next_u32(u32 m) { return (u32)(((u128)next() * m) >> 64); }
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

struct Inst { u8 op, i, j, k; };
struct Puzzle {
    std::string id;
    std::vector<u64> starts, targets;
    u64 vl = 0;
    int regs = 48;
};

static bool verify_prog(const Puzzle& p, const std::vector<Inst>& prog) {
    u64 R[64] = {}; bool def[64] = {};
    std::unordered_set<u64> seen;
    for (size_t i = 0; i < p.starts.size(); ++i) { R[i] = p.starts[i]; def[i] = true; seen.insert(R[i]); }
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

struct FlatMap {
    std::vector<u64> keys;
    std::vector<u32> vals;
    u64 mask = 0;
    void init(size_t cap_pow2) { keys.assign(cap_pow2, 0); vals.assign(cap_pow2, 0); mask = cap_pow2 - 1; }
    void clear() { std::fill(keys.begin(), keys.end(), 0); }
    static inline u64 h64(u64 x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    inline bool insert_if_absent(u64 k, u32 v) {
        u64 idx = h64(k) & mask;
        while (true) {
            u64 ck = keys[idx];
            if (ck == 0) { keys[idx] = k; vals[idx] = v; return true; }
            if (ck == k) return false;
            idx = (idx + 1) & mask;
        }
    }
    inline int find(u64 k) const {
        u64 idx = h64(k) & mask;
        while (true) {
            u64 ck = keys[idx];
            if (ck == 0) return -1;
            if (ck == k) return (int)vals[idx];
            idx = (idx + 1) & mask;
        }
    }
};

struct Node2 { u64 val; u32 pa, pb; u8 op, dep; };

struct ModEntry {
    u64 M;
    u32 d[3]; // indices into tbl.nodes!
    u8 nd;    // 1, 2, or 3 factors
    u8 cost;  // cost of computing factors + multiplications = sum(dep(d_i)) + nd
};

struct TableF012 {
    std::vector<Node2> nodes;
    FlatMap hmap;
    std::vector<ModEntry> mods; // F0, F1, F0*F0, F0*F0*F0, F0*F1!
    int n0 = 0, n1 = 0, n2 = 0;

    TableF012() { hmap.init(1 << 20); nodes.reserve(500000); mods.reserve(100000); }

    void build(const std::vector<std::pair<u64, int>>& reg_vals, u64 vl, int max_f2 = 300000) {
        hmap.clear(); nodes.clear(); mods.clear();
        for (auto [v, r] : reg_vals) {
            if (!v || v > vl) continue;
            u32 idx = (u32)nodes.size();
            if (hmap.insert_if_absent(v, idx)) nodes.push_back({v, (u32)r, 0, 0, 0});
        }
        n0 = (int)nodes.size();
        for (int i = 0; i < n0; ++i) {
            u64 a = nodes[i].val;
            for (int j = i; j < n0; ++j) {
                u64 b = nodes[j].val;
                auto add1 = [&](u64 v, u8 op, u32 ia, u32 ib) {
                    if (!v || v > vl) return;
                    u32 idx = (u32)nodes.size();
                    if (hmap.insert_if_absent(v, idx)) nodes.push_back({v, ia, ib, op, 1});
                };
                if (a <= vl - b) add1(a + b, OP_ADD, i, j);
                if (a > b) add1(a - b, OP_SUB, i, j);
                else if (b > a) add1(b - a, OP_SUB, j, i);
                if (a > 1 && b > 1 && a <= vl / b) add1(a * b, OP_MUL, i, j);
                if (b > 1 && a % b == 0 && a > b) add1(a / b, OP_DIV, i, j);
                if (a > 1 && b % a == 0 && b > a) add1(b / a, OP_DIV, j, i);
                if (a == b && a > 1) add1(1, OP_DIV, i, j);
            }
        }
        n1 = (int)nodes.size();
        for (int i = n0; i < n1 && (int)nodes.size() < n1 + max_f2; ++i) {
            u64 a = nodes[i].val;
            for (int j = 0; j < n0 && (int)nodes.size() < n1 + max_f2; ++j) {
                u64 b = nodes[j].val;
                auto add2 = [&](u64 v, u8 op, u32 ia, u32 ib) {
                    if (!v || v > vl) return;
                    u32 idx = (u32)nodes.size();
                    if (hmap.insert_if_absent(v, idx)) nodes.push_back({v, ia, ib, op, 2});
                };
                if (a <= vl - b) add2(a + b, OP_ADD, i, j);
                if (a > b) add2(a - b, OP_SUB, i, j);
                else if (b > a) add2(b - a, OP_SUB, j, i);
                if (a > 1 && b > 1 && a <= vl / b) add2(a * b, OP_MUL, i, j);
                if (b > 1 && a % b == 0 && a > b) add2(a / b, OP_DIV, i, j);
                if (a > 1 && b % a == 0 && b > a) add2(b / a, OP_DIV, j, i);
            }
        }
        n2 = (int)nodes.size();

        // Build Moduli list M:
        // Collect small/medium F0 values (2 <= v <= 2^28) for products!
        std::vector<u32> f0m;
        for (int i = 0; i < n0; ++i) if (nodes[i].val >= 3 && nodes[i].val <= (1ULL << 28)) f0m.push_back((u32)i);
        // 1) Single F0 (cost=1)
        for (u32 i : f0m) mods.push_back({nodes[i].val, {i, 0, 0}, 1, 1});
        // 2) Single F1 (cost=2, val >= 16 and <= 2^36)
        for (int i = n0; i < n1; ++i) {
            u64 v = nodes[i].val;
            if (v >= 16 && v <= (1ULL << 38)) mods.push_back({v, {(u32)i, 0, 0}, 1, 2});
        }
        // 3) Pairs F0 * F0 (cost=2, up to 2^44)
        for (size_t a = 0; a < f0m.size(); ++a) {
            u64 va = nodes[f0m[a]].val;
            for (size_t b = a; b < f0m.size(); ++b) {
                u64 vb = nodes[f0m[b]].val;
                if ((u128)va * vb > vl) continue;
                u64 p = va * vb;
                if (p >= 64 && p <= (1ULL << 46)) mods.push_back({p, {f0m[a], f0m[b], 0}, 2, 2});
            }
        }
        // 4) Triples F0 * F0 * F0 (cost=3, between 2^18 and 2^48!)
        for (size_t a = 0; a < f0m.size(); ++a) {
            u64 va = nodes[f0m[a]].val;
            if (va > (1ULL << 20)) continue;
            for (size_t b = a; b < f0m.size(); ++b) {
                u64 vb = nodes[f0m[b]].val;
                if (vb > (1ULL << 20) || (u128)va * vb > (1ULL << 36)) continue;
                u64 p2 = va * vb;
                for (size_t c = b; c < f0m.size(); ++c) {
                    u64 vc = nodes[f0m[c]].val;
                    if (vc > (1ULL << 20) || (u128)p2 * vc > vl) continue;
                    u64 p3 = p2 * vc;
                    if (p3 >= (1ULL << 18) && p3 <= (1ULL << 48)) mods.push_back({p3, {f0m[a], f0m[b], f0m[c]}, 3, 3});
                }
            }
        }
        // 5) Mixed pairs F0 * F1 (cost=3, between 2^18 and 2^46, capped at 35,000 diverse!)
        int step_f1 = std::max(1, (n1 - n0) / 1200);
        for (int i = n0; i < n1; i += step_f1) {
            u64 v1 = nodes[i].val;
            if (v1 < 128 || v1 > (1ULL << 28)) continue;
            for (u32 j : f0m) {
                u64 v0 = nodes[j].val;
                if (v0 < 16 || v0 > (1ULL << 22)) continue;
                if ((u128)v1 * v0 > vl) continue;
                u64 p = v1 * v0;
                if (p >= (1ULL << 18) && p <= (1ULL << 46)) mods.push_back({p, {j, (u32)i, 0}, 2, 3});
            }
        }
    }

    void emit_into(u32 idx, int dest_reg, std::vector<Inst>& out) const {
        const Node2& nd = nodes[idx];
        if (nd.dep == 0) return;
        if (nd.dep == 1) { out.push_back({nd.op, (u8)nodes[nd.pa].pa, (u8)nodes[nd.pb].pa, (u8)dest_reg}); return; }
        if (nodes[nd.pa].dep == 1) {
            emit_into(nd.pa, dest_reg, out);
            out.push_back({nd.op, (u8)dest_reg, (u8)nodes[nd.pb].pa, (u8)dest_reg});
        } else {
            emit_into(nd.pb, dest_reg, out);
            out.push_back({nd.op, (u8)nodes[nd.pa].pa, (u8)dest_reg, (u8)dest_reg});
        }
    }
};

struct Plan { int cost = 999; std::vector<Inst> insts; };

// Fast finish for small/medium q (<= 38 bits) into s0 using s0, s1!
static Plan finish_q(const TableF012& tbl, u64 q, u64 vl, int s0, int s1, int max_cost) {
    Plan best; best.cost = max_cost + 1;
    const auto& nds = tbl.nodes;
    int hit = tbl.hmap.find(q);
    if (hit >= 0 && nds[hit].dep < best.cost) {
        best.cost = nds[hit].dep;
        tbl.emit_into((u32)hit, s0, best.insts);
        return best;
    }
    if (best.cost <= 2) return best;

    auto try_1op = [&](u32 ia, u32 ib, u8 op) {
        int c = nds[ia].dep + nds[ib].dep + 1;
        if (c >= best.cost) return;
        std::vector<Inst> ops; ops.reserve(c);
        int ra = (nds[ia].dep == 0) ? (int)nds[ia].pa : s0;
        if (nds[ia].dep > 0) tbl.emit_into(ia, s0, ops);
        int rb;
        if (ib == ia) rb = ra;
        else if (nds[ib].dep == 0) rb = (int)nds[ib].pa;
        else { rb = (ra == s0) ? s1 : s0; tbl.emit_into(ib, rb, ops); }
        ops.push_back({op, (u8)ra, (u8)rb, (u8)s0});
        best.cost = (int)ops.size(); best.insts = std::move(ops);
    };

    // q = a op b (a in F0, b in F012 -> <= 3 ops; a in F1, b in F012 -> <= 4 ops!)
    int alim = (best.cost <= 4) ? tbl.n0 : tbl.n1;
    for (int i = 0; i < alim; ++i) {
        u64 a = nds[i].val;
        if (nds[i].dep + 1 >= best.cost) continue;
        auto chk = [&](u64 need, u8 op, bool af) {
            int j = tbl.hmap.find(need);
            if (j >= 0) { if (af) try_1op((u32)i, (u32)j, op); else try_1op((u32)j, (u32)i, op); }
        };
        if (q > a) chk(q - a, OP_ADD, true);
        if (q <= vl - a) chk(q + a, OP_SUB, false);
        if (a > q) chk(a - q, OP_SUB, true);
        if (a > 1 && q % a == 0) chk(q / a, OP_MUL, true);
        if (a > 1 && (u128)q * a <= vl) chk(q * a, OP_DIV, false);
    }
    if (best.cost <= 3) return best;

    // q = q2 * d +- r (d in F0, r in F0, q2 in F012 -> <= 4 ops! or d in F0, r in F1, q2 in F01 -> <= 4 ops!)
    for (int id = 0; id < tbl.n0; ++id) {
        u64 d = nds[id].val; if (d < 3 || d >= q) continue;
        u64 q0 = q / d, r0 = q % d;
        auto chk_qr = [&](u64 qq, u64 rr, u8 op_r) {
            int iq = tbl.hmap.find(qq); if (iq < 0) return;
            int ir = (rr == 0) ? -2 : tbl.hmap.find(rr);
            if (rr != 0 && ir < 0) return;
            int c = nds[iq].dep + 1 + (rr == 0 ? 0 : nds[ir].dep + 1);
            if (c >= best.cost) return;
            std::vector<Inst> ops; ops.reserve(c);
            int rq = (nds[iq].dep == 0) ? (int)nds[iq].pa : s0;
            if (nds[iq].dep > 0) tbl.emit_into((u32)iq, s0, ops);
            ops.push_back({OP_MUL, (u8)rq, (u8)nds[id].pa, (u8)s0});
            if (rr != 0) {
                int rreg = (nds[ir].dep == 0) ? (int)nds[ir].pa : s1;
                if (nds[ir].dep > 0) tbl.emit_into((u32)ir, s1, ops);
                ops.push_back({op_r, (u8)s0, (u8)rreg, (u8)s0});
            }
            best.cost = (int)ops.size(); best.insts = std::move(ops);
        };
        chk_qr(q0, r0, OP_ADD);
        if (r0 != 0 && (u128)(q0 + 1) * d <= vl) chk_qr(q0 + 1, d - r0, OP_SUB);
    }
    return best;
}

// Multi-Product Modulo Beam for ANY target T (up to 60 bits!) in <= 2 scratch regs!
static Plan solve_multiprod(const TableF012& tbl, u64 T, u64 vl, int s0, int s1, int max_cost) {
    Plan best = finish_q(tbl, T, vl, s0, s1, std::min(max_cost, 4));
    if (best.cost <= std::min(max_cost, 4)) return best;
    best.cost = max_cost + 1; best.insts.clear();

    const auto& nds = tbl.nodes;
    // Candidate partial states: X = T (or X = |T - L| for top 4 closest L in F0!)
    struct Root { u64 X; int base_c; int L_idx; u8 op_L; bool L_first; };
    std::vector<Root> roots;
    roots.push_back({T, 0, -1, 0, false});
    {
        std::vector<std::pair<u64, int>> near;
        for (int i = 0; i < tbl.n0; ++i) {
            u64 L = nds[i].val; if (L == T) continue;
            u64 diff = (L > T) ? (L - T) : (T - L);
            if (diff < (T >> 1)) near.push_back({diff, i});
        }
        std::sort(near.begin(), near.end());
        for (int k = 0; k < std::min<int>((int)near.size(), 4); ++k) {
            int i = near[k].second; u64 L = nds[i].val;
            roots.push_back({near[k].first, 1, i, (u8)(L > T ? OP_SUB : OP_ADD), L > T});
        }
    }

    // Beam layer 1: for each root X, scan ALL ModEntry M = d1[*d2[*d3]]!
    struct BState {
        u64 q;
        int cost; // ops spent AFTER computing q (all multiplications + remainder + root shift)
        double score;
        int root_idx;
        int mod_idx;
        int r_idx; // -1 if r == 0
        u8 op_r;
    };
    std::vector<BState> cands; cands.reserve(4096);

    // Check ops simulate cleanly to T before accepting!
    auto check_ops_valid = [&](const std::vector<Inst>& ops) -> bool {
        u64 Rv[64] = {}; bool Dv[64] = {};
        for (int i = 0; i < tbl.n0; ++i) { Rv[nds[i].pa] = nds[i].val; Dv[nds[i].pa] = true; }
        u64 last = 0;
        for (const auto& ins : ops) {
            if (!Dv[ins.i] || !Dv[ins.j]) return false;
            u64 v = eval_op(ins.op, Rv[ins.i], Rv[ins.j], vl);
            if (!v || v > vl) return false;
            Rv[ins.k] = v; Dv[ins.k] = true; last = v;
        }
        return last == T;
    };
    auto emit_state = [&](const BState& st, const Plan& pq) {
        int tot = pq.cost + st.cost;
        if (tot >= best.cost) return;
        std::vector<Inst> ops = pq.insts;
        int cur_r = s0;
        if (pq.cost == 0) {
            int iq = tbl.hmap.find(st.q);
            if (iq < 0 || nds[iq].dep != 0) return;
            cur_r = (int)nds[iq].pa;
        }
        const ModEntry& me = tbl.mods[st.mod_idx];
        for (int k = 0; k < me.nd; ++k) {
            u32 di = me.d[k];
            int rd = (nds[di].dep == 0) ? (int)nds[di].pa : s1;
            if (nds[di].dep > 0) tbl.emit_into(di, s1, ops);
            ops.push_back({OP_MUL, (u8)cur_r, (u8)rd, (u8)s0});
            cur_r = s0;
        }
        if (st.r_idx >= 0) {
            int rr = (nds[st.r_idx].dep == 0) ? (int)nds[st.r_idx].pa : s1;
            if (nds[st.r_idx].dep > 0) tbl.emit_into((u32)st.r_idx, s1, ops);
            ops.push_back({st.op_r, (u8)cur_r, (u8)rr, (u8)s0});
            cur_r = s0;
        }
        const Root& rt = roots[st.root_idx];
        if (rt.L_idx >= 0) {
            int rL = (int)nds[rt.L_idx].pa;
            if (rt.L_first) ops.push_back({rt.op_L, (u8)rL, (u8)cur_r, (u8)s0});
            else            ops.push_back({rt.op_L, (u8)cur_r, (u8)rL, (u8)s0});
        }
        if ((int)ops.size() < best.cost && check_ops_valid(ops)) {
            best.cost = (int)ops.size();
            best.insts = std::move(ops);
        }
    };

    for (int ri = 0; ri < (int)roots.size(); ++ri) {
        u64 X = roots[ri].X; int bc = roots[ri].base_c;
        if (bc + 2 >= best.cost) continue;
        // Also check direct finish_q on X if ri > 0
        if (ri > 0) {
            Plan sub = finish_q(tbl, X, vl, s0, s1, best.cost - 2);
            if (sub.cost <= best.cost - 2 && sub.cost + 1 < best.cost) {
                int rL = (int)nds[roots[ri].L_idx].pa;
                int rx = (sub.cost == 0) ? (int)nds[tbl.hmap.find(X)].pa : s0;
                if (roots[ri].L_first) sub.insts.push_back({roots[ri].op_L, (u8)rL, (u8)rx, (u8)s0});
                else                   sub.insts.push_back({roots[ri].op_L, (u8)rx, (u8)rL, (u8)s0});
                if (check_ops_valid(sub.insts)) { best.cost = (int)sub.insts.size(); best.insts = std::move(sub.insts); }
            }
        }
        for (int mi = 0; mi < (int)tbl.mods.size(); ++mi) {
            const ModEntry& me = tbl.mods[mi];
            u64 M = me.M;
            if (M >= X) continue;
            int mc = bc + me.cost;
            if (mc >= best.cost) continue;
            u64 q0 = X / M, r0 = X % M;
            auto consider = [&](u64 q, u64 r, u8 op_r) {
                int r_idx = -1, rc = 0;
                if (r != 0) {
                    r_idx = tbl.hmap.find(r);
                    if (r_idx < 0) return;
                    rc = nds[r_idx].dep + 1;
                }
                int sc_c = mc + rc;
                if (sc_c >= best.cost) return;
                int iq = tbl.hmap.find(q);
                if (iq >= 0 && sc_c + nds[iq].dep < best.cost) {
                    Plan pq; pq.cost = nds[iq].dep; tbl.emit_into((u32)iq, s0, pq.insts);
                    BState st{q, sc_c, 0.0, ri, mi, r_idx, op_r};
                    emit_state(st, pq);
                    return;
                }
                if (sc_c + 2 >= best.cost) return;
                double sc = (double)sc_c + 0.135 * std::log2((double)q + 1.0);
                cands.push_back({q, sc_c, sc, ri, mi, r_idx, op_r});
            };
            consider(q0, r0, OP_ADD);
            if (r0 != 0 && (u128)(q0 + 1) * M <= vl) consider(q0 + 1, M - r0, OP_SUB);
        }
    }

    // Sort best layer-1 candidates, deduplicate by q, and try finish_q + 2nd-level mod-div!
    std::sort(cands.begin(), cands.end(), [](const BState& a, const BState& b) { return a.score < b.score; });
    std::unordered_set<u64> seen_q;
    int tried = 0;
    for (const auto& st : cands) {
        if (st.cost + 2 >= best.cost) continue;
        if (!seen_q.insert(st.q).second) continue;
        int rem = best.cost - 1 - st.cost;
        Plan pq = finish_q(tbl, st.q, vl, s0, s1, std::min(rem, 4));
        if (pq.cost <= rem) {
            emit_state(st, pq);
        } else if (tried < 32 && st.q > (1ULL << 16) && rem >= 4) {
            // 2nd level mod-div on st.q using F0 and F0*F0!
            for (int mi = 0; mi < (int)tbl.mods.size() && tbl.mods[mi].cost <= 2; ++mi) {
                const ModEntry& me = tbl.mods[mi];
                u64 M = me.M; if (M >= st.q) continue;
                int mc2 = me.cost;
                if (mc2 + 1 >= rem) continue;
                u64 q0 = st.q / M, r0 = st.q % M;
                auto chk2 = [&](u64 q2, u64 r2, u8 op2) {
                    int r2i = -1, r2c = 0;
                    if (r2 != 0) { r2i = tbl.hmap.find(r2); if (r2i < 0) return; r2c = nds[r2i].dep + 1; }
                    int rem2 = best.cost - 1 - st.cost - mc2 - r2c;
                    if (rem2 < 0) return;
                    Plan p2 = finish_q(tbl, q2, vl, s0, s1, std::min(rem2, 3));
                    if (p2.cost <= rem2) {
                        std::vector<Inst> ops = std::move(p2.insts);
                        int cur_r = (p2.cost == 0) ? (int)nds[tbl.hmap.find(q2)].pa : s0;
                        for (int k = 0; k < me.nd; ++k) {
                            u32 di = me.d[k];
                            int rd = (nds[di].dep == 0) ? (int)nds[di].pa : s1;
                            if (nds[di].dep > 0) tbl.emit_into(di, s1, ops);
                            ops.push_back({OP_MUL, (u8)cur_r, (u8)rd, (u8)s0});
                            cur_r = s0;
                        }
                        if (r2i >= 0) {
                            int rr = (nds[r2i].dep == 0) ? (int)nds[r2i].pa : s1;
                            if (nds[r2i].dep > 0) tbl.emit_into((u32)r2i, s1, ops);
                            ops.push_back({op2, (u8)cur_r, (u8)rr, (u8)s0});
                        }
                        Plan pq_full{(int)ops.size(), std::move(ops)};
                        emit_state(st, pq_full);
                    }
                };
                chk2(q0, r0, OP_ADD);
                if (r0 != 0 && (u128)(q0 + 1) * M <= vl) chk2(q0 + 1, M - r0, OP_SUB);
            }
        }
        if (++tried >= 120) break;
    }

    // Fallback recursive beam if still > max_cost (for small base at start!)
    if (best.cost > max_cost && !cands.empty()) {
        for (int k = 0; k < std::min<int>((int)cands.size(), 6); ++k) {
            const auto& st = cands[k];
            if (st.q >= T / 2) continue;
            int rem = best.cost - 1 - st.cost;
            if (rem < 2) continue;
            Plan pq = solve_multiprod(tbl, st.q, vl, s0, s1, rem);
            if (pq.cost <= rem) emit_state(st, pq);
        }
    }
    return best;
}

static std::vector<Inst> run_constructor(const Puzzle& P, int n_setup, u64 seed) {
    Rng rng(seed);
    int s0 = P.regs - 2, s1 = P.regs - 1;
    int max_base = P.regs - 2; // 46 live regs!
    std::vector<u64> R(P.regs, 0);
    std::vector<bool> def(P.regs, false);
    std::vector<Inst> prog;
    std::unordered_set<u64> live_set;
    std::unordered_set<u64> rem_t(P.targets.begin(), P.targets.end());
    int n_regs_used = 0;
    for (size_t i = 0; i < P.starts.size(); ++i) {
        R[i] = P.starts[i]; def[i] = true; live_set.insert(R[i]); rem_t.erase(R[i]);
        n_regs_used = (int)i + 1;
    }

    u64 max_t = *std::max_element(P.targets.begin(), P.targets.end());
    int max_bits = 64 - __builtin_clzll(max_t);
    int top_setup_bits = std::min(19, max_bits / 2);

    // Phase 1: Build `n_setup` diverse base values spanning 2..top_setup_bits (smooth + coprime mix!)
    for (int step = 0; step < n_setup && n_regs_used < max_base; ++step) {
        int want_bits = 2 + ((step * top_setup_bits) / std::max(1, n_setup));
        u64 best_v = 0; Inst best_ins = {0,0,0,0}; double best_sc = -1e9;
        for (int i = 0; i < n_regs_used; ++i) {
            for (int j = i; j < n_regs_used; ++j) {
                auto cand = [&](u8 op, int ia, int ib) {
                    u64 v = eval_op(op, R[ia], R[ib], P.vl);
                    if (!v || live_set.count(v)) return;
                    int b = 64 - __builtin_clzll(v);
                    double sc = -std::abs(b - want_bits) * 2.5 + (rng.next_u32(1000) * 0.002);
                    if (rem_t.count(v)) sc += 1000.0;
                    // Reward values that are coprime-diverse (not all multiples of same prime)
                    if (v & 1) sc += 0.25;
                    if (sc > best_sc) { best_sc = sc; best_v = v; best_ins = {op, (u8)ia, (u8)ib, (u8)n_regs_used}; }
                };
                cand(OP_ADD, i, j);
                if (R[i] > R[j]) cand(OP_SUB, i, j);
                else if (R[j] > R[i]) cand(OP_SUB, j, i);
                if (R[i] > 1 && R[j] > 1) cand(OP_MUL, i, j);
                if (R[j] > 1 && R[i] % R[j] == 0) cand(OP_DIV, i, j);
                if (R[i] > 1 && R[j] % R[i] == 0) cand(OP_DIV, j, i);
                if (i == j && R[i] > 1) cand(OP_DIV, i, j);
            }
        }
        if (!best_v) break;
        prog.push_back(best_ins);
        R[n_regs_used] = best_v; def[n_regs_used] = true;
        live_set.insert(best_v); rem_t.erase(best_v);
        ++n_regs_used;
    }

    TableF012 tbl;
    int t_idx = 0;
    std::vector<int> costs;
    while (!rem_t.empty()) {
        std::vector<std::pair<u64, int>> rvals;
        for (int r = 0; r < max_base; ++r) if (def[r]) rvals.push_back({R[r], r});
        tbl.build(rvals, P.vl, 260000);

        Plan best_p; best_p.cost = 999; u64 best_t = 0;
        std::vector<u64> todo(rem_t.begin(), rem_t.end());
        std::sort(todo.begin(), todo.end());
        for (u64 T : todo) {
            int cap = std::min(14, best_p.cost - 1);
            if (cap < 1) break;
            Plan p = solve_multiprod(tbl, T, P.vl, s0, s1, cap);
            if (p.cost <= cap && !p.insts.empty() && p.cost < best_p.cost) {
                best_p = std::move(p); best_t = T;
                if (best_p.cost <= 2) break;
            }
        }
        if (best_p.cost > 200) {
            std::cerr << "  [WARN] Failed on " << P.id << " rem=" << rem_t.size() << "\n";
            return {};
        }
        costs.push_back(best_p.cost);
        int dest = (n_regs_used < max_base) ? n_regs_used++ : (n_setup + (t_idx % std::max(1, max_base - n_setup)));
        if (!best_p.insts.empty()) {
            best_p.insts.back().k = (u8)dest;
            for (const auto& ins : best_p.insts) {
                u64 v = eval_op(ins.op, R[ins.i], R[ins.j], P.vl);
                R[ins.k] = v; def[ins.k] = true;
                rem_t.erase(v);
                prog.push_back(ins);
            }
        }
        live_set.insert(best_t);
        rem_t.erase(best_t);
        ++t_idx;
    }
    int sum_c = 0; for (int c : costs) sum_c += c;
    std::cout << "    [" << P.id << " setup=" << n_setup << "] total=" << prog.size()
              << " (setup=" << n_setup << " + targets=" << sum_c << ", avg=" << (double)sum_c / costs.size()
              << ", min=" << *std::min_element(costs.begin(), costs.end())
              << ", max=" << *std::max_element(costs.begin(), costs.end()) << ")\n" << std::flush;
    return prog;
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

int main() {
    std::string puz_path = "D:/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv";
    std::unordered_set<std::string> want = {"scored_0744", "scored_0941", "scored_0369", "scored_0182"};
    std::vector<Puzzle> puzs;
    std::ifstream f(puz_path);
    std::string line; std::getline(f, line);
    while (std::getline(f, line)) {
        auto c = parse_csv(line);
        if (c.size() >= 5 && want.count(c[0])) {
            Puzzle p; p.id = c[0]; p.starts = parse_arr(c[1]); p.targets = parse_arr(c[2]);
            p.vl = std::stoull(c[3]); p.regs = std::stoi(c[4]);
            puzs.push_back(std::move(p));
        }
    }
    for (const auto& P : puzs) {
        auto t0 = std::chrono::steady_clock::now();
        int best_len = 999999;
        for (int n_setup : {20, 30, 36}) {
            auto prog = run_constructor(P, n_setup, 1001 + n_setup * 31);
            if (!prog.empty() && verify_prog(P, prog)) {
                if ((int)prog.size() < best_len) best_len = (int)prog.size();
            } else if (!prog.empty()) {
                std::cout << "    [INVALID!] " << P.id << "\n";
            }
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "==> " << P.id << " BEST_MULTIPROD=" << best_len << " (" << el << "s)\n" << std::flush;
    }
    return 0;
}
