// 100% CLEAN-ROOM REMAT CRUSHER: ULTRA-DEEP 48-REG SCHEDULER (400K OVERFLOW-SA + WIDTH-3072 BEAM + MULTI-RECIPE BELADY REMAT)
// Takes any valid program containing duplicate/rematerialized instructions (`uniq < len`),
// extracts its exact minimal unique value set V, and crushes its register peak down to <= 48
// (with 0 remats via 400k overflow-SA & wide forward beam, OR strictly fewer remats via multi-recipe Belady remat)!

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
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u8   = uint8_t;
using u32  = uint32_t;
using u64  = uint64_t;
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
struct Puzzle { std::string id; std::vector<u64> starts, targets; u64 vl = 0; int regs = 48; };
static inline int op_to_id(char c) { return c == '+' ? 0 : c == '-' ? 1 : c == '*' ? 2 : 3; }
static constexpr char ID_TO_OP[4] = {'+', '-', '*', '/'};
static inline u64 eval_op(int op, u64 a, u64 b, u64 L) {
    if (op == 0) return (a <= L - b) ? (a + b) : 0;
    if (op == 1) return (a > b) ? (a - b) : 0;
    if (op == 2) return (a && b && a <= L / b) ? (a * b) : 0;
    if (b == 0 || a % b != 0) return 0;
    u64 q = a / b; return (q >= 1 && q <= L) ? q : 0;
}
static bool verify_prog(const Puzzle& P, const std::vector<Inst>& prog, std::vector<u64>* vals_out = nullptr) {
    u64 R[64] = {}; u8 def[64] = {};
    for (size_t i = 0; i < P.starts.size(); ++i) { R[i] = P.starts[i]; def[i] = 1; }
    std::unordered_set<u64> seen(P.starts.begin(), P.starts.end());
    if (vals_out) vals_out->clear();
    for (const auto& ins : prog) {
        if (ins.i >= P.regs || ins.j >= P.regs || ins.k >= P.regs || !def[ins.i] || !def[ins.j]) return false;
        u64 v = eval_op(op_to_id(ins.op), R[ins.i], R[ins.j], P.vl);
        if (!v) return false;
        R[ins.k] = v; def[ins.k] = 1; seen.insert(v);
        if (vals_out) vals_out->push_back(v);
    }
    for (u64 t : P.targets) if (!seen.count(t)) return false;
    return true;
}

struct Rec { int a, b; int8_t op; };
struct ValueDAG {
    int nS = 0, n = 0; u64 L = 0;
    std::vector<u64> val; std::unordered_map<u64, int> idx;
    std::vector<Rec> recs; std::vector<int> owner;
    std::vector<std::vector<int>> uses, rec_of;
    void build(const Puzzle& P, const std::vector<u64>& V) {
        L = P.vl; val.clear(); idx.clear(); idx.reserve(V.size() * 2 + 32);
        for (u64 s : P.starts) if (!idx.count(s)) { idx[s] = (int)val.size(); val.push_back(s); }
        nS = (int)val.size();
        for (u64 v : V) if (!idx.count(v)) { idx[v] = (int)val.size(); val.push_back(v); }
        n = (int)val.size();
        recs.clear(); owner.clear(); uses.assign(n, {}); rec_of.assign(n, {});
        auto add = [&](int k, int a, int b, int op) {
            if (k < nS || k == a || k == b) return;
            int id = (int)recs.size(); recs.push_back({a, b, (int8_t)op}); owner.push_back(k);
            rec_of[k].push_back(id); uses[a].push_back(id); if (b != a) uses[b].push_back(id);
        };
        for (int i = 0; i < n; ++i) {
            u64 a = val[i];
            for (int j = i; j < n; ++j) {
                u64 b = val[j];
                auto chk = [&](u64 w, int x, int y, int o) { auto it = idx.find(w); if (it != idx.end()) add(it->second, x, y, o); };
                if (a <= L - b) chk(a + b, i, j, 0);
                if (a > b) chk(a - b, i, j, 1); else if (b > a) chk(b - a, j, i, 1);
                if ((u128)a * b <= L) chk(a * b, i, j, 2);
                if (a >= b) { if (a % b == 0) chk(a / b, i, j, 3); } else if (b % a == 0) chk(b / a, j, i, 3);
            }
        }
    }
};

struct UltraSched {
    const Puzzle& P;
    ValueDAG A;
    std::vector<int> seq, da, db, op, lastU, idxOf, die;
    std::vector<std::vector<int>> users;
    explicit UltraSched(const Puzzle& p) : P(p) {}

    bool random_support(Rng& rng) {
        int n = A.n;
        std::vector<u8> known(n, 0);
        std::vector<int> sup(n, -1), cnt(A.recs.size()), q;
        for (size_t r = 0; r < A.recs.size(); ++r) cnt[r] = (A.recs[r].a == A.recs[r].b) ? 1 : 2;
        for (int i = 0; i < A.nS; ++i) { known[i] = 1; q.push_back(i); }
        size_t h = 0; int c = A.nS;
        while (h < q.size()) {
            size_t j = h + (size_t)rng(q.size() - h); std::swap(q[h], q[j]);
            int u = q[h++];
            for (int rid : A.uses[u]) if (--cnt[rid] == 0) {
                int v = A.owner[rid];
                if (!known[v]) { known[v] = 1; sup[v] = rid; q.push_back(v); ++c; }
            }
        }
        if (c != n) return false;
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0);
        for (int v = A.nS; v < n; ++v) { const Rec& r = A.recs[sup[v]]; da[v] = r.a; db[v] = r.b; op[v] = r.op; }
        return true;
    }

    inline int eval_ov_pk(int& pk_out) {
        int n = (int)seq.size(); if ((int)die.size() < n + 1) die.assign(n + 1, 0);
        std::fill(lastU.begin(), lastU.end(), -1);
        for (int i = 0; i < n; ++i) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        std::fill(die.begin(), die.begin() + n + 1, 0);
        int cur = 0, ov = 0, pk = 0;
        for (int s = 0; s < A.nS; ++s) if (lastU[s] >= 0) { ++cur; die[lastU[s]]++; }
        pk = cur;
        for (int i = 0; i < n; ++i) {
            int x = seq[i]; int need = cur - die[i] + 1;
            if (need > pk) pk = need;
            if (need > P.regs) ov += need - P.regs;
            cur -= die[i]; if (lastU[x] > i) { ++cur; die[lastU[x]]++; }
        }
        pk_out = pk;
        return ov;
    }

    // Build initial seq from seed_prog's exact order + recipes!
    bool init_from_template(const std::vector<Inst>& seed_prog) {
        int n = A.n; lastU.assign(n, -1);
        u64 reg[64] = {}; for (size_t k = 0; k < P.starts.size(); ++k) reg[k] = P.starts[k];
        std::vector<double> prio(n, 1e18);
        std::vector<int> oa(n, -1), ob(n, -1), oo(n, -1);
        for (int i = 0; i < A.nS; ++i) prio[i] = -1.0;
        for (size_t t = 0; t < seed_prog.size(); ++t) {
            const auto& ins = seed_prog[t];
            u64 a = reg[ins.i], b = reg[ins.j], r = eval_op(op_to_id(ins.op), a, b, P.vl);
            reg[ins.k] = r;
            auto it = A.idx.find(r); if (it == A.idx.end()) continue;
            int k = it->second; if (k < A.nS || prio[k] < 1e17) continue;
            prio[k] = (double)t;
            auto ia = A.idx.find(a), ib = A.idx.find(b);
            if (ia != A.idx.end() && ib != A.idx.end() && ia->second != k && ib->second != k) {
                oa[k] = ia->second; ob[k] = ib->second; oo[k] = op_to_id(ins.op);
            }
        }
        std::vector<int> cnt(A.recs.size());
        for (size_t r = 0; r < A.recs.size(); ++r) cnt[r] = (A.recs[r].a == A.recs[r].b) ? 1 : 2;
        std::vector<u8> done(n, 0), inq(n, 0);
        using PD = std::pair<double, int>;
        std::priority_queue<PD, std::vector<PD>, std::greater<PD>> pq;
        auto fin = [&](int u) {
            done[u] = 1;
            for (int rid : A.uses[u]) if (--cnt[rid] == 0) {
                int w = A.owner[rid]; if (!done[w] && !inq[w]) { inq[w] = 1; pq.push({prio[w], w}); }
            }
        };
        for (int i = 0; i < A.nS; ++i) fin(i);
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0); seq.clear();
        while (!pq.empty()) {
            int v = pq.top().second; pq.pop(); if (done[v]) continue;
            if (oa[v] >= 0 && done[oa[v]] && done[ob[v]]) { da[v] = oa[v]; db[v] = ob[v]; op[v] = oo[v]; }
            else {
                int br = -1; double bk = -1e18;
                for (int rid : A.rec_of[v]) {
                    const Rec& r = A.recs[rid]; if (!done[r.a] || !done[r.b]) continue;
                    double k = std::max(prio[r.a], prio[r.b]); if (br < 0 || k > bk) { bk = k; br = rid; }
                }
                if (br < 0) return false;
                da[v] = A.recs[br].a; db[v] = A.recs[br].b; op[v] = A.recs[br].op;
            }
            seq.push_back(v); fin(v);
        }
        return (int)seq.size() == n - A.nS;
    }

    bool list_init(double noise, Rng& rng) {
        int n = A.n; lastU.assign(n, -1);
        if (!random_support(rng)) return false;
        std::vector<int> rem(n, 0), need(n, 0); users.assign(n, {});
        for (int v = A.nS; v < n; ++v) {
            rem[da[v]]++; users[da[v]].push_back(v);
            if (db[v] != da[v]) { rem[db[v]]++; users[db[v]].push_back(v); }
            need[v] = (da[v] == db[v]) ? 1 : 2;
        }
        std::vector<int> ready;
        for (int s = 0; s < A.nS; ++s) for (int u : users[s]) if (--need[u] == 0) ready.push_back(u);
        seq.clear();
        while (!ready.empty()) {
            int bi = 0; double bs = -1e18;
            for (int i = 0; i < (int)ready.size(); ++i) {
                int v = ready[i];
                double s = (rem[da[v]] == 1 ? 1.0 : 0.0) + (db[v] != da[v] && rem[db[v]] == 1 ? 1.0 : 0.0) + (users[v].empty() ? 1.0 : 0.0) + noise * rng.u();
                if (s > bs) { bs = s; bi = i; }
            }
            int v = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
            seq.push_back(v); rem[da[v]]--; if (db[v] != da[v]) rem[db[v]]--;
            for (int u : users[v]) if (--need[u] == 0) ready.push_back(u);
        }
        return (int)seq.size() == n - A.nS;
    }

    // Ultra-deep Overflow+Peak SA (400,000 iters = ~120ms!)
    int anneal_deep(int iters, Rng& rng, std::vector<int>& best_seq, std::vector<int>& best_da,
                    std::vector<int>& best_db, std::vector<int>& best_op) {
        int n = (int)seq.size();
        int pk = 0; int cur_ov = eval_ov_pk(pk);
        auto score_fn = [&](int ov, int p) -> double { int ex = std::max(0, p - P.regs); return (double)ov + 4.0 * ex * ex; };
        double curE = score_fn(cur_ov, pk), bestE = curE;
        int best_ov = cur_ov;
        best_seq = seq; best_da = da; best_db = db; best_op = op;
        if (cur_ov == 0) return 0;

        idxOf.assign(A.n, -1); for (int i = 0; i < n; ++i) idxOf[seq[i]] = i;
        users.assign(A.n, {});
        for (int x : seq) { users[da[x]].push_back(x); if (db[x] != da[x]) users[db[x]].push_back(x); }
        auto rm_u = [&](int p, int x) { auto& v = users[p]; for (size_t i = 0; i < v.size(); ++i) if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; } };

        for (int it = 0; it < iters; ++it) {
            double frac = (double)it / iters;
            double T = 3.5 * std::pow(0.015, frac);
            int i = (int)rng((u64)n), x = seq[i];
            if (rng(5) == 0) {
                auto& R = A.rec_of[x]; if (R.size() < 2) continue;
                const Rec& r = A.recs[R[rng(R.size())]];
                if (idxOf[r.a] >= i || idxOf[r.b] >= i || (r.a == da[x] && r.b == db[x] && r.op == op[x])) continue;
                int oa = da[x], ob = db[x], oo = op[x]; da[x] = r.a; db[x] = r.b; op[x] = r.op;
                int npk = 0; int nov = eval_ov_pk(npk); double nE = score_fn(nov, npk);
                if (nE <= curE || rng.u() < std::exp((curE - nE) / T)) {
                    curE = nE; cur_ov = nov;
                    rm_u(oa, x); if (ob != oa) rm_u(ob, x);
                    users[r.a].push_back(x); if (r.b != r.a) users[r.b].push_back(x);
                    if (nE < bestE) { bestE = nE; best_ov = nov; best_seq = seq; best_da = da; best_db = db; best_op = op; }
                    if (nov == 0) return 0;
                } else { da[x] = oa; db[x] = ob; op[x] = oo; }
                continue;
            }
            int lo = std::max(idxOf[da[x]], idxOf[db[x]]) + 1, hi = n - 1;
            for (int u : users[x]) hi = std::min(hi, idxOf[u] - 1);
            if (hi <= lo) continue;
            int j = lo + (int)rng((u64)(hi - lo + 1)); if (j == i) continue;
            auto mv = [&](int f, int t) { if (f < t) std::rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1); else std::rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1); };
            mv(i, j);
            int npk = 0; int nov = eval_ov_pk(npk); double nE = score_fn(nov, npk);
            if (nE <= curE || rng.u() < std::exp((curE - nE) / T)) {
                curE = nE; cur_ov = nov;
                for (int k = std::min(i, j); k <= std::max(i, j); ++k) idxOf[seq[k]] = k;
                if (nE < bestE) { bestE = nE; best_ov = nov; best_seq = seq; best_da = da; best_db = db; best_op = op; }
                if (nov == 0) return 0;
            } else mv(j, i);
        }
        seq = best_seq; da = best_da; db = best_db; op = best_op;
        return best_ov;
    }

    // Wide Forward Beam (allows up to `slack` registers over P.regs if exact <=P.regs beam fails, then feeds SA/Belady!)
    bool forward_beam(int width, int slack, Rng& rng, bool use_cur_support = false) {
        int n = A.n; lastU.assign(n, -1);
        if (!use_cur_support && !random_support(rng)) return false;
        int W = (n + 63) / 64;
        std::vector<u64> cons((size_t)n * W, 0); std::vector<u8> hasC(n, 0);
        for (int v = A.nS; v < n; ++v) for (int u : {da[v], db[v]}) { cons[(size_t)u * W + (v >> 6)] |= 1ULL << (v & 63); hasC[u] = 1; }
        std::vector<u64> zob(n); for (auto& z : zob) z = rng.next();
        struct St { int live; u64 h; };
        std::vector<St> curS(1); std::vector<u64> curD(W, 0);
        int live0 = 0; for (int s = 0; s < A.nS; ++s) { curD[s >> 6] |= 1ULL << (s & 63); if (hasC[s]) ++live0; }
        curS[0] = {live0, 0};
        std::vector<std::vector<std::pair<int, int>>> par;
        int m = n - A.nS;
        struct Cand { double key; int si, v, live; u64 h; };
        std::vector<Cand> cand; std::vector<St> nS; std::vector<u64> nD;
        for (int step = 0; step < m; ++step) {
            cand.clear();
            for (int si = 0; si < (int)curS.size(); ++si) {
                const u64* d = &curD[(size_t)si * W];
                for (int v = A.nS; v < n; ++v) {
                    if ((d[v >> 6] >> (v & 63)) & 1) continue;
                    if (!((d[da[v] >> 6] >> (da[v] & 63)) & 1) || !((d[db[v] >> 6] >> (db[v] & 63)) & 1)) continue;
                    int dying = 0;
                    for (int u : {da[v], db[v]}) {
                        const u64* c = &cons[(size_t)u * W]; bool alive = false;
                        for (int w = 0; w < W && !alive; ++w) { u64 rest = c[w] & ~d[w]; if (w == (v >> 6)) rest &= ~(1ULL << (v & 63)); if (rest) alive = true; }
                        if (!alive) ++dying; if (da[v] == db[v]) break;
                    }
                    int need = curS[si].live - dying + 1;
                    if (need > P.regs + slack) continue;
                    int nl = curS[si].live - dying + (hasC[v] ? 1 : 0);
                    cand.push_back({nl + (need > P.regs ? 3.0 * (need - P.regs) : 0.0) + 0.30 * rng.u(), si, v, nl, curS[si].h ^ zob[v]});
                }
            }
            if (cand.empty()) return false;
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b){ return a.key < b.key; });
            nS.clear(); nD.clear(); par.emplace_back();
            std::unordered_set<u64> seenH; seenH.reserve(width * 2 + 16);
            for (const auto& c : cand) {
                if ((int)nS.size() >= width) break;
                if (!seenH.insert(c.h).second) continue;
                nS.push_back({c.live, c.h});
                size_t base = nD.size();
                nD.insert(nD.end(), curD.begin() + (size_t)c.si * W, curD.begin() + (size_t)(c.si + 1) * W);
                nD[base + (c.v >> 6)] |= 1ULL << (c.v & 63);
                par.back().push_back({c.si, c.v});
            }
            curS.swap(nS); curD.swap(nD);
        }
        seq.assign(m, -1); int idx = 0;
        for (int step = m - 1; step >= 0; --step) { seq[step] = par[step][idx].second; idx = par[step][idx].first; }
        return true;
    }

    bool emit_exact(std::vector<Inst>& out) {
        int n = (int)seq.size(); std::fill(lastU.begin(), lastU.end(), -1);
        for (int i = 0; i < n; ++i) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        std::vector<int> reg(A.n, -1), occ(P.regs, -1);
        for (size_t k = 0; k < P.starts.size(); ++k) {
            auto it = A.idx.find(P.starts[k]);
            if (it != A.idx.end() && reg[it->second] < 0 && lastU[it->second] >= 0) { reg[it->second] = (int)k; occ[k] = it->second; }
        }
        out.clear(); out.reserve(n);
        for (int i = 0; i < n; ++i) {
            int x = seq[i], a = da[x], b = db[x], r1 = reg[a], r2 = reg[b];
            if (r1 < 0 || r2 < 0) return false;
            if (lastU[a] == i) occ[r1] = -1;
            if (lastU[b] == i) occ[r2] = -1;
            int d = -1; for (int r = 0; r < P.regs; ++r) if (occ[r] < 0) { d = r; break; }
            if (d < 0) return false;
            out.push_back({ID_TO_OP[op[x]], (u8)r1, (u8)r2, (u8)d});
            reg[x] = d; if (lastU[x] > i) occ[d] = x;
        }
        return verify_prog(P, out);
    }

    // Multi-Recipe Protected Belady Rematerialization with Randomized Eviction Tie-Break!
    bool emit_belady_multi(std::vector<Inst>& out, int max_remats, int evict_mode, Rng& rng) {
        if (max_remats <= 0) return false;
        int n = (int)seq.size();
        std::vector<std::vector<int>> use_pos(A.n);
        for (int i = 0; i < n; ++i) { int x = seq[i]; use_pos[da[x]].push_back(i); if (db[x] != da[x]) use_pos[db[x]].push_back(i); }
        std::vector<int> reg(A.n, -1), occ(P.regs, -1), prot(A.n, 0);
        for (size_t k = 0; k < P.starts.size(); ++k) {
            auto it = A.idx.find(P.starts[k]);
            if (it != A.idx.end() && reg[it->second] < 0 && !use_pos[it->second].empty()) { reg[it->second] = (int)k; occ[k] = it->second; }
        }
        auto next_u = [&](int v, int st) -> int { auto& up = use_pos[v]; auto it = std::upper_bound(up.begin(), up.end(), st); return it == up.end() ? INT_MAX : *it; };
        auto remat_cost_est = [&](int v) -> int {
            int best = 3;
            for (int rid : A.rec_of[v]) {
                const Rec& r = A.recs[rid]; if (r.a == v || r.b == v) continue;
                int miss = (reg[r.a] < 0 ? 1 : 0) + (r.b != r.a && reg[r.b] < 0 ? 1 : 0);
                if (miss < best) { best = miss; if (!best) break; }
            }
            return best;
        };
        int remats = 0; out.clear(); out.reserve(n + max_remats);
        auto get_slot = [&](int st) -> int {
            for (int r = 0; r < P.regs; ++r) if (occ[r] < 0) return r;
            for (int r = 0; r < P.regs; ++r) { int v = occ[r]; if (v >= 0 && !prot[v] && next_u(v, st) == INT_MAX) { reg[v] = -1; occ[r] = -1; return r; } }
            int br = -1; double bs = -1e18;
            for (int r = 0; r < P.regs; ++r) {
                int v = occ[r]; if (v < A.nS || prot[v]) continue;
                int nu = next_u(v, st); if (nu == INT_MAX) return r;
                int rc = remat_cost_est(v);
                double sc = (double)nu - rc * (evict_mode == 0 ? 400.0 : (evict_mode == 1 ? 100.0 : 900.0)) + (evict_mode >= 2 ? 25.0 * rng.u() : 0.0);
                if (sc > bs) { bs = sc; br = r; }
            }
            if (br >= 0) { reg[occ[br]] = -1; occ[br] = -1; }
            return br;
        };
        std::function<bool(int, int, int)> ensure = [&](int v, int st, int dep) -> bool {
            if (reg[v] >= 0) return true;
            if (v < A.nS || dep > 4 || remats >= max_remats) return false;
            int brid = -1, bm = 99;
            for (int rid : A.rec_of[v]) {
                const Rec& r = A.recs[rid]; if (r.a == v || r.b == v) continue;
                int m = (reg[r.a] < 0 ? 1 : 0) + (r.b != r.a && reg[r.b] < 0 ? 1 : 0);
                if (m < bm) { bm = m; brid = rid; if (!m) break; }
            }
            if (brid < 0) return false;
            const Rec& rc = A.recs[brid];
            if (!ensure(rc.a, st, dep + 1)) return false;
            prot[rc.a]++;
            if (!ensure(rc.b, st, dep + 1)) { prot[rc.a]--; return false; }
            prot[rc.b]++;
            int d = get_slot(st);
            if (d < 0) { prot[rc.a]--; prot[rc.b]--; return false; }
            out.push_back({ID_TO_OP[rc.op], (u8)reg[rc.a], (u8)reg[rc.b], (u8)d});
            ++remats; prot[rc.a]--; prot[rc.b]--; reg[v] = d; occ[d] = v;
            return true;
        };
        for (int i = 0; i < n; ++i) {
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
        return verify_prog(P, out);
    }
};

// CSV I/O
static std::vector<u64> parse_u64_list(const std::string& s) {
    std::vector<u64> out; u64 cur = 0; bool in = false;
    for (char c : s) { if (c >= '0' && c <= '9') { cur = cur * 10 + (u64)(c - '0'); in = true; } else if (in) { out.push_back(cur); cur = 0; in = false; } }
    if (in) out.push_back(cur); return out;
}
static std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> cols; std::string cur; bool q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') { if (q && i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; ++i; } else q = !q; }
        else if (c == ',' && !q) { cols.push_back(cur); cur.clear(); }
        else if (c != '\r' && c != '\n') cur += c;
    }
    cols.push_back(cur); return cols;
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
        if (i >= n) break; char op = s[i++]; int nums[3] = {0, 0, 0};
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
        s += "[\""; s += prog[i].op; s += "\","; s += std::to_string((int)prog[i].i); s += ",";
        s += std::to_string((int)prog[i].j); s += ","; s += std::to_string((int)prog[i].k); s += "]";
    }
    s += "]"; return s;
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
            out << P.id << ",\""; for (char c : s) { if (c == '"') out << "\"\""; else out << c; } out << "\"\n";
        }
    }
    std::remove(path.c_str()); std::rename(tmp.c_str(), path.c_str());
}

int main(int argc, char** argv) {
    std::string puz_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv";
    std::string seed_path = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\harvest_remat_v3.csv";
    std::string out_path  = "D:\\tri-model-blitz\\03-santa-2026-elf-calc\\sota_strike\\santa_neon_cleanroom_grandmaster\\crushed_remats.csv";
    std::string ids_arg;
    int threads = 3;
    double sec = 25.0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed" && i + 1 < argc) seed_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::clamp(std::stoi(argv[++i]), 1, 3);
        else if (a == "--sec" && i + 1 < argc) sec = std::stod(argv[++i]);
    }
    auto puzzles = load_puzzles(puz_path);
    auto sub = load_sub(seed_path);
    std::unordered_map<std::string, int> id2i;
    for (int i = 0; i < (int)puzzles.size(); ++i) id2i[puzzles[i].id] = i;
    std::vector<int> jobs;
    std::stringstream ss(ids_arg); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty() && id2i.count(tok)) jobs.push_back(id2i[tok]);

    int init_tot = 0; for (const auto& P : puzzles) init_tot += (int)sub[P.id].size();
    fprintf(stderr, "[REMAT-CRUSHER] init_total=%d, jobs=%zu, threads=%d, sec=%.1f\n", init_tot, jobs.size(), threads, sec);

    std::atomic<size_t> nj{0}; std::atomic<int> tot_sav{0}, done{0};
    std::mutex mu;
    auto worker = [&](int tid) {
        while (true) {
            size_t ji = nj.fetch_add(1); if (ji >= jobs.size()) break;
            const auto& P = puzzles[jobs[ji]];
            std::vector<Inst> best_p;
            { std::lock_guard<std::mutex> lk(mu); best_p = sub[P.id]; }
            int orig = (int)best_p.size(), best_len = orig;
            std::vector<u64> vals; verify_prog(P, best_p, &vals);
            std::unordered_set<u64> sset(P.starts.begin(), P.starts.end());
            std::vector<u64> uniq_V;
            for (u64 v : vals) if (sset.insert(v).second) uniq_V.push_back(v);
            int uniq_sz = (int)uniq_V.size();
            int best_ov = 999999;

            Rng rng(20262001ULL ^ mix64((u64)jobs[ji] * 1000003ULL + (u64)tid * 97));
            UltraSched S(P); S.A.build(P, uniq_V);
            double t0 = now_sec();

            auto try_emit = [&]() {
                int pk = 0; int ov = S.eval_ov_pk(pk);
                if (ov < best_ov) best_ov = ov;
                std::vector<Inst> cand;
                if (ov == 0 && S.emit_exact(cand) && (int)cand.size() < best_len) {
                    best_len = (int)cand.size(); best_p = std::move(cand);
                    return true;
                }
                int rbud = best_len - 1 - uniq_sz;
                for (int em = 0; em < 6 && rbud >= 1; ++em) {
                    if (S.emit_belady_multi(cand, rbud, em, rng) && (int)cand.size() < best_len) {
                        best_len = (int)cand.size(); best_p = std::move(cand);
                        rbud = best_len - 1 - uniq_sz;
                    }
                }
                return best_len == uniq_sz;
            };

            std::vector<int> bseq, bda, bdb, bop;
            // 1. Template init + 400k SA!
            if (S.init_from_template(best_p)) {
                S.anneal_deep(400000, rng, bseq, bda, bdb, bop);
                try_emit();
                // Also run wide beam on template's improved support DAG!
                for (int sl : {0, 1, 2}) {
                    if (best_len == uniq_sz || now_sec() - t0 > sec) break;
                    if (S.forward_beam(1024, sl, rng, true)) {
                        S.anneal_deep(150000, rng, bseq, bda, bdb, bop);
                        try_emit();
                    }
                }
            }
            // 2. Multi-start randomized support + wide beam (512, 1536, 3072) + 300k SA!
            int round = 0;
            while (best_len > uniq_sz && now_sec() - t0 < sec) {
                ++round;
                if (round % 3 == 0) {
                    int w = (round <= 6) ? 1024 : 2560;
                    int sl = (round % 6 == 0) ? 0 : 2;
                    if (S.forward_beam(w, sl, rng, false)) {
                        S.anneal_deep(250000, rng, bseq, bda, bdb, bop);
                        try_emit();
                    }
                } else {
                    if (S.list_init(0.45, rng)) {
                        S.anneal_deep(350000, rng, bseq, bda, bdb, bop);
                        try_emit();
                    }
                }
            }

            int sav = orig - best_len;
            int d = done.fetch_add(1) + 1;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (sav > 0 && verify_prog(P, best_p)) { sub[P.id] = std::move(best_p); tot_sav.fetch_add(sav); }
                fprintf(stderr, "[%d/%zu T%d %s] %d -> %d (uniq=%d, saved=%d, best_ov=%d, tot=%d, score=%d)\n",
                        d, jobs.size(), tid, P.id.c_str(), orig, best_len, uniq_sz, std::max(0, sav), best_ov,
                        tot_sav.load(), init_tot - tot_sav.load());
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) ts.emplace_back(worker, t);
    for (auto& t : ts) t.join();
    save_sub(out_path, puzzles, sub);
    fprintf(stderr, "[REMAT-CRUSHER DONE] %d -> %d (TOTAL SAVED = %d)\n", init_tot, init_tot - tot_sav.load(), tot_sav.load());
    return 0;
}
