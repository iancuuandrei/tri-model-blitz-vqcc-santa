// remat.h - register-rematerializing scheduler for Santa 2026 value sets (opus55 clean-room construct run).
//
// A value set V (plus the starting values S) is normally turned into a program that computes every value exactly once,
// so its length is |V|. On puzzles at the 48-register wall a shorter set can be impossible to place that way.
// This scheduler allows a value to be computed again later ("recompute-1-to-save-N"): when the register file is full,
// a live value x whose next use is far away is dropped and recomputed right before that use from a recipe a op b whose
// operands stay live until then anyway. Each drop costs exactly one extra instruction, so the program has |V| + r
// instructions for r drops. The caller passes the largest acceptable r.
//
// Order: list schedule on a random support DAG, then an anneal that minimises the summed register overflow (moves inside
// dependency windows and recipe switches). Emission: Belady-style eviction among values that have a rematerialisable
// recipe whose operands are pinned until the recomputation. Every emitted program is replayed with exact rules.
#pragma once
#include <bits/stdc++.h>

namespace remat {
using namespace std;
typedef unsigned long long u64;
typedef unsigned __int128 u128;

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 88172645463325252ULL) : s(seed ? seed : 1) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (next() >> 11) * 0x1.0p-53; }
};

struct Op4 { char op; int a, b, d; };

static inline bool apply(char op, u64 a, u64 b, u64 L, u64& r) {
    switch (op) {
        case '+': { u128 s = (u128)a + b; if (s > L) return false; r = (u64)s; return r >= 1; }
        case '-': if (a <= b) return false; r = a - b; return r <= L;
        case '*': { u128 s = (u128)a * b; if (s > L || s == 0) return false; r = (u64)s; return true; }
        default: if (b == 0 || a % b) return false; r = a / b; return r >= 1 && r <= L;
    }
}

// exact replay: registers 0..R-1, starts in 0..k-1, every target must appear
static bool replayOK(const vector<u64>& S, const vector<u64>& T, u64 L, int R, const vector<Op4>& prog) {
    vector<u64> reg(R, 0); vector<char> def(R, 0); unordered_set<u64> seen;
    for (size_t k = 0; k < S.size(); k++) { reg[k] = S[k]; def[k] = 1; seen.insert(S[k]); }
    for (auto& I : prog) {
        if (I.a < 0 || I.b < 0 || I.d < 0 || I.a >= R || I.b >= R || I.d >= R || !def[I.a] || !def[I.b]) return false;
        u64 r; if (!apply(I.op, reg[I.a], reg[I.b], L, r)) return false;
        reg[I.d] = r; def[I.d] = 1; seen.insert(r);
    }
    for (u64 t : T) if (!seen.count(t)) return false;
    return true;
}

struct Rec { int a, b; char op; };

struct Sched {
    vector<u64> S, T; u64 L = 0; int R = 48; Rng rng;
    int nS = 0, n = 0;
    vector<u64> val; unordered_map<u64, int> idx;
    vector<Rec> recs; vector<int> owner; vector<vector<int>> recOf, usesR;
    // order state
    vector<int> seq, da, db; vector<char> op; vector<int> idxOf, lastU;
    vector<vector<int>> users;
    // stats
    long long nTry = 0, nOk = 0;

    Sched(const vector<u64>& s, const vector<u64>& t, u64 l, int r, u64 seed) : S(s), T(t), L(l), R(r), rng(seed) {}

    bool build(const vector<u64>& V) {
        val.clear(); idx.clear(); idx.reserve(2 * (S.size() + V.size()) + 16);
        for (u64 s : S) if (!idx.count(s)) { idx[s] = (int)val.size(); val.push_back(s); }
        nS = (int)val.size();
        for (u64 v : V) if (!idx.count(v)) { idx[v] = (int)val.size(); val.push_back(v); }
        n = (int)val.size();
        recs.clear(); owner.clear(); recOf.assign(n, {}); usesR.assign(n, {});
        auto add = [&](u64 r, int a, int b, char o) {
            auto it = idx.find(r); if (it == idx.end()) return; int k = it->second;
            if (k < nS || k == a || k == b) return;
            int id = (int)recs.size(); recs.push_back({a, b, o}); owner.push_back(k); recOf[k].push_back(id);
            usesR[a].push_back(id); if (b != a) usesR[b].push_back(id);
        };
        for (int i = 0; i < n; i++) for (int j = i; j < n; j++) {
            u64 a = val[i], b = val[j];
            if (a <= L - b) add(a + b, i, j, '+');
            if (a > b) add(a - b, i, j, '-'); else if (b > a) add(b - a, j, i, '-');
            if ((u128)a * b <= L) add(a * b, i, j, '*');
            if (a >= b) { if (a % b == 0) add(a / b, i, j, '/'); } else if (b % a == 0) add(b / a, j, i, '/');
        }
        // closure check from the starts
        vector<int> cnt(recs.size()); for (size_t r = 0; r < recs.size(); r++) cnt[r] = recs[r].a == recs[r].b ? 1 : 2;
        vector<char> kn(n, 0); vector<int> q; for (int i = 0; i < nS; i++) { kn[i] = 1; q.push_back(i); }
        for (size_t h = 0; h < q.size(); h++) for (int rid : usesR[q[h]]) if (--cnt[rid] == 0) { int v = owner[rid]; if (!kn[v]) { kn[v] = 1; q.push_back(v); } }
        if ((int)q.size() != n) return false;
        for (u64 t : T) if (!idx.count(t)) return false;
        return true;
    }
    // random support DAG + greedy list order (values that free registers first)
    bool listOrder(double noise) {
        vector<int> cnt(recs.size()); for (size_t r = 0; r < recs.size(); r++) cnt[r] = recs[r].a == recs[r].b ? 1 : 2;
        vector<int> sup(n, -1); vector<char> kn(n, 0); vector<int> q; for (int i = 0; i < nS; i++) { kn[i] = 1; q.push_back(i); }
        for (size_t h = 0; h < q.size(); h++) {
            size_t j = h + rng(q.size() - h); swap(q[h], q[j]); int u = q[h];
            for (int rid : usesR[u]) if (--cnt[rid] == 0) { int v = owner[rid]; if (!kn[v]) { kn[v] = 1; sup[v] = rid; q.push_back(v); } }
        }
        if ((int)q.size() != n) return false;
        da.assign(n, -1); db.assign(n, -1); op.assign(n, '+');
        for (int v = nS; v < n; v++) { const Rec& r = recs[sup[v]]; da[v] = r.a; db[v] = r.b; op[v] = r.op; }
        vector<int> rem(n, 0); users.assign(n, {});
        for (int v = nS; v < n; v++) { rem[da[v]]++; users[da[v]].push_back(v); if (db[v] != da[v]) { rem[db[v]]++; users[db[v]].push_back(v); } }
        vector<int> need(n, 0); for (int v = nS; v < n; v++) need[v] = da[v] == db[v] ? 1 : 2;
        vector<int> ready; for (int s = 0; s < nS; s++) for (int u : users[s]) if (--need[u] == 0) ready.push_back(u);
        seq.clear();
        while (!ready.empty()) {
            int bi = 0; double bs = -1e18;
            for (int i = 0; i < (int)ready.size(); i++) {
                int v = ready[i]; double s = 0;
                if (rem[da[v]] == 1) s += 1; if (db[v] != da[v] && rem[db[v]] == 1) s += 1; if (users[v].empty()) s += 1;
                s += noise * rng.u(); if (s > bs) { bs = s; bi = i; }
            }
            int v = ready[bi]; ready[bi] = ready.back(); ready.pop_back(); seq.push_back(v);
            rem[da[v]]--; if (db[v] != da[v]) rem[db[v]]--;
            for (int u : users[v]) if (--need[u] == 0) ready.push_back(u);
        }
        return (int)seq.size() == n - nS;
    }
    // order from a previous program (values in first-computation order), recipes as in the program when possible
    bool orderFrom(const vector<u64>& progVals) {
        vector<char> done(n, 0); for (int i = 0; i < nS; i++) done[i] = 1;
        da.assign(n, -1); db.assign(n, -1); op.assign(n, '+'); seq.clear();
        for (u64 x : progVals) {
            auto it = idx.find(x); if (it == idx.end()) continue; int v = it->second; if (done[v]) continue;
            int best = -1; for (int rid : recOf[v]) { const Rec& r = recs[rid]; if (done[r.a] && done[r.b]) { best = rid; break; } }
            if (best < 0) return false;
            da[v] = recs[best].a; db[v] = recs[best].b; op[v] = recs[best].op; done[v] = 1; seq.push_back(v);
        }
        return (int)seq.size() == n - nS;
    }
    // template order: values of a previous program keep their position as priority, new values go just before their
    // first consumer; a ready value takes the recipe whose operands were produced latest (short lifetimes)
    bool orderTemplate(const vector<u64>& progVals, double noise) {
        const double INF = 1e18; vector<double> prio(n, INF);
        for (int i = 0; i < nS; i++) prio[i] = -1;
        vector<char> isOld(n, 0);
        for (size_t t = 0; t < progVals.size(); t++) { auto it = idx.find(progVals[t]); if (it != idx.end() && it->second >= nS && !isOld[it->second]) { prio[it->second] = (double)t + noise * rng.u(); isOld[it->second] = 1; } }
        for (int round = 0; round < 10; round++) {
            bool ch = false;
            for (int v = nS; v < n; v++) { if (isOld[v]) continue; for (int rid : usesR[v]) { int w = owner[rid]; if (prio[w] < INF && prio[w] - 0.5 < prio[v]) { prio[v] = prio[w] - 0.5; ch = true; } } }
            if (!ch) break;
        }
        for (int v = nS; v < n; v++) if (prio[v] >= INF) prio[v] = 1e9 + v;
        vector<int> cnt(recs.size()); for (size_t r = 0; r < recs.size(); r++) cnt[r] = recs[r].a == recs[r].b ? 1 : 2;
        vector<char> done(n, 0), inq(n, 0);
        typedef pair<double, int> PD; priority_queue<PD, vector<PD>, greater<PD>> pq;
        auto finish = [&](int u) { done[u] = 1; for (int rid : usesR[u]) if (--cnt[rid] == 0) { int w = owner[rid]; if (!done[w] && !inq[w]) { inq[w] = 1; pq.push({prio[w], w}); } } };
        for (int i = 0; i < nS; i++) finish(i);
        da.assign(n, -1); db.assign(n, -1); op.assign(n, '+'); seq.clear();
        while (!pq.empty()) {
            int v = pq.top().second; pq.pop(); if (done[v]) continue;
            int bestR = -1; double bk = -1e18;
            for (int rid : recOf[v]) { const Rec& r = recs[rid]; if (!done[r.a] || !done[r.b]) continue; double k = max(prio[r.a], prio[r.b]); if (bestR < 0 || k > bk) { bk = k; bestR = rid; } }
            if (bestR < 0) return false;
            da[v] = recs[bestR].a; db[v] = recs[bestR].b; op[v] = recs[bestR].op; seq.push_back(v); finish(v);
        }
        return (int)seq.size() == n - nS;
    }
    // explicit order: (value, operand a, operand b, op) for every non-start value, e.g. from another scheduler's best try
    bool setOrder(const vector<array<u64, 3>>& ord, const vector<char>& ops) {
        da.assign(n, -1); db.assign(n, -1); op.assign(n, '+'); seq.clear(); vector<char> done(n, 0); for (int i = 0; i < nS; i++) done[i] = 1;
        for (size_t t = 0; t < ord.size(); t++) {
            auto iv = idx.find(ord[t][0]), ia = idx.find(ord[t][1]), ib = idx.find(ord[t][2]);
            if (iv == idx.end() || ia == idx.end() || ib == idx.end()) return false;
            int v = iv->second, a = ia->second, b = ib->second; if (done[v] || !done[a] || !done[b]) return false;
            u64 r; if (!apply(ops[t], val[a], val[b], L, r) || r != val[v]) return false;
            da[v] = a; db[v] = b; op[v] = ops[t]; done[v] = 1; seq.push_back(v);
        }
        return (int)seq.size() == n - nS;
    }
    int overflow() {
        int m = (int)seq.size(); lastU.assign(n, -1);
        for (int i = 0; i < m; i++) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        vector<int> die(m + 1, 0); int cur = 0, ov = 0;
        for (int s = 0; s < nS; s++) if (lastU[s] >= 0) { cur++; die[lastU[s]]++; }
        for (int i = 0; i < m; i++) {
            int x = seq[i]; int need = cur - die[i] + 1; if (need > R) ov += need - R;
            cur -= die[i]; if (lastU[x] > i) { cur++; die[lastU[x]]++; }
        }
        return ov;
    }
    void rebuildUsers() {
        users.assign(n, {}); for (int x : seq) { users[da[x]].push_back(x); if (db[x] != da[x]) users[db[x]].push_back(x); }
        idxOf.assign(n, -1); for (int i = 0; i < (int)seq.size(); i++) idxOf[seq[i]] = i;
    }
    // anneal the order and recipes to minimise overflow
    int anneal(int iters, double Ts) {
        int m = (int)seq.size(); int cur = overflow(); if (!cur || m < 2) return cur;
        rebuildUsers();
        auto rmUser = [&](int p, int x) { auto& v = users[p]; for (size_t i = 0; i < v.size(); i++) if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; } };
        vector<int> bestSeq = seq, bda = da, bdb = db; vector<char> bop = op; int best = cur;
        for (int it = 0; it < iters; it++) {
            double T = Ts * (1.0 - (double)it / iters) + 0.05;
            int i = (int)rng(m), x = seq[i];
            if (rng(6) == 0) {
                auto& RR = recOf[x]; if (RR.size() < 2) continue;
                const Rec& r = recs[RR[rng(RR.size())]];
                if (idxOf[r.a] >= i || idxOf[r.b] >= i || (r.a == da[x] && r.b == db[x] && r.op == op[x])) continue;
                int oa = da[x], ob = db[x]; char oo = op[x]; da[x] = r.a; db[x] = r.b; op[x] = r.op; int c2 = overflow();
                if (c2 <= cur || rng.u() < exp((cur - c2) / T)) {
                    cur = c2; rmUser(oa, x); if (ob != oa) rmUser(ob, x); users[r.a].push_back(x); if (r.b != r.a) users[r.b].push_back(x);
                } else { da[x] = oa; db[x] = ob; op[x] = oo; }
            } else {
                int lo = max(idxOf[da[x]], idxOf[db[x]]) + 1, hi = m - 1; for (int u : users[x]) hi = min(hi, idxOf[u] - 1);
                if (hi <= lo) continue;
                int j = lo + (int)rng(hi - lo + 1); if (j == i) continue;
                auto mv = [&](int f, int t) { if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1); else rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1); };
                mv(i, j); int c2 = overflow();
                if (c2 <= cur || rng.u() < exp((cur - c2) / T)) { cur = c2; for (int k = min(i, j); k <= max(i, j); k++) idxOf[seq[k]] = k; }
                else mv(j, i);
            }
            if (cur < best) { best = cur; bestSeq = seq; bda = da; bdb = db; bop = op; if (!best) break; }
        }
        seq = bestSeq; da = bda; db = bdb; op = bop; return best;
    }
    // emission with rematerialisation; returns number of recomputations used, or -1
    int emit(int maxRemat, vector<Op4>& out) {
        int m = (int)seq.size();
        // use positions of every value (original order)
        vector<vector<int>> up(n);
        for (int i = 0; i < m; i++) { int x = seq[i]; up[da[x]].push_back(i); if (db[x] != da[x]) up[db[x]].push_back(i); }
        vector<int> ptr(n, 0);   // index into up[v] of the next use at or after the current step
        auto nextUse = [&](int v, int i) { auto& u = up[v]; int& p = ptr[v]; while (p < (int)u.size() && u[p] < i) p++; return p < (int)u.size() ? u[p] : INT_MAX; };
        auto lastUse = [&](int v) { return up[v].empty() ? -1 : up[v].back(); };
        vector<int> reg(n, -1), occ(R, -1), pin(n, 0), pinUntil(n, -1); vector<int> remRec(n, -1);
        vector<char> evicted(n, 0);
        for (int k = 0; k < (int)S.size() && k < R; k++) { int s = idx[S[k]]; if (reg[s] < 0 && lastUse(s) >= 0) { reg[s] = k; occ[k] = s; } }
        out.clear(); int used = 0;
        auto freeReg = [&]() { for (int r = 0; r < R; r++) if (occ[r] < 0) return r; return -1; };
        // choose and drop a victim at step i; protect = values needed right now
        function<bool(int, const vector<int>&)> evict = [&](int i, const vector<int>& protect) -> bool {
            if (used >= maxRemat) return false;
            int bv = -1, bn = -1, brid = -1;
            for (int r = 0; r < R; r++) {
                int v = occ[r]; if (v < 0 || pin[v] > 0) continue;
                bool prot = false; for (int p : protect) if (p == v) prot = true; if (prot) continue;
                int nu = nextUse(v, i); if (nu == INT_MAX) continue;   // dead values are freed elsewhere
                if (nu <= bn) continue;
                // a recipe whose operands are live now and stay live until nu (or are pinned beyond it)
                int pick = -1;
                for (int rid : recOf[v]) {
                    const Rec& q = recs[rid]; if (q.a == v || q.b == v) continue;
                    if (reg[q.a] < 0 || reg[q.b] < 0) continue;
                    int la = max(lastUse(q.a), pinUntil[q.a]), lb = max(lastUse(q.b), pinUntil[q.b]);
                    if (la >= nu && lb >= nu) { pick = rid; break; }
                }
                if (pick < 0) continue;
                bv = v; bn = nu; brid = pick;
            }
            if (bv < 0) return false;
            const Rec& q = recs[brid];
            occ[reg[bv]] = -1; reg[bv] = -1; evicted[bv] = 1; remRec[bv] = brid;
            pin[q.a]++; pin[q.b]++; pinUntil[q.a] = max(pinUntil[q.a], bn); pinUntil[q.b] = max(pinUntil[q.b], bn);
            used++; return true;
        };
        auto release = [&](int v, int from) {   // free v's register if it has no use at position >= from and no pin
            if (reg[v] < 0) return;
            if (pin[v] > 0) return;
            if (nextUse(v, from) == INT_MAX) { occ[reg[v]] = -1; reg[v] = -1; }
        };
        for (int i = 0; i < m; i++) {
            int x = seq[i]; int a = da[x], b = db[x];
            for (int o : {a, b}) {
                if (reg[o] >= 0) continue;
                if (!evicted[o]) return -1;
                const Rec& q = recs[remRec[o]];
                if (reg[q.a] < 0 || reg[q.b] < 0) return -1;
                int d = freeReg();
                if (d < 0) { vector<int> pr = {a, b, q.a, q.b}; if (!evict(i, pr)) return -1; d = freeReg(); if (d < 0) return -1; }
                out.push_back({q.op, reg[q.a], reg[q.b], d}); reg[o] = d; occ[d] = o; evicted[o] = 0;
                pin[q.a]--; pin[q.b]--;
                // operands of the recomputation may now be dead (no use at this step or later)
                release(q.a, i); if (q.b != q.a) release(q.b, i);
                if (reg[a] < 0 && a != o && !evicted[a]) return -1;
            }
            int ra = reg[a], rb = reg[b]; if (ra < 0 || rb < 0) return -1;
            // operands whose last use is now die before the write
            vector<int> dead;
            for (int o : {a, b}) if (pin[o] == 0 && nextUse(o, i + 1) == INT_MAX && reg[o] >= 0) dead.push_back(o);
            for (int o : dead) if (reg[o] >= 0) { occ[reg[o]] = -1; reg[o] = -1; }
            int d = freeReg();
            if (d < 0) { vector<int> pr = {a, b}; if (!evict(i + 1, pr)) return -1; d = freeReg(); if (d < 0) return -1; }
            out.push_back({op[x], ra, rb, d});
            if (nextUse(x, i + 1) != INT_MAX) { reg[x] = d; occ[d] = x; }
            else { /* result not needed later (e.g. a final target): register stays free */ }
        }
        return used;
    }
    // anneal the order and recipes with the emitter itself as the objective (number of recomputations, overflow as a
    // tie-break); keeps the best order found. Returns the best recomputation count (INT_MAX if none emitted).
    int annealRemat(int iters, int cap, double Ts = 0.6) {
        int m = (int)seq.size(); if (m < 2) return INT_MAX;
        vector<Op4> tmp;
        auto cost = [&]() -> double { int r = emit(cap, tmp); if (r < 0) return 1e6 + overflow(); return r + 0.001 * overflow(); };
        double cur = cost();
        rebuildUsers();
        auto rmUser = [&](int p, int x) { auto& v = users[p]; for (size_t i = 0; i < v.size(); i++) if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; } };
        vector<int> bestSeq = seq, bda = da, bdb = db; vector<char> bop = op; double best = cur;
        for (int it = 0; it < iters; it++) {
            double T = Ts * (1.0 - (double)it / iters) + 0.02;
            int i = (int)rng(m), x = seq[i];
            if (rng(5) == 0) {
                auto& RR = recOf[x]; if (RR.size() < 2) continue;
                const Rec& r = recs[RR[rng(RR.size())]];
                if (idxOf[r.a] >= i || idxOf[r.b] >= i || (r.a == da[x] && r.b == db[x] && r.op == op[x])) continue;
                int oa = da[x], ob = db[x]; char oo = op[x]; da[x] = r.a; db[x] = r.b; op[x] = r.op; double c2 = cost();
                if (c2 <= cur || rng.u() < exp((cur - c2) / T)) { cur = c2; rmUser(oa, x); if (ob != oa) rmUser(ob, x); users[r.a].push_back(x); if (r.b != r.a) users[r.b].push_back(x); }
                else { da[x] = oa; db[x] = ob; op[x] = oo; }
            } else {
                int lo = max(idxOf[da[x]], idxOf[db[x]]) + 1, hi = m - 1; for (int u : users[x]) hi = min(hi, idxOf[u] - 1);
                if (hi <= lo) continue;
                int j; if (rng(3)) { int w = 1 + (int)rng(10); j = rng(2) ? i + w : i - w; j = max(lo, min(hi, j)); } else j = lo + (int)rng(hi - lo + 1);
                if (j == i) continue;
                auto mv = [&](int f, int t) { if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1); else rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1); };
                mv(i, j); double c2 = cost();
                if (c2 <= cur || rng.u() < exp((cur - c2) / T)) { cur = c2; for (int k = min(i, j); k <= max(i, j); k++) idxOf[seq[k]] = k; }
                else mv(j, i);
            }
            if (cur < best) { best = cur; bestSeq = seq; bda = da; bdb = db; bop = op; if (best < 0.5) break; }
        }
        seq = bestSeq; da = bda; db = bdb; op = bop;
        return best >= 1e6 ? INT_MAX : (int)best;
    }
    // full attempt: returns a valid program with at most |V| + maxRemat instructions
    bool run(const vector<u64>& V, int maxRemat, double secs, vector<Op4>& best, const vector<u64>* progVals = nullptr) {
        if (!build(V)) return false;
        auto t0 = chrono::steady_clock::now();
        auto el = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };
        int bestLen = INT_MAX; vector<Op4> out;
        for (int t = 0; el() < secs; t++) {
            nTry++;
            bool ok = progVals && t < 4 ? orderTemplate(*progVals, t == 0 ? 0.0 : 2.0 * t) : listOrder(t == 0 ? 0.01 : 0.7);
            if (!ok) { if (t > 3) break; continue; }
            int ov = anneal(t < 2 ? 20000 : 60000, 1.5);
            (void)ov;
            int r = emit(maxRemat, out);
            if (r >= 0 && (int)out.size() < bestLen && replayOK(S, T, L, R, out)) {
                bestLen = (int)out.size(); best = out; nOk++;
                if (r == 0) break;
                maxRemat = r - 1;   // look for fewer recomputations
            }
        }
        return bestLen < INT_MAX;
    }
};
}  // namespace remat
