// xcone: multi-root cross-cone rebuild engine for Santa 2026 (The Elf Calculator).
//
// A state is the set V of values a program computes (starting values are free). It is valid when every value of V can be
// derived, in some acyclic order, from the starting values with one of + - * / (exact, positive, <= value_limit), and it contains
// every target. Cost = |V|; a valid set is turned into a program by a register-aware scheduler (<= 48 live values).
//
// Moves:
//  * k-root rebuild (k = 1..3): pick roots R, peel their joint exclusive cone X on a support DAG, compute the base A = closure of
//    the starts without R u X, then search helper sets H (|H| < |X| strict, = |X| plateau) such that every root follows from
//    A u H u (other roots). Shapes: direct, one-step chain, (1,1) split, two-step chain (Horner-2), cross-cone shared helpers
//    (one helper feeding two or three roots, at depth 1 or 2), sequential chains where one rebuilt root feeds the next,
//    and a sampled (2,1)/(3,1) split.
//  * add-prune: insert a value that has a recipe and helps derive another value, then prune.
//  * prune: greedy removal of values that are no longer needed.
// Accepts strict improvements, plateau moves (tabu on visited sets) and rare uphill moves; returns to the best state when stuck.
//
// Input: P blocks (tools/pfmt.py). Output: R blocks with strictly shorter, schedulable programs.
#include <bits/stdc++.h>
using namespace std;
#include "remat.h"
typedef unsigned long long u64;
typedef unsigned __int128 u128;
typedef long long ll;

static inline double nowSec() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
struct Rng {
    u64 s;
    explicit Rng(u64 seed = 88172645463325252ULL) : s(seed ? seed : 1) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    double u() { return (next() >> 11) * 0x1.0p-53; }
};
static Rng rng;

static inline size_t fib(u64 v, int bits) { return (size_t)((v * 0x9E3779B97F4A7C15ULL) >> (64 - bits)); }

struct HSet {
    vector<u64> key; vector<uint32_t> ep; uint32_t cur = 1; int bits = 0; size_t mask = 0, n = 0;
    HSet() { init(8); }
    void init(int b) { bits = b; key.assign(size_t(1) << b, 0); ep.assign(size_t(1) << b, 0); mask = (size_t(1) << b) - 1; cur = 1; n = 0; }
    void clear() { if (++cur == 0) { fill(ep.begin(), ep.end(), 0); cur = 1; } n = 0; }
    void reserve(size_t m) { int b = 8; while ((size_t(1) << b) < 2 * m + 16) b++; if (b > bits) init(b); else clear(); }
    inline size_t slot(u64 v) const { size_t i = fib(v, bits); while (ep[i] == cur && key[i] != v) i = (i + 1) & mask; return i; }
    inline bool has(u64 v) const { return ep[slot(v)] == cur; }
    void grow() { vector<u64> old; old.reserve(n); for (size_t i = 0; i < key.size(); i++) if (ep[i] == cur) old.push_back(key[i]); init(bits + 1); for (u64 v : old) insert(v); }
    inline bool insert(u64 v) { size_t i = slot(v); if (ep[i] == cur) return false; ep[i] = cur; key[i] = v; if (++n * 2 > key.size()) grow(); return true; }
};
struct HMap {
    vector<u64> key; vector<int> val; vector<uint32_t> ep; uint32_t cur = 1; int bits = 0; size_t mask = 0, n = 0;
    HMap() { init(8); }
    void init(int b) { bits = b; key.assign(size_t(1) << b, 0); val.assign(size_t(1) << b, 0); ep.assign(size_t(1) << b, 0); mask = (size_t(1) << b) - 1; cur = 1; n = 0; }
    void reserve(size_t m) { int b = 8; while ((size_t(1) << b) < 2 * m + 16) b++; if (b > bits) init(b); else { if (++cur == 0) { fill(ep.begin(), ep.end(), 0); cur = 1; } n = 0; } }
    inline size_t slot(u64 v) const { size_t i = fib(v, bits); while (ep[i] == cur && key[i] != v) i = (i + 1) & mask; return i; }
    inline int get(u64 v) const { size_t i = slot(v); return ep[i] == cur ? val[i] : -1; }
    inline void put(u64 v, int x) { size_t i = slot(v); if (ep[i] != cur) { n++; ep[i] = cur; key[i] = v; } val[i] = x; }
};

struct Puz { string id; vector<u64> S, T; u64 L = 0; int R = 48; vector<array<int, 4>> prog; };

static inline int opIdx(int c) { return c == '+' ? 0 : c == '-' ? 1 : c == '*' ? 2 : 3; }
static const char OPC[4] = {'+', '-', '*', '/'};
static inline bool applyOp(int op, u64 a, u64 b, u64 L, u64& r) {
    switch (op) {
        case 0: r = a + b; return r <= L;
        case 1: if (a <= b) return false; r = a - b; return true;
        case 2: { u128 m = (u128)a * b; if (m > L) return false; r = (u64)m; return true; }
        default: if (b == 0 || a % b) return false; r = a / b; return r >= 1;
    }
}
static inline u64 isqrt64(u64 x) { u64 r = (u64)sqrtl((long double)x); while (r * r > x) r--; while ((r + 1) * (r + 1) <= x) r++; return r; }
// Every x with r = x op b or r = b op x (b available). At most 6 values.
static inline int invOps(u64 r, u64 b, u64 L, u64* out) {
    int n = 0;
    if (r > b) out[n++] = r - b;                    // r = x + b
    else if (b > r) out[n++] = b - r;               // r = b - x
    if (r <= L - b) out[n++] = r + b;               // r = x - b
    if (b > 1) {
        if (r % b == 0) out[n++] = r / b;           // r = x * b
        if ((u128)r * b <= L) out[n++] = r * b;     // r = x / b
    }
    if (b > r && b % r == 0) out[n++] = b / r;      // r = b / x
    return n;
}

static bool readPuz(istream& in, Puz& p) {
    string tag; if (!(in >> tag) || tag != "P") return false;
    int k, m, n; in >> p.id >> k; p.S.resize(k); for (auto& x : p.S) in >> x;
    in >> m; p.T.resize(m); for (auto& x : p.T) in >> x;
    in >> p.L >> p.R >> n; p.prog.resize(n);
    for (auto& x : p.prog) { string op; in >> op >> x[1] >> x[2] >> x[3]; x[0] = op[0]; }
    return true;
}
// Exact replay with the official rules. Returns the computed values in order.
static bool replay(const Puz& p, const vector<array<int, 4>>& prog, vector<u64>* vals) {
    vector<u64> reg(p.R, 0); vector<char> def(p.R, 0);
    for (size_t k = 0; k < p.S.size(); k++) { reg[k] = p.S[k]; def[k] = 1; }
    unordered_set<u64> seen(p.S.begin(), p.S.end());
    for (auto& in : prog) {
        int op = in[0], i = in[1], j = in[2], d = in[3];
        if (i < 0 || j < 0 || d < 0 || i >= p.R || j >= p.R || d >= p.R || !def[i] || !def[j]) return false;
        u64 r; if (!applyOp(opIdx(op), reg[i], reg[j], p.L, r)) return false;
        reg[d] = r; def[d] = 1; seen.insert(r); if (vals) vals->push_back(r);
    }
    for (u64 t : p.T) if (!seen.count(t)) return false;
    return true;
}

// ------------------------------------------------------------------ analysis of a value set
struct Rec { int a, b; int8_t op; };
struct Ana {
    int nS = 0, n = 0; u64 L = 0;
    vector<u64> val; HMap idx;
    vector<Rec> recs; vector<int> owner;
    vector<vector<int>> uses, recOf;
    vector<char> isT;
    void build(const Puz& P, const vector<u64>& V) {
        L = P.L; val.clear(); idx.reserve(P.S.size() + V.size());
        for (u64 s : P.S) if (idx.get(s) < 0) { idx.put(s, (int)val.size()); val.push_back(s); }
        nS = (int)val.size();
        for (u64 v : V) if (idx.get(v) < 0) { idx.put(v, (int)val.size()); val.push_back(v); }
        n = (int)val.size();
        recs.clear(); owner.clear(); uses.assign(n, {}); recOf.assign(n, {}); isT.assign(n, 0);
        for (u64 t : P.T) { int k = idx.get(t); if (k >= 0) isT[k] = 1; }
        auto add = [&](int k, int a, int b, int op) {
            if (k < nS || k == a || k == b) return;
            int id = (int)recs.size(); recs.push_back({a, b, (int8_t)op}); owner.push_back(k); recOf[k].push_back(id);
            uses[a].push_back(id); if (b != a) uses[b].push_back(id);
        };
        for (int i = 0; i < n; i++) {
            u64 a = val[i];
            for (int j = i; j < n; j++) {
                u64 b = val[j]; int k;
                if (a <= L - b && (k = idx.get(a + b)) >= 0) add(k, i, j, 0);
                if (a > b) { if ((k = idx.get(a - b)) >= 0) add(k, i, j, 1); }
                else if (b > a) { if ((k = idx.get(b - a)) >= 0) add(k, j, i, 1); }
                if ((u128)a * b <= L && (k = idx.get(a * b)) >= 0) add(k, i, j, 2);
                if (a >= b) { if (a % b == 0 && (k = idx.get(a / b)) >= 0) add(k, i, j, 3); }
                else { if (b % a == 0 && (k = idx.get(b / a)) >= 0) add(k, j, i, 3); }
            }
        }
    }
};
struct Clo {
    vector<int> cnt; vector<char> known; vector<int> q, sup;
    // Horn propagation from the starts; excluded values never become known. Returns the number of known values.
    int run(const Ana& A, const char* excl, bool rnd = false) {
        int n = A.n; known.assign(n, 0); sup.assign(n, -1); cnt.resize(A.recs.size());
        for (size_t r = 0; r < A.recs.size(); r++) cnt[r] = (A.recs[r].a == A.recs[r].b) ? 1 : 2;
        q.clear(); for (int i = 0; i < A.nS; i++) { known[i] = 1; q.push_back(i); }
        size_t h = 0; int c = A.nS;
        while (h < q.size()) {
            if (rnd) { size_t j = h + rng(q.size() - h); swap(q[h], q[j]); }
            int u = q[h++];
            for (int rid : A.uses[u]) if (--cnt[rid] == 0) {
                int v = A.owner[rid];
                if (!known[v] && !(excl && excl[v])) { known[v] = 1; sup[v] = rid; q.push_back(v); c++; }
            }
        }
        return c;
    }
};

// ------------------------------------------------------------------ scheduler (value set -> program with <= R registers)
struct Sched {
    const Puz& P; Ana A; Clo C;
    vector<int> seq, da, db, op, lastU, idxOf; vector<int> die;
    vector<vector<int>> users;
    explicit Sched(const Puz& p) : P(p) {}
    int overflow() {
        int n = (int)seq.size(); if ((int)die.size() < n + 1) die.assign(n + 1, 0);
        fill(lastU.begin(), lastU.end(), -1);
        for (int i = 0; i < n; i++) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        fill(die.begin(), die.begin() + n + 1, 0); int cur = 0, ov = 0;
        for (int s = 0; s < A.nS; s++) if (lastU[s] >= 0) { cur++; die[lastU[s]]++; }
        for (int i = 0; i < n; i++) {
            int x = seq[i]; int need = cur - die[i] + 1; if (need > P.R) ov += need - P.R;
            cur -= die[i]; if (lastU[x] > i) { cur++; die[lastU[x]]++; }
        }
        return ov;
    }
    // greedy list schedule on a random support DAG; ready values that free the most registers go first
    bool listSchedule(double noise) {
        int n = A.n; int cnt = C.run(A, nullptr, true); if (cnt != n) return false;
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0);
        for (int v = A.nS; v < n; v++) { const Rec& r = A.recs[C.sup[v]]; da[v] = r.a; db[v] = r.b; op[v] = r.op; }
        vector<int> rem(n, 0); users.assign(n, {});
        for (int v = A.nS; v < n; v++) { rem[da[v]]++; users[da[v]].push_back(v); if (db[v] != da[v]) { rem[db[v]]++; users[db[v]].push_back(v); } }
        vector<char> done(n, 0); vector<int> ready; vector<int> need(n, 0);
        for (int v = A.nS; v < n; v++) need[v] = (da[v] == db[v]) ? 1 : 2;
        for (int s = 0; s < A.nS; s++) { done[s] = 1; for (int u : users[s]) if (--need[u] == 0) ready.push_back(u); }
        seq.clear();
        while (!ready.empty()) {
            int bi = -1; double bs = -1e18;
            for (int i = 0; i < (int)ready.size(); i++) {
                int v = ready[i]; double s = 0;
                if (rem[da[v]] == 1) s += 1.0; if (db[v] != da[v] && rem[db[v]] == 1) s += 1.0;
                if (users[v].empty()) s += 1.0; else s -= 0.0;
                s += noise * rng.u();
                if (s > bs) { bs = s; bi = i; }
            }
            int v = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
            done[v] = 1; seq.push_back(v); rem[da[v]]--; if (db[v] != da[v]) rem[db[v]]--;
            for (int u : users[v]) if (--need[u] == 0) ready.push_back(u);
        }
        return (int)seq.size() == n - A.nS;
    }
    bool anneal(int iters) {
        int n = (int)seq.size(); int cur = overflow(); if (!cur) return true;
        idxOf.assign(A.n, -1); for (int i = 0; i < n; i++) idxOf[seq[i]] = i;
        users.assign(A.n, {}); for (int x : seq) { users[da[x]].push_back(x); if (db[x] != da[x]) users[db[x]].push_back(x); }
        auto rmUser = [&](int p, int x) { auto& v = users[p]; for (size_t i = 0; i < v.size(); i++) if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; } };
        double Ts = 1.5;
        for (int it = 0; it < iters; it++) {
            double T = Ts * (1.0 - (double)it / iters) + 0.05;
            int i = (int)rng(n), x = seq[i];
            if (rng(6) == 0) {   // switch derivation
                auto& R = A.recOf[x]; if (R.size() < 2) continue;
                const Rec& r = A.recs[R[rng(R.size())]];
                if (idxOf[r.a] >= i || idxOf[r.b] >= i || (r.a == da[x] && r.b == db[x] && r.op == op[x])) continue;
                int oa = da[x], ob = db[x], oo = op[x]; da[x] = r.a; db[x] = r.b; op[x] = r.op; int c2 = overflow();
                if (c2 <= cur || rng.u() < exp((cur - c2) / T)) {
                    cur = c2; rmUser(oa, x); if (ob != oa) rmUser(ob, x); users[r.a].push_back(x); if (r.b != r.a) users[r.b].push_back(x);
                    if (!cur) return true;
                } else { da[x] = oa; db[x] = ob; op[x] = oo; }
                continue;
            }
            int lo = max(idxOf[da[x]], idxOf[db[x]]) + 1, hi = n - 1; for (int u : users[x]) hi = min(hi, idxOf[u] - 1);
            if (hi <= lo) continue;
            int j = lo + (int)rng(hi - lo + 1); if (j == i) continue;
            auto mv = [&](int f, int t) { if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1); else rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1); };
            mv(i, j); int c2 = overflow();
            if (c2 <= cur || rng.u() < exp((cur - c2) / T)) { cur = c2; for (int k = min(i, j); k <= max(i, j); k++) idxOf[seq[k]] = k; if (!cur) return true; }
            else mv(j, i);
        }
        return false;
    }
    bool emit(vector<array<int, 4>>& out) {
        int n = (int)seq.size(); fill(lastU.begin(), lastU.end(), -1);
        for (int i = 0; i < n; i++) { int x = seq[i]; lastU[da[x]] = i; lastU[db[x]] = i; }
        vector<int> reg(A.n, -1), occ(P.R, -1);
        for (int k = 0; k < (int)P.S.size(); k++) { int s = A.idx.get(P.S[k]); if (reg[s] < 0 && lastU[s] >= 0) { reg[s] = k; occ[k] = s; } }
        out.clear();
        for (int i = 0; i < n; i++) {
            int x = seq[i], a = da[x], b = db[x], r1 = reg[a], r2 = reg[b];
            if (r1 < 0 || r2 < 0) return false;
            if (lastU[a] == i) occ[r1] = -1;
            if (lastU[b] == i) occ[r2] = -1;
            int d = -1; for (int r = 0; r < P.R; r++) if (occ[r] < 0) { d = r; break; }
            if (d < 0) return false;
            out.push_back({OPC[op[x]], r1, r2, d}); reg[x] = d; if (lastU[x] > i) occ[d] = x;
        }
        return true;
    }
    // forward beam over computed-value sets on a random support DAG; keeps the states with the fewest live values
    bool beam(int width) {
        int n = A.n; if (C.run(A, nullptr, true) != n) return false;
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0);
        for (int v = A.nS; v < n; v++) { const Rec& r = A.recs[C.sup[v]]; da[v] = r.a; db[v] = r.b; op[v] = r.op; }
        int W = (n + 63) / 64;
        vector<u64> cons((size_t)n * W, 0); vector<char> hasC(n, 0);
        for (int v = A.nS; v < n; v++) { for (int u : {da[v], db[v]}) { cons[(size_t)u * W + (v >> 6)] |= 1ULL << (v & 63); hasC[u] = 1; } }
        vector<u64> zob(n); for (auto& z : zob) z = rng.next();
        struct St { int live, peak; u64 h; };
        vector<St> curS(1); vector<u64> curD(W, 0);
        int live0 = 0; for (int s = 0; s < A.nS; s++) { curD[s >> 6] |= 1ULL << (s & 63); if (hasC[s]) live0++; }
        curS[0] = {live0, 0, 0};
        vector<vector<pair<int, int>>> par;   // per step: (parent index, value)
        int m = n - A.nS;
        struct Cand { double key; int si, v, live, peak; u64 h; };
        vector<Cand> cand; vector<u64> nd; vector<St> nS; vector<u64> nD;
        for (int step = 0; step < m; step++) {
            cand.clear();
            for (int si = 0; si < (int)curS.size(); si++) {
                const u64* d = &curD[(size_t)si * W];
                for (int v = A.nS; v < n; v++) {
                    if (d[v >> 6] >> (v & 63) & 1) continue;
                    if (!(d[da[v] >> 6] >> (da[v] & 63) & 1) || !(d[db[v] >> 6] >> (db[v] & 63) & 1)) continue;
                    int dying = 0;
                    for (int u : {da[v], db[v]}) {
                        const u64* c = &cons[(size_t)u * W]; bool alive = false;
                        for (int w = 0; w < W && !alive; w++) { u64 rest = c[w] & ~d[w]; if (w == (v >> 6)) rest &= ~(1ULL << (v & 63)); if (rest) alive = true; }
                        if (!alive) dying++;
                        if (da[v] == db[v]) break;
                    }
                    int need = curS[si].live - dying + 1; if (need > P.R) continue;
                    int nl = curS[si].live - dying + (hasC[v] ? 1 : 0);
                    cand.push_back({nl + 0.35 * rng.u(), si, v, nl, max(curS[si].peak, need), curS[si].h ^ zob[v]});
                }
            }
            if (cand.empty()) return false;
            sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.key < b.key; });
            nS.clear(); nD.clear(); par.emplace_back();
            unordered_set<u64> seenH;
            for (auto& c : cand) {
                if ((int)nS.size() >= width) break;
                if (!seenH.insert(c.h).second) continue;
                nS.push_back({c.live, c.peak, c.h});
                size_t base = nD.size(); nD.insert(nD.end(), curD.begin() + (size_t)c.si * W, curD.begin() + (size_t)(c.si + 1) * W);
                nD[base + (c.v >> 6)] |= 1ULL << (c.v & 63);
                par.back().push_back({c.si, c.v});
            }
            curS.swap(nS); curD.swap(nD);
        }
        // reconstruct the order of the first surviving state
        seq.assign(m, -1); int idx = 0;
        for (int step = m - 1; step >= 0; step--) { seq[step] = par[step][idx].second; idx = par[step][idx].first; }
        return true;
    }
    // schedule V close to a previous valid program: old values keep their old position as priority, new values go
    // just before their first consumer; a recipe is chosen when its value is scheduled (the old recipe if possible)
    bool runTemplate(const vector<u64>& V, const vector<array<int, 4>>& oldProg, vector<array<int, 4>>& out, int iters) {
        A.build(P, V); int n = A.n; lastU.assign(n, -1);
        // old positions and recipes
        vector<u64> reg(P.R, 0); for (size_t k = 0; k < P.S.size(); k++) reg[k] = P.S[k];
        vector<double> prio(n, 1e18); vector<int> oa(n, -1), ob(n, -1), oo(n, -1);
        for (int i = 0; i < A.nS; i++) prio[i] = -1;
        for (size_t t = 0; t < oldProg.size(); t++) {
            auto& in = oldProg[t]; u64 a = reg[in[1]], b = reg[in[2]], r = 0; applyOp(opIdx(in[0]), a, b, P.L, r); reg[in[3]] = r;
            int k = A.idx.get(r); if (k < A.nS || prio[k] < 1e17) continue;
            prio[k] = (double)t; int ka = A.idx.get(a), kb = A.idx.get(b);
            if (ka >= 0 && kb >= 0 && ka != k && kb != k) { oa[k] = ka; ob[k] = kb; oo[k] = opIdx(in[0]); }
        }
        for (int round = 0; round < 8; round++) {   // new values: just before the earliest value that can use them
            bool ch = false;
            for (int v = A.nS; v < n; v++) {
                if (oa[v] >= 0 && prio[v] < 1e17) continue;   // old value with its old recipe
                for (int rid : A.uses[v]) { int w = A.owner[rid]; if (prio[w] < 1e17 && prio[w] - 0.5 < prio[v] && oa[v] < 0) { prio[v] = prio[w] - 0.5; ch = true; } }
            }
            if (!ch) break;
        }
        // list schedule by priority with dynamic readiness
        vector<int> cnt(A.recs.size()); for (size_t r = 0; r < A.recs.size(); r++) cnt[r] = (A.recs[r].a == A.recs[r].b) ? 1 : 2;
        vector<char> done(n, 0), inq(n, 0);
        typedef pair<double, int> PD; priority_queue<PD, vector<PD>, greater<PD>> pq;
        auto finish = [&](int u) { done[u] = 1; for (int rid : A.uses[u]) if (--cnt[rid] == 0) { int w = A.owner[rid]; if (!done[w] && !inq[w]) { inq[w] = 1; pq.push({prio[w], w}); } } };
        for (int i = 0; i < A.nS; i++) finish(i);
        da.assign(n, -1); db.assign(n, -1); op.assign(n, 0); seq.clear();
        while (!pq.empty()) {
            int v = pq.top().second; pq.pop(); if (done[v]) continue;
            if (oa[v] >= 0 && done[oa[v]] && done[ob[v]]) { da[v] = oa[v]; db[v] = ob[v]; op[v] = oo[v]; }
            else {
                int bestR = -1; double bk = 1e18;
                for (int rid : A.recOf[v]) { const Rec& r = A.recs[rid]; if (!done[r.a] || !done[r.b]) continue; double k = max(prio[r.a], prio[r.b]); if (bestR < 0 || k > bk) { bk = k; bestR = rid; } }
                if (bestR < 0) return false;
                const Rec& r = A.recs[bestR]; da[v] = r.a; db[v] = r.b; op[v] = r.op;
            }
            seq.push_back(v); finish(v);
        }
        if ((int)seq.size() != n - A.nS) return false;
        if (overflow() == 0 || anneal(iters)) { if (emit(out)) { vector<u64> chk; if (replay(P, out, &chk)) return true; } }
        return false;
    }
    bool run(const vector<u64>& V, vector<array<int, 4>>& out, int tries, int iters, bool useBeam = false) {
        A.build(P, V); lastU.assign(A.n, -1);
        for (int t = 0; t < tries; t++) {
            if (!listSchedule(t == 0 ? 0.01 : 0.6)) return false;
            if ((overflow() == 0 || anneal(iters)) && emit(out)) {
                vector<u64> chk; if (replay(P, out, &chk)) return true;
            }
        }
        if (useBeam) {
            for (int w : {64, 256, 1024, 2048}) for (int t = 0; t < 3; t++) {
                if (beam(w) && (overflow() == 0 || anneal(iters)) && emit(out)) { vector<u64> chk; if (replay(P, out, &chk)) return true; }
            }
        }
        return false;
    }
};


// ------------------------------------------------------------------ level-1 cache of the full value set
// Every one-op result w of the full set A0 that is not itself in A0, with up to two recipes (operand indices into A0).
struct L1Cache {
    HMap map; vector<u64> vals; vector<int> cnt; vector<array<int, 4>> rec;
    void build(const Ana& A) {
        int n = A.n; u64 L = A.L;
        map.reserve((size_t)n * n * 2 + 64); vals.clear(); cnt.clear(); rec.clear();
        auto put = [&](u64 w, int i, int j) {
            if (A.idx.get(w) >= 0) return;
            int e = map.get(w);
            if (e < 0) { e = (int)vals.size(); map.put(w, e); vals.push_back(w); cnt.push_back(0); rec.push_back({-1, -1, -1, -1}); }
            int c = cnt[e]++;
            if (c == 0) { rec[e][0] = i; rec[e][1] = j; } else if (c == 1) { rec[e][2] = i; rec[e][3] = j; }
        };
        for (int i = 0; i < n; i++) {
            u64 a = A.val[i];
            for (int j = i; j < n; j++) {
                u64 b = A.val[j];
                if (a <= L - b) put(a + b, i, j);
                if (a != b) put(a > b ? a - b : b - a, i, j);
                if ((u128)a * b <= L) put(a * b, i, j);
                if (a >= b) { if (a % b == 0) put(a / b, i, j); } else if (b % a == 0) put(b / a, i, j);
            }
        }
    }
};

// ------------------------------------------------------------------ helper search context (base = A0 minus removed values)
struct Ctx {
    const Ana* A = nullptr; const L1Cache* LC = nullptr; const char* rm = nullptr; u64 L = 0;
    vector<int> avIdx;          // indices of available A0 values
    vector<u64> E; HSet L1E;    // extra available values (helpers, rebuilt roots) and their one-op results
    ll lookups = 0;
    void setup(const Ana& a, const L1Cache& lc, const char* removed) {
        A = &a; LC = &lc; rm = removed; L = a.L;
        avIdx.clear(); for (int i = 0; i < a.n; i++) if (!rm[i]) avIdx.push_back(i);
        E.clear(); L1E.reserve(64);
    }
    inline bool inE(u64 x) const { for (u64 e : E) if (e == x) return true; return false; }
    inline bool inA(u64 x) const { int k = A->idx.get(x); return k >= 0 && !rm[k]; }
    inline bool avail(u64 x) const { return inA(x) || inE(x); }
    bool slowD1(u64 x) const {   // exact scan over the base
        for (int i : avIdx) { u64 c[6]; int k = invOps(x, A->val[i], L, c); for (int t = 0; t < k; t++) if (inA(c[t])) return true; }
        if (x == 1) return true;
        if (x % 2 == 0 && inA(x / 2)) return true;
        u64 s = isqrt64(x); if (s > 1 && s * s == x && inA(s)) return true;
        return false;
    }
    // x follows from available values in one op (x itself assumed not available)
    bool d1(u64 x) const {
        if (!E.empty() && L1E.has(x)) return true;
        int k = A->idx.get(x);
        if (k >= 0) {   // a removed value of A0: any recipe from the base?
            for (int rid : A->recOf[k]) { const Rec& r = A->recs[rid]; if (!rm[r.a] && !rm[r.b]) return true; }
            return false;
        }
        int e = LC->map.get(x); if (e < 0) return false;
        const auto& q = LC->rec[e];
        if (!rm[q[0]] && !rm[q[1]]) return true;
        if (q[2] >= 0 && !rm[q[2]] && !rm[q[3]]) return true;
        if (LC->cnt[e] > 2) return slowD1(x);
        return false;
    }
    void pushE(u64 e) { if (avail(e)) return; E.push_back(e); rebuildE(); }
    void popE(size_t k) { if (E.size() == k) return; E.resize(k); rebuildE(); }
    void rebuildE() {
        L1E.reserve(E.size() * (avIdx.size() + E.size()) * 6 + 64);
        auto put = [&](u64 r) { if (!avail(r)) L1E.insert(r); };
        auto pairOps = [&](u64 a, u64 b) {
            if (a <= L - b) put(a + b);
            if (a != b) put(a > b ? a - b : b - a);
            if ((u128)a * b <= L) put(a * b);
            if (a >= b) { if (a % b == 0) put(a / b); } else if (b % a == 0) put(b / a);
        };
        for (size_t i = 0; i < E.size(); i++) {
            for (int k : avIdx) pairOps(E[i], A->val[k]);
            for (size_t j = 0; j <= i; j++) pairOps(E[i], E[j]);
        }
    }
    template <class F> inline void forAvail(F f) const {
        size_t n = avIdx.size(), s = n ? rng(n) : 0;
        for (size_t t = 0; t < n; t++) if (f(A->val[avIdx[(s + t) % n]])) return;
        for (u64 e : E) if (f(e)) return;
    }
    // ---- single-root shapes; H receives the helper values in derivation order
    bool single1(u64 r, vector<u64>& H) {
        bool ok = false;
        auto tryx = [&](u64 x) -> bool { if (x == r || avail(x)) return false; lookups++; if (d1(x)) { H.assign(1, x); return true; } return false; };
        forAvail([&](u64 b) { u64 c[6]; int k = invOps(r, b, L, c); for (int i = 0; i < k; i++) if (tryx(c[i])) { ok = true; return true; } return false; });
        if (ok) return true;
        if (r % 2 == 0 && tryx(r / 2)) return true;
        u64 s = isqrt64(r); if (s > 1 && s * s == r && tryx(s)) return true;
        return false;
    }
    bool split11(u64 r, vector<u64>& H, size_t cap) {   // r = x op y, x and y each one op from the base
        size_t n = LC->vals.size(); if (!n) return false;
        size_t start = rng(n), m = min(n, cap);
        for (size_t t = 0; t < m; t++) {
            u64 x = LC->vals[(start + t) % n]; if (x == r || inE(x)) continue;
            u64 c[6]; int k = invOps(r, x, L, c);
            for (int i = 0; i < k; i++) {
                u64 y = c[i]; if (y == x || y == r || avail(y)) continue; lookups++;
                if (d1(y) && d1(x)) { H = {x, y}; return true; }
            }
        }
        return false;
    }
    bool inL2(u64 z, vector<u64>& H, size_t capc) {   // z = y op c, y one op from the base (H = {y})
        bool ok = false; size_t cnt = 0;
        auto f = [&](u64 c) -> bool {
            if (++cnt > capc) return true;
            u64 yc[6]; int ky = invOps(z, c, L, yc);
            for (int j = 0; j < ky; j++) { u64 y = yc[j]; if (y == z || avail(y)) continue; lookups++; if (d1(y)) { H.assign(1, y); ok = true; return true; } }
            return false;
        };
        forAvail(f);
        if (ok) return true;
        if (z % 2 == 0) { u64 y = z / 2; if (!avail(y) && d1(y)) { H.assign(1, y); return true; } }
        u64 s = isqrt64(z); if (s > 1 && s * s == z && !avail(s) && d1(s)) { H.assign(1, s); return true; }
        return false;
    }
    bool chain2(u64 r, vector<u64>& H, size_t capc) {   // r = z op b, z = y op c, y one op from the base (Horner-2)
        bool ok = false; vector<u64> h1; HSet seen; seen.reserve(64);
        auto tryz = [&](u64 z) -> bool {
            if (z == r || avail(z) || !seen.insert(z)) return false;
            if (d1(z)) return false;
            if (inL2(z, h1, capc) && h1[0] != r) { H = {h1[0], z}; return true; }
            return false;
        };
        forAvail([&](u64 b) { u64 zc[6]; int kz = invOps(r, b, L, zc); for (int i = 0; i < kz; i++) if (tryz(zc[i])) { ok = true; return true; } return false; });
        if (ok) return true;
        if (r % 2 == 0 && tryz(r / 2)) return true;
        u64 s = isqrt64(r); if (s > 1 && s * s == r && tryz(s)) return true;
        return false;
    }
    // r = x op y with y one op from the base and x two ops away (sampled over y): 3 helpers
    bool split21(u64 r, vector<u64>& H, size_t samples, size_t capc) {
        size_t n = LC->vals.size(); if (!n) return false;
        vector<u64> h1;
        for (size_t t = 0; t < samples; t++) {
            u64 y = LC->vals[rng(n)]; if (y == r || inE(y) || !d1(y)) continue;
            u64 c[6]; int k = invOps(r, y, L, c);
            for (int i = 0; i < k; i++) {
                u64 x = c[i]; if (x == y || x == r || avail(x) || d1(x)) continue;
                if (inL2(x, h1, capc) && h1[0] != r && h1[0] != y) { H = {y, h1[0], x}; return true; }
            }
        }
        return false;
    }
};

// ------------------------------------------------------------------ the walk
struct Walker {
    const Puz& P;
    Ana A; Clo C, C2; Ctx X; L1Cache LC;
    vector<u64> cur; int curCost = 0;
    vector<u64> best; int bestCost = 0, startCost = 0; vector<array<int, 4>> bestProg;
    vector<int> refc; vector<vector<int>> users;
    unordered_set<u64> tabu;
    ll it = 0, nRebuild = 0, nFound = 0, nPlat = 0, nImp = 0, nSchedFail = 0, nUp = 0, nSweep = 0, nKick = 0;
    double pUp = 0.0, pPlatSearch = 0.15, pPlatAcc = 0.3, pDeep = 0.1; bool deep = false;
    int maxH = 3;
    double tSolve = 0, tNorm = 0, tAna = 0;
    vector<vector<u64>> platPool;
    explicit Walker(const Puz& p) : P(p) {}

    static u64 setHash(vector<u64> v) { sort(v.begin(), v.end()); u64 h = 1469598103934665603ULL; for (u64 x : v) { h ^= x + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); h *= 1099511628211ULL; } return h; }
    bool normalize(vector<u64>& V) {   // prune a candidate set; false if not closed or a target is missing
        Ana B; B.build(P, V);
        for (u64 t : P.T) if (B.idx.get(t) < 0) return false;
        Clo c; vector<char> dead(B.n, 0);
        if (c.run(B, nullptr) != B.n) return false;
        int alive = B.n;
        for (int pass = 0; pass < 3; pass++) {
            vector<int> cand; for (int i = B.nS; i < B.n; i++) if (!dead[i] && !B.isT[i]) cand.push_back(i);
            shuffle(cand.begin(), cand.end(), std::mt19937_64(rng.next()));
            int removed = 0;
            for (int v : cand) { dead[v] = 1; if (c.run(B, dead.data()) == alive - 1) { alive--; removed++; } else dead[v] = 0; }
            if (!removed) break;
        }
        vector<u64> W; for (int i = B.nS; i < B.n; i++) if (!dead[i]) W.push_back(B.val[i]);
        V.swap(W); return true;
    }
    void analyze() {
        double t0 = nowSec();
        A.build(P, cur); C.run(A, nullptr, true); LC.build(A);
        refc.assign(A.n, 0); users.assign(A.n, {});
        for (int v = A.nS; v < A.n; v++) { int s = C.sup[v]; if (s < 0) continue; const Rec& r = A.recs[s]; refc[r.a]++; users[r.a].push_back(v); if (r.b != r.a) { refc[r.b]++; users[r.b].push_back(v); } }
        tAna += nowSec() - t0;
    }
    void resupport() {   // new random support DAG, same set
        C.run(A, nullptr, true);
        refc.assign(A.n, 0); users.assign(A.n, {});
        for (int v = A.nS; v < A.n; v++) { int s = C.sup[v]; if (s < 0) continue; const Rec& r = A.recs[s]; refc[r.a]++; users[r.a].push_back(v); if (r.b != r.a) { refc[r.b]++; users[r.b].push_back(v); } }
    }
    void cone(const vector<int>& R, vector<char>& mark, vector<int>& Xs) {
        mark.assign(A.n, 0); Xs.clear(); vector<int> rc = refc, st;
        for (int r : R) mark[r] = 2;
        auto dec = [&](int u) { if (--rc[u] == 0 && u >= A.nS && !A.isT[u] && !mark[u]) { mark[u] = 1; Xs.push_back(u); st.push_back(u); } };
        for (int r : R) { int s = C.sup[r]; if (s < 0) continue; const Rec& q = A.recs[s]; dec(q.a); if (q.b != q.a) dec(q.b); }
        while (!st.empty()) { int u = st.back(); st.pop_back(); int s = C.sup[u]; if (s < 0) continue; const Rec& q = A.recs[s]; dec(q.a); if (q.b != q.a) dec(q.b); }
    }
    bool solveOne(u64 r, int h, vector<u64>& H) {
        H.clear();
        if (X.d1(r)) return true;
        if (h >= 1 && X.single1(r, H)) return true;
        if (h >= 2 && deep) {
            if (X.split11(r, H, 400000)) return true;
            if (X.chain2(r, H, rng(3) ? 64 : 100000)) return true;
        }
        if (h >= 3 && deep && rng(3) == 0) { if (X.split21(r, H, 600, 64)) return true; }
        return false;
    }
    int solveSet(const vector<u64>& R, int hmax, vector<u64>& outH) {
        int bestTot = INT_MAX; vector<u64> bestH;
        size_t k = R.size(); vector<vector<u64>> h0(k); vector<int> c0(k, -1);
        X.popE(0);
        for (size_t i = 0; i < k; i++) { vector<u64> h; if (solveOne(R[i], min(hmax, maxH), h)) { c0[i] = (int)h.size(); h0[i] = h; } }
        vector<int> perm(k); iota(perm.begin(), perm.end(), 0);
        do {
            X.popE(0); vector<u64> H; int tot = 0; bool ok = true;
            for (int pi : perm) {
                u64 r = R[pi]; if (X.avail(r)) continue;
                vector<u64> h;
                if (X.d1(r)) {}
                else if (!X.E.empty() && c0[pi] != 1 && hmax - tot >= 1 && X.single1(r, h)) {}
                else if (c0[pi] >= 0) h = h0[pi];
                else { ok = false; break; }
                for (u64 x : h) { if (!X.avail(x)) { H.push_back(x); X.pushE(x); } }
                tot = (int)H.size(); X.pushE(r);
                if (tot >= bestTot || tot > hmax) { ok = false; break; }
            }
            if (ok && tot < bestTot) { bestTot = tot; bestH = H; if (tot == 0) break; }
        } while (next_permutation(perm.begin(), perm.end()));
        // cross-cone shared helper for a pair of roots (depth 1 or 2), remaining roots sequential
        if (k >= 2 && bestTot > 1 && hmax >= 1) {
            for (size_t i = 0; i < k; i++) for (size_t j = i + 1; j < k; j++) {
                X.popE(0);
                HSet Ii; Ii.reserve(X.avIdx.size() * 6 + 8);
                X.forAvail([&](u64 b) { u64 c[6]; int kk = invOps(R[i], b, X.L, c); for (int t = 0; t < kk; t++) if (!X.avail(c[t])) Ii.insert(c[t]); return false; });
                if (R[i] % 2 == 0) Ii.insert(R[i] / 2);
                { u64 s = isqrt64(R[i]); if (s > 1 && s * s == R[i]) Ii.insert(s); }
                vector<u64> shared;
                auto take = [&](u64 x) { if (Ii.has(x) && x != R[i] && x != R[j]) shared.push_back(x); };
                X.forAvail([&](u64 b) { u64 c[6]; int kk = invOps(R[j], b, X.L, c); for (int t = 0; t < kk; t++) take(c[t]); return false; });
                if (R[j] % 2 == 0) take(R[j] / 2);
                { u64 s = isqrt64(R[j]); if (s > 1 && s * s == R[j]) take(s); }
                sort(shared.begin(), shared.end()); shared.erase(unique(shared.begin(), shared.end()), shared.end());
                for (u64 x : shared) {
                    vector<u64> H; int tot;
                    if (X.d1(x)) { H = {x}; tot = 1; }
                    else { vector<u64> h1; if (bestTot <= 2 || hmax < 2 || !X.inL2(x, h1, 100000) || h1[0] == R[i] || h1[0] == R[j]) continue; H = {h1[0], x}; tot = 2; }
                    if (tot >= bestTot || tot > hmax) continue;
                    X.popE(0); for (u64 h : H) X.pushE(h); X.pushE(R[i]); X.pushE(R[j]);
                    bool ok = true;
                    for (size_t q = 0; q < k && ok; q++) {
                        if (X.avail(R[q])) continue;
                        vector<u64> h; int lim = min(hmax - tot, maxH);
                        if (lim < 0 || !solveOne(R[q], lim, h)) { ok = false; break; }
                        for (u64 y : h) { if (!X.avail(y)) { H.push_back(y); X.pushE(y); } }
                        tot = (int)H.size(); X.pushE(R[q]);
                    }
                    if (ok && tot < bestTot && tot <= hmax) { bestTot = tot; bestH = H; }
                }
            }
        }
        X.popE(0);
        if (bestTot == INT_MAX || bestTot > hmax) return -1;
        outH = bestH; return bestTot;
    }
    vector<array<int, 4>> curProg;   // a valid program for the current state
    ll nTplOk = 0, nTplFail = 0;
    bool trySchedule(const vector<u64>& V, vector<array<int, 4>>& prog, bool hard) {
        { Sched S(P); if (!curProg.empty() && S.runTemplate(V, curProg, prog, hard ? 60000 : 6000)) { nTplOk++; return true; } }
        nTplFail++;
        if (!hard) return false;
        Sched S(P);
        return S.run(V, prog, 40, 60000, true);
    }
    void acceptState(vector<u64>& V, int cost, vector<array<int, 4>>& prog) { cur.swap(V); curCost = cost; curProg.swap(prog); analyze(); }
    // a new state is accepted only with a valid schedule
    bool noReg = false; int bestUnsched = INT_MAX; bool useRemat = true; double rematSecs = 0.4; ll nRematTry = 0, nRematOk = 0;
    bool moveTo(vector<u64>& V, int cost, bool hard) {
        vector<array<int, 4>> prog;
        if (!trySchedule(V, prog, hard && !(noReg && cost >= bestUnsched))) {
            // register rematerialisation: a set two or more below the best may still fit if a few cheap values are recomputed
            if (useRemat && hard && cost + 1 < bestCost) {
                nRematTry++;
                vector<u64> pv; if (!curProg.empty()) replay(P, curProg, &pv);
                remat::Sched rs(P.S, P.T, P.L, P.R, rng.next());
                vector<remat::Op4> ro;
                if (rs.run(V, bestCost - cost - 1, rematSecs, ro, pv.empty() ? nullptr : &pv)) {
                    vector<array<int, 4>> rp; for (auto& x : ro) rp.push_back({(int)x.op, x.a, x.b, x.d});
                    vector<u64> chk;
                    if ((int)rp.size() < bestCost && replay(P, rp, &chk)) {
                        nRematOk++;
                        best = V; bestCost = (int)rp.size(); bestProg = rp;
                        fprintf(stderr, "  [%s] improved %d -> %d with %d recomputed values (set %d, it %lld)\n", P.id.c_str(), startCost, bestCost, bestCost - cost, cost, it);
                        tabu.insert(setHash(V)); acceptState(V, cost, rp);
                        return true;
                    }
                }
            }
            if (cost < bestCost && cost < bestUnsched) {
                nSchedFail++; bestUnsched = cost;
                string line = "U " + P.id + " " + to_string(cost); for (u64 v : V) line += " " + to_string(v); fprintf(stderr, "%s\n", line.c_str());
            }
            if (noReg) { tabu.insert(setHash(V)); vector<array<int, 4>> keep = curProg; acceptState(V, cost, keep); return true; }
            return false;
        }
        if (cost < bestCost) {
            best = V; bestCost = cost; bestProg = prog;
            fprintf(stderr, "  [%s] improved %d -> %d (it %lld)\n", P.id.c_str(), startCost, cost, it);
        }
        tabu.insert(setHash(V)); acceptState(V, cost, prog);
        return true;
    }
    // one rebuild attempt on root set R. 2 = strict improvement accepted, 1 = plateau candidate stored, 0 = nothing
    int attempt(const vector<int>& R) {
        it++;
        vector<char> mark; vector<int> Xs; cone(R, mark, Xs);
        if (Xs.empty()) return 0;
        nRebuild++;
        vector<char> excl(A.n, 0); for (int r : R) excl[r] = 1; for (int x : Xs) excl[x] = 1;
        C2.run(A, excl.data());
        vector<char> rm(A.n, 0); for (int i = 0; i < A.n; i++) rm[i] = !C2.known[i];
        X.setup(A, LC, rm.data());
        bool platTry = rng.u() < pPlatSearch; deep = rng.u() < pDeep;
        int hmax = (int)Xs.size() - (platTry ? 0 : 1);
        if (hmax < 0) return 0;
        vector<u64> Rv; for (int r : R) Rv.push_back(A.val[r]);
        double t0 = nowSec();
        vector<u64> H; int tot = solveSet(Rv, hmax, H);
        tSolve += nowSec() - t0;
        if (tot < 0) return 0;
        nFound++;
        // a plateau result that only re-derives removed values changes nothing
        if (tot == (int)Xs.size()) {
            bool fresh = false; for (u64 h : H) { int k = A.idx.get(h); if (k < 0 || mark[k] != 1) { fresh = true; break; } }
            if (!fresh) return 0;
        }
        vector<u64> V; V.reserve(cur.size() + H.size());
        for (int i = A.nS; i < A.n; i++) if (mark[i] != 1) V.push_back(A.val[i]);
        HSet in; in.reserve(V.size() + H.size() + 8); for (u64 v : V) in.insert(v);
        for (u64 h : H) if (in.insert(h)) V.push_back(h);
        double t1 = nowSec(); bool ok = normalize(V); tNorm += nowSec() - t1; if (!ok) return 0;
        int cost = (int)V.size();
        if (cost < curCost) { nImp++; return moveTo(V, cost, true) ? 2 : 0; }
        if (cost == curCost) { u64 h = setHash(V); if (!tabu.count(h) && platPool.size() < 64) { platPool.push_back(V); return 1; } return 0; }
        if (cost == curCost + 1 && pUp > 0 && platPool.size() < 64 && rng.u() < pUp) { platPool.push_back(V); return 1; }
        return 0;
    }
    // candidate root sets for the current state
    void rootSets(vector<vector<int>>& out) {
        out.clear();
        for (int v = A.nS; v < A.n; v++) out.push_back({v});
        for (int s = A.nS; s < A.n; s++) { int k = (int)users[s].size(); if (k >= 2 && k <= 3) out.push_back(users[s]); }
        for (int v = A.nS; v < A.n; v++) {
            int sp = C.sup[v]; if (sp < 0) continue; const Rec& q = A.recs[sp];
            for (int o : {q.a, q.b}) { if ((int)users[o].size() > 6) continue; for (int u : users[o]) if (u > v) out.push_back({v, u}); }
        }
        shuffle(out.begin(), out.end(), std::mt19937_64(rng.next()));
    }
    // insert a value that has a recipe and gives another value a new recipe, then prune (kick)
    bool addMove() {
        int n = A.n; if (n - A.nS < 2) return false;
        int v = A.nS + (int)rng(n - A.nS);
        u64 r = A.val[v], b = A.val[rng(n)];
        u64 c[6]; int k = invOps(r, b, P.L, c); if (!k) return false;
        u64 w = c[rng(k)]; if (A.idx.get(w) >= 0) return false;
        if (LC.map.get(w) < 0) return false;   // must follow from the set in one op
        vector<u64> V = cur; V.push_back(w);
        if (!normalize(V)) return false;
        int cost = (int)V.size();
        if (cost < curCost) { nImp++; return moveTo(V, cost, true); }
        if (cost == curCost) { u64 h = setHash(V); if (tabu.count(h)) return false; if (!moveTo(V, cost, false)) { tabu.insert(h); return false; } nPlat++; return true; }
        return false;
    }
    // best of many randomized greedy prunes of the current (union) set; returns the number of tries
    int multiPrune(double tlim) {
        Ana B; B.build(P, cur); Clo c;
        for (u64 t : P.T) if (B.idx.get(t) < 0) return 0;
        if (c.run(B, nullptr) != B.n) return 0;
        vector<int> cand; for (int i = B.nS; i < B.n; i++) if (!B.isT[i]) cand.push_back(i);
        vector<int> deg(B.n, 0); for (auto& r : B.recs) { deg[r.a]++; deg[r.b]++; }
        vector<u64> bestV = cur; double t0 = nowSec(); int tries = 0;
        std::mt19937_64 g(rng.next());
        while (nowSec() - t0 < tlim) {
            tries++;
            vector<char> dead(B.n, 0); int alive = B.n;
            if (tries % 3 == 0) {   // biased: rarely used values first
                vector<pair<double, int>> o; for (int v : cand) o.push_back({deg[v] + 4.0 * rng.u(), v}); sort(o.begin(), o.end());
                for (size_t k = 0; k < o.size(); k++) cand[k] = o[k].second;
            } else shuffle(cand.begin(), cand.end(), g);
            for (int pass = 0; pass < 2; pass++) {
                int removed = 0;
                for (int v : cand) { if (dead[v]) continue; dead[v] = 1; if (c.run(B, dead.data()) == alive - 1) { alive--; removed++; } else dead[v] = 0; }
                if (!removed) break;
            }
            if (alive - B.nS < (int)bestV.size()) { bestV.clear(); for (int i = B.nS; i < B.n; i++) if (!dead[i]) bestV.push_back(B.val[i]); }
        }
        cur = bestV; return tries;
    }
    void loadStart(const vector<vector<array<int, 4>>>& extras) {
        vector<u64> vals; replay(P, P.prog, &vals);
        HSet seen; seen.reserve(vals.size() * 4 + 64); for (u64 s : P.S) seen.insert(s);
        cur.clear(); for (u64 v : vals) if (seen.insert(v)) cur.push_back(v);
        for (auto& pr : extras) { vector<u64> ev; if (!replay(P, pr, &ev)) continue; for (u64 v : ev) if (seen.insert(v)) cur.push_back(v); }
    }
    void run(double secs, const vector<vector<array<int, 4>>>& extras) {
        double t0 = nowSec();
        { vector<u64> tmp; if (!replay(P, P.prog, &tmp)) { fprintf(stderr, "  [%s] input program invalid\n", P.id.c_str()); return; } }
        loadStart(extras);
        if (!extras.empty()) {
            size_t un = cur.size(); int tries = multiPrune(min(0.3 * secs, 20.0));
            fprintf(stderr, "  [%s] union of %zu lineages: %zu values -> best prune %zu (%d tries, incumbent %zu)\n", P.id.c_str(), extras.size() + 1, un, cur.size(), tries, P.prog.size());
        }
        if (!normalize(cur)) { fprintf(stderr, "  [%s] normalize failed\n", P.id.c_str()); return; }
        startCost = (int)P.prog.size(); curCost = (int)cur.size(); bestCost = startCost;
        curProg = P.prog;
        {   // the start set must be schedulable (it is, when it is the input program's own set)
            vector<u64> V = cur; vector<array<int, 4>> prog;
            if (trySchedule(V, prog, true)) { curProg = prog; if (curCost < bestCost) { best = cur; bestCost = curCost; bestProg = prog; } }
            else if (!extras.empty()) {   // union start that cannot be scheduled: fall back to the incumbent set
                vector<u64> vals; replay(P, P.prog, &vals); HSet seen; seen.reserve(vals.size() * 2 + 16); for (u64 s0 : P.S) seen.insert(s0);
                cur.clear(); for (u64 v : vals) if (seen.insert(v)) cur.push_back(v);
                normalize(cur); curCost = (int)cur.size(); curProg = P.prog;
            }
        }
        analyze(); tabu.insert(setHash(cur));
        int stall = 0;
        vector<vector<int>> RS;
        while (nowSec() - t0 < secs) {
            nSweep++; platPool.clear(); rootSets(RS);
            bool moved = false;
            for (size_t i = 0; i < RS.size(); i++) {
                if ((i & 7) == 0 && nowSec() - t0 > secs) break;
                int res = attempt(RS[i]);
                if (res == 2) { moved = true; stall = 0; break; }
                if (res == 1 && !platPool.empty() && rng.u() < pPlatAcc) {   // random-walk plateau step
                    vector<u64> V = platPool.back(); platPool.pop_back(); int c = (int)V.size();
                    if (c == curCost) { u64 h = setHash(V); if (moveTo(V, c, false)) { nPlat++; moved = true; break; } tabu.insert(h); }
                }
            }
            if (moved) continue;
            // local optimum for this support DAG: plateau move, new support, or kick
            stall++;
            bool pm = false;
            while (!platPool.empty() && !pm) {
                size_t j = rng(platPool.size()); vector<u64> V = platPool[j]; platPool[j] = platPool.back(); platPool.pop_back();
                int c = (int)V.size(); u64 h = setHash(V);
                if (c == curCost && moveTo(V, c, false)) { nPlat++; pm = true; } else tabu.insert(h);
            }
            if (pm) {}
            else if (rng(2)) { resupport(); }
            else { for (int t = 0; t < 30; t++) if (addMove()) { nKick++; break; } }
            if (stall > 40) {   // back to the best state if an uphill walk left it
                if (bestCost < startCost && curCost > bestCost) { vector<u64> V = best; vector<array<int, 4>> pr = bestProg; acceptState(V, bestCost, pr); }
                tabu.clear(); tabu.insert(setHash(cur)); stall = 0;
            }
        }
        fprintf(stderr, "  [%s] done start=%d best=%d sweeps=%lld att=%lld rebuild=%lld found=%lld plat=%lld kick=%lld imp=%lld schedfail=%lld remat=%lld/%lld tpl=%lld/%lld %.1fs (ana %.1f solve %.1f norm %.1f)\n",
                P.id.c_str(), startCost, bestCost, nSweep, it, nRebuild, nFound, nPlat, nKick, nImp, nSchedFail, nRematOk, nRematTry, nTplOk, nTplFail, nowSec() - t0, tAna, tSolve, tNorm);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: xcone in.txt out.txt [secs] [seed] [pup] [maxH] [pPlatSearch] [pPlatAcc]\n"); return 1; }
    double secs = argc > 3 ? atof(argv[3]) : 30;
    u64 seed = argc > 4 ? strtoull(argv[4], 0, 10) : 1;
    double pup = argc > 5 ? atof(argv[5]) : 0.0;
    int maxH = argc > 6 ? atoi(argv[6]) : 3;
    double pps = argc > 7 ? atof(argv[7]) : 0.15, ppa = argc > 8 ? atof(argv[8]) : 0.3, pdeep = argc > 9 ? atof(argv[9]) : 0.1;
    bool noreg = argc > 10 ? atoi(argv[10]) != 0 : false;
    bool useRemat = argc > 11 ? atoi(argv[11]) != 0 : true;
    rng = Rng(seed * 0x9E3779B97F4A7C15ULL + 12345);
    ifstream in(argv[1]); vector<Puz> ps; Puz p; while (readPuz(in, p)) ps.push_back(p);
    // blocks with the same id after the first one are extra lineages: their values join the start set (union)
    vector<int> firstOf; map<string, int> pos; vector<vector<vector<array<int, 4>>>> extras;
    for (size_t i = 0; i < ps.size(); i++) {
        auto itp = pos.find(ps[i].id);
        if (itp == pos.end()) { pos[ps[i].id] = (int)firstOf.size(); firstOf.push_back((int)i); extras.push_back({}); }
        else extras[itp->second].push_back(ps[i].prog);
    }
    if (secs < 0) {   // scheduler test: can we re-schedule each input value set into the register limit?
        for (size_t g = 0; g < firstOf.size(); g++) {
            Puz& q = ps[firstOf[g]]; vector<u64> vals; replay(q, q.prog, &vals);
            HSet seen; seen.reserve(vals.size() * 2 + 16); for (u64 s0 : q.S) seen.insert(s0);
            vector<u64> V; for (u64 v : vals) if (seen.insert(v)) V.push_back(v);
            double t0 = nowSec(); Sched S1(q); vector<array<int, 4>> o1; bool ok1 = S1.run(V, o1, 40, 60000, false); double t1 = nowSec();
            Sched S2(q); vector<array<int, 4>> o2; bool ok2 = ok1 || S2.run(V, o2, 0, 60000, true); double t2 = nowSec();
            fprintf(stderr, "SCHED %s n=%zu list+anneal=%d (%.2fs) beam=%d (%.2fs)\n", q.id.c_str(), V.size(), ok1, t1 - t0, ok2, t2 - t1);
        }
        return 0;
    }
    FILE* out = fopen(argv[2], "a");
    for (size_t g = 0; g < firstOf.size(); g++) {
        Puz& q = ps[firstOf[g]];
        Walker W(q); W.pUp = pup; W.maxH = maxH; W.pPlatSearch = pps; W.pPlatAcc = ppa; W.pDeep = pdeep; W.noReg = noreg; W.useRemat = useRemat;
        W.run(secs, extras[g]);
        if (W.bestCost < (int)q.prog.size() && !W.bestProg.empty()) {
            vector<u64> chk; if (!replay(q, W.bestProg, &chk)) { fprintf(stderr, "  [%s] BUG: emitted program fails replay\n", q.id.c_str()); continue; }
            fprintf(out, "R %s %d\n", q.id.c_str(), (int)W.bestProg.size());
            for (auto& x : W.bestProg) fprintf(out, "%c %d %d %d\n", (char)x[0], x[1], x[2], x[3]);
            fflush(out);
        }
    }
    fclose(out);
    return 0;
}
