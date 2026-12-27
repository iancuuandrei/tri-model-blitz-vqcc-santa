// construct: from-scratch multi-target constructor for Santa 2026 (opus55 clean-room construct run).
// Reads P blocks (only the puzzle part is used: starts, targets, limit; the incumbent length is just a reference) and
// writes fresh programs built from the starting values alone. Nothing from any other program is used.
//
// Construction (register file of 48, every write is a real instruction):
//  1. shared middle layer: a small backbone of values spread over magnitudes (prime/radix-like products of starts,
//     their squares and sums), chosen greedily to maximise how many targets become "near" (divisible / close).
//  2. targets in a randomised order; each target t is derived from the live registers by an exact depth <= 3 search
//     (meet in the middle over the one-op set R1 of the live values: t = a.b, t = a.(b.c), t = (a.b).(c.d), ...),
//     exact division included. If none exists, a shrink step peels t = a*q + r / a*q - r / q*a / q + a with a, r live or in
//     R1 such that q is as small as possible (most bits removed per instruction), and q is built recursively first.
//  3. eviction: least recently used live value that no pending derivation needs; backbone values are kept longer.
// Many randomised restarts per puzzle (target order, backbone size, shrink choice); the shortest valid program wins.
// Output: "R <id> <seed_len> <n>" blocks with the best fresh program (even if longer than the seed), stats to stderr.
#include <bits/stdc++.h>
#include "remat.h"
using namespace std;
typedef unsigned long long u64; typedef unsigned __int128 u128;

struct Puz { string id; vector<u64> S, T; u64 L; int R, n0; };
static bool readP(istream& in, Puz& p) {
    string tag; if (!(in >> tag) || tag != "P") return false;
    int k, m; in >> p.id >> k; p.S.resize(k); for (auto& x : p.S) in >> x; in >> m; p.T.resize(m); for (auto& x : p.T) in >> x;
    in >> p.L >> p.R >> p.n0; for (int i = 0; i < p.n0; i++) { string op; int a, b, d; in >> op >> a >> b >> d; }
    return (bool)in;
}
static remat::Rng rng(1);
static inline bool ap(char op, u64 a, u64 b, u64 L, u64& r) { return remat::apply(op, a, b, L, r); }
static const char OPS[4] = {'+', '-', '*', '/'};

struct Builder {
    const Puz& P; int R;
    vector<u64> reg; vector<char> live; vector<long long> stamp; vector<char> keep; long long clock = 0;
    vector<remat::Op4> prog; unordered_set<u64> covered; int budget;
    explicit Builder(const Puz& p, int bud) : P(p), R(p.R), reg(p.R, 0), live(p.R, 0), stamp(p.R, 0), keep(p.R, 0), budget(bud) {
        for (size_t i = 0; i < P.S.size(); i++) { reg[i] = P.S[i]; live[i] = 1; covered.insert(P.S[i]); }
    }
    int find(u64 v) const { for (int r = 0; r < R; r++) if (live[r] && reg[r] == v) return r; return -1; }
    int victim(const vector<int>& protect) {
        int best = -1; long long bs = LLONG_MAX;
        for (int r = 0; r < R; r++) {
            if (!live[r]) return r;
            bool pr = false; for (int q : protect) if (q == r) pr = true; if (pr) continue;
            long long s = stamp[r] + (keep[r] ? 40 : 0);
            if (s < bs) { bs = s; best = r; }
        }
        return best;
    }
    // emit v = reg[a] op reg[b]; returns register of v
    int emit(char op, int a, int b, const vector<int>& protect) {
        u64 v; if (!ap(op, reg[a], reg[b], P.L, v)) return -1;
        int ex = find(v); if (ex >= 0) { stamp[ex] = ++clock; return ex; }
        vector<int> pr = protect; pr.push_back(a); pr.push_back(b);
        int d = victim(pr); if (d < 0) return -1;
        prog.push_back({op, a, b, d}); reg[d] = v; live[d] = 1; keep[d] = 0; stamp[d] = ++clock; stamp[a] = stamp[b] = clock; covered.insert(v);
        return d;
    }
    // one-op set of the live registers: value -> (a, b, op)
    struct E1 { int a, b; char op; };
    unordered_map<u64, E1> R1; vector<u64> R1v;
    void buildR1() {
        R1.clear(); R1v.clear(); R1.reserve(R * R * 3);
        vector<int> L; for (int r = 0; r < R; r++) if (live[r]) L.push_back(r);
        for (size_t i = 0; i < L.size(); i++) for (size_t j = i; j < L.size(); j++) {
            int a = L[i], b = L[j]; u64 x = reg[a], y = reg[b], v;
            auto put = [&](u64 v2, int p, int q, char o) { if (R1.emplace(v2, E1{p, q, o}).second) R1v.push_back(v2); };
            if (ap('+', x, y, P.L, v)) put(v, a, b, '+');
            if (x > y && ap('-', x, y, P.L, v)) put(v, a, b, '-'); else if (y > x && ap('-', y, x, P.L, v)) put(v, b, a, '-');
            if (ap('*', x, y, P.L, v)) put(v, a, b, '*');
            if (x >= y) { if (ap('/', x, y, P.L, v)) put(v, a, b, '/'); } else if (ap('/', y, x, P.L, v)) put(v, b, a, '/');
        }
    }
    // all (w, op, order) with t = w op c or t = c op w; calls f(w, op, wFirst)
    template <class F> void inv(u64 t, u64 c, F f) {
        if (t > c) f(t - c, '+', true);            // t = w + c
        if (c > t) f(c - t, '-', false);           // t = c - w
        if (t <= P.L - c) f(t + c, '-', true);     // t = w - c
        if (c > 1 && t % c == 0) f(t / c, '*', true);   // t = w * c
        if (c > t && c % t == 0) f(c / t, '/', false);  // t = c / w
        if (c > 1 && (u128)t * c <= P.L) f(t * c, '/', true);   // t = w / c
    }
    // materialise an R1 value (or a live one) into a register
    int mat(u64 v, vector<int> protect) {
        int r = find(v); if (r >= 0) { stamp[r] = ++clock; return r; }
        auto it = R1.find(v); if (it == R1.end()) return -1;
        E1 e = it->second; if (!live[e.a] || !live[e.b]) return -1;
        u64 chk; if (!ap(e.op, reg[e.a], reg[e.b], P.L, chk) || chk != v) return -1;
        return emit(e.op, e.a, e.b, protect);
    }
    int combine(u64 t, int rw, int rc, char op, bool wFirst, vector<int> protect) {
        return wFirst ? emit(op, rw, rc, protect) : emit(op, rc, rw, protect);
    }
    // exact search depth <= 3 from the live registers; emits and returns the register of t, or -1
    int exact(u64 t, int maxd) {
        int r = find(t); if (r >= 0) return r;
        buildR1();
        vector<int> L; for (int q = 0; q < R; q++) if (live[q]) L.push_back(q);
        // depth 1
        if (R1.count(t)) return mat(t, {});
        if (maxd < 2) return -1;
        // depth 2: t = w op c, c live, w in R1
        for (int c : L) {
            int res = -1; u64 cv = reg[c];
            inv(t, cv, [&](u64 w, char op, bool wf) { if (res >= 0) return; if (R1.count(w)) { int rw = mat(w, {c}); if (rw >= 0 && live[c] && reg[c] == cv) res = combine(t, rw, c, op, wf, {}); } });
            if (res >= 0) return res;
        }
        if (maxd < 3) return -1;
        // depth 3a: t = w op y, w and y both in R1
        for (u64 y : R1v) {
            int res = -1;
            inv(t, y, [&](u64 w, char op, bool wf) {
                if (res >= 0 || !R1.count(w)) return;
                E1 ey = R1[y], ew = R1[w]; (void)ey; (void)ew;
                int ry = mat(y, {}); if (ry < 0) return;
                int rw = mat(w, {ry}); if (rw < 0) return;
                if (reg[ry] != y) return;
                res = combine(t, rw, ry, op, wf, {});
            });
            if (res >= 0) return res;
        }
        // depth 3b: t = w op c, w = x op' c', x in R1 (c, c' live)
        for (int c : L) {
            int res = -1; u64 cv = reg[c];
            inv(t, cv, [&](u64 w, char op, bool wf) {
                if (res >= 0) return;
                for (int c2 : L) {
                    if (res >= 0) return; u64 c2v = reg[c2];
                    inv(w, c2v, [&](u64 x, char op2, bool wf2) {
                        if (res >= 0 || !R1.count(x)) return;
                        int rx = mat(x, {c, c2}); if (rx < 0 || reg[c] != cv || reg[c2] != c2v) return;
                        int rw = combine(w, rx, c2, op2, wf2, {c}); if (rw < 0 || reg[c] != cv) return;
                        res = combine(t, rw, c, op, wf, {});
                    });
                }
            });
            if (res >= 0) return res;
        }
        return -1;
    }
    // shrink step: pick a decomposition t = f(q, a[, r]) with the smallest q per instruction, build q, then t
    int build(u64 t, int depth) {
        if ((int)prog.size() > budget) return -1;
        int r = exact(t, depth > 6 ? 2 : 3); if (r >= 0) return r;
        if (depth > 12) return -1;
        buildR1();
        vector<int> L; for (int q = 0; q < R; q++) if (live[q]) L.push_back(q);
        struct Cand { double score; int kind; u64 q, a, rr; char op; };
        vector<Cand> C;
        double tb = log2((double)t);
        auto consider = [&](u64 q, int ops, int kind, u64 a, u64 rr, char op) {
            if (q < 2) return; double gain = tb - log2((double)q); if (gain <= 0.5) return;
            C.push_back({gain / ops + 0.6 * rng.u(), kind, q, a, rr, op});
        };
        // a from live (cost 0) or R1 (cost 1)
        vector<pair<u64, int>> A; for (int x : L) A.push_back({reg[x], 0});
        for (size_t k = 0; k < R1v.size(); k += 1 + R1v.size() / 3000) A.push_back({R1v[k], 1});
        for (auto& [a, ca] : A) {
            if (a < 2) continue;
            if (t % a == 0) consider(t / a, 1 + ca, 0, a, 0, '*');            // t = q * a
            if (t > a) consider(t - a, 1 + ca, 1, a, 0, '+');                  // t = q + a (q = t - a), useful when a ~ t
            // t = q*a + r with r live: q = (t - r) / a
            u64 m = t % a;
            for (int x : L) { u64 rv = reg[x]; if (rv < t && rv % a == m && rv != 0) consider((t - rv) / a, 2 + ca, 2, a, rv, '+'); }
            // t = q*a - r: q = (t + r) / a
            for (int x : L) { u64 rv = reg[x]; if (t <= P.L - rv && (t + rv) % a == 0) consider((t + rv) / a, 2 + ca, 3, a, rv, '-'); }
            // t = q*a + r with r = t mod a built later from R1 (cost 1)
            if (m && R1.count(m)) consider(t / a, 3 + ca, 4, a, m, '+');
            if (m && R1.count(a - m)) consider(t / a + 1, 3 + ca, 5, a, a - m, '-');
        }
        if (C.empty()) return -1;
        sort(C.begin(), C.end(), [](const Cand& x, const Cand& y) { return x.score > y.score; });
        for (int pick = 0; pick < (int)C.size() && pick < 3; pick++) {
            Cand c = C[pick];
            size_t mark = prog.size(); auto sreg = reg; auto slive = live; auto sst = stamp; auto skeep = keep; auto scov = covered;
            int rq = build(c.q, depth + 1);
            if (rq >= 0 && reg[rq] == c.q) {
                stamp[rq] = ++clock; keep[rq] = 0;
                buildR1();
                int ra = mat(c.a, {rq});
                if (ra >= 0 && reg[rq] == c.q) {
                    int res = -1;
                    if (c.kind == 0) res = emit('*', rq, ra, {});
                    else if (c.kind == 1) res = emit('+', rq, ra, {});
                    else {
                        int rm = emit('*', rq, ra, {});
                        if (rm >= 0) {
                            buildR1();
                            int rr = mat(c.rr, {rm});
                            if (rr >= 0 && reg[rm] == c.q * c.a) res = emit(c.op, rm, rr, {});
                        }
                    }
                    if (res >= 0 && reg[res] == t) return res;
                }
            }
            prog.resize(mark); reg = sreg; live = slive; stamp = sst; keep = skeep; covered = scov;   // undo and try the next decomposition
        }
        return -1;
    }
    // backbone: grow a middle layer of values spread over magnitudes from the starts (products, squares, sums)
    void backbone(int K, double maxBits) {
        for (int k = 0; k < K; k++) {
            buildR1();
            double want = 2.0 + (maxBits - 2.0) * (k + 1.0) / (K + 1.0) + rng.u() * 2.0;
            u64 bestv = 0; double bs = 1e18;
            for (u64 v : R1v) { if (v < 2 || covered.count(v)) continue; double s = fabs(log2((double)v) - want) + 0.3 * rng.u(); if (s < bs) { bs = s; bestv = v; } }
            if (!bestv) break;
            int r = mat(bestv, {}); if (r >= 0) keep[r] = 1;
        }
    }
};

int main(int argc, char** argv) {
    double secs = argc > 1 ? atof(argv[1]) : 5; u64 seed = argc > 2 ? strtoull(argv[2], 0, 10) : 1;
    bool jfmt = argc > 3 && string(argv[3]) == "J";
    rng = remat::Rng(seed * 0x9E3779B97F4A7C15ULL + 7);
    Puz p;
    while (readP(cin, p)) {
        auto t0 = chrono::steady_clock::now(); auto el = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };
        vector<remat::Op4> best; int tries = 0, okc = 0;
        double mb = 0; for (u64 t : p.T) mb = max(mb, log2((double)t));
        while (el() < secs) {
            tries++;
            Builder B(p, p.n0 > 0 ? (int)(p.n0 * 1.6) + 40 : 14 * (int)p.T.size() + 60);
            int K = (int)rng(14); B.backbone(K, min(32.0, mb / 2 + 2));
            vector<u64> todo; for (u64 t : p.T) if (!B.covered.count(t)) todo.push_back(t);
            int mode = (int)rng(3);
            if (mode == 0) sort(todo.begin(), todo.end()); else { for (size_t i = todo.size(); i > 1; i--) swap(todo[i - 1], todo[rng(i)]); }
            bool ok = true;
            for (size_t i = 0; i < todo.size() && ok; i++) {
                if (B.covered.count(todo[i])) continue;
                int r = B.build(todo[i], 0);
                if (r < 0 || !B.covered.count(todo[i])) ok = false;
                if (!best.empty() && B.prog.size() >= best.size()) ok = false;
            }
            if (!ok) continue;
            if (!remat::replayOK(p.S, p.T, p.L, p.R, B.prog)) continue;
            okc++;
            if (best.empty() || B.prog.size() < best.size()) best = B.prog;
        }
        if (!best.empty() && jfmt) {   // job format for the cooling engine (fresh lineage start)
            printf("J %s 1 %llu %zu\n", p.id.c_str(), (unsigned long long)(seed * 1000003ULL + tries), best.size());
            for (auto& I : best) printf("%c %d %d %d\n", I.op, I.a, I.b, I.d);
            fflush(stdout);
        } else if (!best.empty()) {
            printf("R %s %d %zu\n", p.id.c_str(), p.n0, best.size());
            for (auto& I : best) printf("%c %d %d %d\n", I.op, I.a, I.b, I.d);
            fflush(stdout);
        }
        fprintf(stderr, "%s seed_len %d fresh %d tries %d ok %d %.1fs\n", p.id.c_str(), p.n0, best.empty() ? -1 : (int)best.size(), tries, okc, el());
    }
}
