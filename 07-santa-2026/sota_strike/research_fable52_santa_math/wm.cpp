// wm.cpp -- WINDOW-MITM engine (research prototype, Fable 5.2)
//
// Exact meet-in-the-middle oracle over the LIVE REGISTER WINDOW of the 48-register Elf machine:
//   given a pool P (the values currently held in registers), computes for any value y the minimum
//   number of NEW instructions d such that y is the root of an expression tree whose leaves are in P
//   (exhaustive for d <= Dex, structured "a*b +- c" shapes beyond), and returns the tree.
// Modes:
//   capacity : measure P(min cost = d) for uniform random targets and for the real remaining targets
//   construct: forward, register-exact synthesis of a whole puzzle (greedy / lookahead)
//
// Build: g++ -O2 -std=c++17 -march=native -o wm.exe wm.cpp -lpthread
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <functional>
#include <array>
#include <climits>
using namespace std;
typedef unsigned long long u64;
typedef unsigned __int128 u128;

static inline double now() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

struct Step { u64 v; char op; u64 a, b; };          // v = a op b

struct Ent { u64 key, a, b; uint8_t cost; char op; };

static inline u64 hmix(u64 x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}

struct LvlMap {
    vector<Ent> t; u64 mask = 0; size_t n = 0;
    void init(int logcap) { t.assign((size_t)1 << logcap, Ent{0, 0, 0, 255, 0}); mask = ((u64)1 << logcap) - 1; n = 0; }
    inline const Ent* find(u64 k) const {
        u64 i = hmix(k) & mask;
        while (t[i].key) { if (t[i].key == k) return &t[i]; i = (i + 1) & mask; }
        return nullptr;
    }
    inline int cost(u64 k) const { const Ent* e = find(k); return e ? e->cost : 99; }
    // returns true if inserted as new key
    inline bool insert(u64 k, uint8_t cost, char op, u64 a, u64 b) {
        if (n * 10 > t.size() * 8) { vector<Ent> old; old.swap(t); t.assign(old.size() * 2, Ent{0, 0, 0, 255, 0}); mask = t.size() - 1; n = 0;
            for (auto& e : old) if (e.key) insert(e.key, e.cost, e.op, e.a, e.b); }
        u64 i = hmix(k) & mask;
        while (t[i].key) {
            if (t[i].key == k) { if (t[i].cost > cost) { t[i].cost = cost; t[i].op = op; t[i].a = a; t[i].b = b; } return false; }
            i = (i + 1) & mask;
        }
        t[i] = Ent{k, a, b, cost, op}; n++; return true;
    }
};

struct Bloom {
    vector<u64> w; u64 mask = 0;
    void init(int logbits) { w.assign((size_t)1 << (logbits - 6), 0); mask = ((u64)1 << logbits) - 1; }
    inline void add(u64 k) { u64 h = hmix(k); u64 a = h & mask, b = (h >> 32 | h << 32) & mask; w[a >> 6] |= 1ULL << (a & 63); w[b >> 6] |= 1ULL << (b & 63); }
    inline bool maybe(u64 k) const { u64 h = hmix(k); u64 a = h & mask, b = (h >> 32 | h << 32) & mask; return (w[a >> 6] >> (a & 63) & 1) && (w[b >> 6] >> (b & 63) & 1); }
};

static bool g_noDiv = false;
struct Cand { u64 z; char op; bool zLeft; };   // y = zLeft ? (z op x) : (x op z)

static inline int invForms(u64 y, u64 x, u64 L, Cand* c) {
    int n = 0;
    if (y > x) c[n++] = Cand{y - x, '+', true};                 // y = z + x
    if (x > y) c[n++] = Cand{x - y, '-', false};                // y = x - z
    { u64 s = y + x; if (s <= L) c[n++] = Cand{s, '-', true}; } // y = z - x
    if (x >= 2) {
        if (y % x == 0 && y / x >= 2) c[n++] = Cand{y / x, '*', true};   // y = z * x
        if (!g_noDiv) { u128 m = (u128)y * x; if (m <= (u128)L) c[n++] = Cand{(u64)m, '/', true}; }  // y = z / x
    }
    if (!g_noDiv && y >= 2 && x > y && x % y == 0) c[n++] = Cand{x / y, '/', false};  // y = x / z
    return n;
}

struct Engine {
    u64 L = 0;
    vector<u64> P;                 // pool = live window
    LvlMap lvl;                    // value -> min cost <= 2 with derivation
    vector<u64> V1, V2;            // values of cost exactly 1 / 2
    Bloom b11;                     // V1 o V1 (cost-3 balanced split)
    bool useBloom = true;
    mutable atomic<u64> lookups{0};

    void add1(u64 v, char op, u64 a, u64 b) { if (v >= 1 && v <= L && lvl.insert(v, 1, op, a, b)) V1.push_back(v); }
    void add2(u64 v, char op, u64 a, u64 b) { if (v >= 1 && v <= L && lvl.insert(v, 2, op, a, b)) V2.push_back(v); }

    void build(const vector<u64>& pool, u64 limit, bool withBloom = true) {
        L = limit; P = pool; sort(P.begin(), P.end()); P.erase(unique(P.begin(), P.end()), P.end());
        size_t K = P.size();
        size_t est = (size_t)(1.6 * K * (K + 1) * K * 2.2) + 1024;      // generous bound on |V<=2| (measured: <= 0.25M at K=48)
        int lc = 12; while (((size_t)1 << lc) < est * 3 / 2 && lc < 21) lc++;
        lvl.init(lc); V1.clear(); V2.clear();
        for (u64 p : P) lvl.insert(p, 0, 0, 0, 0);
        for (size_t i = 0; i < K; i++) for (size_t j = i; j < K; j++) {
            u64 a = P[i], b = P[j];                       // a <= b
            { u64 s = a + b; if (s <= L) add1(s, '+', a, b); }
            if (b > a) add1(b - a, '-', b, a);
            { u128 m = (u128)a * b; if (m <= (u128)L) add1((u64)m, '*', a, b); }
            if (!g_noDiv && b % a == 0) add1(b / a, '/', b, a);
        }
        size_t n1 = V1.size();
        for (size_t i = 0; i < n1; i++) {
            u64 x = V1[i];
            // x o x
            { u64 s = x + x; if (s <= L) add2(s, '+', x, x); }
            { u128 m = (u128)x * x; if (m <= (u128)L) add2((u64)m, '*', x, x); }
            for (u64 p : P) {
                { u64 s = x + p; if (s <= L) add2(s, '+', x, p); }
                if (x > p) add2(x - p, '-', x, p); else if (p > x) add2(p - x, '-', p, x);
                { u128 m = (u128)x * p; if (m <= (u128)L) add2((u64)m, '*', x, p); }
                if (!g_noDiv && x % p == 0) add2(x / p, '/', x, p);
                if (!g_noDiv && p % x == 0) add2(p / x, '/', p, x);
            }
        }
        useBloom = withBloom;
        if (withBloom) {
            b11.init(28);
            for (size_t i = 0; i < n1; i++) {
                u64 a = V1[i];
                for (size_t j = i + 1; j < n1; j++) {
                    u64 b = V1[j];
                    u64 s = a + b; if (s <= L) b11.add(s);
                    b11.add(a > b ? a - b : b - a);
                    u128 m = (u128)a * b; if (m <= (u128)L) b11.add((u64)m);
                    if (!g_noDiv) { if (a > b) { if (a % b == 0) b11.add(a / b); } else if (b % a == 0) b11.add(b / a); }
                }
            }
        }
    }

    void emitLow(u64 v, vector<Step>& out) const {
        const Ent* e = lvl.find(v);
        if (!e || e->cost == 0) return;
        emitLow(e->a, out); if (e->b != e->a) emitLow(e->b, out);
        out.push_back(Step{v, e->op, e->a, e->b});
    }
    static inline Step mk(u64 y, const Cand& c, u64 x) { return c.zLeft ? Step{y, c.op, c.z, x} : Step{y, c.op, x, c.z}; }

    // is y computable with <= d new ops as a tree over the pool?  (exhaustive for all tree shapes)
    bool reach(u64 y, int d, vector<Step>& out) const {
        const Ent* e = lvl.find(y);
        if (e && e->cost <= d) { emitLow(y, out); return true; }
        if (d <= 2) return false;
        Cand c[6];
        if (d == 3) {
            for (u64 p : P) { int n = invForms(y, p, L, c);
                for (int k = 0; k < n; k++) { const Ent* f = lvl.find(c[k].z); if (f && f->cost <= 2) { emitLow(c[k].z, out); out.push_back(mk(y, c[k], p)); return true; } } }
            if (!useBloom || b11.maybe(y)) {
                for (u64 x : V1) { int n = invForms(y, x, L, c);
                    for (int k = 0; k < n; k++) { const Ent* f = lvl.find(c[k].z); if (f && f->cost <= 1) { emitLow(c[k].z, out); emitLow(x, out); out.push_back(mk(y, c[k], x)); return true; } } }
            }
            return false;
        }
        // split (2 | d-3)
        if (d >= 5) {
            for (u64 x : V2) { int n = invForms(y, x, L, c);
                for (int k = 0; k < n; k++) { if (reach(c[k].z, d - 3, out)) { emitLow(x, out); out.push_back(mk(y, c[k], x)); return true; } } }
        }
        // split (1 | d-2)
        for (u64 x : V1) { int n = invForms(y, x, L, c);
            for (int k = 0; k < n; k++) { if (reach(c[k].z, d - 2, out)) { emitLow(x, out); out.push_back(mk(y, c[k], x)); return true; } } }
        // split (0 | d-1)
        for (u64 p : P) { int n = invForms(y, p, L, c);
            for (int k = 0; k < n; k++) { if (reach(c[k].z, d - 1, out)) { out.push_back(mk(y, c[k], p)); return true; } } }
        return false;
    }
    // minimum cost (iterative deepening); -1 if > cap
    int minReach(u64 y, int cap, vector<Step>& out) const {
        for (int d = 0; d <= cap; d++) { size_t s = out.size(); if (reach(y, d, out)) return d; out.resize(s); }
        return -1;
    }

    // structured search T = a*b (+|-) c with a in V<=2; iterative deepening on the total budget
    int prodSearch(u64 T, int lo, int hi, int subcap, vector<Step>& best) const {
        vector<Step> tmp;
        for (int budget = lo; budget <= hi; budget++) {
            for (int pass = 0; pass < 3; pass++) {
                const vector<u64>& A = pass == 0 ? P : pass == 1 ? V1 : V2; int ca = pass;
                if (ca + 3 > budget) continue;
                for (u64 a : A) {
                    if (a < 2 || a >= T) continue;
                    u64 q = T / a, rem = T - q * a;
                    for (int o = 0; o < 2; o++) {
                        u64 b, cc; char sg;
                        if (o == 0) { b = q; cc = rem; sg = '+'; }
                        else { if (rem == 0) break; b = q + 1; cc = a - rem; sg = '-'; if ((u128)a * b > (u128)L) break; }
                        if (b < 2) continue;
                        int cb = (b == a) ? 0 : lvl.cost(b);
                        if (cc == 0) {
                            int capb = min(subcap, budget - 1 - ca);
                            if (capb < 0) continue;
                            tmp.clear();
                            if (cb <= 2 ? cb <= capb : (capb >= 3 && reach(b, capb, tmp))) {
                                if (cb <= 2) emitLow(b, tmp);
                                emitLow(a, tmp); tmp.push_back(Step{T, '*', a, b});
                                best = tmp; return budget;
                            }
                            continue;
                        }
                        int c2 = (cc == a || cc == b) ? 0 : lvl.cost(cc);
                        if (cb <= 2) {
                            int capc = min(subcap, budget - 2 - ca - cb);
                            if (capc < 0) continue;
                            tmp.clear();
                            bool ok = c2 <= 2 ? c2 <= capc : (capc >= 3 && reach(cc, capc, tmp));
                            if (!ok) continue;
                            if (c2 <= 2) emitLow(cc, tmp);
                            emitLow(a, tmp); emitLow(b, tmp);
                            u64 X = a * b; tmp.push_back(Step{X, '*', a, b});
                            if (sg == '+') tmp.push_back(Step{T, '+', X, cc}); else tmp.push_back(Step{T, '-', X, cc});
                            best = tmp; return budget;
                        } else if (c2 <= 2) {
                            int capb = min(subcap, budget - 2 - ca - c2);
                            if (capb < 3) continue;
                            tmp.clear();
                            if (!reach(b, capb, tmp)) continue;
                            emitLow(cc, tmp); emitLow(a, tmp);
                            u64 X = a * b; tmp.push_back(Step{X, '*', a, b});
                            if (sg == '+') tmp.push_back(Step{T, '+', X, cc}); else tmp.push_back(Step{T, '-', X, cc});
                            best = tmp; return budget;
                        }
                    }
                }
            }
        }
        return -1;
    }
};

// ---------------------------------------------------------------------------------------------
// tree solver on top of the oracle: exact up to Dex, structured to Dprod, recursive deep fallback
struct Solver {
    const Engine* E; int Dex = 5, Dprod = 10, subcap = 4; double gbits = 7.0;
    double est(u64 v) const {
        int c = E->lvl.cost(v); if (c <= 2) return c;
        double b = log2((double)v);
        return max(3.0, (b + 1.0) / gbits);
    }
    // dedup steps: keep first occurrence of every value not already in the pool
    static int distinctNew(const Engine* E, vector<Step>& st) {
        unordered_set<u64> seen; vector<Step> o;
        for (auto& s : st) { if (E->lvl.cost(s.v) == 0) continue; if (seen.insert(s.v).second) o.push_back(s); }
        st.swap(o); return (int)st.size();
    }
    int solve(u64 T, vector<Step>& out, int maxDepthRec = 6, bool allowDeep = true) const {
        out.clear();
        int d = E->minReach(T, Dex, out);
        if (d >= 0) return distinctNew(E, out);
        out.clear();
        int p = E->prodSearch(T, Dex + 1, Dprod, subcap, out);
        if (p >= 0) return distinctNew(E, out);
        if (!allowDeep || maxDepthRec <= 0) return -1;
        // deep fallback: choose a (cost<=2) minimising est; recurse on b and c
        double bestE = 1e18; u64 ba = 0, bb = 0, bc = 0; char bs = '+';
        for (int pass = 0; pass < 3; pass++) {
            const vector<u64>& A = pass == 0 ? E->P : pass == 1 ? E->V1 : E->V2;
            for (u64 a : A) {
                if (a < 2 || a >= T) continue;
                u64 q = T / a, rem = T - q * a;
                for (int o = 0; o < 2; o++) {
                    u64 b, cc; char sg;
                    if (o == 0) { b = q; cc = rem; sg = '+'; }
                    else { if (rem == 0) break; b = q + 1; cc = a - rem; sg = '-'; if ((u128)a * b > (u128)E->L) break; }
                    if (b < 2) continue;
                    double e = pass + 2 + (b == a ? 0 : est(b)) + (cc == 0 ? -1 : ((cc == a || cc == b) ? 0 : est(cc)));
                    if (e < bestE) { bestE = e; ba = a; bb = b; bc = cc; bs = sg; }
                }
            }
        }
        if (ba == 0) return -1;
        vector<Step> sb, sc;
        if (solve(bb, sb, maxDepthRec - 1) < 0) return -1;
        if (bc && solve(bc, sc, maxDepthRec - 1) < 0) return -1;
        out.clear();
        E->emitLow(ba, out);
        out.insert(out.end(), sb.begin(), sb.end());
        out.insert(out.end(), sc.begin(), sc.end());
        u64 X = ba * bb;
        if (bc == 0) out.push_back(Step{T, '*', ba, bb});
        else { out.push_back(Step{X, '*', ba, bb}); out.push_back(Step{T, bs, X, bc}); }
        return distinctNew(E, out);
    }
};

// ---------------------------------------------------------------------------------------------
struct Puzzle { u64 L; vector<u64> starts, targets; };

static bool readPuzzle(const char* path, Puzzle& z) {
    FILE* f = fopen(path, "r"); if (!f) return false;
    int k, m; if (fscanf(f, "%llu", &z.L) != 1) return false;
    if (fscanf(f, "%d", &k) != 1) return false; z.starts.resize(k); for (auto& s : z.starts) if (fscanf(f, "%llu", &s) != 1) return false;
    if (fscanf(f, "%d", &m) != 1) return false; z.targets.resize(m); for (auto& s : z.targets) if (fscanf(f, "%llu", &s) != 1) return false;
    fclose(f); return true;
}

static void parallelFor(int n, int threads, const function<void(int)>& fn) {
    atomic<int> next{0}; vector<thread> th;
    for (int t = 0; t < threads; t++) th.emplace_back([&]() { for (;;) { int i = next.fetch_add(1); if (i >= n) break; fn(i); } });
    for (auto& t : th) t.join();
}

// ---------------------------------------------------------------------------------------------
// capacity mode: pool = given values; sample random targets in [lo, L]; histogram of min cost
static int runCapacity(int argc, char** argv) {
    // wm capacity <poolfile> <nsamples> <Dmax> <threads> [seed]
    Puzzle z; if (!readPuzzle(argv[2], z)) { fprintf(stderr, "bad input\n"); return 1; }
    int ns = atoi(argv[3]), Dmax = atoi(argv[4]), threads = atoi(argv[5]); u64 seed = argc > 6 ? atoll(argv[6]) : 1;
    int deep = argc > 7 ? atoi(argv[7]) : 0;   // deep>0: also run the structured a*b+-c search up to this total cost
    if (argc > 8 && atoi(argv[8])) g_noDiv = true;
    Engine E; double t0 = now(); E.build(z.starts, z.L);
    printf("pool K=%zu  L=%llu (%.1f bits)  |V1|=%zu |V2|=%zu  build %.2fs\n", E.P.size(), z.L, log2((double)z.L), E.V1.size(), E.V2.size(), now() - t0);
    // density of V<=2 by bit size
    { vector<int> h1(66, 0), h2(66, 0);
      for (u64 v : E.V1) h1[(int)log2((double)v)]++; for (u64 v : E.V2) h2[(int)log2((double)v)]++;
      printf("V1 by bits:"); for (int b = 0; b < 64; b++) if (h1[b]) printf(" %d:%d", b, h1[b]); printf("\n");
      printf("V2 by bits:"); for (int b = 0; b < 64; b++) if (h2[b]) printf(" %d:%d", b, h2[b]); printf("\n"); }
    mt19937_64 rng(seed);
    u64 lo = z.L / 10;
    vector<u64> S(ns); for (auto& s : S) s = lo + rng() % (z.L - lo);
    vector<int> res(ns, -1); Solver so; so.E = &E; so.Dex = Dmax;
    t0 = now();
    vector<array<int, 4>> opc(ns, array<int, 4>{0, 0, 0, 0});
    int top = max(Dmax, deep);
    parallelFor(ns, threads, [&](int i) { vector<Step> o; int r = E.minReach(S[i], Dmax, o);
        if (r < 0 && deep > Dmax) { o.clear(); r = E.prodSearch(S[i], Dmax + 1, deep, 4, o); if (r >= 0) r = Solver::distinctNew(&E, o); }
        res[i] = r; if (r >= 0) for (auto& s : o) opc[i][s.op == '+' ? 0 : s.op == '-' ? 1 : s.op == '*' ? 2 : 3]++; });
    vector<int> hist(top + 2, 0); for (int r : res) hist[r < 0 ? top + 1 : r]++;
    printf("random targets in [L/10,L]: n=%d  time %.1fs  noDiv=%d  (d<=%d exhaustive%s)\n", ns, now() - t0, (int)g_noDiv, Dmax, deep > Dmax ? "; beyond: structured a*b+-c upper bound" : "");
    double cum = 0, mean = 0; for (int d = 0; d <= top + 1; d++) { cum += hist[d]; mean += (double)d * hist[d]; printf("  d%s%d: %d  (cum %.4f)\n", d > top ? ">" : "=", d > top ? top : d, hist[d], cum / ns); }
    printf("  mean cost (unreached counted as %d): %.3f\n", top + 1, mean / ns);
    { long t[4] = {0, 0, 0, 0}; for (auto& o : opc) for (int k = 0; k < 4; k++) t[k] += o[k]; long tt = t[0] + t[1] + t[2] + t[3];
      if (tt) printf("  op mix in found trees: + %.1f%%  - %.1f%%  * %.1f%%  / %.2f%%\n", 100.0 * t[0] / tt, 100.0 * t[1] / tt, 100.0 * t[2] / tt, 100.0 * t[3] / tt); }
    // real targets
    if (!z.targets.empty()) {
        int m = z.targets.size(); vector<int> r2(m, -1);
        parallelFor(m, threads, [&](int i) { vector<Step> o; int r = E.minReach(z.targets[i], Dmax, o);
            if (r < 0 && deep > Dmax) { o.clear(); r = E.prodSearch(z.targets[i], Dmax + 1, deep, 4, o); if (r >= 0) r = Solver::distinctNew(&E, o); } r2[i] = r; });
        printf("real targets (%d):", m); for (int i = 0; i < m; i++) printf(" %d", r2[i]); printf("\n");
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------
// forward constructor
struct Params {
    int Kmax = 44, Dex = 5, Dprod = 10, subcap = 4, threads = 6, verbose = 1, look = 0, lookTop = 3; u64 seed = 1; double gbits = 7.0;
    int regs = 48;
};

struct Machine {
    int regs; vector<u64> regVal; vector<int> freeR; unordered_map<u64, int> regOf;
    vector<array<int, 4>> prog;   // op, i, j, d
    void init(const vector<u64>& starts, int R) {
        regs = R; regVal.assign(R, 0); regOf.clear(); freeR.clear(); prog.clear();
        for (int i = R - 1; i >= (int)starts.size(); i--) freeR.push_back(i);
        for (size_t i = 0; i < starts.size(); i++) { regVal[i] = starts[i]; regOf[starts[i]] = (int)i; }
    }
    bool has(u64 v) const { return regOf.count(v) > 0; }
    void drop(u64 v) { auto it = regOf.find(v); if (it == regOf.end()) return; freeR.push_back(it->second); regVal[it->second] = 0; regOf.erase(it); }
    bool emit(const Step& s) {
        if (has(s.v)) return true;
        auto ia = regOf.find(s.a), ib = regOf.find(s.b);
        if (ia == regOf.end() || ib == regOf.end()) { fprintf(stderr, "emit: operand missing for %llu = %llu %c %llu\n", s.v, s.a, s.op, s.b); return false; }
        if (freeR.empty()) { fprintf(stderr, "emit: no free register\n"); return false; }
        int d = freeR.back(); freeR.pop_back();
        prog.push_back({(int)s.op, ia->second, ib->second, d});
        regVal[d] = s.v; regOf[s.v] = d; return true;
    }
    vector<u64> live() const { vector<u64> o; for (auto& kv : regOf) o.push_back(kv.first); sort(o.begin(), o.end()); return o; }
};

struct TState { u64 T; int cost = 99; vector<Step> tree; };

static void evalTargets(const Engine& E, const Params& pr, vector<TState>& ts, bool allowDeep) {
    Solver so; so.E = &E; so.Dex = pr.Dex; so.Dprod = pr.Dprod; so.subcap = pr.subcap; so.gbits = pr.gbits;
    parallelFor((int)ts.size(), pr.threads, [&](int i) {
        vector<Step> o; int c = so.solve(ts[i].T, o, 6, allowDeep);
        ts[i].cost = c < 0 ? 99 : c; ts[i].tree.swap(o);
    });
}

static int runConstruct(int argc, char** argv) {
    // wm construct <puzzlefile> <outfile> [key=value ...]
    Puzzle z; if (!readPuzzle(argv[2], z)) { fprintf(stderr, "bad input\n"); return 1; }
    Params pr;
    for (int i = 4; i < argc; i++) {
        string a = argv[i]; size_t e = a.find('='); if (e == string::npos) continue; string k = a.substr(0, e); double v = atof(a.c_str() + e + 1);
        if (k == "Kmax") pr.Kmax = (int)v; else if (k == "Dex") pr.Dex = (int)v; else if (k == "Dprod") pr.Dprod = (int)v; else if (k == "subcap") pr.subcap = (int)v;
        else if (k == "threads") pr.threads = (int)v; else if (k == "verbose") pr.verbose = (int)v; else if (k == "look") pr.look = (int)v; else if (k == "lookTop") pr.lookTop = (int)v;
        else if (k == "seed") pr.seed = (u64)v; else if (k == "gbits") pr.gbits = v;
    }
    double t0 = now();
    Machine M; M.init(z.starts, pr.regs);
    unordered_set<u64> startSet(z.starts.begin(), z.starts.end());
    vector<u64> remaining; for (u64 t : z.targets) if (!startSet.count(t)) remaining.push_back(t);
    unordered_map<u64, int> born, lastUse; int round = 0;
    for (u64 s : z.starts) { born[s] = 0; lastUse[s] = 0; }
    Engine E;
    while (!remaining.empty()) {
        round++;
        vector<u64> pool = M.live();
        E.build(pool, z.L);
        vector<TState> ts(remaining.size()); for (size_t i = 0; i < remaining.size(); i++) ts[i].T = remaining[i];
        evalTargets(E, pr, ts, false);
        int best = -1; for (size_t i = 0; i < ts.size(); i++) if (ts[i].cost < 99 && (best < 0 || ts[i].cost < ts[best].cost)) best = (int)i;
        if (best < 0) {   // nothing within the structured budget: deep fallback on every target, take the cheapest
            evalTargets(E, pr, ts, true);
            for (size_t i = 0; i < ts.size(); i++) if (ts[i].cost < 99 && (best < 0 || ts[i].cost < ts[best].cost)) best = (int)i;
            if (best < 0) { fprintf(stderr, "stuck: no target solvable\n"); return 2; }
        }
        // usage statistics of pool leaves across the remaining targets' current best trees
        unordered_map<u64, int> uses;
        for (auto& t : ts) if (t.cost < 99) for (auto& s : t.tree) { if (E.lvl.cost(s.a) == 0) uses[s.a]++; if (E.lvl.cost(s.b) == 0) uses[s.b]++; }
        for (auto& kv : uses) lastUse[kv.first] = round;
        // optional lookahead among the lookTop cheapest (cost == min) candidates
        TState& ch = ts[best];
        if (pr.verbose) {
            int c5 = 0; for (auto& t : ts) c5 += t.cost <= 5;
            fprintf(stderr, "round %d: pool %zu rem %zu  best cost %d (T %.1fb)  ops so far %zu  [<=5: %d]  %.1fs\n", round, pool.size(), remaining.size(), ch.cost, log2((double)ch.T), M.prog.size(), c5, now() - t0);
        }
        // emit the tree, evicting when registers run out
        unordered_set<u64> need;   // leaves still needed by the rest of this tree
        vector<Step> tree = ch.tree;
        for (size_t si = 0; si < tree.size(); si++) {
            if (M.freeR.empty()) {
                need.clear(); for (size_t k = si; k < tree.size(); k++) { need.insert(tree[k].a); need.insert(tree[k].b); }
                // evict the least useful live value not needed by the rest of the tree
                u64 victim = 0; long bestKey = LONG_MAX;
                for (u64 v : M.live()) {
                    if (need.count(v) || startSet.count(v)) continue;
                    long key = (long)uses[v] * 1000 + lastUse[v] * 10 + (born[v] == round ? 5 : 0);
                    if (key < bestKey) { bestKey = key; victim = v; }
                }
                if (!victim) { fprintf(stderr, "cannot evict\n"); return 3; }
                M.drop(victim);
            }
            if (!M.emit(tree[si])) return 4;
            born[tree[si].v] = round; lastUse[tree[si].v] = round;
        }
        // mark targets done (the chosen one + any that appeared as intermediates)
        { unordered_set<u64> made; for (auto& s : tree) made.insert(s.v);
          vector<u64> r2; for (u64 t : remaining) if (!made.count(t) && !M.has(t)) r2.push_back(t); remaining.swap(r2); }
        // shrink the pool to Kmax
        while ((int)M.regOf.size() > pr.Kmax) {
            u64 victim = 0; long bestKey = LONG_MAX;
            for (u64 v : M.live()) {
                if (startSet.count(v)) continue;
                long key = (long)uses[v] * 1000 + lastUse[v] * 10 + (born[v] == round ? 5 : 0);
                if (key < bestKey) { bestKey = key; victim = v; }
            }
            if (!victim) break;
            M.drop(victim);
        }
    }
    FILE* f = fopen(argv[3], "w");
    for (auto& p : M.prog) fprintf(f, "%c %d %d %d\n", (char)p[0], p[1], p[2], p[3]);
    fclose(f);
    printf("DONE ops=%zu time=%.1fs\n", M.prog.size(), now() - t0);
    return 0;
}


// ---------------------------------------------------------------------------------------------
// SAEP: annealing over the SHARED set S only; every target is completed EXACTLY (min private tree
// over starts U S) by the MITM oracle after every move.   cost = |S| + sum_i mincost(T_i | S)
struct SE { u64 v; char op; u64 a, b; };
struct AState {
    vector<SE> S; vector<int> c; vector<vector<Step>> tree; double cost = 1e18;
};
static inline bool applyOp(char op, u64 a, u64 b, u64 L, u64& r) {
    if (op == '+') { r = a + b; return r <= L; }
    if (op == '-') { if (a <= b) return false; r = a - b; return true; }
    if (op == '*') { u128 m = (u128)a * b; if (m > (u128)L) return false; r = (u64)m; return true; }
    if (b == 0 || a % b) return false; r = a / b; return r >= 1;
}
struct Annealer {
    Puzzle z; int Dex = 3; double pen = 3.0; int threads = 1; mt19937_64 rng;
    Engine E; unordered_set<u64> startSet, targetSet;
    vector<u64> poolOf(const vector<SE>& S) const { vector<u64> p = z.starts; for (auto& e : S) p.push_back(e.v); return p; }
    // evaluate: fills c/tree/cost.  Rebuilds the engine for starts U S.
    void evaluate(AState& st) {
        E.build(poolOf(st.S), z.L, false);
        int m = z.targets.size(); st.c.assign(m, 0); st.tree.assign(m, {});
        double tot = st.S.size();
        for (int i = 0; i < m; i++) {
            u64 T = z.targets[i];
            if (E.lvl.cost(T) == 0) { st.c[i] = 0; continue; }
            vector<Step> o; int d = E.minReach(T, Dex, o);
            if (d < 0) { st.c[i] = 99; tot += Dex + pen; }
            else { st.c[i] = Solver::distinctNew(&E, o); tot += st.c[i]; st.tree[i].swap(o); }
        }
        st.cost = tot;
    }
    // remove element index k (and re-derive / cascade its dependents). returns false if cascade too large
    bool removeElem(vector<SE>& S, int k, int maxCascade = 4) {
        vector<u64> gone; gone.push_back(S[k].v); S.erase(S.begin() + k);
        int casc = 0;
        for (size_t gi = 0; gi < gone.size(); gi++) {
            u64 s = gone[gi];
            for (size_t j = 0; j < S.size(); j++) {
                if (S[j].a != s && S[j].b != s) continue;
                // descendants of S[j] (must not be used to re-derive it)
                unordered_set<u64> desc; desc.insert(S[j].v);
                bool grow = true;
                while (grow) { grow = false; for (auto& e : S) if (!desc.count(e.v) && (desc.count(e.a) || desc.count(e.b))) { desc.insert(e.v); grow = true; } }
                vector<u64> pool; for (u64 p : z.starts) pool.push_back(p); for (auto& e : S) if (!desc.count(e.v)) pool.push_back(e.v);
                bool found = false; u64 d = S[j].v;
                for (size_t x = 0; x < pool.size() && !found; x++) for (size_t y = 0; y < pool.size() && !found; y++) {
                    u64 a = pool[x], b = pool[y], r;
                    static const char ops[4] = {'+', '-', '*', '/'};
                    for (int o = 0; o < 4; o++) { if ((o == 0 || o == 2) && x > y) continue; if (applyOp(ops[o], a, b, z.L, r) && r == d) { S[j].op = ops[o]; S[j].a = a; S[j].b = b; found = true; break; } }
                }
                if (!found) { if (++casc > maxCascade) return false; gone.push_back(d); S.erase(S.begin() + j); j--; }
            }
        }
        return true;
    }
    bool inPool(const vector<SE>& S, u64 v) const { if (startSet.count(v)) return true; for (auto& e : S) if (e.v == v) return true; return false; }
    void run(AState& cur, AState& best, long iters, double T0, double T1, double tlimit, int verbose) {
        evaluate(cur); best = cur; double t0 = now(); long acc = 0, imp = 0;
        for (long it = 0; it < iters; it++) {
            if ((it & 63) == 0 && now() - t0 > tlimit) break;
            double T = T0 * pow(T1 / T0, (double)it / max(1L, iters - 1));
            AState nx; nx.S = cur.S;
            int mv = rng() % 100; bool ok = true;
            auto doAdd = [&]() -> bool {
                // 60%: promote an internal node of some target tree (node with both operands in pool); else random V1
                E.build(poolOf(nx.S), z.L, false);     // engine for the *current nx.S* (needed after a remove)
                if (rng() % 100 < 60) {
                    vector<Step> cands;
                    for (size_t i = 0; i < z.targets.size(); i++) {
                        if (E.lvl.cost(z.targets[i]) == 0) continue;
                        vector<Step> o; int d = E.minReach(z.targets[i], Dex, o); if (d < 0) continue;
                        for (auto& s : o) if (E.lvl.cost(s.a) == 0 && E.lvl.cost(s.b) == 0) cands.push_back(s);
                    }
                    if (cands.empty()) return false;
                    Step s = cands[rng() % cands.size()]; nx.S.push_back(SE{s.v, s.op, s.a, s.b}); return true;
                } else {
                    if (E.V1.empty()) return false;
                    u64 v = E.V1[rng() % E.V1.size()]; const Ent* e = E.lvl.find(v);
                    nx.S.push_back(SE{v, e->op, e->a, e->b}); return true;
                }
            };
            if (mv < 40) { ok = doAdd(); }
            else if (mv < 75) { if (nx.S.empty()) continue; ok = removeElem(nx.S, rng() % nx.S.size()); }
            else { if (nx.S.empty()) continue; ok = removeElem(nx.S, rng() % nx.S.size()); if (ok) ok = doAdd(); }
            if (!ok) continue;
            evaluate(nx);
            double dE = nx.cost - cur.cost;
            if (dE <= 0 || (double)(rng() >> 11) / 9007199254740992.0 < exp(-dE / T)) {
                cur.S.swap(nx.S); cur.c.swap(nx.c); cur.tree.swap(nx.tree); cur.cost = nx.cost; acc++;
                if (cur.cost < best.cost - 1e-9) { best = cur; imp++; if (verbose) fprintf(stderr, "  it %ld T %.3f best %.1f |S|=%zu  %.0fs\n", it, T, best.cost, best.S.size(), now() - t0); }
            }
        }
        if (verbose) fprintf(stderr, "anneal done: accepted %ld improved %ld best %.1f time %.0fs\n", acc, imp, best.cost, now() - t0);
    }
};

static int runAnneal(int argc, char** argv) {
    // wm anneal <puzzlefile> <initSfile|-> <outfile> iters=.. T0=.. T1=.. Dex=.. seed=.. tlimit=..
    Annealer A; if (!readPuzzle(argv[2], A.z)) { fprintf(stderr, "bad input\n"); return 1; }
    long iters = 20000; double T0 = 0.6, T1 = 0.15, tlimit = 300; u64 seed = 1; int verbose = 1;
    for (int i = 5; i < argc; i++) {
        string a = argv[i]; size_t e = a.find('='); if (e == string::npos) continue; string k = a.substr(0, e); double v = atof(a.c_str() + e + 1);
        if (k == "iters") iters = (long)v; else if (k == "T0") T0 = v; else if (k == "T1") T1 = v; else if (k == "Dex") A.Dex = (int)v;
        else if (k == "seed") seed = (u64)v; else if (k == "tlimit") tlimit = v; else if (k == "verbose") verbose = (int)v; else if (k == "pen") A.pen = v;
    }
    A.rng.seed(seed); A.startSet.insert(A.z.starts.begin(), A.z.starts.end()); A.targetSet.insert(A.z.targets.begin(), A.z.targets.end());
    AState cur, best;
    if (string(argv[3]) != "-") {
        FILE* f = fopen(argv[3], "r"); if (!f) { fprintf(stderr, "no init file\n"); return 1; }
        u64 v, a, b; char op;
        while (fscanf(f, "%llu %c %llu %llu", &v, &op, &a, &b) == 4) cur.S.push_back(SE{v, op, a, b});
        fclose(f);
    }
    A.evaluate(cur);
    if (verbose) fprintf(stderr, "initial cost %.1f |S|=%zu\n", cur.cost, cur.S.size());
    A.run(cur, best, iters, T0, T1, tlimit, verbose);
    // output value-level program: S in dependency order, then target trees
    A.evaluate(best);
    FILE* f = fopen(argv[4], "w");
    { // topological order of S
        unordered_set<u64> done(A.z.starts.begin(), A.z.starts.end()); vector<char> used(best.S.size(), 0); size_t emitted = 0;
        while (emitted < best.S.size()) { bool prog = false;
            for (size_t j = 0; j < best.S.size(); j++) if (!used[j] && done.count(best.S[j].a) && done.count(best.S[j].b)) {
                fprintf(f, "%llu %c %llu %llu\n", best.S[j].v, best.S[j].op, best.S[j].a, best.S[j].b); done.insert(best.S[j].v); used[j] = 1; emitted++; prog = true; }
            if (!prog) { fprintf(stderr, "cycle in S!\n"); fclose(f); return 5; } }
        Solver so; so.E = &A.E; so.Dex = max(A.Dex, 5); so.Dprod = 10; so.subcap = 4;
        for (size_t i = 0; i < A.z.targets.size(); i++) {
            if (best.c[i] == 99) { vector<Step> o; int c = so.solve(A.z.targets[i], o, 6, true); if (c >= 0) { best.tree[i] = o; best.c[i] = c; } }
            for (auto& s : best.tree[i]) if (!done.count(s.v)) { fprintf(f, "%llu %c %llu %llu\n", s.v, s.op, s.a, s.b); done.insert(s.v); }
        }
    }
    fclose(f);
    int unre = 0; for (int c : best.c) unre += c == 99;
    printf("ANNEAL best_cost=%.1f S=%zu unreached=%d\n", best.cost, best.S.size(), unre);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: wm capacity|construct ...\n"); return 1; }
    string mode = argv[1];
    if (mode == "capacity") return runCapacity(argc, argv);
    if (mode == "construct") return runConstruct(argc, argv);
    if (mode == "anneal") return runAnneal(argc, argv);
    return 1;
}
