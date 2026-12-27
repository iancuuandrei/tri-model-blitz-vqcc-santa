// ctor_v2.cpp — BeamHubSynth: Fast Multi-Target Backward-Beam + Shared High-Value Middle-Layer Constructor
// Compiles in ~1.5s with g++ -O3 -march=native -std=c++20 -pthread!
// Outputs exact verified 48-register programs & feeds directly into AVX-512 `anneal` (gcg.cpp).
#include <bits/stdc++.h>
using namespace std;

typedef unsigned long long u64;
typedef long long ll;
typedef unsigned __int128 u128;
typedef unsigned int u32;

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 88172645463325252ULL) : s(seed ? seed : 1) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (next() >> 11) * 0x1.0p-53; }
};

static inline u64 mix64(u64 x) {
    x ^= x >> 31; x *= 0x7fb5d329728ea185ULL; x ^= x >> 27; x *= 0x81dadef4bc2dd44dULL; x ^= x >> 33; return x;
}
static inline double nowSec() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
static inline int bitLen(u64 x) { return x ? 64 - __builtin_clzll(x) : 0; }
static inline double log2d(u64 x) { return x <= 1 ? 0.0 : log2((double)x); }

struct Puzzle { string id; vector<u64> start, targets; u64 L = 0; };
struct Ins { char op; int a, b, d; };

static int validateProg(const Puzzle& P, const vector<Ins>& prog) {
    if (prog.size() > 4096) return -1;
    u64 R[48]; bool def[48] = {};
    for (size_t i = 0; i < P.start.size() && i < 48; i++) { R[i] = P.start[i]; def[i] = true; }
    unordered_set<u64> need(P.targets.begin(), P.targets.end());
    for (u64 s : P.start) need.erase(s);
    for (const Ins& I : prog) {
        if (I.a < 0 || I.a >= 48 || I.b < 0 || I.b >= 48 || I.d < 0 || I.d >= 48) return -1;
        if (!def[I.a] || !def[I.b]) return -1;
        u64 x = R[I.a], y = R[I.b], v;
        if (I.op == '+') { u128 s = (u128)x + y; if (s > P.L) return -1; v = (u64)s; }
        else if (I.op == '-') { if (x <= y) return -1; v = x - y; }
        else if (I.op == '*') { u128 s = (u128)x * y; if (s > P.L) return -1; v = (u64)s; }
        else if (I.op == '/') { if (y == 0 || x % y) return -1; v = x / y; }
        else return -1;
        if (v == 0 || v > P.L) return -1;
        R[I.d] = v; def[I.d] = true; need.erase(v);
    }
    return need.empty() ? (int)prog.size() : -1;
}

struct U64Set {
    vector<u64> t; u64 mask = 0; vector<u32> used;
    void init(int bits) {
        size_t sz = 1ULL << bits;
        if (t.size() != sz) { t.assign(sz, 0); used.clear(); } else clear();
        mask = sz - 1;
    }
    void clear() { for (u32 i : used) t[i] = 0; used.clear(); }
    inline bool insert(u64 v) {
        size_t i = mix64(v) & mask;
        while (t[i]) { if (t[i] == v) return false; i = (i + 1) & mask; }
        t[i] = v; used.push_back((u32)i); return true;
    }
    inline bool has(u64 v) const {
        size_t i = mix64(v) & mask;
        while (t[i]) { if (t[i] == v) return true; i = (i + 1) & mask; }
        return false;
    }
};

template <class F> static inline void invOps(u64 y, u64 d, u64 L, F f) {
    if (y > d) f(y - d, 0); else if (d > y) f(d - y, 1);
    if (y <= L - d) f(y + d, 2);
    if (d > 1) {
        if (y % d == 0 && y / d > 1) f(y / d, 3);
        if (d > y && d % y == 0) f(d / y, 4);
        if (y <= L / d) f(y * d, 5);
    }
}

struct NearIdx {
    static const int MB = 8;
    vector<u64> v;
    vector<u32> bs;
    static inline int key(u64 x) {
        double d = (double)x; u64 b; memcpy(&b, &d, 8);
        return (int)((b >> (52 - MB)) - (1023ull << MB));
    }
    void build(const vector<u64>& sortedUnique) {
        v = sortedUnique;
        bs.assign((62 << MB) + 2, 0);
        for (u64 x : v) { int k = key(x); if (k >= 0 && k + 1 < (int)bs.size()) bs[k + 1]++; }
        for (size_t i = 1; i < bs.size(); i++) bs[i] += bs[i - 1];
    }
    inline size_t lb(u64 y) const {
        if (y == 0 || v.empty()) return 0;
        int k = key(y);
        if (k < 0) return 0;
        if (k + 1 >= (int)bs.size()) return v.size();
        size_t i = bs[k], e = bs[k + 1];
        while (i < e && v[i] < y) i++;
        return i;
    }
};

// ============================================================================
// Exact Pruner + Register-Aware List/Cone Scheduler (<= 48 registers)
// ============================================================================
struct DagTool {
    const Puzzle& P;
    u64 L;
    explicit DagTool(const Puzzle& p) : P(p), L(p.L) {}

    // Prune redundant non-start, non-target values from a valid value set S (non-starts)
    vector<u64> pruneSet(const vector<u64>& nonStarts, Rng& rng, int rounds = 6) {
        unordered_set<u64> sset(P.start.begin(), P.start.end());
        unordered_set<u64> tset(P.targets.begin(), P.targets.end());
        vector<u64> base;
        unordered_set<u64> seen(sset.begin(), sset.end());
        for (u64 v : nonStarts) if (v >= 1 && v <= L && seen.insert(v).second) base.push_back(v);

        auto closureOK = [&](const vector<u64>& cand, u64 skip) -> bool {
            U64Set have; have.init(11);
            vector<u64> hv; hv.reserve(cand.size() + P.start.size() + 2);
            for (u64 s : P.start) if (have.insert(s)) hv.push_back(s);
            vector<u64> rem; rem.reserve(cand.size());
            for (u64 v : cand) if (v != skip) rem.push_back(v);
            bool has1 = false;
            for (size_t i = 0; i < rem.size(); ) {
                if (rem[i] == 1) { has1 = true; have.insert(1); hv.push_back(1); rem[i] = rem.back(); rem.pop_back(); }
                else i++;
            }
            (void)has1;
            bool prog = true;
            while (prog && !rem.empty()) {
                prog = false;
                for (size_t i = 0; i < rem.size(); ) {
                    u64 x = rem[i];
                    bool ok = false;
                    for (u64 a : hv) {
                        invOps(x, a, L, [&](u64 b, int) { if (have.has(b)) ok = true; });
                        if (ok) break;
                    }
                    if (ok) {
                        have.insert(x); hv.push_back(x);
                        rem[i] = rem.back(); rem.pop_back();
                        prog = true;
                    } else i++;
                }
            }
            for (u64 t : P.targets) if (!have.has(t)) return false;
            return rem.empty();
        };

        vector<u64> best = base;
        for (int r = 0; r < rounds; r++) {
            vector<u64> cur = base;
            // Random order for deletion attempts
            vector<u64> ord = cur;
            for (size_t i = ord.size(); i > 1; i--) swap(ord[i - 1], ord[rng(i)]);
            for (u64 u : ord) {
                if (tset.count(u)) continue;
                if (closureOK(cur, u)) {
                    cur.erase(remove(cur.begin(), cur.end(), u), cur.end());
                }
            }
            if (cur.size() < best.size()) best = move(cur);
        }
        return best;
    }

    // Build a valid <= 48 register program from a derivable value set (non-starts)
    bool schedule(const vector<u64>& nonStarts, vector<Ins>& out, Rng& rng, int tries = 80) {
        unordered_set<u64> sset(P.start.begin(), P.start.end());
        unordered_set<u64> tset(P.targets.begin(), P.targets.end());
        vector<u64> vals;
        unordered_map<u64, int> idOf;
        for (u64 s : P.start) {
            if (!idOf.count(s)) { idOf[s] = (int)vals.size(); vals.push_back(s); }
        }
        int K = (int)vals.size();
        for (u64 v : nonStarts) {
            if (v >= 1 && v <= L && !idOf.count(v)) { idOf[v] = (int)vals.size(); vals.push_back(v); }
        }
        int N = (int)vals.size();
        struct Der { int a, b; char op; };
        vector<vector<Der>> opts(N);
        for (int i = K; i < N; i++) {
            u64 v = vals[i];
            if (v == 1) {
                for (int j = 0; j < N; j++) if (j != i) opts[i].push_back({j, j, '/'});
                continue;
            }
            for (int j = 0; j < N; j++) {
                if (j == i) continue;
                u64 a = vals[j];
                if (v > a) { auto it = idOf.find(v - a); if (it != idOf.end() && it->second >= j && it->second != i) opts[i].push_back({j, it->second, '+'}); }
                if (v <= L - a) { auto it = idOf.find(v + a); if (it != idOf.end() && it->second != i) opts[i].push_back({it->second, j, '-'}); }
                if (a > 1 && v % a == 0) { auto it = idOf.find(v / a); if (it != idOf.end() && it->second >= j && it->second != i) opts[i].push_back({j, it->second, '*'}); }
                if (a > 1 && v <= L / a) { auto it = idOf.find(v * a); if (it != idOf.end() && it->second != i) opts[i].push_back({it->second, j, '/'}); }
            }
            if (opts[i].empty()) return false;
        }

        // Try randomized layered derivations + cone-greedy / list scheduling
        int nNon = N - K;
        for (int t = 0; t < tries; t++) {
            vector<int> ch(N, -1);
            vector<char> done(N, 0);
            for (int i = 0; i < K; i++) done[i] = 1;
            vector<int> todo; for (int i = K; i < N; i++) todo.push_back(i);
            int left = nNon;
            bool ok = true;
            while (left > 0) {
                bool any = false;
                for (size_t i = todo.size(); i > 1; i--) swap(todo[i - 1], todo[rng(i)]);
                for (size_t q = 0; q < todo.size(); q++) {
                    int x = todo[q];
                    int pick = -1, nd = 0;
                    for (int j = 0; j < (int)opts[x].size(); j++) {
                        if (done[opts[x][j].a] && done[opts[x][j].b]) {
                            if (rng(++nd) == 0) pick = j;
                        }
                    }
                    if (pick >= 0) {
                        ch[x] = pick; done[x] = 1; left--;
                        todo[q] = todo.back(); todo.pop_back(); q--; any = true;
                    }
                }
                if (!any) { ok = false; break; }
            }
            if (!ok) continue;

            // Build users & cone-greedy schedule
            vector<vector<int>> users(N);
            for (int x = K; x < N; x++) {
                auto& d = opts[x][ch[x]];
                users[d.a].push_back(x);
                if (d.b != d.a) users[d.b].push_back(x);
            }
            vector<int> rem(N); for (int i = 0; i < N; i++) rem[i] = (int)users[i].size();
            vector<char> em(N, 0); for (int i = 0; i < K; i++) em[i] = 1;
            vector<int> sinks;
            for (int x = K; x < N; x++) if (tset.count(vals[x]) || users[x].empty()) sinks.push_back(x);
            vector<int> seq; seq.reserve(nNon);

            function<void(int)> emit = [&](int x) {
                if (em[x]) return;
                auto& d = opts[x][ch[x]];
                int a = d.a, b = d.b;
                if (rng(2)) swap(a, b);
                emit(a); emit(b);
                em[x] = 1; seq.push_back(x);
                rem[d.a]--; if (d.b != d.a) rem[d.b]--;
            };

            vector<int> dec(N, 0), mk(N, 0), stk, cone, touched;
            int ms = 0;
            double noise = (t == 0) ? 0.0 : (0.5 + 2.5 * rng.u());
            while (!sinks.empty()) {
                int bi = -1; double bs = 1e18;
                for (int i = 0; i < (int)sinks.size(); i++) {
                    int s = sinks[i];
                    if (em[s]) { sinks[i] = sinks.back(); sinks.pop_back(); i--; continue; }
                    cone.clear(); stk.clear(); ms++; stk.push_back(s); mk[s] = ms;
                    while (!stk.empty()) {
                        int x = stk.back(); stk.pop_back(); cone.push_back(x);
                        auto& d = opts[x][ch[x]];
                        for (int y : {d.a, d.b}) if (!em[y] && mk[y] != ms) { mk[y] = ms; stk.push_back(y); }
                    }
                    int net = 0; touched.clear();
                    for (int x : cone) {
                        auto& d = opts[x][ch[x]];
                        if (!dec[d.a]++) touched.push_back(d.a);
                        if (d.b != d.a && !dec[d.b]++) touched.push_back(d.b);
                    }
                    for (int y : touched) if (em[y] && rem[y] == dec[y]) net--;
                    for (int x : cone) if (rem[x] > dec[x]) net++;
                    for (int y : touched) dec[y] = 0;
                    double sc = net + 0.02 * cone.size() + noise * rng.u();
                    if (sc < bs) { bs = sc; bi = i; }
                }
                if (bi < 0) break;
                emit(sinks[bi]);
            }
            if ((int)seq.size() != nNon) continue;

            // Emit with 48 registers
            vector<int> lastU(N, -1);
            for (int i = 0; i < nNon; i++) {
                auto& d = opts[seq[i]][ch[seq[i]]];
                lastU[d.a] = i; lastU[d.b] = i;
            }
            vector<int> reg(N, -1), occ(48, -1);
            for (size_t r = 0; r < P.start.size(); r++) {
                int id = idOf[P.start[r]];
                if (reg[id] < 0 && lastU[id] >= 0) { reg[id] = (int)r; occ[r] = id; }
            }
            vector<Ins> prog; prog.reserve(nNon);
            bool fit = true;
            for (int i = 0; i < nNon; i++) {
                int x = seq[i]; auto& d = opts[x][ch[x]];
                int ra = reg[d.a], rb = reg[d.b];
                if (ra < 0 || rb < 0) { fit = false; break; }
                if (lastU[d.a] == i) occ[ra] = -1;
                if (lastU[d.b] == i) occ[rb] = -1;
                int dd = -1; for (int r = 0; r < 48; r++) if (occ[r] < 0) { dd = r; break; }
                if (dd < 0) { fit = false; break; }
                prog.push_back({d.op, ra, rb, dd});
                reg[x] = dd;
                if (lastU[x] > i) occ[dd] = x;
            }
            if (fit && validateProg(P, prog) == nNon) { out = move(prog); return true; }
        }
        return false;
    }
};

// ============================================================================
// Structural Hub Extractor (GCD, Shift-GCD, Continued-Fraction ACD, Bridges)
// ============================================================================
static vector<pair<u64, u64>> cfConvergents(u64 a, u64 b, u64 qmax, u64 pmax) {
    u64 p0 = 0, q0 = 1, p1 = 1, q1 = 0, x = b, y = a;
    vector<pair<u64, u64>> out;
    while (y) {
        u64 c = x / y; u64 nx = y, ny = x - c * y; x = nx; y = ny;
        u128 np = (u128)c * p1 + p0, nq = (u128)c * q1 + q0;
        if (nq > qmax || np > pmax) break;
        p0 = p1; p1 = (u64)np; q0 = q1; q1 = (u64)nq;
        out.push_back({p1, q1});
    }
    return out;
}

struct StructHubs {
    vector<pair<u64, double>> hubs; // (value, weight)
    unordered_set<u64> hubSet;

    void extract(const Puzzle& P) {
        hubs.clear(); hubSet.clear();
        unordered_set<u64> sset(P.start.begin(), P.start.end());
        vector<u64> T;
        for (u64 t : P.targets) if (!sset.count(t)) T.push_back(t);
        sort(T.begin(), T.end()); T.erase(unique(T.begin(), T.end()), T.end());
        int n = (int)T.size();
        if (n < 2) return;
        unordered_map<u64, double> score;
        auto bump = [&](u64 v, double w) { if (v > 1 && v <= P.L) score[v] = max(score[v], w); };

        // GCDs & differences
        unordered_map<u64, int> gcnt;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            u64 g = std::gcd(T[i], T[j]);
            if (g >= 64 && g < T[i]) gcnt[g]++;
            u64 diff = T[j] - T[i];
            if (diff < (1ULL << 24)) bump(diff, 20.0);
        }
        for (auto& kv : gcnt) if (kv.second >= 2 || bitLen(kv.first) >= 12) bump(kv.first, kv.second * bitLen(kv.first));

        // Shift-GCDs
        vector<u64> diffs;
        for (int i = 0; i + 1 < n; i++) diffs.push_back(T[i + 1] - T[i]);
        unordered_map<u64, int> sgcnt;
        for (size_t i = 0; i < diffs.size(); i++) for (size_t j = i + 1; j < diffs.size(); j++) {
            u64 g = std::gcd(diffs[i], diffs[j]);
            if (g >= 256) sgcnt[g]++;
        }
        for (auto& kv : sgcnt) if (kv.second >= 2 || bitLen(kv.first) >= 14) bump(kv.first, kv.second * bitLen(kv.first) * 0.8);

        // CF-ACD hidden bases
        const u64 RMAX = 1ULL << 17;
        unordered_set<u64> cands;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            for (auto [p, q] : cfConvergents(T[i], T[j], 80, 4096)) {
                if (p == q || !p || !q) continue;
                u64 alo = T[i] > RMAX ? T[i] - RMAX : 1, blo = T[j] > RMAX ? T[j] - RMAX : 1;
                u64 lo = max((alo + q - 1) / q, (blo + p - 1) / p);
                u64 hi = min((T[i] + RMAX) / q, (T[j] + RMAX) / p);
                if (lo > hi || hi < 64) continue;
                u64 B = clamp(T[i] / q, lo, hi);
                cands.insert(B);
            }
        }
        vector<pair<double, u64>> scoredB;
        for (u64 B : cands) {
            unordered_map<u64, double> bk;
            u64 rcap = min(RMAX, max<u64>(64, B >> 7));
            for (u64 t : T) {
                u64 k = (t + B / 2) / B;
                if (k < 1 || k > 4096) continue;
                u128 kb = (u128)k * B;
                u64 r = kb > t ? (u64)(kb - t) : (u64)(t - kb);
                if (r > rcap) continue;
                double ig = log2d(t) - log2d(k) - log2d(2 * r + 1) - 1.0;
                if (ig > 2.0 && (!bk.count(k) || ig > bk[k])) bk[k] = ig;
            }
            if ((int)bk.size() >= 2) {
                double s = -log2d(B); for (auto& kv : bk) s += kv.second;
                if (s > 16.0) scoredB.push_back({s, B});
            }
        }
        sort(scoredB.rbegin(), scoredB.rend());
        for (size_t i = 0; i < min<size_t>(6, scoredB.size()); i++) bump(scoredB[i].second, scoredB[i].first * 3.0);

        for (auto& kv : score) hubs.push_back({kv.first, kv.second});
        sort(hubs.begin(), hubs.end(), [](auto& a, auto& b) { return a.second > b.second; });
        if (hubs.size() > 24) hubs.resize(24);
        for (auto& h : hubs) hubSet.insert(h.first);
    }
};

// ============================================================================
// BeamHubSynth V2: True Shortest-Path Backward Beam + Multi-Target Shared Hub
// ============================================================================
struct BeamParams {
    int beamW = 24;            // backward beam width per target
    int maxDepth = 7;          // backward beam depth
    int maxProdScan = 800;     // stride cap on D x D product scan
    double antiFrontier = 0.0; // penalty on frontier intermediates (0..1)
    double shareBonus = 0.85;  // op-equivalent discount per extra target sharing an intermediate
    double midBonus = 0.12;    // bonus for middle-layer intermediates (14..maxB-10 bits)
    double noise = 0.15;
    int hubFirstMode = 0;      // 0=balanced, 1=hidden-base-first, 2=deferred-target(shared-hub-first), 3=largest-target-first
    u64 seed = 1;
};

struct BeamHubSynth {
    const Puzzle& P;
    u64 L;
    Rng rng;
    BeamParams cfg;
    const StructHubs& sh;
    const unordered_set<u64>& fInter;

    vector<u64> V;      // sorted current derivable values
    U64Set vset;
    vector<u64> Vord;   // non-start values in creation order
    vector<u64> U;      // unsolved targets
    vector<u64> S1;     // sorted V op V \ V
    U64Set s1set;
    vector<u64> D;      // sorted V U S1
    NearIdx nearD;
    int maxTbits = 0;

    BeamHubSynth(const Puzzle& p, const StructHubs& s, const unordered_set<u64>& fi, const BeamParams& bp)
        : P(p), L(p.L), rng(bp.seed * 6364136223846793005ULL + 1442695040888963407ULL), cfg(bp), sh(s), fInter(fi) {
        vset.init(11);
        s1set.init(18);
        for (u64 t : P.targets) maxTbits = max(maxTbits, bitLen(t));
    }

    inline bool inV(u64 x) const { return vset.has(x); }
    inline bool inS1(u64 x) const { return s1set.has(x); }
    inline bool inD(u64 x) const { return inV(x) || inS1(x); }

    bool addVal(u64 x) {
        if (x == 0 || x > L || inV(x)) return false;
        vset.insert(x);
        V.push_back(x);
        sort(V.begin(), V.end());
        Vord.push_back(x);
        auto it = find(U.begin(), U.end(), x);
        if (it != U.end()) U.erase(it);
        return true;
    }

    void rebuildS1() {
        size_t nv = V.size();
        vector<u64> tmp;
        tmp.reserve(nv * nv * 2 + 16);
        if (!inV(1)) tmp.push_back(1);
        for (size_t i = 0; i < nv; i++) {
            u64 a = V[i];
            u64 La = a > 1 ? L / a : L;
            for (size_t j = i; j < nv; j++) {
                u64 b = V[j];
                if (a <= L - b) tmp.push_back(a + b);
                if (b > a) tmp.push_back(b - a);
                if (a > 1 && b <= La) tmp.push_back(a * b);
                if (a > 1 && b > a && b % a == 0) tmp.push_back(b / a);
            }
        }
        sort(tmp.begin(), tmp.end());
        tmp.erase(unique(tmp.begin(), tmp.end()), tmp.end());
        S1.clear(); S1.reserve(tmp.size());
        int bits = 16;
        while ((1ULL << bits) < tmp.size() * 3 + 1024 && bits < 22) bits++;
        s1set.init(bits);
        for (u64 x : tmp) if (x >= 1 && x <= L && !inV(x)) { S1.push_back(x); s1set.insert(x); }
        D.resize(V.size() + S1.size());
        merge(V.begin(), V.end(), S1.begin(), S1.end(), D.begin());
        nearD.build(D);
    }

    // Check if y is in S2(V) (y = w op v, w in S1, v in V). Returns w or 0.
    u64 s2Parent(u64 y) const {
        for (u64 v : V) {
            u64 hit = 0;
            invOps(y, v, L, [&](u64 w, int) { if (!hit && w != y && inS1(w)) hit = w; });
            if (hit) return hit;
        }
        return 0;
    }

    // Exact quick-check if y can be reached from V in <= 3 ops (returns true & fills seq of new values ending with y)
    bool exactUpTo3(u64 y, vector<u64>& seq, int maxOps = 3) const {
        seq.clear();
        if (inV(y)) return true;
        if (maxOps >= 1 && inS1(y)) { seq.push_back(y); return true; }
        if (maxOps >= 2) {
            u64 w = s2Parent(y);
            if (w) { seq.push_back(w); seq.push_back(y); return true; }
        }
        if (maxOps >= 3) {
            // y = w1 +- w2 or w1 * w2 (w1, w2 in S1)
            size_t ns1 = S1.size();
            size_t stride = ns1 > 6000 ? ns1 / 6000 : 1;
            for (size_t i = 0; i < ns1; i += stride) {
                u64 w1 = S1[i];
                if (w1 < y && y - w1 >= w1 && inS1(y - w1)) { seq = {w1, y - w1, y}; return true; }
                if (w1 <= L - y && inS1(y + w1)) { seq = {w1, y + w1, y}; return true; }
                if (w1 > 1 && (u128)w1 * w1 <= y && y % w1 == 0 && inS1(y / w1)) { seq = {w1, y / w1, y}; return true; }
            }
            // y = (w1 op v1) op v2 -> z = invOp(y, v2)
            for (u64 v2 : V) {
                bool ok = false;
                invOps(y, v2, L, [&](u64 z, int) {
                    if (ok || z == y || inV(z)) return;
                    u64 w1 = s2Parent(z);
                    if (w1 && w1 != y) { seq = {w1, z, y}; ok = true; }
                });
                if (ok) return true;
            }
        }
        return false;
    }

    // Exact quick-check for near-product hit y = A * B +- R (up to 4 or 5 ops!)
    bool exactNearProd(u64 y, vector<u64>& seq, int maxOps) const {
        size_t nd = D.size();
        if (nd < 2 || y < 4) return false;
        // (a) y = v * w +- R (v in V, w in D)
        for (u64 v : V) {
            if (v < 2) continue;
            u64 q = y / v;
            if (q < 2) break;
            size_t j = nearD.lb(q);
            u64 Lv = L / v;
            for (int d = -2; d <= 2; d++) {
                if ((ll)j + d < 0 || j + d >= nd) continue;
                u64 w = D[j + d]; if (w < 2 || w > Lv) continue;
                u64 Pval = v * w;
                u64 R = Pval > y ? Pval - y : y - Pval;
                vector<u64> cand;
                if (!inV(w)) cand.push_back(w);
                if (R == 0) {
                    cand.push_back(y);
                    if ((int)cand.size() <= maxOps) { seq = move(cand); return true; }
                    continue;
                }
                if (!inV(Pval)) cand.push_back(Pval);
                if (inV(R) || R == w) {
                    cand.push_back(y);
                    if ((int)cand.size() <= maxOps) { seq = move(cand); return true; }
                } else if (inS1(R)) {
                    cand.push_back(R); cand.push_back(y);
                    if ((int)cand.size() <= maxOps) { seq = move(cand); return true; }
                } else if ((int)cand.size() + 3 <= maxOps) {
                    u64 rw = s2Parent(R);
                    if (rw) {
                        if (rw != w) cand.push_back(rw);
                        cand.push_back(R); cand.push_back(y);
                        if ((int)cand.size() <= maxOps) { seq = move(cand); return true; }
                    }
                }
            }
        }
        if (maxOps < 4) return false;
        // (b) y = A * B +- R (A, B in D)
        u64 rt = (u64)sqrtl((long double)y) + 2;
        size_t lo = nearD.lb(2), hi = min(nearD.lb(rt), nd);
        if (lo >= hi) return false;
        size_t stride = (hi - lo) > (size_t)cfg.maxProdScan ? (hi - lo) / cfg.maxProdScan : 1;
        size_t j = min(nearD.lb(y / D[lo] + 1), nd - 1);
        for (size_t i = lo; i < hi; i += stride) {
            u64 B = D[i], q = y / B;
            while (j > 0 && D[j] > q) j--;
            auto chk = [&](u64 A) -> bool {
                if (A < 2 || A > L / B) return false;
                u64 Pval = A * B;
                u64 R = Pval > y ? Pval - y : y - Pval;
                if (R != 0 && !inD(R)) return false;
                vector<u64> cand;
                if (!inV(A)) cand.push_back(A);
                if (!inV(B) && B != A) cand.push_back(B);
                if (R == 0) {
                    cand.push_back(y);
                    if ((int)cand.size() <= maxOps) { seq = move(cand); return true; }
                    return false;
                }
                if (!inV(Pval)) cand.push_back(Pval);
                if (!inV(R) && R != A && R != B) cand.push_back(R);
                cand.push_back(y);
                if ((int)cand.size() <= maxOps) { seq = move(cand); return true; }
                return false;
            };
            if (D[j] <= q && D[j] >= 2 && chk(D[j])) return true;
            if (j + 1 < nd && D[j + 1] <= L / B && chk(D[j + 1])) return true;
        }
        return false;
    }

    // Complete backward beam search for ONE goal G from current V!
    // Returns best complete chain of NEW values (in valid forward derivation order, ending with G)
    struct Plan {
        u64 goal = 0;
        int cost = 999;
        vector<u64> seq; // ordered new values to add to V (all derivable sequentially!)
    };

    Plan backwardBeam(u64 G, int maxAllowedCost = 16) {
        Plan best; best.goal = G; best.cost = maxAllowedCost + 1;
        if (inV(G)) { best.cost = 0; return best; }

        // Instant checks <= 4 ops
        vector<u64> qseq;
        if (exactUpTo3(G, qseq, 3)) { best.cost = (int)qseq.size(); best.seq = move(qseq); return best; }
        if (exactNearProd(G, qseq, 4)) { best.cost = (int)qseq.size(); best.seq = move(qseq); return best; }

        // Backward state: we still need to produce `cur`, and once `cur` is in V, we apply `suffix` (forward order) to produce G!
        struct BNode {
            u64 cur;
            int sufOps;      // number of new values in suffix (incl G, excl cur)
            double estTotal; // sufOps + estimated ops for cur
            vector<u64> suffix; // forward order: given cur in V, add suffix[0], suffix[1], ..., suffix.back() == G
        };

        auto estOps = [&](u64 x) -> double {
            if (inV(x)) return 0.0;
            if (inS1(x)) return 1.0;
            int bl = bitLen(x);
            double div = V.size() < 20 ? 5.5 : V.size() < 60 ? 7.2 : 8.5;
            return max(2.0, (double)bl / div);
        };

        vector<BNode> beam;
        beam.push_back({G, 0, estOps(G), {}});

        size_t nd = D.size();
        for (int depth = 0; depth < cfg.maxDepth && !beam.empty(); depth++) {
            vector<BNode> nextBeam;
            unordered_set<u64> seenCur;

            for (auto& bn : beam) {
                if (bn.sufOps + 1 >= best.cost) continue;
                u64 y = bn.cur;

                // Try closing `y` directly in <= 3 ops (or <= 4 ops via nearProd)!
                int remBudget = min(4, best.cost - bn.sufOps - 1);
                if (remBudget >= 1) {
                    vector<u64> prefix;
                    bool closed = exactUpTo3(y, prefix, min(3, remBudget));
                    if (!closed && remBudget >= 4) closed = exactNearProd(y, prefix, 4);
                    if (!closed && remBudget >= 5) closed = exactNearProd(y, prefix, 5);
                    if (closed) {
                        // Combine prefix + suffix (deduplicating carefully)
                        vector<u64> full = prefix;
                        unordered_set<u64> has(full.begin(), full.end());
                        for (u64 s : bn.suffix) if (!inV(s) && has.insert(s).second) full.push_back(s);
                        if ((int)full.size() < best.cost) {
                            best.cost = (int)full.size();
                            best.seq = move(full);
                        }
                        continue; // already closed this branch!
                    }
                }

                // Expand `y` backward into smaller/simpler `cur'`!
                auto pushChild = [&](u64 nc, vector<u64> addSuf) {
                    if (nc == 0 || nc > L || nc == y) return;
                    // Build new suffix: addSuf (in forward order) followed by bn.suffix
                    int newSufOps = bn.sufOps + (int)addSuf.size();
                    if (newSufOps + 1 >= best.cost) return;
                    if (inV(nc)) {
                        vector<u64> full;
                        unordered_set<u64> has;
                        for (u64 x : addSuf) if (!inV(x) && has.insert(x).second) full.push_back(x);
                        for (u64 x : bn.suffix) if (!inV(x) && has.insert(x).second) full.push_back(x);
                        if ((int)full.size() < best.cost) { best.cost = (int)full.size(); best.seq = move(full); }
                        return;
                    }
                    if (inS1(nc)) {
                        vector<u64> full = {nc};
                        unordered_set<u64> has = {nc};
                        for (u64 x : addSuf) if (!inV(x) && has.insert(x).second) full.push_back(x);
                        for (u64 x : bn.suffix) if (!inV(x) && has.insert(x).second) full.push_back(x);
                        if ((int)full.size() < best.cost) { best.cost = (int)full.size(); best.seq = move(full); }
                        return;
                    }
                    double est = newSufOps + estOps(nc) + cfg.noise * 0.4 * rng.u();
                    if (est > best.cost + 3.5) return;
                    if (cfg.antiFrontier > 0.0 && fInter.count(nc)) est += 0.45 * cfg.antiFrontier;
                    if (!seenCur.insert(nc).second) return;
                    vector<u64> nsuf = move(addSuf);
                    nsuf.insert(nsuf.end(), bn.suffix.begin(), bn.suffix.end());
                    nextBeam.push_back({nc, newSufOps, est, move(nsuf)});
                };

                // Expansion 1: Additive reduction y = d +- nc (d in D closest to y)
                {
                    size_t pos = nearD.lb(y);
                    for (int k = -2; k <= 2; k++) {
                        if ((ll)pos + k < 0 || pos + k >= nd) continue;
                        u64 d = D[pos + k];
                        if (d == y) continue;
                        u64 nc = d > y ? d - y : y - d;
                        if (bitLen(nc) < bitLen(y)) {
                            vector<u64> as; if (!inV(d)) as.push_back(d); as.push_back(y);
                            pushChild(nc, move(as));
                        }
                    }
                }

                // Expansion 2: Quotient & Remainder reduction y = v * q +- r (v in V)
                //   (2a) Keep quotient q as child if remainder r is in D (shaves bitLen(v) bits in 2..3 ops!)
                //   (2b) Keep remainder r = |y - v * p| as child for p in D nearest to y / v!
                //   (2c) Also exact division y / v if v | y!
                struct QChild { double sc; u64 nc; vector<u64> as; };
                vector<QChild> qcs;
                for (u64 v : V) {
                    if (v < 2) continue;
                    u64 q = y / v;
                    if (q < 2) break;
                    // Exact division y = v * q
                    u64 r0 = y - v * q;
                    if (r0 == 0) {
                        qcs.push_back({log2d(q) + 1.0, q, {y}});
                    } else if (inD(r0)) {
                        vector<u64> as;
                        if (!inV(r0)) as.push_back(r0);
                        as.push_back(v * q); as.push_back(y);
                        qcs.push_back({log2d(q) + (double)as.size(), q, move(as)});
                    }
                    u64 q1 = q + 1;
                    if (q1 <= L / v) {
                        u64 r1 = v * q1 - y;
                        if (r1 > 0 && inD(r1)) {
                            vector<u64> as;
                            if (!inV(r1)) as.push_back(r1);
                            as.push_back(v * q1); as.push_back(y);
                            qcs.push_back({log2d(q1) + (double)as.size(), q1, move(as)});
                        }
                    }
                    // Also exact division by v on y +- u (for u in V small) -> y = v*q +- u
                    // Nearest product p * v (p in D)
                    size_t j = nearD.lb(q);
                    u64 Lv = L / v;
                    for (int d = -1; d <= 1; d++) {
                        if ((ll)j + d < 0 || j + d >= nd) continue;
                        u64 p = D[j + d]; if (p < 2 || p > Lv) continue;
                        u64 Pv = v * p;
                        if (Pv == y) continue;
                        u64 r = Pv > y ? Pv - y : y - Pv;
                        if (bitLen(r) + 2 < bitLen(y)) {
                            vector<u64> as;
                            if (!inV(p)) as.push_back(p);
                            if (!inV(Pv)) as.push_back(Pv);
                            as.push_back(y);
                            qcs.push_back({log2d(r) + (double)as.size() * 6.0, r, move(as)});
                        }
                    }
                }
                // Also exact quotient with d in S1 (sampling mid-scale divisors of y or y +- v when y is big!)
                if (bitLen(y) >= 16) {
                    // Check small exact divisors in D for y, y+-1, y+-v
                    for (size_t i = 0; i < min<size_t>(nd, 200); i++) {
                        u64 d = D[i];
                        if (d < 3 || d >= y) continue;
                        u64 q = y / d, r = y - q * d;
                        if (r == 0 && !inV(d)) {
                            qcs.push_back({log2d(q) + 2.0, q, {d, y}});
                        } else if (r > 0 && inV(r) && !inV(d)) {
                            qcs.push_back({log2d(q) + 3.0, q, {d, d * q, y}});
                        } else if (q + 1 <= L / d) {
                            u64 r2 = d * (q + 1) - y;
                            if (inV(r2) && !inV(d)) {
                                qcs.push_back({log2d(q + 1) + 3.0, q + 1, {d, d * (q + 1), y}});
                            }
                        }
                    }
                }
                // Keep top 12 quotient/product children of y
                if (qcs.size() > 12) {
                    nth_element(qcs.begin(), qcs.begin() + 12, qcs.end(),
                                [](const QChild& a, const QChild& b) { return a.sc < b.sc; });
                    qcs.resize(12);
                }
                for (auto& qc : qcs) pushChild(qc.nc, move(qc.as));

                // Expansion 3: D * D two-pointer near-product y = A * B +- r (SHAVES 20-35 BITS AT ONCE!)
                if (bitLen(y) >= 18 && nd >= 16) {
                    u64 rt = (u64)sqrtl((long double)y) + 2;
                    size_t lo = nearD.lb(2), hi = min(nearD.lb(rt), nd);
                    if (lo < hi) {
                        size_t stride = (hi - lo) > (size_t)cfg.maxProdScan ? (hi - lo) / cfg.maxProdScan : 1;
                        size_t j = min(nearD.lb(y / D[lo] + 1), nd - 1);
                        struct PC { u64 R, P, A, B; };
                        vector<PC> bestP; bestP.reserve(16);
                        u64 wk = ~0ULL;
                        for (size_t i = lo; i < hi; i += stride) {
                            u64 B = D[i], q = y / B;
                            while (j > 0 && D[j] > q) j--;
                            auto testA = [&](u64 A) {
                                if (A < 2 || A > L / B) return;
                                u64 Pv = A * B;
                                u64 R = Pv > y ? Pv - y : y - Pv;
                                if (R == 0 || bestP.size() < 6 || R < wk) {
                                    bestP.push_back({R, Pv, A, B});
                                    if (bestP.size() >= 14) {
                                        nth_element(bestP.begin(), bestP.begin() + 6, bestP.end(),
                                                    [](const PC& x, const PC& y2) { return x.R < y2.R; });
                                        bestP.resize(6);
                                        wk = 0; for (auto& c : bestP) wk = max(wk, c.R);
                                    }
                                }
                            };
                            if (D[j] <= q && D[j] >= 2) testA(D[j]);
                            if (j + 1 < nd && D[j + 1] <= L / B) testA(D[j + 1]);
                        }
                        if (bestP.size() > 6) {
                            nth_element(bestP.begin(), bestP.begin() + 6, bestP.end(),
                                        [](const PC& x, const PC& y2) { return x.R < y2.R; });
                            bestP.resize(6);
                        }
                        for (auto& c : bestP) {
                            if (c.R == 0) {
                                vector<u64> as;
                                if (!inV(c.A)) as.push_back(c.A);
                                if (!inV(c.B) && c.B != c.A) as.push_back(c.B);
                                as.push_back(y);
                                pushChild(V[0], move(as)); // already closed!
                            } else if (bitLen(c.R) + 4 < bitLen(y)) {
                                vector<u64> as;
                                if (!inV(c.A)) as.push_back(c.A);
                                if (!inV(c.B) && c.B != c.A) as.push_back(c.B);
                                if (!inV(c.P)) as.push_back(c.P);
                                as.push_back(y);
                                pushChild(c.R, move(as));
                            }
                        }
                    }
                }
            }

            if ((int)nextBeam.size() > cfg.beamW) {
                nth_element(nextBeam.begin(), nextBeam.begin() + cfg.beamW, nextBeam.end(),
                            [](const BNode& a, const BNode& b) { return a.estTotal < b.estTotal; });
                nextBeam.resize(cfg.beamW);
            }
            sort(nextBeam.begin(), nextBeam.end(), [](const BNode& a, const BNode& b) { return a.estTotal < b.estTotal; });
            beam.swap(nextBeam);
        }
        return best;
    }

    // Verify and commit a plan sequentially (handles any rare ordering issue safely)
    bool commitPlan(const vector<u64>& seq) {
        int added = 0;
        for (u64 x : seq) {
            if (inV(x)) continue;
            // Check 1-op derivability from current V
            bool ok = (x == 1);
            if (!ok) {
                for (u64 a : V) {
                    invOps(x, a, L, [&](u64 b, int) { if (inV(b)) ok = true; });
                    if (ok) break;
                }
            }
            if (!ok) return added > 0;
            addVal(x);
            added++;
        }
        return added > 0;
    }

    bool synthesize() {
        V.clear(); Vord.clear(); vset.clear();
        for (u64 s : P.start) if (!inV(s)) { vset.insert(s); V.push_back(s); }
        sort(V.begin(), V.end());
        U.clear();
        for (u64 t : P.targets) if (!inV(t)) U.push_back(t);
        sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());

        // Mode 1 (HiddenBaseFirst): If strong hidden bases exist, solve top 1-2 hidden bases FIRST!
        if (cfg.hubFirstMode == 1 && !sh.hubs.empty()) {
            for (size_t hi = 0; hi < min<size_t>(2, sh.hubs.size()); hi++) {
                u64 H = sh.hubs[hi].first;
                if (sh.hubs[hi].second < 25.0 || inV(H)) continue;
                rebuildS1();
                Plan pl = backwardBeam(H, 12);
                if (pl.cost <= 12 && !pl.seq.empty()) commitPlan(pl.seq);
            }
        }

        // Main Joint Multi-Target BeamHub Loop
        int safety = 0;
        while (!U.empty() && (int)V.size() < 460 && ++safety < 200) {
            rebuildS1();

            // 1. Always take free 1-op targets immediately!
            bool any1 = false;
            for (u64 t : vector<u64>(U)) {
                if (inS1(t)) { addVal(t); any1 = true; }
            }
            if (any1) continue;

            // 2. Always check 2-op targets (pick the one whose intermediate helps the most targets!)
            vector<pair<u64, u64>> twoOps; // (t, w)
            for (u64 t : U) {
                for (u64 v : V) {
                    invOps(t, v, L, [&](u64 w, int) {
                        if (w != t && inS1(w)) twoOps.push_back({t, w});
                    });
                }
            }
            if (!twoOps.empty()) {
                unordered_map<u64, int> wc;
                for (auto& pr : twoOps) wc[pr.second]++;
                int bi = 0; double bs = -1e18;
                for (size_t i = 0; i < twoOps.size(); i++) {
                    u64 t = twoOps[i].first, w = twoOps[i].second;
                    double sc = 5.0 * wc[w] + (sh.hubSet.count(w) ? 4.0 : 0.0)
                                - (fInter.count(w) ? 2.0 * cfg.antiFrontier : 0.0)
                                + 0.1 * bitLen(t) + cfg.noise * rng.u();
                    if (sc > bs) { bs = sc; bi = (int)i; }
                }
                addVal(twoOps[bi].second);
                addVal(twoOps[bi].first);
                continue;
            }

            // 3. Run backwardBeam for ALL unsolved targets in U (plus top unsolved hidden base!)
            vector<Plan> plans;
            plans.reserve(U.size() + 2);
            // Adaptive beam cost cap: start generous, tighten once we find a cheap target!
            int minCostFound = 20;
            // Order U by mode
            vector<u64> candGoals = U;
            if (cfg.hubFirstMode == 3) reverse(candGoals.begin(), candGoals.end());
            // Also include top hidden base if not yet in V
            u64 extraHub = 0;
            if (!sh.hubs.empty() && !inV(sh.hubs[0].first) && sh.hubs[0].second > 25.0) {
                extraHub = sh.hubs[0].first;
                candGoals.push_back(extraHub);
            }

            for (u64 g : candGoals) {
                int cap = min(18, minCostFound + 3);
                Plan pl = backwardBeam(g, cap);
                if (pl.cost <= cap && !pl.seq.empty()) {
                    if (g != extraHub && pl.cost < minCostFound) minCostFound = pl.cost;
                    plans.push_back(move(pl));
                }
            }

            if (plans.empty()) {
                // Emergency fallback: add a productive S1 value to grow V!
                u64 pick = 0;
                if (!inV(1) && inS1(1)) pick = 1;
                else if (!S1.empty()) pick = S1[rng(S1.size())];
                if (!pick) break;
                addVal(pick);
                continue;
            }

            // 4. SHARED MIDDLE-LAYER INTERSECTION ACROSS ALL TARGET PLANS!!
            // Count how many distinct target plans use each intermediate value w!
            unordered_map<u64, int> sharedCnt;
            for (auto& pl : plans) {
                unordered_set<u64> uniq(pl.seq.begin(), pl.seq.end());
                for (u64 x : uniq) if (x != pl.goal) sharedCnt[x]++;
            }

            // Check if ANY 1-op-reachable value w in S1 is shared by >= 2 DIFFERENT target plans!
            u64 bestSharedS1 = 0; int bestSC = 1; double bestSS = -1e18;
            for (auto& kv : sharedCnt) {
                if (kv.second >= 2 && inS1(kv.first)) {
                    double sc = kv.second * 10.0 + 0.15 * bitLen(kv.first)
                                - (fInter.count(kv.first) ? 4.0 * cfg.antiFrontier : 0.0)
                                + cfg.noise * rng.u();
                    if (kv.second > bestSC || (kv.second == bestSC && sc > bestSS)) {
                        bestSC = kv.second; bestSS = sc; bestSharedS1 = kv.first;
                    }
                }
            }
            if (bestSharedS1) {
                addVal(bestSharedS1);
                continue;
            }

            // In hubFirstMode == 2 (deferred-target): early on, add ONLY the first 1-2 middle-layer
            // intermediates of the best plan instead of committing the whole private chain,
            // so the shared middle layer grows before targets commit!
            int bi = 0; double bestEff = 1e18;
            for (size_t i = 0; i < plans.size(); i++) {
                auto& pl = plans[i];
                double eff = (double)pl.cost;
                if (pl.goal == extraHub) eff -= 2.5; // bonus for building a high-value hidden base!
                // Discount for shared intermediates, middle-layer values, and anti-frontier diversity
                int midCnt = 0;
                for (u64 x : pl.seq) {
                    if (x == pl.goal) continue;
                    int sc = sharedCnt[x];
                    if (sc >= 2) eff -= cfg.shareBonus * (sc - 1);
                    int bl = bitLen(x);
                    if (bl >= 12 && bl <= maxTbits - 8) midCnt++;
                    if (fInter.count(x)) eff += 0.35 * cfg.antiFrontier;
                }
                eff -= cfg.midBonus * midCnt;
                // Normalize slightly by bitLen of target so we don't always leave hardest 60b targets last
                if (cfg.hubFirstMode == 3) eff -= 0.04 * bitLen(pl.goal);
                eff += cfg.noise * rng.u();
                if (eff < bestEff) { bestEff = eff; bi = (int)i; }
            }

            auto& chosen = plans[bi];
            if (cfg.hubFirstMode == 2 && (int)V.size() < 45 && chosen.cost >= 6 && chosen.seq.size() >= 3) {
                // Add only the first 2 values (shared middle-layer seeds) and re-evaluate ALL targets!
                vector<u64> pref(chosen.seq.begin(), chosen.seq.begin() + 2);
                commitPlan(pref);
            } else {
                commitPlan(chosen.seq);
            }
        }
        return U.empty();
    }
};

// ============================================================================
// I/O & Multi-Lineage Driver
// ============================================================================
static vector<u64> parseList(const string& s) {
    vector<u64> r; u64 cur = 0; bool in = false;
    for (char c : s) { if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in = true; } else { if (in) r.push_back(cur); cur = 0; in = false; } }
    if (in) r.push_back(cur);
    return r;
}
static map<string, Puzzle> loadPuzzles(const string& path) {
    ifstream f(path); string line; map<string, Puzzle> out; getline(f, line);
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(','); string id = line.substr(0, c1);
        size_t a1 = line.find('[', c1), b1 = line.find(']', a1), a2 = line.find('[', b1), b2 = line.find(']', a2);
        Puzzle p; p.id = id; p.start = parseList(line.substr(a1, b1 - a1 + 1)); p.targets = parseList(line.substr(a2, b2 - a2 + 1));
        size_t c3 = line.find(',', b2), c4 = line.find(',', c3 + 1); p.L = stoull(line.substr(c3 + 1, c4 - c3 - 1));
        out[id] = p;
    }
    return out;
}
static map<string, vector<Ins>> loadSubmission(const string& path, const unordered_set<string>& onlyIds) {
    ifstream f(path); string line; map<string, vector<Ins>> out; getline(f, line);
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(','); string id = line.substr(0, c1);
        if (!onlyIds.empty() && !onlyIds.count(id)) continue;
        vector<Ins> prog; size_t p = c1 + 1;
        while ((p = line.find('[', p)) != string::npos) {
            if (p + 1 < line.size() && line[p + 1] == '[') { p++; continue; }
            size_t q = line.find(']', p); if (q == string::npos) break;
            string tok = line.substr(p + 1, q - p - 1);
            char op = 0; for (char c : tok) if (c == '+' || c == '-' || c == '*' || c == '/') { op = c; break; }
            if (op) {
                vector<int> nums; int cur = 0; bool in = false;
                for (char c : tok) { if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in = true; } else if (in) { nums.push_back(cur); cur = 0; in = false; } }
                if (in) nums.push_back(cur);
                if (nums.size() == 3) prog.push_back({op, nums[0], nums[1], nums[2]});
            }
            p = q + 1;
        }
        out[id] = move(prog);
    }
    return out;
}
static vector<u64> progValues(const Puzzle& p, const vector<Ins>& prog) {
    vector<u64> R(48, 0), S;
    for (size_t i = 0; i < p.start.size(); i++) R[i] = p.start[i];
    for (auto& I : prog) {
        u64 x = R[I.a], y = R[I.b];
        u64 v = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y;
        R[I.d] = v; S.push_back(v);
    }
    return S;
}
static double calcOverlap(const vector<u64>& A, const unordered_set<u64>& B) {
    if (A.empty()) return 0.0;
    int hit = 0; for (u64 v : A) if (B.count(v)) hit++;
    return (double)hit / (double)A.size();
}

int main(int argc, char** argv) {
    string puzPath, subPath, idsPath, outWins, outStarts;
    int threads = 3, lineages = 8, beamW = 24, maxDepth = 6;
    u64 seedBase = 100;
    bool doHybrid = true;

    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--sub") subPath = nx();
        else if (a == "--ids") idsPath = nx();
        else if (a == "--wins") outWins = nx();
        else if (a == "--starts-out") outStarts = nx();
        else if (a == "--threads") threads = stoi(nx());
        else if (a == "--lineages") lineages = stoi(nx());
        else if (a == "--beam") beamW = stoi(nx());
        else if (a == "--depth") maxDepth = stoi(nx());
        else if (a == "--seed") seedBase = stoull(nx());
        else if (a == "--no-hybrid") doHybrid = false;
    }
    threads = max(1, min(threads, 3));

    auto P = loadPuzzles(puzPath);
    vector<string> ids;
    unordered_set<string> idSet;
    if (!idsPath.empty()) {
        ifstream f(idsPath); string s;
        while (f >> s) if (P.count(s)) { ids.push_back(s); idSet.insert(s); }
    } else {
        for (auto& kv : P) { ids.push_back(kv.first); idSet.insert(kv.first); }
    }
    auto SUB = loadSubmission(subPath, idSet);

    FILE* fw = outWins.empty() ? nullptr : fopen(outWins.c_str(), "a");
    FILE* fs = outStarts.empty() ? nullptr : fopen(outStarts.c_str(), "a");
    atomic<int> nextIdx(0);
    mutex mtx;
    int totBeat = 0, totSaved = 0;
    double sumGapPct = 0.0;

    auto worker = [&]() {
        for (;;) {
            int idx = nextIdx++;
            if (idx >= (int)ids.size()) break;
            const string& pid = ids[idx];
            const Puzzle& p = P[pid];
            const auto& fprog = SUB[pid];
            int flen = (int)fprog.size();
            vector<u64> fvalsVec = progValues(p, fprog);
            unordered_set<u64> fvals(fvalsVec.begin(), fvalsVec.end());
            unordered_set<u64> tset(p.targets.begin(), p.targets.end());
            unordered_set<u64> fInter;
            for (u64 v : fvalsVec) if (!tset.count(v)) fInter.insert(v);

            double t0 = nowSec();
            StructHubs sh; sh.extract(p);
            DagTool dt(p);

            struct Lin { int len; double ov; vector<u64> vals; string tag; };
            vector<Lin> pool;

            for (int li = 0; li < lineages; li++) {
                BeamParams bp;
                bp.seed = seedBase * 10007ULL + idx * 131ULL + li * 19ULL + 7;
                bp.beamW = beamW;
                bp.maxDepth = maxDepth;
                bp.hubFirstMode = li % 4;
                bp.antiFrontier = (li % 4 == 0) ? 0.0 : (0.5 + 0.25 * (li % 3));
                bp.shareBonus = 0.6 + 0.4 * (li % 3);
                bp.noise = 0.12 + 0.12 * (li % 4);

                BeamHubSynth bhs(p, sh, fInter, bp);
                if (!bhs.synthesize()) continue;
                Rng prng(bp.seed + 777);
                auto pruned = dt.pruneSet(bhs.Vord, prng, 5);
                double ov = calcOverlap(pruned, fvals);
                pool.push_back({(int)pruned.size(), ov, move(pruned), "M" + to_string(bp.hubFirstMode)});
            }

            sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });

            // Multi-lineage UNION-PRUNE crossover among top 3 fresh lineages!
            vector<Lin> xpool;
            int nt = min(3, (int)pool.size());
            for (int i = 0; i < nt; i++) {
                for (int j = i + 1; j < nt; j++) {
                    vector<u64> uni = pool[i].vals;
                    uni.insert(uni.end(), pool[j].vals.begin(), pool[j].vals.end());
                    Rng prng(seedBase + i * 31 + j * 97 + idx);
                    auto pr = dt.pruneSet(uni, prng, 8);
                    xpool.push_back({(int)pr.size(), calcOverlap(pr, fvals), move(pr), "X(" + pool[i].tag + "+" + pool[j].tag + ")"});
                }
            }
            for (auto& x : xpool) pool.push_back(move(x));

            // Hybrid union with frontier (transplants whole shared middle layers!)
            if (doHybrid && !pool.empty()) {
                sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });
                vector<u64> uni = pool[0].vals;
                uni.insert(uni.end(), fvalsVec.begin(), fvalsVec.end());
                Rng prng(seedBase + 99991 + idx);
                auto pr = dt.pruneSet(uni, prng, 10);
                pool.push_back({(int)pr.size(), calcOverlap(pr, fvals), move(pr), "HYB"});
            }

            sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });

            // Schedule best pure new-lineage (<50% ov) and best overall!
            int bestNewLen = 9999; double bestNewOv = 1.0; int bestNewIdx = -1;
            for (size_t i = 0; i < pool.size(); i++) {
                if (pool[i].ov < 0.50) { bestNewLen = pool[i].len; bestNewOv = pool[i].ov; bestNewIdx = (int)i; break; }
            }

            vector<Ins> winProg; int winLen = flen; double winOv = 1.0; string winTag = "-";
            vector<Ins> startProg; int startLen = 9999; double startOv = 1.0;

            Rng srng(seedBase + idx * 555 + 11);
            // Try scheduling top fresh <50% lineage (for downstream anneal!)
            if (bestNewIdx >= 0) {
                vector<Ins> tmp;
                if (dt.schedule(pool[bestNewIdx].vals, tmp, srng, 120)) {
                    startLen = (int)tmp.size(); startOv = pool[bestNewIdx].ov; startProg = move(tmp);
                    if (startLen < winLen) { winLen = startLen; winProg = startProg; winOv = startOv; winTag = pool[bestNewIdx].tag; }
                }
            }
            // Also check best overall if strictly shorter than frontier
            if (!pool.empty() && pool[0].len < winLen) {
                vector<Ins> tmp;
                if (dt.schedule(pool[0].vals, tmp, srng, 160)) {
                    if ((int)tmp.size() < winLen) {
                        winLen = (int)tmp.size(); winProg = move(tmp); winOv = pool[0].ov; winTag = pool[0].tag;
                    }
                }
            }

            double el = nowSec() - t0;
            lock_guard<mutex> g(mtx);
            int topLen = pool.empty() ? 9999 : pool[0].len;
            double topOv = pool.empty() ? 1.0 : pool[0].ov;
            string topTag = pool.empty() ? "-" : pool[0].tag;
            double gapPct = 100.0 * (bestNewLen - flen) / max(1, flen);
            sumGapPct += gapPct;
            bool beat = !winProg.empty() && winLen < flen;
            if (beat) {
                totBeat++; totSaved += (flen - winLen);
                if (fw) {
                    fprintf(fw, "R %s %d %d %.3f %s\n", pid.c_str(), flen, winLen, winOv, winTag.c_str());
                    for (auto& I : winProg) fprintf(fw, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                    fflush(fw);
                }
            }
            if (fs && !startProg.empty()) {
                fprintf(fs, "J %s 60 %llu %zu\n", pid.c_str(), (unsigned long long)(seedBase + idx * 17 + 1), startProg.size());
                for (auto& I : startProg) fprintf(fs, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                fflush(fs);
            }
            printf("%s front=%3d | top=%3d(ov=%.2f,%s) newLin=%3d(%+5.1f%%,ov=%.2f) sched=%s | %s %.1fs\n",
                   pid.c_str(), flen, topLen, topOv, topTag.c_str(),
                   bestNewLen, gapPct, bestNewOv,
                   startProg.empty() ? "FAIL" : to_string(startLen).c_str(),
                   beat ? "BEAT RAW!!" : "", el);
            fflush(stdout);
        }
    };

    vector<thread> th;
    for (int i = 0; i < threads; i++) th.emplace_back(worker);
    for (auto& t : th) t.join();
    if (fw) fclose(fw);
    if (fs) fclose(fs);
    printf("SUMMARY n=%zu avgNewGap=%+.2f%% beatRaw=%d savedRaw=%d\n", ids.size(), sumGapPct / max<size_t>(1, ids.size()), totBeat, totSaved);
    return 0;
}
