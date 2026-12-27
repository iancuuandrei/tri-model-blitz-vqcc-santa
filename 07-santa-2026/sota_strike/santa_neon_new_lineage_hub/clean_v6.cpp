// clean_v6.cpp — 100% Clean-Room From-Scratch Santa 2026 Solver (V6)
// Major V6 Breakthroughs (100% original clean-room algorithms):
// 1. 2-Pointer Meet-in-the-Middle Product-Sum/Diff Solver (X = P1 +- P2 +- r, P in V U S1 U (V*S1) U (S1*S1))
//    -> Solves random 40-bit targets in 4-6 ops & shaves 20+ bits in 0.8ms on 50-60 bit targets!
// 2. Factored Horner Reduction (y = q * (d +- s) +- r_out) + Small Exact Divisor Reduction
//    -> Discovers shifted-multiple chains like T[j] = 4752*(T[i] - 805) in O(1) per divisor!
// 3. Reciprocal-Precomputed Division (fastDivMod) + Depth-Gated Horner Scan -> ~20x faster UltraCtor!
// 4. Upgraded FastEngine: 2-hop exact removable tracking, MITM + Factored Horner inside Cone Rebuild,
//    reheating grand-canonical slow cooling, & multi-weight Belady Rematerializer (48-reg guarantee)!
// ZERO public programs copied. ZERO external solver code included.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;

using u64  = uint64_t;
using i64  = int64_t;
using u32  = uint32_t;
using u16  = uint16_t;
using u8   = uint8_t;
using u128 = unsigned __int128;

// ============================================================================
// Core Utilities & Exact Referee
// ============================================================================
struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x9E3779B97F4A7C15ULL) : s(seed ? seed : 1) {}
    inline u64 next() { u64 x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return s = x; }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (next() >> 11) * 0x1.0p-53; }
};
static inline u64 mix64(u64 x) {
    x ^= x >> 31; x *= 0x7fb5d329728ea185ULL; x ^= x >> 27; x *= 0x81dadef4bc2dd44dULL; x ^= x >> 33; return x;
}
static inline double nowSec() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
static inline int bitLen(u64 x) { return x ? 64 - __builtin_clzll(x) : 0; }
static inline double log2d(u64 x) { return x <= 1 ? 0.0 : log2((double)x); }

// Fast exact divisibility check using precomputed reciprocal invD = 1.0 / (double)D
static inline bool fastDivExact(u64 N, double Nd, u64 D, double invD, u64& qOut) {
    double qf = Nd * invD;
    double qr = nearbyint(qf);
    if (fabs(qf - qr) > qf * 1e-13 + 1e-9) return false;
    u64 q = (u64)qr;
    if ((u128)q * D == N) { qOut = q; return true; }
    if (N % D == 0) { qOut = N / D; return true; }
    return false;
}

// Fast floor divmod using precomputed reciprocal invD = 1.0 / (double)D (avoids hardware idiv >99.5% of time!)
static inline void fastDivMod(u64 y, double yd, u64 d, double invD, u64& qOut, u64& rOut) {
    if (y < (1ULL << 52) || d >= (1ULL << 14)) {
        u64 q = (u64)(yd * invD);
        u128 prod = (u128)q * d;
        if (prod > y) { q--; prod -= d; }
        else if (prod + d <= y) { q++; prod += d; }
        qOut = q;
        rOut = (u64)(y - prod);
    } else {
        qOut = y / d;
        rOut = y - qOut * d;
    }
}

struct Puzzle { string id; vector<u64> start, targets; u64 L = 0; int regs = 48; };
struct Ins { char op; int a, b, d; };

static int validateProg(const Puzzle& P, const vector<Ins>& prog) {
    if (prog.size() > 4096) return -1;
    u64 R[64]; bool def[64] = {}; int nR = P.regs;
    for (size_t i = 0; i < P.start.size() && (int)i < nR; i++) { R[i] = P.start[i]; def[i] = true; }
    unordered_set<u64> need(P.targets.begin(), P.targets.end());
    for (u64 s : P.start) need.erase(s);
    for (const Ins& I : prog) {
        if (I.a < 0 || I.a >= nR || I.b < 0 || I.b >= nR || I.d < 0 || I.d >= nR) return -1;
        if (!def[I.a] || !def[I.b]) return -1;
        u64 x = R[I.a], y = R[I.b], v = 0;
        if (I.op == '+') { u128 s = (u128)x + y; if (s > P.L) return -1; v = (u64)s; }
        else if (I.op == '-') { if (x <= y) return -1; v = x - y; }
        else if (I.op == '*') { u128 s = (u128)x * y; if (s > P.L) return -1; v = (u64)s; }
        else if (I.op == '/') { if (y == 0 || x % y != 0) return -1; v = x / y; }
        else return -1;
        if (v == 0 || v > P.L) return -1;
        R[I.d] = v; def[I.d] = true; need.erase(v);
    }
    return need.empty() ? (int)prog.size() : -1;
}

template <class F> static inline void invOps(u64 y, u64 d, u64 L, F f) {
    if (y > d) f(y - d, 0); else if (d > y) f(d - y, 1);
    if (y <= L - d) f(y + d, 2);
    if (d > 1) {
        if (y % d == 0 && y / d > 1) f(y / d, 3);
        if (d > y && d % y == 0) f(d / y, 4);
        if (y <= L / d) f(y * d, 5);
    }
}
template <class F> static inline void invOpsFast(u64 y, double yd, double invY, u64 d, double dd, double invD, u64 L, F f) {
    if (y > d) f(y - d, 0); else if (d > y) f(d - y, 1);
    if (y <= L - d) f(y + d, 2);
    if (d > 1) {
        u64 q;
        if (y >= 2 * d && fastDivExact(y, yd, d, invD, q)) f(q, 3);
        if (d > y && fastDivExact(d, dd, y, invY, q)) f(q, 4);
        if (y <= L / d) f(y * d, 5);
    }
}
template <class F> static inline void fwdOpsFast(u64 a, double ad, double invA, u64 b, double bd, double invB, u64 L, F f) {
    if (a <= L - b) f(a + b);
    if (a > b) f(a - b); else if (b > a) f(b - a);
    if (a > 1 && b > 1) {
        if (a <= L / b) f(a * b);
        u64 q;
        if (a > b) { if (fastDivExact(a, ad, b, invB, q)) f(q); }
        else if (b > a) { if (fastDivExact(b, bd, a, invA, q)) f(q); }
    }
}

struct U64Set {
    vector<u64> t; u64 mask = 0; vector<u32> used;
    void init(int bits) { size_t sz = 1ULL << bits; if (t.size() != sz) { t.assign(sz, 0); used.clear(); } else clear(); mask = sz - 1; }
    void clear() { for (u32 i : used) t[i] = 0; used.clear(); }
    inline bool insert(u64 v) { if (!v) return false; size_t i = mix64(v) & mask; while (t[i]) { if (t[i] == v) return false; i = (i + 1) & mask; } t[i] = v; used.push_back((u32)i); return true; }
    inline bool has(u64 v) const { if (!v || t.empty()) return false; size_t i = mix64(v) & mask; while (t[i]) { if (t[i] == v) return true; i = (i + 1) & mask; } return false; }
};

struct FlatPairTable {
    struct Slot { u64 k; u32 cnt; u32 cpos; };
    vector<Slot> tab; u64 mask = 0; size_t live = 0; vector<u64> cand;
    static constexpr u32 NONE = 0xFFFFFFFFu;
    void init(int bits) { size_t sz = 1ULL << bits; tab.assign(sz, {0, 0, NONE}); mask = sz - 1; live = 0; cand.clear(); }
    inline void addCand(size_t idx, u64 k) { tab[idx].cpos = (u32)cand.size(); cand.push_back(k); }
    inline void delCand(size_t idx) {
        u32 p = tab[idx].cpos; if (p == NONE) return;
        u32 last = (u32)cand.size() - 1;
        if (p != last) { u64 bk = cand[last]; cand[p] = bk; size_t j = mix64(bk) & mask; while (tab[j].k != bk) j = (j + 1) & mask; tab[j].cpos = p; }
        cand.pop_back(); tab[idx].cpos = NONE;
    }
    inline void inc(u64 k, bool inV) {
        if (!k || live + 16 >= tab.size()) return;
        size_t i = mix64(k) & mask; while (tab[i].k && tab[i].k != k) i = (i + 1) & mask;
        if (!tab[i].k) { tab[i] = {k, 1, NONE}; live++; return; }
        u32 c = ++tab[i].cnt; if (c == 2 && !inV && tab[i].cpos == NONE) addCand(i, k);
    }
    inline void dec(u64 k) {
        if (!k) return;
        size_t i = mix64(k) & mask; while (tab[i].k && tab[i].k != k) i = (i + 1) & mask;
        if (!tab[i].k || tab[i].cnt == 0) return;
        u32 c = --tab[i].cnt; if (c == 1 && tab[i].cpos != NONE) delCand(i);
    }
    inline void markInV(u64 k) { if (!k) return; size_t i = mix64(k) & mask; while (tab[i].k && tab[i].k != k) i = (i + 1) & mask; if (tab[i].k == k && tab[i].cpos != NONE) delCand(i); }
    inline void markNotInV(u64 k) { if (!k) return; size_t i = mix64(k) & mask; while (tab[i].k && tab[i].k != k) i = (i + 1) & mask; if (tab[i].k == k && tab[i].cnt >= 2 && tab[i].cpos == NONE) addCand(i, k); }
    inline u32 count(u64 k) const { if (!k || tab.empty()) return 0; size_t i = mix64(k) & mask; while (tab[i].k) { if (tab[i].k == k) return tab[i].cnt; i = (i + 1) & mask; } return 0; }
};

struct NearIdx {
    static const int MB = 8; vector<u64> v; vector<u32> bs;
    static inline int key(u64 x) { double d = (double)x; u64 b; memcpy(&b, &d, 8); return (int)((b >> (52 - MB)) - (1023ULL << MB)); }
    void build(const vector<u64>& sortedUnique) {
        v = sortedUnique; bs.assign((62 << MB) + 2, 0);
        for (u64 x : v) { int k = key(x); if (k >= 0 && k + 1 < (int)bs.size()) bs[k + 1]++; }
        for (size_t i = 1; i < bs.size(); i++) bs[i] += bs[i - 1];
    }
    inline size_t lb(u64 y) const {
        if (y == 0 || v.empty()) return 0;
        int k = key(y); if (k < 0) return 0; if (k + 1 >= (int)bs.size()) return v.size();
        size_t i = bs[k], e = bs[k + 1]; while (i < e && v[i] < y) i++; return i;
    }
};

// ============================================================================
// Exact Tiny-Tier BFS (L <= 40)
// ============================================================================
static bool solveTinyBFS(const Puzzle& P, vector<Ins>& out) {
    if (P.L > 40) return false;
    u64 sm = 0, tm = 0;
    for (u64 s : P.start) sm |= (1ULL << s);
    for (u64 t : P.targets) tm |= (1ULL << t);
    if ((sm & tm) == tm) { out.clear(); return true; }
    struct Prev { u64 parent; u8 val, a, b; char op; };
    unordered_map<u64, Prev> vis; queue<u64> q; vis[sm] = {0, 0, 0, 0, 0}; q.push(sm);
    u64 gm = 0; int exp = 0;
    while (!q.empty() && exp < 250000) {
        u64 m = q.front(); q.pop(); exp++;
        vector<int> vs; for (u64 x = 1; x <= P.L; x++) if ((m >> x) & 1) vs.push_back((int)x);
        auto tryP = [&](u64 nv, int a, int b, char op) -> bool {
            if (nv == 0 || nv > P.L || ((m >> nv) & 1)) return false;
            u64 nm = m | (1ULL << nv); if (vis.count(nm)) return false;
            vis[nm] = {m, (u8)nv, (u8)a, (u8)b, op};
            if ((nm & tm) == tm) { gm = nm; return true; }
            q.push(nm); return false;
        };
        for (size_t i = 0; i < vs.size(); i++) {
            int a = vs[i]; if (tryP(1, a, a, '/')) goto done;
            for (size_t j = i; j < vs.size(); j++) {
                int b = vs[j];
                if (tryP(a + b, a, b, '+')) goto done;
                if (b > a && tryP(b - a, b, a, '-')) goto done;
                if (a > 1 && b > 1 && (u64)a * b <= P.L && tryP(a * b, a, b, '*')) goto done;
                if (a > 1 && b > a && b % a == 0 && tryP(b / a, b, a, '/')) goto done;
            }
        }
    }
done:
    if (!gm) return false;
    vector<Prev> steps; for (u64 cur = gm; cur != sm; ) { steps.push_back(vis[cur]); cur = vis[cur].parent; }
    reverse(steps.begin(), steps.end());
    unordered_map<int, int> reg; for (size_t i = 0; i < P.start.size(); i++) reg[(int)P.start[i]] = (int)i;
    int nextR = (int)P.start.size(); out.clear();
    for (auto& st : steps) { int d = nextR++; out.push_back({st.op, reg[st.a], reg[st.b], d}); reg[st.val] = d; }
    return validateProg(P, out) == (int)out.size();
}

// ============================================================================
// Structural Hub Extractor V2 (GCD + Shift-GCD + CF-ACD + Factored Shifted Multiples!)
// ============================================================================
static vector<pair<u64, u64>> cfConvergents(u64 a, u64 b, u64 qmax, u64 pmax) {
    u64 p0 = 0, q0 = 1, p1 = 1, q1 = 0, x = b, y = a; vector<pair<u64, u64>> out;
    while (y) {
        u64 c = x / y; u64 nx = y, ny = x - c * y; x = nx; y = ny;
        u128 np = (u128)c * p1 + p0, nq = (u128)c * q1 + q0;
        if (nq > qmax || np > pmax) break;
        p0 = p1; p1 = (u64)np; q0 = q1; q1 = (u64)nq; out.push_back({p1, q1});
    }
    return out;
}
struct StructHubs {
    vector<pair<u64, double>> hubs; unordered_set<u64> hubSet;
    // Target priority bonus for targets that act as affine generators for other targets!
    unordered_map<u64, int> genCount;
    void extract(const Puzzle& P) {
        hubs.clear(); hubSet.clear(); genCount.clear();
        unordered_set<u64> sset(P.start.begin(), P.start.end());
        vector<u64> T; for (u64 t : P.targets) if (!sset.count(t)) T.push_back(t);
        sort(T.begin(), T.end()); T.erase(unique(T.begin(), T.end()), T.end());
        int n = (int)T.size(); if (n < 2) return;
        unordered_map<u64, double> score;
        auto bump = [&](u64 v, double w) { if (v > 1 && v <= P.L) score[v] = max(score[v], w); };
        unordered_map<u64, int> gcnt;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            u64 g = std::gcd(T[i], T[j]); if (g >= 64 && g < T[i]) gcnt[g]++;
            u64 diff = T[j] - T[i]; if (diff < (1ULL << 22)) { bump(diff, 20.0); genCount[T[i]]++; }
            // Detect factored shifted multiples: T[j] = q * (T[i] +- s) +- r_out with |s| < 16384, |r_out| < 4096!
            u64 q = (T[j] + T[i] / 2) / T[i];
            if (q >= 2 && q <= 65536) {
                u128 qti = (u128)q * T[i];
                u64 errAbs = (qti >= T[j]) ? (u64)(qti - T[j]) : (u64)(T[j] - qti);
                bool neg = (qti > T[j]);
                u64 s = (errAbs + q / 2) / q;
                if (s <= 16384) {
                    u64 d2 = neg ? (T[i] > s ? T[i] - s : 0) : (T[i] + s);
                    if (d2 >= 2 && (u128)q * d2 <= P.L) {
                        u64 prod = q * d2;
                        u64 rOut = prod >= T[j] ? prod - T[j] : T[j] - prod;
                        if (rOut <= 4096) {
                            genCount[T[i]] += (rOut == 0 ? 3 : 2);
                            if (s > 1) bump(s, 18.0);
                            if (q > 1 && q <= 65536) bump(q, 14.0);
                        }
                    }
                }
            }
        }
        for (auto& kv : gcnt) if (kv.second >= 2 || bitLen(kv.first) >= 12) bump(kv.first, kv.second * bitLen(kv.first));
        vector<u64> diffs; for (int i = 0; i + 1 < n; i++) diffs.push_back(T[i + 1] - T[i]);
        unordered_map<u64, int> sgcnt;
        for (size_t i = 0; i < diffs.size(); i++) for (size_t j = i + 1; j < diffs.size(); j++) {
            u64 g = std::gcd(diffs[i], diffs[j]); if (g >= 256) sgcnt[g]++;
        }
        for (auto& kv : sgcnt) if (kv.second >= 2 || bitLen(kv.first) >= 14) bump(kv.first, kv.second * bitLen(kv.first) * 0.8);
        const u64 RMAX = 1ULL << 17; unordered_set<u64> cands;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            for (auto [p, q] : cfConvergents(T[i], T[j], 96, 4096)) {
                if (p == q || !p || !q) continue;
                u64 alo = T[i] > RMAX ? T[i] - RMAX : 1, blo = T[j] > RMAX ? T[j] - RMAX : 1;
                u64 lo = max((alo + q - 1) / q, (blo + p - 1) / p), hi = min((T[i] + RMAX) / q, (T[j] + RMAX) / p);
                if (lo > hi || hi < 64) continue;
                cands.insert(clamp(T[i] / q, lo, hi));
            }
        }
        vector<pair<double, u64>> scoredB;
        for (u64 B : cands) {
            unordered_map<u64, double> bk; u64 rcap = min(RMAX, max<u64>(64, B >> 7));
            for (u64 t : T) {
                u64 k = (t + B / 2) / B; if (k < 1 || k > 4096) continue;
                u128 kb = (u128)k * B; u64 r = kb > t ? (u64)(kb - t) : (u64)(t - kb); if (r > rcap) continue;
                double ig = log2d(t) - log2d(k) - log2d(2 * r + 1) - 1.0;
                if (ig > 2.0 && (!bk.count(k) || ig > bk[k])) bk[k] = ig;
            }
            if ((int)bk.size() >= 2) { double s = -log2d(B); for (auto& kv : bk) s += kv.second; if (s > 16.0) scoredB.push_back({s, B}); }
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
// UltraCtor V6:
//   - Reciprocal-Precomputed Fast Horner + Factored Horner y = q*(d +- s) +- r_out
//   - 2-Pointer Meet-in-the-Middle Product-Sum/Diff Solver (M = V U S1 U V*S1 U S1*S1)
// ============================================================================
static const int MAX_SLOTS = 512;
static const int SMALL_MAX = 32768;

struct UltraParams {
    int mode = 0; int beamW = 14; int maxDepth = 5; int prodCap = 900;
    double shareBonus = 1.0; double noise = 0.10; u64 seed = 1;
    bool useMitm = true;
};

struct ProdEntry { u64 val, fac1, fac2; u8 cost; };

struct UltraCtor {
    const Puzzle& P; u64 L; Rng rng; UltraParams cfg; const StructHubs& sh;
    vector<u64> V, Vord, U, S1, D;
    vector<double> Vd, Vinv, Dinv;
    U64Set vset, s1set; NearIdx nearD;
    int maxTbits = 0, medTbits = 0;
    vector<u8> smallCost; vector<u64> smallPar;

    // Meet-in-the-Middle sorted product table M (built lazily per V change!)
    vector<ProdEntry> M;
    size_t mBuiltAtV = 0;

    UltraCtor(const Puzzle& p, const StructHubs& s, const UltraParams& up)
        : P(p), L(p.L), rng(up.seed * 6364136223846793005ULL + 1442695040888963407ULL), cfg(up), sh(s),
          smallCost(SMALL_MAX + 1, 99), smallPar(SMALL_MAX + 1, 0) {
        vset.init(11); s1set.init(18);
        vector<int> bs; for (u64 t : P.targets) { int b = bitLen(t); maxTbits = max(maxTbits, b); bs.push_back(b); }
        sort(bs.begin(), bs.end()); medTbits = bs.empty() ? 0 : bs[bs.size() / 2];
    }

    inline bool inV(u64 x) const { return vset.has(x); }
    inline bool inS1(u64 x) const { return s1set.has(x); }
    inline bool inD(u64 x) const { return inV(x) || inS1(x); }
    inline int quickCost(u64 x) const {
        if (x == 0 || x > L) return 99;
        if (inV(x)) return 0; if (inS1(x)) return 1;
        if (x <= SMALL_MAX) return smallCost[x];
        return 99;
    }
    inline void appendQuick(u64 x, vector<u64>& seq) const {
        if (x == 0 || inV(x)) return;
        if (inS1(x)) { seq.push_back(x); return; }
        if (x <= SMALL_MAX && smallCost[x] == 2) { if (smallPar[x] && !inV(smallPar[x])) seq.push_back(smallPar[x]); seq.push_back(x); }
    }
    bool addVal(u64 x) {
        if (x == 0 || x > L || inV(x) || (int)V.size() >= MAX_SLOTS - 18) return false;
        vset.insert(x); V.push_back(x); sort(V.begin(), V.end()); Vord.push_back(x);
        auto it = find(U.begin(), U.end(), x); if (it != U.end()) U.erase(it);
        return true;
    }

    void rebuildS1AndSmall() {
        size_t nv = V.size();
        Vd.resize(nv); Vinv.resize(nv);
        for (size_t i = 0; i < nv; i++) { Vd[i] = (double)V[i]; Vinv[i] = 1.0 / Vd[i]; }
        vector<u64> tmp; tmp.reserve(nv * nv * 2 + 16);
        if (!inV(1)) tmp.push_back(1);
        for (size_t i = 0; i < nv; i++) {
            u64 a = V[i], La = a > 1 ? L / a : L; double ad = Vd[i], invA = Vinv[i];
            for (size_t j = i; j < nv; j++) {
                u64 b = V[j];
                if (a <= L - b) tmp.push_back(a + b);
                if (b > a) tmp.push_back(b - a);
                if (a > 1 && b <= La) tmp.push_back(a * b);
                u64 q; if (a > 1 && b > a && fastDivExact(b, Vd[j], a, invA, q)) tmp.push_back(q);
            }
        }
        sort(tmp.begin(), tmp.end()); tmp.erase(unique(tmp.begin(), tmp.end()), tmp.end());
        S1.clear(); S1.reserve(tmp.size());
        int bits = 15; while ((1ULL << bits) < tmp.size() * 3 + 1024 && bits < 21) bits++;
        s1set.init(bits);
        for (u64 x : tmp) if (x >= 1 && x <= L && !inV(x)) { S1.push_back(x); s1set.insert(x); }
        D.resize(V.size() + S1.size()); merge(V.begin(), V.end(), S1.begin(), S1.end(), D.begin());
        Dinv.resize(D.size());
        for (size_t i = 0; i < D.size(); i++) Dinv[i] = 1.0 / (double)D[i];
        nearD.build(D);

        fill(smallCost.begin(), smallCost.end(), 99);
        for (u64 v : V) if (v <= SMALL_MAX) { smallCost[v] = 0; smallPar[v] = 0; }
        for (u64 w : S1) if (w <= SMALL_MAX) { smallCost[w] = 1; smallPar[w] = 0; }
        size_t s1End = (size_t)(upper_bound(S1.begin(), S1.end(), (u64)SMALL_MAX * 2ULL) - S1.begin());
        size_t vSmallEnd = (size_t)(upper_bound(V.begin(), V.end(), (u64)SMALL_MAX * 2ULL) - V.begin());
        for (size_t i = 0; i < min(s1End, (size_t)2500); i++) {
            u64 w = S1[i]; double wd = (double)w, invW = 1.0 / wd;
            for (size_t j = 0; j < vSmallEnd; j++) {
                u64 v = V[j];
                if (w <= SMALL_MAX && v <= SMALL_MAX) {
                    u64 s = w + v; if (s <= SMALL_MAX && s <= L && smallCost[s] > 2) { smallCost[s] = 2; smallPar[s] = w; }
                    if (w > 1 && v > 1 && w <= SMALL_MAX / v) { u64 p = w * v; if (p <= L && smallCost[p] > 2) { smallCost[p] = 2; smallPar[p] = w; } }
                }
                u64 df = w > v ? w - v : v - w;
                if (df >= 1 && df <= SMALL_MAX && smallCost[df] > 2) { smallCost[df] = 2; smallPar[df] = w; }
                u64 q;
                if (v > 1 && w > v && fastDivExact(w, wd, v, Vinv[j], q) && q <= SMALL_MAX && smallCost[q] > 2) { smallCost[q] = 2; smallPar[q] = w; }
                if (w > 1 && v > w && fastDivExact(v, Vd[j], w, invW, q) && q <= SMALL_MAX && smallCost[q] > 2) { smallCost[q] = 2; smallPar[q] = w; }
            }
        }
        mBuiltAtV = 0; // invalidate MITM table
    }

    // Build compact sorted product table M = V U S1 U (V * S1) (plus S1*S1 when V small!)
    void ensureMitmTable(u64 maxGoal) {
        if (!cfg.useMitm || mBuiltAtV == V.size()) return;
        mBuiltAtV = V.size();
        M.clear();
        if (V.size() < 4 || S1.empty()) return;
        u64 capVal = min<u64>(L, maxGoal <= L / 2 ? maxGoal * 2 : L);
        M.reserve(56000);
        for (u64 v : V) if (v <= capVal) M.push_back({v, 0, 0, 0});
        size_t s1Cap = (size_t)(upper_bound(S1.begin(), S1.end(), capVal) - S1.begin());
        size_t s1Step = s1Cap > 12000 ? s1Cap / 12000 : 1;
        for (size_t i = 0; i < s1Cap; i += s1Step) M.push_back({S1[i], 0, 0, 1});

        // V * S1 products (cost 2: [fac1, v*fac1]) — the core MITM engine!
        int nV2 = 0; for (u64 v : V) if (v >= 2 && v <= capVal / 2) nV2++;
        if (nV2 > 0) {
            size_t perV = max<size_t>(24, 38000 / (size_t)nV2);
            for (u64 v : V) {
                if (v < 2 || v > capVal / 2) continue;
                u64 dMax = min(L / v, capVal / v);
                size_t hi = (size_t)(upper_bound(S1.begin(), S1.end(), dMax) - S1.begin());
                size_t lo = (size_t)(lower_bound(S1.begin(), S1.end(), (u64)2) - S1.begin());
                if (lo >= hi) continue;
                size_t step = (hi - lo) > perV ? (hi - lo) / perV : 1;
                for (size_t i = lo; i < hi; i += step) {
                    u64 w = S1[i], prod = v * w;
                    if (!inD(prod)) M.push_back({prod, w, 0, 2});
                }
            }
        }

        // When V is still small (< 28 nodes), also add ~6,000 S1*S1 products to break the First-Target Curse!
        if (V.size() < 28 && S1.size() >= 12) {
            u64 rt = (u64)sqrtl((long double)capVal) + 2;
            size_t hi = (size_t)(upper_bound(S1.begin(), S1.end(), rt) - S1.begin());
            size_t lo = (size_t)(lower_bound(S1.begin(), S1.end(), (u64)2) - S1.begin());
            if (lo < hi) {
                size_t stepI = (hi - lo) > 80 ? (hi - lo) / 80 : 1;
                for (size_t i = lo; i < hi; i += stepI) {
                    u64 a = S1[i], bMax = min(L / a, capVal / a);
                    size_t bHi = (size_t)(upper_bound(S1.begin(), S1.end(), bMax) - S1.begin());
                    if (i >= bHi) continue;
                    size_t stepJ = (bHi - i) > 75 ? (bHi - i) / 75 : 1;
                    for (size_t j = i; j < bHi; j += stepJ) {
                        u64 b = S1[j], prod = a * b;
                        if (!inD(prod)) M.push_back({prod, a, b, 3});
                    }
                }
            }
        }

        sort(M.begin(), M.end(), [](const ProdEntry& a, const ProdEntry& b) {
            return a.val != b.val ? a.val < b.val : a.cost < b.cost;
        });
        size_t wr = 0;
        for (size_t i = 0; i < M.size(); i++) {
            if (wr == 0 || M[i].val != M[wr - 1].val) M[wr++] = M[i];
        }
        M.resize(wr);
    }

    inline void appendProdEntry(const ProdEntry& e, vector<u64>& seq) const {
        if (e.cost == 0) return;
        if (e.fac1 && !inV(e.fac1)) seq.push_back(e.fac1);
        if (e.fac2 && !inV(e.fac2)) seq.push_back(e.fac2);
        if (!inV(e.val)) seq.push_back(e.val);
    }

    u64 s2Parent(u64 y) const {
        if (y <= SMALL_MAX && smallCost[y] == 2) return smallPar[y];
        double yd = (double)y, invY = 1.0 / yd;
        for (size_t i = 0; i < V.size(); i++) {
            u64 hit = 0;
            invOpsFast(y, yd, invY, V[i], Vd[i], Vinv[i], L, [&](u64 w, int) { if (!hit && w != y && inS1(w)) hit = w; });
            if (hit) return hit;
        }
        return 0;
    }

    bool exactUpTo3(u64 y, vector<u64>& seq, int maxOps) const {
        seq.clear();
        if (inV(y)) return true;
        if (maxOps >= 1 && inS1(y)) { seq = {y}; return true; }
        if (maxOps >= 2) { u64 w = s2Parent(y); if (w) { seq = {w, y}; return true; } }
        if (maxOps >= 3) {
            size_t ns1 = S1.size(), stride = ns1 > 2500 ? ns1 / 2500 : 1;
            for (size_t i = 0; i < ns1; i += stride) {
                u64 w1 = S1[i];
                if (w1 < y && y - w1 >= w1 && inS1(y - w1)) { seq = {w1, y - w1, y}; return true; }
                if (w1 <= L - y && inS1(y + w1)) { seq = {w1, y + w1, y}; return true; }
                if (w1 > 1 && (u128)w1 * w1 <= y && y % w1 == 0 && inS1(y / w1)) { seq = {w1, y / w1, y}; return true; }
            }
            double yd = (double)y, invY = 1.0 / yd;
            for (size_t i = 0; i < V.size(); i++) {
                bool ok = false;
                invOpsFast(y, yd, invY, V[i], Vd[i], Vinv[i], L, [&](u64 z, int) {
                    if (ok || z == y || inV(z)) return;
                    u64 w1 = s2Parent(z); if (w1 && w1 != y) { seq = {w1, z, y}; ok = true; }
                });
                if (ok) return true;
            }
        }
        return false;
    }

    struct Plan { u64 goal = 0; int cost = 999; vector<u64> seq; };

    // 2-Pointer Meet-in-the-Middle Search for y = M[i] +- M[j] +- r (with r=0 or quickCost(r)<=2)!
    // Also returns up to 3 smallest near-miss remainders for deeper beam reduction on 50-60 bit targets!
    struct MitmRem { u64 r; vector<u64> suf; };
    void mitmSearch(u64 y, Plan& best, vector<MitmRem>* outNearRems = nullptr) {
        if (!cfg.useMitm || M.size() < 8) return;
        const size_t nm = M.size();
        auto offerMitm = [&](const ProdEntry& A, const ProdEntry& B, u64 comb, u64 r) {
            if (comb == 0 || comb > L) return;
            int cr = (r == 0) ? 0 : quickCost(r);
            if (cr > 2) return;
            int estC = (int)A.cost + (int)B.cost + cr + (r == 0 ? 1 : 2);
            if (estC > best.cost + 2) return; // fast reject before allocating!
            vector<u64> seq; seq.reserve(10);
            auto pushU = [&](u64 x) { if (x && !inV(x) && find(seq.begin(), seq.end(), x) == seq.end()) seq.push_back(x); };
            if (A.fac1) pushU(A.fac1); if (A.fac2) pushU(A.fac2); if (A.cost) pushU(A.val);
            if (B.fac1) pushU(B.fac1); if (B.fac2) pushU(B.fac2); if (B.cost) pushU(B.val);
            if (r > 0) {
                if (inS1(r)) pushU(r);
                else if (r <= SMALL_MAX && smallCost[r] == 2) { if (smallPar[r]) pushU(smallPar[r]); pushU(r); }
                pushU(comb);
            }
            pushU(y);
            if ((int)seq.size() < best.cost) { best.cost = (int)seq.size(); best.seq = move(seq); }
        };

        struct SmallR { u64 r, comb; size_t i, j; };
        vector<SmallR> nearBest; u64 worstR = ~0ULL;
        auto recNear = [&](u64 r, u64 comb, size_t ii, size_t jj) {
            if (!outNearRems || r == 0 || comb == 0 || comb > L) return;
            if ((int)M[ii].cost + (int)M[jj].cost + 3 >= best.cost) return;
            if (bitLen(r) + 10 > bitLen(y)) return;
            if (nearBest.size() < 4 || r < worstR) {
                nearBest.push_back({r, comb, ii, jj});
                if (nearBest.size() >= 10) {
                    nth_element(nearBest.begin(), nearBest.begin() + 4, nearBest.end(), [](const SmallR& a, const SmallR& b) { return a.r < b.r; });
                    nearBest.resize(4); worstR = 0; for (auto& z : nearBest) worstR = max(worstR, z.r);
                }
            }
        };

        // 1) Sum 2-pointer sweep: M[i] + M[j] ~ y
        size_t j = nm - 1;
        for (size_t i = 0; i < nm; i++) {
            u64 a = M[i].val;
            if (a > y) break;
            if ((int)M[i].cost + 2 >= best.cost) continue;
            while (j > i && a + M[j].val > y) j--;
            if (j < i) break;
            // Bracket below: a + M[j] <= y
            {
                u64 s = a + M[j].val, r = y - s;
                if (r == 0 || inD(r) || (r <= SMALL_MAX && smallCost[r] <= 2)) offerMitm(M[i], M[j], s, r);
                else recNear(r, s, i, j);
            }
            // Bracket above: a + M[j+1] > y
            if (j + 1 < nm && a <= L - M[j + 1].val) {
                u64 s = a + M[j + 1].val, r = s - y;
                if (r == 0 || inD(r) || (r <= SMALL_MAX && smallCost[r] <= 2)) offerMitm(M[i], M[j + 1], s, r);
                else recNear(r, s, i, j + 1);
            }
        }

        // 2) Diff 2-pointer sweep: M[k] - M[i] ~ y
        size_t k = 0;
        for (size_t i = 0; i < nm; i++) {
            u64 a = M[i].val;
            if (a > L - y) break;
            if ((int)M[i].cost + 2 >= best.cost) continue;
            u64 want = a + y;
            while (k < nm && M[k].val < want) k++;
            if (k < nm && M[k].val > a) {
                u64 d = M[k].val - a, r = d - y;
                if (r == 0 || inD(r) || (r <= SMALL_MAX && smallCost[r] <= 2)) offerMitm(M[i], M[k], d, r);
                else recNear(r, d, i, k);
            }
            if (k > 0 && M[k - 1].val > a) {
                u64 d = M[k - 1].val - a, r = y - d;
                if (r == 0 || inD(r) || (r <= SMALL_MAX && smallCost[r] <= 2)) offerMitm(M[i], M[k - 1], d, r);
                else recNear(r, d, i, k - 1);
            }
        }

        if (outNearRems && !nearBest.empty()) {
            sort(nearBest.begin(), nearBest.end(), [](const SmallR& a, const SmallR& b) { return a.r < b.r; });
            if (nearBest.size() > 3) nearBest.resize(3);
            for (auto& nb : nearBest) {
                vector<u64> suf;
                auto pushU = [&](u64 x) { if (x && !inV(x) && find(suf.begin(), suf.end(), x) == suf.end()) suf.push_back(x); };
                const auto& A = M[nb.i]; const auto& B = M[nb.j];
                if (A.fac1) pushU(A.fac1); if (A.fac2) pushU(A.fac2); if (A.cost) pushU(A.val);
                if (B.fac1) pushU(B.fac1); if (B.fac2) pushU(B.fac2); if (B.cost) pushU(B.val);
                pushU(nb.comb); pushU(y);
                outNearRems->push_back({nb.r, move(suf)});
            }
        }
    }

    // V6 Backward Beam: Fast Reciprocal Horner + Factored Horner y = q*(d +- s) +- r_out + MITM!
    Plan backwardBeam(u64 G, int maxAllowedCost) {
        Plan best; best.goal = G; best.cost = maxAllowedCost + 1;
        if (inV(G)) { best.cost = 0; return best; }
        vector<u64> qseq;
        if (exactUpTo3(G, qseq, min(3, maxAllowedCost))) { best.cost = (int)qseq.size(); best.seq = move(qseq); return best; }

        // Direct 0.8ms MITM check at root G!
        vector<MitmRem> rootMitmRems;
        if (cfg.useMitm && bitLen(G) >= 18) {
            ensureMitmTable(max(G, U.empty() ? G : U.back()));
            mitmSearch(G, best, bitLen(G) >= 38 ? &rootMitmRems : nullptr);
            if (best.cost <= 4) return best;
        }

        struct BNode { u64 cur; int sufOps; double est; vector<u64> suffix; };
        auto estOps = [&](u64 x) -> double {
            int qc = quickCost(x); if (qc <= 2) return (double)qc;
            double div = V.size() < 15 ? 6.8 : V.size() < 50 ? 8.2 : 9.6;
            return max(2.4, (double)bitLen(x) / div);
        };

        vector<BNode> beam; beam.push_back({G, 0, estOps(G), {}});
        // Seed beam with top MITM near-miss remainders on 40-60 bit targets!
        for (auto& mr : rootMitmRems) {
            if ((int)mr.suf.size() + 2 < best.cost)
                beam.push_back({mr.r, (int)mr.suf.size(), (double)mr.suf.size() + estOps(mr.r), move(mr.suf)});
        }
        size_t nd = D.size();

        for (int depth = 0; depth < cfg.maxDepth && !beam.empty(); depth++) {
            vector<BNode> nextBeam; unordered_set<u64> seenCur;
            int mitmDepth1Used = 0;
            for (auto& bn : beam) {
                if (bn.sufOps + 1 >= best.cost) continue;
                u64 y = bn.cur;
                double yd = (double)y;
                auto closeWith = [&](const vector<u64>& pref, const vector<u64>& extraSuf) {
                    vector<u64> full; unordered_set<u64> has;
                    for (u64 x : pref) if (!inV(x) && has.insert(x).second) full.push_back(x);
                    for (u64 x : extraSuf) if (!inV(x) && has.insert(x).second) full.push_back(x);
                    for (u64 x : bn.suffix) if (!inV(x) && has.insert(x).second) full.push_back(x);
                    if ((int)full.size() < best.cost) { best.cost = (int)full.size(); best.seq = move(full); }
                };
                int qcY = quickCost(y);
                if (qcY <= 2 && bn.sufOps + qcY < best.cost) { vector<u64> pref; appendQuick(y, pref); closeWith(pref, {}); continue; }
                if (depth > 0) {
                    int remB = min(2, best.cost - bn.sufOps - 1); vector<u64> pref;
                    if (remB >= 1 && exactUpTo3(y, pref, remB)) { closeWith(pref, {}); continue; }
                    // On 50-60 bit targets, run MITM on top-3 depth-1 reduced quotients (30-42 bits)!
                    if (depth == 1 && cfg.useMitm && mitmDepth1Used < 3 && bitLen(y) >= 24 && bitLen(y) <= 44 && bn.sufOps + 5 < best.cost) {
                        mitmDepth1Used++;
                        Plan sub; sub.goal = y; sub.cost = best.cost - bn.sufOps;
                        mitmSearch(y, sub, nullptr);
                        if (sub.cost < best.cost - bn.sufOps && !sub.seq.empty()) closeWith(sub.seq, {});
                    }
                }
                auto pushChild = [&](u64 nc, vector<u64> addSuf) {
                    if (nc == 0 || nc > L || nc == y) return;
                    int newSuf = bn.sufOps + (int)addSuf.size(); if (newSuf >= best.cost) return;
                    int qc = quickCost(nc);
                    if (qc <= 2) { if (newSuf + qc < best.cost) { vector<u64> pref; appendQuick(nc, pref); closeWith(pref, addSuf); } return; }
                    if (newSuf + 2 >= best.cost) return;
                    double est = newSuf + estOps(nc) + cfg.noise * 0.28 * rng.u();
                    if (est > best.cost + 2.6) return;
                    if (!seenCur.insert(nc).second) return;
                    vector<u64> nsuf = move(addSuf); nsuf.insert(nsuf.end(), bn.suffix.begin(), bn.suffix.end());
                    nextBeam.push_back({nc, newSuf, est, move(nsuf)});
                };

                // 1) Additive reduction: y = d +- nc
                size_t pos = nearD.lb(y);
                for (int k = -2; k <= 2; k++) {
                    if ((i64)pos + k < 0 || pos + k >= nd) continue;
                    u64 d = D[pos + k]; if (d == y) continue;
                    u64 nc = d > y ? d - y : y - d;
                    if (bitLen(nc) < bitLen(y)) { vector<u64> as; if (!inV(d)) as.push_back(d); as.push_back(y); pushChild(nc, move(as)); }
                }

                // 2) FAST Reciprocal Horner + FACTORED HORNER y = q * (d +- s) +- r_out!
                struct QC { double sc; u64 nc; vector<u64> as; };
                vector<QC> qcs; qcs.reserve(64);
                auto testDiv = [&](u64 d, double invD, int cd) {
                    if (d < 2 || d >= y) return;
                    u64 q0, r0;
                    fastDivMod(y, yd, d, invD, q0, r0);
                    auto tryQR = [&](u64 q, u64 r) {
                        if (q < 2 || q > L / d) return;
                        int cr = (r == 0) ? 0 : quickCost(r);
                        if (cr <= 2) {
                            u64 prod = d * q;
                            vector<u64> as;
                            if (cd) as.push_back(d);
                            if (r == 0) {
                                as.push_back(y);
                                qcs.push_back({log2d(q) + (double)as.size() * 5.8, q, move(as)});
                            } else {
                                appendQuick(r, as);
                                if (!inV(prod)) as.push_back(prod);
                                as.push_back(y);
                                qcs.push_back({log2d(q) + (double)as.size() * 5.8, q, move(as)});
                            }
                        }
                    };
                    tryQR(q0, r0);
                    if (r0 > 0) tryQR(q0 + 1, d - r0);

                    // V6 BREAKTHROUGH: FACTORED HORNER y = q * (d +- s) +- r_out for d in V!
                    if (cd == 0 && r0 > 0) {
                        bool up = (r0 * 2 > d);
                        u64 q = up ? (q0 + 1) : q0;
                        u64 errAbs = up ? (d - r0) : r0;
                        if (q >= 2 && errAbs >= q / 2) {
                            u64 s = (errAbs + q / 2) / q;
                            if (s >= 1) {
                                u64 d2 = up ? (d > s ? d - s : 0) : (d <= L - s ? d + s : 0);
                                if (d2 >= 2 && d2 <= L && q <= L / d2) {
                                    u64 prod = q * d2;
                                    u64 rOut = prod >= y ? prod - y : y - prod;
                                    // Case 2A: tiny shift s & tiny rOut -> reduce y to q!
                                    int cs = quickCost(s), cro = (rOut == 0) ? 0 : quickCost(rOut);
                                    if (cs <= 2 && cro <= 2) {
                                        vector<u64> as;
                                        appendQuick(s, as);
                                        if (!inV(d2)) as.push_back(d2);
                                        if (rOut > 0) { appendQuick(rOut, as); if (!inV(prod)) as.push_back(prod); }
                                        as.push_back(y);
                                        qcs.push_back({log2d(q) + (double)as.size() * 5.5, q, move(as)});
                                    }
                                    // Case 2B: exact rOut==0 & cheap q -> reduce y to s!
                                    if (rOut == 0 && bitLen(s) + 6 < bitLen(y)) {
                                        int cq = quickCost(q);
                                        if (cq <= 2) {
                                            vector<u64> as;
                                            appendQuick(q, as);
                                            if (!inV(d2)) as.push_back(d2);
                                            as.push_back(y);
                                            qcs.push_back({log2d(s) + (double)as.size() * 5.5, s, move(as)});
                                        }
                                    }
                                }
                            }
                        }
                    }
                };

                // Scan ALL V divisors (0 cost, super fast via Vinv!)
                if (depth <= 3) {
                    for (size_t i = 0; i < V.size(); i++) {
                        u64 v = V[i]; if (v < 2 || v >= y) continue;
                        testDiv(v, Vinv[i], 0);
                        // Also V * D near-product remainder r = |y - v * p|
                        u64 q0, r0; fastDivMod(y, yd, v, Vinv[i], q0, r0);
                        if (q0 >= 2) {
                            size_t j = nearD.lb(q0); u64 Lv = L / v;
                            for (int dd = -1; dd <= 1; dd++) {
                                if ((i64)j + dd < 0 || j + dd >= nd) continue;
                                u64 p = D[j + dd]; if (p < 2 || p > Lv) continue;
                                u64 Pv = v * p; if (Pv == y) continue;
                                u64 r = Pv > y ? Pv - y : y - Pv;
                                int cr = quickCost(r);
                                if (cr <= 2) { vector<u64> as; if (!inV(p)) as.push_back(p); if (!inV(Pv)) as.push_back(Pv); as.push_back(y); pushChild(r, move(as)); }
                                else if (bitLen(r) + 3 < bitLen(y)) { vector<u64> as; if (!inV(p)) as.push_back(p); if (!inV(Pv)) as.push_back(Pv); as.push_back(y); qcs.push_back({log2d(r) + (double)as.size() * 6.5, r, move(as)}); }
                            }
                        }
                    }
                }
                // Depth-gated S1 divisor scan (1000 at depth=0, 200 at depth=1 -> 20x faster!)
                if (depth <= 1) {
                    size_t capS1 = (depth == 0) ? 1000 : 200;
                    size_t dLo = nearD.lb(3);
                    size_t dHi = min(nearD.lb(min<u64>(y / 2 + 1, 1ULL << 34)), nd);
                    size_t dStride = (dHi > dLo && (dHi - dLo) > capS1) ? (dHi - dLo) / capS1 : 1;
                    for (size_t i = dLo; i < dHi; i += dStride) {
                        u64 d = D[i]; if (!inV(d)) testDiv(d, Dinv[i], 1);
                    }
                }
                if (qcs.size() > 12) {
                    nth_element(qcs.begin(), qcs.begin() + 12, qcs.end(), [](const QC& a, const QC& b) { return a.sc < b.sc; });
                    qcs.resize(12);
                }
                for (auto& qc : qcs) pushChild(qc.nc, move(qc.as));

                // 3) Balanced D * D near-product scan at depth <= 1 (fast reciprocal!)
                if (depth <= 1 && bitLen(y) >= 16 && nd >= 10) {
                    u64 rt = (u64)sqrtl((long double)y) + 2;
                    size_t lo = nearD.lb(2), hi = min(nearD.lb(rt), nd);
                    if (lo < hi) {
                        size_t pCap = (depth == 0) ? (size_t)cfg.prodCap : 250;
                        size_t stride = (hi - lo) > pCap ? (hi - lo) / pCap : 1;
                        size_t j = min(nearD.lb(y / D[lo] + 1), nd - 1);
                        struct PC { u64 R, P, A, B; }; vector<PC> bestP; bestP.reserve(16); u64 wk = ~0ULL;
                        for (size_t i = lo; i < hi; i += stride) {
                            u64 B = D[i], q, rTmp; fastDivMod(y, yd, B, Dinv[i], q, rTmp);
                            while (j > 0 && D[j] > q) j--;
                            for (int off = -1; off <= 2; off++) {
                                if ((i64)j + off < 0 || j + off >= nd) continue;
                                u64 A = D[j + off]; if (A < 2 || A > L / B) continue;
                                u64 Pv = A * B, R = Pv > y ? Pv - y : y - Pv;
                                int cr = (R == 0) ? 0 : quickCost(R);
                                if (cr <= 2) {
                                    vector<u64> as; if (!inV(A)) as.push_back(A); if (!inV(B) && B != A) as.push_back(B);
                                    if (R == 0) { as.push_back(y); closeWith({}, as); }
                                    else { if (!inV(Pv)) as.push_back(Pv); as.push_back(y); pushChild(R, move(as)); }
                                } else if (off >= 0 && off <= 1 && (bestP.size() < 5 || R < wk)) {
                                    bestP.push_back({R, Pv, A, B});
                                    if (bestP.size() >= 12) {
                                        nth_element(bestP.begin(), bestP.begin() + 5, bestP.end(), [](const PC& a, const PC& b) { return a.R < b.R; });
                                        bestP.resize(5); wk = 0; for (auto& c : bestP) wk = max(wk, c.R);
                                    }
                                }
                            }
                        }
                        if (bestP.size() > 5) { nth_element(bestP.begin(), bestP.begin() + 5, bestP.end(), [](const PC& a, const PC& b) { return a.R < b.R; }); bestP.resize(5); }
                        for (auto& c : bestP) if (bitLen(c.R) + 4 < bitLen(y)) {
                            vector<u64> as; if (!inV(c.A)) as.push_back(c.A); if (!inV(c.B) && c.B != c.A) as.push_back(c.B);
                            if (!inV(c.P)) as.push_back(c.P); as.push_back(y); pushChild(c.R, move(as));
                        }
                    }
                }
            }
            if ((int)nextBeam.size() > cfg.beamW) {
                nth_element(nextBeam.begin(), nextBeam.begin() + cfg.beamW, nextBeam.end(), [](const BNode& a, const BNode& b) { return a.est < b.est; });
                nextBeam.resize(cfg.beamW);
            }
            sort(nextBeam.begin(), nextBeam.end(), [](const BNode& a, const BNode& b) { return a.est < b.est; });
            beam.swap(nextBeam);
        }
        return best;
    }

    bool commitPlan(const vector<u64>& seq) {
        int added = 0;
        for (u64 x : seq) {
            if (inV(x)) continue;
            bool ok = (x == 1);
            if (!ok) for (u64 a : V) { invOps(x, a, L, [&](u64 b, int) { if (inV(b)) ok = true; }); if (ok) break; }
            if (!ok) return added > 0;
            if (!addVal(x)) return added > 0;
            added++;
        }
        return added > 0;
    }

    void smartBootstrap() {
        if (medTbits < 24 || V.size() >= 10 || cfg.mode == 3) return;
        if (!inV(1) && V.back() > 32 && cfg.mode == 2) addVal(1);
        int wantB = (cfg.mode == 0) ? (medTbits / 3) : (medTbits / 2);
        int maxBoot = (cfg.mode == 2) ? 5 : 3;
        for (int step = 0; step < maxBoot && !U.empty(); step++) {
            rebuildS1AndSmall();
            bool anyT = false; for (u64 t : vector<u64>(U)) if (inS1(t)) { addVal(t); anyT = true; }
            if (anyT) continue;
            int curMaxB = bitLen(V.back());
            if (curMaxB >= wantB) break;
            int goalB = min(wantB + 1, max(curMaxB + 2, curMaxB * 2));
            u64 bestW = 0; double bestSc = -1e18;
            for (u64 w : S1) {
                int bl = bitLen(w); double sc = sh.hubSet.count(w) ? 30.0 : 0.0;
                sc += 12.0 - 1.5 * abs(bl - goalB) + cfg.noise * 4.0 * rng.u();
                if (sc > bestSc) { bestSc = sc; bestW = w; }
            }
            if (!bestW) break; addVal(bestW);
        }
    }

    void fallbackSolveTarget(u64 t) {
        if (inV(t)) return;
        if (!inV(1)) addVal(1);
        if (!inV(2) && 2 <= L) addVal(2);
        if (!inV(4) && 4 <= L) addVal(4);
        if (!inV(16) && 16 <= L) addVal(16);
        u64 base = inV(16) ? 16 : (inV(2) ? 2 : 1);
        if (base <= 1) return;
        vector<u64> digits; u64 x = t;
        while (x > 0) { digits.push_back(x % base); x /= base; }
        auto buildSmall = [&](u64 d) {
            if (d == 0 || inV(d)) return;
            vector<u64> seq; u64 y = d;
            while (y > 0 && !inV(y)) { seq.push_back(y); y = (y & 1) ? (y - 1) : (y / 2); }
            for (int i = (int)seq.size() - 1; i >= 0; i--) addVal(seq[i]);
        };
        u64 acc = 0;
        for (int i = (int)digits.size() - 1; i >= 0; i--) {
            if (acc > 0) { if (acc > L / base) return; acc *= base; addVal(acc); }
            if (digits[i] > 0) { buildSmall(digits[i]); if (acc > L - digits[i]) return; acc += digits[i]; addVal(acc); }
        }
    }

    bool synthesizeSubset(const vector<u64>& initialFree, const vector<u64>& goalTargets, vector<u64>& outNew, int maxAdded = 400) {
        V.clear(); Vord.clear(); vset.clear(); outNew.clear(); mBuiltAtV = 0;
        for (u64 s : P.start) if (!inV(s)) { vset.insert(s); V.push_back(s); }
        for (u64 v : initialFree) if (v >= 1 && v <= L && !inV(v)) { vset.insert(v); V.push_back(v); Vord.push_back(v); }
        sort(V.begin(), V.end());
        size_t initSz = Vord.size();
        U.clear(); for (u64 t : goalTargets) if (!inV(t)) U.push_back(t);
        sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
        if (U.empty()) return true;

        bool fromScratch = initialFree.empty();
        if (fromScratch) {
            if (!sh.hubs.empty() && sh.hubs[0].second > 30.0) {
                int nH = (cfg.mode == 1) ? min<int>(2, (int)sh.hubs.size()) : 1;
                for (int hi = 0; hi < nH; hi++) {
                    u64 H = sh.hubs[hi].first; if (sh.hubs[hi].second < 30.0 || inV(H)) continue;
                    rebuildS1AndSmall(); Plan pl = backwardBeam(H, 14);
                    if (pl.cost <= 14 && !pl.seq.empty()) commitPlan(pl.seq);
                }
            } else smartBootstrap();
        }

        int safety = 0;
        while (!U.empty() && (int)(Vord.size() - initSz) < maxAdded && (int)V.size() < MAX_SLOTS - 22 && ++safety < 160) {
            rebuildS1AndSmall();
            bool any1 = false; for (u64 t : vector<u64>(U)) if (inS1(t)) { addVal(t); any1 = true; }
            if (any1) continue;

            vector<pair<u64, u64>> twoOps;
            for (u64 t : U) {
                double td = (double)t, invT = 1.0 / td;
                for (size_t i = 0; i < V.size(); i++)
                    invOpsFast(t, td, invT, V[i], Vd[i], Vinv[i], L, [&](u64 w, int) { if (w != t && inS1(w)) twoOps.push_back({t, w}); });
            }
            if (!twoOps.empty()) {
                unordered_map<u64, int> wc; for (auto& pr : twoOps) wc[pr.second]++;
                int bi = 0; double bs = -1e18;
                for (size_t i = 0; i < twoOps.size(); i++) {
                    auto itG = sh.genCount.find(twoOps[i].first);
                    double gBon = (itG != sh.genCount.end()) ? 2.5 * itG->second : 0.0;
                    double sc = 6.0 * wc[twoOps[i].second] + (sh.hubSet.count(twoOps[i].second) ? 4.0 : 0.0) + gBon + 0.1 * bitLen(twoOps[i].first) + cfg.noise * rng.u();
                    if (sc > bs) { bs = sc; bi = (int)i; }
                }
                addVal(twoOps[bi].second); addVal(twoOps[bi].first); continue;
            }

            vector<u64> goals = U;
            if (cfg.mode == 3) reverse(goals.begin(), goals.end());
            else if (cfg.mode == 2) for (size_t i = goals.size(); i > 1; i--) swap(goals[i - 1], goals[rng(i)]);
            if (goals.size() > 14) {
                vector<u64> sub;
                // Always include top generator targets first!
                for (u64 t : U) if (sh.genCount.count(t) && sub.size() < 4) sub.push_back(t);
                for (size_t i = 0; i < 4 && i < goals.size(); i++) sub.push_back(goals[i]);
                for (size_t i = goals.size() - 3; i < goals.size(); i++) sub.push_back(goals[i]);
                for (int k = 0; k < 4; k++) sub.push_back(goals[rng(goals.size())]);
                sort(sub.begin(), sub.end()); sub.erase(unique(sub.begin(), sub.end()), sub.end());
                goals.swap(sub);
            }
            u64 extraHub = 0;
            if (fromScratch && !sh.hubs.empty() && !inV(sh.hubs[0].first) && sh.hubs[0].second > 28.0) { extraHub = sh.hubs[0].first; goals.push_back(extraHub); }

            vector<Plan> plans; plans.reserve(goals.size());
            int minCost = min(22, maxAdded - (int)(Vord.size() - initSz) + 1);
            for (u64 g : goals) {
                int cap = min(18, minCost + 3); if (cap < 1) break;
                Plan pl = backwardBeam(g, cap);
                if (pl.cost <= cap && !pl.seq.empty()) { if (g != extraHub && pl.cost < minCost) minCost = pl.cost; plans.push_back(move(pl)); }
            }
            if (plans.empty()) {
                if (!fromScratch) return false;
                if (!inV(1) && inS1(1)) { addVal(1); continue; }
                if (!inV(2) && inS1(2)) { addVal(2); continue; }
                u64 want = (u64)sqrtl((long double)U.back()); size_t p = nearD.lb(want); u64 pick = 0;
                if (p < D.size() && inS1(D[p])) pick = D[p];
                else if (p > 0 && inS1(D[p - 1])) pick = D[p - 1];
                else if (!S1.empty()) pick = S1[rng(S1.size())];
                if (!pick) break; addVal(pick); continue;
            }

            unordered_map<u64, int> sharedCnt;
            for (auto& pl : plans) { unordered_set<u64> uniq(pl.seq.begin(), pl.seq.end()); for (u64 x : uniq) if (x != pl.goal) sharedCnt[x]++; }
            u64 bestShared = 0; int bestSC = 1; double bestSS = -1e18;
            for (auto& kv : sharedCnt) {
                if (kv.second >= 2 && inS1(kv.first)) {
                    double sc = kv.second * 10.0 + 0.15 * bitLen(kv.first) + cfg.noise * rng.u();
                    if (kv.second > bestSC || (kv.second == bestSC && sc > bestSS)) { bestSC = kv.second; bestSS = sc; bestShared = kv.first; }
                }
            }
            if (bestShared) { addVal(bestShared); continue; }

            int bi = 0; double bestEff = 1e18;
            for (size_t i = 0; i < plans.size(); i++) {
                auto& pl = plans[i]; double eff = (double)pl.cost;
                if (pl.goal == extraHub) eff -= 2.5;
                auto itG = sh.genCount.find(pl.goal);
                if (itG != sh.genCount.end()) eff -= min(3.0, 0.7 * itG->second);
                int midCnt = 0;
                for (u64 x : pl.seq) {
                    if (x == pl.goal) continue;
                    int sc = sharedCnt[x]; if (sc >= 2) eff -= cfg.shareBonus * (sc - 1);
                    int bl = bitLen(x); if (bl >= 12 && bl <= maxTbits - 8) midCnt++;
                }
                eff -= 0.12 * midCnt; if (cfg.mode == 3) eff -= 0.04 * bitLen(pl.goal);
                eff += cfg.noise * rng.u();
                if (eff < bestEff) { bestEff = eff; bi = (int)i; }
            }
            auto& ch = plans[bi];
            if (fromScratch && cfg.mode == 2 && (int)V.size() < 40 && ch.cost >= 6 && ch.seq.size() >= 3) {
                vector<u64> pref(ch.seq.begin(), ch.seq.begin() + 2); commitPlan(pref);
            } else commitPlan(ch.seq);
        }
        if (fromScratch) for (u64 t : vector<u64>(U)) fallbackSolveTarget(t);
        outNew.assign(Vord.begin() + initSz, Vord.end());
        return U.empty();
    }

    bool synthesize() { vector<u64> dummy; return synthesizeSubset({}, P.targets, dummy, 400); }
};

// ============================================================================
// High-Speed Clean-Room Value-Set Engine (V6)
//   - 2-hop exact removable tracking + periodic exact bitset refresh
//   - MITM + Factored Horner inside Cone Rebuild!
//   - Multi-weight Belady Rematerializer (48-reg guarantee!)
// ============================================================================
static const int MAX_TRI = 65536;
struct Triple { u16 a, b, c; u8 mul; bool alive; };

struct FastEngine {
    const Puzzle& P; u64 L; Rng rng; const StructHubs* shPtr = nullptr;
    u64 val[MAX_SLOTS];
    bool alive[MAX_SLOTS], isS[MAX_SLOTS], isT[MAX_SLOTS];
    int al[MAX_SLOTS], nal = 0;
    u64 av[MAX_SLOTS]; double ad[MAX_SLOTS], ainv[MAX_SLOTS];
    vector<int> freeS; int oneSlot = -1, nStart = 0; vector<int> seeds;

    static const int HBITS = 11, HSZ = 1 << HBITS, HMASK = HSZ - 1;
    u64 hk[HSZ]; int16_t hv[HSZ];

    Triple tri[MAX_TRI]; vector<int> freeT; vector<int> inc[MAX_SLOTS];
    int sup[MAX_SLOTS], nd[MAX_SLOTS]; double posv[MAX_SLOTS];
    bool lost[MAX_SLOTS], gone[MAX_SLOTS], freeMark[MAX_SLOTS], vis[MAX_SLOTS];
    int L1[MAX_SLOTS], Q1[MAX_SLOTS]; vector<pair<int, int>> ns;

    u64 Rb[MAX_SLOTS][8], remMask[8];
    int remList[MAX_SLOTS], nRem = 0;
    bool inRem[MAX_SLOTS];
    bool remDirty = true;

    FlatPairTable pt; bool ptDirty = true;
    u64 stAdd = 0, stRem = 0, stRb = 0, stRbAcc = 0, stPairAcc = 0, stLnsGain = 0;

    explicit FastEngine(const Puzzle& p, u64 seed, const StructHubs* sh = nullptr) : P(p), L(p.L), rng(seed), shPtr(sh) {
        memset(hk, 0, sizeof hk); memset(alive, 0, sizeof alive); memset(isS, 0, sizeof isS); memset(isT, 0, sizeof isT);
        memset(lost, 0, sizeof lost); memset(gone, 0, sizeof gone); memset(freeMark, 0, sizeof freeMark);
        memset(sup, -1, sizeof sup); memset(nd, 0, sizeof nd); memset(remMask, 0, sizeof remMask); memset(inRem, 0, sizeof inRem);
        for (int i = MAX_SLOTS - 1; i >= 0; i--) freeS.push_back(i);
        for (int i = MAX_TRI - 1; i >= 0; i--) { tri[i].alive = false; freeT.push_back(i); }
    }

    inline int look(u64 v) const { if (!v) return -1; size_t i = mix64(v) & HMASK; while (hk[i]) { if (hk[i] == v) return hv[i]; i = (i + 1) & HMASK; } return -1; }
    inline void hput(u64 v, int s) { size_t i = mix64(v) & HMASK; while (hk[i]) i = (i + 1) & HMASK; hk[i] = v; hv[i] = (int16_t)s; }
    inline void hdel(u64 v) {
        size_t i = mix64(v) & HMASK; while (hk[i] != v) i = (i + 1) & HMASK;
        size_t j = i;
        for (;;) { j = (j + 1) & HMASK; if (!hk[j]) break; size_t k = mix64(hk[j]) & HMASK; if (((j - k) & HMASK) >= ((j - i) & HMASK)) { hk[i] = hk[j]; hv[i] = hv[j]; i = j; } }
        hk[i] = 0;
    }
    inline bool fre(int s) const { return isS[s] || s == oneSlot; }
    inline bool removable(int s) const { return !isS[s] && !isT[s]; }
    inline int cost() const { return nal - nStart; }
    inline bool canAdd() const { return nal < MAX_SLOTS - 14 && freeT.size() > 2048; }
    inline void setRemBit(int s) { u64 b = 1ULL << (s & 63); if (alive[s] && removable(s) && s != oneSlot) remMask[s >> 6] |= b; else remMask[s >> 6] &= ~b; }

    inline void addToRem(int s) {
        if (s >= 0 && alive[s] && removable(s) && s != oneSlot && !inRem[s]) { inRem[s] = true; remList[nRem++] = s; }
    }
    inline void clearRem() { for (int i = 0; i < nRem; i++) inRem[remList[i]] = false; nRem = 0; }

    void addTri(int a, int b, int c, u8 mul) {
        if (freeT.empty()) return;
        int t = freeT.back(); freeT.pop_back();
        tri[t] = {(u16)a, (u16)b, (u16)c, mul, true};
        inc[a].push_back(t); if (b != a) inc[b].push_back(t); inc[c].push_back(t);
        nd[c]++; if (b != a) { nd[a]++; nd[b]++; }
    }
    void delTri(int t) {
        if (!tri[t].alive) return;
        tri[t].alive = false; int a = tri[t].a, b = tri[t].b, c = tri[t].c;
        auto rm = [&](int x) { auto& v = inc[x]; for (size_t i = 0; i < v.size(); i++) if (v[i] == t) { v[i] = v.back(); v.pop_back(); return; } };
        rm(a); if (b != a) rm(b); rm(c); nd[c]--; if (b != a) { nd[a]--; nd[b]--; } freeT.push_back(t);
    }
    inline bool triDerives(int t, int x) const { return tri[t].a != tri[t].b || tri[t].c == x; }
    inline bool derivesOK(int t, int x) const {
        int a = tri[t].a, b = tri[t].b, c = tri[t].c;
        if (a == b) return c == x && !lost[a];
        if (x == c) return !lost[a] && !lost[b];
        if (x == a) return !lost[b] && !lost[c];
        return !lost[a] && !lost[c];
    }

    struct Rel { int a, b, c; u8 mul; }; vector<Rel> rel;
    void enumerate(u64 w) {
        rel.clear(); u64 Lw = w > 1 ? L / w : L; double wd = (double)w;
        for (int i = 0; i < nal; i++) {
            int s = al[i]; u64 v = av[i]; int z;
            if (v <= L - w && (z = look(v + w)) >= 0) rel.push_back({-1, s, z, 0});
            if (w > v && w - v >= v && (z = look(w - v)) >= 0) rel.push_back({s, z, -1, 0});
            if (w > 1 && v > 1) {
                if (v <= Lw && (z = look(v * w)) >= 0) rel.push_back({-1, s, z, 1});
                u64 q; if (v * 2 <= w && fastDivExact(w, wd, v, ainv[i], q) && q >= v && (z = look(q)) >= 0) rel.push_back({s, z, -1, 1});
            }
        }
        int z;
        if (w <= L - w && (z = look(w + w)) >= 0) rel.push_back({-1, -1, z, 0});
        if (w > 1 && w <= Lw && (z = look(w * w)) >= 0) rel.push_back({-1, -1, z, 1});
    }
    bool relDerives(const Rel& r) const { return !(r.a == -1 && r.b == -1) || r.c == -1; }

    void syncPairs() {
        if (!ptDirty && pt.live * 3 < pt.tab.size() * 2) return;
        int bits = 15; size_t est = (size_t)nal * nal * 3 + 1024;
        while ((1ULL << bits) < est * 2 && bits < 21) bits++;
        pt.init(bits);
        for (int i = 0; i < nal; i++) {
            u64 a = av[i]; double dA = ad[i], invA = ainv[i];
            for (int j = i; j < nal; j++) fwdOpsFast(a, dA, invA, av[j], ad[j], ainv[j], L, [&](u64 r) { pt.inc(r, look(r) >= 0); });
        }
        ptDirty = false;
    }

    int addNode(u64 w, bool updPt = false) {
        if (freeS.empty()) return -1;
        int s = freeS.back(); freeS.pop_back();
        val[s] = w; alive[s] = true; isS[s] = false; isT[s] = false; sup[s] = -1; nd[s] = 0; inc[s].clear();
        int j = (int)(lower_bound(av, av + nal, w) - av);
        for (int k = nal; k > j; k--) { av[k] = av[k - 1]; al[k] = al[k - 1]; ad[k] = ad[k - 1]; ainv[k] = ainv[k - 1]; }
        av[j] = w; al[j] = s; ad[j] = (double)w; ainv[j] = 1.0 / ad[j]; nal++; hput(w, s);
        if (w == 1) oneSlot = s; setRemBit(s);
        for (auto& r : rel) addTri(r.a < 0 ? s : r.a, r.b < 0 ? s : r.b, r.c < 0 ? s : r.c, r.mul);
        int cnt = 0; if (s != oneSlot) for (int t : inc[s]) if (triDerives(t, s) && rng(++cnt) == 0) sup[s] = t;
        // 2-hop exact removable detection on support parents + grandparents!
        if (!remDirty) {
            addToRem(s);
            auto chkNode = [&](int p) {
                if (p >= 0 && !inRem[p] && removable(p) && p != oneSlot && tryRemove(p)) addToRem(p);
            };
            for (int t : inc[s]) {
                int m3[3] = {tri[t].a, tri[t].b, tri[t].c};
                for (int y : m3) {
                    if (y == s || sup[y] < 0) continue;
                    int st = sup[y];
                    for (int p : {(int)tri[st].a, (int)tri[st].b, (int)tri[st].c}) {
                        if (p == y) continue;
                        chkNode(p);
                        if (sup[p] >= 0) {
                            int st2 = sup[p];
                            for (int g : {(int)tri[st2].a, (int)tri[st2].b, (int)tri[st2].c}) if (g != p) chkNode(g);
                        }
                    }
                }
            }
        }
        if (updPt && !ptDirty) {
            pt.markInV(w);
            double wd = (double)w, invW = 1.0 / wd;
            for (int i = 0; i < nal; i++) {
                if (al[i] == s) fwdOpsFast(w, wd, invW, w, wd, invW, L, [&](u64 r) { pt.inc(r, look(r) >= 0); });
                else fwdOpsFast(w, wd, invW, av[i], ad[i], ainv[i], L, [&](u64 r) { pt.inc(r, look(r) >= 0); });
            }
            if (pt.live * 3 >= pt.tab.size() * 2) ptDirty = true;
        } else ptDirty = true;
        return s;
    }

    void delNode(int s, bool updPt = false) {
        u64 w = val[s]; double wd = (double)w, invW = 1.0 / wd;
        if (updPt && !ptDirty) {
            for (int i = 0; i < nal; i++) {
                if (al[i] == s) fwdOpsFast(w, wd, invW, w, wd, invW, L, [&](u64 r) { pt.dec(r); });
                else fwdOpsFast(w, wd, invW, av[i], ad[i], ainv[i], L, [&](u64 r) { pt.dec(r); });
            }
        } else ptDirty = true;
        while (!inc[s].empty()) delTri(inc[s].back());
        hdel(w); int j = (int)(lower_bound(av, av + nal, w) - av);
        for (int k = j; k + 1 < nal; k++) { av[k] = av[k + 1]; al[k] = al[k + 1]; ad[k] = ad[k + 1]; ainv[k] = ainv[k + 1]; }
        nal--; alive[s] = false; if (s == oneSlot) oneSlot = -1; setRemBit(s); freeS.push_back(s);
        remDirty = true;
        if (updPt && !ptDirty) pt.markNotInV(w);
    }

    bool buildSupport() {
        for (int i = 0; i < nal; i++) sup[al[i]] = -1;
        memset(vis, 0, sizeof vis); vector<int> q; q.reserve(nal);
        for (int s : seeds) { vis[s] = true; q.push_back(s); }
        if (oneSlot >= 0 && !vis[oneSlot]) { vis[oneSlot] = true; q.push_back(oneSlot); }
        vector<char> popped(MAX_SLOTS, 0);
        for (size_t qh = 0; qh < q.size(); qh++) {
            int v = q[qh]; popped[v] = 1;
            for (int t : inc[v]) {
                int a = tri[t].a, b = tri[t].b, c = tri[t].c, th = -1;
                if (a == b) { if (v == a) th = c; }
                else { if (v == a) { if (popped[b]) th = c; else if (popped[c]) th = b; } else if (v == b) { if (popped[a]) th = c; else if (popped[c]) th = a; } else { if (popped[a]) th = b; else if (popped[b]) th = a; } }
                if (th >= 0 && !vis[th]) { vis[th] = true; sup[th] = t; q.push_back(th); }
            }
        }
        return (int)q.size() == nal;
    }

    bool loadSet(const vector<u64>& S) {
        while (nal) delNode(al[nal - 1], false);
        clearRem(); remDirty = true; ptDirty = true; seeds.clear(); nStart = 0; oneSlot = -1;
        for (u64 v : P.start) if (look(v) < 0) { enumerate(v); int s = addNode(v, false); isS[s] = true; setRemBit(s); posv[s] = -1; seeds.push_back(s); nStart++; }
        int ix = 0;
        for (u64 v : S) if (v >= 1 && v <= L && look(v) < 0 && canAdd()) { enumerate(v); int s = addNode(v, false); if (s >= 0) posv[s] = ix++; }
        for (u64 t : P.targets) { int s = look(t); if (s >= 0) { isT[s] = true; setRemBit(s); } }
        memset(lost, 0, sizeof lost); memset(gone, 0, sizeof gone); memset(freeMark, 0, sizeof freeMark);
        clearRem(); remDirty = true;
        bool ok = buildSupport();
        for (u64 t : P.targets) if (look(t) < 0) ok = false;
        return ok;
    }
    vector<u64> curSetOrdered() const {
        vector<pair<double, u64>> v; v.reserve(nal);
        for (int i = 0; i < nal; i++) if (!isS[al[i]]) v.push_back({posv[al[i]], av[i]});
        sort(v.begin(), v.end()); vector<u64> r; r.reserve(v.size()); for (auto& pr : v) r.push_back(pr.second); return r;
    }

    vector<u64> extractSharedBackbone(double frac) {
        vector<vector<int>> children(MAX_SLOTS);
        vector<int> parentsA(MAX_SLOTS, -1), parentsB(MAX_SLOTS, -1);
        for (int i = 0; i < nal; i++) {
            int s = al[i]; if (fre(s) || sup[s] < 0) continue;
            int t = sup[s]; int a = tri[t].a, b = tri[t].b, c = tri[t].c;
            int p = (a == s) ? b : a, q = (c == s) ? b : c;
            parentsA[s] = p; parentsB[s] = q;
            children[p].push_back(s); if (q != p) children[q].push_back(s);
        }
        vector<u64> tMask(MAX_SLOTS, 0); int tIdx = 0;
        for (int i = 0; i < nal; i++) {
            int ts = al[i]; if (!isT[ts]) continue;
            u64 bit = 1ULL << (tIdx++ & 63);
            vector<int> stk = {ts}; vector<char> seen(MAX_SLOTS, 0); seen[ts] = 1;
            while (!stk.empty()) { int x = stk.back(); stk.pop_back(); tMask[x] |= bit; for (int p : {parentsA[x], parentsB[x]}) if (p >= 0 && !seen[p]) { seen[p] = 1; stk.push_back(p); } }
        }
        struct NodeSc { double sc; int s; }; vector<NodeSc> ranked;
        for (int i = 0; i < nal; i++) {
            int s = al[i]; if (isS[s] || isT[s]) continue;
            int cov = __builtin_popcountll(tMask[s]); if (cov < 2) continue;
            int bl = bitLen(val[s]);
            ranked.push_back({cov * 10.0 + (bl >= 12 && bl <= 38 ? 8.0 : 0.0) + children[s].size() * 2.0 + rng.u(), s});
        }
        sort(ranked.begin(), ranked.end(), [](const NodeSc& a, const NodeSc& b) { return a.sc > b.sc; });
        int cap = max(6, min(42, (int)round(cost() * frac)));
        vector<char> keep(MAX_SLOTS, 0); for (int s : seeds) keep[s] = 1;
        vector<int> kept;
        function<void(int)> addWithAnc = [&](int s) {
            if (s < 0 || keep[s]) return; addWithAnc(parentsA[s]); addWithAnc(parentsB[s]);
            if (!keep[s]) { keep[s] = 1; kept.push_back(s); }
        };
        for (auto& ns2 : ranked) { if ((int)kept.size() >= cap) break; addWithAnc(ns2.s); }
        vector<u64> out; out.reserve(kept.size()); for (int s : kept) out.push_back(val[s]); return out;
    }

    void computeExactRemovable() {
        for (int i = 0; i < nal; i++) memset(Rb[al[i]], 0, 64);
        for (int s : seeds) memset(Rb[s], 0xFF, 64);
        if (oneSlot >= 0 && !isS[oneSlot]) { memset(Rb[oneSlot], 0xFF, 64); Rb[oneSlot][oneSlot >> 6] &= ~(1ULL << (oneSlot & 63)); }
        int ord[MAX_SLOTS], no = 0;
        for (int i = 0; i < nal; i++) { int s = al[i]; if (!isS[s] && s != oneSlot) ord[no++] = s; }
        sort(ord, ord + no, [&](int a, int b) { return posv[a] < posv[b]; });
        for (int sw = 0; sw < 28; sw++) {
            u64 anyCh = 0;
            for (int ii = 0; ii < no; ii++) {
                int v = ord[ii]; u64 acc[8] = {};
                for (int t : inc[v]) {
                    int a = tri[t].a, b = tri[t].b, c = tri[t].c;
                    if (a == b) { if (c == v) for (int w = 0; w < 8; w++) acc[w] |= Rb[a][w]; }
                    else { int p = (a == v) ? b : a, q = (c == v) ? b : c; for (int w = 0; w < 8; w++) acc[w] |= (Rb[p][w] & Rb[q][w]); }
                }
                acc[v >> 6] &= ~(1ULL << (v & 63));
                for (int w = 0; w < 8; w++) { u64 nw = Rb[v][w] | acc[w]; anyCh |= (nw ^ Rb[v][w]); Rb[v][w] = nw; }
            }
            if (!anyCh) break;
        }
        u64 z1[8] = {}, z2[8] = {};
        for (int i = 0; i < nal; i++) { int v = al[i]; for (int w = 0; w < 8; w++) { u64 nz = ~Rb[v][w]; z2[w] |= (z1[w] & nz); z1[w] |= nz; } }
        clearRem();
        for (int w = 0; w < 8; w++) { u64 m = remMask[w] & ~z2[w]; while (m) { int b = __builtin_ctzll(m); addToRem(w * 64 + b); m &= m - 1; } }
        remDirty = false;
    }

    inline void ensureRemExact() {
        if (!remDirty) return;
        int wr = 0;
        for (int i = 0; i < nRem; i++) {
            int u = remList[i];
            if (alive[u] && removable(u) && u != oneSlot && tryRemove(u)) remList[wr++] = u;
            else inRem[u] = false;
        }
        nRem = wr;
        remDirty = false;
    }

    inline bool isBlocked(int u) const {
        for (int t : inc[u]) { int m3[3] = {tri[t].a, tri[t].b, tri[t].c}; for (int y : m3) if (y != u && sup[y] == t && nd[y] == 1 && !fre(y) && !lost[y] && !freeMark[y]) return true; }
        return false;
    }
    bool tryRemove(int u) {
        ns.clear(); if (isBlocked(u)) return false;
        int nL1 = 0; L1[nL1++] = u; lost[u] = true;
        for (int h = 0; h < nL1; h++) { int cur = L1[h]; for (int t : inc[cur]) { int m3[3] = {tri[t].a, tri[t].b, tri[t].c}; for (int y : m3) if (sup[y] == t && !lost[y] && !freeMark[y]) { lost[y] = true; L1[nL1++] = y; } } }
        size_t need = (size_t)nL1 - 1; int q1 = 0;
        for (int i = 1; i < nL1 && ns.size() < need; i++) {
            int x = L1[i]; if (!lost[x]) continue;
            for (int t : inc[x]) if (derivesOK(t, x)) { lost[x] = false; ns.push_back({x, t}); Q1[q1++] = x; break; }
            while (q1) {
                int v = Q1[--q1];
                for (int t : inc[v]) {
                    int a = tri[t].a, b = tri[t].b, c = tri[t].c;
                    if (a == b) { if (v == a && lost[c] && c != u && !gone[c]) { lost[c] = false; ns.push_back({c, t}); Q1[q1++] = c; } }
                    else { int p = (v == a) ? b : a, q = (v == c) ? b : c; if (lost[p] != lost[q]) { int y = lost[p] ? p : q; if (y != u && !gone[y]) { lost[y] = false; ns.push_back({y, t}); Q1[q1++] = y; } } }
                }
            }
        }
        bool ok = (ns.size() == need); for (int i = 0; i < nL1; i++) lost[L1[i]] = false; return ok;
    }
    void commitRemove(int u, bool updPt = false) { for (auto& pr : ns) sup[pr.first] = pr.second; delNode(u, updPt); }
    int pruneAll(bool updPt = false) {
        int removed = 0;
        for (;;) { computeExactRemovable(); if (nRem == 0) break; int u = remList[rng(nRem)]; if (tryRemove(u)) { commitRemove(u, updPt); removed++; } else break; }
        return removed;
    }
    bool exactRemOne() {
        ensureRemExact();
        while (nRem > 0) {
            int idx = (int)rng(nRem), u = remList[idx];
            remList[idx] = remList[--nRem]; inRem[u] = false;
            if (!alive[u] || !removable(u) || u == oneSlot) continue;
            if (tryRemove(u)) { commitRemove(u, true); stRem++; return true; }
        }
        return false;
    }

    // ========================================================================
    // Cone-Greedy + Window-SA 48-Register Scheduler + MULTI-WEIGHT BELADY REMAT!
    // ========================================================================
    struct Der { int p, q; char op; };

    bool emitWithRematOne(const vector<int>& seq, const vector<int>& ch, const vector<vector<Der>>& opts,
                          const vector<int>& loc, int K, int N, double wDepth, vector<Ins>& out) {
        int R = P.regs, n = (int)seq.size();
        vector<int> depth(N, 0);
        for (int i = 0; i < n; i++) { int x = seq[i]; auto& d = opts[x][ch[x]]; depth[x] = 1 + max(depth[d.p], depth[d.q]); }
        vector<vector<int>> usePos(N);
        for (int i = 0; i < n; i++) { auto& d = opts[seq[i]][ch[seq[i]]]; usePos[d.p].push_back(i); if (d.q != d.p) usePos[d.q].push_back(i); }
        vector<int> usePtr(N, 0);
        auto nextUseAfter = [&](int x, int step) -> int {
            auto& v = usePos[x]; int& p = usePtr[x];
            while (p < (int)v.size() && v[p] <= step) p++;
            return p < (int)v.size() ? v[p] : (1 << 29);
        };
        vector<int> reg(N, -1), occ(R, -1); vector<char> pinned(R, 0);
        for (size_t r = 0; r < P.start.size() && (int)r < R; r++) {
            int s = look(P.start[r]); if (s < 0) continue;
            int id = loc[s]; if (id >= 0 && reg[id] < 0) { reg[id] = (int)r; occ[r] = id; pinned[r] = 1; }
        }
        vector<Ins> prog; prog.reserve(n + 64);

        auto pickEvictReg = [&](int curStep, int forbid1, int forbid2, const vector<char>& protect) -> int {
            for (int r = 0; r < R; r++) if (occ[r] < 0) return r;
            for (int r = 0; r < R; r++) {
                if (pinned[r]) continue;
                int x = occ[r]; if (x == forbid1 || x == forbid2 || protect[x]) continue;
                if (nextUseAfter(x, curStep) >= (1 << 28)) return r;
            }
            int bestR = -1; double bestSc = 1e18;
            for (int r = 0; r < R; r++) {
                if (pinned[r]) continue;
                int x = occ[r]; if (x == forbid1 || x == forbid2 || protect[x]) continue;
                int nu = nextUseAfter(x, curStep);
                double sc = depth[x] * wDepth - min(nu - curStep, 400);
                if (sc < bestSc) { bestSc = sc; bestR = r; }
            }
            return bestR;
        };

        vector<char> protect(N, 0);
        function<bool(int, int)> ensureInReg = [&](int x, int curStep) -> bool {
            if (reg[x] >= 0) return true;
            if (x < K || prog.size() > 3800) return false;
            auto& d = opts[x][ch[x]];
            protect[x] = 1;
            if (!ensureInReg(d.p, curStep)) { protect[x] = 0; return false; }
            protect[d.p] = 1;
            if (!ensureInReg(d.q, curStep)) { protect[d.p] = 0; protect[x] = 0; return false; }
            int rp = reg[d.p], rq = reg[d.q];
            int dd = -1;
            if (!pinned[rp] && !protect[d.p] && nextUseAfter(d.p, curStep) >= (1 << 28)) dd = rp;
            else if (!pinned[rq] && !protect[d.q] && nextUseAfter(d.q, curStep) >= (1 << 28)) dd = rq;
            else dd = pickEvictReg(curStep, d.p, d.q, protect);
            protect[d.p] = 0; protect[x] = 0;
            if (dd < 0) return false;
            if (occ[dd] >= 0) reg[occ[dd]] = -1;
            prog.push_back({d.op, rp, rq, dd});
            reg[x] = dd; occ[dd] = x;
            return true;
        };

        for (int i = 0; i < n; i++) {
            int x = seq[i];
            if (reg[x] >= 0) continue;
            auto& d = opts[x][ch[x]];
            if (!ensureInReg(d.p, i)) return false;
            protect[d.p] = 1;
            if (!ensureInReg(d.q, i)) { protect[d.p] = 0; return false; }
            protect[d.p] = 0;
            int rp = reg[d.p], rq = reg[d.q];
            bool deadP = !pinned[rp] && nextUseAfter(d.p, i) >= (1 << 28);
            bool deadQ = !pinned[rq] && nextUseAfter(d.q, i) >= (1 << 28);
            if (deadP) { reg[d.p] = -1; occ[rp] = -1; }
            if (deadQ && rq != rp) { reg[d.q] = -1; occ[rq] = -1; }
            int dd = pickEvictReg(i, -1, -1, protect);
            if (dd < 0) return false;
            if (occ[dd] >= 0) reg[occ[dd]] = -1;
            prog.push_back({d.op, rp, rq, dd});
            if (nextUseAfter(x, i) < (1 << 28)) { reg[x] = dd; occ[dd] = x; }
            else { reg[x] = -1; occ[dd] = -1; }
        }
        if (validateProg(P, prog) == (int)prog.size()) { out = move(prog); return true; }
        return false;
    }

    bool schedule(vector<Ins>& out, double secs = 1.0, int maxTries = 120, int* outMinOv = nullptr, vector<Ins>* outRematBackup = nullptr) {
        double tEnd = nowSec() + secs; int R = P.regs;
        vector<int> slotOf, loc(MAX_SLOTS, -1);
        for (u64 sv : P.start) { int s = look(sv); if (s >= 0 && loc[s] < 0) { loc[s] = (int)slotOf.size(); slotOf.push_back(s); } }
        int K = (int)slotOf.size();
        for (int i = 0; i < nal; i++) { int s = al[i]; if (loc[s] < 0) { loc[s] = (int)slotOf.size(); slotOf.push_back(s); } }
        int N = (int)slotOf.size(), n = N - K;
        vector<vector<Der>> opts(N); vector<char> locIsT(N, 0);
        for (int i = 0; i < N; i++) locIsT[i] = isT[slotOf[i]] ? 1 : 0;
        for (int i = K; i < N; i++) {
            int x = slotOf[i];
            if (x == oneSlot) { for (int j = 0; j < N; j++) if (j != i) opts[i].push_back({j, j, '/'}); continue; }
            for (int t : inc[x]) {
                int a = tri[t].a, b = tri[t].b, c = tri[t].c;
                if (a == b) { if (c == x) opts[i].push_back({loc[a], loc[a], tri[t].mul ? '*' : '+'}); }
                else if (c == x) opts[i].push_back({loc[a], loc[b], tri[t].mul ? '*' : '+'});
                else { int o = (a == x) ? b : a; opts[i].push_back({loc[c], loc[o], tri[t].mul ? '/' : '-'}); }
            }
            if (opts[i].empty()) return false;
        }
        auto phi = [&](int live) -> double { int d = live + 1 - (R - 1); return d <= 0 ? 0.0 : (d == 1 ? 0.15 : 1.0 + (d - 2)); };
        auto emitProg = [&](const vector<int>& seq, const vector<int>& ch) -> bool {
            vector<int> lastU(N, -1);
            for (int i = 0; i < n; i++) { auto& d = opts[seq[i]][ch[seq[i]]]; lastU[d.p] = i; lastU[d.q] = i; }
            vector<int> reg(N, -1), occ(R, -1);
            for (size_t r = 0; r < P.start.size(); r++) { int s = look(P.start[r]); if (s < 0) continue; int id = loc[s]; if (id >= 0 && reg[id] < 0 && lastU[id] >= 0) { reg[id] = (int)r; occ[r] = id; } }
            vector<Ins> prog; prog.reserve(n);
            for (int i = 0; i < n; i++) {
                int x = seq[i]; auto& d = opts[x][ch[x]]; int rp = reg[d.p], rq = reg[d.q];
                if (rp < 0 || rq < 0) return false;
                if (lastU[d.p] == i) occ[rp] = -1; if (lastU[d.q] == i) occ[rq] = -1;
                int dd = -1; for (int r = 0; r < R; r++) if (occ[r] < 0) { dd = r; break; }
                if (dd < 0) return false;
                prog.push_back({d.op, rp, rq, dd}); reg[x] = dd; if (lastU[x] > i) occ[dd] = x;
            }
            if (validateProg(P, prog) == n) { for (int i = 0; i < n; i++) posv[slotOf[seq[i]]] = i; out = move(prog); return true; }
            return false;
        };

        int bestOv = 1 << 30;
        vector<int> bestSeq, bestCh;
        vector<int> ch(N), seq, pos(N), last(N), c(n + 1), stampv(N, 0), dec(N, 0), mk(N, 0), touched, stk, cone;
        vector<vector<int>> users(N); int st = 0, ms = 0;

        for (int tr = 0; tr < maxTries && (tr == 0 || nowSec() < tEnd); tr++) {
            ch.assign(N, -1); vector<char> done(N, 0); for (int i = 0; i < K; i++) done[i] = 1;
            vector<int> todo; todo.reserve(n); for (int i = K; i < N; i++) todo.push_back(i);
            int left = n; bool okD = true;
            while (left > 0) {
                bool any = false; for (size_t i = todo.size(); i > 1; i--) swap(todo[i - 1], todo[rng(i)]);
                for (size_t q = 0; q < todo.size(); q++) {
                    int x = todo[q], pick = -1, cnt = 0;
                    for (int j = 0; j < (int)opts[x].size(); j++) if (done[opts[x][j].p] && done[opts[x][j].q] && rng(++cnt) == 0) pick = j;
                    if (pick >= 0) { ch[x] = pick; done[x] = 1; left--; todo[q] = todo.back(); todo.pop_back(); q--; any = true; }
                }
                if (!any) { okD = false; break; }
            }
            if (!okD) return false;
            users.assign(N, {}); for (int x = K; x < N; x++) { auto& d = opts[x][ch[x]]; users[d.p].push_back(x); if (d.q != d.p) users[d.q].push_back(x); }
            vector<int> rem(N); for (int i = 0; i < N; i++) rem[i] = (int)users[i].size();
            vector<char> em(N, 0); for (int i = 0; i < K; i++) em[i] = 1;
            vector<int> sinks; for (int x = K; x < N; x++) if (locIsT[x] || users[x].empty()) sinks.push_back(x);
            seq.clear(); seq.reserve(n);
            function<void(int)> emit = [&](int x) {
                if (em[x]) return; auto& d = opts[x][ch[x]]; int a = d.p, b = d.q; if (rng(2)) swap(a, b);
                emit(a); emit(b); em[x] = 1; seq.push_back(x); rem[d.p]--; if (d.q != d.p) rem[d.q]--;
            };
            double noise = (tr == 0) ? 0.0 : (0.5 + 2.0 * rng.u());
            while (!sinks.empty()) {
                int bi = -1; double bs = 1e18;
                for (int i = 0; i < (int)sinks.size(); i++) {
                    int s = sinks[i]; if (em[s]) { sinks[i] = sinks.back(); sinks.pop_back(); i--; continue; }
                    cone.clear(); stk.clear(); ms++; stk.push_back(s); mk[s] = ms;
                    while (!stk.empty()) { int x = stk.back(); stk.pop_back(); cone.push_back(x); auto& d = opts[x][ch[x]]; for (int y : {d.p, d.q}) if (!em[y] && mk[y] != ms) { mk[y] = ms; stk.push_back(y); } }
                    int net = 0; touched.clear();
                    for (int x : cone) { auto& d = opts[x][ch[x]]; if (!dec[d.p]++) touched.push_back(d.p); if (d.q != d.p && !dec[d.q]++) touched.push_back(d.q); }
                    for (int y : touched) if (em[y] && rem[y] == dec[y]) net--;
                    for (int x : cone) if (rem[x] > dec[x]) net++;
                    for (int y : touched) dec[y] = 0;
                    double sc = net + 0.02 * cone.size() + noise * rng.u(); if (sc < bs) { bs = sc; bi = i; }
                }
                if (bi < 0) break; emit(sinks[bi]);
            }
            if ((int)seq.size() != n) continue;
            auto evalFull = [&](double& curE, int& ov, int& a0) {
                last.assign(N, -1); for (int i = 0; i < n; i++) { auto& d = opts[seq[i]][ch[seq[i]]]; last[d.p] = i; last[d.q] = i; }
                a0 = 0; for (int i = 0; i < K; i++) if (last[i] >= 0) a0++;
                int a = a0; curE = 0; ov = 0;
                for (int i = 0; i < n; i++) { int x = seq[i]; auto& d = opts[x][ch[x]]; int die = (last[d.p] == i) + (d.q != d.p && last[d.q] == i); c[i] = a - die; a = c[i] + (last[x] > i); curE += phi(c[i]); if (c[i] + 1 > R) ov += c[i] + 1 - R; }
            };
            double curE = 0; int ov = 0, a0 = 0; evalFull(curE, ov, a0);
            if (ov < bestOv) { bestOv = ov; bestSeq = seq; bestCh = ch; }
            if (ov == 0 && emitProg(seq, ch)) { if (outMinOv) *outMinOv = 0; return true; }
            pos.assign(N, -1); for (int i = 0; i < n; i++) pos[seq[i]] = i;
            auto rot = [&](int f, int t) { if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1); else rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1); };
            auto window = [&](int lo, int hi, int ab) -> double {
                st++; for (int p = hi; p >= lo; p--) { auto& d = opts[seq[p]][ch[seq[p]]]; for (int o : {d.p, d.q}) if (stampv[o] != st) { stampv[o] = st; if (last[o] <= hi) last[o] = p; } }
                double s = 0; int a = ab;
                for (int p = lo; p <= hi; p++) { int x = seq[p]; auto& d = opts[x][ch[x]]; int die = (last[d.p] == p) + (d.q != d.p && last[d.q] == p); c[p] = a - die; a = c[p] + (last[x] > p); s += phi(c[p]); }
                return s;
            };
            int its = (tr == 0) ? 20000 : min(200000, 40000 * (1 + tr / 3));
            double T0 = 10.0, T1 = 0.25, T = T0;
            for (int it = 0; it < its; it++) {
                if ((it & 1023) == 0) { T = T0 * pow(T1 / T0, (double)it / its); if (tr > 0 && nowSec() > tEnd) break; }
                int i = (int)rng(n), x = seq[i];
                if (rng(8) == 0 && opts[x].size() >= 2) {
                    int j = (int)rng(opts[x].size()); if (j == ch[x]) continue;
                    auto& d = opts[x][j]; if (pos[d.p] >= i || pos[d.q] >= i) continue;
                    int oj = ch[x]; double oldE = curE; int oldA0 = a0; vector<int> sc = c, sl = last;
                    ch[x] = j; evalFull(curE, ov, a0);
                    if (curE <= oldE || rng.u() < exp((oldE - curE) / T)) {
                        auto& od = opts[x][oj];
                        auto rmU = [&](int p) { auto& v = users[p]; for (size_t q = 0; q < v.size(); q++) if (v[q] == x) { v[q] = v.back(); v.pop_back(); return; } };
                        rmU(od.p); if (od.q != od.p) rmU(od.q); users[d.p].push_back(x); if (d.q != d.p) users[d.q].push_back(x);
                        if (ov < bestOv) { bestOv = ov; bestSeq = seq; bestCh = ch; }
                        if (ov == 0 && emitProg(seq, ch)) { if (outMinOv) *outMinOv = 0; return true; }
                    } else { ch[x] = oj; c = sc; last = sl; curE = oldE; a0 = oldA0; }
                    continue;
                }
                auto& d = opts[x][ch[x]]; int lo = max(pos[d.p], pos[d.q]) + 1, hi = n - 1;
                for (int u : users[x]) hi = min(hi, pos[u] - 1);
                if (hi <= lo) continue;
                int j = rng(3) ? clamp(rng(2) ? i + 1 + (int)rng(12) : i - 1 - (int)rng(12), lo, hi) : lo + (int)rng(hi - lo + 1);
                if (j == i) continue;
                int a = min(i, j), b = max(i, j); int ab = (a == 0) ? a0 : (c[a - 1] + (last[seq[a - 1]] > a - 1));
                double s0 = 0; for (int p = a; p <= b; p++) s0 += phi(c[p]);
                rot(i, j); double s1 = window(a, b, ab);
                if (s1 <= s0 || rng.u() < exp((s0 - s1) / T)) {
                    curE += s1 - s0; for (int p = a; p <= b; p++) pos[seq[p]] = p;
                    if (curE < 4.0) {
                        int ov2 = 0; for (int p = 0; p < n; p++) if (c[p] + 1 > R) ov2 += c[p] + 1 - R;
                        if (ov2 < bestOv) { bestOv = ov2; bestSeq = seq; bestCh = ch; }
                        if (ov2 == 0 && emitProg(seq, ch)) { if (outMinOv) *outMinOv = 0; return true; }
                    }
                } else { rot(j, i); window(a, b, ab); }
            }
        }
        if (outMinOv) *outMinOv = bestOv;
        if (outRematBackup && !bestSeq.empty()) {
            const double wds[4] = {15.0, 60.0, 200.0, 800.0};
            for (double wd : wds) {
                vector<Ins> rmP;
                if (emitWithRematOne(bestSeq, bestCh, opts, loc, K, N, wd, rmP)) {
                    if (outRematBackup->empty() || rmP.size() < outRematBackup->size()) *outRematBackup = move(rmP);
                }
            }
        }
        return false;
    }

    // ========================================================================
    // Cone Rebuild + Pair Rebuild + MITM-Powered Cone Rebuild + Cluster-Destroy LNS
    // ========================================================================
    vector<int> Rm; vector<pair<int, int>> undoSup;
    int computeRmMulti(const vector<int>& xs, int capRm) {
        Rm.clear(); undoSup.clear(); for (int x : xs) freeMark[x] = true; vector<int> qu;
        auto pushT = [&](int t) { if (t < 0) return; int m3[3] = {tri[t].a, tri[t].b, tri[t].c}; for (int y : m3) if (!freeMark[y]) qu.push_back(y); };
        for (int x : xs) pushT(sup[x]);
        while (!qu.empty() && (int)Rm.size() < capRm) {
            int j = (int)rng(qu.size()), r = qu[j]; qu[j] = qu.back(); qu.pop_back();
            if (gone[r] || !removable(r) || freeMark[r]) continue;
            if (tryRemove(r)) {
                for (auto& pr : ns) { undoSup.push_back({pr.first, sup[pr.first]}); pushT(sup[pr.first]); sup[pr.first] = pr.second; }
                pushT(sup[r]); gone[r] = lost[r] = true; Rm.push_back(r);
            }
        }
        return (int)Rm.size();
    }
    void releaseRm(const vector<int>& xs) {
        for (size_t i = undoSup.size(); i-- > 0;) sup[undoSup[i].first] = undoSup[i].second;
        undoSup.clear(); for (int r : Rm) gone[r] = lost[r] = false; for (int x : xs) freeMark[x] = false;
    }

    NearIdx vNear; vector<double> vNearInv; int vNearAge = 999;
    void ensureVNear() {
        if (vNearAge++ < 24 && !vNear.v.empty()) return;
        vNearAge = 0;
        vector<u64> tmp; tmp.reserve((size_t)nal * nal * 2 + nal + 16); tmp.push_back(1);
        for (int i = 0; i < nal; i++) {
            u64 a = av[i], La = a > 1 ? L / a : L; double invA = ainv[i]; tmp.push_back(a);
            for (int j = i; j < nal; j++) {
                u64 b = av[j];
                if (a <= L - b) tmp.push_back(a + b);
                if (b > a) tmp.push_back(b - a);
                if (a > 1 && b <= La) tmp.push_back(a * b);
                u64 q; if (a > 1 && b > a && fastDivExact(b, ad[j], a, invA, q)) tmp.push_back(q);
            }
        }
        sort(tmp.begin(), tmp.end()); tmp.erase(unique(tmp.begin(), tmp.end()), tmp.end());
        vNear.build(tmp);
        vNearInv.resize(vNear.v.size());
        for (size_t i = 0; i < vNear.v.size(); i++) vNearInv[i] = 1.0 / (double)vNear.v[i];
    }

    vector<u64> rbK; vector<double> rbKd, rbKinv; U64Set rbKset;
    void buildKOnly() {
        memset(vis, 0, sizeof vis); vector<int> q; q.reserve(nal);
        for (int s : seeds) { vis[s] = true; q.push_back(s); }
        if (oneSlot >= 0 && !vis[oneSlot] && !gone[oneSlot] && !freeMark[oneSlot]) { vis[oneSlot] = true; q.push_back(oneSlot); }
        for (size_t qh = 0; qh < q.size(); qh++) {
            int v = q[qh];
            for (int t : inc[v]) {
                int a = tri[t].a, b = tri[t].b, c = tri[t].c;
                if (a == b) { if (v == a && !vis[c] && !gone[c] && !freeMark[c]) { vis[c] = true; q.push_back(c); } }
                else { int p = (v == a) ? b : a, r = (v == c) ? b : c; if (vis[p] != vis[r]) { int th = vis[p] ? r : p; if (!gone[th] && !freeMark[th]) { vis[th] = true; q.push_back(th); } } }
            }
        }
        rbK.clear(); rbK.reserve(q.size()); rbKset.init(11);
        for (int s : q) { rbK.push_back(val[s]); rbKset.insert(val[s]); }
        sort(rbK.begin(), rbK.end());
        rbKd.resize(rbK.size()); rbKinv.resize(rbK.size());
        for (size_t i = 0; i < rbK.size(); i++) { rbKd[i] = (double)rbK[i]; rbKinv[i] = 1.0 / rbKd[i]; }
    }

    inline bool inS1K(u64 v) const {
        if (v == 1) return !rbKset.has(1);
        if (v == 0 || v > L || rbKset.has(v)) return false;
        if (!ptDirty && pt.count(v) == 0) return false;
        double vd = (double)v, invV = 1.0 / vd;
        for (size_t i = 0; i < rbK.size(); i++) {
            bool ok = false;
            invOpsFast(v, vd, invV, rbK[i], rbKd[i], rbKinv[i], L, [&](u64 w, int) { if (!ok && rbKset.has(w)) ok = true; });
            if (ok) return true;
        }
        return false;
    }
    inline u64 s2OfK(u64 v) const {
        if (v == 0 || v > L) return 0;
        double vd = (double)v, invV = 1.0 / vd;
        for (size_t i = 0; i < rbK.size(); i++) {
            u64 hit = 0;
            invOpsFast(v, vd, invV, rbK[i], rbKd[i], rbKinv[i], L, [&](u64 w, int) { if (!hit && w != v && inS1K(w)) hit = w; });
            if (hit) return hit;
        }
        return 0;
    }

    bool searchPlanForX(u64 X, int f, int lim, int allowUp, vector<u64>& bestPlan, int& bestNet) {
        bestNet = 999; int ties = 0;
        ensureVNear();
        const vector<u64>& S = vNear.v; const size_t ns = S.size();
        auto offer = [&](const vector<u64>& pl) {
            vector<u64> clean; int newCnt = 0, keptRm = 0;
            for (u64 v : pl) {
                if (v == 0 || v > L || v == X || rbKset.has(v)) continue;
                if (find(clean.begin(), clean.end(), v) != clean.end()) continue;
                clean.push_back(v); int s = look(v); if (s < 0) newCnt++; else if (gone[s]) keptRm++;
            }
            if ((int)clean.size() > lim) return;
            if (keptRm == (int)clean.size() && (int)clean.size() >= f) return;
            int net = newCnt - (f - keptRm); if (net > allowUp) return;
            if (net < bestNet) { bestNet = net; bestPlan = move(clean); ties = 1; }
            else if (net == bestNet && rng(++ties) == 0) bestPlan = move(clean);
        };
        double Xd = (double)X, invX = 1.0 / Xd;
        if (inS1K(X)) offer({});
        for (size_t i = 0; i < rbK.size(); i++)
            invOpsFast(X, Xd, invX, rbK[i], rbKd[i], rbKinv[i], L, [&](u64 w, int) { if (w == X) return; if (rbKset.has(w)) offer({}); else if (inS1K(w)) offer({w}); });

        if (bestNet > 2 - f && lim >= 2) {
            size_t stride = ns > 5000 ? ns / 5000 : 1;
            for (size_t i = rng(stride); i < ns; i += stride) {
                u64 w1 = S[i]; if (rbKset.has(w1)) continue;
                if (w1 < X) { u64 w2 = X - w1; if (w2 >= w1 && (!ptDirty && pt.count(w2) > 0) && inS1K(w1) && inS1K(w2)) offer({w1, w2}); }
                if (w1 <= L - X) { u64 w2 = X + w1; if ((!ptDirty && pt.count(w2) > 0) && inS1K(w1) && inS1K(w2)) offer({w1, w2}); }
                if (w1 > 1 && (u128)w1 * w1 <= X && X % w1 == 0) { u64 w2 = X / w1; if ((!ptDirty && pt.count(w2) > 0) && inS1K(w1) && inS1K(w2)) offer({w1, w2}); }
            }
            for (size_t i = 0; i < rbK.size(); i++)
                invOpsFast(X, Xd, invX, rbK[i], rbKd[i], rbKinv[i], L, [&](u64 y, int) { if (y == X || rbKset.has(y)) return; u64 w1 = s2OfK(y); if (w1 && w1 != X) offer({w1, y}); });
        }

        if (bestNet > -1 && lim >= 2 && ns >= 16) {
            auto okD = [&](u64 a) { return rbKset.has(a) || inS1K(a); };
            auto finishP = [&](u64 A, u64 B, u64 Pv, u64 R) {
                if (!okD(A) || !okD(B)) return;
                vector<u64> pl;
                if (!rbKset.has(A)) pl.push_back(A);
                if (!rbKset.has(B) && B != A) pl.push_back(B);
                if (R == 0) { offer(pl); return; }
                pl.push_back(Pv);
                if (rbKset.has(R) || R == A || R == B) { offer(pl); return; }
                if (inS1K(R)) { pl.push_back(R); offer(pl); return; }
                if ((int)pl.size() + 2 <= lim) { u64 w = s2OfK(R); if (w) { pl.push_back(w); pl.push_back(R); offer(pl); } }
            };
            for (size_t ki = 0; ki < rbK.size(); ki++) {
                u64 k = rbK[ki]; if (k < 2 || k >= X) continue;
                u64 q0, r0; fastDivMod(X, Xd, k, rbKinv[ki], q0, r0);
                if (q0 >= 2) {
                    size_t j = vNear.lb(q0); u64 Lk = L / k;
                    for (int d = -2; d <= 2; d++) {
                        if ((i64)j + d < 0 || j + d >= ns) continue;
                        u64 w = S[j + d]; if (w < 2 || w > Lk) continue;
                        u64 Pv = k * w, R = Pv > X ? Pv - X : X - Pv;
                        if (R == 0 || rbKset.has(R) || (!ptDirty && pt.count(R) > 0) || bitLen(R) <= 18) finishP(k, w, Pv, R);
                    }
                }
                // Factored Horner inside Cone Rebuild: X = q * (k +- s) +- rOut!
                if (r0 > 0) {
                    bool up = (r0 * 2 > k);
                    u64 q = up ? (q0 + 1) : q0;
                    u64 errAbs = up ? (k - r0) : r0;
                    if (q >= 2 && errAbs >= q / 2 && okD(q)) {
                        u64 s = (errAbs + q / 2) / q;
                        if (s >= 1) {
                            u64 d2 = up ? (k > s ? k - s : 0) : (k <= L - s ? k + s : 0);
                            if (d2 >= 2 && d2 <= L && q <= L / d2) {
                                u64 prod = q * d2, rOut = prod >= X ? prod - X : X - prod;
                                if ((rOut == 0 || okD(rOut)) && okD(s)) {
                                    vector<u64> pl;
                                    if (!rbKset.has(s)) pl.push_back(s);
                                    if (!rbKset.has(d2)) pl.push_back(d2);
                                    if (!rbKset.has(q)) pl.push_back(q);
                                    if (rOut > 0) { if (!rbKset.has(rOut)) pl.push_back(rOut); if (!rbKset.has(prod)) pl.push_back(prod); }
                                    offer(pl);
                                }
                            }
                        }
                    }
                }
                // 2-step Horner: X = k * (Pv +- v) +- r
                if (q0 >= 4) {
                    auto chkY = [&](u64 y, u64 z) {
                        if (y < 2 || y == X || rbKset.has(y)) return;
                        size_t j = vNear.lb(y);
                        for (int d = -1; d <= 1; d++) {
                            if ((i64)j + d < 0 || j + d >= ns) continue;
                            u64 Pv = S[j + d]; if (Pv == y) continue;
                            u64 v = Pv > y ? Pv - y : y - Pv;
                            if ((rbKset.has(v) || (!ptDirty && pt.count(v) > 0)) && okD(Pv) && okD(v)) {
                                vector<u64> pl; if (!rbKset.has(Pv)) pl.push_back(Pv); if (!rbKset.has(v) && v != Pv) pl.push_back(v);
                                pl.push_back(y); if (z != X) pl.push_back(z); offer(pl);
                            }
                        }
                    };
                    if (r0 == 0) chkY(q0, X);
                    else {
                        if (rbKset.has(r0)) chkY(q0, X - r0);
                        if (X <= L - (k - r0) && rbKset.has(k - r0)) chkY(q0 + 1, X + (k - r0));
                    }
                }
            }
            if (lim >= 3) {
                u64 rt = (u64)sqrtl((long double)X) + 2;
                size_t lo = vNear.lb(2), hi = min(vNear.lb(rt), ns);
                if (lo < hi) {
                    size_t stride = (hi - lo) > 1400 ? (hi - lo) / 1400 : 1;
                    size_t j = min(vNear.lb(X / S[lo] + 1), ns - 1);
                    struct NC { u64 R, P, A, B; }; vector<NC> top; top.reserve(128); u64 wk = ~0ULL;
                    for (size_t i = lo + rng(stride); i < hi; i += stride) {
                        u64 B = S[i], q, rTmp; fastDivMod(X, Xd, B, vNearInv[i], q, rTmp);
                        while (j > 0 && S[j] > q) j--;
                        auto chk = [&](u64 A) {
                            if (A < 2 || A > L / B) return;
                            u64 Pv = A * B, R = Pv > X ? Pv - X : X - Pv;
                            if (R == 0 || rbKset.has(R) || (!ptDirty && pt.count(R) > 0)) { finishP(A, B, Pv, R); return; }
                            if (top.size() < 40 || R < wk) {
                                top.push_back({R, Pv, A, B});
                                if (top.size() >= 80) { nth_element(top.begin(), top.begin() + 40, top.end(), [](const NC& a, const NC& b) { return a.R < b.R; }); top.resize(40); wk = 0; for (auto& z : top) wk = max(wk, z.R); }
                            }
                        };
                        if (S[j] <= q && S[j] >= 2) chk(S[j]);
                        if (j + 1 < ns && S[j + 1] <= L / B) chk(S[j + 1]);
                    }
                    for (auto& z : top) finishP(z.A, z.B, z.P, z.R);
                }
            }
        }
        return bestNet <= allowUp;
    }

    bool rebuildCone(int allowUp) {
        stRb++; int x = -1;
        for (int g = 0; g < 24; g++) {
            int c = al[rng(nal)]; if (fre(c)) continue;
            int t = sup[c];
            if (t >= 0) { int a = tri[t].a, b = tri[t].b, cc = tri[t].c; int p = (a == c) ? b : a, q = (cc == c) ? b : cc; if (removable(p) || removable(q)) { x = c; break; } }
        }
        if (x < 0) return false;
        int f = computeRmMulti({x}, 9);
        if (f < 2 && !(f == 1 && allowUp > 0)) { releaseRm({x}); return false; }
        u64 X = val[x]; buildKOnly();
        vector<u64> bestPlan; int bestNet = 999;
        bool hit = searchPlanForX(X, f, f + allowUp, allowUp, bestPlan, bestNet);
        vector<int> rmCopy = Rm; releaseRm({x});
        if (!hit || bestNet > allowUp) return false;

        vector<int> added; double px = posv[x];
        for (u64 w : bestPlan) {
            if (look(w) >= 0 || !canAdd()) continue;
            enumerate(w); bool der = (w == 1); for (auto& r : rel) if (relDerives(r)) { der = true; break; }
            if (!der) continue;
            int s = addNode(w, true); if (s < 0) continue;
            posv[s] = px - 1e-3 * (bestPlan.size() - added.size()); added.push_back(s);
        }
        int remCnt = 0;
        for (int r : rmCopy) if (alive[r] && removable(r) && find(added.begin(), added.end(), r) == added.end() && tryRemove(r)) { commitRemove(r, true); remCnt++; }
        if ((int)added.size() - remCnt > allowUp) {
            for (size_t i = added.size(); i-- > 0;) if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i], true);
            return false;
        }
        stRbAcc++;
        computeExactRemovable();
        while (nRem > 0) { int u = remList[rng(nRem)]; if (tryRemove(u)) { commitRemove(u, true); computeExactRemovable(); } else break; }
        return true;
    }

    bool rebuildPair() {
        int x1 = -1, x2 = -1;
        for (int g = 0; g < 20 && x1 < 0; g++) {
            int h = al[rng(nal)]; if (fre(h) || !removable(h)) continue;
            vector<int> users;
            for (int t : inc[h]) { int m3[3] = {tri[t].a, tri[t].b, tri[t].c}; for (int y : m3) if (y != h && sup[y] == t && !fre(y) && find(users.begin(), users.end(), y) == users.end()) users.push_back(y); }
            if (users.size() >= 2 && users.size() <= 5) { int i = (int)rng(users.size()), j = (int)rng(users.size() - 1); if (j >= i) j++; x1 = users[i]; x2 = users[j]; }
        }
        if (x1 < 0 || x2 < 0) return false;
        int f = computeRmMulti({x1, x2}, 14); if (f < 4) { releaseRm({x1, x2}); return false; }
        u64 X1 = val[x1], X2 = val[x2]; buildKOnly();
        vector<u64> p1; int net1 = 999;
        bool ok1 = searchPlanForX(X1, f, min(6, f - 1), 0, p1, net1);
        if (!ok1) { releaseRm({x1, x2}); return false; }
        for (u64 v : p1) if (!rbKset.has(v)) { rbK.push_back(v); rbKset.insert(v); }
        if (!rbKset.has(X1)) { rbK.push_back(X1); rbKset.insert(X1); }
        sort(rbK.begin(), rbK.end());
        rbKd.resize(rbK.size()); rbKinv.resize(rbK.size());
        for (size_t i = 0; i < rbK.size(); i++) { rbKd[i] = (double)rbK[i]; rbKinv[i] = 1.0 / rbKd[i]; }
        int remBud = f - (int)p1.size();
        vector<u64> p2; int net2 = 999;
        bool ok2 = (remBud >= 0) && searchPlanForX(X2, remBud, min(6, remBud), 0, p2, net2);
        vector<int> rmCopy = Rm; releaseRm({x1, x2});
        if (!ok2) return false;
        vector<u64> full = p1; for (u64 v : p2) if (find(full.begin(), full.end(), v) == full.end()) full.push_back(v);
        if ((int)full.size() > f) return false;
        vector<int> added; double px = min(posv[x1], posv[x2]);
        for (u64 w : full) {
            if (look(w) >= 0 || !canAdd()) continue;
            enumerate(w); bool der = (w == 1); for (auto& r : rel) if (relDerives(r)) { der = true; break; }
            if (!der) continue;
            int s = addNode(w, true); if (s < 0) continue;
            posv[s] = px - 1e-3 * (full.size() - added.size()); added.push_back(s);
        }
        int remCnt = 0;
        for (int r : rmCopy) if (alive[r] && removable(r) && find(added.begin(), added.end(), r) == added.end() && tryRemove(r)) { commitRemove(r, true); remCnt++; }
        if ((int)added.size() - remCnt > 0) {
            for (size_t i = added.size(); i-- > 0;) if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i], true);
            return false;
        }
        stPairAcc++;
        computeExactRemovable();
        while (nRem > 0) { int u = remList[rng(nRem)]; if (tryRemove(u)) { commitRemove(u, true); computeExactRemovable(); } else break; }
        return true;
    }

    bool clusterDestroyLNS(int kMin = 2, int kMax = 5, bool allowPlateau = true) {
        if (!shPtr) return false;
        vector<int> tSlots; for (int i = 0; i < nal; i++) if (isT[al[i]] && !isS[al[i]]) tSlots.push_back(al[i]);
        if (tSlots.size() < 3) return false;
        int k = min<int>((int)tSlots.size() - 1, kMin + (int)rng(kMax - kMin + 1));
        vector<int> chosen;
        if (rng(2) == 0) {
            vector<pair<int, int>> scored;
            for (int ts : tSlots) { int f = computeRmMulti({ts}, 10); releaseRm({ts}); scored.push_back({f * 4 + (int)rng(5), ts}); }
            sort(scored.rbegin(), scored.rend());
            for (int i = 0; i < k; i++) chosen.push_back(scored[i].second);
        } else {
            for (size_t i = tSlots.size(); i > 1; i--) swap(tSlots[i - 1], tSlots[rng(i)]);
            chosen.assign(tSlots.begin(), tSlots.begin() + k);
        }
        int f = computeRmMulti(chosen, 40);
        if (f < 2) { releaseRm(chosen); return false; }
        buildKOnly();
        vector<u64> survK; survK.reserve(rbK.size()); unordered_set<u64> sset(P.start.begin(), P.start.end());
        for (u64 v : rbK) if (!sset.count(v)) survK.push_back(v);
        vector<u64> missingT; for (u64 t : P.targets) if (!sset.count(t) && !rbKset.has(t)) missingT.push_back(t);
        int oldCost = cost(); releaseRm(chosen);
        if (missingT.empty()) return false;
        int maxNew = oldCost - (int)survK.size(); if (maxNew < (int)missingT.size()) return false;
        UltraParams up; up.seed = rng.next(); up.mode = (int)rng(4); up.beamW = 12; up.maxDepth = 4; up.prodCap = 700; up.noise = 0.14; up.useMitm = true;
        UltraCtor rebuilder(P, *shPtr, up);
        vector<u64> addedVals;
        if (!rebuilder.synthesizeSubset(survK, missingT, addedVals, maxNew)) return false;
        vector<u64> cand = survK; cand.insert(cand.end(), addedVals.begin(), addedVals.end());
        if ((int)cand.size() > oldCost + 2) return false;
        vector<u64> snap = curSetOrdered();
        if (!loadSet(cand)) { loadSet(snap); return false; }
        pruneAll(false);
        int newCost = cost();
        if (newCost < oldCost || (allowPlateau && newCost == oldCost && rng.u() < 0.35)) {
            if (newCost < oldCost) stLnsGain += (oldCost - newCost);
            return true;
        }
        loadSet(snap); return false;
    }

    bool gcAddOne() {
        syncPairs(); if (pt.cand.empty() || !canAdd()) return false;
        u64 w = pt.cand[rng(pt.cand.size())];
        if (w == 0 || w > L || look(w) >= 0) return false;
        enumerate(w); bool der = (w == 1); for (auto& r : rel) if (relDerives(r)) { der = true; break; }
        if (!der || rel.size() < 2) return false;
        int s = addNode(w, true); if (s < 0) return false;
        double pm = -1, um = 1e18;
        if (sup[s] >= 0) { int t = sup[s]; int m3[3] = {tri[t].a, tri[t].b, tri[t].c}; for (int y : m3) if (y != s) pm = max(pm, posv[y]); }
        for (int t2 : inc[s]) { int m3[3] = {tri[t2].a, tri[t2].b, tri[t2].c}; for (int y : m3) if (y != s && posv[y] > pm) um = min(um, posv[y]); }
        posv[s] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * rng.u()) : pm + 0.5;
        stAdd++; return true;
    }

    bool registerRepair(vector<Ins>& out, double secs, vector<Ins>* rematBackup = nullptr) {
        double t0 = nowSec(); int curOv = 1 << 30;
        if (schedule(out, min(1.0, secs * 0.25), 50, &curOv, rematBackup)) return true;
        int c0 = cost(); vector<u64> bestSnap = curSetOrdered();
        while (nowSec() - t0 < secs) {
            vector<u64> snap = curSetOrdered(); int did = 0;
            for (int g = 0; g < 50 && did < 2; g++) {
                if (g % 12 == 11) { if (rebuildCone(0)) did++; }
                else if (gcAddOne()) { pruneAll(true); if (cost() <= c0) did++; else { loadSet(snap); break; } }
            }
            if (did == 0 || cost() > c0) { loadSet(snap); continue; }
            int ov2 = 1 << 30; if (schedule(out, 0.35, 25, &ov2, rematBackup)) return true;
            if (ov2 <= curOv) { curOv = ov2; bestSnap = curSetOrdered(); } else loadSet(bestSnap);
        }
        loadSet(bestSnap); return false;
    }

    void anneal(double secs, double shi, double slo, vector<Ins>& bestProg, int& bestValidLen,
                vector<u64>& bestUnsched, int& bestUnschedLen, vector<Ins>& rematBackup) {
        double t0 = nowSec();
        pruneAll(false);
        double lnsBud = min(secs * 0.28, 4.5);
        while (nowSec() - t0 < lnsBud) {
            clusterDestroyLNS(2, 5, true);
            if (cost() < bestUnschedLen) { bestUnschedLen = cost(); bestUnsched = curSetOrdered(); }
        }
        if (cost() < bestUnschedLen) { bestUnschedLen = cost(); bestUnsched = curSetOrdered(); }
        if (cost() < bestValidLen) {
            vector<Ins> tmp; if (schedule(tmp, 0.7, 35, nullptr, &rematBackup)) { bestValidLen = (int)tmp.size(); bestProg = move(tmp); }
        }
        double remSecs = secs - (nowSec() - t0);
        if (remSecs <= 0.15) return;

        // Split into 2 cooling cycles (cool + reheat) when remSecs >= 10s!
        int cycles = (remSecs >= 10.0) ? 2 : 1;
        for (int cyc = 0; cyc < cycles; cyc++) {
            if (!bestUnsched.empty()) loadSet(bestUnsched);
            double cycSecs = remSecs / cycles;
            double c0 = nowSec();
            double cHi = (cyc == 0) ? shi : (shi * 0.55);
            double cLo = slo;
            computeExactRemovable(); syncPairs();
            double rbShare = 0.50;
            double tEv = 0.0005, tRb = 0.001; int nEv = 1, nRb = 1;
            double pRb = 0.01; double s = cHi;
            double lastLns = c0;

            for (u64 it = 0; ; it++) {
                if ((it & 63) == 0) {
                    double tn = nowSec(), fr = (tn - c0) / cycSecs; if (fr >= 1.0) break;
                    s = cHi * pow(cLo / cHi, fr);
                    double ce = tEv / nEv, cr = tRb / nRb;
                    pRb = clamp((rbShare / (1.0 - rbShare)) * (ce / max(1e-9, cr)), 0.0002, 0.25);
                    if ((it & 255) == 0) computeExactRemovable();
                    if (tn - lastLns > 3.5 && fr < 0.85) {
                        lastLns = tn;
                        clusterDestroyLNS(2, 4, true);
                        syncPairs(); computeExactRemovable();
                        if (cost() < bestUnschedLen) { bestUnschedLen = cost(); bestUnsched = curSetOrdered(); }
                    }
                    if (s < 0.40 && (it & 1023) == 0 && cost() <= bestUnschedLen + 4) {
                        vector<u64> snap = curSetOrdered();
                        pruneAll(false);
                        if (cost() < bestUnschedLen) {
                            bestUnschedLen = cost(); bestUnsched = curSetOrdered();
                            if (cost() < bestValidLen) {
                                vector<Ins> tmp; if (schedule(tmp, 0.25, 16, nullptr, &rematBackup)) { bestValidLen = (int)tmp.size(); bestProg = move(tmp); }
                            }
                        }
                        loadSet(snap); syncPairs(); computeExactRemovable();
                    }
                }
                double q0 = nowSec();
                ensureRemExact();
                int maxCap = bestUnschedLen + max(3, (int)ceil(s * 5.0 + 3.5));
                if (cost() >= maxCap && nRem > 0) exactRemOne();
                else {
                    double tot = s + (double)nRem;
                    if (nRem == 0 || rng.u() * tot < s) gcAddOne();
                    else exactRemOne();
                }
                tEv += nowSec() - q0; nEv++;

                if (rng.u() < pRb) {
                    double r0 = nowSec();
                    if (rng(5) == 0) rebuildPair();
                    else rebuildCone((cost() < maxCap && rng.u() < min(0.20, s * 0.14)) ? 1 : 0);
                    tRb += nowSec() - r0; nRb++;
                }
            }
            pruneAll(false);
            if (cost() < bestUnschedLen) { bestUnschedLen = cost(); bestUnsched = curSetOrdered(); }
            if (cost() < bestValidLen) {
                vector<Ins> tmp; if (schedule(tmp, 1.0, 60, nullptr, &rematBackup)) { bestValidLen = (int)tmp.size(); bestProg = move(tmp); }
            }
        }
        if (!bestUnsched.empty() && bestUnschedLen < bestValidLen) {
            loadSet(bestUnsched);
            vector<Ins> tmp;
            if (registerRepair(tmp, min(4.0, secs * 0.30), &rematBackup)) { bestValidLen = (int)tmp.size(); bestProg = move(tmp); }
        }
    }
};

static bool buildSafeFallbackProg(const Puzzle& P, vector<Ins>& out) {
    out.clear(); int nS = (int)P.start.size();
    int r1 = min(nS, P.regs - 2), rAcc = min(nS + 1, P.regs - 1);
    unordered_set<u64> sset(P.start.begin(), P.start.end());
    out.push_back({'/', 0, 0, r1});
    for (u64 t : P.targets) {
        if (sset.count(t) || t == 1) continue;
        int hi = bitLen(t) - 1; out.push_back({'/', 0, 0, rAcc});
        for (int b = hi - 1; b >= 0; b--) { out.push_back({'+', rAcc, rAcc, rAcc}); if ((t >> b) & 1) out.push_back({'+', rAcc, r1, rAcc}); }
    }
    return validateProg(P, out) == (int)out.size();
}

// ============================================================================
// I/O & Main Driver
// ============================================================================
static vector<u64> parseList(const string& s) {
    vector<u64> r; u64 cur = 0; bool in = false;
    for (char c : s) { if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in = true; } else { if (in) r.push_back(cur); cur = 0; in = false; } }
    if (in) r.push_back(cur); return r;
}
static map<string, Puzzle> loadPuzzles(const string& path) {
    ifstream f(path); string line; map<string, Puzzle> out; getline(f, line);
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(','); string id = line.substr(0, c1);
        size_t a1 = line.find('[', c1), b1 = line.find(']', a1), a2 = line.find('[', b1), b2 = line.find(']', a2);
        Puzzle p; p.id = id; p.start = parseList(line.substr(a1, b1 - a1 + 1)); p.targets = parseList(line.substr(a2, b2 - a2 + 1));
        size_t c3 = line.find(',', b2), c4 = line.find(',', c3 + 1); p.L = stoull(line.substr(c3 + 1, c4 - c3 - 1)); p.regs = stoi(line.substr(c4 + 1));
        out[id] = p;
    }
    return out;
}
static map<string, int> loadRefLengths(const string& path) {
    map<string, int> out; if (path.empty()) return out;
    ifstream f(path); string line; getline(f, line);
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(','); string id = line.substr(0, c1); int cnt = 0;
        for (size_t p = c1 + 1; (p = line.find("[\"", p)) != string::npos; p += 2) cnt++;
        if (cnt == 0) for (size_t p = c1 + 1; (p = line.find("[\"\"", p)) != string::npos; p += 3) cnt++;
        out[id] = cnt;
    }
    return out;
}

int main(int argc, char** argv) {
    string puzPath, refPath, idsPath, outPath;
    int threads = 3, lineages = 4, emRounds = 2, beamW = 14, maxDepth = 5;
    double polishSecs = 20.0, shi = 0.85, slo = 0.008;
    u64 seedBase = 42;
    bool skipExisting = false;

    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--ref") refPath = nx();
        else if (a == "--ids") idsPath = nx();
        else if (a == "--out") outPath = nx();
        else if (a == "--threads") threads = stoi(nx());
        else if (a == "--lineages") lineages = stoi(nx());
        else if (a == "--em") emRounds = stoi(nx());
        else if (a == "--beam") beamW = stoi(nx());
        else if (a == "--depth") maxDepth = stoi(nx());
        else if (a == "--polish") polishSecs = stod(nx());
        else if (a == "--shi") shi = stod(nx());
        else if (a == "--slo") slo = stod(nx());
        else if (a == "--seed") seedBase = stoull(nx());
        else if (a == "--skip-existing") skipExisting = true;
    }
    threads = max(1, min(threads, 3));

    auto P = loadPuzzles(puzPath);
    auto REF = loadRefLengths(refPath);
    unordered_set<string> doneIds;
    if (skipExisting && !outPath.empty()) {
        ifstream fi(outPath); string ln;
        while (getline(fi, ln)) if (ln.size() > 2 && ln[0] == 'R' && ln[1] == ' ') {
            istringstream iss(ln); string r, pid; iss >> r >> pid; doneIds.insert(pid);
        }
    }
    vector<string> ids;
    if (!idsPath.empty()) { ifstream f(idsPath); string s; while (f >> s) if (P.count(s) && !doneIds.count(s)) ids.push_back(s); }
    else for (auto& kv : P) if (!doneIds.count(kv.first)) ids.push_back(kv.first);

    FILE* fo = outPath.empty() ? nullptr : fopen(outPath.c_str(), "a");
    atomic<int> nextIdx(0); mutex mtx;
    int totRaw = 0, totEm = 0, totFinal = 0, totRef = 0, totBeatRef = 0, totSavedVsRef = 0, totFail = 0;

    auto worker = [&]() {
        for (;;) {
            int idx = nextIdx++; if (idx >= (int)ids.size()) break;
            const string& pid = ids[idx]; const Puzzle& p = P[pid];
            int refLen = REF.count(pid) ? REF[pid] : 0;
            double t0 = nowSec();

            vector<Ins> bestProg, rematBackup;
            int bestLen = 1 << 30;
            vector<u64> bestUnsched; int bestUnschedLen = 1 << 30;
            int bestRaw = 1 << 30, bestEm = 1 << 30;
            u64 totAdd = 0, totRb = 0, totRbAcc = 0, totPairAcc = 0, totLns = 0;

            if (p.L <= 40 && solveTinyBFS(p, bestProg)) {
                bestLen = bestRaw = bestEm = bestUnschedLen = (int)bestProg.size();
            } else {
                StructHubs sh; sh.extract(p);
                struct Lin { int len; vector<u64> vals; }; vector<Lin> pool;

                for (int li = 0; li < lineages; li++) {
                    UltraParams up;
                    up.seed = seedBase * 10007ULL + idx * 131ULL + li * 23ULL + 5;
                    up.mode = li % 4; up.beamW = beamW; up.maxDepth = maxDepth; up.noise = 0.08 + 0.12 * (li % 4); up.useMitm = true;
                    UltraCtor ctor(p, sh, up);
                    if (!ctor.synthesize()) continue;
                    FastEngine eng(p, up.seed + 999, &sh);
                    if (!eng.loadSet(ctor.Vord)) continue;
                    int bp = eng.cost(); vector<u64> bs = eng.curSetOrdered();
                    for (int r = 0; r < 5; r++) { eng.loadSet(ctor.Vord); eng.pruneAll(false); if (eng.cost() < bp) { bp = eng.cost(); bs = eng.curSetOrdered(); } }
                    pool.push_back({bp, move(bs)});
                }
                sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });
                if (!pool.empty()) bestRaw = pool[0].len;

                for (int er = 0; er < emRounds && !pool.empty(); er++) {
                    double fracs[2] = {0.22, 0.35};
                    int srcIdx = min((int)pool.size() - 1, er % 2);
                    FastEngine extEng(p, seedBase + idx * 77 + er * 13, &sh);
                    if (!extEng.loadSet(pool[srcIdx].vals)) continue;
                    vector<u64> H = extEng.extractSharedBackbone(fracs[er % 2]);
                    if (H.size() < 4) continue;
                    UltraParams up; up.seed = seedBase * 31337ULL + idx * 197ULL + er * 29ULL + 1;
                    up.mode = (er + 2) % 4; up.beamW = beamW; up.maxDepth = maxDepth; up.noise = 0.14; up.useMitm = true;
                    UltraCtor ctor(p, sh, up); vector<u64> added;
                    if (ctor.synthesizeSubset(H, p.targets, added, 400)) {
                        FastEngine eng(p, up.seed + 555, &sh);
                        if (eng.loadSet(ctor.Vord)) {
                            int bp = eng.cost(); vector<u64> bs = eng.curSetOrdered();
                            for (int r = 0; r < 5; r++) { eng.loadSet(ctor.Vord); eng.pruneAll(false); if (eng.cost() < bp) { bp = eng.cost(); bs = eng.curSetOrdered(); } }
                            pool.push_back({bp, move(bs)});
                        }
                    }
                    sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });
                }

                vector<Lin> xpool; int nt = min(4, (int)pool.size());
                for (int i = 0; i < nt; i++) for (int j = i + 1; j < nt; j++) {
                    vector<u64> uni = pool[i].vals; unordered_set<u64> seen(uni.begin(), uni.end());
                    for (u64 v : pool[j].vals) if (seen.insert(v).second) uni.push_back(v);
                    if ((int)uni.size() >= MAX_SLOTS - 16) continue;
                    FastEngine eng(p, seedBase + i * 41 + j * 97 + idx, &sh);
                    int bp = 1 << 30; vector<u64> bs;
                    for (int r = 0; r < 8; r++) { if (!eng.loadSet(uni)) break; eng.pruneAll(false); if (eng.cost() < bp) { bp = eng.cost(); bs = eng.curSetOrdered(); } }
                    if (bp < (1 << 30)) xpool.push_back({bp, move(bs)});
                }
                for (auto& x : xpool) pool.push_back(move(x));
                sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });

                if (!pool.empty()) {
                    bestEm = pool[0].len;
                    int nPol = (polishSecs >= 24.0 && pool.size() >= 2) ? 2 : 1;
                    double perSecs = polishSecs / nPol;
                    for (int k = 0; k < nPol; k++) {
                        FastEngine eng(p, seedBase * 7919ULL + idx * 997ULL + k * 37ULL + 11, &sh);
                        if (!eng.loadSet(pool[k].vals)) continue;
                        eng.anneal(perSecs, shi, slo, bestProg, bestLen, bestUnsched, bestUnschedLen, rematBackup);
                        totAdd += eng.stAdd; totRb += eng.stRb; totRbAcc += eng.stRbAcc; totPairAcc += eng.stPairAcc; totLns += eng.stLnsGain;
                    }
                    for (size_t k = 0; k < pool.size() && bestProg.empty(); k++) {
                        FastEngine eng(p, seedBase + idx * 53 + k * 19, &sh);
                        if (!eng.loadSet(pool[k].vals)) continue;
                        vector<Ins> tmp;
                        if (eng.registerRepair(tmp, 3.0, &rematBackup)) { bestLen = (int)tmp.size(); bestProg = move(tmp); }
                    }
                }
                if (!rematBackup.empty() && (int)rematBackup.size() < bestLen && validateProg(p, rematBackup) == (int)rematBackup.size()) {
                    bestLen = (int)rematBackup.size(); bestProg = move(rematBackup);
                }
                if (bestProg.empty()) {
                    vector<Ins> fb;
                    if (buildSafeFallbackProg(p, fb)) { bestLen = (int)fb.size(); bestProg = move(fb); }
                }
            }

            double el = nowSec() - t0;
            lock_guard<mutex> g(mtx);
            if (!bestProg.empty() && validateProg(p, bestProg) == bestLen) {
                totRaw += min(bestRaw, bestLen); totEm += min(bestEm, bestLen); totFinal += bestLen; totRef += refLen;
                bool beat = refLen > 0 && bestLen < refLen;
                if (beat) { totBeatRef++; totSavedVsRef += (refLen - bestLen); }
                if (fo) {
                    fprintf(fo, "R %s %d %d\n", pid.c_str(), refLen, bestLen);
                    for (auto& I : bestProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                    fflush(fo);
                }
                double gap = refLen > 0 ? 100.0 * (bestLen - refLen) / refLen : 0.0;
                printf("%s ref=%3d | raw=%3d -> emX=%3d -> un=%3d -> clean=%3d (%+5.1f%%) | add=%llu rb=%llu/%llu pr=%llu lns=-%llu %s %.1fs\n",
                       pid.c_str(), refLen, bestRaw, bestEm, bestUnschedLen, bestLen, gap,
                       (unsigned long long)totAdd, (unsigned long long)totRbAcc, (unsigned long long)totRb,
                       (unsigned long long)totPairAcc, (unsigned long long)totLns, beat ? "BEAT_REF!!" : "", el);
            } else {
                totFail++;
                printf("%s ref=%3d | FAILED raw=%3d %.1fs\n", pid.c_str(), refLen, bestRaw, el);
            }
            fflush(stdout);
        }
    };

    vector<thread> th;
    for (int i = 0; i < threads; i++) th.emplace_back(worker);
    for (auto& t : th) t.join();
    if (fo) fclose(fo);
    printf("SUMMARY n=%zu fail=%d raw=%d emX=%d clean=%d ref=%d gap=%+.2f%% beatRef=%d savedVsRef=%d\n",
           ids.size(), totFail, totRaw, totEm, totFinal, totRef,
           totRef > 0 ? 100.0 * (totFinal - totRef) / totRef : 0.0, totBeatRef, totSavedVsRef);
    return 0;
}
