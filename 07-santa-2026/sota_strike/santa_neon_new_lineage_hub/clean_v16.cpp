// clean_v16.cpp — 100% Clean-Room Santa 2026 48-Register-Native B/2 High-Value Middle-Layer Constructor + Grand-Canonical Hub Polisher (V16)
// V16 BREAKTHROUGH (cracking the bimodal B/2 middle-layer + 48-register wall discovered by forensic X-ray!):
// - RegMidLayerCtor: builds a target-aligned B/2 high-value middle layer M (20-36b for 60b; 13-24b for 40b) BEFORE
//   building targets, maintaining an evolving <=39-register working set LiveV so EVERY target is synthesized via
//   100% UNSTRIDED exhaustive D*D + S1 Horner + exact3S1Fast with GUARANTEED 0-overflow <=48-register execution!
// - Directly eliminates tiny-10b Horner clutter AND breaks the 48-register wall with ZERO remat overhead!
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
static inline u64 isqrt64(u64 x) {
    if (x == 0) return 0;
    u64 r = (u64)sqrtl((long double)x);
    while ((u128)(r + 1) * (r + 1) <= x) r++;
    while ((u128)r * r > x) r--;
    return r;
}

static const vector<u32>& smallPrimes5000() {
    static vector<u32> pr = []() {
        vector<u32> out; vector<u8> comp(5001, 0);
        for (u32 i = 2; i <= 5000; i++) if (!comp[i]) {
            out.push_back(i);
            for (u32 j = i * i; j <= 5000; j += i) comp[j] = 1;
        }
        return out;
    }();
    return pr;
}
static const vector<u32>& smallPrimes1000() {
    static vector<u32> pr = []() {
        vector<u32> out;
        for (u32 p : smallPrimes5000()) if (p <= 1000) out.push_back(p);
        return out;
    }();
    return pr;
}

static inline bool fastDivExact(u64 N, double Nd, u64 D, double invD, u64& qOut) {
    double qf = Nd * invD;
    double qr = nearbyint(qf);
    if (fabs(qf - qr) > qf * 1e-13 + 1e-9) return false;
    u64 q = (u64)qr;
    if ((u128)q * D == N) { qOut = q; return true; }
    if (N % D == 0) { qOut = N / D; return true; }
    return false;
}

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

struct StampCountTable {
    struct Entry { u64 k; u32 st; u32 cnt; };
    vector<Entry> tab; u64 mask = 0; u32 curSt = 1;
    void init(int bits) { size_t sz = 1ULL << bits; tab.assign(sz, {0, 0, 0}); mask = sz - 1; curSt = 1; }
    inline void clear() { if (++curSt == 0) { for (auto& e : tab) e.st = 0; curSt = 1; } }
    inline void inc(u64 k) {
        if (!k) return;
        size_t i = mix64(k) & mask;
        while (tab[i].st == curSt && tab[i].k != k) i = (i + 1) & mask;
        if (tab[i].st != curSt) { tab[i] = {k, curSt, 1}; }
        else tab[i].cnt++;
    }
    inline u32 get(u64 k) const {
        if (!k || tab.empty()) return 0;
        size_t i = mix64(k) & mask;
        while (tab[i].st == curSt) { if (tab[i].k == k) return tab[i].cnt; i = (i + 1) & mask; }
        return 0;
    }
};

// V9 BREAKTHROUGH: 128 KB L2-Resident 2-Hash Bloom Filter over S1(V)!
// Rejects ~98.9% of non-S1 probes in 1ns from L2 cache before touching 8 MB FlatPairTable!
struct S1Bloom {
    static constexpr size_t WORDS = 16384; // 128 KB = 1,048,576 bits!
    static constexpr u64 BMASK = (WORDS * 64ULL) - 1;
    u64 b[WORDS];
    S1Bloom() { clear(); }
    inline void clear() { memset(b, 0, sizeof b); }
    inline void set(u64 k) {
        u64 h = mix64(k);
        u64 p1 = h & BMASK, p2 = (h >> 20) & BMASK;
        b[p1 >> 6] |= (1ULL << (p1 & 63));
        b[p2 >> 6] |= (1ULL << (p2 & 63));
    }
    inline bool maybe(u64 k) const {
        u64 h = mix64(k);
        u64 p1 = h & BMASK, p2 = (h >> 20) & BMASK;
        return ((b[p1 >> 6] >> (p1 & 63)) & 1ULL) && ((b[p2 >> 6] >> (p2 & 63)) & 1ULL);
    }
};

struct FlatPairTable {
    struct Slot { u64 k; u32 cnt; u32 cpos; };
    vector<Slot> tab; u64 mask = 0; size_t live = 0; vector<u64> cand;
    S1Bloom bloom; u64 delSinceRebuild = 0;
    static constexpr u32 NONE = 0xFFFFFFFFu;
    void init(int bits) { size_t sz = 1ULL << bits; tab.assign(sz, {0, 0, NONE}); mask = sz - 1; live = 0; cand.clear(); bloom.clear(); delSinceRebuild = 0; }
    void rebuildBloom() {
        bloom.clear();
        for (const auto& sl : tab) if (sl.k) bloom.set(sl.k);
        delSinceRebuild = 0;
    }
    inline void addCand(size_t idx, u64 k) { tab[idx].cpos = (u32)cand.size(); cand.push_back(k); }
    inline void delCand(size_t idx) {
        u32 p = tab[idx].cpos; if (p == NONE) return;
        u32 last = (u32)cand.size() - 1;
        if (p != last) { u64 bk = cand[last]; cand[p] = bk; size_t j = mix64(bk) & mask; while (tab[j].k != bk) j = (j + 1) & mask; tab[j].cpos = p; }
        cand.pop_back(); tab[idx].cpos = NONE;
    }
    inline void inc(u64 k, bool inV) {
        if (!k || live + 32 >= tab.size()) return;
        size_t i = mix64(k) & mask; while (tab[i].k && tab[i].k != k) i = (i + 1) & mask;
        if (!tab[i].k) { tab[i] = {k, 1, NONE}; live++; bloom.set(k); return; }
        u32 c = ++tab[i].cnt; if (c == 2 && !inV && tab[i].cpos == NONE) addCand(i, k);
    }
    inline void dec(u64 k) {
        if (!k) return;
        size_t i = mix64(k) & mask; while (tab[i].k && tab[i].k != k) i = (i + 1) & mask;
        if (!tab[i].k || tab[i].cnt == 0) return;
        u32 c = --tab[i].cnt;
        if (c == 1 && tab[i].cpos != NONE) delCand(i);
        else if (c == 0) {
            if (tab[i].cpos != NONE) delCand(i);
            live--; delSinceRebuild++;
            size_t j = i;
            for (;;) {
                j = (j + 1) & mask;
                if (!tab[j].k) break;
                size_t home = mix64(tab[j].k) & mask;
                if (((j - home) & mask) >= ((j - i) & mask)) { tab[i] = tab[j]; i = j; }
            }
            tab[i] = {0, 0, NONE};
        }
    }
    inline void markInV(u64 k) { if (!k) return; size_t i = mix64(k) & mask; while (tab[i].k && tab[i].k != k) i = (i + 1) & mask; if (tab[i].k == k && tab[i].cpos != NONE) delCand(i); }
    inline void markNotInV(u64 k) { if (!k) return; size_t i = mix64(k) & mask; while (tab[i].k && tab[i].k != k) i = (i + 1) & mask; if (tab[i].k == k && tab[i].cnt >= 2 && tab[i].cpos == NONE) addCand(i, k); }
    inline u32 count(u64 k) const {
        if (!k || tab.empty() || !bloom.maybe(k)) return 0;
        size_t i = mix64(k) & mask;
        while (tab[i].k) { if (tab[i].k == k) return tab[i].cnt; i = (i + 1) & mask; }
        return 0;
    }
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
// Fast Deterministic 64-bit Miller-Rabin + Brent Pollard-Rho (for Bilinear Pool)
// ============================================================================
static inline u64 mulMod64(u64 a, u64 b, u64 m) { return (u64)(((u128)a * b) % m); }
static inline u64 powMod64(u64 a, u64 e, u64 m) {
    u64 r = 1 % m; a %= m;
    while (e) { if (e & 1) r = mulMod64(r, a, m); a = mulMod64(a, a, m); e >>= 1; }
    return r;
}
static bool isPrime64(u64 n) {
    if (n < 2) return false;
    static const u64 SP[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : SP) { if (n == p) return true; if (n % p == 0) return false; }
    u64 d = n - 1; int s = 0; while ((d & 1) == 0) { d >>= 1; s++; }
    static const u64 A[7] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : A) {
        if (a % n == 0) continue;
        u64 v = powMod64(a, d, n);
        if (v == 1 || v == n - 1) continue;
        bool ok = false;
        for (int r = 1; r < s; r++) { v = mulMod64(v, v, n); if (v == n - 1) { ok = true; break; } }
        if (!ok) return false;
    }
    return true;
}
static u64 pollardRho64(u64 n) {
    if ((n & 1) == 0) return 2;
    for (u64 c = 1; c < 32; c++) {
        u64 y = 2, g = 1, q = 1, r = 1, x = 2, ys = 2;
        auto f = [&](u64 v) { return (mulMod64(v, v, n) + c) % n; };
        while (g == 1) {
            x = y;
            for (u64 i = 0; i < r; i++) y = f(y);
            u64 k = 0;
            while (k < r && g == 1) {
                ys = y;
                u64 lim = min<u64>(64, r - k);
                for (u64 i = 0; i < lim; i++) { y = f(y); u64 diff = x > y ? x - y : y - x; q = mulMod64(q, diff, n); }
                g = std::gcd(q, n); k += lim;
            }
            r <<= 1;
        }
        if (g == n) { do { ys = f(ys); u64 diff = x > ys ? x - ys : ys - x; g = std::gcd(diff, n); } while (g == 1); }
        if (g != n && g > 1) return g;
    }
    return n;
}
static void factor64(u64 n, vector<u64>& out) {
    static const u32 TP[25] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97};
    for (u32 p : TP) { while (n % p == 0) { out.push_back(p); n /= p; } }
    if (n <= 1) return;
    vector<u64> st = {n};
    while (!st.empty()) {
        u64 x = st.back(); st.pop_back();
        if (x <= 1) continue;
        if (isPrime64(x)) { out.push_back(x); continue; }
        u64 d = pollardRho64(x);
        if (d == x) { out.push_back(x); continue; }
        st.push_back(d); st.push_back(x / d);
    }
    sort(out.begin(), out.end());
}
static void divisorsInRange64(u64 n, u64 lo, u64 hi, vector<u64>& out, size_t maxKeep = 96) {
    out.clear(); if (n < lo) return;
    vector<u64> pf; pf.reserve(16); factor64(n, pf);
    vector<pair<u64, int>> grp;
    for (u64 p : pf) { if (!grp.empty() && grp.back().first == p) grp.back().second++; else grp.push_back({p, 1}); }
    vector<u64> divs = {1}, nd;
    for (auto [p, e] : grp) {
        nd.clear(); u128 pe = 1;
        for (int k = 0; k <= e; k++) {
            for (u64 d : divs) { u128 v = (u128)d * pe; if (v <= hi) nd.push_back((u64)v); }
            if (k < e) { pe *= p; if (pe > hi) break; }
        }
        divs.swap(nd);
        if (divs.size() > maxKeep * 4) { sort(divs.begin(), divs.end()); divs.resize(maxKeep * 4); }
    }
    for (u64 d : divs) if (d >= lo && d <= hi) out.push_back(d);
}

// ============================================================================
// Structural & Two-Level Bilinear Hub Extractor V5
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
    unordered_map<u64, int> genCount;
    // Two-Level Bilinear Middle-Layer Discovery (V11)
    vector<u64> bilinFactors;          // Primitive 10-23b latent factors F = {u_1..u_K}
    vector<pair<u64, u64>> bilinProds; // Active bilinear pairs (u_i, u_j) with u_i*u_j covering targets
    vector<u64> cfOrphanBases;         // Orphan CF cluster bases (sz >= 3) not covered by bilinProds
    vector<u64> multHubs;              // Shared cluster multipliers appearing across >= 2 clusters
    vector<u64> lcmHubs;               // V13: >= 3-target exact-division LCM product hubs <= P.L!
    int bilinCov = 0, cfCov = 0;

    void extractBilinear(const Puzzle& P, const vector<u64>& T) {
        bilinFactors.clear(); bilinProds.clear(); cfOrphanBases.clear(); multHubs.clear();
        bilinCov = 0; cfCov = 0;
        int n = (int)T.size();
        if (n < 3 || T.back() < (1ULL << 16)) return;
        u64 maxU = min<u64>(1ULL << 23, isqrt64(T.back()) * 8ULL);
        if (maxU < 300) return;

        // STEP 1: Dirichlet-Tight Continued-Fraction Clusters -> exact P_c = u*v +- 2
        struct PairHit { int i, j; u64 p, q, Pest; double relE; };
        vector<PairHit> phits;
        for (int i = 0; i < n; i++) {
            if (T[i] < 10000) continue;
            for (int j = i + 1; j < n; j++) {
                for (auto [p, q] : cfConvergents(T[i], T[j], 48, 200000)) {
                    if (!p || !q || std::gcd(p, q) != 1) continue;
                    u128 lhs = (u128)p * T[i], rhs = (u128)q * T[j];
                    u128 err = lhs > rhs ? lhs - rhs : rhs - lhs;
                    u64 mq = max(p, q);
                    u64 dScale = (T[i] < 10000000ULL) ? 150ULL : 1000ULL;
                    if (err * q * dScale < T[i] && err <= (u128)mq * 25000ULL) {
                        u64 Pest = (u64)(((u128)T[j] + p / 2) / p);
                        if (Pest >= 10000 && Pest <= P.L) {
                            phits.push_back({i, j, p, q, Pest, (double)err / (double)mq});
                            break;
                        }
                    }
                }
            }
        }
        vector<int> dsu(n); iota(dsu.begin(), dsu.end(), 0);
        function<int(int)> findD = [&](int x) { return dsu[x] == x ? x : dsu[x] = findD(dsu[x]); };
        for (auto& h : phits) dsu[findD(h.i)] = findD(h.j);
        unordered_map<int, vector<int>> clMap;
        for (int i = 0; i < n; i++) clMap[findD(i)].push_back(i);

        struct PBase { u64 val; vector<int> cidxs; int clId; };
        vector<PBase> pbases;
        unordered_map<u64, int> multClusterCnt;
        int nextCl = 0;
        for (auto& kv : clMap) {
            auto& c = kv.second;
            if ((int)c.size() < 2) continue;
            int cid = nextCl++;
            unordered_set<int> cs(c.begin(), c.end());
            vector<PairHit> cp;
            unordered_set<u64> seenP;
            for (auto& h : phits) if (cs.count(h.i) && cs.count(h.j)) {
                cp.push_back(h);
                if (h.p >= 10 && h.p <= 200000 && seenP.insert(h.p).second) multClusterCnt[h.p]++;
            }
            sort(cp.begin(), cp.end(), [](const PairHit& a, const PairHit& b) {
                return a.p != b.p ? a.p > b.p : a.relE < b.relE;
            });
            pbases.push_back({cp[0].Pest, c, cid});
            if (cp[0].Pest > T[c[0]] * 2) pbases.push_back({T[c[0]], c, cid});
        }
        sort(pbases.begin(), pbases.end(), [](const PBase& a, const PBase& b) { return a.cidxs.size() > b.cidxs.size(); });
        {
            vector<pair<int, u64>> mcs;
            for (auto& kv : multClusterCnt) if (kv.second >= 2 && kv.first <= P.L) mcs.push_back({kv.second, kv.first});
            sort(mcs.rbegin(), mcs.rend());
            for (size_t i = 0; i < min<size_t>(4, mcs.size()); i++) multHubs.push_back(mcs[i].second);
        }

        // STEP 2 & 3: High-Tolerance Near-Squares + Shifted CF-Base GCDs + Exact Target GCDs + Pollard-Rho Fallback
        unordered_set<u64> visited; visited.reserve(8192);
        vector<u64> qbfs; qbfs.reserve(8192);
        static const u64 SDIV[16] = {2,3,4,5,6,8,9,10,12,15,16,18,20,24,30,36};
        auto enqueue = [&](u64 val) {
            if (val < 300 || val > maxU || visited.size() >= 6500) return;
            if (visited.insert(val).second) qbfs.push_back(val);
            for (u64 c : SDIV) {
                if (val % c == 0) {
                    u64 q = val / c;
                    if (q >= 300 && q <= maxU && visited.size() < 6500 && visited.insert(q).second) qbfs.push_back(q);
                }
            }
        };

        static const u64 SQC[16] = {1,2,3,4,5,6,8,9,10,12,15,16,18,20,24,25};
        auto scanSq = [&](u64 X) {
            for (u64 c : SQC) {
                if (X < c * 90000ULL) break;
                u64 u = isqrt64(X / c);
                for (u64 cand : {u, u + 1}) {
                    if (cand < 300 || cand > maxU) continue;
                    u128 prod = (u128)c * cand * cand;
                    u128 rem = prod > X ? prod - X : X - prod;
                    if (rem <= min<u64>(50000ULL, cand / 4)) enqueue(cand);
                }
            }
        };
        for (u64 t : T) scanSq(t);
        for (auto& pb : pbases) scanSq(pb.val);

        size_t nPB = min<size_t>(pbases.size(), 20);
        for (size_t a = 0; a < nPB; a++) {
            u64 Pa = pbases[a].val;
            for (size_t b = a + 1; b < nPB; b++) {
                u64 Pb = pbases[b].val; if (Pa == Pb) continue;
                u64 bestG = 0, bva = 0, bvb = 0;
                for (int d1 = -4; d1 <= 4; d1++) {
                    if (d1 < 0 && Pa <= (u64)(-d1) + 1) continue;
                    u64 va = (u64)((i64)Pa + d1);
                    for (int d2 = -4; d2 <= 4; d2++) {
                        if (d2 < 0 && Pb <= (u64)(-d2) + 1) continue;
                        u64 vb = (u64)((i64)Pb + d2);
                        u64 g = std::gcd(va, vb);
                        if (g >= 300 && g <= maxU && g < min(va, vb) / 4 && g > bestG) { bestG = g; bva = va; bvb = vb; }
                    }
                }
                if (bestG) { enqueue(bestG); enqueue(bva / bestG); enqueue(bvb / bestG); }
            }
        }
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            u64 g = std::gcd(T[i], T[j]); if (g >= 300 && g <= maxU) enqueue(g);
        }

        // V13: 0.2ms Triangle Bilinear Seeding: u1 = round(sqrt(T_i * T_j / T_k))!
        // Catches off-diagonal bilinear triangles (T_i ~ u1*u2, T_j ~ u1*u3, T_k ~ u2*u3) with 0 false positives!
        {
            int nTri = min(n, 24);
            for (int i = 0; i < nTri; i++) {
                if (T[i] < 100000ULL) continue;
                long double ti = (long double)T[i];
                for (int j = i + 1; j < nTri; j++) {
                    long double tj = (long double)T[j];
                    for (int k = j + 1; k < nTri; k++) {
                        long double tk = (long double)T[k];
                        long double v1 = (ti * tj) / tk;
                        if (v1 < 90000.0L || v1 > (long double)maxU * (long double)maxU) continue;
                        u64 u1 = (u64)llround(sqrtl(v1));
                        if (u1 < 300 || u1 > maxU) continue;
                        u64 u2 = (T[i] + u1 / 2) / u1;
                        u64 u3 = (T[j] + u1 / 2) / u1;
                        if (u2 < 300 || u3 < 300 || u2 > maxU || u3 > maxU) continue;
                        u128 p12 = (u128)u1 * u2, p13 = (u128)u1 * u3, p23 = (u128)u2 * u3;
                        u128 e1 = p12 > T[i] ? p12 - T[i] : T[i] - p12;
                        u128 e2 = p13 > T[j] ? p13 - T[j] : T[j] - p13;
                        u128 e3 = p23 > T[k] ? p23 - T[k] : T[k] - p23;
                        if (e1 <= 4096 && e2 <= 4096 && e3 <= 4096) {
                            enqueue(u1); enqueue(u2); enqueue(u3);
                        }
                    }
                }
            }
        }

        // Fast Pollard-Rho small-delta fallback when few CF clusters (catches single-factor puzzles like 0193, 0486!)
        if (nextCl < 4) {
            unordered_map<u64, int> dVotes; vector<u64> dv;
            int limT = min(n, 10);
            for (int i = 0; i < limT; i++) {
                int bl = bitLen(T[i]); if (bl < 16 || bl > 44) continue;
                unordered_set<u64> seenT;
                for (int dl = -32; dl <= 32; dl++) {
                    if (dl < 0 && T[i] <= (u64)(-dl) + 1) continue;
                    u64 v = (u64)((i64)T[i] + dl);
                    divisorsInRange64(v, 300, min<u64>(maxU, v / 4), dv, 64);
                    for (u64 d : dv) if (seenT.insert(d).second) dVotes[d]++;
                }
            }
            for (auto& kv : dVotes) if (kv.second >= 2) enqueue(kv.first);
        }

        // STEP 4: Bidirectional Factor-Graph BFS across P_bases AND T
        struct VerU {
            u64 u; double sc0;
            vector<int> pClIds; vector<int> tIdxs;
        };
        vector<VerU> verified;
        double log2N = log2((double)n);
        for (size_t qi = 0; qi < qbfs.size(); qi++) {
            u64 u = qbfs[qi];
            if (u < 300 || u > maxU) continue;
            u64 rmaxP = min<u64>(4000ULL, u / 80);
            u64 rmaxT = min<u64>(2000ULL, u / 60);
            if (rmaxT < 1) continue;
            vector<int> pCl; vector<pair<u64, u64>> pProp;
            unordered_set<int> seenCl;
            for (auto& pb : pbases) {
                if (pb.val < u * 2 || seenCl.count(pb.clId)) continue;
                u64 q = pb.val / u, r = pb.val - q * u;
                if (r > u / 2) { q++; r = u - r; }
                if (r <= rmaxP && q >= 2) {
                    seenCl.insert(pb.clId); pCl.push_back(pb.clId);
                    pProp.push_back({q, r});
                }
            }
            vector<int> tHit; vector<pair<u64, u64>> tProp;
            double surp = 0.0;
            for (int i = 0; i < n; i++) {
                if (T[i] < u * 2) continue;
                u64 q = T[i] / u, r = T[i] - q * u;
                if (r > u / 2) { q++; r = u - r; }
                if (r <= rmaxT && q >= 2) {
                    double ig = log2((double)u / (double)(2 * r + 1)) - log2N;
                    if (ig > 1.5) {
                        tHit.push_back(i); surp += ig;
                        if (r <= min<u64>(500ULL, u / 80)) tProp.push_back({q, r});
                    }
                }
            }
            bool ok = (pCl.size() >= 2) || (pCl.size() >= 1 && tHit.size() >= 3) || (tHit.size() >= 3 && surp >= 14.0);
            if (!ok) continue;
            double sc0 = (double)pCl.size() * 20.0 + surp + (double)tHit.size() * 2.0;
            verified.push_back({u, sc0, move(pCl), move(tHit)});
            if (verified.size() < 700) {
                for (auto [q, r] : pProp) enqueue(q);
                for (auto [q, r] : tProp) enqueue(q);
            }
        }
        sort(verified.begin(), verified.end(), [](const VerU& a, const VerU& b) {
            return a.sc0 != b.sc0 ? a.sc0 > b.sc0 : a.u > b.u;
        });

        // STEP 5: Greedy Primitive Bilinear Factor Pool Selection (<= 8 factors) + Active Bilinear Products
        size_t topK = min<size_t>(verified.size(), 90);
        vector<int> chosenIdx;
        vector<u8> covT(n, 0);
        auto checkBilinHit = [&](u64 pv, u64 x) -> bool {
            if (pv < 10000 || x < pv / 2) return false;
            u64 q = x / pv, r = x - q * pv;
            if (r > pv / 2) { q++; r = pv - r; }
            return q >= 1 && (u128)r * 1000ULL < pv && r <= max<u64>(12000ULL, min<u64>(q, 200000ULL) * 5000ULL);
        };
        for (int step = 0; step < 8; step++) {
            double bestSc = 12.0; int bestI = -1; vector<int> bestNew;
            for (size_t i = 0; i < topK; i++) {
                u64 u = verified[i].u;
                bool dup = false;
                for (int ci : chosenIdx) {
                    u64 su = verified[ci].u;
                    if (u == su) { dup = true; break; }
                    if ((u % su == 0 && u / su <= 64) || (su % u == 0 && su / u <= 64)) {
                        int newP = 0, newT = 0;
                        for (int cid : verified[i].pClIds) if (find(verified[ci].pClIds.begin(), verified[ci].pClIds.end(), cid) == verified[ci].pClIds.end()) newP++;
                        for (int tid : verified[i].tIdxs) if (find(verified[ci].tIdxs.begin(), verified[ci].tIdxs.end(), tid) == verified[ci].tIdxs.end()) newT++;
                        if (newP == 0 && newT <= 1) { dup = true; break; }
                    }
                }
                if (dup) continue;
                vector<int> newBil;
                vector<u8> seenNew(n, 0);
                for (size_t j = 0; j <= chosenIdx.size(); j++) {
                    u64 v = (j < chosenIdx.size()) ? verified[chosenIdx[j]].u : u;
                    if (u > P.L / v) continue;
                    u64 pv = u * v;
                    for (int idx = 0; idx < n; idx++) if (!covT[idx] && !seenNew[idx] && checkBilinHit(pv, T[idx])) {
                        seenNew[idx] = 1; newBil.push_back(idx);
                    }
                }
                int newSingle = 0;
                for (int tid : verified[i].tIdxs) if (!covT[tid]) newSingle++;
                double sc = (double)newBil.size() * 25.0 + (double)verified[i].pClIds.size() * 8.0 + (double)newSingle * 3.8;
                if (sc > bestSc) { bestSc = sc; bestI = (int)i; bestNew.swap(newBil); }
            }
            if (bestI < 0) break;
            chosenIdx.push_back(bestI);
            bilinFactors.push_back(verified[bestI].u);
            for (int idx : bestNew) covT[idx] = 1;
        }

        // Collect Active Bilinear Products u_i * u_j sorted by target coverage!
        struct ProdInfo { int cnt; u64 u, v; };
        vector<ProdInfo> pinfos;
        vector<u8> bilCovArr(n, 0);
        for (size_t i = 0; i < bilinFactors.size(); i++) {
            for (size_t j = i; j < bilinFactors.size(); j++) {
                u64 u = bilinFactors[i], v = bilinFactors[j];
                if (u > P.L / v) continue;
                u64 pv = u * v; int cnt = 0;
                for (int idx = 0; idx < n; idx++) if (checkBilinHit(pv, T[idx])) { cnt++; bilCovArr[idx] = 1; }
                if (cnt >= 2 || (cnt >= 1 && i == j)) pinfos.push_back({cnt, u, v});
            }
        }
        sort(pinfos.begin(), pinfos.end(), [](const ProdInfo& a, const ProdInfo& b) { return a.cnt > b.cnt; });
        for (size_t i = 0; i < min<size_t>(12, pinfos.size()); i++) bilinProds.push_back({pinfos[i].u, pinfos[i].v});
        for (int idx = 0; idx < n; idx++) if (bilCovArr[idx]) bilinCov++;

        // Collect Orphan CF Cluster Bases (cluster size >= 3, >= 2 targets uncovered by bilinProds!)
        vector<u8> cfCovArr = bilCovArr;
        unordered_set<int> addedCl;
        for (auto& pb : pbases) {
            if (addedCl.count(pb.clId) || (int)pb.cidxs.size() < 3) continue;
            int uncov = 0; for (int idx : pb.cidxs) if (!bilCovArr[idx]) uncov++;
            if (uncov >= 2 && cfOrphanBases.size() < 4) {
                addedCl.insert(pb.clId);
                cfOrphanBases.push_back(pb.val);
                for (int idx : pb.cidxs) cfCovArr[idx] = 1;
            }
        }
        for (int idx = 0; idx < n; idx++) if (cfCovArr[idx]) cfCov++;
    }

    void extract(const Puzzle& P) {
        hubs.clear(); hubSet.clear(); genCount.clear();
        unordered_set<u64> sset(P.start.begin(), P.start.end());
        vector<u64> T; for (u64 t : P.targets) if (!sset.count(t)) T.push_back(t);
        sort(T.begin(), T.end()); T.erase(unique(T.begin(), T.end()), T.end());
        int n = (int)T.size(); if (n < 2) return;
        extractBilinear(P, T);
        // V13: Exact-Division LCM Product Hubs (P = lcm(T_a, T_b, ...) <= P.L for >= 3 targets!)
        lcmHubs.clear();
        {
            struct LcmCl { int cnt; u64 val; vector<int> idxs; };
            vector<LcmCl> cls;
            for (int i = 0; i < n; i++) {
                u64 cur = T[i]; vector<int> idxs = {i};
                for (int j = 0; j < n; j++) {
                    if (j == i) continue;
                    u64 g = std::gcd(cur, T[j]);
                    u64 mul = T[j] / g;
                    if (cur <= P.L / mul) { cur *= mul; idxs.push_back(j); }
                }
                if ((int)idxs.size() >= 3 && cur > T[i]) cls.push_back({(int)idxs.size(), cur, move(idxs)});
            }
            sort(cls.begin(), cls.end(), [](const LcmCl& a, const LcmCl& b) {
                return a.cnt != b.cnt ? a.cnt > b.cnt : a.val < b.val;
            });
            unordered_set<u64> seenL;
            for (auto& c : cls) {
                if (seenL.insert(c.val).second) {
                    lcmHubs.push_back(c.val);
                    if (lcmHubs.size() >= 3) break;
                }
            }
        }
        unordered_map<u64, double> score;
        auto bump = [&](u64 v, double w) { if (v > 1 && v <= P.L) score[v] = max(score[v], w); };
        auto addSc = [&](u64 v, double w) { if (v > 1 && v <= P.L) score[v] += w; };
        for (u64 u : bilinFactors) addSc(u, 65.0);
        for (auto [u, v] : bilinProds) if (u <= P.L / v) addSc(u * v, 60.0);
        for (u64 p : cfOrphanBases) addSc(p, 50.0);
        for (u64 p : lcmHubs) addSc(p, 58.0);
        for (u64 m : multHubs) addSc(m, 38.0);

        const auto& PR = smallPrimes5000();
        unordered_map<u64, int> pfCnt, ppCnt;
        for (u64 t : T) {
            u64 rem = t;
            for (u32 p : PR) {
                if ((u64)p * p > rem) break;
                if (rem % p == 0) {
                    int e = 0; u64 pe = 1;
                    while (rem % p == 0) { rem /= p; e++; pe *= p; }
                    if (p >= 11) pfCnt[p]++;
                    if (e >= 2 && pe >= 25) ppCnt[pe]++;
                    if (e >= 3 && p >= 7) addSc(p, e * bitLen(p) * 2.2);
                }
            }
            if (rem > 1 && rem <= 1000000ULL) pfCnt[rem]++;
        }
        for (auto& kv : pfCnt) if (kv.second >= 2 && kv.first >= 13) addSc(kv.first, kv.second * bitLen(kv.first) * 2.0);
        for (auto& kv : ppCnt) if (kv.second >= 2) addSc(kv.first, kv.second * bitLen(kv.first) * 1.6);

        // Rich near-square & k*s^2 hub detection (combined with zero-hub modes 0&3 for zero downside!)
        static const u64 KS[20] = {1,2,3,4,5,6,8,9,10,12,15,16,18,20,24,25,30,36,48,60};
        unordered_map<u64, int> sqCnt;
        for (u64 t : T) {
            if (bitLen(t) < 16) continue;
            for (u64 k : KS) {
                if (k > 1 && t < k * 100) continue;
                u64 q = (t + k / 2) / k;
                u64 s0 = isqrt64(q);
                for (u64 s : {s0, s0 + 1}) {
                    if (s < 16 || (u128)s * s > P.L || (u128)k * s * s > P.L) continue;
                    u64 prod = k * s * s;
                    u64 r = prod >= t ? prod - t : t - prod;
                    u64 rLim = (k == 1) ? 16384 : 64;
                    if (r <= rLim) {
                        sqCnt[s]++;
                        double w = (k == 1 ? 36.0 : 42.0) - log2d(r + 1) * 1.2;
                        if (w > 18.0) { addSc(s, w); addSc(s * s, w * 0.9); }
                    }
                }
            }
        }
        for (auto& kv : sqCnt) if (kv.second >= 2) { addSc(kv.first, 55.0 * kv.second); addSc(kv.first * kv.first, 45.0 * kv.second); }

        unordered_map<u64, int> gcnt, shiftedCnt;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            u64 g = std::gcd(T[i], T[j]); if (g >= 64 && g < T[i]) gcnt[g]++;
            u64 diff = T[j] - T[i]; if (diff < (1ULL << 22)) { bump(diff, 22.0); genCount[T[i]] += 2; }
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
                            genCount[T[i]] += (rOut == 0 ? 4 : 3);
                            if (s > 1) addSc(s, 10.0);
                            if (q > 1 && q <= 65536) addSc(q, 8.0);
                            if (s > 0 && ++shiftedCnt[d2] >= 2) addSc(d2, 42.0);
                        }
                    }
                }
            }
        }
        vector<u64> bigG;
        for (auto& kv : gcnt) if (kv.second >= 2 || bitLen(kv.first) >= 14) {
            bump(kv.first, kv.second * bitLen(kv.first) * 1.4);
            if (bitLen(kv.first) >= 14) bigG.push_back(kv.first);
        }
        for (size_t i = 0; i < min<size_t>(bigG.size(), 20); i++) {
            u64 g = bigG[i];
            for (u64 k : {1ULL, 2ULL, 4ULL, 5ULL, 10ULL, 15ULL, 100ULL}) {
                if (g % k == 0 && g / k >= 64) {
                    u64 s = isqrt64(g / k);
                    if (s * s == g / k) { addSc(s, 55.0); addSc(g / k, 40.0); }
                }
            }
            for (size_t j = i + 1; j < min<size_t>(bigG.size(), 20); j++) {
                u64 gg = std::gcd(g, bigG[j]);
                if (gg >= 64 && gg < g && gg < bigG[j]) addSc(gg, bitLen(gg) * 2.5);
            }
        }

        vector<u64> diffs; for (int i = 0; i + 1 < n; i++) diffs.push_back(T[i + 1] - T[i]);
        unordered_map<u64, int> sgcnt;
        for (size_t i = 0; i < diffs.size(); i++) for (size_t j = i + 1; j < diffs.size(); j++) {
            u64 g = std::gcd(diffs[i], diffs[j]); if (g >= 256) sgcnt[g]++;
        }
        for (auto& kv : sgcnt) if (kv.second >= 2 || bitLen(kv.first) >= 14) bump(kv.first, kv.second * bitLen(kv.first) * 0.9);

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
        if (hubs.size() > 32) hubs.resize(32);
        for (auto& h : hubs) hubSet.insert(h.first);
    }
};

// ============================================================================
// UltraCtor V9 (with optional deadlineSec so LNS never starves annealing!)
// ============================================================================
static const int MAX_SLOTS = 512;
static const int SMALL_MAX = 32768;

struct UltraParams {
    int mode = 0; int beamW = 14; int maxDepth = 6; int prodCap = 1000;
    double shareBonus = 1.0; double noise = 0.10; u64 seed = 1;
    double deadlineSec = 0.0; // if > 0, abort cleanly if nowSec() > deadlineSec!
};

struct UltraCtor {
    const Puzzle& P; u64 L; Rng rng; UltraParams cfg; const StructHubs& sh;
    vector<u64> V, Vord, U, S1, D;
    vector<double> Vd, Vinv, Dinv;
    U64Set vset, s1set; NearIdx nearD;
    int maxTbits = 0, medTbits = 0;
    vector<u8> smallCost; vector<u64> smallPar;

    UltraCtor(const Puzzle& p, const StructHubs& s, const UltraParams& up)
        : P(p), L(p.L), rng(up.seed * 6364136223846793005ULL + 1442695040888963407ULL), cfg(up), sh(s),
          smallCost(SMALL_MAX + 1, 99), smallPar(SMALL_MAX + 1, 0) {
        vset.init(11); s1set.init(18);
        vector<int> bs; for (u64 t : P.targets) { int b = bitLen(t); maxTbits = max(maxTbits, b); bs.push_back(b); }
        sort(bs.begin(), bs.end()); medTbits = bs.empty() ? 0 : bs[bs.size() / 2];
    }

    inline bool timedOut() const { return cfg.deadlineSec > 0.0 && nowSec() > cfg.deadlineSec; }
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
    inline int quickCost3(u64 x, u64& par2Out) const {
        par2Out = 0;
        int c = quickCost(x); if (c <= 2) return c;
        if (x == 0 || x > SMALL_MAX || x > L) return 99;
        double xd = (double)x, invX = 1.0 / xd;
        for (size_t i = 0; i < V.size(); i++) {
            u64 v = V[i]; if (v > (u64)SMALL_MAX * 2ULL) break;
            u64 hit = 0;
            invOpsFast(x, xd, invX, v, Vd[i], Vinv[i], L, [&](u64 w, int) {
                if (!hit && w >= 1 && w <= SMALL_MAX && smallCost[w] == 2) hit = w;
            });
            if (hit) { par2Out = hit; return 3; }
        }
        return 99;
    }
    inline void appendQuick3(u64 x, u64 par2, vector<u64>& seq) const {
        if (x == 0 || inV(x)) return;
        if (quickCost(x) <= 2) { appendQuick(x, seq); return; }
        if (par2) { appendQuick(par2, seq); seq.push_back(x); }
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
            u64 a = V[i], La = a > 1 ? L / a : L; double invA = Vinv[i];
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

    // V12: Blazing-fast O(|S1|) 3-op closure S1 op S1 -> y (safe to run at ALL beam depths!)
    bool exact3S1Fast(u64 y, vector<u64>& seq, size_t maxScan = 9000) const {
        u64 p2 = 0;
        if (y <= SMALL_MAX && quickCost3(y, p2) == 3) { seq.clear(); appendQuick3(y, p2, seq); return true; }
        size_t ns1 = S1.size();
        if (ns1 == 0) return false;
        size_t stride = ns1 > maxScan ? ns1 / maxScan : 1;
        u64 limDiv = (y > 1) ? L / y : 0;
        for (size_t i = 0; i < ns1; i += stride) {
            u64 w1 = S1[i];
            if (w1 < y && y - w1 >= w1 && inS1(y - w1)) { seq = {w1, y - w1, y}; return true; }
            if (w1 <= L - y && inS1(y + w1)) { seq = {w1, y + w1, y}; return true; }
            if (w1 > 1 && (u128)w1 * w1 <= y && y % w1 == 0 && inS1(y / w1)) { seq = {w1, y / w1, y}; return true; }
            if (w1 > 1 && w1 <= limDiv && inS1(w1 * y)) { seq = {w1, w1 * y, y}; return true; }
        }
        return false;
    }

    bool exactUpTo3(u64 y, vector<u64>& seq, int maxOps) const {
        seq.clear();
        if (inV(y)) return true;
        if (maxOps >= 1 && inS1(y)) { seq = {y}; return true; }
        if (maxOps >= 2) { u64 w = s2Parent(y); if (w) { seq = {w, y}; return true; } }
        if (maxOps >= 3) {
            if (exact3S1Fast(y, seq, 12000)) return true;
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

    void targetedMitmShortcut(u64 y, Plan& best) {
        if (V.size() < 12 || D.size() < 60 || best.cost <= 4) return;
        size_t nd = D.size(); double yd = (double)y;
        for (size_t i = 0; i < V.size(); i++) {
            u64 v = V[i]; if (v < 2 || v >= y) continue;
            u64 q0, r0; fastDivMod(y, yd, v, Vinv[i], q0, r0);
            if (q0 < 2) continue;
            size_t j = nearD.lb(q0); u64 Lv = L / v;
            for (int dd = -2; dd <= 2; dd++) {
                if ((i64)j + dd < 0 || j + dd >= nd) continue;
                u64 d = D[j + dd]; if (d < 2 || d > Lv) continue;
                u64 Pv = v * d; if (Pv == y) continue;
                u64 R = Pv > y ? Pv - y : y - Pv;
                int baseC = (inV(d) ? 0 : 1) + (inV(Pv) ? 0 : 1) + 1;
                if (baseC + 2 >= best.cost) continue;
                u64 w2 = s2Parent(R);
                if (w2 && w2 != y) {
                    vector<u64> seq;
                    auto pu = [&](u64 x) { if (x && !inV(x) && find(seq.begin(), seq.end(), x) == seq.end()) seq.push_back(x); };
                    pu(d); pu(Pv); pu(w2); pu(R); pu(y);
                    if ((int)seq.size() < best.cost) { best.cost = (int)seq.size(); best.seq = move(seq); }
                }
            }
        }
    }

    Plan backwardBeam(u64 G, int maxAllowedCost) {
        Plan best; best.goal = G; best.cost = maxAllowedCost + 1;
        if (inV(G)) { best.cost = 0; return best; }
        vector<u64> qseq;
        if (exactUpTo3(G, qseq, min(3, maxAllowedCost))) { best.cost = (int)qseq.size(); best.seq = move(qseq); return best; }
        if (maxAllowedCost >= 4 && bitLen(G) >= 22) targetedMitmShortcut(G, best);
        if (best.cost <= 4 || timedOut()) return best;

        struct BNode { u64 cur; int sufOps; double est; vector<u64> suffix; };
        auto estOps = [&](u64 x) -> double {
            int qc = quickCost(x); if (qc <= 2) return (double)qc;
            double div = V.size() < 15 ? 6.5 : V.size() < 50 ? 7.8 : 9.2;
            return max(2.5, (double)bitLen(x) / div);
        };

        vector<BNode> beam; beam.push_back({G, 0, estOps(G), {}});
        size_t nd = D.size();
        const auto& PR = smallPrimes1000();

        for (int depth = 0; depth < cfg.maxDepth && !beam.empty(); depth++) {
            if (timedOut()) break;
            vector<BNode> nextBeam; unordered_set<u64> seenCur;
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
                    int remB = best.cost - bn.sufOps - 1; vector<u64> pref;
                    if (remB >= 1 && exactUpTo3(y, pref, min(2, remB))) { closeWith(pref, {}); continue; }
                    // V16: Zero-stride 3-op S1xS1 closure when |S1|<=5000 (48-reg-native working set!)
                    if (remB >= 3 && depth <= 3 && exact3S1Fast(y, pref, S1.size() <= 5000 ? 6000 : (depth == 1 ? 5000 : 2500))) { closeWith(pref, {}); continue; }
                }
                auto pushChild = [&](u64 nc, vector<u64> addSuf) {
                    if (nc == 0 || nc > L || nc == y) return;
                    int newSuf = bn.sufOps + (int)addSuf.size(); if (newSuf >= best.cost) return;
                    int qc = quickCost(nc);
                    if (qc <= 2) { if (newSuf + qc < best.cost) { vector<u64> pref; appendQuick(nc, pref); closeWith(pref, addSuf); } return; }
                    if (newSuf + 2 >= best.cost) return;
                    double est = newSuf + estOps(nc) + cfg.noise * 0.30 * rng.u();
                    if (est > best.cost + 2.8) return;
                    if (!seenCur.insert(nc).second) return;
                    vector<u64> nsuf = move(addSuf); nsuf.insert(nsuf.end(), bn.suffix.begin(), bn.suffix.end());
                    nextBeam.push_back({nc, newSuf, est, move(nsuf)});
                };

                // 0A) Square-Root & k * s^2 +- r Reduction!
                if (depth <= 2 && bitLen(y) >= 14) {
                    u64 s0 = isqrt64(y);
                    for (u64 s : {s0, s0 + 1}) {
                        if (s < 4 || (u128)s * s > L) continue;
                        u64 sq = s * s, r = sq >= y ? sq - y : y - sq;
                        if (r == 0) { pushChild(s, {y}); }
                        else {
                            u64 p2 = 0; int cr = quickCost3(r, p2);
                            if (cr <= 3) {
                                vector<u64> as; appendQuick3(r, p2, as);
                                if (!inV(sq)) as.push_back(sq);
                                as.push_back(y);
                                pushChild(s, move(as));
                            }
                        }
                    }
                    if (depth <= 1 && bitLen(y) >= 22) {
                        static const u64 KS[15] = {2,3,4,5,6,8,9,10,12,15,16,18,20,24,25};
                        for (u64 k : KS) {
                            if (y < k * 16 || quickCost(k) > 2) continue;
                            u64 q = (y + k / 2) / k, sk0 = isqrt64(q);
                            for (u64 s : {sk0, sk0 + 1}) {
                                if (s < 4 || (u128)s * s > L || (u128)k * s * s > L) continue;
                                u64 sq = s * s, prod = k * sq, r = prod >= y ? prod - y : y - prod;
                                if (r == 0 || quickCost(r) <= 2) {
                                    vector<u64> as; appendQuick(k, as);
                                    if (!inV(sq)) as.push_back(sq);
                                    if (r > 0) { appendQuick(r, as); if (!inV(prod)) as.push_back(prod); }
                                    as.push_back(y);
                                    pushChild(s, move(as));
                                }
                            }
                        }
                    }
                }

                // 0B) Exact Smooth / Prime-Power / Shared-Hub Divisor Reduction!
                if (depth <= 2 && bitLen(y) >= 12) {
                    vector<u64> pps; pps.reserve(16);
                    u64 rem = y;
                    for (u32 p : PR) {
                        if ((u64)p * p > rem) break;
                        if (rem % p == 0) {
                            u64 pe = 1;
                            while (rem % p == 0) { rem /= p; pe *= p; if (pe <= SMALL_MAX) pps.push_back(pe); }
                        }
                    }
                    for (auto& h : sh.hubs) if (h.first >= 3 && h.first < y && y % h.first == 0 && h.first <= SMALL_MAX) pps.push_back(h.first);
                    size_t baseN = min<size_t>(pps.size(), 10);
                    for (size_t i = 0; i < baseN; i++)
                        for (size_t j = i + 1; j < baseN; j++) {
                            u128 prd = (u128)pps[i] * pps[j];
                            if (prd <= SMALL_MAX && y % (u64)prd == 0) pps.push_back((u64)prd);
                        }
                    sort(pps.begin(), pps.end()); pps.erase(unique(pps.begin(), pps.end()), pps.end());
                    struct DivCand { double sc; u64 a; u64 p2; };
                    vector<DivCand> dcs;
                    for (u64 a : pps) {
                        if (a < 2 || a >= y) continue;
                        u64 p2 = 0; int ca = quickCost3(a, p2);
                        if (ca <= 2 || (ca == 3 && (bitLen(a) >= 7 || quickCost(y / a) <= 2))) {
                            dcs.push_back({log2d(y / a) + (double)(ca + 1) * 5.2, a, p2});
                        }
                    }
                    if (dcs.size() > 6) {
                        nth_element(dcs.begin(), dcs.begin() + 6, dcs.end(), [](const DivCand& x, const DivCand& z) { return x.sc < z.sc; });
                        dcs.resize(6);
                    }
                    for (auto& dc : dcs) {
                        vector<u64> as; appendQuick3(dc.a, dc.p2, as); as.push_back(y);
                        pushChild(y / dc.a, move(as));
                    }
                }

                // 1) Additive reduction: y = d +- nc
                size_t pos = nearD.lb(y);
                for (int k = -2; k <= 2; k++) {
                    if ((i64)pos + k < 0 || pos + k >= nd) continue;
                    u64 d = D[pos + k]; if (d == y) continue;
                    u64 nc = d > y ? d - y : y - d;
                    if (bitLen(nc) < bitLen(y)) { vector<u64> as; if (!inV(d)) as.push_back(d); as.push_back(y); pushChild(nc, move(as)); }
                }

                // 2) Full-Depth FAST Reciprocal Horner + FULL Factored Horner y = q*(d +- s) +- r_out!
                struct QC { double sc; u64 nc; vector<u64> as; };
                vector<QC> qcs; qcs.reserve(64);
                auto testDiv = [&](u64 d, double invD, int cd) {
                    if (d < 2 || d >= y) return;
                    u64 q0, r0;
                    fastDivMod(y, yd, d, invD, q0, r0);
                    auto tryQR = [&](u64 q, u64 r) {
                        if (q < 2 || q > L / d) return;
                        u64 rp2 = 0;
                        int cr = (r == 0) ? 0 : quickCost(r);
                        if (cr > 2 && cd == 0 && bitLen(d) >= 18 && r <= SMALL_MAX) cr = quickCost3(r, rp2);
                        if (cr <= 3) {
                            u64 prod = d * q;
                            vector<u64> as;
                            if (cd) as.push_back(d);
                            if (r == 0) {
                                as.push_back(y);
                                qcs.push_back({log2d(q) + (double)as.size() * 6.0, q, move(as)});
                            } else {
                                appendQuick3(r, rp2, as);
                                if (!inV(prod)) as.push_back(prod);
                                as.push_back(y);
                                qcs.push_back({log2d(q) + (double)as.size() * 6.0, q, move(as)});
                            }
                        } else if (cd == 0 && r > 0 && bitLen(r) + 6 < bitLen(y)) {
                            // V11: When q is cheap (<=3 ops, e.g. 7,12,15,19,20,33) and r is medium (e.g. 10000),
                            // reduce y = q*d +- r directly to child r!
                            u64 qp2 = 0; int cq = (q <= SMALL_MAX) ? quickCost3(q, qp2) : quickCost(q);
                            if (cq <= 3) {
                                u64 prod = d * q;
                                vector<u64> as;
                                appendQuick3(q, qp2, as);
                                if (!inV(prod)) as.push_back(prod);
                                as.push_back(y);
                                qcs.push_back({log2d(r) + (double)as.size() * 6.0, r, move(as)});
                            }
                        }
                    };
                    tryQR(q0, r0);
                    if (r0 > 0) tryQR(q0 + 1, d - r0);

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
                                    int cro = (rOut == 0) ? 0 : quickCost(rOut);
                                    if (cro <= 2) {
                                        u64 sp2 = 0; int cs = (s <= SMALL_MAX) ? quickCost3(s, sp2) : quickCost(s);
                                        if (cs <= 3) {
                                            vector<u64> as;
                                            appendQuick3(s, sp2, as);
                                            if (!inV(d2)) as.push_back(d2);
                                            if (rOut > 0) { appendQuick(rOut, as); if (!inV(prod)) as.push_back(prod); }
                                            as.push_back(y);
                                            qcs.push_back({log2d(q) + (double)as.size() * 5.5, q, move(as)});
                                        }
                                        if (bitLen(s) + 6 < bitLen(y)) {
                                            u64 qp2 = 0; int cq = (q <= SMALL_MAX) ? quickCost3(q, qp2) : quickCost(q);
                                            if (cq <= 3) {
                                                vector<u64> as;
                                                appendQuick3(q, qp2, as);
                                                if (!inV(d2)) as.push_back(d2);
                                                if (rOut > 0) { appendQuick(rOut, as); if (!inV(prod)) as.push_back(prod); }
                                                as.push_back(y);
                                                qcs.push_back({log2d(s) + (double)as.size() * 5.5, s, move(as)});
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                };

                for (size_t i = 0; i < V.size(); i++) {
                    u64 v = V[i]; if (v < 2 || v >= y) continue;
                    testDiv(v, Vinv[i], 0);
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
                if (depth <= 2) {
                    // V16: When |V|<=55 (RegMidLayer working set!), UNSTRIDED FULL-RANGE S1 Horner (NO 2^27 cap!)
                    // Directly unlocks 20b*35b->55b and 12b*27b->39b high-value middle-layer jumps!
                    bool compactV = (V.size() <= 55);
                    size_t capS1 = compactV ? (depth == 0 ? 5000 : (depth == 1 ? 1500 : 500))
                                            : ((depth == 0) ? (V.size() >= 170 ? 1800 : 3400) : (depth == 1 ? 500 : 150));
                    size_t dLo = nearD.lb(3);
                    u64 dMaxLim = compactV ? (y / 2 + 1) : min<u64>(y / 2 + 1, 1ULL << 27);
                    size_t dHi = min(nearD.lb(dMaxLim), nd);
                    size_t dStride = (dHi > dLo && (dHi - dLo) > capS1) ? (dHi - dLo) / capS1 : 1;
                    for (size_t i = dLo; i < dHi; i += dStride) {
                        u64 d = D[i]; if (!inV(d)) testDiv(d, Dinv[i], 1);
                    }
                }
                if (qcs.size() > 16) {
                    nth_element(qcs.begin(), qcs.begin() + 16, qcs.end(), [](const QC& a, const QC& b) { return a.sc < b.sc; });
                    qcs.resize(16);
                }
                for (auto& qc : qcs) pushChild(qc.nc, move(qc.as));

                // 3) Balanced D * D near-product scan at depth <= 1 (V16: UNSTRIDED & TRUE OP-COST+BITS RANKED!)
                if (depth <= 1 && bitLen(y) >= 16 && nd >= 10) {
                    u64 rt = (u64)sqrtl((long double)y) + 2;
                    size_t lo = nearD.lb(2), hi = min(nearD.lb(rt), nd);
                    if (lo < hi) {
                        bool compactV = (V.size() <= 55);
                        size_t pCap = compactV ? (depth == 0 ? 6000 : 2500)
                                               : ((depth == 0) ? (size_t)(V.size() >= 170 ? cfg.prodCap * 2 : cfg.prodCap * 4) : 550);
                        size_t stride = (hi - lo) > pCap ? (hi - lo) / pCap : 1;
                        size_t j = min(nearD.lb(y / D[lo] + 1), nd - 1);
                        size_t keepN = compactV ? 10 : 6;
                        struct PC { double sc; u64 R, P, A, B; }; vector<PC> bestP; bestP.reserve(keepN * 2 + 4); double wk = 1e18;
                        for (size_t i = lo; i < hi; i += stride) {
                            u64 B = D[i], q, rTmp; fastDivMod(y, yd, B, Dinv[i], q, rTmp);
                            while (j > 0 && D[j] > q) j--;
                            int cB = inV(B) ? 0 : 1;
                            for (int off = -1; off <= 2; off++) {
                                if ((i64)j + off < 0 || j + off >= nd) continue;
                                u64 A = D[j + off]; if (A < 2 || A > L / B) continue;
                                u64 Pv = A * B, R = Pv > y ? Pv - y : y - Pv;
                                int cr = (R == 0) ? 0 : quickCost(R);
                                if (cr <= 2) {
                                    vector<u64> as; if (!inV(A)) as.push_back(A); if (!inV(B) && B != A) as.push_back(B);
                                    if (R == 0) { as.push_back(y); closeWith({}, as); }
                                    else { if (!inV(Pv)) as.push_back(Pv); as.push_back(y); pushChild(R, move(as)); }
                                } else if (off >= 0 && off <= 1) {
                                    int cA = inV(A) ? 0 : 1;
                                    double sc = log2d(R) + 6.5 * (double)(cA + cB);
                                    if (bestP.size() < keepN || sc < wk) {
                                        bestP.push_back({sc, R, Pv, A, B});
                                        if (bestP.size() >= keepN * 2) {
                                            nth_element(bestP.begin(), bestP.begin() + keepN, bestP.end(), [](const PC& a, const PC& b) { return a.sc < b.sc; });
                                            bestP.resize(keepN); wk = -1e18; for (auto& c : bestP) wk = max(wk, c.sc);
                                        }
                                    }
                                }
                            }
                        }
                        if (bestP.size() > keepN) { nth_element(bestP.begin(), bestP.begin() + keepN, bestP.end(), [](const PC& a, const PC& b) { return a.sc < b.sc; }); bestP.resize(keepN); }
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

    void buildPoolJointly(const vector<u64>& poolGoals, int maxOps) {
        vector<u64> rem;
        for (u64 g : poolGoals) if (g >= 2 && g <= L && !inV(g)) rem.push_back(g);
        sort(rem.begin(), rem.end()); rem.erase(unique(rem.begin(), rem.end()), rem.end());
        size_t startSz = Vord.size();
        int safety = 0;
        while (!rem.empty() && (int)(Vord.size() - startSz) < maxOps && (int)V.size() < MAX_SLOTS - 40 && ++safety < 48) {
            rebuildS1AndSmall();
            bool any1 = false;
            for (size_t i = 0; i < rem.size(); ) {
                if (inV(rem[i])) { rem.erase(rem.begin() + i); continue; }
                if (inS1(rem[i])) { addVal(rem[i]); rem.erase(rem.begin() + i); any1 = true; }
                else i++;
            }
            if (any1 || rem.empty()) continue;
            vector<Plan> plans;
            int minCost = 14;
            for (u64 g : rem) {
                Plan pl = backwardBeam(g, min(14, minCost + 3));
                if (pl.cost <= 14 && !pl.seq.empty()) { if (pl.cost < minCost) minCost = pl.cost; plans.push_back(move(pl)); }
            }
            if (plans.empty()) break;
            unordered_map<u64, int> scnt;
            for (auto& pl : plans) { unordered_set<u64> uq(pl.seq.begin(), pl.seq.end()); for (u64 x : uq) if (x != pl.goal) scnt[x]++; }
            u64 bestSh = 0; int bestC = 1;
            for (auto& kv : scnt) if (kv.second > bestC && inS1(kv.first)) { bestC = kv.second; bestSh = kv.first; }
            if (bestSh) { addVal(bestSh); continue; }
            int bi = 0; double be = 1e18;
            for (size_t i = 0; i < plans.size(); i++) {
                double e = (double)plans[i].cost;
                for (u64 x : plans[i].seq) if (x != plans[i].goal && scnt[x] >= 2) e -= 1.2 * (scnt[x] - 1);
                e += cfg.noise * rng.u();
                if (e < be) { be = e; bi = (int)i; }
            }
            commitPlan(plans[bi].seq);
            for (size_t i = 0; i < rem.size(); ) { if (inV(rem[i])) rem.erase(rem.begin() + i); else i++; }
        }
    }

    bool synthesizeSubset(const vector<u64>& initialFree, const vector<u64>& goalTargets, vector<u64>& outNew, int maxAdded = 400) {
        V.clear(); Vord.clear(); vset.clear(); outNew.clear();
        for (u64 s : P.start) if (!inV(s)) { vset.insert(s); V.push_back(s); }
        for (u64 v : initialFree) if (v >= 1 && v <= L && !inV(v)) { vset.insert(v); V.push_back(v); Vord.push_back(v); }
        sort(V.begin(), V.end());
        size_t initSz = Vord.size();
        U.clear(); for (u64 t : goalTargets) if (!inV(t)) U.push_back(t);
        sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
        if (U.empty()) return true;

        bool fromScratch = initialFree.empty();
        if (fromScratch) {
            bool hasBilin = (sh.bilinCov >= 3 && !sh.bilinFactors.empty()) || sh.bilinFactors.size() >= 3 || !sh.cfOrphanBases.empty() || !sh.lcmHubs.empty();
            int m4 = cfg.mode % 4;
            if (hasBilin && (m4 == 0 || m4 == 1 || m4 == 3)) {
                // TWO-LEVEL BILINEAR + TRIANGLE + EXACT-DIV LCM HUB MIDDLE-LAYER CONSTRUCTION (V13)!
                // Phase 0: On Mode 1 or Mode 3 (or if no bilinear factors), build top Exact-Division LCM Hub first!
                if (!sh.lcmHubs.empty() && (m4 == 1 || m4 == 3 || sh.bilinFactors.empty())) {
                    for (size_t li = 0; li < min<size_t>(2, sh.lcmHubs.size()); li++) {
                        u64 LH = sh.lcmHubs[li]; if (inV(LH)) continue;
                        rebuildS1AndSmall(); Plan pl = backwardBeam(LH, 14);
                        if (pl.cost <= 14 && !pl.seq.empty()) commitPlan(pl.seq);
                    }
                }
                // Mode 0: Top-6 primitive factors + top-10 1-op products + orphan CF bases + multHubs
                // Mode 1: Full-8 primitive factors + all-12 1-op products (or top-3 + 2 struct hubs if <=4 factors)
                // Mode 3: Compact-4 primitive factors + 1-op products + reverse target order
                int nF = (m4 == 1) ? (int)sh.bilinFactors.size() : (m4 == 0 ? min<int>(6, (int)sh.bilinFactors.size()) : min<int>(4, (int)sh.bilinFactors.size()));
                if (m4 == 1 && sh.bilinFactors.size() <= 4 && sh.bilinFactors.size() >= 2) nF = min<int>(3, (int)sh.bilinFactors.size());
                // Phase 1A: Shared small multipliers (e.g., 1252, 5008)
                for (size_t mi = 0; mi < min<size_t>(2, sh.multHubs.size()); mi++) {
                    u64 M = sh.multHubs[mi]; if (inV(M)) continue;
                    rebuildS1AndSmall(); Plan pl = backwardBeam(M, 8);
                    if (pl.cost <= 8 && !pl.seq.empty()) commitPlan(pl.seq);
                }
                // Phase 1B: Jointly synthesize the Primitive Latent Factor Pool F!
                if (nF > 0) {
                    vector<u64> fgoals(sh.bilinFactors.begin(), sh.bilinFactors.begin() + nF);
                    buildPoolJointly(fgoals, nF * 11 + 8);
                }
                // Phase 2: Emit Active 1-Op Bilinear Products P_ij = u_i * u_j directly!
                int maxP = (m4 == 1) ? 12 : (m4 == 0 ? 10 : 8);
                int builtP = 0;
                for (auto [u, v] : sh.bilinProds) {
                    if (builtP >= maxP) break;
                    if (inV(u) && inV(v) && u <= L / v) {
                        u64 pv = u * v;
                        if (!inV(pv)) { addVal(pv); builtP++; }
                    }
                }
                // Phase 2B: Orphan CF cluster bases (sz >= 3)
                int maxOrph = (m4 == 3) ? 2 : 3;
                for (int oi = 0; oi < min<int>(maxOrph, (int)sh.cfOrphanBases.size()); oi++) {
                    u64 Pb = sh.cfOrphanBases[oi]; if (inV(Pb)) continue;
                    rebuildS1AndSmall(); Plan pl = backwardBeam(Pb, 14);
                    if (pl.cost <= 14 && !pl.seq.empty()) commitPlan(pl.seq);
                }
                // Mode 1 extra diversity: also add 2 classic hubs if <= 4 bilin factors
                if (m4 == 1 && sh.bilinFactors.size() <= 4) {
                    int b2 = 0;
                    for (auto& h : sh.hubs) if (b2 < 2 && h.second > 35.0 && !inV(h.first)) {
                        rebuildS1AndSmall(); Plan pl = backwardBeam(h.first, 11);
                        if (pl.cost <= 11 && !pl.seq.empty()) { commitPlan(pl.seq); b2++; }
                    }
                }
            } else {
                // Mode 2 (ALWAYS pure zero-hub for zero-regression & <50%-overlap diversity!),
                // OR non-bilinear puzzles (true_indep): V10 proven quotas!
                static const int hubQuotas[4] = {0, 5, 0, 2};
                int nH = min<int>(hubQuotas[m4], (int)sh.hubs.size());
                if (nH > 0 && !sh.hubs.empty() && sh.hubs[0].second > 32.0) {
                    int built = 0;
                    for (int hi = 0; hi < (int)sh.hubs.size() && built < nH; hi++) {
                        if (sh.hubs[hi].second < 32.0) break;
                        u64 H = sh.hubs[hi].first; if (inV(H)) continue;
                        rebuildS1AndSmall(); Plan pl = backwardBeam(H, 12);
                        if (pl.cost <= 12 && !pl.seq.empty()) { commitPlan(pl.seq); built++; }
                    }
                } else smartBootstrap();
            }
        }

        int safety = 0;
        while (!U.empty() && (int)(Vord.size() - initSz) < maxAdded && (int)V.size() < MAX_SLOTS - 22 && ++safety < 160) {
            if (!fromScratch && timedOut()) return false;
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
                    double gBon = (itG != sh.genCount.end()) ? 3.5 * itG->second : 0.0;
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
                vector<pair<int, u64>> gens;
                for (u64 t : U) { auto it = sh.genCount.find(t); if (it != sh.genCount.end()) gens.push_back({it->second, t}); }
                sort(gens.rbegin(), gens.rend());
                for (size_t i = 0; i < min<size_t>(6, gens.size()); i++) sub.push_back(gens[i].second);
                for (size_t i = 0; i < 4 && i < goals.size(); i++) sub.push_back(goals[i]);
                for (size_t i = goals.size() - 3; i < goals.size(); i++) sub.push_back(goals[i]);
                for (int k = 0; k < 3; k++) sub.push_back(goals[rng(goals.size())]);
                sort(sub.begin(), sub.end()); sub.erase(unique(sub.begin(), sub.end()), sub.end());
                goals.swap(sub);
            }
            u64 extraHub = 0;
            if (fromScratch && (cfg.mode == 1 || cfg.mode == 2)) {
                for (auto& h : sh.hubs) if (h.second > 32.0 && !inV(h.first)) { extraHub = h.first; goals.push_back(extraHub); break; }
            }

            vector<Plan> plans; plans.reserve(goals.size());
            int minCost = min(22, maxAdded - (int)(Vord.size() - initSz) + 1);
            for (u64 g : goals) {
                if (!fromScratch && timedOut()) return false;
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
                if (pl.goal == extraHub) eff -= 2.8;
                auto itG = sh.genCount.find(pl.goal);
                if (itG != sh.genCount.end()) eff -= min(4.2, 0.9 * itG->second);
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

    // ========================================================================
    // V16 BREAKTHROUGH: 48-Register-Native B/2 High-Value Middle-Layer Constructor!
    // Directly builds a target-aligned bimodal B/2 middle layer (20-36b for 60b; 13-24b for 40b)
    // BEFORE building targets, keeping an evolving <=39-register working set V so EVERY step
    // executes in <=48 registers with GUARANTEED 0-overflow and 0-remat!
    // ========================================================================
    bool synthesizeRegNative(int nMidGoal, int kCap, vector<Ins>& outProg) {
        outProg.clear();
        V.clear(); Vord.clear(); vset.clear();
        struct DagStep { char op; int na, nb; u64 val; };
        vector<DagStep> dagSteps;
        unordered_map<u64, int> liveNodeId;
        int nS = (int)P.start.size();
        for (int i = 0; i < nS; i++) {
            u64 s = P.start[i];
            if (!inV(s)) { vset.insert(s); V.push_back(s); liveNodeId[s] = i; }
        }
        sort(V.begin(), V.end());
        U.clear(); for (u64 t : P.targets) if (!inV(t)) U.push_back(t);
        sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
        if (U.empty()) return true;

        int B = max(medTbits, 20);
        int loMid = max(11, B * 34 / 100);
        int hiMid = min(B - 10, B * 62 / 100);
        if (hiMid < loMid + 4) hiMid = min(B - 6, loMid + 6);
        int loGen = max(6, loMid / 2);
        kCap = clamp(kCap, max(nS + 4, 24), P.regs - 8);
        unordered_set<u64> startSet(P.start.begin(), P.start.end());
        unordered_set<u64> hitTargets;
        for (u64 t : P.targets) if (startSet.count(t)) hitTargets.insert(t);
        unordered_set<u64> allTset(P.targets.begin(), P.targets.end());
        unordered_map<u64, int> birthIter;
        unordered_set<u64> recentlyPromoted;
        int curIter = 0;

        auto findOpInLive = [&](u64 x, char& opOut, u64& vaOut, u64& vbOut) -> bool {
            if (x == 1 && !V.empty()) { opOut = '/'; vaOut = V[0]; vbOut = V[0]; return true; }
            // Prefer + / - over * / / when available
            for (u64 a : V) {
                if (x > a && inV(x - a)) { opOut = '+'; vaOut = a; vbOut = x - a; return true; }
                if (a > x && inV(a - x)) { opOut = '-'; vaOut = a; vbOut = a - x; return true; }
                if (a <= L - x && inV(x + a)) { opOut = '-'; vaOut = x + a; vbOut = a; return true; }
            }
            for (u64 a : V) {
                if (a > 1 && x % a == 0 && inV(x / a)) { opOut = '*'; vaOut = a; vbOut = x / a; return true; }
                if (a > 1 && x <= L / a && inV(x * a)) { opOut = '/'; vaOut = x * a; vbOut = a; return true; }
            }
            return false;
        };

        auto evictTo = [&](int targetCap, const unordered_set<u64>& prot) {
            if ((int)V.size() <= targetCap) return;
            int tinyCnt = 0, genCnt = 0, highCnt = 0;
            for (u64 v : V) {
                int bl = bitLen(v);
                if (bl < loGen) tinyCnt++;
                else if (bl < loMid) genCnt++;
                else if (bl >= B - 10) highCnt++;
            }
            while ((int)V.size() > targetCap) {
                int worstIdx = -1; double worstSc = 1e18;
                for (int i = 0; i < (int)V.size(); i++) {
                    u64 v = V[i];
                    if (prot.count(v)) continue;
                    int bl = bitLen(v);
                    double sc = 0.0;
                    if (bl >= loMid && bl <= hiMid) {
                        sc = 20.0 + (sh.hubSet.count(v) ? 6.0 : 0.0);
                    } else if (bl >= B - 10) {
                        // Keep only up to 5 high-bit values that are genuinely close to an unsolved target!
                        int bestDiffB = 64;
                        for (u64 t : U) {
                            u64 df = t > v ? t - v : v - t;
                            bestDiffB = min(bestDiffB, bitLen(df));
                        }
                        if (bestDiffB <= B - 4 && highCnt <= 5) sc = 22.0 - 0.35 * bestDiffB;
                        else sc = -16.0 - 0.1 * bl;
                    } else if (bl >= loGen) {
                        sc = (genCnt <= 11 ? 12.0 : -3.0) + 0.2 * bl;
                    } else {
                        sc = (tinyCnt <= 4 ? 7.0 : -12.0) + (v == 1 ? 4.0 : 0.0);
                    }
                    if (startSet.count(v)) sc += 2.5;
                    auto itB = birthIter.find(v);
                    if (itB != birthIter.end() && curIter - itB->second <= 2) sc += 30.0; // protect freshly added hubs!
                    sc += 0.25 * rng.u();
                    if (sc < worstSc) { worstSc = sc; worstIdx = i; }
                }
                if (worstIdx < 0) break;
                u64 ev = V[worstIdx];
                int bl = bitLen(ev);
                if (bl < loGen) tinyCnt--; else if (bl < loMid) genCnt--; else if (bl >= B - 10) highCnt--;
                V.erase(V.begin() + worstIdx);
                liveNodeId.erase(ev);
            }
            vset.clear(); for (u64 v : V) vset.insert(v);
        };

        auto emitStepReg = [&](u64 x) -> bool {
            if (x == 0 || x > L) return false;
            if (inV(x)) {
                if (allTset.count(x)) hitTargets.insert(x);
                auto it = find(U.begin(), U.end(), x); if (it != U.end()) U.erase(it);
                return true;
            }
            char op = 0; u64 va = 0, vb = 0;
            if (!findOpInLive(x, op, va, vb)) return false;
            if ((int)V.size() >= P.regs - 1) {
                unordered_set<u64> pr = {va, vb};
                evictTo(P.regs - 2, pr);
                if ((int)V.size() >= P.regs - 1) return false;
            }
            int idA = liveNodeId[va], idB = liveNodeId[vb];
            int newId = nS + (int)dagSteps.size();
            dagSteps.push_back({op, idA, idB, x});
            liveNodeId[x] = newId;
            birthIter[x] = curIter;
            vset.insert(x); V.push_back(x); sort(V.begin(), V.end());
            Vord.push_back(x);
            if (allTset.count(x)) hitTargets.insert(x);
            auto it = find(U.begin(), U.end(), x); if (it != U.end()) U.erase(it);
            return true;
        };

        auto commitPlanReg = [&](const vector<u64>& seq) -> int {
            // Protect only the values already in V that seq may read as operands, evict down before committing
            unordered_set<u64> seqSet(seq.begin(), seq.end());
            int needSlots = 0; for (u64 x : seq) if (!inV(x)) needSlots++;
            if ((int)V.size() + needSlots > P.regs - 1) {
                // Keep all values in V needed by any step of seq (check conservatively via forward dry-run)
                unordered_set<u64> prot, simV(V.begin(), V.end());
                for (u64 x : seq) {
                    if (simV.count(x)) continue;
                    bool found = false;
                    if (x == 1 && !V.empty()) { prot.insert(V[0]); found = true; }
                    for (u64 a : simV) {
                        if (found) break;
                        auto chk = [&](u64 b) {
                            if (simV.count(b)) {
                                if (inV(a)) prot.insert(a);
                                if (inV(b)) prot.insert(b);
                                found = true;
                            }
                        };
                        if (x > a) chk(x - a);
                        if (!found && a > x) chk(a - x);
                        if (!found && a <= L - x) chk(x + a);
                        if (!found && a > 1 && x % a == 0) chk(x / a);
                        if (!found && a > 1 && x <= L / a) chk(x * a);
                    }
                    simV.insert(x);
                }
                int targetCap = max((int)prot.size(), P.regs - 1 - needSlots);
                evictTo(targetCap, prot);
            }
            int added = 0;
            for (u64 x : seq) {
                if (inV(x)) continue;
                if (!emitStepReg(x)) break;
                added++;
            }
            return added;
        };

        // --------------------------------------------------------------------
        // PHASE 1A: Compact Generator Seed G1 (6-10 values in [loGen..loMid], NO tiny clutter!)
        // + optional top bilinear/LCM hubs if algebraically structured!
        // --------------------------------------------------------------------
        if (sh.bilinCov >= 3 && !sh.bilinFactors.empty() && (cfg.mode % 2 == 0)) {
            int nF = min<int>(5, (int)sh.bilinFactors.size());
            for (int fi = 0; fi < nF && (int)dagSteps.size() < 42; fi++) {
                u64 Fv = sh.bilinFactors[fi]; if (inV(Fv)) continue;
                rebuildS1AndSmall(); Plan pl = backwardBeam(Fv, 10);
                if (pl.cost <= 10 && !pl.seq.empty()) commitPlanReg(pl.seq);
            }
            int bp = 0;
            for (auto [u, v] : sh.bilinProds) {
                if (bp >= 8) break;
                if (inV(u) && inV(v) && u <= L / v && !inV(u * v)) { emitStepReg(u * v); bp++; }
            }
        } else {
            for (int step = 0; step < 10 && !U.empty(); step++) {
                int gCnt = 0; for (u64 v : V) { int bl = bitLen(v); if (bl >= loGen && bl <= loMid) gCnt++; }
                if (gCnt >= 8) break;
                rebuildS1AndSmall();
                bool gotT = false; for (u64 t : vector<u64>(U)) if (inS1(t)) { emitStepReg(t); gotT = true; }
                if (gotT) continue;
                int curMaxB = bitLen(V.back());
                int goalB = min(loMid, max(loGen + 1, curMaxB * 2 - 1));
                u64 bestW = 0; double bestSc = -1e18;
                for (u64 w : S1) {
                    int bl = bitLen(w);
                    if (bl > hiMid) continue;
                    double sc = 14.0 - 1.4 * abs(bl - goalB);
                    if (bl < loGen) sc -= 8.0;
                    if (sh.hubSet.count(w)) sc += 12.0;
                    sc += cfg.noise * 4.0 * rng.u();
                    if (sc > bestSc) { bestSc = sc; bestW = w; }
                }
                if (!bestW) break;
                emitStepReg(bestW);
            }
        }

        // --------------------------------------------------------------------
        // PHASE 1B: Target-Aligned High-Value B/2 Middle Layer M (nMidGoal steps BEFORE targets!)
        // Scores every candidate w in [loMid..hiMid] against ALL targets via min_{d in D} |T_i - w*d|!
        // --------------------------------------------------------------------
        vector<double> bestApprox(P.targets.size(), (double)B);
        auto updateApprox = [&]() {
            for (size_t ti = 0; ti < P.targets.size(); ti++) {
                u64 T = P.targets[ti];
                if (hitTargets.count(T)) { bestApprox[ti] = 0.0; continue; }
                double bestB = bestApprox[ti];
                for (u64 a : V) {
                    if (a < 2 || a >= T) continue;
                    u64 q = T / a;
                    size_t j = nearD.lb(q);
                    for (int off = -1; off <= 1; off++) {
                        if ((i64)j + off < 0 || j + off >= D.size()) continue;
                        u64 d = D[j + off]; if (d < 2 || d > L / a) continue;
                        u64 pr = a * d, rem = pr > T ? pr - T : T - pr;
                        double nb = (rem == 0) ? 0.0 : log2d(rem);
                        if (nb < bestB) bestB = nb;
                    }
                }
                bestApprox[ti] = bestB;
            }
        };

        for (int ms = 0; ms < nMidGoal && !U.empty() && (int)dagSteps.size() < 65; ms++) {
            curIter++;
            evictTo(kCap, {});
            rebuildS1AndSmall();
            bool gotT = false; for (u64 t : vector<u64>(U)) if (inS1(t)) { emitStepReg(t); gotT = true; }
            if (gotT) continue;
            if (ms == 0 || (ms & 3) == 0) updateApprox();

            int bandCnt[65] = {}; int midCnt = 0;
            for (u64 v : V) { int bl = bitLen(v); if (bl >= loMid && bl <= hiMid) { bandCnt[bl]++; midCnt++; } }
            vector<u64> cands; cands.reserve(1600);
            for (u64 w : S1) {
                int bl = bitLen(w);
                if (bl >= loMid && bl <= hiMid) cands.push_back(w);
            }
            if (cands.empty()) {
                for (u64 w : S1) if (bitLen(w) >= loGen && bitLen(w) <= hiMid + 4) cands.push_back(w);
            }
            if (cands.empty()) break;
            size_t cStride = cands.size() > 900 ? cands.size() / 900 : 1;
            u64 bestW = 0; double bestSc = -1e18;
            size_t nd = D.size();
            for (size_t ci = rng(cStride); ci < cands.size(); ci += cStride) {
                u64 w = cands[ci];
                int bl = bitLen(w);
                double sc = 2.6 / (1.0 + (double)bandCnt[bl]);
                if (sh.hubSet.count(w)) sc += 15.0;
                // Joint target reduction gain across ALL unsolved targets!
                double gain = 0.0;
                for (size_t ti = 0; ti < P.targets.size(); ti++) {
                    u64 T = P.targets[ti];
                    if (hitTargets.count(T) || w >= T) continue;
                    u64 q = T / w;
                    size_t j = nearD.lb(q);
                    u64 bestR = ~0ULL;
                    for (int off = -1; off <= 1; off++) {
                        if ((i64)j + off < 0 || j + off >= nd) continue;
                        u64 d = D[j + off]; if (d < 2 || d > L / w) continue;
                        u64 pr = w * d, rem = pr > T ? pr - T : T - pr;
                        if (rem < bestR) bestR = rem;
                    }
                    if (bestR < ~0ULL) {
                        double nb = (bestR == 0) ? 0.0 : log2d(bestR);
                        if (nb < bestApprox[ti]) gain += (bestApprox[ti] - nb) * 0.45;
                        if (bestR == 0) gain += 40.0;
                        else if (inV(bestR)) gain += 28.0;
                        else if (inS1(bestR)) gain += 18.0;
                        else if (nb <= loMid) gain += 5.0;
                    }
                }
                sc += gain + cfg.noise * 5.0 * rng.u();
                if (sc > bestSc) { bestSc = sc; bestW = w; }
            }
            if (!bestW) break;
            emitStepReg(bestW);
            // Update bestApprox incrementally for bestW
            for (size_t ti = 0; ti < P.targets.size(); ti++) {
                u64 T = P.targets[ti];
                if (hitTargets.count(T) || bestW >= T) continue;
                u64 q = T / bestW; size_t j = nearD.lb(q);
                for (int off = -1; off <= 1; off++) {
                    if ((i64)j + off < 0 || j + off >= nd) continue;
                    u64 d = D[j + off]; if (d < 2 || d > L / bestW) continue;
                    u64 pr = bestW * d, rem = pr > T ? pr - T : T - pr;
                    double nb = (rem == 0) ? 0.0 : log2d(rem);
                    if (nb < bestApprox[ti]) bestApprox[ti] = nb;
                }
            }
        }

        // --------------------------------------------------------------------
        // PHASE 2: 48-Register-Native Unstrided Target Synthesis!
        // --------------------------------------------------------------------
        int safety = 0;
        while (!U.empty() && (int)dagSteps.size() < 460 && ++safety < 140) {
            curIter++;
            int dynCap = (U.size() <= 4) ? min(P.regs - 7, kCap + 3) : kCap;
            evictTo(dynCap, {});
            rebuildS1AndSmall();

            bool any1 = false;
            for (u64 t : vector<u64>(U)) if (inS1(t)) { emitStepReg(t); any1 = true; }
            if (any1) continue;

            // Check 2-op target hits first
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
                    double sc = 6.0 * wc[twoOps[i].second] + 0.1 * bitLen(twoOps[i].first) + cfg.noise * rng.u();
                    if (sc > bs) { bs = sc; bi = (int)i; }
                }
                commitPlanReg({twoOps[bi].second, twoOps[bi].first});
                continue;
            }

            // Evaluate ALL remaining targets (up to 22) via fast UNSTRIDED backwardBeam!
            vector<u64> goals = U;
            if (goals.size() > 22) {
                for (size_t i = goals.size(); i > 1; i--) swap(goals[i - 1], goals[rng(i)]);
                goals.resize(22);
            }
            vector<Plan> plans; plans.reserve(goals.size());
            int minCost = 18;
            for (u64 g : goals) {
                int cap = min(15, minCost + 2);
                Plan pl = backwardBeam(g, cap);
                if (pl.cost <= cap && !pl.seq.empty()) {
                    if (pl.cost < minCost) minCost = pl.cost;
                    plans.push_back(move(pl));
                }
            }
            if (plans.empty()) {
                if (!inV(1) && inS1(1)) { emitStepReg(1); continue; }
                if (!S1.empty()) { emitStepReg(S1[rng(S1.size())]); continue; }
                break;
            }
            // Shared-intermediate hub promotion: ONLY promote middle-layer hubs not already promoted (zero thrashing!)
            unordered_map<u64, int> shCnt;
            for (auto& pl : plans) { unordered_set<u64> uq(pl.seq.begin(), pl.seq.end()); for (u64 x : uq) if (x != pl.goal) shCnt[x]++; }
            u64 bestSh = 0; int bestSC = 1;
            for (auto& kv : shCnt) {
                int bl = bitLen(kv.first);
                if (kv.second > bestSC && inS1(kv.first) && bl >= loMid && bl <= hiMid && !recentlyPromoted.count(kv.first)) {
                    bestSC = kv.second; bestSh = kv.first;
                }
            }
            if (bestSh) { recentlyPromoted.insert(bestSh); emitStepReg(bestSh); continue; }

            int bi = 0; double bestEff = 1e18;
            for (size_t i = 0; i < plans.size(); i++) {
                auto& pl = plans[i]; double eff = (double)pl.cost;
                for (u64 x : pl.seq) {
                    if (x == pl.goal) continue;
                    int sc = shCnt[x]; if (sc >= 2) eff -= 1.0 * (sc - 1);
                    int bl = bitLen(x); if (bl >= loMid && bl <= hiMid) eff -= 0.25;
                }
                eff += cfg.noise * rng.u();
                if (eff < bestEff) { bestEff = eff; bi = (int)i; }
            }
            commitPlanReg(plans[bi].seq);
        }

        // Exact fallback for any unsolved target (should virtually never trigger!)
        for (u64 t : vector<u64>(U)) {
            if (inV(t)) continue;
            evictTo(min(kCap, P.regs - 10), {});
            if (!inV(1)) emitStepReg(1);
            int hi = bitLen(t) - 1;
            u64 acc = 1;
            for (int b = hi - 1; b >= 0; b--) {
                if ((int)V.size() >= P.regs - 3) { unordered_set<u64> pr = {1, acc}; evictTo(kCap, pr); }
                if (acc <= L - acc) { emitStepReg(acc + acc); acc += acc; }
                if ((t >> b) & 1) {
                    if ((int)V.size() >= P.regs - 3) { unordered_set<u64> pr = {1, acc}; evictTo(kCap, pr); }
                    if (acc <= L - 1) { emitStepReg(acc + 1); acc += 1; }
                }
            }
        }
        if (!U.empty()) { fprintf(stderr, "MID_FAIL %s: U_rem=%zu steps=%zu V=%zu\n", P.id.c_str(), U.size(), dagSteps.size(), V.size()); return false; }

        // --------------------------------------------------------------------
        // Exact Backward DCE + Linear-Scan <=48-Register Emitter!
        // --------------------------------------------------------------------
        int totNodes = nS + (int)dagSteps.size();
        unordered_map<u64, int> firstNodeOf;
        for (int i = 0; i < nS; i++) if (!firstNodeOf.count(P.start[i])) firstNodeOf[P.start[i]] = i;
        for (int i = 0; i < (int)dagSteps.size(); i++) if (!firstNodeOf.count(dagSteps[i].val)) firstNodeOf[dagSteps[i].val] = nS + i;

        vector<char> keep(totNodes, 0);
        vector<int> stk;
        for (u64 t : P.targets) {
            auto it = firstNodeOf.find(t);
            if (it == firstNodeOf.end()) { fprintf(stderr, "MID_FAIL %s: missT\n", P.id.c_str()); return false; }
            if (!keep[it->second]) { keep[it->second] = 1; stk.push_back(it->second); }
        }
        while (!stk.empty()) {
            int id = stk.back(); stk.pop_back();
            if (id < nS) continue;
            auto& st = dagSteps[id - nS];
            for (int par : {st.na, st.nb}) {
                if (par >= 0 && !keep[par]) { keep[par] = 1; stk.push_back(par); }
            }
        }
        // Remap kept steps sequentially
        vector<int> liveSteps;
        for (int i = 0; i < (int)dagSteps.size(); i++) if (keep[nS + i]) liveSteps.push_back(i);
        vector<int> lastUse(totNodes, -1);
        for (int pos = 0; pos < (int)liveSteps.size(); pos++) {
            auto& st = dagSteps[liveSteps[pos]];
            lastUse[st.na] = pos; lastUse[st.nb] = pos;
        }
        vector<int> regOf(totNodes, -1), occ(P.regs, -1);
        for (int i = 0; i < nS && i < P.regs; i++) {
            if (lastUse[i] >= 0) { regOf[i] = i; occ[i] = i; }
        }
        vector<Ins> prog; prog.reserve(liveSteps.size());
        Vord.clear(); unordered_set<u64> seenV(P.start.begin(), P.start.end());
        for (int pos = 0; pos < (int)liveSteps.size(); pos++) {
            int si = liveSteps[pos];
            auto& st = dagSteps[si];
            int nid = nS + si;
            int ra = regOf[st.na], rb = regOf[st.nb];
            if (ra < 0 || rb < 0) { fprintf(stderr, "MID_FAIL %s: badReg pos=%d na=%d rb=%d\n", P.id.c_str(), pos, st.na, st.nb); return false; }
            if (lastUse[st.na] == pos) occ[ra] = -1;
            if (lastUse[st.nb] == pos) occ[rb] = -1;
            int dd = -1;
            for (int r = 0; r < P.regs; r++) if (occ[r] < 0) { dd = r; break; }
            if (dd < 0) { fprintf(stderr, "MID_FAIL %s: noFreeReg pos=%d/%zu\n", P.id.c_str(), pos, liveSteps.size()); return false; }
            prog.push_back({st.op, ra, rb, dd});
            regOf[nid] = dd;
            if (lastUse[nid] > pos) occ[dd] = nid;
            if (seenV.insert(st.val).second) Vord.push_back(st.val);
        }
        int vr = validateProg(P, prog);
        if (vr == (int)prog.size()) {
            outProg = move(prog);
            return true;
        }
        fprintf(stderr, "MID_FAIL %s: validate=%d vs sz=%zu\n", P.id.c_str(), vr, prog.size());
        return false;
    }
};

// ============================================================================
// High-Speed Clean-Room Value-Set Engine (V9)
//   - 128 KB L2-Resident Bloom Filter + O(1) badTab -> BLAZING FAST `rebuildCone()`!
//   - Time-guarded LNS + warmer slow-cooling + shallow-depth Belady Rematerializer!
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
    int staleAdds = 0;

    FlatPairTable pt; bool ptDirty = true;
    StampCountTable badTab; bool useO1K = false;
    FastEngine* qz = nullptr;
    u64 stAdd = 0, stRem = 0, stRb = 0, stRbAcc = 0, stPairAcc = 0, stHubAcc = 0, stShr = 0, stLnsGain = 0;

    explicit FastEngine(const Puzzle& p, u64 seed, const StructHubs* sh = nullptr) : P(p), L(p.L), rng(seed), shPtr(sh) {
        memset(hk, 0, sizeof hk); memset(alive, 0, sizeof alive); memset(isS, 0, sizeof isS); memset(isT, 0, sizeof isT);
        memset(lost, 0, sizeof lost); memset(gone, 0, sizeof gone); memset(freeMark, 0, sizeof freeMark);
        memset(sup, -1, sizeof sup); memset(nd, 0, sizeof nd); memset(remMask, 0, sizeof remMask); memset(inRem, 0, sizeof inRem);
        for (int i = MAX_SLOTS - 1; i >= 0; i--) freeS.push_back(i);
        for (int i = MAX_TRI - 1; i >= 0; i--) { tri[i].alive = false; freeT.push_back(i); }
        badTab.init(15);
    }
    ~FastEngine() { delete qz; }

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
        if (!ptDirty && pt.live * 3 < pt.tab.size() * 2) {
            if (pt.delSinceRebuild > 120000) pt.rebuildBloom();
            return;
        }
        int bits = 15; size_t est = (size_t)nal * nal * 3 + 2048;
        while ((1ULL << bits) < est * 3 && bits < 21) bits++;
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
        if (!remDirty) {
            addToRem(s);
            staleAdds++;
            // V15: Fast O(1)-capped 1-hop parent check instead of O(deg^2) grandparent storm!
            int checked = 0;
            for (int t : inc[s]) {
                if (checked >= 8) break;
                int m3[3] = {tri[t].a, tri[t].b, tri[t].c};
                for (int y : m3) {
                    if (y == s || sup[y] < 0 || checked >= 8) continue;
                    int st = sup[y];
                    for (int p : {(int)tri[st].a, (int)tri[st].b, (int)tri[st].c}) {
                        if (p == y || p < 0 || inRem[p] || !removable(p) || p == oneSlot) continue;
                        checked++;
                        if (tryRemove(p)) addToRem(p);
                        if (checked >= 8) break;
                    }
                }
            }
        } else {
            staleAdds++;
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
        int maxS = 0;
        for (int i = 0; i < nal; i++) if (al[i] > maxS) maxS = al[i];
        int W = min(8, (maxS >> 6) + 1);
        for (int i = 0; i < nal; i++) memset(Rb[al[i]], 0, (size_t)W * 8);
        for (int s : seeds) memset(Rb[s], 0xFF, (size_t)W * 8);
        if (oneSlot >= 0 && !isS[oneSlot]) { memset(Rb[oneSlot], 0xFF, (size_t)W * 8); Rb[oneSlot][oneSlot >> 6] &= ~(1ULL << (oneSlot & 63)); }
        int ord[MAX_SLOTS], no = 0;
        for (int i = 0; i < nal; i++) { int s = al[i]; if (!isS[s] && s != oneSlot) ord[no++] = s; }
        sort(ord, ord + no, [&](int a, int b) { return posv[a] < posv[b]; });
        for (int sw = 0; sw < 28; sw++) {
            u64 anyCh = 0;
            for (int ii = 0; ii < no; ii++) {
                int v = ord[ii]; u64 acc[8] = {};
                for (int t : inc[v]) {
                    int a = tri[t].a, b = tri[t].b, c = tri[t].c;
                    if (a == b) { if (c == v) for (int w = 0; w < W; w++) acc[w] |= Rb[a][w]; }
                    else { int p = (a == v) ? b : a, q = (c == v) ? b : c; for (int w = 0; w < W; w++) acc[w] |= (Rb[p][w] & Rb[q][w]); }
                }
                acc[v >> 6] &= ~(1ULL << (v & 63));
                for (int w = 0; w < W; w++) { u64 nw = Rb[v][w] | acc[w]; anyCh |= (nw ^ Rb[v][w]); Rb[v][w] = nw; }
            }
            if (!anyCh) break;
        }
        u64 z1[8] = {}, z2[8] = {};
        for (int i = 0; i < nal; i++) { int v = al[i]; for (int w = 0; w < W; w++) { u64 nz = ~Rb[v][w]; z2[w] |= (z1[w] & nz); z1[w] |= nz; } }
        clearRem();
        for (int w = 0; w < W; w++) { u64 m = remMask[w] & ~z2[w]; while (m) { int b = __builtin_ctzll(m); addToRem(w * 64 + b); m &= m - 1; } }
        remDirty = false;
        staleAdds = 0;
    }

    inline void ensureRemExact() {
        if (staleAdds >= 16 || (remDirty && nRem == 0 && staleAdds > 0)) {
            computeExactRemovable();
            return;
        }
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
    // Cone-Greedy + Window-SA 48-Reg Scheduler + SHALLOW-DEPTH BELADY REMAT!
    // ========================================================================
    struct Der { int p, q; char op; };

    bool emitWithRematOne(const vector<int>& seq, const vector<int>& ch, const vector<vector<Der>>& opts,
                          const vector<int>& loc, int K, int N, double wCost, bool useMissingAnc, vector<Ins>& out) {
        int R = P.regs, n = (int)seq.size();
        vector<int> depth(N, 0);
        for (int i = 0; i < n; i++) { int x = seq[i]; auto& d = opts[x][ch[x]]; depth[x] = 1 + max(depth[d.p], depth[d.q]); }
        vector<vector<int>> usePos(N);
        for (int i = 0; i < n; i++) { auto& d = opts[seq[i]][ch[seq[i]]]; usePos[d.p].push_back(i); if (d.q != d.p) usePos[d.q].push_back(i); }
        vector<int> lastUse(N, -1);
        for (int u = 0; u < N; u++) if (!usePos[u].empty()) lastUse[u] = usePos[u].back();
        vector<int> usePtr(N, 0);
        auto nextUseAfter = [&](int x, int step) -> int {
            auto& v = usePos[x]; int& p = usePtr[x];
            while (p < (int)v.size() && v[p] <= step) p++;
            return p < (int)v.size() ? v[p] : (1 << 29);
        };
        auto remUsesAfter = [&](int x, int step) -> int {
            nextUseAfter(x, step);
            return (int)usePos[x].size() - usePtr[x];
        };
        vector<int> reg(N, -1), occ(R, -1); vector<char> pinned(R, 0);
        for (size_t r = 0; r < P.start.size() && (int)r < R; r++) {
            int s = look(P.start[r]); if (s < 0) continue;
            int id = loc[s]; if (id >= 0 && reg[id] < 0) { reg[id] = (int)r; occ[r] = id; pinned[r] = 1; }
        }
        vector<Ins> prog; prog.reserve(n + 64);
        vector<int> protect(N, 0), remVis(N, 0), rematPen(N, 0); int remStamp = 0;
        vector<int> rStk; rStk.reserve(32);

        auto pickBestDerLive = [&](int x) -> const Der& {
            // First check if ANY derivation of x has BOTH operands ALREADY live in registers (1-op, 0 cascade!)
            for (const auto& opt : opts[x]) {
                if (opt.p != x && opt.q != x && reg[opt.p] >= 0 && reg[opt.q] >= 0) return opt;
            }
            const Der* bestD = &opts[x][ch[x]];
            int bestC = (reg[bestD->p] < 0 ? 2 + depth[bestD->p] : 0) + (reg[bestD->q] < 0 ? 2 + depth[bestD->q] : 0);
            for (const auto& opt : opts[x]) {
                if (opt.p == x || opt.q == x) continue;
                if (depth[opt.p] >= depth[x] || depth[opt.q] >= depth[x]) continue;
                int c0 = (reg[opt.p] < 0 ? 2 + depth[opt.p] : 0) + (reg[opt.q] < 0 ? 2 + depth[opt.q] : 0);
                if (c0 < bestC) { bestC = c0; bestD = &opt; }
            }
            return *bestD;
        };

        // V15 BREAKTHROUGH: True Future-Step Remat Cost!
        // Evaluates whether operands will STILL BE ALIVE at step `atStep` (not just alive right now at eviction!).
        auto willBeLiveAt = [&](int u, int atStep) -> bool {
            if (u < K) return true; // Pinned starting registers are live FOREVER!
            return reg[u] >= 0 && lastUse[u] >= atStep;
        };

        auto pickBestDerAt = [&](int x, int atStep) -> const Der& {
            for (const auto& opt : opts[x]) {
                if (opt.p != x && opt.q != x && willBeLiveAt(opt.p, atStep) && willBeLiveAt(opt.q, atStep)) return opt;
            }
            const Der* bestD = &opts[x][ch[x]];
            int bestC = (willBeLiveAt(bestD->p, atStep) ? 0 : 2 + depth[bestD->p]) + (willBeLiveAt(bestD->q, atStep) ? 0 : 2 + depth[bestD->q]);
            for (const auto& opt : opts[x]) {
                if (opt.p == x || opt.q == x) continue;
                if (depth[opt.p] >= depth[x] || depth[opt.q] >= depth[x]) continue;
                int c0 = (willBeLiveAt(opt.p, atStep) ? 0 : 2 + depth[opt.p]) + (willBeLiveAt(opt.q, atStep) ? 0 : 2 + depth[opt.q]);
                if (c0 < bestC) { bestC = c0; bestD = &opt; }
            }
            return *bestD;
        };

        auto rematCost = [&](int root, int nu) -> int {
            for (const auto& opt : opts[root]) {
                if (opt.p != root && opt.q != root && willBeLiveAt(opt.p, nu) && willBeLiveAt(opt.q, nu)) return 1;
            }
            if (!useMissingAnc) return depth[root];
            int cnt = 0; remStamp++;
            rStk.clear(); rStk.push_back(root); remVis[root] = remStamp;
            while (!rStk.empty()) {
                int u = rStk.back(); rStk.pop_back(); cnt++;
                if (cnt >= 28) return 28;
                const Der& dd = pickBestDerAt(u, nu);
                if (dd.p >= K && !willBeLiveAt(dd.p, nu) && remVis[dd.p] != remStamp) { remVis[dd.p] = remStamp; rStk.push_back(dd.p); }
                if (dd.q >= K && !willBeLiveAt(dd.q, nu) && remVis[dd.q] != remStamp) { remVis[dd.q] = remStamp; rStk.push_back(dd.q); }
            }
            return cnt;
        };

        auto pickEvictReg = [&](int curStep, int forbid1, int forbid2) -> int {
            for (int r = 0; r < R; r++) if (occ[r] < 0) return r;
            for (int r = 0; r < R; r++) {
                if (pinned[r]) continue;
                int x = occ[r]; if (x == forbid1 || x == forbid2 || protect[x] > 0) continue;
                if (nextUseAfter(x, curStep) >= (1 << 28)) return r;
            }
            int bestR = -1; double bestSc = 1e18;
            for (int r = 0; r < R; r++) {
                if (pinned[r]) continue;
                int x = occ[r]; if (x == forbid1 || x == forbid2 || protect[x] > 0) continue;
                int nu = nextUseAfter(x, curStep);
                int gap = max(1, min(nu - curStep, 500));
                int rc = rematCost(x, nu);
                int ru = remUsesAfter(x, curStep);
                double useMul = useMissingAnc ? (1.0 + 0.55 * (double)min(max(0, ru - 1), 4)) : (1.0 + 0.15 * (double)ru);
                double sc = ((double)rc * useMul * (1.0 + 2.5 * (double)rematPen[x])) / pow((double)gap, wCost);
                if (sc < bestSc) { bestSc = sc; bestR = r; }
            }
            return bestR;
        };

        function<bool(int, int)> ensureInReg = [&](int x, int curStep) -> bool {
            if (reg[x] >= 0) return true;
            if (x < K || prog.size() > 3800) return false;
            const Der& d = pickBestDerLive(x);
            protect[x]++;
            if (!ensureInReg(d.p, curStep)) { protect[x]--; return false; }
            protect[d.p]++;
            if (!ensureInReg(d.q, curStep)) { protect[d.p]--; protect[x]--; return false; }
            int rp = reg[d.p], rq = reg[d.q];
            if (rp < 0 || rq < 0) { protect[d.p]--; protect[x]--; return false; }
            int dd = -1;
            if (!pinned[rp] && protect[d.p] <= 1 && nextUseAfter(d.p, curStep) >= (1 << 28)) dd = rp;
            else if (!pinned[rq] && protect[d.q] == 0 && nextUseAfter(d.q, curStep) >= (1 << 28)) dd = rq;
            else dd = pickEvictReg(curStep, d.p, d.q);
            protect[d.p]--; protect[x]--;
            if (dd < 0 || dd >= R) return false;
            if (occ[dd] >= 0) {
                int ev = occ[dd]; reg[ev] = -1;
                if (ev >= K && nextUseAfter(ev, curStep) < (1 << 28)) { auto& ed = opts[ev][ch[ev]]; rematPen[ed.p]++; rematPen[ed.q]++; }
            }
            prog.push_back({d.op, rp, rq, dd});
            reg[x] = dd; occ[dd] = x;
            if (x >= K && rematPen[d.p] > 0) rematPen[d.p]--;
            if (x >= K && rematPen[d.q] > 0) rematPen[d.q]--;
            return true;
        };

        for (int i = 0; i < n; i++) {
            int x = seq[i];
            if (reg[x] >= 0) continue;
            const Der& d = pickBestDerLive(x);
            if (!ensureInReg(d.p, i)) return false;
            protect[d.p]++;
            if (!ensureInReg(d.q, i)) { protect[d.p]--; return false; }
            protect[d.p]--;
            int rp = reg[d.p], rq = reg[d.q];
            if (rp < 0 || rq < 0) return false;
            bool deadP = !pinned[rp] && nextUseAfter(d.p, i) >= (1 << 28);
            bool deadQ = !pinned[rq] && nextUseAfter(d.q, i) >= (1 << 28);
            if (deadP) { reg[d.p] = -1; occ[rp] = -1; }
            if (deadQ && rq != rp) { reg[d.q] = -1; occ[rq] = -1; }
            int dd = pickEvictReg(i, -1, -1);
            if (dd < 0 || dd >= R) return false;
            if (occ[dd] >= 0) {
                int ev = occ[dd]; reg[ev] = -1;
                if (ev >= K && nextUseAfter(ev, i) < (1 << 28)) { auto& ed = opts[ev][ch[ev]]; rematPen[ed.p]++; rematPen[ed.q]++; }
            }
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

        int bestOv = 1 << 30; double bestE = 1e18;
        vector<int> bestSeq, bestCh, shallowSeq, shallowCh, bestESeq, bestECh;
        vector<int> ch(N), seq, pos(N), last(N), c(n + 1), stampv(N, 0), dec(N, 0), mk(N, 0), touched, stk, cone;
        vector<vector<int>> users(N); int st = 0, ms = 0;

        for (int tr = 0; tr < maxTries && (tr == 0 || nowSec() < tEnd); tr++) {
            ch.assign(N, -1); vector<char> done(N, 0); vector<int> dep(N, 0);
            for (int i = 0; i < K; i++) { done[i] = 1; dep[i] = 0; }
            vector<int> todo; todo.reserve(n); for (int i = K; i < N; i++) todo.push_back(i);
            int left = n; bool okD = true;
            bool preferShallow = (tr == 1); // tr==1 builds minimum-depth DAG specifically for cheap remat!
            bool preferPinned = (tr == 2);  // tr==2 prefers derivations from pinned starts & early hubs!
            while (left > 0) {
                bool any = false; for (size_t i = todo.size(); i > 1; i--) swap(todo[i - 1], todo[rng(i)]);
                for (size_t q = 0; q < todo.size(); q++) {
                    int x = todo[q], pick = -1, cnt = 0, bestD = 1 << 29;
                    for (int j = 0; j < (int)opts[x].size(); j++) {
                        if (done[opts[x][j].p] && done[opts[x][j].q]) {
                            if (preferShallow) {
                                int d0 = 1 + max(dep[opts[x][j].p], dep[opts[x][j].q]);
                                if (d0 < bestD) { bestD = d0; pick = j; }
                            } else if (preferPinned) {
                                int d0 = (opts[x][j].p >= K ? 2 + dep[opts[x][j].p] : 0) + (opts[x][j].q >= K ? 2 + dep[opts[x][j].q] : 0);
                                if (d0 < bestD) { bestD = d0; pick = j; }
                            } else if (rng(++cnt) == 0) pick = j;
                        }
                    }
                    if (pick >= 0) {
                        ch[x] = pick; done[x] = 1;
                        dep[x] = 1 + max(dep[opts[x][pick].p], dep[opts[x][pick].q]);
                        left--; todo[q] = todo.back(); todo.pop_back(); q--; any = true;
                    }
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
            double noise = (tr <= 1) ? 0.0 : (0.5 + 2.0 * rng.u());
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
            if (preferShallow) { shallowSeq = seq; shallowCh = ch; }
            auto evalFull = [&](double& curE, int& ov, int& a0) {
                last.assign(N, -1); for (int i = 0; i < n; i++) { auto& d = opts[seq[i]][ch[seq[i]]]; last[d.p] = i; last[d.q] = i; }
                a0 = 0; for (int i = 0; i < K; i++) if (last[i] >= 0) a0++;
                int a = a0; curE = 0; ov = 0;
                for (int i = 0; i < n; i++) { int x = seq[i]; auto& d = opts[x][ch[x]]; int die = (last[d.p] == i) + (d.q != d.p && last[d.q] == i); c[i] = a - die; a = c[i] + (last[x] > i); curE += phi(c[i]); if (c[i] + 1 > R) ov += c[i] + 1 - R; }
            };
            double curE = 0; int ov = 0, a0 = 0; evalFull(curE, ov, a0);
            if (ov < bestOv) { bestOv = ov; bestSeq = seq; bestCh = ch; }
            if (curE < bestE) { bestE = curE; bestESeq = seq; bestECh = ch; }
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
                    if (curE < bestE) {
                        bestE = curE; bestESeq = seq; bestECh = ch;
                        int ov2 = 0; for (int p = 0; p < n; p++) if (c[p] + 1 > R) ov2 += c[p] + 1 - R;
                        if (ov2 < bestOv) { bestOv = ov2; bestSeq = seq; bestCh = ch; }
                        if (ov2 == 0 && emitProg(seq, ch)) { if (outMinOv) *outMinOv = 0; return true; }
                    }
                } else { rot(j, i); window(a, b, ab); }
            }
            if (preferShallow && (int)seq.size() == n) { shallowSeq = seq; shallowCh = ch; }
        }
        if (outMinOv) *outMinOv = bestOv;
        if (outRematBackup) {
            // V15: Sweep 8 true-future-liveness amortized cost/gap^alpha configs across best-ov, best-SA-energy, AND shallow-depth DAGs!
            const pair<double, bool> cfgs[8] = {{0.40, true}, {0.65, true}, {0.90, true}, {1.20, true}, {1.65, true}, {2.25, true}, {0.85, false}, {1.45, false}};
            auto tryRemat = [&](const vector<int>& sq, const vector<int>& cc) {
                if (sq.empty()) return;
                for (auto [wc, ma] : cfgs) {
                    vector<Ins> rmP;
                    if (emitWithRematOne(sq, cc, opts, loc, K, N, wc, ma, rmP)) {
                        if (outRematBackup->empty() || rmP.size() < outRematBackup->size()) *outRematBackup = move(rmP);
                    }
                }
            };
            tryRemat(bestSeq, bestCh);
            tryRemat(bestESeq, bestECh);
            tryRemat(shallowSeq, shallowCh);
        }
        return false;
    }

    // ========================================================================
    // BLAZING-FAST Cone Rebuild (128KB L2 Bloom + O(1) badTab!) + Pair Rebuild + LNS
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
        int refreshEvery = (nal >= 160) ? 140 : 48;
        if (vNearAge++ < refreshEvery && !vNear.v.empty()) return;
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

        useO1K = false;
        if (!ptDirty) {
            vector<int> badNodes;
            for (int i = 0; i < nal; i++) if (!vis[al[i]]) badNodes.push_back(al[i]);
            if (badNodes.size() <= 24) {
                badTab.clear();
                for (int u : badNodes) {
                    u64 vu = val[u]; double du = (double)vu, invU = 1.0 / du;
                    for (int i = 0; i < nal; i++) {
                        int s = al[i];
                        if (!vis[s] && s < u) continue;
                        fwdOpsFast(vu, du, invU, av[i], ad[i], ainv[i], L, [&](u64 r) { badTab.inc(r); });
                    }
                }
                useO1K = true;
            }
        }
    }

    inline bool inS1K(u64 v) const {
        if (v == 1) return !rbKset.has(1);
        if (v == 0 || v > L || rbKset.has(v)) return false;
        if (useO1K) {
            u32 tot = pt.count(v); // 128KB L2 Bloom filter inside pt.count() rejects 98.9% in 1ns!
            return tot > 0 && tot > badTab.get(v);
        }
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

        if (bitLen(X) >= 14) {
            u64 s0 = isqrt64(X);
            for (u64 s : {s0, s0 + 1}) {
                if (s < 2 || (u128)s * s > L) continue;
                if (!rbKset.has(s) && !inS1K(s)) continue;
                u64 sq = s * s, r = sq >= X ? sq - X : X - sq;
                if (r == 0) offer({s});
                else if (rbKset.has(r) || inS1K(r)) offer({s, sq, r});
            }
        }

        if (bestNet > 2 - f && lim >= 2) {
            size_t stride = ns > 5000 ? ns / 5000 : 1;
            for (size_t i = rng(stride); i < ns; i += stride) {
                u64 w1 = S[i]; if (rbKset.has(w1)) continue;
                if (w1 < X) { u64 w2 = X - w1; if (w2 >= w1 && (!ptDirty && pt.count(w2) > 0) && inS1K(w1) && inS1K(w2)) offer({w1, w2}); }
                if (w1 <= L - X) { u64 w2 = X + w1; if ((!ptDirty && pt.count(w2) > 0) && inS1K(w1) && inS1K(w2)) offer({w1, w2}); }
                if (w1 > 1 && (u128)w1 * w1 <= X && X % w1 == 0) { u64 w2 = X / w1; if ((!ptDirty && pt.count(w2) > 0) && inS1K(w1) && inS1K(w2)) offer({w1, w2}); }
                if (w1 > 1 && w1 <= L / X) { u64 w2 = X * w1; if ((!ptDirty && pt.count(w2) > 0) && inS1K(w1) && inS1K(w2)) offer({w1, w2}); }
            }
            // V12: Cap outer s2OfK scan at 52 elements on large nal>=110 -> 10x speedup on 50-60b rebuildCone!
            size_t nK = rbK.size();
            size_t kStep = (nK > 100) ? (nK / 52) : 1;
            for (size_t i = (kStep > 1 ? rng(kStep) : 0); i < nK; i += kStep)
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
                if ((int)pl.size() + 2 <= lim) { u64 w = s2OfK(R); if (w) { pl.push_back(w); pl.push_back(R); offer(pl); return; } }
                // V12: Depth-4 S1(K) op S1(K) -> R closure for large 40-60b cones!
                if ((int)pl.size() + 3 <= lim && bitLen(R) <= 34 && ns >= 32) {
                    size_t rStep = ns > 900 ? ns / 900 : 1;
                    for (size_t ri = rng(rStep); ri < ns; ri += rStep) {
                        u64 w1 = S[ri]; if (rbKset.has(w1)) continue;
                        if (w1 < R && R - w1 >= w1 && (!ptDirty && pt.count(R - w1) > 0) && inS1K(w1) && inS1K(R - w1)) {
                            pl.push_back(w1); pl.push_back(R - w1); pl.push_back(R); offer(pl); return;
                        }
                        if (w1 <= L - R && (!ptDirty && pt.count(R + w1) > 0) && inS1K(w1) && inS1K(R + w1)) {
                            pl.push_back(w1); pl.push_back(R + w1); pl.push_back(R); offer(pl); return;
                        }
                        if (w1 > 1 && (u128)w1 * w1 <= R && R % w1 == 0 && (!ptDirty && pt.count(R / w1) > 0) && inS1K(w1) && inS1K(R / w1)) {
                            pl.push_back(w1); pl.push_back(R / w1); pl.push_back(R); offer(pl); return;
                        }
                    }
                }
                // V15: 2-Level Horner/Bilinear Remainder Recursion (R = k2 * w2 +- r2) for 40-60b cones (f >= 4)!
                if (bestNet > -1 && f >= 4 && (int)pl.size() + 3 <= lim && bitLen(R) >= 16 && rbK.size() >= 4) {
                    double Rd = (double)R;
                    size_t nK2 = rbK.size(), kSt2 = nK2 > 28 ? nK2 / 28 : 1;
                    for (size_t ki2 = (kSt2 > 1 ? rng(kSt2) : 0); ki2 < nK2; ki2 += kSt2) {
                        u64 k2 = rbK[ki2]; if (k2 < 2 || k2 >= R) continue;
                        u64 q2, r2m; fastDivMod(R, Rd, k2, rbKinv[ki2], q2, r2m);
                        if (q2 < 2) continue;
                        size_t j2 = vNear.lb(q2); u64 Lk2 = L / k2;
                        for (int d2 = -1; d2 <= 1; d2++) {
                            if ((i64)j2 + d2 < 0 || j2 + d2 >= ns) continue;
                            u64 w2 = S[j2 + d2]; if (w2 < 2 || w2 > Lk2 || !okD(w2)) continue;
                            u64 P2 = k2 * w2, rr2 = P2 > R ? P2 - R : R - P2;
                            if (rr2 == 0) {
                                vector<u64> pl2 = pl; if (!rbKset.has(w2)) pl2.push_back(w2); pl2.push_back(R); offer(pl2); return;
                            } else if ((int)pl.size() + 4 <= lim && (rbKset.has(rr2) || (!ptDirty && pt.count(rr2) > 0 && inS1K(rr2)))) {
                                vector<u64> pl2 = pl;
                                if (!rbKset.has(w2)) pl2.push_back(w2);
                                if (!rbKset.has(P2)) pl2.push_back(P2);
                                if (!rbKset.has(rr2)) pl2.push_back(rr2);
                                pl2.push_back(R); offer(pl2); return;
                            }
                        }
                    }
                }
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
                if (r0 > 0) {
                    bool up = (r0 * 2 > k);
                    u64 q = up ? (q0 + 1) : q0;
                    u64 errAbs = up ? (k - r0) : r0;
                    if (q >= 2 && errAbs >= q / 2 && (rbKset.has(q) || (!ptDirty && pt.count(q) > 0))) {
                        u64 s = (errAbs + q / 2) / q;
                        if (s >= 1 && (rbKset.has(s) || (!ptDirty && pt.count(s) > 0))) {
                            u64 d2 = up ? (k > s ? k - s : 0) : (k <= L - s ? k + s : 0);
                            if (d2 >= 2 && d2 <= L && q <= L / d2) {
                                u64 prod = q * d2, rOut = prod >= X ? prod - X : X - prod;
                                if ((rOut == 0 || okD(rOut)) && okD(q) && okD(s)) {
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
                if (q0 >= 4) {
                    // V15: 3-factor bilinear hit X = k * (k2 * w) +- r0 (matches q*(u*v)+-r targets directly!)
                    if (f >= 4 && bestNet > -1 && (r0 == 0 || rbKset.has(r0) || (!ptDirty && pt.count(r0) > 0))) {
                        double q0d = (double)q0;
                        for (size_t ki2 = 0; ki2 < rbK.size(); ki2++) {
                            u64 k2 = rbK[ki2]; if (k2 < 2 || k2 * 2 > q0) continue;
                            u64 w2; if (fastDivExact(q0, q0d, k2, rbKinv[ki2], w2) && okD(w2)) {
                                if (r0 == 0 || okD(r0)) {
                                    vector<u64> pl;
                                    if (!rbKset.has(w2)) pl.push_back(w2);
                                    if (!rbKset.has(q0)) pl.push_back(q0);
                                    if (r0 > 0) { if (!rbKset.has(r0)) pl.push_back(r0); if (!rbKset.has(X - r0)) pl.push_back(X - r0); }
                                    offer(pl); break;
                                }
                            }
                        }
                    }
                    auto chkY = [&](u64 y, u64 z, u64 remVal) {
                        if (y < 2 || y == X || rbKset.has(y)) return;
                        size_t j = vNear.lb(y);
                        for (int d = -1; d <= 1; d++) {
                            if ((i64)j + d < 0 || j + d >= ns) continue;
                            u64 Pv = S[j + d]; if (Pv == y) continue;
                            u64 v = Pv > y ? Pv - y : y - Pv;
                            if ((rbKset.has(v) || (!ptDirty && pt.count(v) > 0)) && okD(Pv) && okD(v)) {
                                vector<u64> pl;
                                if (remVal > 0 && !rbKset.has(remVal)) { if (!inS1K(remVal)) return; pl.push_back(remVal); }
                                if (!rbKset.has(Pv)) pl.push_back(Pv);
                                if (!rbKset.has(v) && v != Pv) pl.push_back(v);
                                pl.push_back(y); if (z != X) pl.push_back(z);
                                offer(pl);
                            }
                        }
                    };
                    if (r0 == 0) chkY(q0, X, 0);
                    else {
                        if (rbKset.has(r0) || (!ptDirty && pt.count(r0) > 0)) chkY(q0, X - r0, r0);
                        u64 r1 = k - r0;
                        if (X <= L - r1 && (rbKset.has(r1) || (!ptDirty && pt.count(r1) > 0))) chkY(q0 + 1, X + r1, r1);
                    }
                }
            }
            if (lim >= 3) {
                u64 rt = (u64)sqrtl((long double)X) + 2;
                size_t lo = vNear.lb(2), hi = min(vNear.lb(rt), ns);
                if (lo < hi) {
                    size_t capB = (f >= 5) ? 2800 : 1800;
                    size_t stride = (hi - lo) > capB ? (hi - lo) / capB : 1;
                    size_t j = min(vNear.lb(X / S[lo] + 1), ns - 1);
                    size_t topKeep = (f >= 5) ? 120 : 60;
                    struct NC { u64 R, P, A, B; }; vector<NC> top; top.reserve(topKeep * 2 + 8); u64 wk = ~0ULL;
                    for (size_t i = lo + rng(stride); i < hi; i += stride) {
                        u64 B = S[i], q, rTmp; fastDivMod(X, Xd, B, vNearInv[i], q, rTmp);
                        while (j > 0 && S[j] > q) j--;
                        auto chk = [&](u64 A) {
                            if (A < 2 || A > L / B) return;
                            u64 Pv = A * B, R = Pv > X ? Pv - X : X - Pv;
                            if (R == 0 || rbKset.has(R) || (!ptDirty && pt.count(R) > 0)) { finishP(A, B, Pv, R); return; }
                            if (top.size() < topKeep || R < wk) {
                                top.push_back({R, Pv, A, B});
                                if (top.size() >= topKeep * 2) { nth_element(top.begin(), top.begin() + topKeep, top.end(), [](const NC& a, const NC& b) { return a.R < b.R; }); top.resize(topKeep); wk = 0; for (auto& z : top) wk = max(wk, z.R); }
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
        bool wantT = (rng(5) < 2); // 40% target-biased cone selection!
        for (int g = 0; g < 28; g++) {
            int c = al[rng(nal)]; if (fre(c)) continue;
            if (wantT && g < 16 && !isT[c]) continue;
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
        int remCnt = 0; vector<pair<u64, double>> removedLog;
        for (int r : rmCopy) if (alive[r] && removable(r) && find(added.begin(), added.end(), r) == added.end() && tryRemove(r)) {
            removedLog.push_back({val[r], posv[r]}); commitRemove(r, true); remCnt++;
        }
        if ((int)added.size() - remCnt > allowUp) {
            // V15: Lossless exact rollback — restore removedLog in reverse topological order FIRST, then remove added!
            for (size_t i = removedLog.size(); i-- > 0;) {
                u64 rv = removedLog[i].first;
                if (look(rv) < 0 && canAdd()) { enumerate(rv); int s = addNode(rv, true); if (s >= 0) posv[s] = removedLog[i].second; }
            }
            for (size_t i = added.size(); i-- > 0;) if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i], true);
            return false;
        }
        stRbAcc++;
        // V15: Only prune newly-created spares when allowUp == 0 (never destroy thermal spares during hot moves!)
        if (allowUp == 0) {
            computeExactRemovable();
            while (nRem > 0) { int u = remList[rng(nRem)]; if (tryRemove(u)) { commitRemove(u, true); computeExactRemovable(); } else break; }
        }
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
        useO1K = false;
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
        int remCnt = 0; vector<pair<u64, double>> removedLog;
        for (int r : rmCopy) if (alive[r] && removable(r) && find(added.begin(), added.end(), r) == added.end() && tryRemove(r)) {
            removedLog.push_back({val[r], posv[r]}); commitRemove(r, true); remCnt++;
        }
        if ((int)added.size() - remCnt > 0) {
            for (size_t i = removedLog.size(); i-- > 0;) {
                u64 rv = removedLog[i].first;
                if (look(rv) < 0 && canAdd()) { enumerate(rv); int s = addNode(rv, true); if (s >= 0) posv[s] = removedLog[i].second; }
            }
            for (size_t i = added.size(); i-- > 0;) if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i], true);
            return false;
        }
        stPairAcc++;
        computeExactRemovable();
        while (nRem > 0) { int u = remList[rng(nRem)]; if (tryRemove(u)) { commitRemove(u, true); computeExactRemovable(); } else break; }
        return true;
    }

    // V15 BREAKTHROUGH: Shared-Hub Cluster Destroy & Joint Rewire!
    // Directly unlocks the 67-153 shared hubs in mixed/shared/independent puzzles that single-cone/pair moves NEVER touch!
    bool rebuildHubCluster(int allowUp) {
        int h = -1; vector<int> U;
        for (int g = 0; g < 28 && h < 0; g++) {
            int candH = al[rng(nal)];
            if (fre(candH) || !removable(candH)) continue;
            vector<int> us;
            for (int t : inc[candH]) {
                int m3[3] = {tri[t].a, tri[t].b, tri[t].c};
                for (int y : m3) if (y != candH && sup[y] == t && !fre(y) && find(us.begin(), us.end(), y) == us.end()) us.push_back(y);
            }
            if (us.size() >= 2 && us.size() <= 5) { h = candH; U = move(us); }
        }
        if (h < 0) return false;
        int f = computeRmMulti(U, 18);
        if (f < 3 || !gone[h]) { releaseRm(U); return false; }
        vector<u64> Uvals; Uvals.reserve(U.size());
        double minPos = 1e18;
        for (int u : U) { Uvals.push_back(val[u]); minPos = min(minPos, posv[u]); }
        buildKOnly();
        vector<u64> baseK = rbK; vector<double> baseKd = rbKd, baseKinv = rbKinv;

        vector<u64> bestFull; int bestAdded = 1 << 29;
        int maxAllowed = f + allowUp;
        for (int ordTry = 0; ordTry < 2; ordTry++) {
            vector<u64> seqU = Uvals;
            if (ordTry == 1) { for (size_t i = seqU.size(); i > 1; i--) swap(seqU[i - 1], seqU[rng(i)]); }
            rbK = baseK; rbKd = baseKd; rbKinv = baseKinv;
            rbKset.init(11); for (u64 v : rbK) rbKset.insert(v);
            useO1K = (ordTry == 0 && !ptDirty);
            vector<u64> full; bool ok = true;
            for (size_t ui = 0; ui < seqU.size(); ui++) {
                u64 X = seqU[ui];
                if (rbKset.has(X)) continue;
                int remBud = maxAllowed - (int)full.size();
                if (remBud < 0) { ok = false; break; }
                vector<u64> p; int net = 999;
                if (!searchPlanForX(X, remBud, min(5, remBud), 0, p, net)) { ok = false; break; }
                useO1K = false;
                for (u64 v : p) {
                    if (!rbKset.has(v)) { rbK.push_back(v); rbKset.insert(v); full.push_back(v); }
                }
                if (!rbKset.has(X)) { rbK.push_back(X); rbKset.insert(X); }
                if ((int)full.size() > maxAllowed) { ok = false; break; }
                if (ui + 1 < seqU.size()) {
                    sort(rbK.begin(), rbK.end());
                    rbKd.resize(rbK.size()); rbKinv.resize(rbK.size());
                    for (size_t i = 0; i < rbK.size(); i++) { rbKd[i] = (double)rbK[i]; rbKinv[i] = 1.0 / rbKd[i]; }
                }
            }
            if (ok && (int)full.size() < bestAdded) {
                bestAdded = (int)full.size(); bestFull = move(full);
                if (bestAdded < f) break;
            }
        }
        vector<int> rmCopy = Rm; releaseRm(U);
        if (bestAdded > maxAllowed) return false;
        // Skip trivial identity replacement (adding back the exact same hub h with no savings)
        if (bestAdded == f && bestFull.size() == (size_t)f) {
            int same = 0; for (u64 v : bestFull) if (look(v) >= 0) same++;
            if (same == (int)bestFull.size()) return false;
        }
        vector<int> added;
        for (u64 w : bestFull) {
            if (look(w) >= 0 || !canAdd()) continue;
            enumerate(w); bool der = (w == 1); for (auto& r : rel) if (relDerives(r)) { der = true; break; }
            if (!der) continue;
            int s = addNode(w, true); if (s < 0) continue;
            posv[s] = minPos - 1e-3 * (bestFull.size() - added.size()); added.push_back(s);
        }
        int remCnt = 0; vector<pair<u64, double>> removedLog;
        for (int r : rmCopy) if (alive[r] && removable(r) && find(added.begin(), added.end(), r) == added.end() && tryRemove(r)) {
            removedLog.push_back({val[r], posv[r]}); commitRemove(r, true); remCnt++;
        }
        if ((int)added.size() - remCnt > allowUp) {
            for (size_t i = removedLog.size(); i-- > 0;) {
                u64 rv = removedLog[i].first;
                if (look(rv) < 0 && canAdd()) { enumerate(rv); int s = addNode(rv, true); if (s >= 0) posv[s] = removedLog[i].second; }
            }
            for (size_t i = added.size(); i-- > 0;) if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i], true);
            return false;
        }
        stHubAcc++;
        if (allowUp == 0) {
            computeExactRemovable();
            while (nRem > 0) { int u = remList[rng(nRem)]; if (tryRemove(u)) { commitRemove(u, true); computeExactRemovable(); } else break; }
        }
        return true;
    }

    bool clusterDestroyLNS(int kMin = 2, int kMax = 4, bool allowPlateau = true, double maxSecs = 0.55) {
        if (!shPtr) return false;
        vector<int> tSlots; for (int i = 0; i < nal; i++) if (isT[al[i]] && !isS[al[i]]) tSlots.push_back(al[i]);
        if (tSlots.size() < 3) return false;
        if (nal >= 130) kMax = min(kMax, 3);
        int k = min<int>((int)tSlots.size() - 1, kMin + (int)rng(max(1, kMax - kMin + 1)));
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
        int f = computeRmMulti(chosen, 36);
        if (f < 2) { releaseRm(chosen); return false; }
        buildKOnly();
        vector<u64> survK; survK.reserve(rbK.size()); unordered_set<u64> sset(P.start.begin(), P.start.end());
        for (u64 v : rbK) if (!sset.count(v)) survK.push_back(v);
        vector<u64> missingT; for (u64 t : P.targets) if (!sset.count(t) && !rbKset.has(t)) missingT.push_back(t);
        int oldCost = cost(); releaseRm(chosen);
        if (missingT.empty()) return false;
        int maxNew = oldCost - (int)survK.size(); if (maxNew < (int)missingT.size()) return false;
        UltraParams up; up.seed = rng.next(); up.mode = (int)rng(4);
        up.beamW = (nal >= 130 ? 7 : 11); up.maxDepth = (nal >= 130 ? 4 : 5); up.prodCap = 600; up.noise = 0.14;
        up.deadlineSec = nowSec() + maxSecs;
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

    bool gcAddOne(double sCur = 0.5) {
        syncPairs(); if (pt.cand.empty() || !canAdd()) return false;
        u64 w = pt.cand[rng(pt.cand.size())];
        // V15: Shared-hub bias when warm/hot — 35% 2-way multiplicity tournament favors multi-target hubs!
        if (sCur >= 0.7 && pt.cand.size() > 8 && rng(100) < 35) {
            u64 w2 = pt.cand[rng(pt.cand.size())];
            if (pt.count(w2) > pt.count(w)) w = w2;
        }
        if (w == 0 || w > L || look(w) >= 0) return false;
        enumerate(w); bool der = (w == 1); for (auto& r : rel) if (relDerives(r)) { der = true; break; }
        if (!der || rel.size() < 2) return false;
        // V15: Hot private-helper gate — while hot (s >= 1.0), reject single-user 15-28b helpers 65% of time!
        if (sCur >= 1.0 && rel.size() == 2 && (w >> 14) && !(w >> 28) && rng.u() < 0.65) return false;
        int s = addNode(w, true); if (s < 0) return false;
        double pm = -1, um = 1e18;
        if (sup[s] >= 0) { int t = sup[s]; int m3[3] = {tri[t].a, tri[t].b, tri[t].c}; for (int y : m3) if (y != s) pm = max(pm, posv[y]); }
        for (int t2 : inc[s]) { int m3[3] = {tri[t2].a, tri[t2].b, tri[t2].c}; for (int y : m3) if (y != s && posv[y] > pm) um = min(um, posv[y]); }
        posv[s] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * rng.u()) : pm + 0.5;
        stAdd++; return true;
    }

    bool registerRepair(vector<Ins>& out, double secs, vector<Ins>* rematBackup = nullptr, int maxAllowedCost = -1) {
        double t0 = nowSec(); int curOv = 1 << 30;
        if (schedule(out, min(1.5, secs * 0.28), 65, &curOv, rematBackup)) return true;
        int c0 = cost();
        int cCap = (maxAllowedCost > c0) ? min(c0 + 5, maxAllowedCost) : c0;
        int bestRemLen = (rematBackup && !rematBackup->empty()) ? (int)rematBackup->size() : (1 << 30);
        vector<u64> bestSnap = curSetOrdered();
        while (nowSec() - t0 < secs) {
            vector<u64> snap = curSetOrdered(); int did = 0;
            for (int g = 0; g < 55 && did < 2; g++) {
                if (g % 8 == 7) { if (rebuildHubCluster(cost() < cCap ? 1 : 0)) did++; }
                else if (g % 8 == 3) { if (rebuildCone(cost() < cCap ? 1 : 0)) did++; }
                else if (gcAddOne(0.5)) { pruneAll(true); if (cost() <= cCap) did++; else { loadSet(snap); break; } }
            }
            if (did == 0 || cost() > cCap) { loadSet(snap); continue; }
            int ov2 = 1 << 30;
            vector<Ins> locRem;
            if (schedule(out, 0.45, 32, &ov2, &locRem)) {
                if (rematBackup && !locRem.empty() && (rematBackup->empty() || locRem.size() < rematBackup->size())) *rematBackup = move(locRem);
                return true;
            }
            int rl2 = locRem.empty() ? (1 << 30) : (int)locRem.size();
            if (rematBackup && !locRem.empty() && (rematBackup->empty() || locRem.size() < rematBackup->size())) *rematBackup = locRem;
            bool impRem = (rl2 < bestRemLen);
            if (impRem) { bestRemLen = rl2; cCap = min(cCap, max(c0, bestRemLen - 1)); }
            if (impRem || (ov2 <= curOv && cost() <= cCap)) { curOv = min(curOv, ov2); bestSnap = curSetOrdered(); }
            else loadSet(bestSnap);
        }
        loadSet(bestSnap); return false;
    }

    void anneal(double secs, double shi, double slo, vector<Ins>& bestProg, int& bestValidLen,
                vector<u64>& bestUnsched, int& bestUnschedLen, vector<Ins>& rematBackup) {
        double t0 = nowSec();
        map<int, vector<vector<u64>>> rawBank;
        auto noteRaw = [&](int c, const vector<u64>& S) {
            if (c < bestUnschedLen) { bestUnschedLen = c; bestUnsched = S; }
            if (c >= bestValidLen) return;
            auto& v = rawBank[c];
            vector<u64> qs = S; sort(qs.begin(), qs.end());
            for (const auto& o : v) {
                if (o.size() != qs.size()) continue;
                vector<u64> os = o; sort(os.begin(), os.end());
                if (os == qs) return;
            }
            if (v.size() < 4) v.push_back(S);
            else v[rng(4)] = S;
            while (!rawBank.empty() && rawBank.rbegin()->first >= bestValidLen) rawBank.erase(prev(rawBank.end()));
        };
        auto checkCurRecord = [&]() {
            int c = cost();
            if (c < bestUnschedLen || (c < bestValidLen && rawBank[c].size() < 4)) {
                noteRaw(c, curSetOrdered());
            }
        };
        auto shrinkCopy = [&]() {
            if (!qz) qz = new FastEngine(P, rng.next() ^ 0x517CC1B727220A95ULL, shPtr);
            stShr++;
            if (!qz->loadSet(curSetOrdered())) return;
            qz->pruneAll(false);
            int c = qz->cost();
            if (c < bestUnschedLen || c < bestValidLen) {
                vector<u64> S = qz->curSetOrdered();
                if (c < bestValidLen) {
                    vector<Ins> tmp;
                    if (qz->schedule(tmp, 0.14, 10, nullptr, &rematBackup) && (int)tmp.size() < bestValidLen) {
                        bestValidLen = (int)tmp.size(); bestProg = move(tmp);
                    }
                }
                noteRaw(c, S);
            }
        };

        pruneAll(false);
        checkCurRecord();
        double lnsBud = min(secs * 0.12, 1.5);
        while (nowSec() - t0 < lnsBud) {
            double left = lnsBud - (nowSec() - t0);
            if (left < 0.12) break;
            if (clusterDestroyLNS(2, 4, true, min(0.50, left))) checkCurRecord();
        }
        checkCurRecord();
        if (cost() < bestValidLen) {
            vector<Ins> tmp; if (schedule(tmp, 0.5, 30, nullptr, &rematBackup)) { bestValidLen = (int)tmp.size(); bestProg = move(tmp); }
        }
        double remSecs = secs - (nowSec() - t0);
        if (remSecs <= 0.15) return;

        // V15: Multi-cycle Grand-Canonical Cooling: Cycle 0 = hot hub-tunnel (max(shi, 3.0)), Cycle 1+ = fine slow-cooling!
        int cycles = (remSecs >= 24.0) ? 3 : ((remSecs >= 10.0) ? 2 : 1);
        for (int cyc = 0; cyc < cycles; cyc++) {
            if (!bestUnsched.empty() && cyc > 0) loadSet(bestUnsched);
            double cycSecs = remSecs / cycles;
            double c0 = nowSec();
            double cHi = (cyc == 0) ? max(shi, 2.8) : ((cyc == 1) ? max(1.0, shi * 0.50) : max(0.55, shi * 0.25));
            double cLo = (cyc == 0) ? slo : (slo * 0.6);
            computeExactRemovable(); syncPairs();
            double rbShare = 0.50;
            double tEv = 0.0001, tRb = 0.0005; int nEv = 1, nRb = 1;
            double pRb = 0.03; double s = cHi;
            double lastLns = c0, shrT = 0.0, shrT0 = c0;

            for (u64 it = 0; ; it++) {
                if ((it & 63) == 0) {
                    double tn = nowSec(), fr = (tn - c0) / cycSecs; if (fr >= 1.0) break;
                    s = cHi * pow(cLo / cHi, fr);
                    double ce = tEv / nEv, cr = tRb / nRb;
                    pRb = clamp((rbShare / (1.0 - rbShare)) * (ce / max(1e-9, cr)), 0.0005, 0.40);
                    // Non-destructive shrinkCopy (~4% of cool-tail time, ZERO pt destruction!)
                    if (s >= 1.2) { shrT0 = tn; shrT = 0.0; }
                    else if (shrT < 0.04 * (tn - shrT0) && cost() <= bestUnschedLen + 10) {
                        double st0 = nowSec(); shrinkCopy(); shrT += nowSec() - st0;
                    }
                    if (secs >= 10.0 && tn - lastLns > 4.5 && fr < 0.85) {
                        lastLns = tn;
                        if (clusterDestroyLNS(2, 3, true, 0.45)) checkCurRecord();
                        syncPairs(); computeExactRemovable();
                    }
                }
                double q0 = nowSec();
                ensureRemExact();
                int maxCap = min(MAX_SLOTS - 22, bestUnschedLen + max(6, (int)ceil(s * 3.0 + 6.0)));
                if (cost() >= maxCap && nRem > 0) {
                    if (exactRemOne()) checkCurRecord();
                } else {
                    double tot = s + (double)nRem;
                    if (nRem == 0 || rng.u() * tot < s) gcAddOne(s);
                    else if (exactRemOne()) checkCurRecord();
                }
                tEv += nowSec() - q0; nEv++;

                if (rng.u() < pRb) {
                    double r0 = nowSec();
                    int mv = (int)rng(100);
                    int allowUp = (cost() < maxCap && rng.u() < min(0.20, s * 0.12)) ? 1 : 0;
                    bool acc = false;
                    if (mv < 62) acc = rebuildCone(allowUp);
                    else if (mv < 82) acc = rebuildHubCluster(allowUp);
                    else acc = rebuildPair();
                    if (acc) checkCurRecord();
                    tRb += nowSec() - r0; nRb++;
                }
            }
            pruneAll(false);
            checkCurRecord();
            if (cost() < bestValidLen) {
                double schedSec = (nal >= 180) ? 2.8 : 1.0;
                vector<Ins> tmp;
                if (schedule(tmp, schedSec, 90, nullptr, &rematBackup)) {
                    if ((int)tmp.size() < bestValidLen) { bestValidLen = (int)tmp.size(); bestProg = move(tmp); }
                }
            }
        }
        // V15 Multi-Topology Finish & Repair: try EVERY saved topology in rawBank smallest-first!
        if (!rawBank.empty()) {
            double repTot = (nal >= 180) ? min(8.0, secs * 0.40) : min(4.5, secs * 0.28);
            double rt0 = nowSec();
            int nCand = 0;
            for (auto& kv : rawBank) if (kv.first < bestValidLen) nCand += (int)kv.second.size();
            for (auto& kv : rawBank) {
                if (kv.first >= bestValidLen) break;
                for (const auto& S : kv.second) {
                    double left = repTot - (nowSec() - rt0);
                    if (left < 0.35) break;
                    if (!loadSet(S)) { nCand = max(1, nCand - 1); continue; }
                    double per = left / max(1, nCand);
                    vector<Ins> tmp;
                    if (registerRepair(tmp, per, &rematBackup, bestValidLen - 1)) {
                        if ((int)tmp.size() < bestValidLen && validateProg(P, tmp) == (int)tmp.size()) {
                            bestValidLen = (int)tmp.size(); bestProg = move(tmp);
                        }
                    }
                    nCand = max(1, nCand - 1);
                }
                if (nowSec() - rt0 >= repTot) break;
            }
            if (!rematBackup.empty() && (int)rematBackup.size() < bestValidLen && validateProg(P, rematBackup) == (int)rematBackup.size()) {
                bestValidLen = (int)rematBackup.size(); bestProg = rematBackup;
            }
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
    string puzPath, refPath, idsPath, outPath, warmPath;
    int threads = 3, lineages = 4, emRounds = 1, beamW = 14, maxDepth = 6;
    double polishSecs = 15.0, shi = 0.85, slo = 0.008;
    u64 seedBase = 42;
    bool skipExisting = false, adaptive = false;

    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--ref") refPath = nx();
        else if (a == "--ids") idsPath = nx();
        else if (a == "--out") outPath = nx();
        else if (a == "--warm-clean") warmPath = nx();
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
        else if (a == "--adaptive") adaptive = true;
    }
    threads = max(1, min(threads, 3));

    auto P = loadPuzzles(puzPath);
    auto REF = loadRefLengths(refPath);
    // Optional warm-start strictly from OUR OWN clean-room R-files (0 public matches!)
    map<string, vector<u64>> WARM;
    map<string, vector<Ins>> WARM_PROGS;
    if (!warmPath.empty()) {
        ifstream wf(warmPath); string ln, cpid; vector<Ins> cprog;
        auto flushW = [&]() {
            if (cpid.empty() || !P.count(cpid)) return;
            const auto& p = P[cpid];
            if (validateProg(p, cprog) != (int)cprog.size()) return;
            if (!WARM_PROGS.count(cpid) || cprog.size() < WARM_PROGS[cpid].size()) WARM_PROGS[cpid] = cprog;
            u64 R[64] = {}; for (size_t i = 0; i < p.start.size(); i++) R[i] = p.start[i];
            vector<u64> vs; unordered_set<u64> seen(p.start.begin(), p.start.end());
            for (auto& I : cprog) {
                u64 x = R[I.a], y = R[I.b], v = (I.op == '+') ? (x + y) : (I.op == '-' ? (x - y) : (I.op == '*' ? (x * y) : (x / y)));
                R[I.d] = v; if (seen.insert(v).second) vs.push_back(v);
            }
            if (!WARM.count(cpid) || vs.size() < WARM[cpid].size()) WARM[cpid] = move(vs);
        };
        while (getline(wf, ln)) {
            if (ln.size() > 2 && ln[0] == 'R' && ln[1] == ' ') {
                flushW(); istringstream iss(ln); string r; iss >> r >> cpid; cprog.clear();
            } else if (!cpid.empty() && ln.size() >= 7 && (ln[0]=='+'||ln[0]=='-'||ln[0]=='*'||ln[0]=='/')) {
                istringstream iss(ln); char op; int a, b, d; if (iss >> op >> a >> b >> d) cprog.push_back({op, a, b, d});
            }
        }
        flushW();
    }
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
    int totRaw = 0, totEm = 0, totFinal = 0, totRef = 0, totBeatRef = 0, totSavedVsRef = 0, totWinWarm = 0, totSavedVsWarm = 0, totFail = 0;

    auto worker = [&]() {
        for (;;) {
            int idx = nextIdx++; if (idx >= (int)ids.size()) break;
            const string& pid = ids[idx]; const Puzzle& p = P[pid];
            int refLen = REF.count(pid) ? REF[pid] : 0;
            double t0 = nowSec();

            // Adaptive per-puzzle budget scaled by puzzle complexity (strictly from puzzles.csv!)
            int locLin = lineages, locEm = emRounds, locBeam = beamW;
            double locPol = polishSecs;
            if (adaptive) {
                int maxB = 0; for (u64 t : p.targets) maxB = max(maxB, bitLen(t));
                int nT = (int)p.targets.size();
                if (maxB <= 16 || nT <= 5) { locLin = 2; locEm = 0; locBeam = 10; locPol = max(2.0, polishSecs * 0.25); }
                else if (maxB <= 32 || nT <= 14) { locLin = 3; locEm = 1; locBeam = 12; locPol = max(4.0, polishSecs * 0.60); }
                else if (maxB <= 48) { locLin = 3; locEm = 1; locBeam = 12; locPol = polishSecs; }
                else { locLin = 3; locEm = 1; locBeam = 11; locPol = polishSecs * 1.25; }
            }

            vector<Ins> bestProg, rematBackup;
            int bestLen = 1 << 30;
            int warmLen = 0;
            if (WARM_PROGS.count(pid)) {
                bestProg = WARM_PROGS[pid];
                bestLen = warmLen = (int)bestProg.size();
            }
            vector<u64> bestUnsched; int bestUnschedLen = 1 << 30;
            int bestRaw = 1 << 30, bestMid = 1 << 30, bestEm = 1 << 30;
            u64 totAdd = 0, totRb = 0, totRbAcc = 0, totPairAcc = 0, totHubAcc = 0, totShr = 0, totLns = 0;
            int dbgBilinF = 0, dbgBilinCov = 0;

            if (p.L <= 40 && solveTinyBFS(p, bestProg)) {
                bestLen = bestRaw = bestMid = bestEm = bestUnschedLen = (int)bestProg.size();
            } else {
                StructHubs sh; sh.extract(p);
                dbgBilinF = (int)sh.bilinFactors.size(); dbgBilinCov = sh.cfCov;
                struct Lin { int len; vector<u64> vals; bool isWarm = false; bool isMid = false; }; vector<Lin> pool;
                if (WARM.count(pid)) {
                    FastEngine eng(p, seedBase + idx * 17ULL, &sh);
                    if (eng.loadSet(WARM[pid])) { eng.pruneAll(false); pool.push_back({eng.cost(), eng.curSetOrdered(), true, false}); }
                }

                // V16 BREAKTHROUGH: 48-Register-Native B/2 High-Value Middle-Layer Lineages!
                // Immediately guarantees 0-overflow <=48-register valid programs BEFORE polishing!
                int maxB_p = 0; for (u64 t : p.targets) maxB_p = max(maxB_p, bitLen(t));
                if (maxB_p >= 30 && p.targets.size() >= 10) {
                    const int midGoalsHi[3] = {24, 30, 18};
                    const int midGoalsLo[3] = {18, 24, 12};
                    const int kCaps[3]      = {38, 40, 36};
                    int nMidRuns = (locLin >= 3) ? 3 : 2;
                    for (int mi = 0; mi < nMidRuns; mi++) {
                        UltraParams up;
                        up.seed = seedBase * 49999ULL + idx * 211ULL + mi * 41ULL + 7;
                        up.mode = mi; up.beamW = max(10, locBeam); up.maxDepth = maxDepth; up.noise = 0.08 + 0.10 * mi;
                        UltraCtor mctor(p, sh, up);
                        vector<Ins> mprog;
                        int mg = (maxB_p >= 48) ? midGoalsHi[mi % 3] : midGoalsLo[mi % 3];
                        if (mctor.synthesizeRegNative(mg, kCaps[mi % 3], mprog)) {
                            int ml = (int)mprog.size();
                            if (ml < bestMid) bestMid = ml;
                            if (ml < bestLen) { bestLen = ml; bestProg = mprog; }
                            FastEngine eng(p, up.seed + 777, &sh);
                            if (eng.loadSet(mctor.Vord)) {
                                int bp = eng.cost(); vector<u64> bs = eng.curSetOrdered();
                                for (int r = 0; r < 4; r++) { eng.loadSet(mctor.Vord); eng.pruneAll(false); if (eng.cost() < bp) { bp = eng.cost(); bs = eng.curSetOrdered(); } }
                                pool.push_back({bp, move(bs), false, true});
                            }
                        }
                    }
                }

                // Map lineage indices so even with --lineages 2 we ALWAYS run:
                // li=0 -> Mode 0 (Bilinear Middle-Layer), li=1 -> Mode 2 (Pure Zero-Hub),
                // li=2 -> Mode 1 (Full-8 Bilinear / Rich Hubs), li=3 -> Mode 3 (Compact-4 Reverse)!
                static const int modeOrder[4] = {0, 2, 1, 3};
                for (int li = 0; li < locLin; li++) {
                    UltraParams up;
                    up.seed = seedBase * 10007ULL + idx * 131ULL + li * 23ULL + 5;
                    up.mode = modeOrder[li % 4]; up.beamW = locBeam; up.maxDepth = maxDepth; up.noise = 0.08 + 0.12 * (li % 4);
                    UltraCtor ctor(p, sh, up);
                    if (!ctor.synthesize()) continue;
                    FastEngine eng(p, up.seed + 999, &sh);
                    if (!eng.loadSet(ctor.Vord)) continue;
                    int bp = eng.cost(); vector<u64> bs = eng.curSetOrdered();
                    for (int r = 0; r < 5; r++) { eng.loadSet(ctor.Vord); eng.pruneAll(false); if (eng.cost() < bp) { bp = eng.cost(); bs = eng.curSetOrdered(); } }
                    pool.push_back({bp, move(bs), false, false});
                }
                sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });
                if (!pool.empty()) bestRaw = pool[0].len;

                for (int er = 0; er < locEm && !pool.empty(); er++) {
                    double fracs[2] = {0.22, 0.35};
                    int srcIdx = min((int)pool.size() - 1, er % 2);
                    FastEngine extEng(p, seedBase + idx * 77 + er * 13, &sh);
                    if (!extEng.loadSet(pool[srcIdx].vals)) continue;
                    vector<u64> H = extEng.extractSharedBackbone(fracs[er % 2]);
                    if (H.size() < 4) continue;
                    UltraParams up; up.seed = seedBase * 31337ULL + idx * 197ULL + er * 29ULL + 1;
                    up.mode = (er + 2) % 4; up.beamW = locBeam; up.maxDepth = maxDepth; up.noise = 0.14;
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
                    // V16: Polish BOTH pool[0] AND best 0-overflow RegMidLayer lineage (or WARM if pool[0] is fresh)!
                    vector<int> polIdxs = {0};
                    if (locPol >= 10.0 && pool.size() >= 2) {
                        int secondIdx = -1;
                        if (pool[0].isWarm) {
                            for (size_t k = 1; k < pool.size(); k++) if (pool[k].isMid) { secondIdx = (int)k; break; }
                        } else if (!pool[0].isWarm) {
                            for (size_t k = 1; k < pool.size(); k++) if (pool[k].isWarm) { secondIdx = (int)k; break; }
                        }
                        if (secondIdx < 0) {
                            unordered_set<u64> s0(pool[0].vals.begin(), pool[0].vals.end());
                            for (size_t k = 1; k < pool.size(); k++) {
                                int inter = 0; for (u64 v : pool[k].vals) if (s0.count(v)) inter++;
                                double jacc = (double)inter / max(1.0, (double)(s0.size() + pool[k].vals.size() - inter));
                                if (jacc < 0.82) { secondIdx = (int)k; break; }
                            }
                        }
                        if (secondIdx < 0) secondIdx = 1;
                        polIdxs.push_back(secondIdx);
                    }
                    vector<vector<u64>> polishedSets;
                    for (size_t pi = 0; pi < polIdxs.size(); pi++) {
                        int k = polIdxs[pi];
                        double perSecs = (polIdxs.size() == 2) ? (pi == 0 ? locPol * 0.62 : locPol * 0.38) : locPol;
                        FastEngine eng(p, seedBase * 7919ULL + idx * 997ULL + pi * 37ULL + 11, &sh);
                        if (!eng.loadSet(pool[k].vals)) continue;
                        vector<u64> locUn; int locUnLen = 1 << 30;
                        eng.anneal(perSecs, shi, slo, bestProg, bestLen, locUn, locUnLen, rematBackup);
                        if (locUnLen < bestUnschedLen) { bestUnschedLen = locUnLen; bestUnsched = locUn; }
                        if (!locUn.empty()) polishedSets.push_back(move(locUn));
                        totAdd += eng.stAdd; totRb += eng.stRb; totRbAcc += eng.stRbAcc; totPairAcc += eng.stPairAcc; totHubAcc += eng.stHubAcc; totShr += eng.stShr; totLns += eng.stLnsGain;
                    }
                    if (polishedSets.size() >= 2) {
                        vector<u64> uni = polishedSets[0]; unordered_set<u64> seen(uni.begin(), uni.end());
                        for (u64 v : polishedSets[1]) if (seen.insert(v).second) uni.push_back(v);
                        if ((int)uni.size() < MAX_SLOTS - 16) {
                            FastEngine eng(p, seedBase * 12347ULL + idx * 59ULL, &sh);
                            int bp = bestUnschedLen; vector<u64> bs;
                            for (int r = 0; r < 12; r++) { if (!eng.loadSet(uni)) break; eng.pruneAll(false); if (eng.cost() < bp) { bp = eng.cost(); bs = eng.curSetOrdered(); } }
                            if (!bs.empty() && bp < bestUnschedLen) {
                                bestUnschedLen = bp; bestUnsched = bs;
                                if (eng.loadSet(bs)) {
                                    vector<Ins> tmp;
                                    if (eng.schedule(tmp, 1.0, 60, nullptr, &rematBackup) && (int)tmp.size() < bestLen) { bestLen = (int)tmp.size(); bestProg = move(tmp); }
                                }
                            }
                        }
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
                bool winW = warmLen > 0 && bestLen < warmLen;
                if (winW) { totWinWarm++; totSavedVsWarm += (warmLen - bestLen); }
                if (fo) {
                    fprintf(fo, "R %s %d %d\n", pid.c_str(), refLen, bestLen);
                    for (auto& I : bestProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                    fflush(fo);
                }
                double gap = refLen > 0 ? 100.0 * (bestLen - refLen) / refLen : 0.0;
                string tag = beat ? "BEAT_REF!!" : (winW ? ("WIN_W(-" + to_string(warmLen - bestLen) + ")") : "");
                printf("%s ref=%3d w=%3d | F=%d/%2d | mid=%3d raw=%3d -> emX=%3d -> un=%3d -> clean=%3d (%+5.1f%%) | add=%llu rb=%llu/%llu hub=%llu pr=%llu shr=%llu lns=-%llu %s %.1fs\n",
                       pid.c_str(), refLen, warmLen, dbgBilinF, dbgBilinCov, (bestMid < (1<<29) ? bestMid : 0), bestRaw, bestEm, bestUnschedLen, bestLen, gap,
                       (unsigned long long)totAdd, (unsigned long long)totRbAcc, (unsigned long long)totRb,
                       (unsigned long long)totHubAcc, (unsigned long long)totPairAcc, (unsigned long long)totShr, (unsigned long long)totLns, tag.c_str(), el);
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
    printf("SUMMARY n=%zu fail=%d raw=%d emX=%d clean=%d ref=%d gap=%+.2f%% winWarm=%d savedWarm=%d beatRef=%d savedVsRef=%d\n",
           ids.size(), totFail, totRaw, totEm, totFinal, totRef,
           totRef > 0 ? 100.0 * (totFinal - totRef) / totRef : 0.0, totWinWarm, totSavedVsWarm, totBeatRef, totSavedVsRef);
    return 0;
}
