// clean_v2.cpp — 100% Clean-Room From-Scratch Santa 2026 Solver (V2: UltraCtor + FastAnneal)
// - Original Small-Integer Cost Table (1..65536 O(1) closure) + Multi-Scale Quotient/Product Backward Beam
// - Original Shared High-Value Middle-Layer Hub Voting + Hidden-Base/GCD/Shift-GCD Structural Seeding
// - Original Bitset-Exact Removable-Set Grand-Canonical Annealer + Flat Hash PairTable + Deep Near-Miss/Horner Rebuild
// - Cone-Greedy + Window-SA 48-Register Scheduler + Register-Pressure Repair Walk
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
    inline u64 next() {
        u64 x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (next() >> 11) * 0x1.0p-53; }
};

static inline u64 mix64(u64 x) {
    x ^= x >> 31;
    x *= 0x7fb5d329728ea185ULL;
    x ^= x >> 27;
    x *= 0x81dadef4bc2dd44dULL;
    x ^= x >> 33;
    return x;
}
static inline double nowSec() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
static inline int bitLen(u64 x) { return x ? 64 - __builtin_clzll(x) : 0; }
static inline double log2d(u64 x) { return x <= 1 ? 0.0 : log2((double)x); }

struct Puzzle {
    string id;
    vector<u64> start;
    vector<u64> targets;
    u64 L = 0;
    int regs = 48;
};

struct Ins {
    char op;
    int a, b, d;
};

static int validateProg(const Puzzle& P, const vector<Ins>& prog) {
    if (prog.size() > 4096) return -1;
    u64 R[64];
    bool def[64] = {};
    int nR = P.regs;
    for (size_t i = 0; i < P.start.size() && (int)i < nR; i++) {
        R[i] = P.start[i];
        def[i] = true;
    }
    unordered_set<u64> need(P.targets.begin(), P.targets.end());
    for (u64 s : P.start) need.erase(s);
    for (const Ins& I : prog) {
        if (I.a < 0 || I.a >= nR || I.b < 0 || I.b >= nR || I.d < 0 || I.d >= nR) return -1;
        if (!def[I.a] || !def[I.b]) return -1;
        u64 x = R[I.a], y = R[I.b], v = 0;
        if (I.op == '+') {
            u128 s = (u128)x + y; if (s > P.L) return -1; v = (u64)s;
        } else if (I.op == '-') {
            if (x <= y) return -1; v = x - y;
        } else if (I.op == '*') {
            u128 s = (u128)x * y; if (s > P.L) return -1; v = (u64)s;
        } else if (I.op == '/') {
            if (y == 0 || x % y != 0) return -1; v = x / y;
        } else return -1;
        if (v == 0 || v > P.L) return -1;
        R[I.d] = v; def[I.d] = true; need.erase(v);
    }
    return need.empty() ? (int)prog.size() : -1;
}

template <class F>
static inline void invOps(u64 y, u64 d, u64 L, F f) {
    if (y > d) f(y - d, 0);
    else if (d > y) f(d - y, 1);
    if (y <= L - d) f(y + d, 2);
    if (d > 1) {
        if (y % d == 0 && y / d > 1) f(y / d, 3);
        if (d > y && d % y == 0) f(d / y, 4);
        if (y <= L / d) f(y * d, 5);
    }
}

template <class F>
static inline void fwdOps(u64 a, u64 b, u64 L, F f) {
    if (a <= L - b) f(a + b);
    if (a > b) f(a - b);
    else if (b > a) f(b - a);
    if (a > 1 && b > 1) {
        if (a <= L / b) f(a * b);
        if (a > b) { if (a % b == 0) f(a / b); }
        else if (b > a) { if (b % a == 0) f(b / a); }
    }
}

struct U64Set {
    vector<u64> t;
    u64 mask = 0;
    vector<u32> used;
    void init(int bits) {
        size_t sz = 1ULL << bits;
        if (t.size() != sz) { t.assign(sz, 0); used.clear(); }
        else clear();
        mask = sz - 1;
    }
    void clear() { for (u32 i : used) t[i] = 0; used.clear(); }
    inline bool insert(u64 v) {
        if (v == 0) return false;
        size_t i = mix64(v) & mask;
        while (t[i]) { if (t[i] == v) return false; i = (i + 1) & mask; }
        t[i] = v; used.push_back((u32)i); return true;
    }
    inline bool has(u64 v) const {
        if (v == 0 || t.empty()) return false;
        size_t i = mix64(v) & mask;
        while (t[i]) { if (t[i] == v) return true; i = (i + 1) & mask; }
        return false;
    }
};

// Flat open-addressing u64 -> u32 counter + candidate list (values with count >= 2)
// Zero malloc during walk!
struct FlatPairTable {
    struct Slot { u64 k; u32 cnt; u32 cpos; }; // cpos = index in cand, or ~0u
    vector<Slot> tab;
    u64 mask = 0;
    size_t live = 0;
    vector<u64> cand;
    static constexpr u32 NONE = 0xFFFFFFFFu;

    void init(int bits) {
        size_t sz = 1ULL << bits;
        tab.assign(sz, {0, 0, NONE});
        mask = sz - 1;
        live = 0;
        cand.clear();
    }
    inline void addCand(size_t idx, u64 k) {
        tab[idx].cpos = (u32)cand.size();
        cand.push_back(k);
    }
    inline void delCand(size_t idx) {
        u32 p = tab[idx].cpos;
        if (p == NONE) return;
        u32 last = (u32)cand.size() - 1;
        if (p != last) {
            u64 bk = cand[last];
            cand[p] = bk;
            // update bk's cpos
            size_t j = mix64(bk) & mask;
            while (tab[j].k != bk) j = (j + 1) & mask;
            tab[j].cpos = p;
        }
        cand.pop_back();
        tab[idx].cpos = NONE;
    }
    inline void inc(u64 k, bool inV) {
        size_t i = mix64(k) & mask;
        while (tab[i].k && tab[i].k != k) i = (i + 1) & mask;
        if (!tab[i].k) { tab[i] = {k, 1, NONE}; live++; return; }
        u32 c = ++tab[i].cnt;
        if (c == 2 && !inV && tab[i].cpos == NONE) addCand(i, k);
    }
    inline void dec(u64 k) {
        size_t i = mix64(k) & mask;
        while (tab[i].k && tab[i].k != k) i = (i + 1) & mask;
        if (!tab[i].k) return;
        u32 c = --tab[i].cnt;
        if (c == 1 && tab[i].cpos != NONE) delCand(i);
        // keep tombstone (cnt==0, k!=0) until rebuild if load gets high
    }
    inline void markInV(u64 k) {
        size_t i = mix64(k) & mask;
        while (tab[i].k && tab[i].k != k) i = (i + 1) & mask;
        if (tab[i].k == k && tab[i].cpos != NONE) delCand(i);
    }
    inline void markNotInV(u64 k) {
        size_t i = mix64(k) & mask;
        while (tab[i].k && tab[i].k != k) i = (i + 1) & mask;
        if (tab[i].k == k && tab[i].cnt >= 2 && tab[i].cpos == NONE) addCand(i, k);
    }
    inline u32 count(u64 k) const {
        size_t i = mix64(k) & mask;
        while (tab[i].k) { if (tab[i].k == k) return tab[i].cnt; i = (i + 1) & mask; }
        return 0;
    }
};

struct NearIdx {
    static const int MB = 8;
    vector<u64> v;
    vector<u32> bs;
    static inline int key(u64 x) {
        double d = (double)x; u64 b; memcpy(&b, &d, 8);
        return (int)((b >> (52 - MB)) - (1023ULL << MB));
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
// Component 1: Exact Tiny-Tier BFS (L <= 40)
// ============================================================================
static bool solveTinyBFS(const Puzzle& P, vector<Ins>& out) {
    if (P.L > 40) return false;
    u64 startMask = 0, targetMask = 0;
    for (u64 s : P.start) startMask |= (1ULL << s);
    for (u64 t : P.targets) targetMask |= (1ULL << t);
    if ((startMask & targetMask) == targetMask) { out.clear(); return true; }
    struct Prev { u64 parent; u8 val, a, b; char op; };
    unordered_map<u64, Prev> vis;
    queue<u64> q;
    vis[startMask] = {0, 0, 0, 0, 0};
    q.push(startMask);
    u64 goalMask = 0;
    int exp = 0;
    while (!q.empty() && exp < 250000) {
        u64 m = q.front(); q.pop(); exp++;
        vector<int> vs;
        for (u64 x = 1; x <= P.L; x++) if ((m >> x) & 1) vs.push_back((int)x);
        auto tryP = [&](u64 nv, int a, int b, char op) -> bool {
            if (nv == 0 || nv > P.L || ((m >> nv) & 1)) return false;
            u64 nm = m | (1ULL << nv);
            if (vis.count(nm)) return false;
            vis[nm] = {m, (u8)nv, (u8)a, (u8)b, op};
            if ((nm & targetMask) == targetMask) { goalMask = nm; return true; }
            q.push(nm); return false;
        };
        for (size_t i = 0; i < vs.size(); i++) {
            int a = vs[i];
            if (tryP(1, a, a, '/')) goto done;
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
    if (!goalMask) return false;
    vector<Prev> steps;
    for (u64 cur = goalMask; cur != startMask; ) { steps.push_back(vis[cur]); cur = vis[cur].parent; }
    reverse(steps.begin(), steps.end());
    unordered_map<int, int> reg;
    for (size_t i = 0; i < P.start.size(); i++) reg[(int)P.start[i]] = (int)i;
    int nextR = (int)P.start.size();
    out.clear();
    for (auto& st : steps) { int d = nextR++; out.push_back({st.op, reg[st.a], reg[st.b], d}); reg[st.val] = d; }
    return validateProg(P, out) == (int)out.size();
}

// ============================================================================
// Component 2: Structural Hub Extractor (CF-ACD, GCD, Shift-GCD, Bridges)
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
    vector<pair<u64, double>> hubs;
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

        unordered_map<u64, int> gcnt;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            u64 g = std::gcd(T[i], T[j]);
            if (g >= 64 && g < T[i]) gcnt[g]++;
            u64 diff = T[j] - T[i];
            if (diff < (1ULL << 24)) bump(diff, 22.0);
        }
        for (auto& kv : gcnt) if (kv.second >= 2 || bitLen(kv.first) >= 12) bump(kv.first, kv.second * bitLen(kv.first));

        vector<u64> diffs;
        for (int i = 0; i + 1 < n; i++) diffs.push_back(T[i + 1] - T[i]);
        unordered_map<u64, int> sgcnt;
        for (size_t i = 0; i < diffs.size(); i++) for (size_t j = i + 1; j < diffs.size(); j++) {
            u64 g = std::gcd(diffs[i], diffs[j]);
            if (g >= 256) sgcnt[g]++;
        }
        for (auto& kv : sgcnt) if (kv.second >= 2 || bitLen(kv.first) >= 14) bump(kv.first, kv.second * bitLen(kv.first) * 0.8);

        const u64 RMAX = 1ULL << 17;
        unordered_set<u64> cands;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            for (auto [p, q] : cfConvergents(T[i], T[j], 80, 4096)) {
                if (p == q || !p || !q) continue;
                u64 alo = T[i] > RMAX ? T[i] - RMAX : 1, blo = T[j] > RMAX ? T[j] - RMAX : 1;
                u64 lo = max((alo + q - 1) / q, (blo + p - 1) / p);
                u64 hi = min((T[i] + RMAX) / q, (T[j] + RMAX) / p);
                if (lo > hi || hi < 64) continue;
                cands.insert(clamp(T[i] / q, lo, hi));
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
// Component 3: High-Speed Clean-Room Value-Set Engine + Bitset-Exact Removals
//              + Flat PairTable + Adaptive-Time Rebuild + Register Repair
// ============================================================================
static const int MAX_SLOTS = 512;
static const int MAX_TRI   = 65536;

struct Triple { u16 a, b, c; u8 mul; bool alive; };

struct FastEngine {
    const Puzzle& P;
    u64 L;
    Rng rng;

    // Slots
    u64 val[MAX_SLOTS];
    bool alive[MAX_SLOTS], isS[MAX_SLOTS], isT[MAX_SLOTS];
    int al[MAX_SLOTS], nal = 0;
    u64 av[MAX_SLOTS];
    vector<int> freeS;
    int oneSlot = -1, nStart = 0;
    vector<int> seeds;

    // Fast open-addressing hash map val -> slot (size 2048)
    static const int HBITS = 11, HSZ = 1 << HBITS, HMASK = HSZ - 1;
    u64 hk[HSZ];
    int16_t hv[HSZ];

    // Triples
    Triple tri[MAX_TRI];
    vector<int> freeT;
    vector<int> inc[MAX_SLOTS];
    int sup[MAX_SLOTS];
    int nd[MAX_SLOTS];
    double posv[MAX_SLOTS];

    // Scratch
    bool lost[MAX_SLOTS], gone[MAX_SLOTS], freeMark[MAX_SLOTS], vis[MAX_SLOTS];
    int L1[MAX_SLOTS], Q1[MAX_SLOTS];
    vector<pair<int, int>> ns;

    // Bitset-exact removable set M (512 bits = 8 x u64 per slot!)
    u64 Rb[MAX_SLOTS][8];
    u64 remMask[8];
    int remList[MAX_SLOTS], nRem = 0;
    bool remValid = false;

    // Flat PairTable
    FlatPairTable pt;
    bool ptDirty = true;

    explicit FastEngine(const Puzzle& p, u64 seed) : P(p), L(p.L), rng(seed) {
        memset(hk, 0, sizeof hk);
        memset(alive, 0, sizeof alive);
        memset(isS, 0, sizeof isS);
        memset(isT, 0, sizeof isT);
        memset(lost, 0, sizeof lost);
        memset(gone, 0, sizeof gone);
        memset(freeMark, 0, sizeof freeMark);
        memset(sup, -1, sizeof sup);
        memset(nd, 0, sizeof nd);
        memset(remMask, 0, sizeof remMask);
        for (int i = MAX_SLOTS - 1; i >= 0; i--) freeS.push_back(i);
        for (int i = MAX_TRI - 1; i >= 0; i--) { tri[i].alive = false; freeT.push_back(i); }
    }

    inline int look(u64 v) const {
        if (!v) return -1;
        size_t i = mix64(v) & HMASK;
        while (hk[i]) { if (hk[i] == v) return hv[i]; i = (i + 1) & HMASK; }
        return -1;
    }
    inline void hput(u64 v, int s) {
        size_t i = mix64(v) & HMASK;
        while (hk[i]) i = (i + 1) & HMASK;
        hk[i] = v; hv[i] = (int16_t)s;
    }
    inline void hdel(u64 v) {
        size_t i = mix64(v) & HMASK;
        while (hk[i] != v) i = (i + 1) & HMASK;
        size_t j = i;
        for (;;) {
            j = (j + 1) & HMASK;
            if (!hk[j]) break;
            size_t k = mix64(hk[j]) & HMASK;
            if (((j - k) & HMASK) >= ((j - i) & HMASK)) { hk[i] = hk[j]; hv[i] = hv[j]; i = j; }
        }
        hk[i] = 0;
    }

    inline bool fre(int s) const { return isS[s] || s == oneSlot; }
    inline bool removable(int s) const { return !isS[s] && !isT[s]; }
    inline int cost() const { return nal - nStart; }
    inline bool canAdd() const { return nal < MAX_SLOTS - 12 && freeT.size() > 2048; }
    inline void setRemBit(int s) {
        u64 b = 1ULL << (s & 63);
        if (alive[s] && removable(s) && s != oneSlot) remMask[s >> 6] |= b;
        else remMask[s >> 6] &= ~b;
    }

    void addTri(int a, int b, int c, u8 mul) {
        if (freeT.empty()) return;
        int t = freeT.back(); freeT.pop_back();
        tri[t] = {(u16)a, (u16)b, (u16)c, mul, true};
        inc[a].push_back(t);
        if (b != a) inc[b].push_back(t);
        inc[c].push_back(t);
        nd[c]++; if (b != a) { nd[a]++; nd[b]++; }
    }
    void delTri(int t) {
        if (!tri[t].alive) return;
        tri[t].alive = false;
        int a = tri[t].a, b = tri[t].b, c = tri[t].c;
        auto rm = [&](int x) {
            auto& v = inc[x];
            for (size_t i = 0; i < v.size(); i++) if (v[i] == t) { v[i] = v.back(); v.pop_back(); return; }
        };
        rm(a); if (b != a) rm(b); rm(c);
        nd[c]--; if (b != a) { nd[a]--; nd[b]--; }
        freeT.push_back(t);
    }
    inline bool triDerives(int t, int x) const { return tri[t].a != tri[t].b || tri[t].c == x; }
    inline bool derivesOK(int t, int x) const {
        int a = tri[t].a, b = tri[t].b, c = tri[t].c;
        if (a == b) return c == x && !lost[a];
        if (x == c) return !lost[a] && !lost[b];
        if (x == a) return !lost[b] && !lost[c];
        return !lost[a] && !lost[c];
    }

    struct Rel { int a, b, c; u8 mul; };
    vector<Rel> rel;
    void enumerate(u64 w) {
        rel.clear();
        u64 Lw = w > 1 ? L / w : L;
        for (int i = 0; i < nal; i++) {
            int s = al[i]; u64 v = av[i]; int z;
            if (v <= L - w && (z = look(v + w)) >= 0) rel.push_back({-1, s, z, 0});
            if (w > v && w - v >= v && (z = look(w - v)) >= 0) rel.push_back({s, z, -1, 0});
            if (w > 1 && v > 1 && v <= Lw && (z = look(v * w)) >= 0) rel.push_back({-1, s, z, 1});
            if (w > 1 && v > 1 && v < w && w % v == 0) {
                u64 q = w / v;
                if (q >= v && (z = look(q)) >= 0) rel.push_back({s, z, -1, 1});
            }
        }
        int z;
        if (w <= L - w && (z = look(w + w)) >= 0) rel.push_back({-1, -1, z, 0});
        if (w > 1 && w <= Lw && (z = look(w * w)) >= 0) rel.push_back({-1, -1, z, 1});
    }
    bool relDerives(const Rel& r) const { return !(r.a == -1 && r.b == -1) || r.c == -1; }

    void syncPairs() {
        if (!ptDirty && pt.live * 3 < pt.tab.size() * 2) return;
        int bits = 15;
        size_t est = (size_t)nal * nal * 3 + 1024;
        while ((1ULL << bits) < est * 2 && bits < 21) bits++;
        pt.init(bits);
        for (int i = 0; i < nal; i++) {
            u64 a = av[i];
            for (int j = i; j < nal; j++) {
                fwdOps(a, av[j], L, [&](u64 r) { pt.inc(r, look(r) >= 0); });
            }
        }
        ptDirty = false;
    }

    int addNode(u64 w, bool updPt = false) {
        int s = freeS.back(); freeS.pop_back();
        val[s] = w; alive[s] = true; isS[s] = false; isT[s] = false; sup[s] = -1; nd[s] = 0;
        inc[s].clear();
        int j = (int)(lower_bound(av, av + nal, w) - av);
        for (int k = nal; k > j; k--) { av[k] = av[k - 1]; al[k] = al[k - 1]; }
        av[j] = w; al[j] = s; nal++;
        hput(w, s);
        if (w == 1) oneSlot = s;
        setRemBit(s);
        for (auto& r : rel) addTri(r.a < 0 ? s : r.a, r.b < 0 ? s : r.b, r.c < 0 ? s : r.c, r.mul);
        int cnt = 0;
        if (s != oneSlot) {
            for (int t : inc[s]) if (triDerives(t, s) && rng(++cnt) == 0) sup[s] = t;
        }
        remValid = false;
        if (updPt && !ptDirty) {
            pt.markInV(w);
            for (int i = 0; i < nal; i++) {
                if (al[i] == s) fwdOps(w, w, L, [&](u64 r) { pt.inc(r, look(r) >= 0); });
                else fwdOps(w, av[i], L, [&](u64 r) { pt.inc(r, look(r) >= 0); });
            }
            if (pt.live * 3 >= pt.tab.size() * 2) ptDirty = true;
        } else ptDirty = true;
        return s;
    }

    void delNode(int s, bool updPt = false) {
        u64 w = val[s];
        if (updPt && !ptDirty) {
            for (int i = 0; i < nal; i++) {
                if (al[i] == s) fwdOps(w, w, L, [&](u64 r) { pt.dec(r); });
                else fwdOps(w, av[i], L, [&](u64 r) { pt.dec(r); });
            }
        } else ptDirty = true;
        while (!inc[s].empty()) delTri(inc[s].back());
        hdel(w);
        int j = (int)(lower_bound(av, av + nal, w) - av);
        for (int k = j; k + 1 < nal; k++) { av[k] = av[k + 1]; al[k] = al[k + 1]; }
        nal--;
        alive[s] = false;
        if (s == oneSlot) oneSlot = -1;
        setRemBit(s);
        freeS.push_back(s);
        remValid = false;
        if (updPt && !ptDirty) pt.markNotInV(w);
    }

    bool buildSupport() {
        for (int i = 0; i < nal; i++) sup[al[i]] = -1;
        memset(vis, 0, sizeof vis);
        vector<int> q; q.reserve(nal);
        for (int s : seeds) { vis[s] = true; q.push_back(s); }
        if (oneSlot >= 0 && !vis[oneSlot]) { vis[oneSlot] = true; q.push_back(oneSlot); }
        vector<char> popped(MAX_SLOTS, 0);
        for (size_t qh = 0; qh < q.size(); qh++) {
            int v = q[qh]; popped[v] = 1;
            for (int t : inc[v]) {
                int a = tri[t].a, b = tri[t].b, c = tri[t].c, th = -1;
                if (a == b) { if (v == a) th = c; }
                else {
                    if (v == a) { if (popped[b]) th = c; else if (popped[c]) th = b; }
                    else if (v == b) { if (popped[a]) th = c; else if (popped[c]) th = a; }
                    else { if (popped[a]) th = b; else if (popped[b]) th = a; }
                }
                if (th >= 0 && !vis[th]) { vis[th] = true; sup[th] = t; q.push_back(th); }
            }
        }
        return (int)q.size() == nal;
    }

    bool loadSet(const vector<u64>& S) {
        while (nal) delNode(al[nal - 1], false);
        ptDirty = true; remValid = false; seeds.clear(); nStart = 0; oneSlot = -1;
        for (u64 v : P.start) if (look(v) < 0) {
            enumerate(v); int s = addNode(v, false);
            isS[s] = true; setRemBit(s); posv[s] = -1; seeds.push_back(s); nStart++;
        }
        int ix = 0;
        for (u64 v : S) if (v >= 1 && v <= L && look(v) < 0 && canAdd()) {
            enumerate(v); int s = addNode(v, false); posv[s] = ix++;
        }
        for (u64 t : P.targets) { int s = look(t); if (s >= 0) { isT[s] = true; setRemBit(s); } }
        memset(lost, 0, sizeof lost); memset(gone, 0, sizeof gone); memset(freeMark, 0, sizeof freeMark);
        bool ok = buildSupport();
        for (u64 t : P.targets) if (look(t) < 0) ok = false;
        return ok;
    }

    vector<u64> curSetOrdered() const {
        vector<pair<double, u64>> v; v.reserve(nal);
        for (int i = 0; i < nal; i++) if (!isS[al[i]]) v.push_back({posv[al[i]], av[i]});
        sort(v.begin(), v.end());
        vector<u64> r; r.reserve(v.size());
        for (auto& pr : v) r.push_back(pr.second);
        return r;
    }

    // Exact bitset reachability matrix -> exact list of ALL removable slots in ~20 microseconds!
    void ensureRemovable() {
        if (remValid) return;
        for (int i = 0; i < nal; i++) memset(Rb[al[i]], 0, 64);
        for (int s : seeds) memset(Rb[s], 0xFF, 64);
        if (oneSlot >= 0 && !isS[oneSlot]) {
            memset(Rb[oneSlot], 0xFF, 64);
            Rb[oneSlot][oneSlot >> 6] &= ~(1ULL << (oneSlot & 63));
        }
        // Topological-ish order: sort non-starts by posv so Gauss-Seidel converges in 2-3 sweeps!
        int ord[MAX_SLOTS], no = 0;
        for (int i = 0; i < nal; i++) {
            int s = al[i];
            if (!isS[s] && s != oneSlot) ord[no++] = s;
        }
        sort(ord, ord + no, [&](int a, int b) { return posv[a] < posv[b]; });
        for (int sw = 0; sw < 32; sw++) {
            u64 anyCh = 0;
            for (int ii = 0; ii < no; ii++) {
                int v = ord[ii];
                u64 acc[8] = {};
                for (int t : inc[v]) {
                    int a = tri[t].a, b = tri[t].b, c = tri[t].c;
                    if (a == b) {
                        if (c == v) for (int w = 0; w < 8; w++) acc[w] |= Rb[a][w];
                    } else {
                        int p = (a == v) ? b : a, q = (c == v) ? b : c;
                        for (int w = 0; w < 8; w++) acc[w] |= (Rb[p][w] & Rb[q][w]);
                    }
                }
                acc[v >> 6] &= ~(1ULL << (v & 63));
                for (int w = 0; w < 8; w++) {
                    u64 nw = Rb[v][w] | acc[w];
                    anyCh |= (nw ^ Rb[v][w]);
                    Rb[v][w] = nw;
                }
            }
            if (!anyCh) break;
        }
        // Column u is removable iff Rb[v] has bit u == 1 for ALL v != u (so <= 1 zero in column u)!
        u64 z1[8] = {}, z2[8] = {};
        for (int i = 0; i < nal; i++) {
            int v = al[i];
            for (int w = 0; w < 8; w++) {
                u64 nz = ~Rb[v][w];
                z2[w] |= (z1[w] & nz);
                z1[w] |= nz;
            }
        }
        nRem = 0;
        for (int w = 0; w < 8; w++) {
            u64 m = remMask[w] & ~z2[w];
            while (m) {
                int b = __builtin_ctzll(m);
                remList[nRem++] = w * 64 + b;
                m &= m - 1;
            }
        }
        remValid = true;
    }

    bool tryRemove(int u) {
        ns.clear();
        for (int t : inc[u]) {
            int m3[3] = {tri[t].a, tri[t].b, tri[t].c};
            for (int y : m3) if (y != u && sup[y] == t && nd[y] == 1 && !fre(y) && !lost[y] && !freeMark[y]) return false;
        }
        int nL1 = 0; L1[nL1++] = u; lost[u] = true;
        for (int h = 0; h < nL1; h++) {
            int cur = L1[h];
            for (int t : inc[cur]) {
                int m3[3] = {tri[t].a, tri[t].b, tri[t].c};
                for (int y : m3) if (sup[y] == t && !lost[y] && !freeMark[y]) { lost[y] = true; L1[nL1++] = y; }
            }
        }
        size_t need = (size_t)nL1 - 1;
        int q1 = 0;
        for (int i = 1; i < nL1 && ns.size() < need; i++) {
            int x = L1[i]; if (!lost[x]) continue;
            for (int t : inc[x]) if (derivesOK(t, x)) { lost[x] = false; ns.push_back({x, t}); Q1[q1++] = x; break; }
            while (q1) {
                int v = Q1[--q1];
                for (int t : inc[v]) {
                    int a = tri[t].a, b = tri[t].b, c = tri[t].c;
                    if (a == b) { if (v == a && lost[c] && c != u && !gone[c]) { lost[c] = false; ns.push_back({c, t}); Q1[q1++] = c; } }
                    else {
                        int p = (v == a) ? b : a, q = (v == c) ? b : c;
                        if (lost[p] != lost[q]) {
                            int y = lost[p] ? p : q;
                            if (y != u && !gone[y]) { lost[y] = false; ns.push_back({y, t}); Q1[q1++] = y; }
                        }
                    }
                }
            }
        }
        bool ok = (ns.size() == need);
        for (int i = 0; i < nL1; i++) lost[L1[i]] = false;
        return ok;
    }

    void commitRemove(int u, bool updPt = false) {
        for (auto& pr : ns) sup[pr.first] = pr.second;
        delNode(u, updPt);
    }

    int pruneAll(bool updPt = false) {
        int removed = 0;
        for (;;) {
            ensureRemovable();
            if (nRem == 0) break;
            int u = remList[rng(nRem)];
            if (tryRemove(u)) { commitRemove(u, updPt); removed++; }
            else { remValid = false; break; }
        }
        return removed;
    }

    // ========================================================================
    // Cone-Greedy + Window-SA 48-Register Scheduler (also returns min overflow!)
    // ========================================================================
    struct Der { int p, q; char op; };
    bool schedule(vector<Ins>& out, double secs = 1.0, int maxTries = 120, int* outMinOv = nullptr) {
        double tEnd = nowSec() + secs;
        int R = P.regs;
        vector<int> slotOf;
        vector<int> loc(MAX_SLOTS, -1);
        for (u64 sv : P.start) {
            int s = look(sv);
            if (s >= 0 && loc[s] < 0) { loc[s] = (int)slotOf.size(); slotOf.push_back(s); }
        }
        int K = (int)slotOf.size();
        for (int i = 0; i < nal; i++) {
            int s = al[i];
            if (loc[s] < 0) { loc[s] = (int)slotOf.size(); slotOf.push_back(s); }
        }
        int N = (int)slotOf.size(), n = N - K;
        vector<vector<Der>> opts(N);
        vector<char> locIsT(N, 0);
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
        auto phi = [&](int live) -> double {
            int d = live + 1 - (R - 1);
            return d <= 0 ? 0.0 : (d == 1 ? 0.15 : 1.0 + (d - 2));
        };
        auto emitProg = [&](const vector<int>& seq, const vector<int>& ch) -> bool {
            vector<int> lastU(N, -1);
            for (int i = 0; i < n; i++) { auto& d = opts[seq[i]][ch[seq[i]]]; lastU[d.p] = i; lastU[d.q] = i; }
            vector<int> reg(N, -1), occ(R, -1);
            for (size_t r = 0; r < P.start.size(); r++) {
                int s = look(P.start[r]); if (s < 0) continue;
                int id = loc[s]; if (id >= 0 && reg[id] < 0 && lastU[id] >= 0) { reg[id] = (int)r; occ[r] = id; }
            }
            vector<Ins> prog; prog.reserve(n);
            for (int i = 0; i < n; i++) {
                int x = seq[i]; auto& d = opts[x][ch[x]];
                int rp = reg[d.p], rq = reg[d.q]; if (rp < 0 || rq < 0) return false;
                if (lastU[d.p] == i) occ[rp] = -1;
                if (lastU[d.q] == i) occ[rq] = -1;
                int dd = -1; for (int r = 0; r < R; r++) if (occ[r] < 0) { dd = r; break; }
                if (dd < 0) return false;
                prog.push_back({d.op, rp, rq, dd}); reg[x] = dd;
                if (lastU[x] > i) occ[dd] = x;
            }
            if (validateProg(P, prog) == n) {
                for (int i = 0; i < n; i++) posv[slotOf[seq[i]]] = i;
                out = move(prog); return true;
            }
            return false;
        };

        int bestOv = 1 << 30;
        vector<int> ch(N), seq, pos(N), last(N), c(n + 1), stampv(N, 0), dec(N, 0), mk(N, 0), touched, stk, cone;
        vector<vector<int>> users(N);
        int st = 0, ms = 0;

        for (int tr = 0; tr < maxTries && (tr == 0 || nowSec() < tEnd); tr++) {
            ch.assign(N, -1);
            vector<char> done(N, 0); for (int i = 0; i < K; i++) done[i] = 1;
            vector<int> todo; todo.reserve(n); for (int i = K; i < N; i++) todo.push_back(i);
            int left = n; bool okD = true;
            while (left > 0) {
                bool any = false;
                for (size_t i = todo.size(); i > 1; i--) swap(todo[i - 1], todo[rng(i)]);
                for (size_t q = 0; q < todo.size(); q++) {
                    int x = todo[q], pick = -1, cnt = 0;
                    for (int j = 0; j < (int)opts[x].size(); j++)
                        if (done[opts[x][j].p] && done[opts[x][j].q] && rng(++cnt) == 0) pick = j;
                    if (pick >= 0) { ch[x] = pick; done[x] = 1; left--; todo[q] = todo.back(); todo.pop_back(); q--; any = true; }
                }
                if (!any) { okD = false; break; }
            }
            if (!okD) return false;

            users.assign(N, {});
            for (int x = K; x < N; x++) { auto& d = opts[x][ch[x]]; users[d.p].push_back(x); if (d.q != d.p) users[d.q].push_back(x); }
            vector<int> rem(N); for (int i = 0; i < N; i++) rem[i] = (int)users[i].size();
            vector<char> em(N, 0); for (int i = 0; i < K; i++) em[i] = 1;
            vector<int> sinks; for (int x = K; x < N; x++) if (locIsT[x] || users[x].empty()) sinks.push_back(x);
            seq.clear(); seq.reserve(n);
            function<void(int)> emit = [&](int x) {
                if (em[x]) return;
                auto& d = opts[x][ch[x]]; int a = d.p, b = d.q; if (rng(2)) swap(a, b);
                emit(a); emit(b); em[x] = 1; seq.push_back(x);
                rem[d.p]--; if (d.q != d.p) rem[d.q]--;
            };
            double noise = (tr == 0) ? 0.0 : (0.5 + 2.0 * rng.u());
            while (!sinks.empty()) {
                int bi = -1; double bs = 1e18;
                for (int i = 0; i < (int)sinks.size(); i++) {
                    int s = sinks[i]; if (em[s]) { sinks[i] = sinks.back(); sinks.pop_back(); i--; continue; }
                    cone.clear(); stk.clear(); ms++; stk.push_back(s); mk[s] = ms;
                    while (!stk.empty()) {
                        int x = stk.back(); stk.pop_back(); cone.push_back(x);
                        auto& d = opts[x][ch[x]];
                        for (int y : {d.p, d.q}) if (!em[y] && mk[y] != ms) { mk[y] = ms; stk.push_back(y); }
                    }
                    int net = 0; touched.clear();
                    for (int x : cone) {
                        auto& d = opts[x][ch[x]];
                        if (!dec[d.p]++) touched.push_back(d.p);
                        if (d.q != d.p && !dec[d.q]++) touched.push_back(d.q);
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
            if ((int)seq.size() != n) continue;

            auto evalFull = [&](double& curE, int& ov, int& a0) {
                last.assign(N, -1);
                for (int i = 0; i < n; i++) { auto& d = opts[seq[i]][ch[seq[i]]]; last[d.p] = i; last[d.q] = i; }
                a0 = 0; for (int i = 0; i < K; i++) if (last[i] >= 0) a0++;
                int a = a0; curE = 0; ov = 0;
                for (int i = 0; i < n; i++) {
                    int x = seq[i]; auto& d = opts[x][ch[x]];
                    int die = (last[d.p] == i) + (d.q != d.p && last[d.q] == i);
                    c[i] = a - die; a = c[i] + (last[x] > i);
                    curE += phi(c[i]); if (c[i] + 1 > R) ov += c[i] + 1 - R;
                }
            };
            double curE = 0; int ov = 0, a0 = 0;
            evalFull(curE, ov, a0);
            bestOv = min(bestOv, ov);
            if (ov == 0 && emitProg(seq, ch)) { if (outMinOv) *outMinOv = 0; return true; }

            pos.assign(N, -1); for (int i = 0; i < n; i++) pos[seq[i]] = i;
            auto rot = [&](int f, int t) {
                if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1);
                else rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1);
            };
            auto window = [&](int lo, int hi, int ab) -> double {
                st++;
                for (int p = hi; p >= lo; p--) {
                    auto& d = opts[seq[p]][ch[seq[p]]];
                    for (int o : {d.p, d.q}) if (stampv[o] != st) { stampv[o] = st; if (last[o] <= hi) last[o] = p; }
                }
                double s = 0; int a = ab;
                for (int p = lo; p <= hi; p++) {
                    int x = seq[p]; auto& d = opts[x][ch[x]];
                    int die = (last[d.p] == p) + (d.q != d.p && last[d.q] == p);
                    c[p] = a - die; a = c[p] + (last[x] > p); s += phi(c[p]);
                }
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
                    int oj = ch[x]; double oldE = curE; int oldA0 = a0;
                    vector<int> sc = c, sl = last;
                    ch[x] = j; evalFull(curE, ov, a0);
                    if (curE <= oldE || rng.u() < exp((oldE - curE) / T)) {
                        auto& od = opts[x][oj];
                        auto rmU = [&](int p) { auto& v = users[p]; for (size_t q = 0; q < v.size(); q++) if (v[q] == x) { v[q] = v.back(); v.pop_back(); return; } };
                        rmU(od.p); if (od.q != od.p) rmU(od.q);
                        users[d.p].push_back(x); if (d.q != d.p) users[d.q].push_back(x);
                        bestOv = min(bestOv, ov);
                        if (ov == 0 && emitProg(seq, ch)) { if (outMinOv) *outMinOv = 0; return true; }
                    } else { ch[x] = oj; c = sc; last = sl; curE = oldE; a0 = oldA0; }
                    continue;
                }
                auto& d = opts[x][ch[x]];
                int lo = max(pos[d.p], pos[d.q]) + 1, hi = n - 1;
                for (int u : users[x]) hi = min(hi, pos[u] - 1);
                if (hi <= lo) continue;
                int j = rng(3) ? clamp(rng(2) ? i + 1 + (int)rng(12) : i - 1 - (int)rng(12), lo, hi)
                               : lo + (int)rng(hi - lo + 1);
                if (j == i) continue;
                int a = min(i, j), b = max(i, j);
                int ab = (a == 0) ? a0 : (c[a - 1] + (last[seq[a - 1]] > a - 1));
                double s0 = 0; for (int p = a; p <= b; p++) s0 += phi(c[p]);
                rot(i, j); double s1 = window(a, b, ab);
                if (s1 <= s0 || rng.u() < exp((s0 - s1) / T)) {
                    curE += s1 - s0;
                    for (int p = a; p <= b; p++) pos[seq[p]] = p;
                    if (curE < 4.0) {
                        int ov2 = 0; for (int p = 0; p < n; p++) if (c[p] + 1 > R) ov2 += c[p] + 1 - R;
                        bestOv = min(bestOv, ov2);
                        if (ov2 == 0 && emitProg(seq, ch)) { if (outMinOv) *outMinOv = 0; return true; }
                    }
                } else { rot(j, i); window(a, b, ab); }
            }
        }
        if (outMinOv) *outMinOv = bestOv;
        return false;
    }

    // ========================================================================
    // Cone Rebuild (1-node + near-miss product + Horner cascade)
    // ========================================================================
    vector<int> Rm;
    vector<pair<int, int>> undoSup;
    int computeRmMulti(const vector<int>& xs, int capRm) {
        Rm.clear(); undoSup.clear();
        for (int x : xs) freeMark[x] = true;
        vector<int> qu;
        auto pushT = [&](int t) {
            if (t < 0) return;
            int m3[3] = {tri[t].a, tri[t].b, tri[t].c};
            for (int y : m3) if (!freeMark[y]) qu.push_back(y);
        };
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
        undoSup.clear();
        for (int r : Rm) gone[r] = lost[r] = false;
        for (int x : xs) freeMark[x] = false;
    }

    vector<u64> rbK, rbS1, rbD;
    U64Set rbKset, rbS1set;
    NearIdx rbNearD;

    void buildKandS1() {
        memset(vis, 0, sizeof vis);
        vector<int> q; q.reserve(nal);
        for (int s : seeds) { vis[s] = true; q.push_back(s); }
        if (oneSlot >= 0 && !vis[oneSlot] && !gone[oneSlot] && !freeMark[oneSlot]) { vis[oneSlot] = true; q.push_back(oneSlot); }
        for (size_t qh = 0; qh < q.size(); qh++) {
            int v = q[qh];
            for (int t : inc[v]) {
                int a = tri[t].a, b = tri[t].b, c = tri[t].c;
                if (a == b) { if (v == a && !vis[c] && !gone[c] && !freeMark[c]) { vis[c] = true; q.push_back(c); } }
                else {
                    int p = (v == a) ? b : a, r = (v == c) ? b : c;
                    if (vis[p] != vis[r]) { int th = vis[p] ? r : p; if (!gone[th] && !freeMark[th]) { vis[th] = true; q.push_back(th); } }
                }
            }
        }
        rbK.clear(); rbK.reserve(q.size()); rbKset.init(11);
        for (int s : q) { rbK.push_back(val[s]); rbKset.insert(val[s]); }
        sort(rbK.begin(), rbK.end());

        vector<u64> tmp; tmp.reserve(rbK.size() * rbK.size() * 2 + 16);
        if (!rbKset.has(1)) tmp.push_back(1);
        for (size_t i = 0; i < rbK.size(); i++) {
            u64 a = rbK[i], La = a > 1 ? L / a : L;
            for (size_t j = i; j < rbK.size(); j++) {
                u64 b = rbK[j];
                if (a <= L - b) tmp.push_back(a + b);
                if (b > a) tmp.push_back(b - a);
                if (a > 1 && b <= La) tmp.push_back(a * b);
                if (a > 1 && b > a && b % a == 0) tmp.push_back(b / a);
            }
        }
        sort(tmp.begin(), tmp.end()); tmp.erase(unique(tmp.begin(), tmp.end()), tmp.end());
        rbS1.clear(); rbS1.reserve(tmp.size());
        int bits = 16; while ((1ULL << bits) < tmp.size() * 3 + 1024 && bits < 21) bits++;
        rbS1set.init(bits);
        for (u64 x : tmp) if (x >= 1 && x <= L && !rbKset.has(x)) { rbS1.push_back(x); rbS1set.insert(x); }
        rbD.resize(rbK.size() + rbS1.size());
        merge(rbK.begin(), rbK.end(), rbS1.begin(), rbS1.end(), rbD.begin());
        rbNearD.build(rbD);
    }

    bool rebuildCone(int allowUp) {
        int x = -1;
        for (int g = 0; g < 30; g++) { int c = al[rng(nal)]; if (!fre(c)) { x = c; break; } }
        if (x < 0) return false;
        int f = computeRmMulti({x}, 9);
        if (f < 2 && !(f == 1 && allowUp > 0)) { releaseRm({x}); return false; }

        u64 X = val[x];
        buildKandS1();
        int lim = f + allowUp;
        vector<u64> bestPlan; int bestNet = 999, ties = 0;

        auto offer = [&](const vector<u64>& pl) {
            vector<u64> clean; int newCnt = 0, keptRm = 0;
            for (u64 v : pl) {
                if (v == 0 || v > L || v == X || rbKset.has(v)) continue;
                if (find(clean.begin(), clean.end(), v) != clean.end()) continue;
                clean.push_back(v);
                int s = look(v);
                if (s < 0) newCnt++; else if (gone[s]) keptRm++;
            }
            if ((int)clean.size() > lim) return;
            if (keptRm == (int)clean.size() && (int)clean.size() >= f) return;
            int net = newCnt - (f - keptRm);
            if (net > allowUp) return;
            if (net < bestNet) { bestNet = net; bestPlan = move(clean); ties = 1; }
            else if (net == bestNet && rng(++ties) == 0) bestPlan = move(clean);
        };
        auto s2Of = [&](u64 v) -> u64 {
            for (u64 k : rbK) {
                u64 hit = 0;
                invOps(v, k, L, [&](u64 w, int) { if (!hit && w != v && rbS1set.has(w)) hit = w; });
                if (hit) return hit;
            }
            return 0;
        };

        if (rbS1set.has(X)) offer({});
        for (u64 k : rbK) {
            invOps(X, k, L, [&](u64 w, int) {
                if (w == X) return;
                if (rbKset.has(w)) offer({});
                else if (rbS1set.has(w)) offer({w});
            });
        }
        if (bestNet > 2 - f && lim >= 2) {
            size_t ns1 = rbS1.size(), stride = ns1 > 8000 ? ns1 / 8000 : 1;
            for (size_t i = rng(stride); i < ns1; i += stride) {
                u64 w1 = rbS1[i];
                if (w1 < X && X - w1 >= w1 && rbS1set.has(X - w1)) offer({w1, X - w1});
                if (w1 <= L - X && rbS1set.has(X + w1)) offer({w1, X + w1});
                if (w1 > 1 && (u128)w1 * w1 <= X && X % w1 == 0 && rbS1set.has(X / w1)) offer({w1, X / w1});
            }
            for (u64 k : rbK) {
                invOps(X, k, L, [&](u64 y, int) {
                    if (y == X || rbKset.has(y) || rbS1set.has(y)) return;
                    u64 w1 = s2Of(y); if (w1 && w1 != X) offer({w1, y});
                });
            }
        }
        if (bestNet > -1 && lim >= 3 && rbD.size() >= 8) {
            size_t nd = rbD.size();
            auto finishProd = [&](u64 A, u64 B, u64 Pv, u64 R) {
                vector<u64> pl;
                if (!rbKset.has(A)) pl.push_back(A);
                if (!rbKset.has(B) && B != A) pl.push_back(B);
                if (R == 0) { offer(pl); return; }
                pl.push_back(Pv);
                if (rbKset.has(R) || R == A || R == B) { offer(pl); return; }
                if (rbS1set.has(R)) { pl.push_back(R); offer(pl); return; }
                if ((int)pl.size() + 2 <= lim) { u64 w = s2Of(R); if (w) { pl.push_back(w); pl.push_back(R); offer(pl); } }
            };
            for (u64 k : rbK) {
                if (k < 2 || X / k < 2) continue;
                size_t j = rbNearD.lb(X / k); u64 Lk = L / k;
                for (int d = -2; d <= 2; d++) {
                    if ((i64)j + d < 0 || j + d >= nd) continue;
                    u64 w = rbD[j + d]; if (w < 2 || w > Lk) continue;
                    u64 Pv = k * w, R = Pv > X ? Pv - X : X - Pv;
                    if (R == 0 || rbKset.has(R) || rbS1set.has(R) || bitLen(R) <= 22) finishProd(k, w, Pv, R);
                }
            }
            u64 rt = (u64)sqrtl((long double)X) + 2;
            size_t lo = rbNearD.lb(2), hi = min(rbNearD.lb(rt), nd);
            if (lo < hi) {
                size_t stride = (hi - lo) > 1500 ? (hi - lo) / 1500 : 1;
                size_t j = min(rbNearD.lb(X / rbD[lo] + 1), nd - 1);
                struct NC { u64 R, P, A, B; };
                vector<NC> top; top.reserve(64); u64 wk = ~0ULL;
                for (size_t i = lo; i < hi; i += stride) {
                    u64 B = rbD[i], q = X / B;
                    while (j > 0 && rbD[j] > q) j--;
                    auto chk = [&](u64 A) {
                        if (A < 2 || A > L / B) return;
                        u64 Pv = A * B, R = Pv > X ? Pv - X : X - Pv;
                        if (R == 0 || rbKset.has(R) || rbS1set.has(R)) { finishProd(A, B, Pv, R); return; }
                        if (top.size() < 24 || R < wk) {
                            top.push_back({R, Pv, A, B});
                            if (top.size() >= 48) {
                                nth_element(top.begin(), top.begin() + 24, top.end(), [](const NC& a, const NC& b) { return a.R < b.R; });
                                top.resize(24); wk = 0; for (auto& z : top) wk = max(wk, z.R);
                            }
                        }
                    };
                    if (rbD[j] <= q && rbD[j] >= 2) chk(rbD[j]);
                    if (j + 1 < nd && rbD[j + 1] <= L / B) chk(rbD[j + 1]);
                }
                for (auto& z : top) finishProd(z.A, z.B, z.P, z.R);
            }
            // Horner cascade: X = y * k +- k2
            for (u64 k : rbK) {
                if (k < 2 || X / k < 4) continue;
                auto chkY = [&](u64 y, u64 z) {
                    if (y < 2 || y == X || rbKset.has(y)) return;
                    size_t j = rbNearD.lb(y);
                    for (int d = -1; d <= 1; d++) {
                        if ((i64)j + d < 0 || j + d >= nd) continue;
                        u64 Pv = rbD[j + d]; if (Pv == y) continue;
                        u64 v = Pv > y ? Pv - y : y - Pv;
                        if (rbKset.has(v) || rbS1set.has(v)) {
                            vector<u64> pl;
                            if (!rbKset.has(Pv)) pl.push_back(Pv);
                            if (!rbKset.has(v) && v != Pv) pl.push_back(v);
                            pl.push_back(y); if (z != X) pl.push_back(z);
                            offer(pl);
                        }
                    }
                };
                if (X % k == 0) chkY(X / k, X);
                u64 rem = X % k;
                if (rem > 0 && rbKset.has(rem)) chkY((X - rem) / k, X - rem);
                if (rem > 0 && X <= L - (k - rem) && rbKset.has(k - rem)) chkY((X + k - rem) / k, X + k - rem);
            }
        }

        vector<int> rmCopy = Rm;
        releaseRm({x});
        if (bestNet > allowUp) return false;

        vector<int> added; double px = posv[x];
        for (u64 w : bestPlan) {
            if (look(w) >= 0 || !canAdd()) continue;
            enumerate(w);
            bool der = (w == 1); for (auto& r : rel) if (relDerives(r)) { der = true; break; }
            if (!der) continue;
            int s = addNode(w, true); posv[s] = px - 1e-3 * (bestPlan.size() - added.size());
            added.push_back(s);
        }
        int remCnt = 0;
        for (int r : rmCopy) {
            if (alive[r] && removable(r) && find(added.begin(), added.end(), r) == added.end() && tryRemove(r)) {
                commitRemove(r, true); remCnt++;
            }
        }
        if ((int)added.size() - remCnt > allowUp) {
            for (size_t i = added.size(); i-- > 0;) if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i], true);
            return false;
        }
        pruneAll(true);
        return true;
    }

    // ========================================================================
    // High-Speed Grand-Canonical Annealer (Exact Removable Set + Time-Balanced Rebuild!)
    // ========================================================================
    bool gcAddOne() {
        syncPairs();
        if (pt.cand.empty() || !canAdd()) return false;
        u64 w = pt.cand[rng(pt.cand.size())];
        if (w == 0 || w > L || look(w) >= 0) return false;
        enumerate(w);
        bool der = (w == 1); for (auto& r : rel) if (relDerives(r)) { der = true; break; }
        if (!der || rel.size() < 2) return false;
        int s = addNode(w, true);
        // Place posv between max parent and min user
        double pm = -1, um = 1e18;
        if (sup[s] >= 0) {
            int t = sup[s]; int m3[3] = {tri[t].a, tri[t].b, tri[t].c};
            for (int y : m3) if (y != s) pm = max(pm, posv[y]);
        }
        for (int t2 : inc[s]) {
            int m3[3] = {tri[t2].a, tri[t2].b, tri[t2].c};
            for (int y : m3) if (y != s && posv[y] > pm) um = min(um, posv[y]);
        }
        posv[s] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * rng.u()) : pm + 0.5;
        return true;
    }

    bool gcRemOne() {
        ensureRemovable();
        if (nRem == 0) return false;
        int u = remList[rng(nRem)];
        if (tryRemove(u)) { commitRemove(u, true); return true; }
        remValid = false;
        return false;
    }

    // Register-pressure repair walk: when bestSet has cost < bestValidLen but fails 48-reg schedule,
    // perform equal-cost swaps/rebuilds accepting moves that decrease register overflow!
    bool registerRepair(vector<Ins>& out, double secs) {
        double t0 = nowSec();
        int curOv = 1 << 30;
        if (schedule(out, min(1.0, secs * 0.25), 50, &curOv)) return true;
        int c0 = cost();
        vector<u64> bestSnap = curSetOrdered();
        while (nowSec() - t0 < secs) {
            vector<u64> snap = curSetOrdered();
            int did = 0;
            for (int g = 0; g < 60 && did < 2; g++) {
                if (g % 15 == 14) { if (rebuildCone(0)) did++; }
                else {
                    if (gcAddOne()) {
                        pruneAll(true);
                        if (cost() <= c0) did++;
                        else { loadSet(snap); break; }
                    }
                }
            }
            if (did == 0 || cost() > c0) { loadSet(snap); continue; }
            int ov2 = 1 << 30;
            if (schedule(out, 0.35, 25, &ov2)) return true;
            if (ov2 <= curOv) { curOv = ov2; bestSnap = curSetOrdered(); }
            else loadSet(bestSnap);
        }
        loadSet(bestSnap);
        return false;
    }

    void anneal(double secs, double shi, double slo, vector<Ins>& bestProg, int& bestValidLen, vector<u64>& bestUnsched, int& bestUnschedLen) {
        double t0 = nowSec();
        pruneAll(false);
        if (cost() < bestUnschedLen) { bestUnschedLen = cost(); bestUnsched = curSetOrdered(); }
        if (cost() < bestValidLen) {
            vector<Ins> tmp;
            if (schedule(tmp, 0.8, 40)) { bestValidLen = (int)tmp.size(); bestProg = move(tmp); }
        }
        if (secs <= 0.1) return;

        int nCycles = max(1, (int)round(secs / 8.0));
        double cycT = secs / nCycles;
        double rbShare = 0.45; // spend ~45% of time on rebuildCone, ~55% on ultra-fast GC add/rem!

        for (int cyc = 0; cyc < nCycles && nowSec() - t0 < secs; cyc++) {
            if (cyc > 0 && !bestUnsched.empty()) loadSet(bestUnsched);
            double c0 = nowSec();
            double T = min(cycT, secs - (c0 - t0));
            if (T < 0.25) break;

            double tEv = 0.001, tRb = 0.001;
            int nEv = 1, nRb = 1;
            double pRb = 0.02;
            double s = shi;

            for (u64 it = 0; ; it++) {
                if ((it & 31) == 0) {
                    double tn = nowSec();
                    double fr = (tn - c0) / T;
                    if (fr >= 1.0) break;
                    s = shi * pow(slo / shi, fr);
                    // Tune pRb dynamically from measured cost of events vs rebuilds!
                    double ce = tEv / nEv, cr = tRb / nRb;
                    pRb = clamp((rbShare / (1.0 - rbShare)) * (ce / max(1e-9, cr)), 0.0005, 0.35);

                    // Periodic quick quench check when cool
                    if (s < 0.4 && (it & 511) == 0 && cost() <= bestUnschedLen + 3) {
                        vector<u64> snap = curSetOrdered();
                        pruneAll(false);
                        if (cost() < bestUnschedLen) {
                            bestUnschedLen = cost(); bestUnsched = curSetOrdered();
                            if (cost() < bestValidLen) {
                                vector<Ins> tmp;
                                if (schedule(tmp, 0.3, 18)) { bestValidLen = (int)tmp.size(); bestProg = move(tmp); }
                            }
                        }
                        loadSet(snap);
                    }
                }
                double q0 = nowSec();
                ensureRemovable();
                // Hard upper cap on spares prevents upward drift!
                int maxCap = bestUnschedLen + max(2, (int)ceil(s * 3.0 + 2.0));
                if (cost() >= maxCap && nRem > 0) {
                    gcRemOne();
                } else {
                    double tot = s + (double)nRem;
                    if (nRem == 0 || rng.u() * tot < s) gcAddOne();
                    else gcRemOne();
                }
                tEv += nowSec() - q0; nEv++;

                if (rng.u() < pRb) {
                    double r0 = nowSec();
                    int allowUp = (cost() < maxCap && rng.u() < min(0.25, s * 0.15)) ? 1 : 0;
                    rebuildCone(allowUp);
                    tRb += nowSec() - r0; nRb++;
                }
            }
            pruneAll(false);
            if (cost() < bestUnschedLen) { bestUnschedLen = cost(); bestUnsched = curSetOrdered(); }
            if (cost() < bestValidLen) {
                vector<Ins> tmp;
                if (schedule(tmp, 1.2, 60)) { bestValidLen = (int)tmp.size(); bestProg = move(tmp); }
            }
        }
        // Final register repair if bestUnsched is strictly shorter than bestValidLen!
        if (!bestUnsched.empty() && bestUnschedLen < bestValidLen) {
            loadSet(bestUnsched);
            vector<Ins> tmp;
            if (registerRepair(tmp, min(4.0, secs * 0.35))) {
                bestValidLen = (int)tmp.size(); bestProg = move(tmp);
            }
        }
    }
};

// ============================================================================
// Component 4: UltraCtor — Small-Cost-Table O(1) Closure + Multi-Scale Quotient
//              + Balanced D x D Product + Shared High-Value Middle-Layer Voting
// ============================================================================
static const int SMALL_MAX = 65536;

struct UltraParams {
    int mode = 0;         // 0=Balanced, 1=HiddenBaseFirst, 2=DeferredMidLayer, 3=LargestFirst
    int beamW = 20;
    int maxDepth = 7;
    double shareBonus = 1.0;
    double noise = 0.12;
    u64 seed = 1;
};

struct UltraCtor {
    const Puzzle& P;
    u64 L;
    Rng rng;
    UltraParams cfg;
    const StructHubs& sh;

    vector<u64> V, Vord, U, S1, D;
    U64Set vset, s1set;
    NearIdx nearD;
    int maxTbits = 0, medTbits = 0;

    // Fast O(1) small-integer cost & path reconstruction table for r in [1..SMALL_MAX]!
    // smallCost[r] in {0 (in V), 1 (in S1), 2 (in S2), 99 (unknown)}
    // smallPar[r] = intermediate w in S1 needed before r when smallCost[r] == 2 (0 if cost <= 1)
    vector<u8> smallCost;
    vector<u64> smallPar;

    UltraCtor(const Puzzle& p, const StructHubs& s, const UltraParams& up)
        : P(p), L(p.L), rng(up.seed * 6364136223846793005ULL + 1442695040888963407ULL), cfg(up), sh(s),
          smallCost(SMALL_MAX + 1, 99), smallPar(SMALL_MAX + 1, 0) {
        vset.init(11);
        s1set.init(18);
        vector<int> bs;
        for (u64 t : P.targets) { int b = bitLen(t); maxTbits = max(maxTbits, b); bs.push_back(b); }
        sort(bs.begin(), bs.end());
        medTbits = bs.empty() ? 0 : bs[bs.size() / 2];
    }

    inline bool inV(u64 x) const { return vset.has(x); }
    inline bool inS1(u64 x) const { return s1set.has(x); }
    inline bool inD(u64 x) const { return inV(x) || inS1(x); }

    inline int quickCost(u64 x) const {
        if (x == 0 || x > L) return 99;
        if (inV(x)) return 0;
        if (inS1(x)) return 1;
        if (x <= SMALL_MAX) return smallCost[x];
        return 99;
    }

    inline void appendQuick(u64 x, vector<u64>& seq) const {
        if (x == 0 || inV(x)) return;
        if (inS1(x)) { seq.push_back(x); return; }
        if (x <= SMALL_MAX && smallCost[x] == 2) {
            if (smallPar[x] && !inV(smallPar[x])) seq.push_back(smallPar[x]);
            seq.push_back(x);
        }
    }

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

    void rebuildS1AndSmall() {
        size_t nv = V.size();
        vector<u64> tmp;
        tmp.reserve(nv * nv * 2 + 16);
        if (!inV(1)) tmp.push_back(1);
        for (size_t i = 0; i < nv; i++) {
            u64 a = V[i], La = a > 1 ? L / a : L;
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
        int bits = 15; while ((1ULL << bits) < tmp.size() * 3 + 1024 && bits < 21) bits++;
        s1set.init(bits);
        for (u64 x : tmp) if (x >= 1 && x <= L && !inV(x)) { S1.push_back(x); s1set.insert(x); }
        D.resize(V.size() + S1.size());
        merge(V.begin(), V.end(), S1.begin(), S1.end(), D.begin());
        nearD.build(D);

        // Rebuild O(1) smallCost table for [1..SMALL_MAX] (cost 0, 1, 2) in < 0.3 ms!
        fill(smallCost.begin(), smallCost.end(), 99);
        for (u64 v : V) if (v <= SMALL_MAX) { smallCost[v] = 0; smallPar[v] = 0; }
        for (u64 w : S1) if (w <= SMALL_MAX) { smallCost[w] = 1; smallPar[w] = 0; }
        // Cost 2: w op v landing in [1..SMALL_MAX] (for small/mid w in S1 and v in V)
        // Scan S1 up to SMALL_MAX*2 (and also exact differences between close S1 & V!)
        size_t s1Lim = nearD.lb(SMALL_MAX * 2ULL);
        size_t s1Cap = min(S1.size(), max<size_t>(2000, s1Lim));
        for (size_t i = 0; i < S1.size(); i++) {
            u64 w = S1[i];
            if (w > SMALL_MAX * 2ULL && i > s1Cap) break;
            for (u64 v : V) {
                if (v <= SMALL_MAX && w <= SMALL_MAX) {
                    u64 s = w + v; if (s <= SMALL_MAX && s <= L && smallCost[s] > 2) { smallCost[s] = 2; smallPar[s] = w; }
                    u64 p = w * v; if (w > 1 && v > 1 && p <= SMALL_MAX && p <= L && smallCost[p] > 2) { smallCost[p] = 2; smallPar[p] = w; }
                }
                u64 df = w > v ? w - v : v - w;
                if (df >= 1 && df <= SMALL_MAX && smallCost[df] > 2) { smallCost[df] = 2; smallPar[df] = w; }
                if (v > 1 && w > v && w % v == 0) {
                    u64 q = w / v; if (q <= SMALL_MAX && smallCost[q] > 2) { smallCost[q] = 2; smallPar[q] = w; }
                }
                if (w > 1 && v > w && v % w == 0) {
                    u64 q = v / w; if (q <= SMALL_MAX && smallCost[q] > 2) { smallCost[q] = 2; smallPar[q] = w; }
                }
            }
        }
    }

    u64 s2Parent(u64 y) const {
        if (y <= SMALL_MAX && smallCost[y] == 2) return smallPar[y];
        for (u64 v : V) {
            u64 hit = 0;
            invOps(y, v, L, [&](u64 w, int) { if (!hit && w != y && inS1(w)) hit = w; });
            if (hit) return hit;
        }
        return 0;
    }

    bool exactUpTo3(u64 y, vector<u64>& seq, int maxOps) const {
        seq.clear();
        if (inV(y)) return true;
        if (maxOps >= 1 && inS1(y)) { seq = {y}; return true; }
        if (maxOps >= 2) {
            u64 w = s2Parent(y);
            if (w) { seq = {w, y}; return true; }
        }
        if (maxOps >= 3) {
            // (a) y = w1 op w2 (w1, w2 in S1)
            size_t ns1 = S1.size(), stride = ns1 > 4000 ? ns1 / 4000 : 1;
            for (size_t i = 0; i < ns1; i += stride) {
                u64 w1 = S1[i];
                if (w1 < y && y - w1 >= w1 && inS1(y - w1)) { seq = {w1, y - w1, y}; return true; }
                if (w1 <= L - y && inS1(y + w1)) { seq = {w1, y + w1, y}; return true; }
                if (w1 > 1 && (u128)w1 * w1 <= y && y % w1 == 0 && inS1(y / w1)) { seq = {w1, y / w1, y}; return true; }
            }
            // (b) y = z op v with z in S2 (incl O(1) smallCost==2!)
            for (u64 v : V) {
                bool ok = false;
                invOps(y, v, L, [&](u64 z, int) {
                    if (ok || z == y || inV(z)) return;
                    u64 w1 = s2Parent(z);
                    if (w1 && w1 != y) { seq = {w1, z, y}; ok = true; }
                });
                if (ok) return true;
            }
        }
        return false;
    }

    struct Plan { u64 goal = 0; int cost = 999; vector<u64> seq; };

    // Multi-Scale Quotient + Balanced D*D + O(1) SmallCost Backward Beam!
    // Always finds a short exact path even for 60-bit targets from |V|=2!
    Plan backwardBeam(u64 G, int maxAllowedCost) {
        Plan best; best.goal = G; best.cost = maxAllowedCost + 1;
        if (inV(G)) { best.cost = 0; return best; }
        vector<u64> qseq;
        if (exactUpTo3(G, qseq, min(3, maxAllowedCost))) { best.cost = (int)qseq.size(); best.seq = move(qseq); return best; }

        struct BNode { u64 cur; int sufOps; double est; vector<u64> suffix; };
        auto estOps = [&](u64 x) -> double {
            int qc = quickCost(x);
            if (qc <= 2) return (double)qc;
            double div = V.size() < 15 ? 6.0 : V.size() < 50 ? 7.5 : 8.8;
            return max(2.5, (double)bitLen(x) / div);
        };

        // Pre-pick a compact multi-scale divisor pool from D (values across bit bands [3..32])
        // so quotient division y = d * q +- r works smoothly at EVERY scale!
        vector<u64> divPool;
        divPool.reserve(96);
        for (u64 v : V) if (v >= 2 && bitLen(v) <= 34) divPool.push_back(v);
        // Add up to 48 well-spaced S1 divisors spanning 4..28 bits
        if (!S1.empty()) {
            for (int b = 4; b <= 28; b += 2) {
                size_t lo = nearD.lb(1ULL << b);
                size_t hi = nearD.lb(min<u64>(L, 1ULL << (b + 2)));
                if (hi > lo) {
                    int take = min<int>(4, (int)(hi - lo));
                    for (int k = 0; k < take; k++) {
                        u64 cand = D[lo + (hi - lo) * k / take];
                        if (cand >= 3 && inS1(cand)) divPool.push_back(cand);
                    }
                }
            }
        }
        sort(divPool.begin(), divPool.end());
        divPool.erase(unique(divPool.begin(), divPool.end()), divPool.end());

        vector<BNode> beam;
        beam.push_back({G, 0, estOps(G), {}});
        size_t nd = D.size();

        for (int depth = 0; depth < cfg.maxDepth && !beam.empty(); depth++) {
            vector<BNode> nextBeam;
            unordered_set<u64> seenCur;

            for (auto& bn : beam) {
                if (bn.sufOps + 1 >= best.cost) continue;
                u64 y = bn.cur;

                auto closeWith = [&](const vector<u64>& pref, const vector<u64>& extraSuf) {
                    vector<u64> full;
                    unordered_set<u64> has;
                    for (u64 x : pref) if (!inV(x) && has.insert(x).second) full.push_back(x);
                    for (u64 x : extraSuf) if (!inV(x) && has.insert(x).second) full.push_back(x);
                    for (u64 x : bn.suffix) if (!inV(x) && has.insert(x).second) full.push_back(x);
                    if ((int)full.size() < best.cost) { best.cost = (int)full.size(); best.seq = move(full); }
                };

                // O(1) smallCost closure or <= 2/3 op closure
                int qcY = quickCost(y);
                if (qcY <= 2 && bn.sufOps + qcY < best.cost) {
                    vector<u64> pref; appendQuick(y, pref);
                    closeWith(pref, {});
                    continue;
                }
                if (depth > 0) {
                    int remB = min(2, best.cost - bn.sufOps - 1);
                    vector<u64> pref;
                    if (remB >= 1 && exactUpTo3(y, pref, remB)) { closeWith(pref, {}); continue; }
                }

                auto pushChild = [&](u64 nc, vector<u64> addSuf) {
                    if (nc == 0 || nc > L || nc == y) return;
                    int newSuf = bn.sufOps + (int)addSuf.size();
                    if (newSuf >= best.cost) return;
                    int qc = quickCost(nc);
                    if (qc <= 2) {
                        if (newSuf + qc < best.cost) {
                            vector<u64> pref; appendQuick(nc, pref);
                            closeWith(pref, addSuf);
                        }
                        return;
                    }
                    if (newSuf + 2 >= best.cost) return;
                    double est = newSuf + estOps(nc) + cfg.noise * 0.35 * rng.u();
                    if (est > best.cost + 3.0) return;
                    if (!seenCur.insert(nc).second) return;
                    vector<u64> nsuf = move(addSuf);
                    nsuf.insert(nsuf.end(), bn.suffix.begin(), bn.suffix.end());
                    nextBeam.push_back({nc, newSuf, est, move(nsuf)});
                };

                // 1) Additive reduction: y = d +- nc (nearest d in D)
                {
                    size_t pos = nearD.lb(y);
                    for (int k = -2; k <= 2; k++) {
                        if ((i64)pos + k < 0 || pos + k >= nd) continue;
                        u64 d = D[pos + k]; if (d == y) continue;
                        u64 nc = d > y ? d - y : y - d;
                        if (bitLen(nc) < bitLen(y)) {
                            vector<u64> as; if (!inV(d)) as.push_back(d); as.push_back(y);
                            pushChild(nc, move(as));
                        }
                    }
                }

                // 2) Multi-Scale Quotient Division y = d * q +- r WITH O(1) smallCost[r]!!
                //    (Works EVEN when r is NOT yet in D, AND shaves 8..28 bits per step!)
                struct QC { double sc; u64 nc; vector<u64> as; };
                vector<QC> qcs;
                for (u64 d : divPool) {
                    if (d < 2 || d >= y) continue;
                    int cd = inV(d) ? 0 : 1;
                    u64 q0 = y / d;
                    for (u64 q : {q0, q0 + 1}) {
                        if (q < 2 || q > L / d) continue;
                        u64 prod = d * q;
                        u64 r = prod > y ? prod - y : y - prod;
                        int cr = (r == 0) ? 0 : quickCost(r);
                        if (cr <= 2) {
                            vector<u64> as;
                            if (cd) as.push_back(d);
                            if (r == 0) {
                                as.push_back(y);
                                qcs.push_back({log2d(q) + (double)as.size() * 4.5, q, move(as)});
                            } else {
                                appendQuick(r, as);
                                if (!inV(prod)) as.push_back(prod);
                                as.push_back(y);
                                qcs.push_back({log2d(q) + (double)as.size() * 4.5, q, move(as)});
                            }
                        }
                    }
                    // Also check V * D near-product remainder r = |y - d * p| for p in D nearest to q0
                    if (cd == 0 && q0 >= 2) {
                        size_t j = nearD.lb(q0); u64 Ld = L / d;
                        for (int dd = -2; dd <= 2; dd++) {
                            if ((i64)j + dd < 0 || j + dd >= nd) continue;
                            u64 p = D[j + dd]; if (p < 2 || p > Ld) continue;
                            u64 Pv = d * p; if (Pv == y) continue;
                            u64 r = Pv > y ? Pv - y : y - Pv;
                            int cr = quickCost(r);
                            if (cr <= 2) {
                                vector<u64> as;
                                if (!inV(p)) as.push_back(p);
                                if (!inV(Pv)) as.push_back(Pv);
                                as.push_back(y);
                                pushChild(r, move(as));
                            } else if (bitLen(r) + 3 < bitLen(y)) {
                                vector<u64> as;
                                if (!inV(p)) as.push_back(p);
                                if (!inV(Pv)) as.push_back(Pv);
                                as.push_back(y);
                                qcs.push_back({log2d(r) + (double)as.size() * 6.0, r, move(as)});
                            }
                        }
                    }
                }
                if (qcs.size() > 10) {
                    nth_element(qcs.begin(), qcs.begin() + 10, qcs.end(), [](const QC& a, const QC& b) { return a.sc < b.sc; });
                    qcs.resize(10);
                }
                for (auto& qc : qcs) pushChild(qc.nc, move(qc.as));

                // 3) Balanced D * D near-product scan at depth <= 1 WITH O(1) smallCost[R] AND +-2 neighbors!!
                if (depth <= 1 && bitLen(y) >= 16 && nd >= 10) {
                    u64 rt = (u64)sqrtl((long double)y) + 2;
                    size_t lo = nearD.lb(2), hi = min(nearD.lb(rt), nd);
                    if (lo < hi) {
                        size_t stride = (hi - lo) > 2000 ? (hi - lo) / 2000 : 1;
                        size_t j = min(nearD.lb(y / D[lo] + 1), nd - 1);
                        struct PC { u64 R, P, A, B; };
                        vector<PC> bestP; bestP.reserve(16); u64 wk = ~0ULL;
                        for (size_t i = lo; i < hi; i += stride) {
                            u64 B = D[i], q = y / B;
                            while (j > 0 && D[j] > q) j--;
                            for (int off = -1; off <= 2; off++) {
                                if ((i64)j + off < 0 || j + off >= nd) continue;
                                u64 A = D[j + off];
                                if (A < 2 || A > L / B) continue;
                                u64 Pv = A * B, R = Pv > y ? Pv - y : y - Pv;
                                int cr = (R == 0) ? 0 : quickCost(R);
                                if (cr <= 2) {
                                    vector<u64> as;
                                    if (!inV(A)) as.push_back(A);
                                    if (!inV(B) && B != A) as.push_back(B);
                                    if (R == 0) { as.push_back(y); closeWith({}, as); }
                                    else {
                                        if (!inV(Pv)) as.push_back(Pv);
                                        as.push_back(y);
                                        pushChild(R, move(as));
                                    }
                                } else if (off >= 0 && off <= 1 && (bestP.size() < 6 || R < wk)) {
                                    bestP.push_back({R, Pv, A, B});
                                    if (bestP.size() >= 14) {
                                        nth_element(bestP.begin(), bestP.begin() + 6, bestP.end(), [](const PC& a, const PC& b) { return a.R < b.R; });
                                        bestP.resize(6); wk = 0; for (auto& c : bestP) wk = max(wk, c.R);
                                    }
                                }
                            }
                        }
                        if (bestP.size() > 6) {
                            nth_element(bestP.begin(), bestP.begin() + 6, bestP.end(), [](const PC& a, const PC& b) { return a.R < b.R; });
                            bestP.resize(6);
                        }
                        for (auto& c : bestP) {
                            if (bitLen(c.R) + 4 < bitLen(y)) {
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
                            [](const BNode& a, const BNode& b) { return a.est < b.est; });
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
            if (!ok) {
                for (u64 a : V) { invOps(x, a, L, [&](u64 b, int) { if (inV(b)) ok = true; }); if (ok) break; }
            }
            if (!ok) return added > 0;
            addVal(x); added++;
        }
        return added > 0;
    }

    // Compact bootstrap ONLY when V has tiny values (ensures we have 1, small powers, and ~2^(B/2) anchors!)
    void smartBootstrap() {
        if (medTbits < 24) return;
        // Step 1: if 1 not in V and small numbers missing, create 1 and 2-3 small rungs (only 2-4 ops!)
        if (!inV(1) && V.back() > 32 && (cfg.mode == 0 || cfg.mode == 2)) addVal(1);
        int wantHalf = medTbits / 2;
        vector<u64> sqrts; for (u64 t : U) sqrts.push_back((u64)sqrtl((long double)t));
        sort(sqrts.begin(), sqrts.end());
        u64 medSqrt = sqrts[sqrts.size() / 2];

        int maxBoot = (cfg.mode == 2) ? 7 : (cfg.mode == 0 ? 5 : 3);
        for (int step = 0; step < maxBoot && !U.empty(); step++) {
            rebuildS1AndSmall();
            bool anyT = false;
            for (u64 t : vector<u64>(U)) if (inS1(t)) { addVal(t); anyT = true; }
            if (anyT) continue;
            int nearH = 0;
            for (u64 v : V) if (bitLen(v) >= wantHalf - 3 && bitLen(v) <= wantHalf + 4) nearH++;
            if (nearH >= 2) break;

            int curMaxB = bitLen(V.back());
            u64 bestW = 0; double bestSc = -1e18;
            for (u64 w : S1) {
                int bl = bitLen(w);
                double sc = sh.hubSet.count(w) ? 30.0 : 0.0;
                if (curMaxB < wantHalf) {
                    int goalB = min(wantHalf + 1, max(curMaxB + 2, curMaxB * 2));
                    sc += 12.0 - 1.5 * abs(bl - goalB);
                    if (bl >= wantHalf - 3 && bl <= wantHalf + 3) {
                        double rd = abs((double)w - (double)medSqrt) / max(1.0, (double)medSqrt);
                        sc += 8.0 / (1.0 + 3.0 * rd);
                    }
                } else {
                    int goalB = (step % 2 == 0) ? wantHalf : max(6, wantHalf / 2);
                    sc += 10.0 - 1.5 * abs(bl - goalB);
                }
                sc += cfg.noise * 4.0 * rng.u();
                if (sc > bestSc) { bestSc = sc; bestW = w; }
            }
            if (!bestW) break;
            addVal(bestW);
        }
    }

    // Guaranteed-terminating binary/radix fallback for any single target t
    void fallbackSolveTarget(u64 t) {
        if (!inV(1)) addVal(1);
        if (!inV(2) && 2 <= L) addVal(2);
        // Build largest powers of 2 needed OR divide by largest V element < sqrt(t)
        u64 base = 2;
        for (u64 v : V) if (v > base && v <= 4096) base = v;
        vector<u64> digits;
        u64 x = t;
        while (x > 0) { digits.push_back(x % base); x /= base; }
        // Build any missing digits via binary doubling
        auto buildSmall = [&](u64 d) {
            if (d == 0 || inV(d)) return;
            vector<u64> seq; u64 y = d;
            while (y > 0 && !inV(y)) { seq.push_back(y); y = (y & 1) ? (y - 1) : (y / 2); }
            for (int i = (int)seq.size() - 1; i >= 0; i--) addVal(seq[i]);
        };
        u64 acc = 0;
        for (int i = (int)digits.size() - 1; i >= 0; i--) {
            if (acc > 0) {
                acc *= base;
                addVal(acc);
            }
            if (digits[i] > 0) {
                buildSmall(digits[i]);
                acc += digits[i];
                addVal(acc);
            }
        }
    }

    bool synthesize() {
        V.clear(); Vord.clear(); vset.clear();
        for (u64 s : P.start) if (!inV(s)) { vset.insert(s); V.push_back(s); }
        sort(V.begin(), V.end());
        U.clear();
        for (u64 t : P.targets) if (!inV(t)) U.push_back(t);
        sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
        if (U.empty()) return true;

        // Hidden-base first on structured puzzles
        if (!sh.hubs.empty() && sh.hubs[0].second > 30.0) {
            int nH = (cfg.mode == 1) ? min<int>(2, (int)sh.hubs.size()) : 1;
            for (int hi = 0; hi < nH; hi++) {
                u64 H = sh.hubs[hi].first;
                if (sh.hubs[hi].second < 30.0 || inV(H)) continue;
                rebuildS1AndSmall();
                Plan pl = backwardBeam(H, 14);
                if (pl.cost <= 14 && !pl.seq.empty()) commitPlan(pl.seq);
            }
        } else {
            smartBootstrap();
        }

        int safety = 0;
        while (!U.empty() && (int)V.size() < 430 && ++safety < 220) {
            rebuildS1AndSmall();

            // 1. Free 1-op targets
            bool any1 = false;
            for (u64 t : vector<u64>(U)) if (inS1(t)) { addVal(t); any1 = true; }
            if (any1) continue;

            // 2. 2-op targets (prefer shared intermediate)
            vector<pair<u64, u64>> twoOps;
            for (u64 t : U) {
                for (u64 v : V) invOps(t, v, L, [&](u64 w, int) { if (w != t && inS1(w)) twoOps.push_back({t, w}); });
            }
            if (!twoOps.empty()) {
                unordered_map<u64, int> wc;
                for (auto& pr : twoOps) wc[pr.second]++;
                int bi = 0; double bs = -1e18;
                for (size_t i = 0; i < twoOps.size(); i++) {
                    double sc = 6.0 * wc[twoOps[i].second] + (sh.hubSet.count(twoOps[i].second) ? 4.0 : 0.0)
                                + 0.1 * bitLen(twoOps[i].first) + cfg.noise * rng.u();
                    if (sc > bs) { bs = sc; bi = (int)i; }
                }
                addVal(twoOps[bi].second);
                addVal(twoOps[bi].first);
                continue;
            }

            // 3. Multi-target Backward Beam!
            vector<u64> goals = U;
            if (cfg.mode == 3) reverse(goals.begin(), goals.end());
            else if (cfg.mode == 2) for (size_t i = goals.size(); i > 1; i--) swap(goals[i - 1], goals[rng(i)]);
            u64 extraHub = 0;
            if (!sh.hubs.empty() && !inV(sh.hubs[0].first) && sh.hubs[0].second > 28.0) {
                extraHub = sh.hubs[0].first;
                goals.push_back(extraHub);
            }

            vector<Plan> plans; plans.reserve(goals.size());
            int minCost = 22;
            for (u64 g : goals) {
                int cap = min(20, minCost + 3);
                Plan pl = backwardBeam(g, cap);
                if (pl.cost <= cap && !pl.seq.empty()) {
                    if (g != extraHub && pl.cost < minCost) minCost = pl.cost;
                    plans.push_back(move(pl));
                }
            }
            if (plans.empty()) {
                // Grow V with a productive mid-scale or power-of-2 value so backwardBeam succeeds next step!
                if (!inV(1) && inS1(1)) { addVal(1); continue; }
                if (!inV(2) && inS1(2)) { addVal(2); continue; }
                // Pick largest product in S1 below sqrt(maxU) to climb rapidly
                u64 want = (u64)sqrtl((long double)U.back());
                size_t p = nearD.lb(want);
                u64 pick = 0;
                if (p < D.size() && inS1(D[p])) pick = D[p];
                else if (p > 0 && inS1(D[p - 1])) pick = D[p - 1];
                else if (!S1.empty()) pick = S1[rng(S1.size())];
                if (!pick) break;
                addVal(pick);
                continue;
            }

            // 4. Shared Middle-Layer Intersection across ALL target plans!
            unordered_map<u64, int> sharedCnt;
            for (auto& pl : plans) {
                unordered_set<u64> uniq(pl.seq.begin(), pl.seq.end());
                for (u64 x : uniq) if (x != pl.goal) sharedCnt[x]++;
            }
            u64 bestShared = 0; int bestSC = 1; double bestSS = -1e18;
            for (auto& kv : sharedCnt) {
                if (kv.second >= 2 && inS1(kv.first)) {
                    double sc = kv.second * 10.0 + 0.15 * bitLen(kv.first) + cfg.noise * rng.u();
                    if (kv.second > bestSC || (kv.second == bestSC && sc > bestSS)) {
                        bestSC = kv.second; bestSS = sc; bestShared = kv.first;
                    }
                }
            }
            if (bestShared) { addVal(bestShared); continue; }

            int bi = 0; double bestEff = 1e18;
            for (size_t i = 0; i < plans.size(); i++) {
                auto& pl = plans[i];
                double eff = (double)pl.cost;
                if (pl.goal == extraHub) eff -= 2.5;
                int midCnt = 0;
                for (u64 x : pl.seq) {
                    if (x == pl.goal) continue;
                    int sc = sharedCnt[x];
                    if (sc >= 2) eff -= cfg.shareBonus * (sc - 1);
                    int bl = bitLen(x);
                    if (bl >= 12 && bl <= maxTbits - 8) midCnt++;
                }
                eff -= 0.12 * midCnt;
                if (cfg.mode == 3) eff -= 0.04 * bitLen(pl.goal);
                eff += cfg.noise * rng.u();
                if (eff < bestEff) { bestEff = eff; bi = (int)i; }
            }
            auto& ch = plans[bi];
            if (cfg.mode == 2 && (int)V.size() < 40 && ch.cost >= 6 && ch.seq.size() >= 3) {
                vector<u64> pref(ch.seq.begin(), ch.seq.begin() + 2);
                commitPlan(pref);
            } else {
                commitPlan(ch.seq);
            }
        }
        // Guaranteed fallback for any remaining target!
        for (u64 t : vector<u64>(U)) fallbackSolveTarget(t);
        return U.empty();
    }
};

// ============================================================================
// I/O & Clean-Room Multi-Lineage Driver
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
        Puzzle p; p.id = id;
        p.start = parseList(line.substr(a1, b1 - a1 + 1));
        p.targets = parseList(line.substr(a2, b2 - a2 + 1));
        size_t c3 = line.find(',', b2), c4 = line.find(',', c3 + 1);
        p.L = stoull(line.substr(c3 + 1, c4 - c3 - 1));
        p.regs = stoi(line.substr(c4 + 1));
        out[id] = p;
    }
    return out;
}
static map<string, int> loadRefLengths(const string& path) {
    map<string, int> out;
    if (path.empty()) return out;
    ifstream f(path); string line; getline(f, line);
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(','); string id = line.substr(0, c1);
        int cnt = 0;
        for (size_t p = c1 + 1; (p = line.find("[\"", p)) != string::npos; p += 2) cnt++;
        if (cnt == 0) for (size_t p = c1 + 1; (p = line.find("[\"\"", p)) != string::npos; p += 3) cnt++;
        out[id] = cnt;
    }
    return out;
}

int main(int argc, char** argv) {
    string puzPath, refPath, idsPath, outPath;
    int threads = 3, lineages = 6, beamW = 16, maxDepth = 7;
    double polishSecs = 15.0, shi = 1.5, slo = 0.015;
    u64 seedBase = 42;

    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--ref") refPath = nx();
        else if (a == "--ids") idsPath = nx();
        else if (a == "--out") outPath = nx();
        else if (a == "--threads") threads = stoi(nx());
        else if (a == "--lineages") lineages = stoi(nx());
        else if (a == "--beam") beamW = stoi(nx());
        else if (a == "--depth") maxDepth = stoi(nx());
        else if (a == "--polish") polishSecs = stod(nx());
        else if (a == "--shi") shi = stod(nx());
        else if (a == "--slo") slo = stod(nx());
        else if (a == "--seed") seedBase = stoull(nx());
    }
    threads = max(1, min(threads, 3));

    auto P = loadPuzzles(puzPath);
    auto REF = loadRefLengths(refPath);
    vector<string> ids;
    if (!idsPath.empty()) {
        ifstream f(idsPath); string s;
        while (f >> s) if (P.count(s)) ids.push_back(s);
    } else {
        for (auto& kv : P) ids.push_back(kv.first);
    }

    FILE* fo = outPath.empty() ? nullptr : fopen(outPath.c_str(), "a");
    atomic<int> nextIdx(0);
    mutex mtx;
    int totRaw = 0, totFinal = 0, totRef = 0, totBeatRef = 0, totSavedVsRef = 0, totFail = 0;

    auto worker = [&]() {
        for (;;) {
            int idx = nextIdx++;
            if (idx >= (int)ids.size()) break;
            const string& pid = ids[idx];
            const Puzzle& p = P[pid];
            int refLen = REF.count(pid) ? REF[pid] : 0;
            double t0 = nowSec();

            vector<Ins> bestProg;
            int bestLen = 1 << 30;
            vector<u64> bestUnsched;
            int bestUnschedLen = 1 << 30;
            int bestRaw = 1 << 30;

            if (p.L <= 40 && solveTinyBFS(p, bestProg)) {
                bestLen = bestRaw = bestUnschedLen = (int)bestProg.size();
            } else {
                StructHubs sh; sh.extract(p);
                struct Lin { int len; vector<u64> vals; };
                vector<Lin> pool;

                for (int li = 0; li < lineages; li++) {
                    UltraParams up;
                    up.seed = seedBase * 10007ULL + idx * 131ULL + li * 23ULL + 5;
                    up.mode = li % 4;
                    up.beamW = beamW;
                    up.maxDepth = maxDepth;
                    up.noise = 0.08 + 0.12 * (li % 4);
                    UltraCtor ctor(p, sh, up);
                    if (!ctor.synthesize()) continue;
                    FastEngine eng(p, up.seed + 999);
                    if (!eng.loadSet(ctor.Vord)) continue;
                    int bp = eng.cost(); vector<u64> bs = eng.curSetOrdered();
                    for (int r = 0; r < 5; r++) {
                        eng.loadSet(ctor.Vord);
                        eng.pruneAll(false);
                        if (eng.cost() < bp) { bp = eng.cost(); bs = eng.curSetOrdered(); }
                    }
                    pool.push_back({bp, move(bs)});
                }
                sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });

                // Multi-lineage clean-room UNION-PRUNE CROSSOVER!
                vector<Lin> xpool;
                int nt = min(3, (int)pool.size());
                for (int i = 0; i < nt; i++) {
                    for (int j = i + 1; j < nt; j++) {
                        vector<u64> uni = pool[i].vals;
                        unordered_set<u64> seen(uni.begin(), uni.end());
                        for (u64 v : pool[j].vals) if (seen.insert(v).second) uni.push_back(v);
                        if ((int)uni.size() >= MAX_SLOTS - 16) continue;
                        FastEngine eng(p, seedBase + i * 41 + j * 97 + idx);
                        int bp = 1 << 30; vector<u64> bs;
                        for (int r = 0; r < 8; r++) {
                            if (!eng.loadSet(uni)) break;
                            eng.pruneAll(false);
                            if (eng.cost() < bp) { bp = eng.cost(); bs = eng.curSetOrdered(); }
                        }
                        if (bp < (1 << 30)) xpool.push_back({bp, move(bs)});
                    }
                }
                for (auto& x : xpool) pool.push_back(move(x));
                sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });

                if (!pool.empty()) {
                    bestRaw = pool[0].len;
                    int nPol = (polishSecs > 0.0 && pool.size() >= 2) ? 2 : 1;
                    double perSecs = polishSecs / nPol;
                    for (int k = 0; k < nPol; k++) {
                        FastEngine eng(p, seedBase * 7919ULL + idx * 997ULL + k * 37ULL + 11);
                        if (!eng.loadSet(pool[k].vals)) continue;
                        eng.anneal(perSecs, shi, slo, bestProg, bestLen, bestUnsched, bestUnschedLen);
                    }
                    // Fallback: try scheduling any pool lineage if still empty
                    for (size_t k = 0; k < pool.size() && bestProg.empty(); k++) {
                        FastEngine eng(p, seedBase + idx * 53 + k * 19);
                        if (!eng.loadSet(pool[k].vals)) continue;
                        vector<Ins> tmp;
                        if (eng.registerRepair(tmp, 4.0)) { bestLen = (int)tmp.size(); bestProg = move(tmp); }
                    }
                }
            }

            double el = nowSec() - t0;
            lock_guard<mutex> g(mtx);
            if (!bestProg.empty() && validateProg(p, bestProg) == bestLen) {
                totRaw += bestRaw; totFinal += bestLen; totRef += refLen;
                bool beat = refLen > 0 && bestLen < refLen;
                if (beat) { totBeatRef++; totSavedVsRef += (refLen - bestLen); }
                if (fo) {
                    fprintf(fo, "R %s %d %d\n", pid.c_str(), refLen, bestLen);
                    for (auto& I : bestProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                    fflush(fo);
                }
                double gap = refLen > 0 ? 100.0 * (bestLen - refLen) / refLen : 0.0;
                printf("%s ref=%3d | raw=%3d -> unsched=%3d -> clean=%3d (%+5.1f%%) %s %.1fs\n",
                       pid.c_str(), refLen, bestRaw, bestUnschedLen, bestLen, gap, beat ? "BEAT_REF!!" : "", el);
            } else {
                totFail++;
                printf("%s ref=%3d | FAILED_SCHED raw=%3d unsched=%3d %.1fs\n", pid.c_str(), refLen, bestRaw, bestUnschedLen, el);
            }
            fflush(stdout);
        }
    };

    vector<thread> th;
    for (int i = 0; i < threads; i++) th.emplace_back(worker);
    for (auto& t : th) t.join();
    if (fo) fclose(fo);
    printf("SUMMARY n=%zu fail=%d rawTot=%d cleanTot=%d refTot=%d gap=%+.2f%% beatRef=%d savedVsRef=%d\n",
           ids.size(), totFail, totRaw, totFinal, totRef,
           totRef > 0 ? 100.0 * (totFinal - totRef) / totRef : 0.0, totBeatRef, totSavedVsRef);
    return 0;
}
