// =================================================================================================
// CLEAN-ROOM SANTA 2026 SOLVER: Number-Theoretic / LLL / ACD / Exact-Division + Backward-Beam
// Constructor + Adaptive Molten Parallel-Tempering Replica-Exchange + 48-Register Scheduler/Repair
// =================================================================================================
// 100% clean-room standalone C++20 implementation. Zero public programs, zero vendor dependencies.
// Starts strictly from puzzles.csv (starting_values, targets, value_limit, registers).
// Strictly enforces: <=48 registers, positive integers in [1, value_limit], a > b for '-',
// exact division (b > 0 && a % b == 0), <=4096 instructions, all targets covered.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;

using u64 = uint64_t;
using i64 = int64_t;
using ll = long long;
using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;
using u128 = unsigned __int128;
using i128 = __int128;

static constexpr int MAX_VALS = 1024;
static constexpr int MAX_REGS = 48;
static constexpr int WORDS = MAX_VALS / 64; // 16

static inline double nowSec() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x9E3779B97F4A7C15ULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (next() >> 11) * 0x1.0p-53; }
};

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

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

// Exact referee verifying all competition rules
static int validateProg(const Puzzle& P, const vector<Ins>& prog) {
    if (prog.size() > 4096) return -1;
    u64 R[48] = {};
    bool def[48] = {};
    for (size_t i = 0; i < P.start.size() && i < 48; i++) {
        R[i] = P.start[i];
        def[i] = true;
    }
    unordered_set<u64> need(P.targets.begin(), P.targets.end());
    for (u64 s : P.start) need.erase(s);
    for (const Ins& I : prog) {
        if (I.a < 0 || I.a >= P.regs || I.b < 0 || I.b >= P.regs || I.d < 0 || I.d >= P.regs) return -1;
        if (!def[I.a] || !def[I.b]) return -1;
        u64 x = R[I.a], y = R[I.b], v = 0;
        if (I.op == '+') {
            u128 s = (u128)x + y;
            if (s > P.L) return -1;
            v = (u64)s;
        } else if (I.op == '-') {
            if (x <= y) return -1;
            v = x - y;
        } else if (I.op == '*') {
            u128 p = (u128)x * y;
            if (p > P.L) return -1;
            v = (u64)p;
        } else if (I.op == '/') {
            if (y == 0 || x % y != 0) return -1;
            v = x / y;
        } else {
            return -1;
        }
        if (v == 0 || v > P.L) return -1;
        R[I.d] = v;
        def[I.d] = true;
        need.erase(v);
    }
    return need.empty() ? (int)prog.size() : -1;
}

template <class F>
static inline void fwdOps(u64 a, u64 b, u64 L, F&& f) {
    if (a <= L - b) f(a + b);
    if (a > b) f(a - b);
    else if (b > a) f(b - a);
    if (a > 1 && b > 1) {
        if (a <= L / b) f(a * b);
        if (a > b) { if (a % b == 0) f(a / b); }
        else if (b > a) { if (b % a == 0) f(b / a); }
    }
}

template <class F>
static inline void invOps(u64 y, u64 d, u64 L, F&& f) {
    if (y > d) f(y - d);
    else if (d > y) f(d - y);
    if (y <= L - d) f(y + d);
    if (d > 1) {
        if (y % d == 0 && y / d > 1) f(y / d);
        if (d > y && d % y == 0) f(d / y);
        if (y <= L / d) f(y * d);
    }
}

static inline char opForOrdered(u64 a, u64 b, u64 v, u64 L) {
    if (a <= L - b && a + b == v) return '+';
    if (a > b && a - b == v) return '-';
    if (b > 0 && a <= L / b && a * b == v) return '*';
    if (b > 0 && a % b == 0 && a / b == v) return '/';
    return 0;
}

// Fast open-addressing u64 -> u32 hash map (0 key not stored)
struct FastHash {
    vector<u64> keys;
    vector<u32> vals;
    vector<u32> used;
    u64 mask = 0;
    void init(int bits) {
        size_t sz = 1ULL << bits;
        if (keys.size() != sz) {
            keys.assign(sz, 0);
            vals.assign(sz, 0);
            used.clear();
        } else clear();
        mask = sz - 1;
    }
    void clear() {
        for (u32 idx : used) { keys[idx] = 0; vals[idx] = 0; }
        used.clear();
    }
    inline u32 get(u64 k) const {
        size_t i = mix64(k) & mask;
        while (keys[i]) {
            if (keys[i] == k) return vals[i];
            i = (i + 1) & mask;
        }
        return 0;
    }
    inline bool has(u64 k) const { return get(k) != 0; }
    void grow() {
        size_t newSz = keys.size() ? keys.size() * 2 : 1024;
        vector<u64> nk(newSz, 0);
        vector<u32> nv(newSz, 0);
        vector<u32> nu; nu.reserve(used.size());
        u64 nmask = newSz - 1;
        for (u32 idx : used) {
            u64 k = keys[idx];
            u32 v = vals[idx];
            if (!k || !v) continue;
            size_t i = mix64(k) & nmask;
            while (nk[i]) i = (i + 1) & nmask;
            nk[i] = k; nv[i] = v; nu.push_back((u32)i);
        }
        keys.swap(nk); vals.swap(nv); used.swap(nu); mask = nmask;
    }
    inline void setIfAbsent(u64 k, u32 v) {
        if (used.size() * 4 >= keys.size() * 3) grow();
        size_t i = mix64(k) & mask;
        while (keys[i]) {
            if (keys[i] == k) return;
            i = (i + 1) & mask;
        }
        keys[i] = k; vals[i] = v; used.push_back((u32)i);
    }
    inline u32 addCount(u64 k, int delta) {
        if (delta > 0 && used.size() * 4 >= keys.size() * 3) grow();
        size_t i = mix64(k) & mask;
        while (keys[i]) {
            if (keys[i] == k) {
                int nv = (int)vals[i] + delta;
                vals[i] = nv > 0 ? (u32)nv : 0;
                return vals[i];
            }
            i = (i + 1) & mask;
        }
        if (delta > 0) {
            keys[i] = k; vals[i] = (u32)delta; used.push_back((u32)i);
            return (u32)delta;
        }
        return 0;
    }
};

// ==================== 1. NUMBER-THEORETIC ANALYZER (Miller-Rabin, Pollard-Rho, LLL-ACD, LCM Hubs) ====================

static inline u64 mulmod64(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static u64 powmod64(u64 a, u64 e, u64 m) {
    u64 r = 1; a %= m;
    while (e) { if (e & 1) r = mulmod64(r, a, m); a = mulmod64(a, a, m); e >>= 1; }
    return r;
}
static bool isPrime64(u64 n) {
    if (n < 2) return false;
    static const u64 sm[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (u64 p : sm) { if (n == p) return true; if (n % p == 0) return false; }
    u64 d = n - 1; int s = __builtin_ctzll(d); d >>= s;
    static const u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = powmod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; r++) {
            x = mulmod64(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}
static u64 pollardBrent(u64 n, Rng& rng) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (int att = 0; att < 6; att++) {
        u64 c = 1 + rng(n - 1), y = 1 + rng(n - 1);
        u64 m = 64, g = 1, r = 1, q = 1, x = 0, ys = 0;
        auto f = [&](u64 v) { return (mulmod64(v, v, n) + c) % n; };
        int steps = 0;
        while (g == 1 && steps < 8000) {
            x = y;
            for (u64 i = 0; i < r; i++) y = f(y);
            u64 k = 0;
            while (k < r && g == 1) {
                ys = y;
                u64 lim = min(m, r - k);
                for (u64 i = 0; i < lim; i++) {
                    y = f(y);
                    u64 diff = x > y ? x - y : y - x;
                    q = mulmod64(q, diff ? diff : 1, n);
                }
                g = std::gcd(q, n);
                k += m; steps += (int)lim;
            }
            r <<= 1;
        }
        if (g == n) {
            do { ys = f(ys); u64 diff = x > ys ? x - ys : ys - x; g = std::gcd(diff, n); } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return n;
}
static void factorize64(u64 n, vector<u64>& out, Rng& rng, int depth = 0) {
    if (n <= 1) return;
    static const u64 smallP[] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97};
    if (depth == 0) {
        for (u64 p : smallP) while (n % p == 0) { out.push_back(p); n /= p; }
        if (n <= 1) return;
    }
    if (isPrime64(n) || depth > 14) { out.push_back(n); return; }
    u64 d = pollardBrent(n, rng);
    if (d == n) { out.push_back(n); return; }
    factorize64(d, out, rng, depth + 1);
    factorize64(n / d, out, rng, depth + 1);
}

static void lllReduce(vector<vector<i128>>& B, double delta = 0.75) {
    int n = (int)B.size(), m = (int)B[0].size();
    vector<vector<double>> Bo(n, vector<double>(m)), mu(n, vector<double>(n));
    vector<double> Bn(n);
    auto gs = [&]() {
        for (int i = 0; i < n; i++) {
            for (int c = 0; c < m; c++) Bo[i][c] = (double)B[i][c];
            for (int j = 0; j < i; j++) {
                if (Bn[j] > 1e-18) {
                    double dot = 0;
                    for (int c = 0; c < m; c++) dot += Bo[i][c] * Bo[j][c];
                    mu[i][j] = dot / Bn[j];
                    for (int c = 0; c < m; c++) Bo[i][c] -= mu[i][j] * Bo[j][c];
                } else mu[i][j] = 0;
            }
            double s = 0; for (int c = 0; c < m; c++) s += Bo[i][c] * Bo[i][c];
            Bn[i] = s;
        }
    };
    gs();
    int k = 1, it = 0;
    while (k < n && it++ < 500) {
        for (int j = k - 1; j >= 0; j--) {
            if (fabs(mu[k][j]) > 0.5) {
                i64 q = llround(mu[k][j]);
                if (q != 0) {
                    for (int c = 0; c < m; c++) B[k][c] -= (i128)q * B[j][c];
                    gs();
                }
            }
        }
        if (Bn[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * Bn[k - 1]) k++;
        else { swap(B[k], B[k - 1]); gs(); k = max(k - 1, 1); }
    }
}

struct NTBank {
    FastHash hubMap;          // v -> priority (1..1000)
    vector<u64> topHubs;      // sorted by score descending
    vector<u64> primeSeedHubs; // top refined ACD bases & LCM hubs to build early!
    vector<pair<u64, u64>> relatedPairs;

    void build(const Puzzle& P, u64 seed) {
        Rng rng(seed ^ 0x517CC1B727220A95ULL);
        u64 L = P.L;
        vector<u64> T = P.targets;
        sort(T.begin(), T.end());
        T.erase(unique(T.begin(), T.end()), T.end());
        int m = (int)T.size();
        unordered_map<u64, double> score;
        auto addHub = [&](u64 v, double sc) {
            if (v < 2 || v > L) return;
            auto it = score.find(v);
            if (it == score.end() || sc > it->second) score[v] = sc;
        };

        // (A) Pairwise GCDs, small differences, exact-division LCM hubs
        for (int i = 0; i < m; i++) {
            u64 ti = T[i];
            for (int j = i + 1; j < m; j++) {
                u64 tj = T[j];
                u64 g = std::gcd(ti, tj);
                if (g >= 16 && g < ti) addHub(g, 10.0 + log2((double)g));
                u64 d = tj - ti;
                if (d >= 2 && d <= (1ULL << 22)) {
                    addHub(d, 14.0);
                    if (relatedPairs.size() < 200) relatedPairs.push_back({ti, tj});
                }
                u128 lcm = (u128)(ti / g) * tj;
                if (lcm <= L && lcm != tj) {
                    u64 Ph = (u64)lcm;
                    vector<u64> divs;
                    for (u64 t : T) if (Ph % t == 0) divs.push_back(t);
                    if (divs.size() >= 2) {
                        addHub(Ph, 18.0 * divs.size());
                        for (u64 t : divs) addHub(Ph / t, 7.0 * divs.size());
                        if (divs.size() >= 3 && primeSeedHubs.size() < 6) primeSeedHubs.push_back(Ph);
                        if (relatedPairs.size() < 200) relatedPairs.push_back({ti, tj});
                    }
                }
            }
        }

        // (B) CF + LLL-ACD hidden base detection + TRUE HUB REFINEMENT (gcd(q) scaling + median shift!)
        unordered_set<u64> candB;
        for (int i = 0; i < m; i++) {
            for (int j = i + 1; j < m; j++) {
                u64 a = T[i], b = T[j];
                u64 x = b, y = a, p0 = 0, p1 = 1, q0 = 1, q1 = 0;
                while (y > 0) {
                    u64 c = x / y, nx = y; y = x - c * y; x = nx;
                    u64 np = c * p1 + p0, nq = c * q1 + q0;
                    p0 = p1; p1 = np; q0 = q1; q1 = nq;
                    if (q1 > 64 || p1 > 2048) break;
                    if (q1 >= 1 && p1 > q1) { u64 B = (a + q1 / 2) / q1; if (B >= 256) candB.insert(B); }
                }
            }
        }
        if (m >= 5) {
            for (int st : {0, max(0, m / 2 - 2), max(0, m - 5)}) {
                int k = min(5, m - st); if (k < 4) continue;
                u64 t0 = T[st], R = max<u64>(1, t0 / 10000ULL);
                vector<vector<i128>> lat(k, vector<i128>(k, 0));
                lat[0][0] = R;
                for (int i = 1; i < k; i++) { lat[0][i] = T[st + i]; lat[i][i] = -(i128)t0; }
                lllReduce(lat);
                for (auto& row : lat) {
                    i128 v0 = row[0] < 0 ? -row[0] : row[0];
                    u64 q0 = (u64)(v0 / R);
                    if (q0 >= 1 && q0 <= 100000ULL) { u64 B = (t0 + q0 / 2) / q0; if (B >= 256) candB.insert(B); }
                }
            }
        }
        vector<pair<double, u64>> refinedACD;
        for (u64 B : candB) {
            if (B > L) continue;
            vector<pair<u64, u64>> expTQ;
            double gain = -log2((double)B);
            for (u64 t : T) {
                u64 q = (t + B / 2) / B;
                if (q >= 1 && q <= 10000ULL) {
                    u64 r = t > q * B ? t - q * B : q * B - t;
                    if (r <= max<u64>(256, B >> 7)) {
                        double g = log2((double)t) - log2((double)q) - log2((double)(2 * r + 1));
                        if (g > 4.0) { expTQ.push_back({t, q}); gain += g; }
                    }
                }
            }
            if (expTQ.size() < 2 || gain < 16.0) continue;
            // Refine B -> B_true = gcd(q)*B + best_shift
            u64 gq = 0;
            for (auto& pr : expTQ) gq = std::gcd(gq, pr.second);
            u64 B1 = ((u128)B * gq <= L) ? B * gq : B;
            if (B1 == B * gq && gq > 1) {
                for (auto& pr : expTQ) pr.second /= gq;
            }
            // Test candidate shifts from (t - q*B1) / q
            vector<i64> shifts; shifts.push_back(0);
            for (auto& pr : expTQ) {
                i128 diff = (i128)pr.first - (i128)pr.second * (i128)B1;
                i64 sh = (i64)llround((double)diff / (double)pr.second);
                if (llabs(sh) <= (i64)min<u64>(100000, B1 / 2)) shifts.push_back(sh);
            }
            u64 bestH = B1; double bestG = gain;
            for (i64 sh : shifts) {
                if (sh < 0 && B1 <= (u64)(-sh)) continue;
                u64 H = (u64)((i64)B1 + sh);
                if (H < 64 || H > L) continue;
                double g2 = -log2((double)H);
                int cnt = 0;
                for (auto& pr : expTQ) {
                    u64 t = pr.first, q = pr.second;
                    u64 r = t > q * H ? t - q * H : q * H - t;
                    if (r <= max<u64>(256, H >> 7)) {
                        double gv = log2((double)t) - log2((double)q) - log2((double)(2 * r + 1));
                        if (gv > 4.0) { g2 += gv; cnt++; }
                    }
                }
                if (cnt >= 2 && g2 > bestG) { bestG = g2; bestH = H; }
            }
            refinedACD.push_back({bestG, bestH});
            addHub(bestH, 25.0 + bestG * 0.25);
            for (auto& pr : expTQ) {
                if (pr.second >= 2 && (u128)pr.second * bestH <= L) addHub(pr.second * bestH, 16.0);
                if (pr.second >= 2) addHub(pr.second, 8.0);
            }
        }
        sort(refinedACD.begin(), refinedACD.end(), [](auto& a, auto& b) { return a.first > b.first; });
        for (auto& pr : refinedACD) {
            if (pr.first < 35.0 || primeSeedHubs.size() >= 6) break;
            bool dup = false;
            for (u64 h : primeSeedHubs) if (pr.second > h ? pr.second - h <= max<u64>(8, h / 500) : h - pr.second <= max<u64>(8, h / 500)) { dup = true; break; }
            if (!dup) primeSeedHubs.push_back(pr.second);
        }

        // (C) Pollard-Rho shared & balanced factors of T_i +- {0, 1, 2}
        if (m <= 36) {
            static const int shs[] = {0, -1, 1, -2, 2};
            unordered_map<u64, int> sharedF;
            for (u64 ti : T) {
                for (int sh : shs) {
                    if (sh < 0 && ti <= (u64)(-sh)) continue;
                    u64 v = (u64)((i64)ti + sh);
                    if (v < 64 || v > L) continue;
                    vector<u64> pf; factorize64(v, pf, rng);
                    u64 rt = (u64)sqrtl((long double)v), bestBal = 1;
                    sort(pf.rbegin(), pf.rend());
                    for (u64 p : pf) {
                        if (p >= 64 && p <= (1ULL << 30)) { sharedF[p]++; if (sh == 0 && p >= 256) addHub(p, 7.0); }
                        if (bestBal <= rt / max<u64>(1, p)) bestBal *= p;
                    }
                    if (bestBal > 16 && v / bestBal > 16) {
                        addHub(bestBal, sh == 0 ? 11.0 : 8.0);
                        addHub(v / bestBal, sh == 0 ? 11.0 : 8.0);
                    }
                }
            }
            for (auto& kv : sharedF) if (kv.second >= 2) addHub(kv.first, 15.0 + 3.0 * kv.second);
        }

        vector<pair<double, u64>> ranked; ranked.reserve(score.size());
        for (auto& kv : score) ranked.push_back({kv.second, kv.first});
        sort(ranked.begin(), ranked.end(), [](auto& a, auto& b) { return a.first > b.first; });
        hubMap.init(13);
        for (size_t i = 0; i < ranked.size() && i < 2048; i++) {
            hubMap.setIfAbsent(ranked[i].second, (u32)min(1000, max(1, (int)ranked[i].first)));
            if (topHubs.size() < 256) topHubs.push_back(ranked[i].second);
        }
    }
};

// ==================== 2. CLEAN-ROOM 48-REGISTER SCHEDULER ====================

struct CleanScheduler {
    struct Der { int p, q; char op; };
    const Puzzle& P;
    int R = 48;
    int N = 0, k = 0, n = 0;
    vector<u64> vals;          // 0..k-1 are starts, k..N-1 are computed values
    vector<u8> isT;
    vector<vector<Der>> opts;  // valid derivations for each x in k..N-1

    // Schedule state
    vector<int> ch, seq, pos, last, c;
    vector<vector<int>> users;
    vector<int> stamp; int st = 0;
    int a0 = 0, ov = 0;
    double cur = 0;

    // Best schedule seen (for repair)
    vector<int> bSeq, bCh;
    double bCur = 1e18;

    explicit CleanScheduler(const Puzzle& p) : P(p), R(p.regs) {}

    bool buildGraph(const vector<u64>& fullSet) {
        vals.clear();
        unordered_map<u64, int> v2i;
        for (u64 s : P.start) {
            if (!v2i.count(s)) { v2i[s] = (int)vals.size(); vals.push_back(s); }
        }
        k = (int)vals.size();
        for (u64 v : fullSet) {
            if (v >= 1 && v <= P.L && !v2i.count(v)) { v2i[v] = (int)vals.size(); vals.push_back(v); }
        }
        N = (int)vals.size();
        n = N - k;
        isT.assign(N, 0);
        unordered_set<u64> tset(P.targets.begin(), P.targets.end());
        for (int i = 0; i < N; i++) if (tset.count(vals[i])) isT[i] = 1;
        // Verify all targets present
        for (u64 t : tset) if (!v2i.count(t)) return false;

        opts.assign(N, {});
        u64 L = P.L;
        // Enumerate all valid pairwise derivations inside vals
        for (int i = 0; i < N; i++) {
            u64 a = vals[i];
            for (int j = i; j < N; j++) {
                u64 b = vals[j];
                // a + b
                if (a <= L - b) {
                    auto it = v2i.find(a + b);
                    if (it != v2i.end() && it->second >= k) opts[it->second].push_back({i, j, '+'});
                }
                // |a - b|
                if (a != b) {
                    int hi = a > b ? i : j, lo = a > b ? j : i;
                    auto it = v2i.find(vals[hi] - vals[lo]);
                    if (it != v2i.end() && it->second >= k) opts[it->second].push_back({hi, lo, '-'});
                }
                // a * b
                if (a > 1 && b > 1 && a <= L / b) {
                    auto it = v2i.find(a * b);
                    if (it != v2i.end() && it->second >= k) opts[it->second].push_back({i, j, '*'});
                }
                // exact division (including i == j -> 1)
                if (i == j) {
                    auto it = v2i.find(1);
                    if (it != v2i.end() && it->second >= k) opts[it->second].push_back({i, i, '/'});
                } else {
                    int hi = a > b ? i : j, lo = a > b ? j : i;
                    if (vals[lo] > 1 && vals[hi] % vals[lo] == 0) {
                        auto it = v2i.find(vals[hi] / vals[lo]);
                        if (it != v2i.end() && it->second >= k) opts[it->second].push_back({hi, lo, '/'});
                    }
                }
            }
        }
        for (int x = k; x < N; x++) if (opts[x].empty()) return false;
        return true;
    }

    inline const Der& der(int x) const { return opts[x][ch[x]]; }
    inline double phi(int live) const {
        int d = live + 1 - (R - 1);
        return d <= 0 ? 0.0 : (d == 1 ? 0.15 : 1.0 + (d - 2) * 1.0);
    }

    bool initDer(Rng& rng) {
        ch.assign(N, -1);
        vector<u8> done(N, 0);
        for (int i = 0; i < k; i++) done[i] = 1;
        vector<int> todo;
        for (int i = k; i < N; i++) todo.push_back(i);
        while (!todo.empty()) {
            bool any = false;
            for (size_t i = todo.size(); i > 1; i--) swap(todo[i - 1], todo[rng(i)]);
            for (size_t q = 0; q < todo.size(); q++) {
                int x = todo[q];
                auto& O = opts[x];
                int nd = 0, pick = -1;
                for (int j = 0; j < (int)O.size(); j++) {
                    if (done[O[j].p] && done[O[j].q]) {
                        if (rng(++nd) == 0) pick = j;
                    }
                }
                if (pick >= 0) {
                    ch[x] = pick; done[x] = 1;
                    todo[q] = todo.back(); todo.pop_back(); q--;
                    any = true;
                }
            }
            if (!any) return false;
        }
        return true;
    }

    void buildUsers() {
        users.assign(N, {});
        for (int x = k; x < N; x++) {
            auto& d = der(x);
            users[d.p].push_back(x);
            if (d.q != d.p) users[d.q].push_back(x);
        }
    }

    void emitSubtree(int x, vector<u8>& done, vector<int>& rem, Rng& rng) {
        if (done[x]) return;
        auto& d = der(x);
        int a = d.p, b = d.q;
        auto sz = [&](int y) {
            if (done[y]) return 0;
            auto& e = der(y);
            return 1 + (!done[e.p]) + (!done[e.q]) + (e.p >= k && !done[e.p] ? 1 : 0);
        };
        if (sz(b) > sz(a) || (sz(a) == sz(b) && rng(2))) swap(a, b);
        emitSubtree(a, done, rem, rng);
        emitSubtree(b, done, rem, rng);
        done[x] = 1;
        seq.push_back(x);
        rem[a]--; if (a != b) rem[b]--;
    }

    void coneGreedy(double noise, Rng& rng) {
        buildUsers();
        vector<int> rem(N, 0);
        vector<u8> done(N, 0);
        for (int i = 0; i < N; i++) rem[i] = (int)users[i].size();
        for (int i = 0; i < k; i++) done[i] = 1;
        vector<int> sinks;
        for (int x = k; x < N; x++) if (isT[x] || users[x].empty()) sinks.push_back(x);
        seq.clear();
        vector<int> cone, dec(N, 0), mk(N, 0), stk, touched;
        int ms = 0;
        auto collect = [&](int t) {
            cone.clear(); stk.clear(); ms++; stk.push_back(t); mk[t] = ms;
            while (!stk.empty()) {
                int x = stk.back(); stk.pop_back(); cone.push_back(x);
                auto& d = der(x);
                for (int y : {d.p, d.q}) if (!done[y] && mk[y] != ms) { mk[y] = ms; stk.push_back(y); }
            }
        };
        while (!sinks.empty()) {
            int bi = -1; double bs = 1e18;
            for (int i = 0; i < (int)sinks.size(); i++) {
                int t = sinks[i];
                if (done[t]) { sinks[i] = sinks.back(); sinks.pop_back(); i--; continue; }
                collect(t);
                int net = 0; touched.clear();
                for (int x : cone) {
                    auto& d = der(x);
                    if (!dec[d.p]++) touched.push_back(d.p);
                    if (d.q != d.p && !dec[d.q]++) touched.push_back(d.q);
                }
                for (int y : touched) if (done[y] && rem[y] == dec[y]) net--;
                for (int x : cone) if (rem[x] > dec[x]) net++;
                for (int y : touched) dec[y] = 0;
                double s = net + 0.02 * cone.size() + noise * rng.u();
                if (s < bs) { bs = s; bi = i; }
            }
            if (bi < 0) break;
            emitSubtree(sinks[bi], done, rem, rng);
        }
        // Emit any leftover non-sink nodes if disconnected (should not happen)
        for (int x = k; x < N; x++) if (!done[x]) emitSubtree(x, done, rem, rng);
        pos.assign(N, -1);
        for (int i = 0; i < n; i++) pos[seq[i]] = i;
    }

    void fullEval() {
        last.assign(N, -1);
        for (int i = 0; i < n; i++) {
            auto& d = der(seq[i]);
            last[d.p] = i; last[d.q] = i;
        }
        c.assign(n + 1, 0);
        int a = 0;
        for (int i = 0; i < k; i++) if (last[i] >= 0) a++;
        a0 = a;
        cur = 0; ov = 0;
        for (int i = 0; i < n; i++) {
            int x = seq[i]; auto& d = der(x);
            int die = (last[d.p] == i) + (d.q != d.p && last[d.q] == i);
            c[i] = a - die;
            a = c[i] + (last[x] > i);
            cur += phi(c[i]);
            ov += max(0, c[i] + 1 - R);
        }
    }

    double windowEval(int lo, int hi, int aBefore) {
        st++;
        for (int p = hi; p >= lo; p--) {
            auto& d = der(seq[p]);
            for (int o : {d.p, d.q}) if (stamp[o] != st) { stamp[o] = st; if (last[o] <= hi) last[o] = p; }
        }
        double s = 0; int a = aBefore;
        for (int p = lo; p <= hi; p++) {
            int x = seq[p]; auto& d = der(x);
            int die = (last[d.p] == p) + (d.q != d.p && last[d.q] == p);
            c[p] = a - die;
            a = c[p] + (last[x] > p);
            s += phi(c[p]);
        }
        return s;
    }

    inline int liveBefore(int p) const { return p == 0 ? a0 : c[p - 1] + (last[seq[p - 1]] > p - 1); }
    void rot(int f, int t) {
        if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1);
        else rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1);
    }
    bool feasible() const {
        for (int i = 0; i < n; i++) if (c[i] + 1 > R) return false;
        return true;
    }

    bool anneal(i64 its, double T0, double T1, double tEnd, Rng& rng) {
        pos.assign(N, -1); for (int i = 0; i < n; i++) pos[seq[i]] = i;
        stamp.assign(N, 0); st = 0; buildUsers(); fullEval();
        if (ov == 0) return true;
        double T = T0;
        vector<int> sc, slast;
        for (i64 it = 0; it < its; it++) {
            if ((it & 1023) == 0) {
                double fr = (double)it / its;
                T = T0 * pow(T1 / T0, fr);
                if (nowSec() > tEnd) return false;
            }
            int i = (int)rng(n), x = seq[i];
            if (rng(8) == 0) {
                auto& O = opts[x];
                if (O.size() < 2) continue;
                int j = (int)rng(O.size());
                if (j == ch[x]) continue;
                auto& d = O[j];
                if (pos[d.p] >= i || pos[d.q] >= i) continue;
                double c0 = cur; int oj = ch[x]; sc = c; slast = last; int a00 = a0, ov0 = ov;
                ch[x] = j; fullEval();
                if (cur <= c0 || rng.u() < exp((c0 - cur) / T)) {
                    auto& od = O[oj];
                    auto rm = [&](int p) { auto& v = users[p]; for (size_t q = 0; q < v.size(); q++) if (v[q] == x) { v[q] = v.back(); v.pop_back(); return; } };
                    rm(od.p); if (od.q != od.p) rm(od.q);
                    users[d.p].push_back(x); if (d.q != d.p) users[d.q].push_back(x);
                    if (ov == 0) return true;
                } else {
                    ch[x] = oj; c = sc; last = slast; cur = c0; a0 = a00; ov = ov0;
                }
                continue;
            }
            auto& d = der(x);
            int lo = max(pos[d.p], pos[d.q]) + 1, hi = n - 1;
            for (int u : users[x]) hi = min(hi, pos[u] - 1);
            if (hi <= lo) continue;
            int j;
            if (rng(3)) { int w = 1 + (int)rng(12); j = rng(2) ? i + w : i - w; j = max(lo, min(hi, j)); }
            else j = lo + (int)rng(hi - lo + 1);
            if (j == i) continue;
            int a = min(i, j), b = max(i, j), ab = liveBefore(a);
            double s0 = 0; for (int p = a; p <= b; p++) s0 += phi(c[p]);
            rot(i, j);
            double s1 = windowEval(a, b, ab);
            if (s1 <= s0 || rng.u() < exp((s0 - s1) / T)) {
                cur += s1 - s0;
                for (int p = a; p <= b; p++) pos[seq[p]] = p;
                if (cur < 4.0 && feasible()) return true;
            } else {
                rot(j, i);
                windowEval(a, b, ab);
            }
        }
        return false;
    }

    bool emitProg(vector<Ins>& out) const {
        out.clear();
        if (n == 0) return true;
        vector<int> loc(N, -1);
        vector<int> lst(N, -1);
        for (int i = 0; i < n; i++) {
            auto& d = der(seq[i]);
            lst[d.p] = i; lst[d.q] = i;
        }
        u64 freeMask = (R == 64) ? ~0ULL : ((1ULL << R) - 1ULL);
        // Map P.start[r] to register r (keep first occurrence of each start value)
        unordered_map<u64, int> startReg;
        for (size_t r = 0; r < P.start.size(); r++) {
            if (!startReg.count(P.start[r])) startReg[P.start[r]] = (int)r;
        }
        for (int i = 0; i < k; i++) {
            int r = startReg[vals[i]];
            loc[i] = r;
            if (lst[i] >= 0) freeMask &= ~(1ULL << r);
        }
        for (int i = 0; i < n; i++) {
            int x = seq[i];
            auto& d = der(x);
            int rp = loc[d.p], rq = loc[d.q];
            if (rp < 0 || rq < 0) return false;
            if (lst[d.p] == i) { freeMask |= (1ULL << rp); loc[d.p] = -1; }
            if (d.q != d.p && lst[d.q] == i) { freeMask |= (1ULL << rq); loc[d.q] = -1; }
            if (freeMask == 0) return false;
            int rd = __builtin_ctzll(freeMask);
            out.push_back({d.op, rp, rq, rd});
            if (lst[x] > i) {
                freeMask &= ~(1ULL << rd);
                loc[x] = rd;
            }
        }
        return validateProg(P, out) == (int)out.size();
    }

    bool schedule(const vector<u64>& fullSet, vector<Ins>& out, double secs, Rng& rng, int maxTry = 100) {
        if (!buildGraph(fullSet)) return false;
        if (n == 0) { out.clear(); return validateProg(P, out) == 0; }
        double tEnd = nowSec() + secs;
        bCur = 1e18; bSeq.clear();
        i64 its = 60000;
        for (int t = 0; t < maxTry && (t == 0 || nowSec() < tEnd); t++) {
            if (!initDer(rng)) return false;
            double bc = 1e18; vector<int> bs, bch;
            int G = (t == 0) ? 8 : 12;
            for (int g = 0; g < G; g++) {
                if (g && g % 3 == 0) initDer(rng);
                coneGreedy(g == 0 ? 0.0 : 0.4 + 2.0 * rng.u(), rng);
                fullEval();
                if (cur < bc) { bc = cur; bs = seq; bch = ch; }
                if (ov == 0) break;
            }
            seq = bs; ch = bch;
            bool ok = (ov == 0) || anneal(t == 0 ? 15000 : its, t == 0 ? 2.0 : 12.0, 0.3, tEnd, rng);
            if (cur < bCur) { bCur = cur; bSeq = seq; bCh = ch; }
            if (ok && emitProg(out)) return true;
            if (t && t % 3 == 0) its = min<i64>(its * 2, 1000000);
        }
        return false;
    }
};

// ==================== 3. EXACT TINY PUZZLE BFS SOLVER (PROVABLY OPTIMAL) ====================

static bool solveTinyExact(const Puzzle& P, vector<Ins>& bestOut) {
    if (P.L > 32 || P.targets.size() > 6) return false;
    u64 targetMask = 0, startMask = 0;
    for (u64 t : P.targets) if (t <= 32) targetMask |= (1ULL << t);
    for (u64 s : P.start) if (s <= 32) startMask |= (1ULL << s);
    if ((startMask & targetMask) == targetMask) { bestOut.clear(); return true; }

    // BFS over subsets of [1..P.L] encoded as u64 bitmask!
    unordered_map<u64, u64> parent;
    queue<u64> q;
    q.push(startMask);
    parent[startMask] = 0;
    u64 goal = 0;
    while (!q.empty()) {
        u64 m = q.front(); q.pop();
        if (parent.size() > 400000) break;
        // Collect bits in m
        u64 vals[36]; int nv = 0;
        for (u64 mm = m; mm; mm &= mm - 1) vals[nv++] = __builtin_ctzll(mm);
        u64 nextVals = 0;
        for (int i = 0; i < nv; i++) {
            u64 a = vals[i];
            if (1 <= P.L) nextVals |= (1ULL << 1); // a / a = 1
            for (int j = i; j < nv; j++) {
                u64 b = vals[j];
                fwdOps(a, b, P.L, [&](u64 v) { if (v <= P.L) nextVals |= (1ULL << v); });
            }
        }
        nextVals &= ~m;
        for (u64 nvMask = nextVals; nvMask; nvMask &= nvMask - 1) {
            int v = __builtin_ctzll(nvMask);
            u64 nm = m | (1ULL << v);
            if (parent.count(nm)) continue;
            parent[nm] = m;
            if ((nm & targetMask) == targetMask) { goal = nm; break; }
            q.push(nm);
        }
        if (goal) break;
    }
    if (!goal) return false;
    vector<u64> S;
    for (u64 mm = goal; mm; mm &= mm - 1) S.push_back(__builtin_ctzll(mm));
    CleanScheduler sch(P);
    Rng rng(42);
    return sch.schedule(S, bestOut, 0.5, rng, 10);
}

// ==================== 4. CLEAN-ROOM MULTI-LINEAGE BACKWARD-BEAM + NT CONSTRUCTOR ====================

struct CleanConstructor {
    const Puzzle& P;
    const NTBank& nt;
    u64 L;

    CleanConstructor(const Puzzle& p, const NTBank& bank) : P(p), nt(bank), L(p.L) {}

    struct S1Table {
        vector<u64> sortedV;
        FastHash vHash;
        FastHash s1Hash;
        vector<u64> s1vec;
        bool s1Dirty = false;

        S1Table() { vHash.init(11); s1Hash.init(18); }

        inline bool hasV(u64 x) const { return vHash.has(x); }
        inline bool hasS1(u64 x) const { return s1Hash.has(x); }

        void rebuild(const vector<u64>& V, u64 L) {
            sortedV = V;
            sort(sortedV.begin(), sortedV.end());
            sortedV.erase(unique(sortedV.begin(), sortedV.end()), sortedV.end());
            vHash.clear(); s1Hash.clear();
            for (u64 v : sortedV) vHash.setIfAbsent(v, 1);
            if (!hasV(1) && !sortedV.empty()) s1Hash.setIfAbsent(1, 1);
            int n = (int)sortedV.size();
            for (int i = 0; i < n; i++) {
                u64 a = sortedV[i];
                for (int j = i; j < n; j++) {
                    fwdOps(a, sortedV[j], L, [&](u64 r) {
                        if (!hasV(r)) s1Hash.setIfAbsent(r, 1);
                    });
                }
            }
            s1Dirty = true;
            syncVec();
        }

        void addValueRaw(u64 w, u64 L) {
            if (w < 1 || w > L || hasV(w)) return;
            vHash.setIfAbsent(w, 1);
            if (s1Hash.used.size() * 2 > s1Hash.keys.size() && s1Hash.keys.size() < (1ULL << 19)) {
                sortedV.insert(lower_bound(sortedV.begin(), sortedV.end(), w), w);
                s1Hash.init(18);
                if (!hasV(1)) s1Hash.setIfAbsent(1, 1);
                int n = (int)sortedV.size();
                for (int i = 0; i < n; i++) {
                    u64 a = sortedV[i];
                    for (int j = i; j < n; j++) {
                        fwdOps(a, sortedV[j], L, [&](u64 r) { if (!hasV(r)) s1Hash.setIfAbsent(r, 1); });
                    }
                }
                s1Dirty = true;
                return;
            }
            for (u64 a : sortedV) {
                fwdOps(a, w, L, [&](u64 r) { if (!hasV(r)) s1Hash.setIfAbsent(r, 1); });
            }
            fwdOps(w, w, L, [&](u64 r) { if (!hasV(r)) s1Hash.setIfAbsent(r, 1); });
            sortedV.insert(lower_bound(sortedV.begin(), sortedV.end(), w), w);
            s1Dirty = true;
        }

        void syncVec() {
            if (!s1Dirty) return;
            s1vec.clear();
            s1vec.reserve(s1Hash.used.size());
            for (u32 idx : s1Hash.used) {
                u64 k = s1Hash.keys[idx];
                if (k && !hasV(k)) s1vec.push_back(k);
            }
            sort(s1vec.begin(), s1vec.end());
            s1Dirty = false;
        }

        void addValue(u64 w, u64 L) { addValueRaw(w, L); syncVec(); }
    };

    // Guaranteed fallback binary chain to build any value X from 1 (never fails!)
    void fallbackBuild(u64 X, S1Table& tab) {
        if (tab.hasV(X)) return;
        if (!tab.hasV(1)) tab.addValueRaw(1, L);
        int bits = 63 - __builtin_clzll(X);
        u64 cur = 1;
        for (int b = bits - 1; b >= 0; b--) {
            u64 nxt = cur * 2;
            if (nxt <= L && !tab.hasV(nxt)) tab.addValueRaw(nxt, L);
            cur = nxt;
            if ((X >> b) & 1) {
                if (cur + 1 <= L && !tab.hasV(cur + 1)) tab.addValueRaw(cur + 1, L);
                cur++;
            }
        }
        tab.syncVec();
    }

    // Fast exact 0/1/2-helper + near-target-multiple/diff check for target X against current (V, S1)
    int fastCheck(u64 X, const S1Table& tab, vector<u64>& plan) {
        plan.clear();
        if (tab.hasV(X)) return 0;
        if (tab.hasS1(X)) { plan = {X}; return 1; }

        // Cost 2: X = v op s1 (1 new helper s1 + X)
        u64 bestS1 = 0; u32 bestSc = 0;
        for (u64 v : tab.sortedV) {
            invOps(X, v, L, [&](u64 w) {
                if (!tab.hasV(w) && tab.hasS1(w)) {
                    u32 sc = 1 + nt.hubMap.get(w);
                    if (sc > bestSc) { bestSc = sc; bestS1 = w; }
                }
            });
        }
        if (bestS1) { plan = {bestS1, X}; return 2; }

        // Cost 3: X = s1 +- s2, or X = (v * s1) +- v2, or X = (q * v) +- r for existing large v in V!
        const auto& S1 = tab.s1vec;
        if (!S1.empty()) {
            auto it = lower_bound(S1.begin(), S1.end(), X);
            for (int dd = -8; dd <= 8; dd++) {
                i64 idx = (i64)(it - S1.begin()) + dd;
                if (idx < 0 || idx >= (i64)S1.size()) continue;
                u64 p = S1[idx], r = p > X ? p - X : X - p;
                if (r > 0 && !tab.hasV(r) && tab.hasS1(r)) {
                    plan = {p, r, X};
                    return 3;
                }
            }
            for (u64 v : tab.sortedV) {
                if (v < 2 || X / v < 2) continue;
                u64 q = X / v;
                auto jt = lower_bound(S1.begin(), S1.end(), q);
                for (int dd = -2; dd <= 2; dd++) {
                    i64 idx = (i64)(jt - S1.begin()) + dd;
                    if (idx < 0 || idx >= (i64)S1.size()) continue;
                    u64 s1 = S1[idx];
                    if (s1 > L / v) continue;
                    u64 P_v = s1 * v, R = P_v > X ? P_v - X : X - P_v;
                    if (R == 0) { plan = {s1, X}; return 2; }
                    if (tab.hasV(R)) { plan = {s1, P_v, X}; return 3; }
                }
            }
            // Shared/Multiplicative Target-to-Target Shortcut: X = q * v +- r (v >= 1000 in V, 1 <= q <= 64, tiny r)!
            for (u64 v : tab.sortedV) {
                if (v < 1000 || v > X * 2) continue;
                u64 q = (X + v / 2) / v;
                if (q < 1 || q > 64 || (u128)q * v > L) continue;
                u64 qv = q * v;
                u64 r = X > qv ? X - qv : qv - X;
                if (r == 0) {
                    if (tab.hasS1(q)) { plan = {q, X}; return 2; }
                    continue;
                }
                if (r > max<u64>(20000, v / 64)) continue;
                bool qInV = (q == 1) || tab.hasV(q);
                bool qInS1 = !qInV && tab.hasS1(q);
                bool rInV = tab.hasV(r);
                bool rInS1 = !rInV && tab.hasS1(r);
                if (q == 1) {
                    // X = v +- r, r in S2 (check r = a op s1!)
                    if (!rInV && !rInS1) {
                        for (u64 a : tab.sortedV) {
                            if (a > r * 4 && a > 4096) break;
                            bool ok = false;
                            invOps(r, a, L, [&](u64 w) {
                                if (!ok && !tab.hasV(w) && tab.hasS1(w)) {
                                    plan = {w, r, X}; ok = true;
                                }
                            });
                            if (ok) return 3;
                        }
                    }
                } else if (qInV && rInS1) {
                    plan = {qv, r, X}; return 3;
                } else if (qInS1 && rInV) {
                    plan = {q, qv, X}; return 3;
                }
            }
        }
        return 999;
    }

    // Fast Backward Beam Search from X down to V/S1 (with S1-remainder + 2-op-small-remainder guarantee!)
    struct BeamNode {
        u64 y;
        int cost;
        double score;
        vector<u64> chain;
    };

    // Helper: check if small number r can be built in 2 ops from V (r = a op s1, a in V, s1 in S1)
    inline u64 findS2Helper(u64 r, const S1Table& tab) const {
        for (u64 a : tab.sortedV) {
            if (a > r * 8 && a > 8192) break;
            u64 found = 0;
            invOps(r, a, L, [&](u64 w) {
                if (!found && !tab.hasV(w) && tab.hasS1(w)) found = w;
            });
            if (found) return found;
        }
        return 0;
    }

    int backwardBeam(u64 X, const S1Table& tab, vector<u64>& outPlan, int beamW, Rng& rng, double bitsPerOp = 7.8) {
        int fc = fastCheck(X, tab, outPlan);
        if (fc <= 3) return fc;

        int bestCost = 999;
        vector<u64> bestChain;

        const auto& V = tab.sortedV;
        const auto& S1 = tab.s1vec;
        // Sample 180 medium/large S1 divisors across log-scale [16 .. min(X/2, 2^25)]!
        vector<u64> s1Divs;
        if (!S1.empty()) {
            size_t lo = (size_t)(lower_bound(S1.begin(), S1.end(), 16ULL) - S1.begin());
            size_t hi = (size_t)(lower_bound(S1.begin(), S1.end(), min<u64>(X / 2, 1ULL << 25)) - S1.begin());
            if (hi > lo) {
                size_t step = max<size_t>(1, (hi - lo) / 180);
                for (size_t i = lo; i < hi; i += step) s1Divs.push_back(S1[i]);
            }
        }

        vector<BeamNode> beam;
        beam.push_back({X, 0, log2((double)X) / bitsPerOp, {X}});
        unordered_map<u64, int> visited;
        visited.reserve(512);
        visited[X] = 0;

        auto finishCheck = [&](u64 y, int c, const vector<u64>& revChain) {
            if (c >= bestCost) return;
            if (tab.hasV(y)) { bestCost = c; bestChain = revChain; return; }
            if (c + 1 < bestCost && tab.hasS1(y)) {
                bestCost = c + 1; bestChain = revChain; bestChain.push_back(y); return;
            }
            if (c + 2 < bestCost) {
                for (u64 v : V) {
                    bool ok = false;
                    invOps(y, v, L, [&](u64 w) {
                        if (!ok && !tab.hasV(w) && tab.hasS1(w)) {
                            bestCost = c + 2; bestChain = revChain;
                            bestChain.push_back(y); bestChain.push_back(w);
                            ok = true;
                        }
                    });
                    if (ok) return;
                }
            }
        };

        for (int depth = 0; depth < 9 && !beam.empty(); depth++) {
            vector<BeamNode> nextBeam;
            nextBeam.reserve(beam.size() * 20);
            for (const auto& nd : beam) {
                if (nd.cost >= bestCost - 1) continue;
                u64 y = nd.y;
                finishCheck(y, nd.cost, nd.chain);
                if (nd.cost + 1 >= bestCost) continue;
                size_t beforeSz = nextBeam.size();

                auto pushState = [&](u64 ny, int addC, const vector<u64>& addVals) {
                    int nc = nd.cost + addC;
                    if (nc >= bestCost || ny < 1 || ny > L) return;
                    if (tab.hasV(ny)) {
                        vector<u64> ch = nd.chain; for (u64 v : addVals) ch.push_back(v);
                        bestCost = nc; bestChain = move(ch); return;
                    }
                    if (nc + 1 < bestCost && tab.hasS1(ny)) {
                        vector<u64> ch = nd.chain; for (u64 v : addVals) ch.push_back(v);
                        ch.push_back(ny); bestCost = nc + 1; bestChain = move(ch); return;
                    }
                    auto it = visited.find(ny);
                    if (it != visited.end() && it->second <= nc) return;
                    visited[ny] = nc;
                    double sc = nc + log2((double)max<u64>(ny, 1)) / bitsPerOp;
                    if (nt.hubMap.has(ny)) sc -= 0.45;
                    sc += 0.02 * rng.u();
                    vector<u64> ch = nd.chain; for (u64 v : addVals) ch.push_back(v);
                    ch.push_back(ny);
                    nextBeam.push_back({ny, nc, sc, move(ch)});
                };

                // (1) Exact modular quotient with d in V and r in {0} U V U S1
                // Also track best small-remainder candidate in case no exact hit exists!
                u64 minRem = ULLONG_MAX, bestD_r = 0, bestQ_r = 0, bestM_r = 0;
                for (u64 d : V) {
                    if (d < 2 || d >= y) continue;
                    u64 q = y / d, r1 = y % d, r2 = d - r1;
                    if (r1 == 0) {
                        pushState(q, 1, {});
                    } else {
                        if (tab.hasV(r1)) pushState(q, 2, {y - r1});
                        else if (tab.hasS1(r1)) pushState(q, 3, {y - r1, r1});
                        else if (d >= 64 && r1 < minRem) { minRem = r1; bestD_r = d; bestQ_r = q; bestM_r = y - r1; }
                        if (y <= L - r2) {
                            if (tab.hasV(r2)) pushState(q + 1, 2, {y + r2});
                            else if (tab.hasS1(r2)) pushState(q + 1, 3, {y + r2, r2});
                            else if (d >= 64 && r2 < minRem) { minRem = r2; bestD_r = d; bestQ_r = q + 1; bestM_r = y + r2; }
                        }
                    }
                }

                // (2) Exact modular quotient with d in s1Divs and r in {0} U V U S1!!
                if (depth <= 3) {
                    for (u64 d : s1Divs) {
                        if (d * 2 > y) break;
                        u64 q = y / d, r1 = y % d, r2 = d - r1;
                        if (r1 == 0) {
                            pushState(q, 2, {d});
                        } else {
                            if (tab.hasV(r1)) pushState(q, 3, {y - r1, d});
                            else if (tab.hasS1(r1)) pushState(q, 4, {y - r1, r1, d});
                            if (y <= L - r2) {
                                if (tab.hasV(r2)) pushState(q + 1, 3, {y + r2, d});
                                else if (tab.hasS1(r2)) pushState(q + 1, 4, {y + r2, r2, d});
                            }
                        }
                    }
                }

                // (3) Nearest value in V (cross-target differences!)
                {
                    auto it = lower_bound(V.begin(), V.end(), y);
                    for (int dd = -3; dd <= 3; dd++) {
                        i64 idx = (i64)(it - V.begin()) + dd;
                        if (idx < 0 || idx >= (i64)V.size()) continue;
                        u64 v = V[idx], diff = v > y ? v - y : y - v;
                        if (diff > 0 && diff < y / 2) pushState(diff, 1, {});
                    }
                }

                // (4) Nearest value in S1vec
                if (!S1.empty()) {
                    auto it = lower_bound(S1.begin(), S1.end(), y);
                    for (int dd = -2; dd <= 2; dd++) {
                        i64 idx = (i64)(it - S1.begin()) + dd;
                        if (idx < 0 || idx >= (i64)S1.size()) continue;
                        u64 p = S1[idx], diff = p > y ? p - y : y - p;
                        if (diff > 0 && diff < y / 4) pushState(diff, 2, {p});
                    }
                }

                // (5) Nearest product v * s1 (depth <= 2)
                if (depth <= 2 && !S1.empty()) {
                    size_t stepV = max<size_t>(1, V.size() / 48);
                    for (size_t vi = 0; vi < V.size(); vi += stepV) {
                        u64 v = V[vi]; if (v < 2 || y / v < 2) continue;
                        u64 q = y / v;
                        auto jt = lower_bound(S1.begin(), S1.end(), q);
                        for (int dd = -1; dd <= 1; dd++) {
                            i64 idx = (i64)(jt - S1.begin()) + dd;
                            if (idx < 0 || idx >= (i64)S1.size()) continue;
                            u64 s1 = S1[idx]; if (s1 > L / v) continue;
                            u64 P_v = s1 * v, diff = P_v > y ? P_v - y : y - P_v;
                            if (diff == 0) pushState(s1, 1, {});
                            else if (diff < y / 32) pushState(diff, 3, {P_v, s1});
                        }
                    }
                }

                // (6) Small exact multiple (y * d <= L near S1)
                if (depth <= 1) {
                    for (u64 d : V) {
                        if (d < 2 || d > 32 || y > L / d) continue;
                        u64 yd = y * d;
                        if (tab.hasS1(yd)) pushState(yd, 1, {});
                        else if (!S1.empty()) {
                            auto it = lower_bound(S1.begin(), S1.end(), yd);
                            if (it != S1.end() && *it - yd < y / 8) pushState(*it - yd, 3, {yd, *it});
                            if (it != S1.begin() && yd - *prev(it) < y / 8) pushState(yd - *prev(it), 3, {yd, *prev(it)});
                        }
                    }
                }

                // (7) GUARANTEED PROGRESS: 2-op small remainder bridge if few exact hits found!
                if (nextBeam.size() - beforeSz < 3 && bestD_r > 0 && minRem < 100000) {
                    u64 w2 = findS2Helper(minRem, tab);
                    if (w2) pushState(bestQ_r, 4, {bestM_r, minRem, w2});
                }
                // Also try top small-remainder d in V with 2-op remainder when y > 65536 and still stuck!
                if (nextBeam.size() == beforeSz && y > 1000) {
                    for (u64 d : V) {
                        if (d < 4 || d >= y) continue;
                        u64 q = y / d, r1 = y % d, r2 = d - r1;
                        u64 w1 = findS2Helper(r1, tab);
                        if (w1) { pushState(q, 4, {y - r1, r1, w1}); break; }
                        if (y <= L - r2) {
                            u64 w2 = findS2Helper(r2, tab);
                            if (w2) { pushState(q + 1, 4, {y + r2, r2, w2}); break; }
                        }
                    }
                }
            }
            if (nextBeam.empty()) break;
            if ((int)nextBeam.size() > beamW) {
                nth_element(nextBeam.begin(), nextBeam.begin() + beamW, nextBeam.end(),
                            [](const BeamNode& a, const BeamNode& b) { return a.score < b.score; });
                nextBeam.resize(beamW);
            }
            sort(nextBeam.begin(), nextBeam.end(), [](const BeamNode& a, const BeamNode& b) { return a.score < b.score; });
            beam.swap(nextBeam);
        }

        if (bestCost >= 999) return 999;
        outPlan.clear();
        unordered_set<u64> seen;
        for (int i = (int)bestChain.size() - 1; i >= 0; i--) {
            u64 v = bestChain[i];
            if (!tab.hasV(v) && seen.insert(v).second) outPlan.push_back(v);
        }
        return (int)outPlan.size();
    }

    vector<u64> construct(int mode, u64 seed) {
        Rng rng(seed);
        S1Table tab;
        tab.rebuild(P.start, L);

        u64 maxT = 1; for (u64 t : P.targets) maxT = max(maxT, t);
        int maxBits = 64 - __builtin_clzll(maxT);
        // Build a compact dense small-number core (so [1..64] is densely covered in V U S1!)
        // plus medium-scale values for 40..60-bit puzzles!
        if (maxBits >= 16) {
            if (!tab.hasV(1)) tab.addValueRaw(1, L);
            // Add a tiny dense small core: 2, 3, 4, 7, 11, 18 (or variations per mode -> 6-8 ops, unused ones pruned later!)
            static const u64 cores[4][8] = {
                {2, 3, 4, 7, 11, 18, 36, 0},
                {2, 4, 5, 9, 14, 23, 0, 0},
                {2, 3, 5, 8, 13, 21, 34, 55},
                {2, 3, 6, 9, 15, 24, 39, 0}
            };
            const u64* core = cores[mode & 3];
            for (int ci = 0; ci < 8 && core[ci]; ci++) {
                u64 v = core[ci];
                if (v <= L && !tab.hasV(v) && tab.hasS1(v)) tab.addValueRaw(v, L);
            }
            tab.syncVec();
            // Add 6-14 multi-scale medium values spanning [8..maxBits/2] bits (helps 50-60b modular quotients!)
            int nMed = (maxBits >= 45) ? (mode == 2 ? 14 : 10) : (maxBits >= 32 ? 6 : 3);
            for (int step = 0; step < nMed; step++) {
                tab.syncVec();
                if (tab.s1vec.empty()) break;
                u64 bestW = 0; double bestSc = -1e9;
                int wantBit = 7 + (step * max(6, maxBits / 2 - 7)) / max(1, nMed);
                size_t nS = tab.s1vec.size();
                int samples = min<int>((int)nS, 80);
                for (int s = 0; s < samples; s++) {
                    u64 w = tab.s1vec[rng(nS)];
                    int wb = 64 - __builtin_clzll(w);
                    double sc = -fabs((double)wb - wantBit) * 1.5;
                    if (nt.hubMap.has(w)) sc += 8.0;
                    if (mode == 3 && (w & (w - 1)) == 0 && w >= 16) sc -= 3.0;
                    sc += 0.4 * rng.u();
                    if (sc > bestSc) { bestSc = sc; bestW = w; }
                }
                if (bestW) tab.addValueRaw(bestW, L);
            }
            tab.syncVec();
        }

        // Pre-build top 1-2 ultra-high-gain refined NT hubs (ACD bases / 3+ LCM hubs)!
        if (!nt.primeSeedHubs.empty()) {
            int maxHubs = min<int>((int)nt.primeSeedHubs.size(), mode == 1 ? 3 : 2);
            for (int hi = 0; hi < maxHubs; hi++) {
                u64 H = nt.primeSeedHubs[hi];
                if (tab.hasV(H)) continue;
                tab.syncVec();
                vector<u64> pl;
                int c = backwardBeam(H, tab, pl, 24, rng, 7.8);
                if (c <= 9) {
                    for (u64 v : pl) tab.addValueRaw(v, L);
                    tab.syncVec();
                }
            }
        }

        vector<u64> open;
        for (u64 t : P.targets) if (!tab.hasV(t)) open.push_back(t);
        sort(open.begin(), open.end());

        while (!open.empty()) {
            bool progress = true;
            while (progress && !open.empty()) {
                progress = false;
                for (size_t i = 0; i < open.size(); i++) {
                    if (tab.hasS1(open[i])) {
                        tab.addValueRaw(open[i], L);
                        open.erase(open.begin() + i);
                        i--;
                        progress = true;
                    }
                }
            }
            if (open.empty()) break;
            tab.syncVec();

            int bestIdx = -1, bestCost = 999;
            vector<u64> bestPlan;
            for (size_t i = 0; i < open.size(); i++) {
                vector<u64> pl;
                int c = fastCheck(open[i], tab, pl);
                if (c < bestCost || (c == bestCost && c <= 3 && rng(3) == 0)) {
                    bestCost = c; bestIdx = (int)i; bestPlan = move(pl);
                    if (bestCost == 2) break;
                }
            }
            if (bestIdx >= 0 && bestCost <= 3) {
                for (u64 v : bestPlan) tab.addValueRaw(v, L);
                open.erase(open.begin() + bestIdx);
                continue;
            }

            // Pick smart candidate targets: smallest + closest-to-existing-V + mid + random
            vector<int> candIdx;
            candIdx.push_back(0);
            if (open.size() > 1) candIdx.push_back(1);
            if (open.size() > 2) candIdx.push_back((int)open.size() / 2);
            for (int r = 0; r < 2 && candIdx.size() < open.size(); r++) {
                int idx = (int)rng(open.size());
                if (find(candIdx.begin(), candIdx.end(), idx) == candIdx.end()) candIdx.push_back(idx);
            }
            double bestRatio = 1e18;
            bestIdx = -1; bestPlan.clear();
            double bpo = (mode == 2) ? 8.2 : 7.6;
            for (int idx : candIdx) {
                u64 X = open[idx];
                vector<u64> pl;
                int c = backwardBeam(X, tab, pl, 28, rng, bpo);
                if (c < 999) {
                    double ratio = (double)c - 0.04 * log2((double)max<u64>(X, 2));
                    if (ratio < bestRatio) { bestRatio = ratio; bestIdx = idx; bestPlan = move(pl); }
                }
            }
            if (bestIdx >= 0) {
                for (u64 v : bestPlan) tab.addValueRaw(v, L);
                if (!tab.hasV(open[bestIdx])) fallbackBuild(open[bestIdx], tab);
                open.erase(open.begin() + bestIdx);
            } else {
                fallbackBuild(open[0], tab);
                open.erase(open.begin());
            }
        }
        return tab.sortedV;
    }
};

// ==================== 5. CLEAN-ROOM VALUE-SET ENGINE & PARALLEL-TEMPERING REPLICA-EXCHANGE ====================

struct CleanValueEngine {
    const Puzzle& P;
    const NTBank& nt;
    u64 L;
    Rng rng;

    // Slots 0..MAX_VALS-1
    u64 val[MAX_VALS] = {};
    bool alive[MAX_VALS] = {}, isS[MAX_VALS] = {}, isT[MAX_VALS] = {};
    int al[MAX_VALS]; u64 av[MAX_VALS]; int nal = 0;
    vector<int> freeS;
    int oneSlot = -1;
    vector<int> seeds;
    int nStart = 0;

    // Value -> slot hash (open addressing, size 4096)
    static constexpr int HBITS = 12, HSZ = 1 << HBITS, HMASK = HSZ - 1;
    u64 hk[HSZ] = {};
    int16_t hv[HSZ] = {};

    // Triples: a + b = c (m=0) or a * b = c (m=1), with a <= b
    static constexpr int MAX_TRI = 1 << 16;
    struct Tri { u16 a, b, c; u8 m; };
    Tri tri[MAX_TRI];
    struct Inc { u16 p, q, t; u8 fl; }; // fl & 1: duplicate a==b at c; fl & 2: a==b at a (derives c)
    vector<Inc> inc[MAX_VALS];
    vector<int> freeT;
    int sup[MAX_VALS]; // deriving triple for slot (-1 for starts / one)

    // Exact 512-bit removable matrix: Rb[v][w] bit u = 1 iff v is derivable without slot u
    u64 Rb[MAX_VALS][WORDS];
    u64 remMask[WORDS]; // slots allowed to be removed (alive, !isS, !isT, !=one)
    u64 Mset[WORDS];    // exact removable slots right now
    int nM = 0;
    bool Rok = false;

    // Candidate pair table: maps w -> count of deriving pairs in V
    FastHash pt;
    FastHash s1Buf;
    vector<u64> s1VecBuf;
    vector<u64> cand;
    bool ptDirty = true;

    // Scratch
    bool gone[MAX_VALS] = {}, freeMark[MAX_VALS] = {}, vis[MAX_VALS] = {};
    int que[MAX_VALS];
    u16 wl[MAX_VALS];
    bool inq[MAX_VALS];

    // Stats
    ll nAdd = 0, nRem = 0, nRb = 0, nNtAcc = 0, nMultiAcc = 0, nCollAcc = 0;

    CleanValueEngine(const Puzzle& p, const NTBank& bank, u64 seed) : P(p), nt(bank), L(p.L), rng(seed) {
        freeS.reserve(MAX_VALS);
        for (int i = MAX_VALS - 1; i >= 0; i--) freeS.push_back(i);
        freeT.reserve(MAX_TRI);
        for (int i = MAX_TRI - 1; i >= 0; i--) freeT.push_back(i);
        memset(sup, -1, sizeof sup);
        memset(remMask, 0, sizeof remMask);
        memset(Mset, 0, sizeof Mset);
        pt.init(17);
        s1Buf.init(18);
    }

    inline int look(u64 v) const {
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
            j = (j + 1) & HMASK; if (!hk[j]) break;
            size_t k = mix64(hk[j]) & HMASK;
            if (((j - k) & HMASK) >= ((j - i) & HMASK)) { hk[i] = hk[j]; hv[i] = hv[j]; i = j; }
        }
        hk[i] = 0;
    }

    inline bool removable(int u) const { return alive[u] && !isS[u] && !isT[u] && u != oneSlot; }
    inline int cost() const { return nal - nStart; }
    inline void setRemMask(int s) {
        u64 b = 1ULL << (s & 63);
        if (removable(s)) remMask[s >> 6] |= b;
        else remMask[s >> 6] &= ~b;
    }

    void addTri(int a, int b, int c, u8 m) {
        if (freeT.empty()) return;
        int t = freeT.back(); freeT.pop_back();
        tri[t] = {(u16)a, (u16)b, (u16)c, m};
        if (a != b) {
            inc[a].push_back({(u16)b, (u16)c, (u16)t, 0});
            inc[b].push_back({(u16)a, (u16)c, (u16)t, 0});
            inc[c].push_back({(u16)a, (u16)b, (u16)t, 0});
        } else {
            inc[a].push_back({(u16)c, (u16)c, (u16)t, 2});
            inc[c].push_back({(u16)a, (u16)a, (u16)t, 1});
        }
    }
    void removeIncOfTri(int x, int t) {
        auto& v = inc[x];
        for (size_t i = 0; i < v.size(); i++) {
            if (v[i].t == t) { v[i] = v.back(); v.pop_back(); return; }
        }
    }
    void delTri(int t) {
        int a = tri[t].a, b = tri[t].b, c = tri[t].c;
        removeIncOfTri(a, t);
        if (b != a) removeIncOfTri(b, t);
        removeIncOfTri(c, t);
        freeT.push_back(t);
    }

    struct Rel { int a, b, c; u8 m; };
    vector<Rel> relBuf;
    void enumerateRels(u64 w) {
        relBuf.clear();
        int z;
        u64 Lw = L / w;
        for (int i = 0; i < nal; i++) {
            int s = al[i]; u64 v = av[i];
            if (v <= L - w && (z = look(v + w)) >= 0) relBuf.push_back({-1, s, z, 0});
            if (w > v && w - v >= v && (z = look(w - v)) >= 0) relBuf.push_back({s, z, -1, 0});
            if (w > 1 && v > 1) {
                if (v <= Lw && (z = look(v * w)) >= 0) relBuf.push_back({-1, s, z, 1});
                if (v < w && w % v == 0) {
                    u64 q = w / v;
                    if (q >= v && (z = look(q)) >= 0) relBuf.push_back({s, z, -1, 1});
                }
            }
        }
        if (w <= L - w && (z = look(w + w)) >= 0) relBuf.push_back({-1, -1, z, 0});
        if (w > 1 && w <= Lw && (z = look(w * w)) >= 0) relBuf.push_back({-1, -1, z, 1});
    }
    static inline bool relDerives(const Rel& r) { return !(r.a == -1 && r.b == -1) || r.c == -1; }

    int addNode(u64 w) {
        int s = freeS.back(); freeS.pop_back();
        val[s] = w; alive[s] = true; isS[s] = false; isT[s] = false; sup[s] = -1;
        int j = (int)(lower_bound(av, av + nal, w) - av);
        memmove(av + j + 1, av + j, (nal - j) * sizeof(u64));
        memmove(al + j + 1, al + j, (nal - j) * sizeof(int));
        av[j] = w; al[j] = s; nal++;
        hput(w, s);
        if (w == 1) oneSlot = s;
        setRemMask(s);
        for (auto& r : relBuf) {
            int a = r.a < 0 ? s : r.a, b = r.b < 0 ? s : r.b, c = r.c < 0 ? s : r.c;
            if (a > b) swap(a, b);
            addTri(a, b, c, r.m);
        }
        Rok = false;
        if (!ptDirty) {
            for (int i = 0; i < nal; i++) {
                u64 v = av[i];
                fwdOps(v, w, L, [&](u64 r) {
                    if (look(r) < 0) {
                        u32 cnt = pt.addCount(r, 1);
                        if (cnt == 2) cand.push_back(r);
                    }
                });
            }
        }
        return s;
    }

    void delNode(int s) {
        u64 w = val[s];
        while (!inc[s].empty()) delTri(inc[s].back().t);
        hdel(w);
        int j = (int)(lower_bound(av, av + nal, w) - av);
        memmove(av + j, av + j + 1, (nal - j - 1) * sizeof(u64));
        memmove(al + j, al + j + 1, (nal - j - 1) * sizeof(int));
        nal--;
        alive[s] = false; freeS.push_back(s);
        if (s == oneSlot) oneSlot = -1;
        setRemMask(s);
        Rok = false;
        if (!ptDirty) {
            for (int i = 0; i < nal; i++) {
                u64 v = av[i];
                fwdOps(v, w, L, [&](u64 r) { pt.addCount(r, -1); });
            }
            fwdOps(w, w, L, [&](u64 r) { pt.addCount(r, -1); });
        }
    }

    void rebuildPairs() {
        int bits = (nal < 90) ? 15 : (nal < 180 ? 16 : 17);
        pt.init(bits);
        cand.clear();
        for (int i = 0; i < nal; i++) {
            u64 a = av[i];
            for (int j = i; j < nal; j++) {
                u64 b = av[j];
                fwdOps(a, b, L, [&](u64 r) {
                    if (look(r) < 0) {
                        u32 cnt = pt.addCount(r, 1);
                        if (cnt == 2) cand.push_back(r);
                    }
                });
            }
        }
        ptDirty = false;
    }

    void syncPairs() {
        if (ptDirty || pt.used.size() * 2 > pt.keys.size()) rebuildPairs();
    }

    void clearAll() {
        while (nal > 0) {
            int s = al[nal - 1];
            while (!inc[s].empty()) delTri(inc[s].back().t);
            hdel(val[s]);
            alive[s] = false; isS[s] = false; isT[s] = false;
            freeS.push_back(s);
            nal--;
        }
        oneSlot = -1; seeds.clear(); nStart = 0;
        memset(remMask, 0, sizeof remMask);
        memset(Mset, 0, sizeof Mset);
        nM = 0; Rok = false; ptDirty = true;
    }

    // Load a set of values and verify full closure from P.start!
    bool loadSet(const vector<u64>& S) {
        clearAll();
        unordered_set<u64> uniq;
        vector<u64> startU;
        for (u64 s : P.start) if (uniq.insert(s).second) startU.push_back(s);
        vector<u64> extra;
        for (u64 v : S) if (v >= 1 && v <= L && uniq.insert(v).second) extra.push_back(v);
        if ((int)(startU.size() + extra.size()) >= MAX_VALS - 4) return false;

        unordered_set<u64> tset(P.targets.begin(), P.targets.end());
        for (u64 t : tset) if (!uniq.count(t)) return false;

        // Add starts first
        for (u64 s : startU) {
            relBuf.clear();
            int sl = addNode(s);
            isS[sl] = true;
            if (tset.count(s)) isT[sl] = true;
            setRemMask(sl);
            seeds.push_back(sl);
        }
        nStart = (int)seeds.size();

        // Add extra values
        for (u64 v : extra) {
            enumerateRels(v);
            int sl = addNode(v);
            if (tset.count(v)) isT[sl] = true;
            setRemMask(sl);
        }
        ptDirty = true;
        return checkClosureFull();
    }

    // Exact BFS closure from starts (+ 1 if present) avoiding gone[] and freeMark[]
    int closureCount(bool useMarks) {
        memset(vis, 0, sizeof vis);
        int qt = 0;
        for (int s : seeds) { vis[s] = true; que[qt++] = s; }
        if (oneSlot >= 0 && !vis[oneSlot] && (!useMarks || (!gone[oneSlot] && !freeMark[oneSlot]))) {
            vis[oneSlot] = true; que[qt++] = oneSlot;
        }
        for (int qh = 0; qh < qt; qh++) {
            int v = que[qh];
            for (const auto& e : inc[v]) {
                if (e.fl & 2) {
                    int y = e.p;
                    if (!vis[y] && (!useMarks || (!gone[y] && !freeMark[y]))) { vis[y] = true; que[qt++] = y; }
                } else {
                    bool a = vis[e.p], b = vis[e.q];
                    if (a ^ b) {
                        int y = a ? e.q : e.p;
                        if (!useMarks || (!gone[y] && !freeMark[y])) { vis[y] = true; que[qt++] = y; }
                    }
                }
            }
        }
        return qt;
    }

    bool checkClosureFull() { return closureCount(false) == nal; }

    // Exact 512-bit fixpoint removable matrix Rb[v] (bit u = 1 iff v derivable without u)
    void recomputeRemMatrix() {
        u64 allAlive[WORDS] = {};
        for (int i = 0; i < nal; i++) {
            int s = al[i];
            allAlive[s >> 6] |= (1ULL << (s & 63));
        }
        for (int i = 0; i < nal; i++) {
            int s = al[i];
            if (isS[s] || s == oneSlot) {
                for (int w = 0; w < WORDS; w++) Rb[s][w] = allAlive[w];
                Rb[s][s >> 6] &= ~(1ULL << (s & 63));
            } else {
                for (int w = 0; w < WORDS; w++) Rb[s][w] = 0;
            }
        }
        // Worklist fixpoint
        memset(inq, 0, sizeof inq);
        int qh = 0, qt = 0;
        for (int i = 0; i < nal; i++) {
            int s = al[i];
            if (isS[s] || s == oneSlot) { wl[qt++ & (MAX_VALS - 1)] = (u16)s; inq[s] = true; }
        }
        while (qh != qt) {
            int v = wl[qh++ & (MAX_VALS - 1)]; inq[v] = false;
            const u64* Rv = Rb[v];
            for (const auto& e : inc[v]) {
                if (e.fl & 2) {
                    int y = e.p;
                    u64 chg = 0;
                    for (int w = 0; w < WORDS; w++) {
                        u64 g = Rv[w] & ~(w == (y >> 6) ? (1ULL << (y & 63)) : 0ULL);
                        u64 nw = g & ~Rb[y][w];
                        Rb[y][w] |= nw; chg |= nw;
                    }
                    if (chg && !inq[y]) { wl[qt++ & (MAX_VALS - 1)] = (u16)y; inq[y] = true; }
                } else {
                    int p = e.p, q = e.q;
                    // Using (v, p) -> q and (v, q) -> p (unless e.fl & 1 where v is c and p==q)
                    if (e.fl & 1) continue;
                    // Propagate to q from (v, p)
                    {
                        u64 chg = 0;
                        for (int w = 0; w < WORDS; w++) {
                            u64 g = (Rv[w] & Rb[p][w]) & ~(w == (q >> 6) ? (1ULL << (q & 63)) : 0ULL);
                            u64 nw = g & ~Rb[q][w];
                            Rb[q][w] |= nw; chg |= nw;
                        }
                        if (chg && !inq[q]) { wl[qt++ & (MAX_VALS - 1)] = (u16)q; inq[q] = true; }
                    }
                    // Propagate to p from (v, q)
                    {
                        u64 chg = 0;
                        for (int w = 0; w < WORDS; w++) {
                            u64 g = (Rv[w] & Rb[q][w]) & ~(w == (p >> 6) ? (1ULL << (p & 63)) : 0ULL);
                            u64 nw = g & ~Rb[p][w];
                            Rb[p][w] |= nw; chg |= nw;
                        }
                        if (chg && !inq[p]) { wl[qt++ & (MAX_VALS - 1)] = (u16)p; inq[p] = true; }
                    }
                }
            }
        }
        // Intersect Rb[v] | {v} over all alive v, masked by remMask
        for (int w = 0; w < WORDS; w++) Mset[w] = remMask[w];
        for (int i = 0; i < nal; i++) {
            int s = al[i];
            for (int w = 0; w < WORDS; w++) {
                u64 rv = Rb[s][w] | (w == (s >> 6) ? (1ULL << (s & 63)) : 0ULL);
                Mset[w] &= rv;
            }
        }
        nM = 0;
        for (int w = 0; w < WORDS; w++) nM += __builtin_popcountll(Mset[w]);
        Rok = true;
    }

    inline void ensureR() { if (!Rok) recomputeRemMatrix(); }

    int pickM() {
        int r = (int)rng(nM);
        for (int w = 0; w < WORDS; w++) {
            int c = __builtin_popcountll(Mset[w]);
            if (r < c) {
                u64 m = Mset[w];
                while (r--) m &= m - 1;
                return (w << 6) | __builtin_ctzll(m);
            }
            r -= c;
        }
        return -1;
    }

    bool canRemoveFast(int u) {
        if (!removable(u)) return false;
        gone[u] = true;
        int cnt = closureCount(true);
        gone[u] = false;
        return cnt == nal - 1;
    }

    void pruneAll() {
        ensureR();
        while (nM > 0) {
            int u = pickM();
            delNode(u);
            nRem++;
            ensureR();
        }
    }

    vector<u64> curSet() const {
        return vector<u64>(av, av + nal);
    }

    // ---- Move 1: NT-Biased Grand-Canonical Add ----
    bool addOne(double sCur) {
        syncPairs();
        if (cand.empty() || nal >= MAX_VALS - 8) return false;
        // Sample valid candidate with count >= 2
        u64 w = 0;
        for (int att = 0; att < 8; att++) {
            if (cand.empty()) return false;
            size_t idx = rng(cand.size());
            u64 c = cand[idx];
            if (look(c) >= 0 || pt.get(c) < 2) {
                cand[idx] = cand.back(); cand.pop_back();
                continue;
            }
            w = c;
            if (sCur >= 0.15 && rng.u() < 0.22) {
                double bestSc = (double)pt.get(w) + (nt.hubMap.has(w) ? 12.0 : 0.0);
                for (int q = 0; q < 5 && !cand.empty(); q++) {
                    u64 c2 = cand[rng(cand.size())];
                    if (look(c2) >= 0) continue;
                    u32 cnt2 = pt.get(c2);
                    if (cnt2 < 2) continue;
                    double sc2 = (double)cnt2 + (nt.hubMap.has(c2) ? 12.0 : 0.0);
                    if (sc2 > bestSc) { bestSc = sc2; w = c2; }
                }
            }
            break;
        }
        if (!w || w > L || look(w) >= 0) return false;
        enumerateRels(w);
        bool der = (w == 1);
        for (auto& r : relBuf) if (relDerives(r)) { der = true; break; }
        if (!der || relBuf.size() < 2) return false;
        addNode(w);
        nAdd++;
        return true;
    }

    // ---- Move 2: Number-Theoretic Hub Injection (1-op or 2-op bridge) ----
    bool ntInject() {
        if (nt.topHubs.empty() || nal >= MAX_VALS - 10) return false;
        syncPairs();
        for (int att = 0; att < 5; att++) {
            u64 H = nt.topHubs[rng(nt.topHubs.size())];
            if (H > L || look(H) >= 0) continue;
            enumerateRels(H);
            bool der = (H == 1);
            for (auto& r : relBuf) if (relDerives(r)) { der = true; break; }
            if (der) {
                addNode(H); nNtAcc++; nAdd++; return true;
            }
            u64 bridge = 0;
            int off = (int)rng(nal);
            for (int k = 0; k < nal && k < 48 && !bridge; k++) {
                u64 a = av[(off + k) % nal];
                invOps(H, a, L, [&](u64 w) {
                    if (!bridge && w >= 1 && w <= L && look(w) < 0 && (w == 1 || pt.get(w) >= 1)) bridge = w;
                });
            }
            if (bridge) {
                enumerateRels(bridge);
                bool d1 = (bridge == 1);
                for (auto& r : relBuf) if (relDerives(r)) { d1 = true; break; }
                if (d1) {
                    addNode(bridge); nAdd++;
                    enumerateRels(H);
                    bool d2 = false; for (auto& r : relBuf) if (relDerives(r)) { d2 = true; break; }
                    if (d2) { addNode(H); nNtAcc++; nAdd++; return true; }
                }
            }
        }
        return false;
    }

    // Compute exclusive removable cone Rm(xs) when xs are treated as free!
    int computeRmMulti(const vector<int>& xs, vector<int>& Rm, int capRm) {
        Rm.clear();
        for (int x : xs) freeMark[x] = true;
        // Iteratively remove removable nodes whose absence keeps all remaining nodes derivable
        vector<int> candRm;
        for (int x : xs) {
            for (const auto& e : inc[x]) {
                if (e.fl & 2) continue;
                if (removable(e.p) && !freeMark[e.p]) candRm.push_back(e.p);
                if (removable(e.q) && !freeMark[e.q]) candRm.push_back(e.q);
            }
        }
        int curAlive = nal;
        while (!candRm.empty() && (int)Rm.size() < capRm) {
            int idx = (int)rng(candRm.size());
            int u = candRm[idx]; candRm[idx] = candRm.back(); candRm.pop_back();
            if (gone[u] || freeMark[u] || !removable(u)) continue;
            gone[u] = true;
            if (closureCount(true) == curAlive - 1) {
                curAlive--;
                Rm.push_back(u);
                for (const auto& e : inc[u]) {
                    if (e.fl & 2) continue;
                    if (removable(e.p) && !gone[e.p] && !freeMark[e.p]) candRm.push_back(e.p);
                    if (removable(e.q) && !gone[e.q] && !freeMark[e.q]) candRm.push_back(e.q);
                }
            } else {
                gone[u] = false;
            }
        }
        return (int)Rm.size();
    }

    void releaseMarks(const vector<int>& xs, const vector<int>& Rm) {
        for (int r : Rm) gone[r] = false;
        for (int x : xs) freeMark[x] = false;
    }

    // ---- Move 3: Deep Near-Miss + Exact-Division + Horner Rebuild for Single Value X ----
    bool rebuildMove(int allow) {
        nRb++;
        int x = -1;
        for (int g = 0; g < 32; g++) {
            int s = al[rng(nal)];
            if (!isS[s] && s != oneSlot) { x = s; break; }
        }
        if (x < 0) return false;
        vector<int> xs = {x}, Rm;
        int f = computeRmMulti(xs, Rm, 9);
        if (f == 0 || (f == 1 && allow <= 0)) { releaseMarks(xs, Rm); return false; }

        // Build K = closure(starts, V \ ({x} U Rm))
        int qt = closureCount(true);
        vector<u64> K(qt);
        for (int i = 0; i < qt; i++) K[i] = val[que[i]];
        sort(K.begin(), K.end());
        u64 X = val[x];
        vector<u64> rmVals; for (int r : Rm) rmVals.push_back(val[r]);
        releaseMarks(xs, Rm);

        auto hasK = [&](u64 v) { return binary_search(K.begin(), K.end(), v); };
        int lim = min(4, f + allow);

        // Build compact S1(K) hash + sorted list using reusable zero-alloc FastHash!
        s1Buf.clear();
        if (!hasK(1)) s1Buf.setIfAbsent(1, 1);
        int nk = (int)K.size();
        for (int i = 0; i < nk; i++) {
            u64 a = K[i];
            for (int j = i; j < nk; j++) {
                fwdOps(a, K[j], L, [&](u64 r) { if (!hasK(r)) s1Buf.setIfAbsent(r, 1); });
            }
        }
        auto inS1 = [&](u64 v) { return s1Buf.has(v); };

        vector<u64> bestPlan;
        int bestNet = allow + 1;
        int ties = 0;
        unordered_set<u64> rmSet(rmVals.begin(), rmVals.end());

        auto offer = [&](const vector<u64>& pl) {
            int cNew = 0, kept = 0;
            for (u64 v : pl) {
                if (hasK(v) || v == X) continue;
                int s = look(v);
                if (s < 0) cNew++;
                else if (rmSet.count(v)) kept++;
            }
            if (cNew > lim || (kept == (int)pl.size() && kept >= f)) return;
            int net = cNew - (f - kept);
            if (net < bestNet) { bestNet = net; bestPlan = pl; ties = 1; }
            else if (net == bestNet && rng(++ties) == 0) { bestPlan = pl; }
        };

        // (a) 0-op & 1-op
        for (u64 k : K) {
            invOps(X, k, L, [&](u64 w) {
                if (w == X) return;
                if (hasK(w)) offer({});
                else if (lim >= 1 && inS1(w)) offer({w});
            });
        }
        // (b) 2-op: X = k op w2, w2 = k' op w1 (w1 in S1) OR X = w1 op w2 (both in S1)
        if (lim >= 2 && bestNet > -f + 1) {
            s1VecBuf.clear();
            s1VecBuf.reserve(s1Buf.used.size());
            for (u32 idx : s1Buf.used) if (s1Buf.keys[idx]) s1VecBuf.push_back(s1Buf.keys[idx]);
            sort(s1VecBuf.begin(), s1VecBuf.end());
            const auto& s1v = s1VecBuf;
            // Nearest S1 to X
            auto it = lower_bound(s1v.begin(), s1v.end(), X);
            for (int dd = -12; dd <= 12; dd++) {
                i64 idx = (i64)(it - s1v.begin()) + dd;
                if (idx < 0 || idx >= (i64)s1v.size()) continue;
                u64 p = s1v[idx], r = p > X ? p - X : X - p;
                if (r > 0 && inS1(r)) offer({p, r});
            }
            // Nearest product k * s1 to X (2 or 3 new values!)
            for (u64 k : K) {
                if (k < 2 || X / k < 2) continue;
                u64 q = X / k;
                auto jt = lower_bound(s1v.begin(), s1v.end(), q);
                for (int dd = -2; dd <= 2; dd++) {
                    i64 idx = (i64)(jt - s1v.begin()) + dd;
                    if (idx < 0 || idx >= (i64)s1v.size()) continue;
                    u64 w = s1v[idx];
                    if (w > L / k) continue;
                    u64 P_v = w * k, R = P_v > X ? P_v - X : X - P_v;
                    if (R == 0) offer({w});
                    else if (hasK(R)) offer({w, P_v});
                    else if (lim >= 3 && inS1(R)) offer({w, P_v, R});
                }
            }
            // Exact-division & Horner: X = y * d +- k or X = y / d with y = P +- v (P in S1 U K)
            for (u64 k : K) {
                if (k < 2) continue;
                // X * k <= L
                if (X <= L / k) {
                    u64 y = X * k;
                    auto jt = lower_bound(s1v.begin(), s1v.end(), y);
                    for (int dd = -2; dd <= 2; dd++) {
                        i64 idx = (i64)(jt - s1v.begin()) + dd;
                        if (idx < 0 || idx >= (i64)s1v.size()) continue;
                        u64 P_v = s1v[idx], R = P_v > y ? P_v - y : y - P_v;
                        if (R == 0) offer({y});
                        else if (hasK(R)) offer({P_v, y});
                        else if (lim >= 3 && inS1(R)) offer({P_v, R, y});
                    }
                }
                // (X +- k2) / k
                if (X % k == 0 && X / k >= 2) {
                    u64 y = X / k;
                    auto jt = lower_bound(s1v.begin(), s1v.end(), y);
                    for (int dd = -2; dd <= 2; dd++) {
                        i64 idx = (i64)(jt - s1v.begin()) + dd;
                        if (idx < 0 || idx >= (i64)s1v.size()) continue;
                        u64 P_v = s1v[idx], R = P_v > y ? P_v - y : y - P_v;
                        if (R == 0) offer({y});
                        else if (hasK(R)) offer({P_v, y});
                        else if (lim >= 3 && inS1(R)) offer({P_v, R, y});
                    }
                }
            }
        }

        if (bestNet > allow) return false;
        // Apply plan atomically via clean loadSet (fallback to snap if anything fails)
        vector<u64> snap = curSet();
        int c0 = cost();
        vector<u64> nextS;
        for (u64 v : snap) if (!rmSet.count(v)) nextS.push_back(v);
        for (u64 v : bestPlan) nextS.push_back(v);
        if (loadSet(nextS) && cost() <= c0 + allow) {
            return true;
        }
        loadSet(snap);
        return false;
    }

    // ---- Move 4: Backward-Intersection Birthday-Collision (Zero-Temp Quench Polish!) ----
    bool birthdayCollision() {
        syncPairs();
        struct TNode { u64 val; int f; vector<u64> rm; };
        vector<TNode> nodes;
        for (int i = 0; i < nal; i++) {
            int s = al[i];
            if (!isT[s] || isS[s] || s == oneSlot) continue;
            vector<int> xs = {s}, Rm;
            int f = computeRmMulti(xs, Rm, 6);
            if (f >= 2) {
                vector<u64> rmv; for (int r : Rm) rmv.push_back(val[r]);
                nodes.push_back({val[s], f, rmv});
            }
            releaseMarks(xs, Rm);
        }
        if (nodes.size() < 2) return false;
        for (size_t i = nodes.size(); i > 1; i--) swap(nodes[i - 1], nodes[rng(i)]);
        if (nodes.size() > 16) nodes.resize(16);

        unordered_map<u64, u32> hits;
        hits.reserve(nodes.size() * nal * 2);
        for (size_t ni = 0; ni < nodes.size(); ni++) {
            u64 X = nodes[ni].val; u32 bit = 1u << ni;
            for (int j = 0; j < nal; j++) {
                u64 a = av[j]; if (a == X) continue;
                invOps(X, a, L, [&](u64 w) {
                    if (w >= 1 && w <= L && look(w) < 0 && (w == 1 || pt.get(w) >= 1)) hits[w] |= bit;
                });
            }
        }
        vector<pair<int, pair<u64, u32>>> colls;
        for (auto& kv : hits) {
            if (__builtin_popcount(kv.second) >= 2) {
                int fsum = 0;
                for (size_t ni = 0; ni < nodes.size(); ni++) if (kv.second >> ni & 1) fsum += nodes[ni].f;
                colls.push_back({fsum, kv});
            }
        }
        if (colls.empty()) return false;
        sort(colls.begin(), colls.end(), [](auto& a, auto& b) { return a.first > b.first; });
        vector<u64> snap = curSet(); int c0 = cost();
        for (size_t ci = 0; ci < colls.size() && ci < 10; ci++) {
            u64 w = colls[ci].second.first; u32 mask = colls[ci].second.second;
            unordered_set<u64> rmAll;
            for (size_t ni = 0; ni < nodes.size(); ni++) if (mask >> ni & 1) for (u64 rv : nodes[ni].rm) rmAll.insert(rv);
            vector<u64> nextS = snap; nextS.push_back(w);
            if (!loadSet(nextS)) { loadSet(snap); continue; }
            for (u64 rv : rmAll) { int s = look(rv); if (s >= 0 && canRemoveFast(s)) delNode(s); }
            pruneAll();
            if (cost() < c0) { nCollAcc++; return true; }
            loadSet(snap);
        }
        loadSet(snap);
        return false;
    }

    // ---- One PT Slice at Fixed Fugacity sFix ----
    void runSlice(double sliceSecs, double sFix, double rbFrac, bool isHot, bool isCold) {
        double t0 = nowSec();
        double pRb = isCold ? 0.04 : 0.015;
        for (ll it = 0;; it++) {
            if ((it & 31) == 0 && nowSec() - t0 >= sliceSecs) break;
            ensureR();
            double tot = sFix + nM;
            if (!nM || rng.u() * tot < sFix) addOne(sFix);
            else { int u = pickM(); delNode(u); nRem++; }
            if (rbFrac > 0 && rng.u() < pRb) {
                if (isHot && rng.u() < 0.20) ntInject();
                else rebuildMove(isCold ? 0 : (rng.u() < min(0.35, sFix * 0.05) ? 1 : 0));
            }
        }
    }
};

// ==================== 6. REGISTER-AWARE REPAIR (When Shorter Value Set Hits 48-Reg Wall) ====================

static bool repairTo48Regs(const Puzzle& P, const NTBank& nt, const vector<u64>& startSet, vector<Ins>& out, double secs, Rng& rng) {
    CleanScheduler sch(P);
    if (sch.schedule(startSet, out, min(1.5, secs * 0.35), rng, 20)) return true;
    double tEnd = nowSec() + secs;
    auto engPtr = make_unique<CleanValueEngine>(P, nt, rng.next());
    auto& eng = *engPtr;
    if (!eng.loadSet(startSet)) return false;
    int c0 = eng.cost();
    double bestPen = sch.bCur;
    vector<u64> bestS = startSet;

    while (nowSec() < tEnd) {
        vector<u64> snap = eng.curSet();
        // Neutral swap (add 1 candidate, remove 1 different value!) or 0-net rebuild
        bool moved = false;
        if (rng(4) == 0) moved = eng.rebuildMove(0);
        else {
            if (eng.addOne(0.5)) {
                eng.ensureR();
                if (eng.nM > 1) {
                    int u = eng.pickM();
                    eng.delNode(u);
                    eng.pruneAll();
                    moved = (eng.cost() <= c0);
                }
            }
        }
        if (moved && eng.cost() <= c0) {
            vector<u64> cs = eng.curSet();
            if (sch.schedule(cs, out, 0.15, rng, 3)) return true;
            if (sch.bCur < bestPen || rng.u() < 0.12) {
                bestPen = min(bestPen, sch.bCur);
                bestS = cs;
            } else {
                eng.loadSet(snap);
            }
        } else {
            eng.loadSet(snap);
        }
    }
    return false;
}

// ==================== 7. FULL CLEAN-ROOM PIPELINE PER PUZZLE (STAGE 1 + STAGE 2 PT) ====================

struct SolveStats {
    string id;
    int stage1Len = 0;
    int finalLen = 0;
    int rawMin = 1 << 30;
    int unfit = 0;
    double swRate = 0.0;
    double minOvl = 1.0;
    vector<Ins> prog;
};

static SolveStats solveCleanRoom(const Puzzle& P, double ptSecs, int nRep, double sLo, double sHi, double repSecs, u64 seed,
                                 const vector<Ins>* resumeProg = nullptr) {
    SolveStats st;
    st.id = P.id;
    Rng rng(seed ^ mix64((u64)P.L));

    // 0. Exact BFS for tiny puzzles (100% globally optimal!)
    if (!resumeProg && P.L <= 32 && P.targets.size() <= 6) {
        if (solveTinyExact(P, st.prog)) {
            st.stage1Len = st.finalLen = (int)st.prog.size();
            return st;
        }
    }

    // 1. Number-Theoretic Pre-Analysis
    NTBank nt;
    nt.build(P, seed);

    // 2. Stage 1: Multi-Lineage Clean-Room Construction (or resume from our own previous clean-room checkpoint!)
    vector<vector<u64>> lineages;
    CleanScheduler sch(P);
    auto quencherPtr = make_unique<CleanValueEngine>(P, nt, seed * 999983ULL + 7);
    auto& quencher = *quencherPtr;

    auto acceptCandidateSet = [&](const vector<u64>& S, double schedBudget) -> bool {
        if (!quencher.loadSet(S)) return false;
        quencher.pruneAll();
        int c = quencher.cost();
        if (!st.prog.empty() && c >= st.finalLen) return false;
        vector<Ins> out;
        if (sch.schedule(quencher.curSet(), out, schedBudget, rng, 15)) {
            st.prog = out;
            st.finalLen = (int)out.size();
            return true;
        }
        return false;
    };

    if (resumeProg && !resumeProg->empty()) {
        // Reconstruct value set from our own previous clean-room program
        u64 R[48] = {}; for (size_t i = 0; i < P.start.size(); i++) R[i] = P.start[i];
        vector<u64> S;
        for (auto& I : *resumeProg) {
            u64 x = R[I.a], y = R[I.b];
            u64 v = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y;
            R[I.d] = v; S.push_back(v);
        }
        st.prog = *resumeProg;
        st.finalLen = st.stage1Len = (int)st.prog.size();
        lineages.push_back(S);
        // Also generate 2 fresh clean-room diverse lineages to feed hot PT replicas for crossover!
        if (ptSecs > 0.5) {
            CleanConstructor ctor(P, nt);
            for (int m : {0, 3}) {
                auto Snew = ctor.construct(m, seed + 131 * (m + 1));
                if (quencher.loadSet(Snew)) {
                    quencher.pruneAll();
                    for (int p = 0; p < 12; p++) { quencher.rebuildMove(0); quencher.pruneAll(); }
                    lineages.push_back(quencher.curSet());
                    acceptCandidateSet(quencher.curSet(), 0.25);
                }
            }
        }
    } else {
        CleanConstructor ctor(P, nt);
        int nBuilds = 3;
        int modes[3] = {0, 1, 3};
        for (int b = 0; b < nBuilds; b++) {
            int mode = modes[b];
            vector<u64> S = ctor.construct(mode, seed * 31 + b * 1009 + 17);
            if (!quencher.loadSet(S)) continue;
            quencher.pruneAll();
            for (int p = 0; p < 12; p++) {
                if (p == 6) quencher.birthdayCollision();
                else quencher.rebuildMove(0);
                quencher.pruneAll();
            }
            vector<u64> qS = quencher.curSet();
            lineages.push_back(qS);
            acceptCandidateSet(qS, 0.25);
        }
        // If all failed 48-reg scheduling (very rare on 60-bit independent), run repair on shortest lineage!
        if (st.prog.empty() && !lineages.empty()) {
            sort(lineages.begin(), lineages.end(), [](auto& a, auto& b) { return a.size() < b.size(); });
            if (repairTo48Regs(P, nt, lineages[0], st.prog, 5.0, rng)) {
                st.finalLen = (int)st.prog.size();
            } else {
                // Absolute guaranteed 2-register binary fallback (always fits 48 regs!)
                vector<u64> S = P.start;
                u64 one = 1;
                vector<Ins> fb;
                // Find or make 1 in reg 47
                int r1 = -1;
                for (size_t i = 0; i < P.start.size(); i++) if (P.start[i] == 1) r1 = (int)i;
                if (r1 < 0) { fb.push_back({'/', 0, 0, 47}); r1 = 47; }
                int acc = 46;
                unordered_set<u64> initS(P.start.begin(), P.start.end());
                for (u64 t : P.targets) {
                    if (initS.count(t)) continue;
                    int bits = 63 - __builtin_clzll(t);
                    int curR = r1;
                    for (int bi = bits - 1; bi >= 0; bi--) {
                        fb.push_back({'+', curR, curR, acc});
                        curR = acc;
                        if ((t >> bi) & 1) fb.push_back({'+', curR, r1, acc});
                    }
                }
                if (validateProg(P, fb) == (int)fb.size()) { st.prog = fb; st.finalLen = (int)fb.size(); }
            }
        }
        // Quick pairwise union-crossover among our Stage-1 clean-room lineages!
        if (lineages.size() >= 2) {
            sort(lineages.begin(), lineages.end(), [](auto& a, auto& b) { return a.size() < b.size(); });
            for (size_t i = 0; i < min<size_t>(lineages.size(), 3); i++) {
                for (size_t j = i + 1; j < min<size_t>(lineages.size(), 4); j++) {
                    vector<u64> U = lineages[i];
                    U.insert(U.end(), lineages[j].begin(), lineages[j].end());
                    sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
                    if ((int)U.size() < MAX_VALS - 16) {
                        for (int tr = 0; tr < 3; tr++) {
                            if (quencher.loadSet(U)) {
                                quencher.pruneAll();
                                for (int p = 0; p < 15; p++) { quencher.rebuildMove(0); quencher.pruneAll(); }
                                acceptCandidateSet(quencher.curSet(), 0.25);
                            }
                        }
                    }
                }
            }
        }
        st.stage1Len = st.finalLen;
    }

    if (ptSecs <= 0.05 || lineages.empty() || st.finalLen <= (int)P.targets.size()) return st;

    // 3. Stage 2: Adaptive Molten Parallel-Tempering Replica-Exchange + Live Union-Crossover!
    double tStart = nowSec();
    sort(lineages.begin(), lineages.end(), [](auto& a, auto& b) { return a.size() < b.size(); });
    vector<u64> S0 = lineages[0];
    // Re-extract S0 from current best verified st.prog so cold replica starts at exact verified best!
    {
        u64 R[48] = {}; for (size_t i = 0; i < P.start.size(); i++) R[i] = P.start[i];
        S0.clear(); for (u64 s : P.start) S0.push_back(s);
        for (auto& I : st.prog) {
            u64 x = R[I.a], y = R[I.b];
            u64 v = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y;
            R[I.d] = v; S0.push_back(v);
        }
        sort(S0.begin(), S0.end()); S0.erase(unique(S0.begin(), S0.end()), S0.end());
    }

    vector<CleanValueEngine*> reps;
    vector<double> sv(nRep);
    vector<int> at(nRep);
    for (int i = 0; i < nRep; i++) {
        auto* w = new CleanValueEngine(P, nt, seed * 104729ULL + 37ULL * i + 19);
        sv[i] = sLo * pow(sHi / sLo, (double)i / max(1, nRep - 1));
        at[i] = i;
        // Seed hottest replicas with alternative clean-room lineages from Stage 1!
        const vector<u64>& initS = (i >= nRep - 2 && lineages.size() > (size_t)(nRep - i)) ? lineages[nRep - i] : S0;
        if (!w->loadSet(initS)) w->loadSet(S0);
        reps.push_back(w);
    }

    map<int, vector<vector<u64>>> unfitPool;
    auto noteUnfit = [&](int c, const vector<u64>& S) {
        st.unfit++; st.rawMin = min(st.rawMin, c);
        if (c >= st.finalLen) return;
        auto q = S; sort(q.begin(), q.end());
        auto& v = unfitPool[c];
        for (auto o : v) { sort(o.begin(), o.end()); if (o == q) return; }
        if (v.size() < 4) v.push_back(S); else v[rng(v.size())] = S;
        while (!unfitPool.empty() && unfitPool.rbegin()->first >= st.finalLen) unfitPool.erase(prev(unfitPool.end()));
    };

    auto quenchAndTry = [&](const vector<u64>& S, int orders, int polish) -> pair<int, vector<u64>> {
        int bestC = 1 << 30; vector<u64> bestQ;
        for (int o = 0; o < orders; o++) {
            if (!quencher.loadSet(S)) continue;
            quencher.pruneAll();
            int c = quencher.cost();
            if (c <= st.finalLen + 3 && polish > 0) {
                for (int p = 0; p < polish; p++) {
                    if (p == polish / 2) quencher.birthdayCollision();
                    else quencher.rebuildMove(0);
                    quencher.pruneAll();
                    if (quencher.cost() < st.finalLen) break;
                }
                c = quencher.cost();
            }
            if (c < bestC) {
                bestC = c; bestQ = quencher.curSet();
                if (c < st.finalLen) {
                    vector<Ins> out;
                    if (sch.schedule(bestQ, out, 0.35, rng, 10) && (int)out.size() < st.finalLen) {
                        st.prog = out; st.finalLen = (int)out.size();
                        while (!unfitPool.empty() && unfitPool.rbegin()->first >= st.finalLen) unfitPool.erase(prev(unfitPool.end()));
                    } else {
                        noteUnfit(c, bestQ);
                    }
                }
            }
        }
        return {bestC, bestQ};
    };

    vector<vector<u64>> archive = lineages;
    if (archive.size() > 12) archive.resize(12);

    ll swAccTot = 0, swTryTot = 0;
    vector<ll> swAcc(max(1, nRep - 1), 0), swTry(max(1, nRep - 1), 0);
    double sliceSecs = max(0.015, min(0.05, ptSecs / (nRep * 14.0)));
    int round = 0;
    double lastQ = tStart, lastX = tStart;

    while (nowSec() - tStart < ptSecs) {
        round++;
        for (int i = 0; i < nRep; i++) {
            if (nowSec() - tStart >= ptSecs) break;
            reps[at[i]]->runSlice(sliceSecs, sv[i], 0.35, i >= nRep / 2, i < max(2, nRep / 4));
        }
        // Replica Exchange
        for (int i = (round & 1); i + 1 < nRep; i += 2) {
            int ci = reps[at[i]]->cost(), cj = reps[at[i + 1]]->cost();
            double d = (log(sv[i + 1]) - log(sv[i])) * (ci - cj);
            swTryTot++; swTry[i]++;
            if (d >= 0 || rng.u() < exp(d)) {
                swap(at[i], at[i + 1]);
                swAccTot++; swAcc[i]++;
            }
        }
        // Adaptive ladder
        if (round % 12 == 0 && nRep >= 4) {
            vector<double> gaps(nRep - 1); double sumG = 0;
            for (int i = 0; i < nRep - 1; i++) {
                double rate = (double)swAcc[i] / max<ll>(1, swTry[i]);
                double g = log(sv[i + 1]) - log(sv[i]);
                if (rate < 0.20) g *= 0.85;
                else if (rate > 0.55) g *= 1.15;
                g = max(0.10, min(2.0, g));
                gaps[i] = g; sumG += g;
                swAcc[i] = swTry[i] = 0;
            }
            double totSpan = log(sHi) - log(sLo), cur = log(sLo);
            for (int i = 1; i < nRep - 1; i++) { cur += gaps[i - 1] * (totSpan / sumG); sv[i] = exp(cur); }
        }
        // Quench & Mini-Polish across replicas
        if (nowSec() - lastQ >= max(0.35, sliceSecs * nRep * 1.1)) {
            lastQ = nowSec();
            for (int i = 0; i < nRep; i++) {
                if (nowSec() - tStart >= ptSecs) break;
                auto cs = reps[at[i]]->curSet();
                int hit = 0; for (u64 v : cs) if (binary_search(S0.begin(), S0.end(), v)) hit++;
                double ovl = (double)hit / max<size_t>(1, max(S0.size(), cs.size()));
                st.minOvl = min(st.minOvl, ovl);
                if ((int)cs.size() - (int)P.start.size() > st.finalLen + 28) continue;
                auto [qc, qS] = quenchAndTry(cs, i < nRep / 3 ? 2 : 1, i < nRep / 2 ? 12 : 6);
                if (!qS.empty() && qc <= st.finalLen + 4) {
                    if (archive.size() < 16) archive.push_back(qS);
                    else archive[rng(archive.size())] = qS;
                }
            }
        }
        // Live Basin Union-Crossover
        if (round % 4 == 0 && nowSec() - lastX >= 0.7) {
            lastX = nowSec();
            const vector<u64>& Sa = (!archive.empty() && rng(2)) ? archive[rng(archive.size())] : reps[at[rng(nRep / 2)]]->curSet();
            const vector<u64>& Sb = reps[at[nRep / 3 + rng(nRep - nRep / 3)]]->curSet();
            vector<u64> U = Sa; U.insert(U.end(), Sb.begin(), Sb.end());
            sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
            if ((int)U.size() < MAX_VALS - 16 && (int)U.size() > (int)max(Sa.size(), Sb.size()) + 2) {
                auto [hc, hS] = quenchAndTry(U, 3, 16);
                if (!hS.empty() && hc <= st.finalLen + 1) reps[at[max(1, nRep / 4)]]->loadSet(hS);
            }
        }
    }

    for (int i = 0; i < nRep; i++) {
        quenchAndTry(reps[at[i]]->curSet(), 3, 20);
        delete reps[at[i]];
    }
    st.swRate = (double)swAccTot / max<ll>(1, swTryTot);

    // Final Register-Wall Repair on shortest unfit sets
    if (!unfitPool.empty() && repSecs > 0.2) {
        double tR0 = nowSec();
        for (auto& kv : unfitPool) {
            if (kv.first >= st.finalLen) break;
            for (auto& S : kv.second) {
                double rem = repSecs - (nowSec() - tR0);
                if (rem < 0.3) break;
                vector<Ins> out;
                if (repairTo48Regs(P, nt, S, out, rem, rng) && (int)out.size() < st.finalLen) {
                    st.prog = out; st.finalLen = (int)out.size();
                    break;
                }
            }
            if (nowSec() - tR0 >= repSecs) break;
        }
    }
    return st;
}

// ==================== 8. CSV I/O & PARALLEL CAMPAIGN RUNNER ====================

static vector<u64> parseList(const string& s) {
    vector<u64> r; u64 cur = 0; bool in = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in = true; }
        else { if (in) r.push_back(cur); cur = 0; in = false; }
    }
    if (in) r.push_back(cur);
    return r;
}

static vector<Puzzle> loadPuzzles(const string& path) {
    ifstream f(path); string line; vector<Puzzle> out; getline(f, line);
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
        out.push_back(p);
    }
    return out;
}

static map<string, vector<Ins>> loadCleanResume(const string& path) {
    map<string, vector<Ins>> out;
    if (path.empty()) return out;
    ifstream f(path); string line;
    if (!getline(f, line)) return out;
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(',');
        if (c1 == string::npos) continue;
        string id = line.substr(0, c1);
        vector<Ins> prog;
        size_t p = c1 + 1;
        while ((p = line.find('[', p)) != string::npos) {
            size_t q = line.find(']', p);
            if (q == string::npos) break;
            string tok = line.substr(p + 1, q - p - 1);
            char op = 0; for (char ch : tok) if (ch == '+' || ch == '-' || ch == '*' || ch == '/') { op = ch; break; }
            if (op) { auto nums = parseList(tok); if (nums.size() == 3) prog.push_back({op, (int)nums[0], (int)nums[1], (int)nums[2]}); }
            p = q + 1;
        }
        out[id] = move(prog);
    }
    return out;
}

static void writeSubmissionCSV(const string& path, const vector<Puzzle>& puzzles, const map<string, vector<Ins>>& progs) {
    ofstream f(path);
    f << "id,program\n";
    for (const auto& P : puzzles) {
        auto it = progs.find(P.id);
        f << P.id << ",\"[";
        if (it != progs.end()) {
            const auto& pr = it->second;
            for (size_t i = 0; i < pr.size(); i++) {
                if (i) f << ",";
                f << "[\"\"";
                f << pr[i].op;
                f << "\"\"," << pr[i].a << "," << pr[i].b << "," << pr[i].d << "]";
            }
        }
        f << "]\"\n";
    }
}

int main(int argc, char** argv) {
    string puzPath, outCsv, resumeCsv, onlyIdsPath;
    double ptSecs = 0.0, sLo = 0.01, sHi = 10.0, repSecs = 4.0;
    int threads = 3, nRep = 8;
    u64 seed = 20261225ULL;
    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--out") outCsv = nx();
        else if (a == "--resume") resumeCsv = nx();
        else if (a == "--ids") onlyIdsPath = nx();
        else if (a == "--secs") ptSecs = stod(nx());
        else if (a == "--threads") threads = min(3, max(1, stoi(nx())));
        else if (a == "--replicas") nRep = max(4, min(16, stoi(nx())));
        else if (a == "--slo") sLo = stod(nx());
        else if (a == "--shi") sHi = stod(nx());
        else if (a == "--repair") repSecs = stod(nx());
        else if (a == "--seed") seed = stoull(nx());
    }

    auto puzzles = loadPuzzles(puzPath);
    auto progs = loadCleanResume(resumeCsv);

    // Optional subset of IDs to optimize (with per-ID time budgets if provided: "id secs" or just "id")
    vector<pair<int, double>> workList;
    if (!onlyIdsPath.empty()) {
        unordered_map<string, int> id2i;
        for (size_t i = 0; i < puzzles.size(); i++) id2i[puzzles[i].id] = (int)i;
        ifstream f(onlyIdsPath); string line;
        while (getline(f, line)) {
            if (line.empty()) continue;
            stringstream ss(line); string pid; double s = ptSecs;
            ss >> pid; if (ss >> s) {} else s = ptSecs;
            if (id2i.count(pid)) workList.push_back({id2i[pid], s});
        }
    } else {
        for (size_t i = 0; i < puzzles.size(); i++) workList.push_back({(int)i, ptSecs});
    }

    printf("CLEAN-ROOM NT+PT SOLVER: %zu jobs (of %zu puzzles) | threads=%d | ptSecs=%.1f | rep=%d | s=[%.3f,%.1f]\n",
           workList.size(), puzzles.size(), threads, ptSecs, nRep, sLo, sHi);
    fflush(stdout);

    atomic<size_t> nextIdx(0);
    mutex mtx;
    int doneCnt = 0;
    long long totS1 = 0, totFin = 0;
    double tAll0 = nowSec();

    auto worker = [&]() {
        for (;;) {
            size_t wi = nextIdx++;
            if (wi >= workList.size()) break;
            int pi = workList[wi].first;
            double secs = workList[wi].second;
            const Puzzle& P = puzzles[pi];

            const vector<Ins>* prevPtr = nullptr;
            vector<Ins> prevCopy;
            {
                lock_guard<mutex> lk(mtx);
                auto it = progs.find(P.id);
                if (it != progs.end()) { prevCopy = it->second; prevPtr = &prevCopy; }
            }

            SolveStats st = solveCleanRoom(P, secs, nRep, sLo, sHi, repSecs, seed + (u64)pi * 9973ULL, prevPtr);
            int vlen = validateProg(P, st.prog);

            lock_guard<mutex> lk(mtx);
            doneCnt++;
            if (vlen == st.finalLen && (progs.find(P.id) == progs.end() || st.finalLen < (int)progs[P.id].size())) {
                progs[P.id] = st.prog;
            }
            int curBest = progs.count(P.id) ? (int)progs[P.id].size() : -1;
            totS1 += st.stage1Len;
            totFin += curBest;
            if (secs > 0.5 || workList.size() <= 50 || doneCnt % 25 == 0 || doneCnt == (int)workList.size() || (prevPtr && curBest < (int)prevPtr->size())) {
                printf("[%4d/%zu] %s: s1=%3d -> best=%3d (prev=%3d) | rawMin=%3d unfit=%d sw=%.2f ovl=%.2f | el=%.1fs\n",
                       doneCnt, workList.size(), P.id.c_str(), st.stage1Len, curBest,
                       prevPtr ? (int)prevPtr->size() : -1,
                       st.rawMin < (1 << 30) ? st.rawMin : curBest, st.unfit, st.swRate, st.minOvl, nowSec() - tAll0);
                fflush(stdout);
            }
        }
    };

    vector<thread> th;
    for (int t = 0; t < threads; t++) th.emplace_back(worker);
    for (auto& t : th) t.join();

    // Compute total score across all 1000 puzzles
    long long grandTotal = 0;
    int validCnt = 0;
    for (const auto& P : puzzles) {
        auto it = progs.find(P.id);
        if (it != progs.end() && validateProg(P, it->second) == (int)it->second.size()) {
            grandTotal += (long long)it->second.size();
            validCnt++;
        }
    }
    printf("DONE in %.1fs | valid=%d/%zu | GRAND TOTAL CLEAN-ROOM SCORE = %lld\n",
           nowSec() - tAll0, validCnt, puzzles.size(), grandTotal);
    if (!outCsv.empty() && validCnt == (int)puzzles.size()) {
        writeSubmissionCSV(outCsv, puzzles, progs);
        printf("Wrote clean-room submission to %s\n", outCsv.c_str());
    }
    return 0;
}
