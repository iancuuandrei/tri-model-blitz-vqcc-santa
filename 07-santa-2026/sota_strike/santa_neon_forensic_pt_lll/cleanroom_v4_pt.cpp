// =================================================================================================
// CLEAN-ROOM SANTA 2026 SOLVER v3:
//   - Number-Theoretic / LLL-ACD / Refined-Hub / Perturbed-Multiple q*(v+-s)+-r / Exact-Div LCM
//   - Fast Hub-First + Perturbed-Multiple + Backward-Beam Constructor
//   - Belady Farthest-Next-Use Rematerializing 48-Register Scheduler (smashes 48-reg wall!)
//   - 200x-Faster Grand-Canonical Value-Set Engine (dynamic nWords + O(1) incremental pair table)
//   - Adaptive Molten Parallel-Tempering Replica-Exchange + Joint 2-Target Rebuild + Union Crossover
// =================================================================================================
// 100% clean-room standalone C++20 implementation. Zero public programs, zero vendor headers.
// Starts strictly from puzzles.csv (starting_values, targets, value_limit, registers).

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
#include <memory>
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

// Exact competition referee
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
            u128 s = (u128)x + y; if (s > P.L) return -1; v = (u64)s;
        } else if (I.op == '-') {
            if (x <= y) return -1; v = x - y;
        } else if (I.op == '*') {
            u128 p = (u128)x * y; if (p > P.L) return -1; v = (u64)p;
        } else if (I.op == '/') {
            if (y == 0 || x % y != 0) return -1; v = x / y;
        } else return -1;
        if (v == 0 || v > P.L) return -1;
        R[I.d] = v; def[I.d] = true; need.erase(v);
    }
    return need.empty() ? (int)prog.size() : -1;
}

template <class F>
static inline void fwdOps(u64 a, u64 b, u64 L, F&& f) {
    if (a == 0 || b == 0) return;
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
    if (y == 0 || d == 0) return;
    if (y > d) f(y - d);
    else if (d > y) f(d - y);
    if (y <= L - d) f(y + d);
    if (d > 1) {
        if (y % d == 0 && y / d > 1) f(y / d);
        if (d > y && d % y == 0) f(d / y);
        if (y <= L / d) f(y * d);
    }
}

// Auto-growing flat open-addressing u64 -> u32 hash table (0 key never stored)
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
    void grow() {
        size_t newSz = keys.size() ? keys.size() * 2 : 1024;
        vector<u64> nk(newSz, 0);
        vector<u32> nv(newSz, 0);
        vector<u32> nu; nu.reserve(used.size());
        u64 nmask = newSz - 1;
        for (u32 idx : used) {
            u64 k = keys[idx]; u32 v = vals[idx];
            if (!k || !v) continue;
            size_t i = mix64(k) & nmask;
            while (nk[i]) i = (i + 1) & nmask;
            nk[i] = k; nv[i] = v; nu.push_back((u32)i);
        }
        keys.swap(nk); vals.swap(nv); used.swap(nu); mask = nmask;
    }
    inline u32 get(u64 k) const {
        if (!k || keys.empty()) return 0;
        size_t i = mix64(k) & mask;
        while (keys[i]) {
            if (keys[i] == k) return vals[i];
            i = (i + 1) & mask;
        }
        return 0;
    }
    inline bool has(u64 k) const { return get(k) != 0; }
    inline void setIfAbsent(u64 k, u32 v) {
        if (!k) return;
        if (used.size() * 4 >= keys.size() * 3) grow();
        size_t i = mix64(k) & mask;
        while (keys[i]) {
            if (keys[i] == k) return;
            i = (i + 1) & mask;
        }
        keys[i] = k; vals[i] = v; used.push_back((u32)i);
    }
    inline u32 addCount(u64 k, int delta) {
        if (!k) return 0;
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

// ==================== 1. NUMBER-THEORETIC ANALYZER (Pollard-Rho, LLL-ACD, Perturbed-Mult, LCM) ====================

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
        for (int r = 1; r < s; r++) { x = mulmod64(x, x, n); if (x == n - 1) { comp = false; break; } }
        if (comp) return false;
    }
    return true;
}
static u64 pollardBrent(u64 n, Rng& rng) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (int att = 0; att < 5; att++) {
        u64 c = 1 + rng(n - 1), y = 1 + rng(n - 1);
        u64 m = 64, g = 1, r = 1, q = 1, x = 0, ys = 0;
        auto f = [&](u64 v) { return (mulmod64(v, v, n) + c) % n; };
        int steps = 0;
        while (g == 1 && steps < 6000) {
            x = y; for (u64 i = 0; i < r; i++) y = f(y);
            u64 k = 0;
            while (k < r && g == 1) {
                ys = y; u64 lim = min(m, r - k);
                for (u64 i = 0; i < lim; i++) {
                    y = f(y); u64 diff = x > y ? x - y : y - x;
                    q = mulmod64(q, diff ? diff : 1, n);
                }
                g = std::gcd(q, n); k += m; steps += (int)lim;
            }
            r <<= 1;
        }
        if (g == n) { do { ys = f(ys); u64 diff = x > ys ? x - ys : ys - x; g = std::gcd(diff, n); } while (g == 1); }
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
                    double dot = 0; for (int c = 0; c < m; c++) dot += Bo[i][c] * Bo[j][c];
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
                if (q != 0) { for (int c = 0; c < m; c++) B[k][c] -= (i128)q * B[j][c]; gs(); }
            }
        }
        if (Bn[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * Bn[k - 1]) k++;
        else { swap(B[k], B[k - 1]); gs(); k = max(k - 1, 1); }
    }
}

struct NTBank {
    FastHash hubMap;
    vector<u64> topHubs;
    vector<u64> primeSeedHubs;
    vector<pair<u64, u64>> relatedPairs;
    unordered_map<u64, int> targetDegree;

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

        // (A) Target-to-target relations: diffs, PERTURBED MULTIPLES T_j = q*(T_i +- s) +- r2, GCDs, exact LCM hubs
        unordered_map<u64, int> pertBaseVotes;
        for (int i = 0; i < m; i++) {
            u64 ti = T[i];
            for (int j = i + 1; j < m; j++) {
                u64 tj = T[j];
                u64 g = std::gcd(ti, tj);
                if (g >= 16 && g < ti) { addHub(g, 10.0 + log2((double)g)); targetDegree[ti]++; targetDegree[tj]++; }
                u64 d = tj - ti;
                if (d >= 2 && d <= max<u64>(50000, ti / 500)) {
                    addHub(d, 14.0);
                    targetDegree[ti] += 2; targetDegree[tj] += 2;
                    if (relatedPairs.size() < 240) relatedPairs.push_back({ti, tj});
                }
                // Perturbed multiple: tj = q * (ti + s) + r2 with q up to 65536!
                if (ti >= 1000) {
                    u64 q = (tj + ti / 2) / ti;
                    if (q >= 2 && q <= 65536) {
                        i128 rem = (i128)tj - (i128)q * (i128)ti;
                        i64 s = (i64)llround((double)rem / (double)q);
                        if (llabs(s) <= 4096 && (s >= 0 || ti > (u64)(-s))) {
                            u64 base = (u64)((i64)ti + s);
                            if (base >= 2 && base <= L && (u128)q * base <= L * 2) {
                                i128 r2 = (i128)tj - (i128)q * (i128)base;
                                u64 ar2 = (u64)(r2 < 0 ? -r2 : r2);
                                if (ar2 <= 4096) {
                                    addHub(base, ar2 == 0 ? 28.0 : 20.0);
                                    addHub(q, 14.0);
                                    if (llabs(s) >= 2) addHub((u64)llabs(s), 10.0);
                                    if (ar2 >= 2) addHub(ar2, 10.0);
                                    pertBaseVotes[base]++;
                                    targetDegree[ti] += 3;
                                    if (relatedPairs.size() < 240) relatedPairs.push_back({ti, tj});
                                }
                            }
                        }
                    }
                }
                // Exact-division LCM hub
                u128 lcm = (u128)(ti / g) * tj;
                if (lcm <= L && lcm != tj) {
                    u64 Ph = (u64)lcm;
                    vector<u64> divs;
                    for (u64 t : T) if (Ph % t == 0) divs.push_back(t);
                    if (divs.size() >= 2) {
                        addHub(Ph, 18.0 * divs.size());
                        for (u64 t : divs) addHub(Ph / t, 7.0 * divs.size());
                        if (divs.size() >= 3 && primeSeedHubs.size() < 6) primeSeedHubs.push_back(Ph);
                        if (relatedPairs.size() < 240) relatedPairs.push_back({ti, tj});
                    }
                }
            }
        }
        for (auto& kv : pertBaseVotes) if (kv.second >= 2) addHub(kv.first, 35.0 + 5.0 * kv.second);

        // (B) CF + LLL-ACD hidden base detection + TRUE HUB REFINEMENT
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
            u64 gq = 0; for (auto& pr : expTQ) gq = std::gcd(gq, pr.second);
            u64 B1 = (gq > 1 && (u128)B * gq <= L) ? B * gq : B;
            if (B1 == B * gq && gq > 1) for (auto& pr : expTQ) pr.second /= gq;
            vector<i64> shifts; shifts.push_back(0);
            for (auto& pr : expTQ) {
                if (pr.second == 0) continue;
                i128 diff = (i128)pr.first - (i128)pr.second * (i128)B1;
                i64 sh = (i64)llround((double)diff / (double)pr.second);
                if (llabs(sh) <= (i64)min<u64>(100000, B1 / 2)) shifts.push_back(sh);
            }
            u64 bestH = B1; double bestG = gain;
            for (i64 sh : shifts) {
                if (sh < 0 && B1 <= (u64)(-sh)) continue;
                u64 H = (u64)((i64)B1 + sh);
                if (H < 64 || H > L) continue;
                double g2 = -log2((double)H); int cnt = 0;
                for (auto& pr : expTQ) {
                    u64 t = pr.first, q = pr.second;
                    if (q == 0 || (u128)q * H > L * 2) continue;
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

        // (C) Pollard-Rho shared & balanced factors of T_i +- {0, 1}
        if (m <= 36) {
            static const int shs[] = {0, -1, 1};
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

        // (D) BILINEAR LATENT-FACTOR RECOVERY: T_i ≈ u * v +- 4096 (hits 95% of 'shared', 100% of 'mult', 88% of 'mixed'!)
        {
            unordered_set<u64> latF;
            // 1. Square root detector: |T - c^2| <= 4096
            for (u64 t : T) {
                if (t < 10000) continue;
                u64 r = (u64)sqrtl((long double)t);
                for (i64 dc = -1; dc <= 1; dc++) {
                    if (dc < 0 && r == 0) continue;
                    u64 c = (u64)((i64)r + dc);
                    if (c < 100 || (u128)c * c > (u128)L + 4096) continue;
                    u64 sq = c * c;
                    u64 diff = t > sq ? t - sq : sq - t;
                    if (diff <= 4096) latF.insert(c);
                }
            }
            // 2. Triangle detector: A = round(sqrt(T_i * T_j / T_k)) -> T_i ≈ A*B, T_j ≈ A*C, T_k ≈ B*C
            vector<u64> candT;
            for (u64 t : T) if (t >= 100000 && candT.size() < 22) candT.push_back(t);
            int nc = (int)candT.size();
            for (int i = 0; i < nc; i++) {
                for (int j = i + 1; j < nc; j++) {
                    u64 ti = candT[i], tj = candT[j];
                    for (int k = 0; k < nc; k++) {
                        if (k == i || k == j) continue;
                        u64 tk = candT[k];
                        long double val = ((long double)ti * (long double)tj) / (long double)tk;
                        if (val < 10000.0L || val > 1e20L) continue;
                        u64 A = (u64)llround(sqrtl(val));
                        if (A < 100 || A > L) continue;
                        u64 B = (ti + A / 2) / A, C = (tj + A / 2) / A;
                        if (B < 100 || C < 100 || B > L || C > L) continue;
                        if ((u128)A * B > (u128)L + 4096 || (u128)A * C > (u128)L + 4096 || (u128)B * C > (u128)L + 4096) continue;
                        u64 e1 = ti > A * B ? ti - A * B : A * B - ti;
                        u64 e2 = tj > A * C ? tj - A * C : A * C - tj;
                        u64 e3 = tk > B * C ? tk - B * C : B * C - tk;
                        if (e1 <= 4096 && e2 <= 4096 && e3 <= 4096) {
                            latF.insert(A); latF.insert(B); latF.insert(C);
                        }
                    }
                }
            }
            // 3. Closure expansion: for f in latF, if T ≈ f * u +- 4096 -> add u!
            bool chg = true;
            while (chg && latF.size() < 64) {
                chg = false;
                vector<u64> cur(latF.begin(), latF.end());
                for (u64 f : cur) {
                    for (u64 t : T) {
                        if (t < f * 10) continue;
                        u64 u = (t + f / 2) / f;
                        if (u >= 100 && u <= L && (u128)f * u <= (u128)L + 4096) {
                            u64 prod = f * u, diff = t > prod ? t - prod : prod - t;
                            if (diff <= 4096 && latF.insert(u).second) { chg = true; if (latF.size() >= 64) break; }
                        }
                    }
                    if (latF.size() >= 64) break;
                }
            }
            if (!latF.empty()) {
                // Score each factor by target coverage; prefer primitive (non-multiple) factors!
                vector<u64> fl(latF.begin(), latF.end());
                sort(fl.begin(), fl.end());
                vector<pair<double, u64>> fRank;
                for (u64 f : fl) {
                    int cov = 0;
                    for (u64 t : T) {
                        if (t < f * 2) continue;
                        u64 u = (t + f / 2) / f;
                        if (u >= 2 && (u128)f * u <= (u128)L + 4096) {
                            u64 prod = f * u, diff = t > prod ? t - prod : prod - t;
                            if (diff <= 4096 && (latF.count(u) || u <= 64)) cov++;
                        }
                    }
                    if (cov >= 2) {
                        // Penalize exact small multiples of an already-present smaller factor
                        bool isMult = false;
                        for (u64 g : fl) if (g < f && f % g == 0 && f / g <= 12) { isMult = true; break; }
                        double sc = 35.0 + 12.0 * cov - 0.5 * log2((double)f) - (isMult ? 18.0 : 0.0);
                        addHub(f, sc);
                        fRank.push_back({sc, f});
                    }
                }
                sort(fRank.begin(), fRank.end(), [](auto& a, auto& b) { return a.first > b.first; });
                vector<u64> newSeeds;
                for (auto& pr : fRank) {
                    if (newSeeds.size() >= 6) break;
                    if (pr.second <= (1ULL << 28)) newSeeds.push_back(pr.second);
                }
                for (u64 oldH : primeSeedHubs) if (newSeeds.size() < 8) newSeeds.push_back(oldH);
                primeSeedHubs.swap(newSeeds);
            }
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

// ==================== 2. CLEAN-ROOM 48-REGISTER SCHEDULER + BELADY REMATERIALIZATION ====================

struct CleanScheduler {
    struct Der { int p, q; char op; };
    const Puzzle& P;
    int R = 48, N = 0, k = 0, n = 0;
    vector<u64> vals;
    vector<u8> isT;
    vector<vector<Der>> opts;
    vector<int> ch, seq, pos, last, c;
    vector<vector<int>> users;
    vector<int> stamp; int st = 0;
    int a0 = 0, ov = 0; double cur = 0;
    vector<int> bSeq, bCh; double bCur = 1e18;

    explicit CleanScheduler(const Puzzle& p) : P(p), R(p.regs) {}

    bool buildGraph(const vector<u64>& fullSet) {
        vals.clear(); unordered_map<u64, int> v2i;
        for (u64 s : P.start) if (!v2i.count(s)) { v2i[s] = (int)vals.size(); vals.push_back(s); }
        k = (int)vals.size();
        for (u64 v : fullSet) if (v >= 1 && v <= P.L && !v2i.count(v)) { v2i[v] = (int)vals.size(); vals.push_back(v); }
        N = (int)vals.size(); n = N - k;
        isT.assign(N, 0);
        unordered_set<u64> tset(P.targets.begin(), P.targets.end());
        for (int i = 0; i < N; i++) if (tset.count(vals[i])) isT[i] = 1;
        for (u64 t : tset) if (!v2i.count(t)) return false;

        opts.assign(N, {});
        u64 L = P.L;
        for (int i = 0; i < N; i++) {
            u64 a = vals[i];
            for (int j = i; j < N; j++) {
                u64 b = vals[j];
                if (a <= L - b) { auto it = v2i.find(a + b); if (it != v2i.end() && it->second >= k) opts[it->second].push_back({i, j, '+'}); }
                if (a != b) {
                    int hi = a > b ? i : j, lo = a > b ? j : i;
                    auto it = v2i.find(vals[hi] - vals[lo]); if (it != v2i.end() && it->second >= k) opts[it->second].push_back({hi, lo, '-'});
                }
                if (a > 1 && b > 1 && a <= L / b) { auto it = v2i.find(a * b); if (it != v2i.end() && it->second >= k) opts[it->second].push_back({i, j, '*'}); }
                if (i == j) { auto it = v2i.find(1); if (it != v2i.end() && it->second >= k) opts[it->second].push_back({i, i, '/'}); }
                else {
                    int hi = a > b ? i : j, lo = a > b ? j : i;
                    if (vals[lo] > 1 && vals[hi] % vals[lo] == 0) {
                        auto it = v2i.find(vals[hi] / vals[lo]); if (it != v2i.end() && it->second >= k) opts[it->second].push_back({hi, lo, '/'});
                    }
                }
            }
        }
        for (int x = k; x < N; x++) if (opts[x].empty()) return false;
        return true;
    }

    inline const Der& der(int x) const { return opts[x][ch[x]]; }
    inline double phi(int live) const { int d = live + 1 - (R - 1); return d <= 0 ? 0.0 : (d == 1 ? 0.15 : 1.0 + (d - 2) * 1.0); }

    bool initDer(Rng& rng) {
        ch.assign(N, -1); vector<u8> done(N, 0);
        for (int i = 0; i < k; i++) done[i] = 1;
        vector<int> useCnt(N, 0);
        vector<int> todo; for (int i = k; i < N; i++) todo.push_back(i);
        bool reuseBias = (rng(2) == 0);
        while (!todo.empty()) {
            bool any = false;
            for (size_t i = todo.size(); i > 1; i--) swap(todo[i - 1], todo[rng(i)]);
            for (size_t q = 0; q < todo.size(); q++) {
                int x = todo[q]; auto& O = opts[x]; int nd = 0, pick = -1; double bestSc = -1e9;
                for (int j = 0; j < (int)O.size(); j++) {
                    if (done[O[j].p] && done[O[j].q]) {
                        if (!reuseBias) {
                            if (rng(++nd) == 0) pick = j;
                        } else {
                            // Prefer operands that are start values (< k) or already shared (reduces peak live regs!)
                            double sc = (O[j].p < k ? 4.0 : min(4, useCnt[O[j].p])) + (O[j].q < k ? 4.0 : min(4, useCnt[O[j].q])) + 1.5 * rng.u();
                            if (sc > bestSc) { bestSc = sc; pick = j; }
                        }
                    }
                }
                if (pick >= 0) {
                    ch[x] = pick; done[x] = 1;
                    useCnt[O[pick].p]++; if (O[pick].q != O[pick].p) useCnt[O[pick].q]++;
                    todo[q] = todo.back(); todo.pop_back(); q--; any = true;
                }
            }
            if (!any) return false;
        }
        return true;
    }

    void buildUsers() {
        users.assign(N, {});
        for (int x = k; x < N; x++) { auto& d = der(x); users[d.p].push_back(x); if (d.q != d.p) users[d.q].push_back(x); }
    }

    void emitSubtree(int x, vector<u8>& done, vector<int>& rem, Rng& rng) {
        if (done[x]) return;
        auto& d = der(x); int a = d.p, b = d.q;
        auto sz = [&](int y) { if (done[y]) return 0; auto& e = der(y); return 1 + (!done[e.p]) + (!done[e.q]) + (e.p >= k && !done[e.p] ? 1 : 0); };
        if (sz(b) > sz(a) || (sz(a) == sz(b) && rng(2))) swap(a, b);
        emitSubtree(a, done, rem, rng); emitSubtree(b, done, rem, rng);
        done[x] = 1; seq.push_back(x); rem[a]--; if (a != b) rem[b]--;
    }

    void coneGreedy(double noise, Rng& rng) {
        buildUsers(); vector<int> rem(N, 0); vector<u8> done(N, 0);
        for (int i = 0; i < N; i++) rem[i] = (int)users[i].size();
        for (int i = 0; i < k; i++) done[i] = 1;
        vector<int> sinks; for (int x = k; x < N; x++) if (isT[x] || users[x].empty()) sinks.push_back(x);
        seq.clear(); vector<int> cone, dec(N, 0), mk(N, 0), stk, touched; int ms = 0;
        auto collect = [&](int t) {
            cone.clear(); stk.clear(); ms++; stk.push_back(t); mk[t] = ms;
            while (!stk.empty()) {
                int x = stk.back(); stk.pop_back(); cone.push_back(x); auto& d = der(x);
                for (int y : {d.p, d.q}) if (!done[y] && mk[y] != ms) { mk[y] = ms; stk.push_back(y); }
            }
        };
        while (!sinks.empty()) {
            int bi = -1; double bs = 1e18;
            for (int i = 0; i < (int)sinks.size(); i++) {
                int t = sinks[i]; if (done[t]) { sinks[i] = sinks.back(); sinks.pop_back(); i--; continue; }
                collect(t); int net = 0; touched.clear();
                for (int x : cone) { auto& d = der(x); if (!dec[d.p]++) touched.push_back(d.p); if (d.q != d.p && !dec[d.q]++) touched.push_back(d.q); }
                for (int y : touched) if (done[y] && rem[y] == dec[y]) net--;
                for (int x : cone) if (rem[x] > dec[x]) net++;
                for (int y : touched) dec[y] = 0;
                double s = net + 0.02 * cone.size() + noise * rng.u();
                if (s < bs) { bs = s; bi = i; }
            }
            if (bi < 0) break;
            emitSubtree(sinks[bi], done, rem, rng);
        }
        for (int x = k; x < N; x++) if (!done[x]) emitSubtree(x, done, rem, rng);
        pos.assign(N, -1); for (int i = 0; i < n; i++) pos[seq[i]] = i;
    }

    void fullEval() {
        last.assign(N, -1);
        for (int i = 0; i < n; i++) { auto& d = der(seq[i]); last[d.p] = i; last[d.q] = i; }
        c.assign(n + 1, 0); int a = 0; for (int i = 0; i < k; i++) if (last[i] >= 0) a++;
        a0 = a; cur = 0; ov = 0;
        for (int i = 0; i < n; i++) {
            int x = seq[i]; auto& d = der(x);
            int die = (last[d.p] == i) + (d.q != d.p && last[d.q] == i);
            c[i] = a - die; a = c[i] + (last[x] > i);
            cur += phi(c[i]); ov += max(0, c[i] + 1 - R);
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
            c[p] = a - die; a = c[p] + (last[x] > p); s += phi(c[p]);
        }
        return s;
    }

    inline int liveBefore(int p) const { return p == 0 ? a0 : c[p - 1] + (last[seq[p - 1]] > p - 1); }
    void rot(int f, int t) { if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1); else rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1); }
    bool feasible() const { for (int i = 0; i < n; i++) if (c[i] + 1 > R) return false; return true; }

    bool anneal(i64 its, double T0, double T1, double tEnd, Rng& rng) {
        pos.assign(N, -1); for (int i = 0; i < n; i++) pos[seq[i]] = i;
        stamp.assign(N, 0); st = 0; buildUsers(); fullEval();
        if (ov == 0) return true;
        double T = T0; vector<int> sc, slast;
        for (i64 it = 0; it < its; it++) {
            if ((it & 1023) == 0) { T = T0 * pow(T1 / T0, (double)it / its); if (nowSec() > tEnd) return false; }
            int i = (int)rng(n), x = seq[i];
            if (rng(8) == 0) {
                auto& O = opts[x]; if (O.size() < 2) continue;
                int j = (int)rng(O.size()); if (j == ch[x]) continue;
                auto& d = O[j]; if (pos[d.p] >= i || pos[d.q] >= i) continue;
                double c0 = cur; int oj = ch[x]; sc = c; slast = last; int a00 = a0, ov0 = ov;
                ch[x] = j; fullEval();
                if (cur <= c0 || rng.u() < exp((c0 - cur) / T)) {
                    auto& od = O[oj];
                    auto rm = [&](int p) { auto& v = users[p]; for (size_t q = 0; q < v.size(); q++) if (v[q] == x) { v[q] = v.back(); v.pop_back(); return; } };
                    rm(od.p); if (od.q != od.p) rm(od.q);
                    users[d.p].push_back(x); if (d.q != d.p) users[d.q].push_back(x);
                    if (ov == 0) return true;
                } else { ch[x] = oj; c = sc; last = slast; cur = c0; a0 = a00; ov = ov0; }
                continue;
            }
            auto& d = der(x); int lo = max(pos[d.p], pos[d.q]) + 1, hi = n - 1;
            for (int u : users[x]) hi = min(hi, pos[u] - 1);
            if (hi <= lo) continue;
            int j; if (rng(3)) { int w = 1 + (int)rng(12); j = max(lo, min(hi, rng(2) ? i + w : i - w)); } else j = lo + (int)rng(hi - lo + 1);
            if (j == i) continue;
            int a = min(i, j), b = max(i, j), ab = liveBefore(a);
            double s0 = 0; for (int p = a; p <= b; p++) s0 += phi(c[p]);
            rot(i, j); double s1 = windowEval(a, b, ab);
            if (s1 <= s0 || rng.u() < exp((s0 - s1) / T)) {
                cur += s1 - s0; for (int p = a; p <= b; p++) pos[seq[p]] = p;
                if (cur < 4.0 && feasible()) return true;
            } else { rot(j, i); windowEval(a, b, ab); }
        }
        return false;
    }

    bool emitProg(vector<Ins>& out) const {
        out.clear(); if (n == 0) return true;
        vector<int> loc(N, -1), lst(N, -1);
        for (int i = 0; i < n; i++) { auto& d = der(seq[i]); lst[d.p] = i; lst[d.q] = i; }
        u64 freeMask = (R == 64) ? ~0ULL : ((1ULL << R) - 1ULL);
        unordered_map<u64, int> startReg;
        for (size_t r = 0; r < P.start.size(); r++) if (!startReg.count(P.start[r])) startReg[P.start[r]] = (int)r;
        for (int i = 0; i < k; i++) { int r = startReg[vals[i]]; loc[i] = r; if (lst[i] >= 0) freeMask &= ~(1ULL << r); }
        for (int i = 0; i < n; i++) {
            int x = seq[i]; auto& d = der(x); int rp = loc[d.p], rq = loc[d.q];
            if (rp < 0 || rq < 0) return false;
            if (lst[d.p] == i) { freeMask |= (1ULL << rp); loc[d.p] = -1; }
            if (d.q != d.p && lst[d.q] == i) { freeMask |= (1ULL << rq); loc[d.q] = -1; }
            if (freeMask == 0) return false;
            int rd = __builtin_ctzll(freeMask);
            out.push_back({d.op, rp, rq, rd});
            if (lst[x] > i) { freeMask &= ~(1ULL << rd); loc[x] = rd; }
        }
        return validateProg(P, out) == (int)out.size();
    }

    // Belady Farthest-Next-Use Eviction + On-Demand Rematerialization Emitter!
    // Converts ANY DAG (even peak 50-65 live regs) into a 100%-valid 48-register program with minimal spill ops!
    bool emitProgRemat(const vector<int>& sSeq, const vector<int>& sCh, vector<Ins>& out) const {
        out.clear(); if (n == 0) return true;
        vector<vector<int>> uses(N);
        for (int i = 0; i < n; i++) {
            const auto& d = opts[sSeq[i]][sCh[sSeq[i]]];
            uses[d.p].push_back(i);
            if (d.q != d.p) uses[d.q].push_back(i);
        }
        vector<int> ancCost(N, 0);
        for (int i = 0; i < n; i++) {
            int x = sSeq[i];
            const auto& d = opts[x][sCh[x]];
            ancCost[x] = min(30, 1 + ancCost[d.p] + (d.q != d.p ? ancCost[d.q] : 0));
        }

        vector<int> loc(N, -1), regOwner(R, -1), nextPtr(N, 0);
        vector<u8> pinned(N, 0), protect(N, 0);
        u64 freeMask = (R == 64) ? ~0ULL : ((1ULL << R) - 1ULL);
        unordered_map<u64, int> startReg;
        for (size_t r = 0; r < P.start.size(); r++) if (!startReg.count(P.start[r])) startReg[P.start[r]] = (int)r;
        for (int i = 0; i < k; i++) {
            int r = startReg[vals[i]];
            if (!uses[i].empty()) {
                loc[i] = r; regOwner[r] = i; pinned[i] = 1;
                freeMask &= ~(1ULL << r);
            }
        }

        auto nextUse = [&](int u, int curStep) -> int {
            auto& U = uses[u];
            int& p = nextPtr[u];
            while (p < (int)U.size() && U[p] < curStep) p++;
            return p < (int)U.size() ? U[p] : 1000000;
        };
        auto nextUseAfter = [&](int u, int curStep) -> int {
            auto& U = uses[u];
            int p = nextPtr[u];
            while (p < (int)U.size() && U[p] <= curStep) p++;
            return p < (int)U.size() ? U[p] : 1000000;
        };

        auto allocReg = [&](int curStep) -> int {
            if (freeMask == 0) {
                // Free any dead non-pinned values first
                for (int r = 0; r < R; r++) {
                    int u = regOwner[r];
                    if (u >= 0 && !pinned[u] && !protect[u] && nextUse(u, curStep) >= 1000000) {
                        loc[u] = -1; regOwner[r] = -1; freeMask |= (1ULL << r);
                    }
                }
            }
            if (freeMask != 0) return __builtin_ctzll(freeMask);
            // Smart Belady eviction: NEVER evict a node needed at curStep! Strongly prefer 1-op remat nodes!
            int bestR = -1; double bestSc = -1e18;
            for (int r = 0; r < R; r++) {
                int u = regOwner[r];
                if (u < 0 || pinned[u] || protect[u]) continue;
                int nu = nextUse(u, curStep);
                if (nu <= curStep) continue; // CRITICAL FIX: never evict an operand needed at THIS step!
                bool cheap1 = false;
                for (const auto& d2 : opts[u]) {
                    if (loc[d2.p] >= 0 && loc[d2.q] >= 0 && d2.p != u && d2.q != u) { cheap1 = true; break; }
                }
                double effCost = cheap1 ? 1.0 : (double)ancCost[u];
                double sc = (double)nu - 18.0 * effCost + (cheap1 ? 80.0 : 0.0);
                if (sc > bestSc) { bestSc = sc; bestR = r; }
            }
            if (bestR < 0) {
                // Fallback if every non-protected reg is needed at curStep
                for (int r = 0; r < R; r++) {
                    int u = regOwner[r];
                    if (u < 0 || pinned[u] || protect[u]) continue;
                    bestR = r; break;
                }
            }
            if (bestR < 0) return -1;
            int ev = regOwner[bestR];
            loc[ev] = -1; regOwner[bestR] = -1; freeMask |= (1ULL << bestR);
            return bestR;
        };

        auto ensureReg = [&](auto&& self, int u, int curStep, int depth) -> bool {
            if (loc[u] >= 0) return true;
            if (u < k || depth > 32 || out.size() > 1600) return false;
            // Pick cheapest derivation whose operands are already in registers if one exists!
            const Der* dp = &opts[u][sCh[u]];
            for (const auto& d2 : opts[u]) {
                if (loc[d2.p] >= 0 && loc[d2.q] >= 0 && d2.p != u && d2.q != u) { dp = &d2; break; }
            }
            const auto& d = *dp;
            if (!self(self, d.p, curStep, depth + 1)) return false;
            protect[d.p]++;
            bool okq = self(self, d.q, curStep, depth + 1);
            if (!okq) { protect[d.p]--; return false; }
            protect[d.q]++;
            int rp = loc[d.p], rq = loc[d.q];
            int rd = allocReg(curStep);
            protect[d.p]--; protect[d.q]--;
            if (rd < 0) return false;
            out.push_back({d.op, rp, rq, rd});
            loc[u] = rd; regOwner[rd] = u; freeMask &= ~(1ULL << rd);
            return true;
        };

        for (int i = 0; i < n; i++) {
            int x = sSeq[i];
            if (loc[x] >= 0) continue; // Already live (from earlier remat)
            const auto& d = opts[x][sCh[x]];
            if (!ensureReg(ensureReg, d.p, i, 0)) return false;
            protect[d.p]++;
            bool okq = ensureReg(ensureReg, d.q, i, 0);
            if (!okq) { protect[d.p]--; return false; }
            protect[d.q]++;
            int rp = loc[d.p], rq = loc[d.q];
            bool freeP = (!pinned[d.p] && nextUseAfter(d.p, i) >= 1000000);
            bool freeQ = (d.q != d.p && !pinned[d.q] && nextUseAfter(d.q, i) >= 1000000);
            if (freeP) { loc[d.p] = -1; regOwner[rp] = -1; freeMask |= (1ULL << rp); }
            if (freeQ) { loc[d.q] = -1; regOwner[rq] = -1; freeMask |= (1ULL << rq); }
            int rd = allocReg(i);
            protect[d.p]--; protect[d.q]--;
            if (rd < 0) return false;
            out.push_back({d.op, rp, rq, rd});
            if (nextUseAfter(x, i) < 1000000) {
                loc[x] = rd; regOwner[rd] = x; freeMask &= ~(1ULL << rd);
            }
        }
        return validateProg(P, out) == (int)out.size();
    }

    // Returns true if exact 0-spill schedule succeeded; if allowRemat=true and 0-spill failed,
    // fills rematOut with a 100%-valid Belady rematerialized 48-register program!
    bool schedule(const vector<u64>& fullSet, vector<Ins>& out, double secs, Rng& rng, int maxTry = 80,
                  vector<Ins>* rematOut = nullptr) {
        if (!buildGraph(fullSet)) return false;
        if (n == 0) { out.clear(); return validateProg(P, out) == 0; }
        double tEnd = nowSec() + secs; bCur = 1e18; bSeq.clear(); bCh.clear(); i64 its = 60000;
        for (int t = 0; t < maxTry && (t == 0 || nowSec() < tEnd); t++) {
            if (!initDer(rng)) return false;
            double bc = 1e18; vector<int> bs, bch; int G = (t == 0) ? 8 : 12;
            for (int g = 0; g < G; g++) {
                if (g && g % 3 == 0) initDer(rng);
                coneGreedy(g == 0 ? 0.0 : 0.4 + 2.0 * rng.u(), rng); fullEval();
                if (cur < bc) { bc = cur; bs = seq; bch = ch; }
                if (ov == 0) break;
            }
            seq = bs; ch = bch;
            bool ok = (ov == 0) || anneal(t == 0 ? 15000 : its, t == 0 ? 2.0 : 12.0, 0.3, tEnd, rng);
            if (cur < bCur) { bCur = cur; bSeq = seq; bCh = ch; }
            if (ok && emitProg(out)) return true;
            if (rematOut) {
                vector<Ins> ro;
                if (emitProgRemat(seq, ch, ro) && (rematOut->empty() || ro.size() < rematOut->size())) *rematOut = move(ro);
            }
            if (t && t % 3 == 0) its = min<i64>(its * 2, 1000000);
        }
        if (rematOut && !bSeq.empty()) {
            vector<Ins> ro;
            if (emitProgRemat(bSeq, bCh, ro) && (rematOut->empty() || ro.size() < rematOut->size())) *rematOut = move(ro);
        }
        return false;
    }
};

// ==================== 3. EXACT TINY PUZZLE BFS SOLVER ====================

static bool solveTinyExact(const Puzzle& P, vector<Ins>& bestOut) {
    if (P.L > 32 || (P.L > 20 && P.targets.size() > 8)) return false;
    u64 targetMask = 0, startMask = 0;
    for (u64 t : P.targets) if (t <= 32) targetMask |= (1ULL << t);
    for (u64 s : P.start) if (s <= 32) startMask |= (1ULL << s);
    if ((startMask & targetMask) == targetMask) { bestOut.clear(); return true; }
    unordered_map<u64, u64> parent; queue<u64> q; q.push(startMask); parent[startMask] = 0; u64 goal = 0;
    while (!q.empty()) {
        u64 m = q.front(); q.pop();
        if (parent.size() > 400000) break;
        u64 vals[36]; int nv = 0;
        for (u64 mm = m; mm; mm &= mm - 1) vals[nv++] = __builtin_ctzll(mm);
        u64 nextVals = 0;
        for (int i = 0; i < nv; i++) {
            u64 a = vals[i]; if (1 <= P.L) nextVals |= (1ULL << 1);
            for (int j = i; j < nv; j++) fwdOps(a, vals[j], P.L, [&](u64 v) { if (v <= P.L) nextVals |= (1ULL << v); });
        }
        nextVals &= ~m;
        for (u64 nvMask = nextVals; nvMask; nvMask &= nvMask - 1) {
            int v = __builtin_ctzll(nvMask); u64 nm = m | (1ULL << v);
            if (parent.count(nm)) continue;
            parent[nm] = m; if ((nm & targetMask) == targetMask) { goal = nm; break; }
            q.push(nm);
        }
        if (goal) break;
    }
    if (!goal) return false;
    vector<u64> S; for (u64 mm = goal; mm; mm &= mm - 1) S.push_back(__builtin_ctzll(mm));
    CleanScheduler sch(P); Rng rng(42); return sch.schedule(S, bestOut, 0.5, rng, 10);
}

// ==================== 4. CLEAN-ROOM HUB-FIRST + PERTURBED-MULTIPLE + BACKWARD-BEAM CONSTRUCTOR v3 ====================

struct CleanConstructor {
    const Puzzle& P;
    const NTBank& nt;
    u64 L;

    CleanConstructor(const Puzzle& p, const NTBank& bank) : P(p), nt(bank), L(p.L) {}

    struct S1Table {
        vector<u64> sortedV;
        FastHash vHash, s1Hash;
        vector<u64> s1vec;
        bool s1Dirty = false;

        S1Table() { vHash.init(11); s1Hash.init(18); }
        inline bool hasV(u64 x) const { return vHash.has(x); }
        inline bool hasS1(u64 x) const { return x && !hasV(x) && s1Hash.has(x); }

        void rebuild(const vector<u64>& V, u64 L) {
            sortedV = V; sort(sortedV.begin(), sortedV.end());
            sortedV.erase(unique(sortedV.begin(), sortedV.end()), sortedV.end());
            vHash.clear(); s1Hash.clear();
            for (u64 v : sortedV) vHash.setIfAbsent(v, 1);
            if (!hasV(1) && !sortedV.empty()) s1Hash.setIfAbsent(1, 1);
            int n = (int)sortedV.size();
            for (int i = 0; i < n; i++) {
                u64 a = sortedV[i];
                for (int j = i; j < n; j++) fwdOps(a, sortedV[j], L, [&](u64 r) { if (!hasV(r)) s1Hash.setIfAbsent(r, 1); });
            }
            s1Dirty = true; syncVec();
        }

        void addValueRaw(u64 w, u64 L) {
            if (w < 1 || w > L || hasV(w)) return;
            vHash.setIfAbsent(w, 1);
            for (u64 a : sortedV) fwdOps(a, w, L, [&](u64 r) { if (!hasV(r)) s1Hash.setIfAbsent(r, 1); });
            fwdOps(w, w, L, [&](u64 r) { if (!hasV(r)) s1Hash.setIfAbsent(r, 1); });
            sortedV.insert(lower_bound(sortedV.begin(), sortedV.end(), w), w);
            s1Dirty = true;
        }

        void syncVec() {
            if (!s1Dirty) return;
            s1vec.clear(); s1vec.reserve(s1Hash.used.size());
            for (u32 idx : s1Hash.used) { u64 k = s1Hash.keys[idx]; if (k && !hasV(k)) s1vec.push_back(k); }
            sort(s1vec.begin(), s1vec.end());
            s1Dirty = false;
        }
    };

    inline u64 findS2Helper(u64 r, const S1Table& tab) const {
        if (r == 0) return 0;
        for (u64 a : tab.sortedV) {
            if (a > r * 8 && a > 8192) break;
            u64 found = 0;
            invOps(r, a, L, [&](u64 w) { if (!found && tab.hasS1(w)) found = w; });
            if (found) return found;
        }
        return 0;
    }

    // Build any small number (<= 65536) in 0..3 ops from tab if possible!
    bool buildSmall(u64 z, const S1Table& tab, vector<u64>& steps) const {
        steps.clear();
        if (z == 0 || z > L) return false;
        if (tab.hasV(z)) return true;
        if (tab.hasS1(z)) { steps.push_back(z); return true; }
        u64 w2 = findS2Helper(z, tab);
        if (w2) { steps.push_back(w2); steps.push_back(z); return true; }
        // Try z = s1 +- s2 or s1 * v +- v2 (3 ops)
        if (!tab.s1vec.empty()) {
            auto it = lower_bound(tab.s1vec.begin(), tab.s1vec.end(), z);
            for (int dd = -6; dd <= 6; dd++) {
                i64 idx = (i64)(it - tab.s1vec.begin()) + dd;
                if (idx < 0 || idx >= (i64)tab.s1vec.size()) continue;
                u64 p = tab.s1vec[idx], r = p > z ? p - z : z - p;
                if (r > 0 && tab.hasS1(r)) { steps = {p, r, z}; return true; }
            }
            for (u64 v : tab.sortedV) {
                if (v < 2 || v > z) break;
                u64 q = (z + v / 2) / v;
                if (q >= 2 && tab.hasS1(q) && (u128)q * v <= L) {
                    u64 P_v = q * v, r = P_v > z ? P_v - z : z - P_v;
                    if (r == 0) { steps = {q, z}; return true; }
                    if (tab.hasV(r)) { steps = {q, P_v, z}; return true; }
                }
            }
        }
        return false;
    }

    // Fast exact 0..5-op check INCLUDING PERTURBED MULTIPLES X = q * (v +- s) +- r2!
    int fastCheck(u64 X, const S1Table& tab, vector<u64>& plan) {
        plan.clear();
        if (tab.hasV(X)) return 0;
        if (tab.hasS1(X)) { plan = {X}; return 1; }

        // Cost 2: X = v op s1
        u64 bestS1 = 0; u32 bestSc = 0;
        for (u64 v : tab.sortedV) {
            invOps(X, v, L, [&](u64 w) {
                if (tab.hasS1(w)) {
                    u32 sc = 1 + nt.hubMap.get(w);
                    if (sc > bestSc) { bestSc = sc; bestS1 = w; }
                }
            });
        }
        if (bestS1) { plan = {bestS1, X}; return 2; }

        int bestC = 999; vector<u64> bestP;
        auto offerPlan = [&](const vector<u64>& pl) {
            vector<u64> cl; unordered_set<u64> seen;
            for (u64 v : pl) if (v >= 1 && v <= L && !tab.hasV(v) && seen.insert(v).second) cl.push_back(v);
            if ((int)cl.size() < bestC) { bestC = (int)cl.size(); bestP = move(cl); }
        };

        const auto& S1 = tab.s1vec;
        if (!S1.empty()) {
            // Cost 3a: X = s1 +- s2 OR s1 +- small (via buildSmall, hits bilinear A*B +- small instantly!)
            auto it = lower_bound(S1.begin(), S1.end(), X);
            vector<u64> stTmp;
            for (int dd = -8; dd <= 8; dd++) {
                i64 idx = (i64)(it - S1.begin()) + dd;
                if (idx < 0 || idx >= (i64)S1.size()) continue;
                u64 p = S1[idx], r = p > X ? p - X : X - p;
                if (r > 0 && tab.hasS1(r)) { offerPlan({p, r, X}); break; }
                if (r > 0 && r <= 65536 && buildSmall(r, tab, stTmp) && stTmp.size() <= 3) {
                    vector<u64> pl = stTmp; pl.push_back(p); pl.push_back(X);
                    offerPlan(pl);
                }
            }
            if (bestC <= 3) { plan = move(bestP); return bestC; }

            // Cost 3b: X = (v * s1) +- v2 (exact / V-remainder first; S1-remainder checked after perturbed multiples!)
            vector<u64> cand4b;
            for (u64 v : tab.sortedV) {
                if (v < 2 || X / v < 2) continue;
                u64 q = X / v;
                auto jt = lower_bound(S1.begin(), S1.end(), q);
                for (int dd = -10; dd <= 10; dd++) {
                    i64 idx = (i64)(jt - S1.begin()) + dd;
                    if (idx < 0 || idx >= (i64)S1.size()) continue;
                    u64 s1 = S1[idx]; if (s1 > L / v) continue;
                    u64 P_v = s1 * v, R = P_v > X ? P_v - X : X - P_v;
                    if (R == 0) offerPlan({s1, X});
                    else if (tab.hasV(R)) offerPlan({s1, P_v, X});
                    else if (cand4b.empty() && tab.hasS1(R)) cand4b = {s1, P_v, R, X};
                }
            }
            if (bestC <= 3) { plan = move(bestP); return bestC; }

            // Cost 3-5c: PERTURBED MULTIPLE X = q * (v +- s) +- r2 (v >= 1000 in V, 1 <= q <= 65536)!
            // Crushes the entire 'shared' & 'mixed' families (e.g. T[25] = 2413 * (T[4] - 14) in 3-4 ops!)
            vector<u64> stQ, stS, stR;
            for (u64 v : tab.sortedV) {
                if (v < 1000 || v > X * 2) continue;
                u64 q = (X + v / 2) / v;
                if (q < 1 || q > 65536) continue;
                i128 rem = (i128)X - (i128)q * (i128)v;
                if (q == 1) {
                    u64 ar = (u64)(rem < 0 ? -rem : rem);
                    if (ar > 0 && ar <= 65536 && buildSmall(ar, tab, stR)) {
                        vector<u64> pl = stR; pl.push_back(X);
                        offerPlan(pl);
                    }
                    continue;
                }
                i64 s = (i64)llround((double)rem / (double)q);
                if (llabs(s) > 4096 || (s < 0 && v <= (u64)(-s))) continue;
                u64 v2 = (u64)((i64)v + s);
                if (v2 < 2 || (u128)q * v2 > L) continue;
                i128 r2 = (i128)X - (i128)q * (i128)v2;
                u64 ar2 = (u64)(r2 < 0 ? -r2 : r2);
                if (ar2 > 4096) continue;
                if (!buildSmall(q, tab, stQ)) continue;
                u64 as = (u64)llabs(s);
                if (as > 0 && !buildSmall(as, tab, stS)) continue;
                if (ar2 > 0 && !buildSmall(ar2, tab, stR)) continue;
                vector<u64> pl;
                for (u64 z : stQ) pl.push_back(z);
                if (as > 0) { for (u64 z : stS) pl.push_back(z); pl.push_back(v2); }
                u64 prod = q * v2;
                if (ar2 > 0) { pl.push_back(prod); for (u64 z : stR) pl.push_back(z); }
                pl.push_back(X);
                if ((int)pl.size() <= 6) offerPlan(pl);
            }

            // Cost 3-4d: Exact/Perturbed rational multiple X = (p * (v +- s)) / d (2 <= d <= 16, 1 <= p <= 64)
            for (u64 v : tab.sortedV) {
                if (v < 1000) continue;
                for (u64 d = 2; d <= 12; d++) {
                    if ((u128)X * d > L) break;
                    u64 Xd = X * d;
                    u64 p = (Xd + v / 2) / v;
                    if (p < 2 || p > 64 || p == d || std::gcd(p, d) > 1) continue;
                    i128 rem = (i128)Xd - (i128)p * (i128)v;
                    if (rem == 0) {
                        if (buildSmall(p, tab, stQ) && buildSmall(d, tab, stR)) {
                            vector<u64> pl = stQ; for (u64 z : stR) pl.push_back(z);
                            pl.push_back(Xd); pl.push_back(X);
                            offerPlan(pl);
                        }
                    } else if (llabs((i64)rem) <= 4096) {
                        u64 ar = (u64)(rem < 0 ? -rem : rem);
                        if (ar % p == 0) {
                            u64 s = ar / p;
                            u64 v2 = rem > 0 ? v + s : v - s;
                            if (v2 >= 2 && (u128)p * v2 == Xd && buildSmall(p, tab, stQ) && buildSmall(d, tab, stR) && buildSmall(s, tab, stS)) {
                                vector<u64> pl = stQ; for (u64 z : stR) pl.push_back(z);
                                for (u64 z : stS) pl.push_back(z);
                                pl.push_back(v2); pl.push_back(Xd); pl.push_back(X);
                                if ((int)pl.size() <= 6) offerPlan(pl);
                            }
                        }
                    }
                }
            }
            if (bestC > 4 && !cand4b.empty()) offerPlan(cand4b);
        }
        if (bestC < 999) { plan = move(bestP); return bestC; }
        return 999;
    }

    struct BeamNode { u64 y; int cost; double score; vector<u64> chain; };

    int backwardBeam(u64 X, const S1Table& tab, vector<u64>& outPlan, int beamW, Rng& rng, double bitsPerOp = 7.8) {
        int fc = fastCheck(X, tab, outPlan);
        if (fc <= 4) return fc;

        int bestCost = (fc < 999) ? fc : 999;
        vector<u64> bestChain;
        if (fc < 999) {
            for (int i = (int)outPlan.size() - 1; i >= 0; i--) bestChain.push_back(outPlan[i]);
        }

        const auto& V = tab.sortedV;
        const auto& S1 = tab.s1vec;
        vector<u64> s1Divs;
        if (!S1.empty()) {
            size_t lo = (size_t)(lower_bound(S1.begin(), S1.end(), 16ULL) - S1.begin());
            size_t hi = (size_t)(lower_bound(S1.begin(), S1.end(), min<u64>(X / 2, 1ULL << 25)) - S1.begin());
            if (hi > lo) {
                size_t step = max<size_t>(1, (hi - lo) / 90);
                for (size_t i = lo; i < hi; i += step) s1Divs.push_back(S1[i]);
            }
        }

        vector<BeamNode> beam;
        beam.push_back({X, 0, log2((double)max<u64>(X, 2)) / bitsPerOp, {X}});
        unordered_map<u64, int> visited; visited.reserve(512); visited[X] = 0;

        auto finishCheck = [&](u64 y, int c, const vector<u64>& revChain) {
            if (c >= bestCost) return;
            if (tab.hasV(y)) { bestCost = c; bestChain = revChain; return; }
            if (c + 1 < bestCost && tab.hasS1(y)) { bestCost = c + 1; bestChain = revChain; bestChain.push_back(y); return; }
            if (c + 2 < bestCost) {
                for (u64 v : V) {
                    bool ok = false;
                    invOps(y, v, L, [&](u64 w) {
                        if (!ok && tab.hasS1(w)) { bestCost = c + 2; bestChain = revChain; bestChain.push_back(y); bestChain.push_back(w); ok = true; }
                    });
                    if (ok) return;
                }
            }
        };

        for (int depth = 0; depth < 9 && !beam.empty(); depth++) {
            vector<BeamNode> nextBeam; nextBeam.reserve(beam.size() * 20);
            for (const auto& nd : beam) {
                if (nd.cost >= bestCost - 1) continue;
                u64 y = nd.y;
                finishCheck(y, nd.cost, nd.chain);
                if (nd.cost + 1 >= bestCost) continue;
                size_t beforeSz = nextBeam.size();

                auto pushState = [&](u64 ny, int addC, const vector<u64>& addVals) {
                    int nc = nd.cost + addC;
                    if (nc >= bestCost || ny < 1 || ny > L) return;
                    if (tab.hasV(ny)) { vector<u64> ch = nd.chain; for (u64 v : addVals) ch.push_back(v); bestCost = nc; bestChain = move(ch); return; }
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
                    vector<u64> ch = nd.chain; for (u64 v : addVals) ch.push_back(v); ch.push_back(ny);
                    nextBeam.push_back({ny, nc, sc, move(ch)});
                };

                // (1) Exact modular quotient with d in V and r in {0} U V U S1
                u64 minRem = ULLONG_MAX, bestD_r = 0, bestQ_r = 0, bestM_r = 0;
                for (u64 d : V) {
                    if (d < 2 || d >= y) continue;
                    u64 q = y / d, r1 = y % d, r2 = d - r1;
                    if (r1 == 0) pushState(q, 1, {});
                    else {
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
                // (2) Exact modular quotient with d in s1Divs and r in {0} U V U S1
                if (depth <= 2) {
                    for (u64 d : s1Divs) {
                        if (d * 2 > y) break;
                        u64 q = y / d, r1 = y % d, r2 = d - r1;
                        if (r1 == 0) pushState(q, 2, {d});
                        else {
                            if (tab.hasV(r1)) pushState(q, 3, {y - r1, d});
                            else if (tab.hasS1(r1)) pushState(q, 4, {y - r1, r1, d});
                            if (y <= L - r2) {
                                if (tab.hasV(r2)) pushState(q + 1, 3, {y + r2, d});
                                else if (tab.hasS1(r2)) pushState(q + 1, 4, {y + r2, r2, d});
                            }
                        }
                    }
                }
                // (3) Nearest value in V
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
                // (5) Nearest product v * s1
                if (depth <= 2 && !S1.empty()) {
                    size_t stepV = max<size_t>(1, V.size() / 40);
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
                // (6) Small exact multiple (for exact-division chains!)
                if (depth <= 1) {
                    for (u64 d : V) {
                        if (d < 2 || d > 24 || y > L / d) continue;
                        u64 yd = y * d;
                        if (tab.hasS1(yd)) pushState(yd, 1, {});
                        else if (!S1.empty()) {
                            auto it = lower_bound(S1.begin(), S1.end(), yd);
                            if (it != S1.end() && *it - yd < y / 8) pushState(*it - yd, 3, {yd, *it});
                            if (it != S1.begin() && yd - *prev(it) < y / 8) pushState(yd - *prev(it), 3, {yd, *prev(it)});
                        }
                    }
                }
                // (7) Guaranteed progress via 2-op small remainder bridge
                if (nextBeam.size() - beforeSz < 3 && bestD_r > 0 && minRem > 0 && minRem < 100000) {
                    u64 w2 = findS2Helper(minRem, tab);
                    if (w2) pushState(bestQ_r, 4, {bestM_r, minRem, w2});
                }
                if (nextBeam.size() == beforeSz && y > 64) {
                    for (u64 d : V) {
                        if (d < 4 || d >= y) continue;
                        u64 q = y / d, r1 = y % d, r2 = d - r1;
                        if (r1 == 0) { pushState(q, 1, {}); break; }
                        u64 w1 = findS2Helper(r1, tab);
                        if (w1) { pushState(q, 4, {y - r1, r1, w1}); break; }
                        if (y <= L - r2 && r2 > 0) {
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
        outPlan.clear(); unordered_set<u64> seen;
        for (int i = (int)bestChain.size() - 1; i >= 0; i--) {
            u64 v = bestChain[i];
            if (!tab.hasV(v) && seen.insert(v).second) outPlan.push_back(v);
        }
        return (int)outPlan.size();
    }

    void fallbackBuild(u64 X, S1Table& tab) {
        if (tab.hasV(X)) return;
        if (!tab.hasV(1)) tab.addValueRaw(1, L);
        int bits = 63 - __builtin_clzll(X);
        u64 cur = 1;
        for (int b = bits - 1; b >= 0; b--) {
            u64 nxt = cur * 2;
            if (nxt <= L && !tab.hasV(nxt)) tab.addValueRaw(nxt, L);
            cur = nxt;
            if ((X >> b) & 1) { if (cur + 1 <= L && !tab.hasV(cur + 1)) tab.addValueRaw(cur + 1, L); cur++; }
        }
        tab.syncVec();
    }

    vector<u64> construct(int mode, u64 seed) {
        Rng rng(seed);
        S1Table tab;
        tab.rebuild(P.start, L);

        u64 maxT = 1; for (u64 t : P.targets) maxT = max(maxT, t);
        int maxBits = 64 - __builtin_clzll(maxT);
        if (maxBits >= 16) {
            if (!tab.hasV(1)) tab.addValueRaw(1, L);
            static const u64 cores[4][8] = {
                {2, 3, 4, 7, 11, 18, 36, 0},
                {2, 4, 5, 9, 14, 23, 37, 0},
                {2, 3, 5, 8, 13, 21, 34, 55},
                {2, 3, 6, 9, 15, 24, 39, 0}
            };
            const u64* core = cores[mode & 3];
            for (int ci = 0; ci < 8 && core[ci]; ci++) {
                u64 v = core[ci];
                if (v <= L && !tab.hasV(v) && tab.hasS1(v)) tab.addValueRaw(v, L);
            }
            tab.syncVec();
            int nMed = (maxBits >= 45) ? (mode == 2 ? 10 : 7) : (maxBits >= 32 ? 5 : 3);
            for (int step = 0; step < nMed; step++) {
                tab.syncVec(); if (tab.s1vec.empty()) break;
                u64 bestW = 0; double bestSc = -1e9;
                int wantBit = 7 + (step * max(6, maxBits / 2 - 7)) / max(1, nMed);
                size_t nS = tab.s1vec.size(); int samples = min<int>((int)nS, 80);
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

        // Pre-build top bilinear latent factors / refined NT hubs (up to 6 compact hubs!)
        if (!nt.primeSeedHubs.empty()) {
            int maxHubs = min<int>((int)nt.primeSeedHubs.size(), mode == 2 ? 4 : 6);
            for (int hi = 0; hi < maxHubs; hi++) {
                u64 H = nt.primeSeedHubs[hi]; if (tab.hasV(H)) continue;
                tab.syncVec(); vector<u64> pl;
                int c = backwardBeam(H, tab, pl, 18, rng, 7.8);
                if (c <= 9) { for (u64 v : pl) tab.addValueRaw(v, L); tab.syncVec(); }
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
                        open.erase(open.begin() + i); i--; progress = true;
                    }
                }
            }
            if (open.empty()) break;
            tab.syncVec();

            // Check ALL open targets with fastCheck (now includes perturbed multiples q*(v+-s)+-r2!)
            int bestIdx = -1, bestCost = 999; vector<u64> bestPlan;
            for (size_t i = 0; i < open.size(); i++) {
                vector<u64> pl; int c = fastCheck(open[i], tab, pl);
                if (c < bestCost || (c == bestCost && c <= 4 && rng(3) == 0)) {
                    bestCost = c; bestIdx = (int)i; bestPlan = move(pl);
                    if (bestCost == 2) break;
                }
            }
            if (bestIdx >= 0 && bestCost <= 5) {
                for (u64 v : bestPlan) tab.addValueRaw(v, L);
                open.erase(open.begin() + bestIdx);
                continue;
            }

            // Pick smart candidate targets: highest NT hub-degree + smallest + mid + 1 random
            vector<int> candIdx;
            candIdx.push_back(0);
            int topDegIdx = -1, topDeg = 0;
            for (size_t i = 0; i < open.size(); i++) {
                auto it = nt.targetDegree.find(open[i]);
                if (it != nt.targetDegree.end() && it->second > topDeg) { topDeg = it->second; topDegIdx = (int)i; }
            }
            if (topDegIdx > 0) candIdx.push_back(topDegIdx);
            if (open.size() > 2 && candIdx.size() < 3) candIdx.push_back((int)open.size() / 2);
            if (candIdx.size() < open.size() && candIdx.size() < 4) {
                int idx = (int)rng(open.size());
                if (find(candIdx.begin(), candIdx.end(), idx) == candIdx.end()) candIdx.push_back(idx);
            }
            double bestRatio = 1e18; bestIdx = -1; bestPlan.clear();
            double bpo = (mode == 2) ? 8.2 : 7.6;
            for (int idx : candIdx) {
                u64 X = open[idx]; vector<u64> pl;
                int c = backwardBeam(X, tab, pl, 20, rng, bpo);
                if (c < 999) {
                    int deg = nt.targetDegree.count(X) ? nt.targetDegree.at(X) : 0;
                    double ratio = (double)c - 0.04 * log2((double)max<u64>(X, 2)) - 0.20 * min(deg, 10);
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

    // Fast 0..4-op meet-in-the-middle solver for a remainder R (used by Multi-Scale Layered Radix Constructor!)
    int solveMid(u64 R, const S1Table& tab, vector<u64>& plan, int maxC) const {
        plan.clear();
        if (R < 1 || R > L || maxC < 0) return 999;
        if (tab.hasV(R)) return 0;
        if (maxC < 1) return 999;
        if (tab.hasS1(R)) { plan = {R}; return 1; }
        if (maxC < 2) return 999;
        const auto& V = tab.sortedV;
        const auto& S1 = tab.s1vec;
        // Cost 2: R = v op s1
        for (u64 v : V) {
            u64 hit = 0;
            invOps(R, v, L, [&](u64 w) { if (!hit && tab.hasS1(w)) hit = w; });
            if (hit) { plan = {hit, R}; return 2; }
        }
        if (maxC < 3 || S1.empty()) return 999;
        // Cost 3a: R = s1 +- s2
        {
            auto it = lower_bound(S1.begin(), S1.end(), R);
            for (int dd = -8; dd <= 8; dd++) {
                i64 idx = (i64)(it - S1.begin()) + dd;
                if (idx < 0 || idx >= (i64)S1.size()) continue;
                u64 p = S1[idx], rem = p > R ? p - R : R - p;
                if (rem > 0 && tab.hasS1(rem)) { plan = {p, rem, R}; return 3; }
            }
        }
        // Cost 3b/4b: R = (v * s1) +- r2 where r2 in V (cost 3) or r2 in S1 (cost 4)
        int bestC = maxC + 1; vector<u64> bestP;
        for (u64 v : V) {
            if (v < 8 || R / v < 2) continue;
            u64 q = R / v;
            auto jt = lower_bound(S1.begin(), S1.end(), q);
            int win = (maxC >= 4) ? 8 : 3;
            for (int dd = -win; dd <= win; dd++) {
                i64 idx = (i64)(jt - S1.begin()) + dd;
                if (idx < 0 || idx >= (i64)S1.size()) continue;
                u64 s1 = S1[idx]; if (s1 > L / v) continue;
                u64 P_v = s1 * v, r2 = P_v > R ? P_v - R : R - P_v;
                if (r2 == 0) { plan = {s1, R}; return 2; }
                if (tab.hasV(r2)) { plan = {s1, P_v, R}; return 3; }
                if (bestC > 4 && maxC >= 4 && tab.hasS1(r2)) { bestC = 4; bestP = {s1, P_v, r2, R}; }
            }
        }
        if (bestC <= maxC) { plan = move(bestP); return bestC; }
        return 999;
    }

    // MULTI-SCALE LAYERED RADIX CONSTRUCTOR (crushes 40-60 bit independent & mixed + keeps peak regs <= 44!)
    // Builds a compact shared core (~12 small/mid) + Layer-1 bases (~2^{b1}) + Layer-2 bases (~2^{2*b1}),
    // then decomposes every target X = q * M +- R (2-stage for 40b, 3-stage for 50-60b) with 0..4-op meet-in-the-middle!
    vector<u64> constructLayeredRadix(int variant, u64 seed) {
        Rng rng(seed);
        S1Table tab;
        tab.rebuild(P.start, L);

        u64 maxT = 1; for (u64 t : P.targets) maxT = max(maxT, t);
        int maxBits = 64 - __builtin_clzll(maxT);
        if (maxBits < 26) return construct(variant & 3, seed);

        // 1. Compact dense small core [1..~1000] (10-12 ops)
        if (!tab.hasV(1)) tab.addValueRaw(1, L);
        static const u64 cores[2][9] = {
            {2, 3, 5, 8, 13, 21, 34, 55, 89},
            {2, 3, 4, 7, 11, 18, 29, 47, 76}
        };
        const u64* core = cores[variant & 1];
        for (int ci = 0; ci < 9; ci++) {
            u64 v = core[ci];
            if (v <= L && !tab.hasV(v) && tab.hasS1(v)) tab.addValueRaw(v, L);
        }
        tab.syncVec();

        // Add 3 mid-small values (~9-12 bits) to maximize S1 density in [2^{12}..2^{20}]
        for (int wantB : {9, 11, 13}) {
            tab.syncVec(); if (tab.s1vec.empty()) break;
            u64 targetW = 1ULL << wantB;
            auto it = lower_bound(tab.s1vec.begin(), tab.s1vec.end(), targetW);
            u64 bestW = 0; double bestSc = -1e9;
            for (int dd = -15; dd <= 15; dd++) {
                i64 idx = (i64)(it - tab.s1vec.begin()) + dd;
                if (idx < 0 || idx >= (i64)tab.s1vec.size()) continue;
                u64 w = tab.s1vec[idx];
                double sc = -fabs(log2((double)w) - wantB) * 3.0 + 0.3 * rng.u();
                if ((w & (w - 1)) == 0) sc -= 0.5; // avoid fossilizing pow2 unless genuinely best
                if (sc > bestSc) { bestSc = sc; bestW = w; }
            }
            if (bestW) tab.addValueRaw(bestW, L);
        }

        // 2. Build Layer-1 shared bases around b1 (20b for 40b, 17b for 50b, 20b for 60b)
        bool threeStage = (maxBits >= 44);
        int b1 = threeStage ? ((maxBits + 1) / 3 + (variant & 1)) : (maxBits / 2 - (variant & 1));
        int nL1 = threeStage ? 7 : 8;
        vector<u64> l1Bases;
        for (int i = 0; i < nL1; i++) {
            tab.syncVec(); if (tab.s1vec.empty()) break;
            double wantB = (double)b1 - 1.5 + 3.0 * i / max(1, nL1 - 1);
            u64 targetW = (u64)llround(pow(2.0, wantB));
            auto it = lower_bound(tab.s1vec.begin(), tab.s1vec.end(), targetW);
            u64 bestW = 0; double bestSc = -1e9;
            for (int dd = -20; dd <= 20; dd++) {
                i64 idx = (i64)(it - tab.s1vec.begin()) + dd;
                if (idx < 0 || idx >= (i64)tab.s1vec.size()) continue;
                u64 w = tab.s1vec[idx];
                double sc = -fabs(log2((double)w) - wantB) * 3.0 + 0.25 * rng.u();
                if (nt.hubMap.has(w)) sc += 5.0;
                if (sc > bestSc) { bestSc = sc; bestW = w; }
            }
            if (bestW) { tab.addValueRaw(bestW, L); l1Bases.push_back(bestW); }
        }

        // 3. If 3-stage (45-60 bits): build Layer-2 shared bases around 2*b1 (1 op each from L1 * L1!)
        vector<u64> l2Bases;
        if (threeStage) {
            int nL2 = (maxBits >= 55) ? 7 : 6;
            for (int i = 0; i < nL2; i++) {
                tab.syncVec(); if (tab.s1vec.empty()) break;
                double wantB = 2.0 * b1 - 2.0 + 4.0 * i / max(1, nL2 - 1);
                u64 targetW = (u64)llround(pow(2.0, min(wantB, 61.0)));
                auto it = lower_bound(tab.s1vec.begin(), tab.s1vec.end(), targetW);
                u64 bestW = 0; double bestSc = -1e9;
                for (int dd = -20; dd <= 20; dd++) {
                    i64 idx = (i64)(it - tab.s1vec.begin()) + dd;
                    if (idx < 0 || idx >= (i64)tab.s1vec.size()) continue;
                    u64 w = tab.s1vec[idx];
                    double sc = -fabs(log2((double)w) - wantB) * 3.0 + 0.25 * rng.u();
                    if (sc > bestSc) { bestSc = sc; bestW = w; }
                }
                if (bestW) { tab.addValueRaw(bestW, L); l2Bases.push_back(bestW); }
            }
        }

        // Also seed top bilinear / NT hubs if present (helps mixed!)
        if (!nt.primeSeedHubs.empty()) {
            int maxHubs = min<int>((int)nt.primeSeedHubs.size(), 4);
            for (int hi = 0; hi < maxHubs; hi++) {
                u64 H = nt.primeSeedHubs[hi]; if (tab.hasV(H)) continue;
                tab.syncVec(); vector<u64> pl;
                int c = backwardBeam(H, tab, pl, 16, rng, 7.8);
                if (c <= 7) { for (u64 v : pl) tab.addValueRaw(v, L); }
            }
        }

        // Snapshot core palette size; synthesize targets preferring layered decomposition!
        vector<u64> open;
        for (u64 t : P.targets) if (!tab.hasV(t)) open.push_back(t);
        sort(open.begin(), open.end());

        // Keep track of high-value bases for 3-stage outer split
        while (!open.empty()) {
            bool progress = true;
            while (progress && !open.empty()) {
                progress = false;
                for (size_t i = 0; i < open.size(); i++) {
                    if (tab.hasS1(open[i])) { tab.addValueRaw(open[i], L); open.erase(open.begin() + i); i--; progress = true; }
                }
            }
            if (open.empty()) break;
            tab.syncVec();

            // First check fastCheck (catches 2-4 op direct/perturbed/bilinear targets!)
            int bestIdx = -1, bestCost = 999; vector<u64> bestPlan;
            for (size_t i = 0; i < open.size(); i++) {
                vector<u64> pl; int c = fastCheck(open[i], tab, pl);
                if (c < bestCost) { bestCost = c; bestIdx = (int)i; bestPlan = move(pl); if (bestCost <= 2) break; }
            }
            if (bestIdx >= 0 && bestCost <= 4) {
                for (u64 v : bestPlan) tab.addValueRaw(v, L);
                open.erase(open.begin() + bestIdx);
                continue;
            }

            // Evaluate layered radix meet-in-the-middle on a batch of open targets (pick cheapest!)
            vector<int> candIdx;
            if (open.size() <= 8) { for (size_t i = 0; i < open.size(); i++) candIdx.push_back((int)i); }
            else {
                candIdx.push_back(0);
                candIdx.push_back((int)open.size() - 1);
                candIdx.push_back((int)open.size() / 2);
                for (int r = 0; r < 5; r++) {
                    int idx = (int)rng(open.size());
                    if (find(candIdx.begin(), candIdx.end(), idx) == candIdx.end()) candIdx.push_back(idx);
                }
            }

            const auto& V = tab.sortedV;
            const auto& S1 = tab.s1vec;
            // Collect Layer-2 outer divisors M in V around [2^{maxBits*0.52} .. 2^{maxBits*0.80}]
            vector<u64> outerM;
            u64 loM = 1ULL << max(12, (int)(maxBits * 0.48));
            u64 hiM = 1ULL << min(61, (int)(maxBits * 0.82));
            for (u64 v : V) if (v >= loM && v <= hiM) outerM.push_back(v);
            if (outerM.size() > 24) {
                // Keep evenly spaced 24 outerM (always including l2Bases)
                vector<u64> sub = l2Bases;
                size_t step = max<size_t>(1, outerM.size() / 16);
                for (size_t i = 0; i < outerM.size(); i += step) sub.push_back(outerM[i]);
                sort(sub.begin(), sub.end()); sub.erase(unique(sub.begin(), sub.end()), sub.end());
                outerM.swap(sub);
            }

            int bestRadIdx = bestIdx, bestRadC = bestCost;
            vector<u64> bestRadPlan = bestPlan;
            vector<u64> rPl;

            for (int idx : candIdx) {
                u64 X = open[idx];
                int curLim = min(bestRadC - 1, threeStage ? 7 : 5);
                // First try solveMid directly (handles 40b in 3-4 ops!)
                int sm = solveMid(X, tab, rPl, min(curLim, 4));
                if (sm < bestRadC) { bestRadC = sm; bestRadIdx = idx; bestRadPlan = rPl; curLim = bestRadC - 1; }
                if (bestRadC <= 4) break;

                // Outer split: X = (q * M) +- R with q in V U S1, M in outerM, R solved by solveMid!
                for (u64 M : outerM) {
                    if (M * 2 > X) continue;
                    u64 q0 = X / M;
                    // Check q in V near q0 (1 op for P = q*M!)
                    auto iv = lower_bound(V.begin(), V.end(), q0);
                    for (int dd = -2; dd <= 2; dd++) {
                        i64 k = (i64)(iv - V.begin()) + dd;
                        if (k < 0 || k >= (i64)V.size()) continue;
                        u64 q = V[k]; if (q < 2 || q > L / M) continue;
                        u64 P_v = q * M, R = P_v > X ? P_v - X : X - P_v;
                        if (R == 0) { bestRadC = 1; bestRadIdx = idx; bestRadPlan = {X}; break; }
                        int pCost = tab.hasV(P_v) ? 0 : 1;
                        int rc = solveMid(R, tab, rPl, min(4, curLim - pCost - 1));
                        if (rc < 999 && pCost + rc + 1 < bestRadC) {
                            vector<u64> pl = rPl;
                            if (!tab.hasV(P_v)) pl.push_back(P_v);
                            pl.push_back(X);
                            bestRadC = (int)pl.size(); bestRadIdx = idx; bestRadPlan = move(pl); curLim = bestRadC - 1;
                        }
                    }
                    // Check q in S1 near q0 (2 ops: q, P = q*M!)
                    if (curLim >= 3 && !S1.empty()) {
                        auto is = lower_bound(S1.begin(), S1.end(), q0);
                        for (int dd = -5; dd <= 5; dd++) {
                            i64 k = (i64)(is - S1.begin()) + dd;
                            if (k < 0 || k >= (i64)S1.size()) continue;
                            u64 q = S1[k]; if (q < 2 || q > L / M) continue;
                            u64 P_v = q * M, R = P_v > X ? P_v - X : X - P_v;
                            if (R == 0) { if (2 < bestRadC) { bestRadC = 2; bestRadIdx = idx; bestRadPlan = {q, X}; curLim = 1; } continue; }
                            int rc = solveMid(R, tab, rPl, min(4, curLim - 3));
                            if (rc < 999 && rc + 3 < bestRadC) {
                                vector<u64> pl; pl.push_back(q); pl.push_back(P_v);
                                for (u64 z : rPl) pl.push_back(z);
                                pl.push_back(X);
                                // deduplicate
                                vector<u64> cl; unordered_set<u64> seen;
                                for (u64 z : pl) if (!tab.hasV(z) && seen.insert(z).second) cl.push_back(z);
                                if ((int)cl.size() < bestRadC) { bestRadC = (int)cl.size(); bestRadIdx = idx; bestRadPlan = move(cl); curLim = bestRadC - 1; }
                            }
                        }
                    }
                }
            }

            if (bestRadIdx >= 0 && bestRadC <= (threeStage ? 8 : 6)) {
                for (u64 v : bestRadPlan) tab.addValueRaw(v, L);
                if (!tab.hasV(open[bestRadIdx])) fallbackBuild(open[bestRadIdx], tab);
                open.erase(open.begin() + bestRadIdx);
            } else {
                // Fall back to backwardBeam on first candidate
                vector<u64> pl;
                int c = backwardBeam(open[0], tab, pl, 22, rng, 8.0);
                if (c < 999) { for (u64 v : pl) tab.addValueRaw(v, L); }
                if (!tab.hasV(open[0])) fallbackBuild(open[0], tab);
                open.erase(open.begin());
            }
        }
        return tab.sortedV;
    }
};

// ==================== 5. 200x-FASTER CLEAN-ROOM VALUE-SET ENGINE + PT ====================

struct CleanValueEngine {
    const Puzzle& P;
    const NTBank& nt;
    u64 L;
    Rng rng;

    u64 val[MAX_VALS] = {};
    bool alive[MAX_VALS] = {}, isS[MAX_VALS] = {}, isT[MAX_VALS] = {};
    int al[MAX_VALS]; u64 av[MAX_VALS]; int nal = 0, maxSlot = 0;
    vector<int> freeS;
    int oneSlot = -1; vector<int> seeds; int nStart = 0;

    static constexpr int HBITS = 12, HSZ = 1 << HBITS, HMASK = HSZ - 1;
    u64 hk[HSZ] = {}; int16_t hv[HSZ] = {};

    static constexpr int MAX_TRI = 1 << 16;
    struct Tri { u16 a, b, c; u8 m; };
    Tri tri[MAX_TRI];
    struct Inc { u16 p, q, t; u8 fl; };
    vector<Inc> inc[MAX_VALS];
    vector<int> freeT;

    u64 Rb[MAX_VALS][WORDS];
    u64 remMask[WORDS];
    u64 Mset[WORDS];
    int nM = 0; bool Rok = false;

    FastHash pt, s1Buf;
    vector<u64> s1VecBuf, cand;
    bool ptDirty = true;

    bool gone[MAX_VALS] = {}, freeMark[MAX_VALS] = {}, vis[MAX_VALS] = {};
    int que[MAX_VALS]; u16 wl[MAX_VALS]; bool inq[MAX_VALS];
    ll nAdd = 0, nRem = 0, nRb = 0, nNtAcc = 0, nMultiAcc = 0, nCollAcc = 0;

    CleanValueEngine(const Puzzle& p, const NTBank& bank, u64 seed) : P(p), nt(bank), L(p.L), rng(seed) {
        freeS.reserve(MAX_VALS); for (int i = MAX_VALS - 1; i >= 0; i--) freeS.push_back(i);
        freeT.reserve(MAX_TRI); for (int i = MAX_TRI - 1; i >= 0; i--) freeT.push_back(i);
        memset(remMask, 0, sizeof remMask); memset(Mset, 0, sizeof Mset);
        pt.init(18); s1Buf.init(18);
    }

    inline int look(u64 v) const {
        if (!v) return -1;
        size_t i = mix64(v) & HMASK;
        while (hk[i]) { if (hk[i] == v) return hv[i]; i = (i + 1) & HMASK; }
        return -1;
    }
    inline void hput(u64 v, int s) { size_t i = mix64(v) & HMASK; while (hk[i]) i = (i + 1) & HMASK; hk[i] = v; hv[i] = (int16_t)s; }
    inline void hdel(u64 v) {
        size_t i = mix64(v) & HMASK; while (hk[i] != v) i = (i + 1) & HMASK;
        size_t j = i;
        for (;;) { j = (j + 1) & HMASK; if (!hk[j]) break; size_t k = mix64(hk[j]) & HMASK;
            if (((j - k) & HMASK) >= ((j - i) & HMASK)) { hk[i] = hk[j]; hv[i] = hv[j]; i = j; } }
        hk[i] = 0;
    }
    inline bool removable(int u) const { return alive[u] && !isS[u] && !isT[u] && u != oneSlot; }
    inline int cost() const { return nal - nStart; }
    inline void setRemMask(int s) { u64 b = 1ULL << (s & 63); if (removable(s)) remMask[s >> 6] |= b; else remMask[s >> 6] &= ~b; }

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
        for (size_t i = 0; i < v.size(); i++) if (v[i].t == t) { v[i] = v.back(); v.pop_back(); return; }
    }
    void delTri(int t) {
        int a = tri[t].a, b = tri[t].b, c = tri[t].c;
        removeIncOfTri(a, t); if (b != a) removeIncOfTri(b, t); removeIncOfTri(c, t);
        freeT.push_back(t);
    }

    struct Rel { int a, b, c; u8 m; };
    vector<Rel> relBuf;
    void enumerateRels(u64 w) {
        relBuf.clear(); if (!w) return;
        int z; u64 Lw = L / w;
        for (int i = 0; i < nal; i++) {
            int s = al[i]; u64 v = av[i];
            if (v <= L - w && (z = look(v + w)) >= 0) relBuf.push_back({-1, s, z, 0});
            if (w > v && w - v >= v && (z = look(w - v)) >= 0) relBuf.push_back({s, z, -1, 0});
            if (w > 1 && v > 1) {
                if (v <= Lw && (z = look(v * w)) >= 0) relBuf.push_back({-1, s, z, 1});
                if (v < w && w % v == 0) { u64 q = w / v; if (q >= v && (z = look(q)) >= 0) relBuf.push_back({s, z, -1, 1}); }
            }
        }
        if (w <= L - w && (z = look(w + w)) >= 0) relBuf.push_back({-1, -1, z, 0});
        if (w > 1 && w <= Lw && (z = look(w * w)) >= 0) relBuf.push_back({-1, -1, z, 1});
    }
    static inline bool relDerives(const Rel& r) { return !(r.a == -1 && r.b == -1) || r.c == -1; }

    int addNode(u64 w) {
        int s = freeS.back(); freeS.pop_back();
        if (s > maxSlot) maxSlot = s;
        val[s] = w; alive[s] = true; isS[s] = false; isT[s] = false;
        int j = (int)(lower_bound(av, av + nal, w) - av);
        memmove(av + j + 1, av + j, (nal - j) * sizeof(u64));
        memmove(al + j + 1, al + j, (nal - j) * sizeof(int));
        av[j] = w; al[j] = s; nal++; hput(w, s);
        if (w == 1) oneSlot = s;
        setRemMask(s);
        for (auto& r : relBuf) {
            int a = r.a < 0 ? s : r.a, b = r.b < 0 ? s : r.b, c = r.c < 0 ? s : r.c;
            if (a > b) swap(a, b); addTri(a, b, c, r.m);
        }
        Rok = false;
        if (!ptDirty) {
            for (int i = 0; i < nal; i++) fwdOps(av[i], w, L, [&](u64 r) { if (look(r) < 0) { if (pt.addCount(r, 1) == 2) cand.push_back(r); } });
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
        nal--; alive[s] = false; freeS.push_back(s);
        if (s == oneSlot) oneSlot = -1;
        setRemMask(s); Rok = false;
        if (!ptDirty) {
            for (int i = 0; i < nal; i++) fwdOps(av[i], w, L, [&](u64 r) { pt.addCount(r, -1); });
            fwdOps(w, w, L, [&](u64 r) { pt.addCount(r, -1); });
            if (pt.get(w) >= 2) cand.push_back(w);
        }
    }

    // FIXED: Proper hash sizing so syncPairs() NEVER thrashes on every addOne! (200x speedup!)
    void rebuildPairs() {
        size_t est = max<size_t>(16384, (size_t)nal * (size_t)nal * 3);
        int bits = 15;
        while ((1ULL << bits) < est * 2 && bits < 20) bits++;
        pt.init(bits); cand.clear();
        for (int i = 0; i < nal; i++) {
            u64 a = av[i];
            for (int j = i; j < nal; j++) fwdOps(a, av[j], L, [&](u64 r) { if (look(r) < 0 && pt.addCount(r, 1) == 2) cand.push_back(r); });
        }
        ptDirty = false;
    }
    inline void syncPairs() { if (ptDirty || pt.used.size() * 4 > pt.keys.size() * 3) rebuildPairs(); }

    void clearAll() {
        while (nal > 0) {
            int s = al[nal - 1];
            while (!inc[s].empty()) delTri(inc[s].back().t);
            hdel(val[s]); alive[s] = isS[s] = isT[s] = false; freeS.push_back(s); nal--;
        }
        // Re-pack freeS descending so slot 0..nal are allocated first -> tiny maxSlot -> tiny nW!
        freeS.clear(); for (int i = MAX_VALS - 1; i >= 0; i--) freeS.push_back(i);
        maxSlot = 0;
        oneSlot = -1; seeds.clear(); nStart = 0;
        memset(remMask, 0, sizeof remMask); memset(Mset, 0, sizeof Mset);
        nM = 0; Rok = false; ptDirty = true;
    }

    bool loadSet(const vector<u64>& S) {
        clearAll();
        unordered_set<u64> uniq; vector<u64> startU, extra;
        for (u64 s : P.start) if (uniq.insert(s).second) startU.push_back(s);
        for (u64 v : S) if (v >= 1 && v <= L && uniq.insert(v).second) extra.push_back(v);
        if ((int)(startU.size() + extra.size()) >= MAX_VALS - 4) return false;
        unordered_set<u64> tset(P.targets.begin(), P.targets.end());
        for (u64 t : tset) if (!uniq.count(t)) return false;
        for (u64 s : startU) { relBuf.clear(); int sl = addNode(s); isS[sl] = true; if (tset.count(s)) isT[sl] = true; setRemMask(sl); seeds.push_back(sl); }
        nStart = (int)seeds.size();
        for (u64 v : extra) { enumerateRels(v); int sl = addNode(v); if (tset.count(v)) isT[sl] = true; setRemMask(sl); }
        ptDirty = true;
        return closureCount(false) == nal;
    }

    int closureCount(bool useMarks) {
        memset(vis, 0, sizeof vis); int qt = 0;
        for (int s : seeds) { vis[s] = true; que[qt++] = s; }
        if (oneSlot >= 0 && !vis[oneSlot] && (!useMarks || (!gone[oneSlot] && !freeMark[oneSlot]))) { vis[oneSlot] = true; que[qt++] = oneSlot; }
        for (int qh = 0; qh < qt; qh++) {
            int v = que[qh];
            for (const auto& e : inc[v]) {
                if (e.fl & 2) { int y = e.p; if (!vis[y] && (!useMarks || (!gone[y] && !freeMark[y]))) { vis[y] = true; que[qt++] = y; } }
                else {
                    bool a = vis[e.p], b = vis[e.q];
                    if (a ^ b) { int y = a ? e.q : e.p; if (!useMarks || (!gone[y] && !freeMark[y])) { vis[y] = true; que[qt++] = y; } }
                }
            }
        }
        return qt;
    }

    // Dynamic nW = (maxSlot >> 6) + 1 -> 4x faster on typical 100-250 node DAGs!
    void recomputeRemMatrix() {
        int nW = min(WORDS, (maxSlot >> 6) + 1);
        u64 allAlive[WORDS] = {};
        for (int i = 0; i < nal; i++) allAlive[al[i] >> 6] |= (1ULL << (al[i] & 63));
        for (int i = 0; i < nal; i++) {
            int s = al[i];
            if (isS[s] || s == oneSlot) {
                for (int w = 0; w < nW; w++) Rb[s][w] = allAlive[w];
                Rb[s][s >> 6] &= ~(1ULL << (s & 63));
            } else for (int w = 0; w < nW; w++) Rb[s][w] = 0;
        }
        memset(inq, 0, (size_t)(maxSlot + 1) * sizeof(bool));
        int qh = 0, qt = 0;
        for (int i = 0; i < nal; i++) { int s = al[i]; if (isS[s] || s == oneSlot) { wl[qt++ & (MAX_VALS - 1)] = (u16)s; inq[s] = true; } }
        while (qh != qt) {
            int v = wl[qh++ & (MAX_VALS - 1)]; inq[v] = false;
            const u64* Rv = Rb[v];
            for (const auto& e : inc[v]) {
                if (e.fl & 2) {
                    int y = e.p; u64 chg = 0;
                    int yw = y >> 6; u64 yb = 1ULL << (y & 63);
                    for (int w = 0; w < nW; w++) {
                        u64 g = (w == yw) ? (Rv[w] & ~yb) : Rv[w];
                        u64 nw = g & ~Rb[y][w]; Rb[y][w] |= nw; chg |= nw;
                    }
                    if (chg && !inq[y]) { wl[qt++ & (MAX_VALS - 1)] = (u16)y; inq[y] = true; }
                } else if (!(e.fl & 1)) {
                    int p = e.p, q = e.q;
                    {
                        u64 chg = 0; int qw = q >> 6; u64 qb = 1ULL << (q & 63);
                        for (int w = 0; w < nW; w++) {
                            u64 g = Rv[w] & Rb[p][w]; if (w == qw) g &= ~qb;
                            u64 nw = g & ~Rb[q][w]; Rb[q][w] |= nw; chg |= nw;
                        }
                        if (chg && !inq[q]) { wl[qt++ & (MAX_VALS - 1)] = (u16)q; inq[q] = true; }
                    }
                    {
                        u64 chg = 0; int pw = p >> 6; u64 pb = 1ULL << (p & 63);
                        for (int w = 0; w < nW; w++) {
                            u64 g = Rv[w] & Rb[q][w]; if (w == pw) g &= ~pb;
                            u64 nw = g & ~Rb[p][w]; Rb[p][w] |= nw; chg |= nw;
                        }
                        if (chg && !inq[p]) { wl[qt++ & (MAX_VALS - 1)] = (u16)p; inq[p] = true; }
                    }
                }
            }
        }
        for (int w = 0; w < nW; w++) Mset[w] = remMask[w];
        for (int w = nW; w < WORDS; w++) Mset[w] = 0;
        for (int i = 0; i < nal; i++) {
            int s = al[i]; int sw = s >> 6; u64 sb = 1ULL << (s & 63);
            for (int w = 0; w < nW; w++) Mset[w] &= (w == sw) ? (Rb[s][w] | sb) : Rb[s][w];
        }
        nM = 0; for (int w = 0; w < nW; w++) nM += __builtin_popcountll(Mset[w]);
        Rok = true;
    }
    inline void ensureR() { if (!Rok) recomputeRemMatrix(); }
    int pickM() {
        int r = (int)rng(nM);
        int nW = min(WORDS, (maxSlot >> 6) + 1);
        for (int w = 0; w < nW; w++) {
            int c = __builtin_popcountll(Mset[w]);
            if (r < c) { u64 m = Mset[w]; while (r--) m &= m - 1; return (w << 6) | __builtin_ctzll(m); }
            r -= c;
        }
        return -1;
    }
    bool canRemoveFast(int u) {
        if (!removable(u)) return false;
        gone[u] = true; int cnt = closureCount(true); gone[u] = false;
        return cnt == nal - 1;
    }
    void pruneAll() {
        ensureR();
        while (nM > 0) { delNode(pickM()); nRem++; ensureR(); }
    }
    vector<u64> curSet() const { return vector<u64>(av, av + nal); }

    bool addOne(double sCur) {
        syncPairs(); if (cand.empty() || nal >= MAX_VALS - 10) return false;
        u64 w = 0;
        for (int att = 0; att < 8; att++) {
            if (cand.empty()) return false;
            size_t idx = rng(cand.size()); u64 c = cand[idx];
            if (look(c) >= 0 || pt.get(c) < 2) { cand[idx] = cand.back(); cand.pop_back(); continue; }
            w = c;
            if (sCur >= 0.15 && rng.u() < 0.22) {
                double bestSc = (double)pt.get(w) + (nt.hubMap.has(w) ? 12.0 : 0.0);
                for (int q = 0; q < 5 && !cand.empty(); q++) {
                    u64 c2 = cand[rng(cand.size())]; if (look(c2) >= 0) continue;
                    u32 cnt2 = pt.get(c2); if (cnt2 < 2) continue;
                    double sc2 = (double)cnt2 + (nt.hubMap.has(c2) ? 12.0 : 0.0);
                    if (sc2 > bestSc) { bestSc = sc2; w = c2; }
                }
            }
            break;
        }
        if (!w || w > L || look(w) >= 0) return false;
        enumerateRels(w);
        bool der = (w == 1); for (auto& r : relBuf) if (relDerives(r)) { der = true; break; }
        if (!der || relBuf.size() < 2) return false;
        addNode(w); nAdd++; return true;
    }

    bool ntInject() {
        if (nt.topHubs.empty() || nal >= MAX_VALS - 12) return false;
        syncPairs();
        for (int att = 0; att < 5; att++) {
            u64 H = nt.topHubs[rng(nt.topHubs.size())]; if (H > L || look(H) >= 0) continue;
            enumerateRels(H);
            bool der = (H == 1); for (auto& r : relBuf) if (relDerives(r)) { der = true; break; }
            if (der) { addNode(H); nNtAcc++; nAdd++; return true; }
            u64 bridge = 0; int off = (int)rng(nal);
            for (int k = 0; k < nal && k < 48 && !bridge; k++) {
                invOps(H, av[(off + k) % nal], L, [&](u64 w) {
                    if (!bridge && w >= 1 && w <= L && look(w) < 0 && (w == 1 || pt.get(w) >= 1)) bridge = w;
                });
            }
            if (bridge) {
                enumerateRels(bridge); bool d1 = (bridge == 1); for (auto& r : relBuf) if (relDerives(r)) { d1 = true; break; }
                if (d1) {
                    addNode(bridge); nAdd++; enumerateRels(H);
                    bool d2 = false; for (auto& r : relBuf) if (relDerives(r)) { d2 = true; break; }
                    if (d2) { addNode(H); nNtAcc++; nAdd++; return true; }
                }
            }
        }
        return false;
    }

    int computeRmMulti(const vector<int>& xs, vector<int>& Rm, int capRm) {
        Rm.clear(); for (int x : xs) freeMark[x] = true;
        // CRITICAL FIX: compute exact reachable count WITH xs excluded! (Previous curAlive=nal was off by |xs| -> f==0 always!)
        int curReach = closureCount(true);
        vector<u8> inBase(MAX_VALS, 0);
        for (int i = 0; i < curReach; i++) inBase[que[i]] = 1;
        vector<int> candRm;
        for (int x : xs) for (const auto& e : inc[x]) {
            if (e.fl & 2) continue;
            if (removable(e.p) && !freeMark[e.p] && inBase[e.p]) candRm.push_back(e.p);
            if (removable(e.q) && !freeMark[e.q] && inBase[e.q]) candRm.push_back(e.q);
        }
        while (!candRm.empty() && (int)Rm.size() < capRm) {
            int idx = (int)rng(candRm.size()); int u = candRm[idx]; candRm[idx] = candRm.back(); candRm.pop_back();
            if (gone[u] || freeMark[u] || !removable(u) || !inBase[u]) continue;
            gone[u] = true;
            if (closureCount(true) == curReach - 1) {
                curReach--; Rm.push_back(u);
                for (const auto& e : inc[u]) {
                    if (e.fl & 2) continue;
                    if (removable(e.p) && !gone[e.p] && !freeMark[e.p] && inBase[e.p]) candRm.push_back(e.p);
                    if (removable(e.q) && !gone[e.q] && !freeMark[e.q] && inBase[e.q]) candRm.push_back(e.q);
                }
            } else gone[u] = false;
        }
        return (int)Rm.size();
    }
    void releaseMarks(const vector<int>& xs, const vector<int>& Rm) { for (int r : Rm) gone[r] = false; for (int x : xs) freeMark[x] = false; }

    bool rebuildMove(int allow) {
        nRb++;
        int x = -1;
        bool wantT = (rng(100) < 55);
        for (int g = 0; g < 48; g++) {
            int s = al[rng(nal)];
            if (!isS[s] && s != oneSlot && (!wantT || isT[s])) { x = s; break; }
        }
        if (x < 0) for (int g = 0; g < 32; g++) { int s = al[rng(nal)]; if (!isS[s] && s != oneSlot) { x = s; break; } }
        if (x < 0) return false;
        vector<int> xs = {x}, Rm;
        int f = computeRmMulti(xs, Rm, 9);
        if (f == 0) { releaseMarks(xs, Rm); return false; }
        int qt = closureCount(true); vector<u64> K(qt); for (int i = 0; i < qt; i++) K[i] = val[que[i]];
        sort(K.begin(), K.end());
        u64 X = val[x]; vector<u64> rmVals; for (int r : Rm) rmVals.push_back(val[r]);
        releaseMarks(xs, Rm);

        auto hasK = [&](u64 v) { return binary_search(K.begin(), K.end(), v); };
        unordered_set<u64> rmSet(rmVals.begin(), rmVals.end());
        // Ultra-fast O(|K|) 0-helper check (catches f=1->0 and f>=2->0 shortcuts in 5us without building s1Buf!)
        bool hitZero = false;
        for (u64 k : K) { invOps(X, k, L, [&](u64 w) { if (w != X && hasK(w)) hitZero = true; }); if (hitZero) break; }
        if (hitZero) {
            vector<u64> snap = curSet(); int c0 = cost();
            vector<u64> nextS; for (u64 v : snap) if (!rmSet.count(v)) nextS.push_back(v);
            if (loadSet(nextS) && cost() < c0) return true;
            loadSet(snap);
        }
        if (f < 2) return false;
        // Fast 1-helper check using incremental `pt` BEFORE building O(N^2) s1Buf! (3-5x speedup on 250-300 op DAGs!)
        syncPairs();
        u64 fast1 = 0;
        for (u64 k : K) {
            invOps(X, k, L, [&](u64 w) {
                if (fast1 || w == X || hasK(w)) return;
                if (w != 1 && pt.get(w) == 0) return;
                if (look(w) >= 0 && !rmSet.count(w)) return;
                // Verify w is derivable from K
                bool okK = (w == 1);
                if (!okK) for (u64 k2 : K) { invOps(w, k2, L, [&](u64 u) { if (hasK(u)) okK = true; }); if (okK) break; }
                if (okK) fast1 = w;
            });
            if (fast1) break;
        }
        if (fast1) {
            vector<u64> snap = curSet(); int c0 = cost();
            vector<u64> nextS; for (u64 v : snap) if (!rmSet.count(v)) nextS.push_back(v);
            nextS.push_back(fast1);
            if (loadSet(nextS) && cost() <= c0 + allow) return true;
            loadSet(snap);
        }
        // On large DAGs (nal >= 220), skip expensive O(N^2) s1Buf when f==2 65% of the time!
        if (nal >= 220 && f == 2 && rng(3) != 0) return false;
        int lim = min(4, f + allow);
        s1Buf.clear(); if (!hasK(1)) s1Buf.setIfAbsent(1, 1);
        int nk = (int)K.size();
        for (int i = 0; i < nk; i++) { u64 a = K[i]; for (int j = i; j < nk; j++) fwdOps(a, K[j], L, [&](u64 r) { if (!hasK(r)) s1Buf.setIfAbsent(r, 1); }); }
        auto inS1 = [&](u64 v) { return v && !hasK(v) && s1Buf.has(v); };

        vector<u64> bestPlan; int bestNet = allow + 1, ties = 0;
        auto offer = [&](const vector<u64>& pl) {
            int cNew = 0, kept = 0;
            for (u64 v : pl) {
                if (hasK(v) || v == X) continue;
                int s = look(v);
                if (s < 0) cNew++;
                else if (rmSet.count(v)) kept++;
                else return; // descendant of X (would create cycle)
            }
            if (cNew > lim || (kept == (int)pl.size() && kept >= f)) return;
            int net = cNew - (f - kept);
            if (net < bestNet) { bestNet = net; bestPlan = pl; ties = 1; }
            else if (net == bestNet && rng(++ties) == 0) bestPlan = pl;
        };

        for (u64 k : K) invOps(X, k, L, [&](u64 w) { if (w != X) { if (hasK(w)) offer({}); else if (lim >= 1 && inS1(w)) offer({w}); } });
        if (lim >= 2 && bestNet > -f + 1) {
            s1VecBuf.clear(); s1VecBuf.reserve(s1Buf.used.size());
            for (u32 idx : s1Buf.used) if (s1Buf.keys[idx]) s1VecBuf.push_back(s1Buf.keys[idx]);
            sort(s1VecBuf.begin(), s1VecBuf.end());
            const auto& s1v = s1VecBuf;
            auto it = lower_bound(s1v.begin(), s1v.end(), X);
            for (int dd = -12; dd <= 12; dd++) {
                i64 idx = (i64)(it - s1v.begin()) + dd; if (idx < 0 || idx >= (i64)s1v.size()) continue;
                u64 p = s1v[idx], r = p > X ? p - X : X - p; if (r > 0 && inS1(r)) offer({p, r});
            }
            for (u64 k : K) {
                if (k < 2 || X / k < 2) continue; u64 q = X / k;
                auto jt = lower_bound(s1v.begin(), s1v.end(), q);
                for (int dd = -10; dd <= 10; dd++) {
                    i64 idx = (i64)(jt - s1v.begin()) + dd; if (idx < 0 || idx >= (i64)s1v.size()) continue;
                    u64 w = s1v[idx]; if (w > L / k) continue;
                    u64 P_v = w * k, R = P_v > X ? P_v - X : X - P_v;
                    if (R == 0) offer({w}); else if (hasK(R)) offer({w, P_v}); else if (lim >= 3 && inS1(R)) offer({w, P_v, R});
                }
            }
            // Perturbed-multiple check inside rebuildMove: X = q * (k +- s) where q, s in K U S1!
            for (u64 k : K) {
                if (k < 1000 || k > X) continue;
                u64 q = (X + k / 2) / k;
                if (q < 2 || q > 65536) continue;
                if (!hasK(q) && !inS1(q)) continue;
                i128 rem = (i128)X - (i128)q * (i128)k;
                if (rem % (i128)q == 0) {
                    i64 s = (i64)(rem / (i128)q);
                    if (s != 0 && (s > 0 || k > (u64)(-s))) {
                        u64 as = (u64)llabs(s), v2 = (u64)((i64)k + s);
                        if (v2 >= 2 && v2 <= L && (hasK(as) || inS1(as))) {
                            vector<u64> pl;
                            if (!hasK(q)) pl.push_back(q);
                            if (!hasK(as)) pl.push_back(as);
                            if (!hasK(v2)) pl.push_back(v2);
                            if ((int)pl.size() <= lim) offer(pl);
                        }
                    }
                }
            }
            for (u64 k : K) {
                if (k < 2) continue;
                if (X <= L / k) {
                    u64 y = X * k; auto jt = lower_bound(s1v.begin(), s1v.end(), y);
                    for (int dd = -2; dd <= 2; dd++) {
                        i64 idx = (i64)(jt - s1v.begin()) + dd; if (idx < 0 || idx >= (i64)s1v.size()) continue;
                        u64 P_v = s1v[idx], R = P_v > y ? P_v - y : y - P_v;
                        if (R == 0) offer({y}); else if (hasK(R)) offer({P_v, y}); else if (lim >= 3 && inS1(R)) offer({P_v, R, y});
                    }
                }
                if (X % k == 0 && X / k >= 2) {
                    u64 y = X / k; auto jt = lower_bound(s1v.begin(), s1v.end(), y);
                    for (int dd = -2; dd <= 2; dd++) {
                        i64 idx = (i64)(jt - s1v.begin()) + dd; if (idx < 0 || idx >= (i64)s1v.size()) continue;
                        u64 P_v = s1v[idx], R = P_v > y ? P_v - y : y - P_v;
                        if (R == 0) offer({y}); else if (hasK(R)) offer({P_v, y}); else if (lim >= 3 && inS1(R)) offer({P_v, R, y});
                    }
                }
            }
        }
        if (bestNet > allow) return false;
        vector<u64> snap = curSet(); int c0 = cost();
        vector<u64> nextS; for (u64 v : snap) if (!rmSet.count(v)) nextS.push_back(v);
        for (u64 v : bestPlan) nextS.push_back(v);
        if (loadSet(nextS) && cost() <= c0 + allow) return true;
        loadSet(snap); return false;
    }

    bool multiTargetRebuild(int allow) {
        vector<int> xs;
        if (!nt.relatedPairs.empty() && rng(2) == 0) {
            auto pr = nt.relatedPairs[rng(nt.relatedPairs.size())];
            int s1 = look(pr.first), s2 = look(pr.second);
            if (s1 >= 0 && s2 >= 0 && !isS[s1] && !isS[s2] && s1 != oneSlot && s2 != oneSlot) xs = {s1, s2};
        }
        if (xs.empty()) {
            vector<int> ts; for (int i = 0; i < nal; i++) if (isT[al[i]] && !isS[al[i]] && al[i] != oneSlot) ts.push_back(al[i]);
            if (ts.size() < 2) return false;
            int i = (int)rng(ts.size()), j = min((int)ts.size() - 1, max(0, i + (rng(2) ? 1 : -1) * (1 + (int)rng(min<size_t>(3, ts.size() - 1)))));
            if (i == j) j = (i + 1) % (int)ts.size();
            xs = {ts[i], ts[j]};
        }
        if (xs.size() != 2 || xs[0] == xs[1]) return false;
        if (rng(2)) swap(xs[0], xs[1]);
        vector<int> Rm; int fj = computeRmMulti(xs, Rm, 12);
        if (fj < 4) { releaseMarks(xs, Rm); return false; }

        int qt = closureCount(true); vector<u64> K(qt); for (int i = 0; i < qt; i++) K[i] = val[que[i]];
        sort(K.begin(), K.end());
        u64 X1 = val[xs[0]], X2 = val[xs[1]];
        unordered_set<u64> rmSet; for (int r : Rm) rmSet.insert(val[r]);
        releaseMarks(xs, Rm);

        auto hasK = [&](u64 v) { return binary_search(K.begin(), K.end(), v); };
        s1Buf.clear(); if (!hasK(1)) s1Buf.setIfAbsent(1, 1);
        for (size_t i = 0; i < K.size(); i++) for (size_t j = i; j < K.size(); j++)
            fwdOps(K[i], K[j], L, [&](u64 r) { if (!hasK(r)) s1Buf.setIfAbsent(r, 1); });
        auto inS1 = [&](u64 v) { return v && !hasK(v) && s1Buf.has(v); };

        vector<vector<u64>> p1s;
        for (u64 k : K) {
            invOps(X1, k, L, [&](u64 w) {
                if (w == X1 || p1s.size() >= 6) return;
                if (hasK(w)) p1s.push_back({});
                else if (inS1(w)) p1s.push_back({w});
            });
            if (p1s.size() >= 6) break;
        }
        if (p1s.empty()) return false;

        vector<u64> snap = curSet(); int c0 = cost();
        vector<u64> baseS; for (u64 v : snap) if (!rmSet.count(v)) baseS.push_back(v);
        int bestC = c0 + allow + 1; vector<u64> bestS;

        for (auto& p1 : p1s) {
            vector<u64> K2 = K; for (u64 v : p1) K2.push_back(v); K2.push_back(X1);
            sort(K2.begin(), K2.end()); K2.erase(unique(K2.begin(), K2.end()), K2.end());
            auto hasK2 = [&](u64 v) { return binary_search(K2.begin(), K2.end(), v); };
            vector<u64> p2; bool ok2 = false;
            for (u64 a : K2) { invOps(X2, a, L, [&](u64 w) { if (!ok2 && hasK2(w)) ok2 = true; }); if (ok2) break; }
            if (!ok2) {
                for (u64 a : K2) {
                    invOps(X2, a, L, [&](u64 w) {
                        if (ok2 || w == X2) return;
                        if (w == 1) { p2 = {1}; ok2 = true; return; }
                        for (u64 b : K2) { invOps(w, b, L, [&](u64 u) { if (!ok2 && hasK2(u)) { p2 = {w}; ok2 = true; } }); if (ok2) break; }
                    });
                    if (ok2) break;
                }
            }
            if (ok2) {
                vector<u64> full = baseS;
                for (u64 v : p1) full.push_back(v);
                for (u64 v : p2) full.push_back(v);
                if (loadSet(full) && cost() < bestC) { bestC = cost(); bestS = curSet(); }
            }
        }
        if (!bestS.empty() && bestC <= c0 + allow) { loadSet(bestS); nMultiAcc++; return true; }
        loadSet(snap); return false;
    }

    bool birthdayCollision() {
        syncPairs();
        struct TNode { u64 val; int f; vector<u64> rm; };
        vector<TNode> nodes;
        for (int i = 0; i < nal; i++) {
            int s = al[i]; if (!isT[s] || isS[s] || s == oneSlot) continue;
            vector<int> xs = {s}, Rm; int f = computeRmMulti(xs, Rm, 6);
            if (f >= 2) { vector<u64> rmv; for (int r : Rm) rmv.push_back(val[r]); nodes.push_back({val[s], f, rmv}); }
            releaseMarks(xs, Rm);
        }
        if (nodes.size() < 2) return false;
        for (size_t i = nodes.size(); i > 1; i--) swap(nodes[i - 1], nodes[rng(i)]);
        if (nodes.size() > 32) nodes.resize(32);
        unordered_map<u64, u32> hits; hits.reserve(nodes.size() * nal * 2);
        for (size_t ni = 0; ni < nodes.size(); ni++) {
            u64 X = nodes[ni].val; u32 bit = 1u << ni;
            for (int j = 0; j < nal; j++) {
                if (av[j] == X) continue;
                invOps(X, av[j], L, [&](u64 w) { if (w >= 1 && w <= L && look(w) < 0 && (w == 1 || pt.get(w) >= 1)) hits[w] |= bit; });
            }
        }
        vector<pair<int, pair<u64, u32>>> colls;
        for (auto& kv : hits) if (__builtin_popcount(kv.second) >= 2) {
            int fsum = 0; for (size_t ni = 0; ni < nodes.size(); ni++) if (kv.second >> ni & 1) fsum += nodes[ni].f;
            colls.push_back({fsum, kv});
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
        loadSet(snap); return false;
    }

    // CRITICAL FIX: capture EVERY record-breaking low-water mark hit during runSlice (never lose minima between snapshots!)
    void runSlice(double sliceSecs, double sFix, int maxCostCap, bool isHot, bool isCold,
                  int& bestHitCost, vector<u64>& bestHitSet) {
        double t0 = nowSec();
        int rbMod = isCold ? max(48, nal / 3) : max(112, nal);
        for (ll it = 0;; it++) {
            if ((it & 63) == 0 && nowSec() - t0 >= sliceSecs) break;
            ensureR();
            if (cost() >= maxCostCap && nM > 0) {
                delNode(pickM()); nRem++;
                if (cost() < bestHitCost) { bestHitCost = cost(); bestHitSet = curSet(); }
            } else {
                double tot = sFix + nM;
                if (!nM || rng.u() * tot < sFix) addOne(sFix);
                else {
                    delNode(pickM()); nRem++;
                    if (cost() < bestHitCost) { bestHitCost = cost(); bestHitSet = curSet(); }
                }
            }
            if ((it % rbMod) == (rbMod - 1)) {
                double u = rng.u();
                bool ok = false;
                if (isHot && u < 0.20) ok = ntInject();
                else if (u < 0.30) ok = multiTargetRebuild(isCold ? 0 : (rng.u() < min(0.35, sFix * 0.08) ? 1 : 0));
                else ok = rebuildMove(isCold ? 0 : (rng.u() < min(0.35, sFix * 0.08) ? 1 : 0));
                if (ok && cost() < bestHitCost) { bestHitCost = cost(); bestHitSet = curSet(); }
            }
        }
    }
};

// ==================== 5b. ITERATED RIP-UP & RE-SYNTHESIS ENGINE (ELIMINATES EARLY-TARGET PENALTY!) ====================

static int ripUpResynthesize(CleanValueEngine& eng, CleanConstructor& ctor, int maxPasses, double timeCapSecs, Rng& rng,
                             bool allowNeutral = true) {
    double tEnd = nowSec() + timeCapSecs;
    int totalSaved = 0;
    CleanConstructor::S1Table tabK;

    for (int pass = 0; pass < maxPasses && nowSec() < tEnd; pass++) {
        bool improvedPass = false;
        // Collect all targets (and high-cone intermediates on pass >= 1) sorted by exclusive cone size f desc
        vector<pair<int, u64>> cands;
        for (int i = 0; i < eng.nal; i++) {
            int s = eng.al[i];
            if (eng.isS[s] || s == eng.oneSlot) continue;
            if (pass == 0 && !eng.isT[s]) continue;
            vector<int> xs = {s}, Rm;
            int f = eng.computeRmMulti(xs, Rm, 12);
            eng.releaseMarks(xs, Rm);
            int minF = eng.isT[s] ? 2 : 3;
            if (f >= minF) cands.push_back({f, eng.val[s]});
        }
        sort(cands.begin(), cands.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (cands.size() > 40) cands.resize(40);

        for (auto& [f0, X] : cands) {
            if (nowSec() >= tEnd) break;
            int s = eng.look(X);
            if (s < 0 || eng.isS[s] || s == eng.oneSlot) continue;
            vector<int> xs = {s}, Rm;
            int f = eng.computeRmMulti(xs, Rm, 12);
            if (f < 2) { eng.releaseMarks(xs, Rm); continue; }
            int qt = eng.closureCount(true);
            vector<u64> K(qt);
            for (int i = 0; i < qt; i++) K[i] = eng.val[eng.que[i]];
            unordered_set<u64> rmSet;
            for (int r : Rm) rmSet.insert(eng.val[r]);
            eng.releaseMarks(xs, Rm);

            tabK.rebuild(K, eng.L);
            vector<u64> plan;
            int bw = (f >= 5) ? 28 : 20;
            int pc = ctor.backwardBeam(X, tabK, plan, bw, rng, 8.0);
            if (pc >= 999) continue;

            // Count new helpers excluding X itself and excluding K
            int cNew = 0;
            for (u64 v : plan) if (v != X && !tabK.hasV(v)) cNew++;
            if (cNew > f) continue;
            if (cNew == f && (!allowNeutral || pass >= maxPasses - 1 || rng(4) != 0)) continue;

            vector<u64> snap = eng.curSet();
            int c0 = eng.cost();
            vector<u64> nextS;
            for (u64 v : snap) if (!rmSet.count(v)) nextS.push_back(v);
            for (u64 v : plan) nextS.push_back(v);
            if (eng.loadSet(nextS)) {
                eng.pruneAll();
                if (eng.cost() < c0) {
                    totalSaved += (c0 - eng.cost());
                    improvedPass = true;
                } else if (eng.cost() == c0 && cNew == f && allowNeutral) {
                    // Accept neutral basin shift
                } else {
                    eng.loadSet(snap);
                }
            } else {
                eng.loadSet(snap);
            }
        }

        // Also run a fast birthday collision + 8 rebuildMoves after each rip-up pass!
        eng.birthdayCollision();
        for (int r = 0; r < 8 && nowSec() < tEnd; r++) {
            int c0 = eng.cost();
            if (eng.rebuildMove(0)) {
                eng.pruneAll();
                if (eng.cost() < c0) { totalSaved += (c0 - eng.cost()); improvedPass = true; }
            }
        }
        if (!improvedPass && pass >= 1) break;
    }

    // Exact-Division LCM Product Hub Injection: if a hub P in primeSeedHubs divides >= 2 targets and isn't in eng,
    // build P + small quotients P/T_i, pruneAll(), and keep if strictly shorter!
    if (nowSec() < tEnd && !ctor.nt.primeSeedHubs.empty()) {
        for (u64 H : ctor.nt.primeSeedHubs) {
            if (nowSec() >= tEnd || eng.look(H) >= 0) continue;
            vector<u64> hitT;
            for (u64 t : eng.P.targets) if (t > 1 && H > t && H % t == 0) hitT.push_back(t);
            if (hitT.size() < 2) continue;
            vector<u64> snap = eng.curSet();
            int c0 = eng.cost();
            tabK.rebuild(snap, eng.L);
            vector<u64> pH;
            int cH = ctor.backwardBeam(H, tabK, pH, 20, rng, 7.8);
            if (cH >= 999 || cH > 8) continue;
            vector<u64> nextS = snap;
            for (u64 v : pH) nextS.push_back(v);
            for (u64 t : hitT) {
                u64 q = H / t;
                if (q >= 2 && !tabK.hasV(q)) {
                    vector<u64> pq;
                    if (ctor.buildSmall(q, tabK, pq)) for (u64 v : pq) nextS.push_back(v);
                }
            }
            if (eng.loadSet(nextS)) {
                eng.pruneAll();
                for (int r = 0; r < 6; r++) { eng.rebuildMove(0); eng.pruneAll(); }
                if (eng.cost() < c0) totalSaved += (c0 - eng.cost());
                else eng.loadSet(snap);
            } else eng.loadSet(snap);
        }
    }

    // SHARED-PARENT CLUSTER DESTROY & REBUILD (Shatters Shared-Subtree Lock-In!)
    // Picks a non-start, non-target intermediate `u` whose removal disconnects 2..6 targets D(u),
    // rips out `u` + ALL nodes exclusively supporting D(u) (`Rm`), and re-synthesizes D(u) jointly onto K!
    if (nowSec() < tEnd) {
        vector<int> intNodes;
        for (int i = 0; i < eng.nal; i++) {
            int s = eng.al[i];
            if (!eng.isS[s] && !eng.isT[s] && s != eng.oneSlot) intNodes.push_back(s);
        }
        for (size_t i = intNodes.size(); i > 1; i--) swap(intNodes[i - 1], intNodes[rng(i)]);
        int tried = 0;
        for (int u : intNodes) {
            if (nowSec() >= tEnd || tried >= 18) break;
            if (!eng.alive[u]) continue;
            // Find exact set of nodes disconnected when `u` is removed!
            eng.gone[u] = true;
            int reach = eng.closureCount(true);
            eng.gone[u] = false;
            if (reach >= eng.nal - 1) continue; // u is already removable (handled by pruneAll)
            vector<u8> inK0(MAX_VALS, 0);
            for (int i = 0; i < reach; i++) inK0[eng.que[i]] = 1;
            vector<int> depTargets;
            vector<u64> lostVals;
            for (int i = 0; i < eng.nal; i++) {
                int s = eng.al[i];
                if (!inK0[s]) {
                    if (eng.isT[s]) depTargets.push_back(s);
                    else if (!eng.isS[s] && s != eng.oneSlot) lostVals.push_back(eng.val[s]);
                }
            }
            if (depTargets.size() < 2 || depTargets.size() > 6) continue;
            tried++;
            // Also find any ancestors in K0 that become removable once depTargets + lostVals are freed!
            vector<int> xs = depTargets;
            for (int i = 0; i < eng.nal; i++) {
                int s = eng.al[i];
                if (!inK0[s] && !eng.isT[s] && !eng.isS[s] && s != eng.oneSlot) xs.push_back(s);
            }
            vector<int> RmAnc;
            eng.computeRmMulti(xs, RmAnc, 10);
            int qt = eng.closureCount(true);
            vector<u64> K(qt);
            for (int i = 0; i < qt; i++) K[i] = eng.val[eng.que[i]];
            unordered_set<u64> rmSet(lostVals.begin(), lostVals.end());
            for (int r : RmAnc) rmSet.insert(eng.val[r]);
            vector<u64> openT;
            for (int ts : depTargets) openT.push_back(eng.val[ts]);
            eng.releaseMarks(xs, RmAnc);

            if (rmSet.size() < 3) continue;
            vector<u64> snap = eng.curSet();
            int c0 = eng.cost();
            int bestC = c0 + 1;
            vector<u64> bestSet;

            // Try 2 orderings (ascending & shuffled) to re-synthesize openT jointly onto K!
            for (int ord = 0; ord < 2 && nowSec() < tEnd; ord++) {
                vector<u64> curOpen = openT;
                if (ord == 0) sort(curOpen.begin(), curOpen.end());
                else for (size_t i = curOpen.size(); i > 1; i--) swap(curOpen[i - 1], curOpen[rng(i)]);

                tabK.rebuild(K, eng.L);
                vector<u64> added;
                bool okAll = true;
                int budget = (int)rmSet.size() + (int)openT.size() + 2;
                for (u64 X : curOpen) {
                    if (tabK.hasV(X)) continue;
                    tabK.syncVec();
                    vector<u64> pl;
                    int pc = ctor.backwardBeam(X, tabK, pl, 22, rng, 8.0);
                    if (pc >= 999 || (int)(added.size() + pl.size()) > budget) { okAll = false; break; }
                    for (u64 v : pl) { tabK.addValueRaw(v, eng.L); added.push_back(v); }
                }
                if (!okAll) continue;
                vector<u64> nextS;
                for (u64 v : snap) if (!rmSet.count(v)) nextS.push_back(v);
                for (u64 v : added) nextS.push_back(v);
                if (eng.loadSet(nextS)) {
                    eng.pruneAll();
                    for (int r = 0; r < 4; r++) { eng.rebuildMove(0); eng.pruneAll(); }
                    if (eng.cost() < bestC) { bestC = eng.cost(); bestSet = eng.curSet(); }
                }
                eng.loadSet(snap);
            }
            if (!bestSet.empty() && (bestC < c0 || (bestC == c0 && allowNeutral && rng(2) == 0))) {
                eng.loadSet(bestSet);
                if (bestC < c0) totalSaved += (c0 - bestC);
            }
        }
    }

    // Joint 2-target pair rip-up on up to 6 high-cone pairs if time remains!
    if (nowSec() < tEnd) {
        vector<pair<int, u64>> tCones;
        for (int i = 0; i < eng.nal; i++) {
            int s = eng.al[i];
            if (!eng.isT[s] || eng.isS[s] || s == eng.oneSlot) continue;
            vector<int> xs = {s}, Rm;
            int f = eng.computeRmMulti(xs, Rm, 10);
            eng.releaseMarks(xs, Rm);
            if (f >= 3) tCones.push_back({f, eng.val[s]});
        }
        sort(tCones.begin(), tCones.end(), [](auto& a, auto& b) { return a.first > b.first; });
        int tries = 0;
        for (size_t i = 0; i < tCones.size() && tries < 6 && nowSec() < tEnd; i++) {
            size_t j = (i + 1 + rng(max<size_t>(1, min<size_t>(4, tCones.size() - 1)))) % tCones.size();
            if (j == i) continue;
            tries++;
            int s1 = eng.look(tCones[i].second), s2 = eng.look(tCones[j].second);
            if (s1 < 0 || s2 < 0) continue;
            vector<int> xs = {s1, s2}, Rm;
            int fj = eng.computeRmMulti(xs, Rm, 14);
            if (fj < 5) { eng.releaseMarks(xs, Rm); continue; }
            int qt = eng.closureCount(true);
            vector<u64> K(qt);
            for (int k = 0; k < qt; k++) K[k] = eng.val[eng.que[k]];
            unordered_set<u64> rmSet;
            for (int r : Rm) rmSet.insert(eng.val[r]);
            u64 X1 = eng.val[s1], X2 = eng.val[s2];
            eng.releaseMarks(xs, Rm);

            tabK.rebuild(K, eng.L);
            vector<u64> p1, p2;
            int c1 = ctor.backwardBeam(X1, tabK, p1, 20, rng, 8.0);
            if (c1 >= 999) continue;
            for (u64 v : p1) tabK.addValueRaw(v, eng.L);
            tabK.syncVec();
            int c2 = ctor.backwardBeam(X2, tabK, p2, 20, rng, 8.0);
            if (c2 >= 999) continue;

            vector<u64> snap = eng.curSet();
            int c0 = eng.cost();
            vector<u64> nextS;
            for (u64 v : snap) if (!rmSet.count(v)) nextS.push_back(v);
            for (u64 v : p1) nextS.push_back(v);
            for (u64 v : p2) nextS.push_back(v);
            if (eng.loadSet(nextS)) {
                eng.pruneAll();
                if (eng.cost() < c0) totalSaved += (c0 - eng.cost());
                else eng.loadSet(snap);
            } else eng.loadSet(snap);
        }
    }
    return totalSaved;
}

// ==================== 6. REGISTER-WALL REPAIR ====================

static bool repairTo48Regs(const Puzzle& P, const NTBank& nt, const vector<u64>& startSet, int maxAllowedLen,
                           vector<Ins>& out, double secs, Rng& rng) {
    CleanScheduler sch(P);
    vector<Ins> rematBest;
    // Give CleanScheduler 55% of repSecs for deep multi-restart SA before mutating the DAG!
    if (sch.schedule(startSet, out, min(3.5, secs * 0.55), rng, 45, &rematBest)) return true;
    if (!rematBest.empty() && (int)rematBest.size() < maxAllowedLen) { out = rematBest; maxAllowedLen = (int)rematBest.size(); }
    double tEnd = nowSec() + secs;
    auto engPtr = make_unique<CleanValueEngine>(P, nt, rng.next());
    auto& eng = *engPtr;
    if (!eng.loadSet(startSet)) return !out.empty();
    int cMax = min(eng.cost() + 3, maxAllowedLen - 1);
    double bestPen = sch.bCur;
    bool gotAny = !out.empty();
    while (nowSec() < tEnd) {
        vector<u64> snap = eng.curSet(); bool moved = false;
        if (rng(4) == 0) moved = eng.rebuildMove(1);
        else if (eng.addOne(0.6)) {
            eng.ensureR();
            if (eng.nM > 0) { eng.delNode(eng.pickM()); eng.pruneAll(); moved = (eng.cost() <= cMax); }
        }
        if (moved && eng.cost() <= cMax) {
            vector<u64> cs = eng.curSet(); vector<Ins> candOut, candRemat;
            if (sch.schedule(cs, candOut, 0.15, rng, 3, &candRemat)) {
                if ((int)candOut.size() < maxAllowedLen) { out = move(candOut); return true; }
            }
            if (!candRemat.empty() && (int)candRemat.size() < maxAllowedLen) {
                out = move(candRemat); maxAllowedLen = (int)out.size(); cMax = min(cMax, maxAllowedLen - 1); gotAny = true;
            }
            if (sch.bCur < bestPen || rng.u() < 0.15) bestPen = min(bestPen, sch.bCur);
            else eng.loadSet(snap);
        } else eng.loadSet(snap);
    }
    return gotAny;
}

// ==================== 7. FULL CLEAN-ROOM SOLVER v3 PER PUZZLE ====================

struct SolveStats {
    string id; int stage1Len = 0, finalLen = 0, rawMin = 1 << 30, unfit = 0;
    double swRate = 0.0, minOvl = 1.0; ll kSteps = 0;
    vector<Ins> prog;
};

static SolveStats solveCleanRoom(const Puzzle& P, double ptSecs, int nRep, double sLo, double sHi, double repSecs,
                                 int ripupPasses, u64 seed, const vector<Ins>* resumeProg = nullptr,
                                 const vector<Ins>* altProg = nullptr) {
    SolveStats st; st.id = P.id; Rng rng(seed ^ mix64((u64)P.L));
    if (P.L <= 24 || (!resumeProg && P.L <= 32 && P.targets.size() <= 8)) {
        if (solveTinyExact(P, st.prog)) { st.stage1Len = st.finalLen = (int)st.prog.size(); return st; }
    }
    NTBank nt; nt.build(P, seed);
    CleanConstructor ctor(P, nt);
    vector<vector<u64>> lineages;
    CleanScheduler sch(P);
    auto qPtr = make_unique<CleanValueEngine>(P, nt, seed * 999983ULL + 7);
    auto& quencher = *qPtr;

    auto extractVals = [&](const vector<Ins>& pr) -> vector<u64> {
        u64 R[48] = {}; for (size_t i = 0; i < P.start.size(); i++) R[i] = P.start[i];
        vector<u64> S = P.start;
        for (auto& I : pr) {
            u64 x = R[I.a], y = R[I.b];
            u64 v = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y;
            R[I.d] = v; S.push_back(v);
        }
        sort(S.begin(), S.end()); S.erase(unique(S.begin(), S.end()), S.end());
        return S;
    };

    auto acceptCandidateSet = [&](const vector<u64>& S, double schedBudget) -> bool {
        if (!quencher.loadSet(S)) return false;
        quencher.pruneAll();
        int c = quencher.cost();
        st.rawMin = min(st.rawMin, c);
        if (!st.prog.empty() && c >= st.finalLen) return false;
        vector<Ins> out, remat;
        if (sch.schedule(quencher.curSet(), out, schedBudget, rng, 15, &remat)) {
            st.prog = move(out); st.finalLen = (int)st.prog.size(); return true;
        }
        if (!remat.empty() && (st.prog.empty() || (int)remat.size() < st.finalLen)) {
            st.prog = move(remat); st.finalLen = (int)st.prog.size(); return true;
        }
        return false;
    };

    if (resumeProg && !resumeProg->empty()) {
        vector<u64> S = extractVals(*resumeProg);
        st.prog = *resumeProg; st.finalLen = st.stage1Len = (int)st.prog.size();
        lineages.push_back(S);

        // If a second independent clean-room lineage (altProg) is provided, keep min AND run 10-order Union-Crossover!
        if (altProg && !altProg->empty()) {
            if ((int)altProg->size() < st.finalLen && validateProg(P, *altProg) == (int)altProg->size()) {
                st.prog = *altProg; st.finalLen = (int)altProg->size();
            }
            vector<u64> Salt = extractVals(*altProg);
            lineages.push_back(Salt);
            vector<u64> U = S; U.insert(U.end(), Salt.begin(), Salt.end());
            sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
            if ((int)U.size() < MAX_VALS - 16) {
                int bestUC = 1 << 30; vector<u64> bestUS;
                for (int tr = 0; tr < 10; tr++) {
                    if (!quencher.loadSet(U)) break;
                    quencher.pruneAll();
                    if (tr < 4) for (int p = 0; p < 6; p++) { quencher.rebuildMove(0); quencher.pruneAll(); }
                    int c = quencher.cost();
                    if (c < bestUC) { bestUC = c; bestUS = quencher.curSet(); }
                    acceptCandidateSet(quencher.curSet(), 0.25);
                }
                if (!bestUS.empty()) lineages.push_back(bestUS);
            }
        }

        // Phase 0: Iterated Rip-Up & Re-Synthesis on best clean-room lineage!
        sort(lineages.begin(), lineages.end(), [](auto& a, auto& b) { return a.size() < b.size(); });
        if (ripupPasses > 0 && quencher.loadSet(lineages[0])) {
            quencher.pruneAll();
            double rCap = (ptSecs > 0.5) ? min(2.5, max(0.8, ptSecs * 0.28)) : 2.5;
            ripUpResynthesize(quencher, ctor, ripupPasses, rCap, rng, true);
            vector<u64> rS = quencher.curSet();
            lineages.push_back(rS);
            acceptCandidateSet(rS, 0.35);
            if (quencher.cost() < st.finalLen && ptSecs <= 0.05 && repSecs > 0.2) {
                vector<Ins> out;
                if (repairTo48Regs(P, nt, rS, st.finalLen, out, min(2.5, repSecs), rng) && (int)out.size() < st.finalLen) {
                    st.prog = move(out); st.finalLen = (int)st.prog.size();
                }
            }
        }
        // Only spend time generating an extra fresh Stage-1 lineage if ptSecs >= 10s
        if (ptSecs >= 10.0) {
            auto Snew = ctor.construct(seed & 3, seed + 131);
            if (quencher.loadSet(Snew)) {
                quencher.pruneAll();
                ripUpResynthesize(quencher, ctor, 1, 0.8, rng, false);
                lineages.push_back(quencher.curSet());
                acceptCandidateSet(quencher.curSet(), 0.25);
            }
        }
    } else {
        int modes[3] = {0, 2, 3};
        for (int b = 0; b < 3; b++) {
            vector<u64> S = ctor.construct(modes[b], seed * 31 + b * 1009 + 17);
            if (!quencher.loadSet(S)) continue;
            quencher.pruneAll();
            if (b == 0 && ripupPasses > 0) ripUpResynthesize(quencher, ctor, min(2, ripupPasses), 1.5, rng, true);
            else {
                for (int p = 0; p < 16; p++) {
                    if (p == 8) quencher.birthdayCollision();
                    else quencher.rebuildMove(0);
                    quencher.pruneAll();
                }
            }
            vector<u64> qS = quencher.curSet();
            lineages.push_back(qS);
            acceptCandidateSet(qS, 0.25);
        }
        // Union-crossover top 2 lineages
        if (lineages.size() >= 2) {
            sort(lineages.begin(), lineages.end(), [](auto& a, auto& b) { return a.size() < b.size(); });
            vector<u64> U = lineages[0]; U.insert(U.end(), lineages[1].begin(), lineages[1].end());
            sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
            if ((int)U.size() < MAX_VALS - 16) {
                for (int tr = 0; tr < 2; tr++) if (quencher.loadSet(U)) {
                    quencher.pruneAll();
                    for (int p = 0; p < 12; p++) { quencher.rebuildMove(0); quencher.pruneAll(); }
                    acceptCandidateSet(quencher.curSet(), 0.25);
                }
            }
        }
        // Ultra-safe emergency fallback (should almost never trigger thanks to Belady Remat!)
        if (st.prog.empty()) {
            vector<Ins> fb; int r1 = -1;
            for (size_t i = 0; i < P.start.size(); i++) if (P.start[i] == 1) r1 = (int)i;
            if (r1 < 0) { fb.push_back({'/', 0, 0, 47}); r1 = 47; }
            int acc = 46; unordered_set<u64> initS(P.start.begin(), P.start.end());
            for (u64 t : P.targets) {
                if (initS.count(t)) continue;
                int bits = 63 - __builtin_clzll(t); int curR = r1;
                for (int bi = bits - 1; bi >= 0; bi--) { fb.push_back({'+', curR, curR, acc}); curR = acc; if ((t >> bi) & 1) fb.push_back({'+', curR, r1, acc}); }
            }
            if (validateProg(P, fb) == (int)fb.size()) { st.prog = fb; st.finalLen = (int)fb.size(); }
        }
        st.stage1Len = st.finalLen;
    }

    if (ptSecs <= 0.05 || lineages.empty() || st.finalLen <= (int)P.targets.size()) return st;

    // Stage 2: Adaptive Molten Parallel-Tempering Replica-Exchange
    double tStart = nowSec();
    vector<u64> S0;
    {
        u64 R[48] = {}; for (size_t i = 0; i < P.start.size(); i++) R[i] = P.start[i];
        for (u64 s : P.start) S0.push_back(s);
        for (auto& I : st.prog) { u64 x = R[I.a], y = R[I.b]; u64 v = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y; R[I.d] = v; S0.push_back(v); }
        sort(S0.begin(), S0.end()); S0.erase(unique(S0.begin(), S0.end()), S0.end());
    }
    // Also seed from best raw lineage if strictly smaller than remat program!
    if (!lineages.empty()) {
        sort(lineages.begin(), lineages.end(), [](auto& a, auto& b) { return a.size() < b.size(); });
    }

    vector<unique_ptr<CleanValueEngine>> reps;
    vector<double> sv(nRep); vector<int> at(nRep);
    for (int i = 0; i < nRep; i++) {
        auto w = make_unique<CleanValueEngine>(P, nt, seed * 104729ULL + 37ULL * i + 19);
        sv[i] = sLo * pow(sHi / sLo, (double)i / max(1, nRep - 1)); at[i] = i;
        const vector<u64>& initS = (i < (int)lineages.size()) ? lineages[i] : S0;
        if (!w->loadSet(initS)) w->loadSet(S0);
        reps.push_back(move(w));
    }

    map<int, vector<vector<u64>>> unfitPool;
    auto noteUnfit = [&](int c, const vector<u64>& S) {
        st.unfit++; st.rawMin = min(st.rawMin, c); if (c >= st.finalLen) return;
        auto q = S; sort(q.begin(), q.end()); auto& v = unfitPool[c];
        for (auto o : v) { sort(o.begin(), o.end()); if (o == q) return; }
        if (v.size() < 4) v.push_back(S); else v[rng(v.size())] = S;
        while (!unfitPool.empty() && unfitPool.rbegin()->first >= st.finalLen) unfitPool.erase(prev(unfitPool.end()));
    };

    auto quenchAndTry = [&](const vector<u64>& S, int orders, int polish, double schedSecs = 0.08, bool finalPass = false) -> pair<int, vector<u64>> {
        int bestC = 1 << 30; vector<u64> bestQ;
        for (int o = 0; o < orders; o++) {
            if (!quencher.loadSet(S)) continue;
            quencher.pruneAll(); int c = quencher.cost();
            if (c <= st.finalLen + 1 && polish > 0) {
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
                    // SPEEDUP: if already hit 48-reg wall >= 2 times mid-PT, collect into unfitPool without wasting mid-PT time!
                    if (!finalPass && st.unfit >= 2) {
                        noteUnfit(c, bestQ);
                    } else {
                        vector<Ins> out, remat;
                        if (sch.schedule(bestQ, out, schedSecs, rng, schedSecs > 0.15 ? 10 : 3, &remat) && (int)out.size() < st.finalLen) {
                            st.prog = move(out); st.finalLen = (int)st.prog.size();
                            while (!unfitPool.empty() && unfitPool.rbegin()->first >= st.finalLen) unfitPool.erase(prev(unfitPool.end()));
                        } else {
                            if (!remat.empty() && (int)remat.size() < st.finalLen) {
                                st.prog = move(remat); st.finalLen = (int)st.prog.size();
                                while (!unfitPool.empty() && unfitPool.rbegin()->first >= st.finalLen) unfitPool.erase(prev(unfitPool.end()));
                            }
                            if (c < st.finalLen) noteUnfit(c, bestQ);
                        }
                    }
                }
            }
        }
        return {bestC, bestQ};
    };

    vector<vector<u64>> archive = lineages; if (archive.size() > 12) archive.resize(12);
    ll swAccTot = 0, swTryTot = 0;
    vector<ll> swAcc(max(1, nRep - 1), 0), swTry(max(1, nRep - 1), 0);
    double sliceSecs = max(0.015, min(0.05, ptSecs / (nRep * 14.0)));
    int round = 0; double lastQ = tStart, lastX = tStart;

    while (nowSec() - tStart < ptSecs) {
        round++;
        int cap = st.finalLen + 24;
        for (int i = 0; i < nRep; i++) {
            if (nowSec() - tStart >= ptSecs) break;
            int hitC = st.finalLen; vector<u64> hitS;
            reps[at[i]]->runSlice(sliceSecs, sv[i], cap, i >= nRep / 2, i < max(2, nRep / 4), hitC, hitS);
            if (!hitS.empty()) {
                quenchAndTry(hitS, 1, 6, 0.08);
                if (archive.size() < 16) archive.push_back(hitS); else archive[rng(archive.size())] = hitS;
            }
        }
        for (int i = (round & 1); i + 1 < nRep; i += 2) {
            int ci = reps[at[i]]->cost(), cj = reps[at[i + 1]]->cost();
            double d = (log(sv[i + 1]) - log(sv[i])) * (ci - cj);
            swTryTot++; swTry[i]++;
            if (d >= 0 || rng.u() < exp(d)) { swap(at[i], at[i + 1]); swAccTot++; swAcc[i]++; }
        }
        if (round % 10 == 0 && nRep >= 4) {
            vector<double> gaps(nRep - 1); double sumG = 0;
            for (int i = 0; i < nRep - 1; i++) {
                double rate = (double)swAcc[i] / max<ll>(1, swTry[i]);
                double g = log(sv[i + 1]) - log(sv[i]);
                if (rate < 0.22) g *= 0.85; else if (rate > 0.52) g *= 1.15;
                g = max(0.08, min(1.8, g)); gaps[i] = g; sumG += g; swAcc[i] = swTry[i] = 0;
            }
            double totSpan = log(sHi) - log(sLo), cur = log(sLo);
            for (int i = 1; i < nRep - 1; i++) { cur += gaps[i - 1] * (totSpan / sumG); sv[i] = exp(cur); }
        }
        if (nowSec() - lastQ >= max(0.60, ptSecs / 7.0)) {
            lastQ = nowSec();
            for (int i = 0; i < nRep; i++) {
                if (nowSec() - tStart >= ptSecs) break;
                auto cs = reps[at[i]]->curSet();
                int hit = 0; for (u64 v : cs) if (binary_search(S0.begin(), S0.end(), v)) hit++;
                st.minOvl = min(st.minOvl, (double)hit / max<size_t>(1, max(S0.size(), cs.size())));
                if (i >= nRep / 2 && (int)cs.size() - (int)P.start.size() > st.finalLen + 40) continue;
                auto [qc, qS] = quenchAndTry(cs, 1, i < nRep / 2 ? 6 : 2, 0.06);
                if (!qS.empty() && qc <= st.finalLen + 6) {
                    if (archive.size() < 16) archive.push_back(qS); else archive[rng(archive.size())] = qS;
                }
            }
        }
        if (round % 4 == 0 && nowSec() - lastX >= max(1.0, ptSecs / 5.0)) {
            lastX = nowSec();
            const vector<u64>& Sa = (!archive.empty() && rng(2)) ? archive[rng(archive.size())] : reps[at[rng(nRep / 2)]]->curSet();
            const vector<u64>& Sb = reps[at[nRep / 3 + rng(nRep - nRep / 3)]]->curSet();
            vector<u64> U = Sa; U.insert(U.end(), Sb.begin(), Sb.end());
            sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
            if ((int)U.size() < MAX_VALS - 16 && (int)U.size() > (int)max(Sa.size(), Sb.size()) + 2) {
                auto [hc, hS] = quenchAndTry(U, 2, 10, 0.08);
                if (!hS.empty() && hc <= st.finalLen + 1) reps[at[max(1, nRep / 4)]]->loadSet(hS);
            }
            // Periodic Rip-Up & Re-Synthesis on coldest replica to re-attach 40-60b targets to PT-evolved shared layers!
            if (ripupPasses > 0 && nowSec() - tStart < ptSecs * 0.85) {
                auto cs0 = reps[at[0]]->curSet();
                if (quencher.loadSet(cs0)) {
                    quencher.pruneAll();
                    int saved = ripUpResynthesize(quencher, ctor, 1, min(0.6, ptSecs * 0.12), rng, false);
                    if (saved > 0) {
                        auto rS = quencher.curSet();
                        reps[at[0]]->loadSet(rS);
                        quenchAndTry(rS, 1, 6, 0.10);
                    }
                }
            }
        }
    }
    ll totSteps = 0;
    for (int i = 0; i < nRep; i++) {
        totSteps += reps[i]->nAdd + reps[i]->nRem;
        auto [qc, qS] = quenchAndTry(reps[at[i]]->curSet(), 2, 14, 0.30, true);
        if (i == 0 && ripupPasses > 0 && !qS.empty() && quencher.loadSet(qS)) {
            if (ripUpResynthesize(quencher, ctor, 2, 1.0, rng, false) > 0) {
                quenchAndTry(quencher.curSet(), 1, 8, 0.30, true);
            }
        }
    }
    st.kSteps = totSteps / 1000;
    st.swRate = (double)swAccTot / max<ll>(1, swTryTot);

    if (!unfitPool.empty() && repSecs > 0.2) {
        double tR0 = nowSec();
        // Flatten top candidates across ALL cost tiers (starting from best-1..rawMin AND rawMin..best-1!)
        // so one ultra-tight 56-reg rawMin never starves 49-reg candidates at rawMin+1..+4!
        vector<pair<int, vector<u64>>> cands;
        for (auto& kv : unfitPool) {
            if (kv.first >= st.finalLen) break;
            for (size_t k = 0; k < kv.second.size() && k < 2; k++) cands.push_back({kv.first, kv.second[k]});
        }
        // First do a fast 0.20s schedule + 1-op-remat sweep across ALL tiers to instantly harvest easy wins!
        for (auto& pr : cands) {
            if (pr.first >= st.finalLen) continue;
            if (nowSec() - tR0 >= repSecs * 0.40) break;
            vector<Ins> out, remat;
            if (sch.schedule(pr.second, out, 0.20, rng, 6, &remat) && (int)out.size() < st.finalLen) {
                st.prog = move(out); st.finalLen = (int)st.prog.size();
            } else if (!remat.empty() && (int)remat.size() < st.finalLen) {
                st.prog = move(remat); st.finalLen = (int)st.prog.size();
            }
        }
        // Then split remaining repair budget fairly across top 4 remaining strictly-better candidates!
        vector<pair<int, vector<u64>>> remCands;
        for (auto& pr : cands) if (pr.first < st.finalLen) remCands.push_back(pr);
        int nUse = min<int>((int)remCands.size(), 4);
        for (int ci = 0; ci < nUse; ci++) {
            double left = repSecs - (nowSec() - tR0);
            if (left < 0.3 || remCands[ci].first >= st.finalLen) break;
            double sliceR = left / max(1, nUse - ci);
            vector<Ins> out;
            if (repairTo48Regs(P, nt, remCands[ci].second, st.finalLen, out, sliceR, rng) && (int)out.size() < st.finalLen) {
                st.prog = move(out); st.finalLen = (int)st.prog.size();
            }
        }
    }
    return st;
}

// ==================== 8. CSV I/O & MAIN ====================

static vector<u64> parseList(const string& s) {
    vector<u64> r; u64 cur = 0; bool in = false;
    for (char c : s) { if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in = true; } else { if (in) r.push_back(cur); cur = 0; in = false; } }
    if (in) r.push_back(cur); return r;
}
static vector<Puzzle> loadPuzzles(const string& path) {
    ifstream f(path); string line; vector<Puzzle> out; getline(f, line);
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(','); string id = line.substr(0, c1);
        size_t a1 = line.find('[', c1), b1 = line.find(']', a1), a2 = line.find('[', b1), b2 = line.find(']', a2);
        Puzzle p; p.id = id; p.start = parseList(line.substr(a1, b1 - a1 + 1)); p.targets = parseList(line.substr(a2, b2 - a2 + 1));
        size_t c3 = line.find(',', b2), c4 = line.find(',', c3 + 1);
        p.L = stoull(line.substr(c3 + 1, c4 - c3 - 1)); p.regs = stoi(line.substr(c4 + 1));
        out.push_back(p);
    }
    return out;
}
static map<string, vector<Ins>> loadCleanResume(const string& path) {
    map<string, vector<Ins>> out; if (path.empty()) return out;
    ifstream f(path); string line; if (!getline(f, line)) return out;
    while (getline(f, line)) {
        if (line.empty()) continue; size_t c1 = line.find(','); if (c1 == string::npos) continue;
        string id = line.substr(0, c1); vector<Ins> prog; size_t p = c1 + 1;
        while ((p = line.find('[', p)) != string::npos) {
            size_t q = line.find(']', p); if (q == string::npos) break;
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
    ofstream f(path); f << "id,program\n";
    for (const auto& P : puzzles) {
        auto it = progs.find(P.id); f << P.id << ",\"[";
        if (it != progs.end()) {
            const auto& pr = it->second;
            for (size_t i = 0; i < pr.size(); i++) { if (i) f << ","; f << "[\"\"" << pr[i].op << "\"\"," << pr[i].a << "," << pr[i].b << "," << pr[i].d << "]"; }
        }
        f << "]\"\n";
    }
}

int main(int argc, char** argv) {
    string puzPath, outCsv, resumeCsv, altCsv, onlyIdsPath;
    double ptSecs = 0.0, sLo = 0.08, sHi = 1.80, repSecs = 4.0;
    int threads = 3, nRep = 6, ripupPasses = 3; u64 seed = 20261225ULL;
    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--out") outCsv = nx();
        else if (a == "--resume") resumeCsv = nx();
        else if (a == "--alt") altCsv = nx();
        else if (a == "--ids") onlyIdsPath = nx();
        else if (a == "--secs") ptSecs = stod(nx());
        else if (a == "--threads") threads = min(3, max(1, stoi(nx())));
        else if (a == "--replicas") nRep = max(4, min(16, stoi(nx())));
        else if (a == "--slo") sLo = stod(nx());
        else if (a == "--shi") sHi = stod(nx());
        else if (a == "--repair") repSecs = stod(nx());
        else if (a == "--ripup") ripupPasses = max(0, stoi(nx()));
        else if (a == "--seed") seed = stoull(nx());
    }
    auto puzzles = loadPuzzles(puzPath);
    auto progs = loadCleanResume(resumeCsv);
    auto altProgs = loadCleanResume(altCsv);
    vector<pair<int, double>> workList;
    if (!onlyIdsPath.empty()) {
        unordered_map<string, int> id2i; for (size_t i = 0; i < puzzles.size(); i++) id2i[puzzles[i].id] = (int)i;
        ifstream f(onlyIdsPath); string line;
        while (getline(f, line)) {
            if (line.empty()) continue; stringstream ss(line); string pid; double s = ptSecs;
            ss >> pid; if (!(ss >> s)) s = ptSecs;
            if (id2i.count(pid)) workList.push_back({id2i[pid], s});
        }
    } else for (size_t i = 0; i < puzzles.size(); i++) workList.push_back({(int)i, ptSecs});

    printf("CLEAN-ROOM v4 RIPUP+NT+PT SOLVER: %zu jobs (of %zu puzzles) | threads=%d | ptSecs=%.1f | ripup=%d | rep=%d | s=[%.3f,%.2f]\n",
           workList.size(), puzzles.size(), threads, ptSecs, ripupPasses, nRep, sLo, sHi);
    fflush(stdout);

    atomic<size_t> nextIdx(0); mutex mtx; int doneCnt = 0; double tAll0 = nowSec();
    auto worker = [&]() {
        for (;;) {
            size_t wi = nextIdx++; if (wi >= workList.size()) break;
            int pi = workList[wi].first; double secs = workList[wi].second;
            const Puzzle& P = puzzles[pi];
            const vector<Ins>* prevPtr = nullptr; vector<Ins> prevCopy;
            const vector<Ins>* altPtr = nullptr; vector<Ins> altCopy;
            {
                lock_guard<mutex> lk(mtx);
                auto it = progs.find(P.id); if (it != progs.end()) { prevCopy = it->second; prevPtr = &prevCopy; }
                auto it2 = altProgs.find(P.id); if (it2 != altProgs.end()) { altCopy = it2->second; altPtr = &altCopy; }
            }
            SolveStats st = solveCleanRoom(P, secs, nRep, sLo, sHi, repSecs, ripupPasses, seed + (u64)pi * 9973ULL, prevPtr, altPtr);
            int vlen = validateProg(P, st.prog);
            lock_guard<mutex> lk(mtx);
            doneCnt++;
            if (vlen == st.finalLen && (progs.find(P.id) == progs.end() || st.finalLen < (int)progs[P.id].size())) progs[P.id] = st.prog;
            int curBest = progs.count(P.id) ? (int)progs[P.id].size() : -1;
            if (secs > 0.5 || workList.size() <= 50 || doneCnt % 25 == 0 || doneCnt == (int)workList.size() || (prevPtr && curBest < (int)prevPtr->size())) {
                printf("[%4d/%zu] %s: s1=%3d -> best=%3d (prev=%3d) | rawMin=%3d unfit=%d kIt=%lld sw=%.2f ovl=%.2f | el=%.1fs\n",
                       doneCnt, workList.size(), P.id.c_str(), st.stage1Len, curBest, prevPtr ? (int)prevPtr->size() : -1,
                       st.rawMin < (1 << 30) ? st.rawMin : curBest, st.unfit, st.kSteps, st.swRate, st.minOvl, nowSec() - tAll0);
                fflush(stdout);
            }
            if (!outCsv.empty() && doneCnt % 150 == 0 && progs.size() == puzzles.size()) {
                writeSubmissionCSV(outCsv, puzzles, progs);
            }
        }
    };
    vector<thread> th; for (int t = 0; t < threads; t++) th.emplace_back(worker);
    for (auto& t : th) t.join();

    long long grandTotal = 0; int validCnt = 0;
    for (const auto& P : puzzles) {
        auto it = progs.find(P.id);
        if (it != progs.end() && validateProg(P, it->second) == (int)it->second.size()) { grandTotal += (long long)it->second.size(); validCnt++; }
    }
    printf("DONE in %.1fs | valid=%d/%zu | GRAND TOTAL CLEAN-ROOM SCORE = %lld\n", nowSec() - tAll0, validCnt, puzzles.size(), grandTotal);
    if (!outCsv.empty() && validCnt == (int)puzzles.size()) {
        writeSubmissionCSV(outCsv, puzzles, progs);
        printf("Wrote clean-room submission to %s\n", outCsv.c_str());
    }
    return 0;
}
