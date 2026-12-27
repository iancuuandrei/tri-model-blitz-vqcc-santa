// hub_synth.cpp — ORIGINAL New-Lineage Shared High-Value Middle-Layer Constructor
// + Multi-Lineage Crossover + Slow-Cooling Polisher for Santa 2026
// Strictly respects: 1 <= v <= L, a > b for '-', exact a % b == 0 for '/', <= 48 registers.
#include "walk.h"
#include "repair.h"

struct Cfg {
    string name = "-";
    map<string, double> kv;
    double get(const string& k, double d) const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
};

struct GC : Walker {
    double shi = 1.0, slo = 0.01, cycT = 30, rbShare = 0.5;
    bool keepBest = true;
    double deepEvery = 0.03; bool gcm = true; bool chk = false;
    ll nChk = 0, nMiss = 0, nDeep = 0, nAdd = 0, nRem = 0, nTry = 0, nRb = 0;
    int cyc = 0; vector<int> ends;
    bool evMode = true; ll nBad = 0;
    string ckpt; double lastCk = 0; bool resumed = false;
    ll detAdds = 0; double detRb = 0.18;

    GC(const Puzzle& p, u64 s) : Walker(p, s) {}
    ~GC() { delete qz; }

    void evRemove() {
        int u = pickM(); nTry++;
        if (!tryRemove(u)) { nBad++; touchR(); return; }
        recZeroed = false; commitRemove(u); recZeroed = true; rRemoved(u); nRem++;
    }
    bool addOne() {
        syncPairs(); if (pt.cand.empty() || !canAdd()) return false;
        u64 w = pt.cand[rng(pt.cand.size())];
        if (wSel) {
            for (int q = 0; q < abs(wSel); q++) {
                u64 w2 = pt.cand[rng(pt.cand.size())];
                bool more = pt.count(w2) > pt.count(w);
                if (wSel > 0 ? more : w2 > w) w = w2;
            }
        }
        if (w > L || look(w) >= 0) return false;
        enumerate(w); bool der = (w == 1);
        for (auto& r : rel) if (relDerives(r)) { der = true; break; }
        if (!der || rel.size() < 2) return false;
        if (gNow < 1 && (w >> 14) && !(w >> 28) && (!gPriv || rel.size() == 2) && rng.u() >= gNow) { nGate++; return false; }
        int s = addFull(w);
        double pm = -1, um = 1e18; int t = sup[s];
        if (t >= 0) { int m3[3] = {ta[t], tb[t], tc[t]}; for (int y : m3) if (y != s) pm = max(pm, posv[y]); }
        for (int t2 : inc[s]) { int n3[3] = {ta[t2], tb[t2], tc[t2]}; for (int y : n3) if (y != s && posv[y] > pm) um = min(um, posv[y]); }
        posv[s] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * rng.u()) : pm + 0.5;
        nAdd++; rAdded(s); return true;
    }
    void remOne() {
        int u = al[rng(nal)]; if (!removable(u) || u == one) return; nTry++;
        if (tryRemove(u)) { commitRemove(u); zeroed.clear(); rRemoved(u); nRem++; }
    }
    void saveCk(double) {}
    double loadCk() { return 0; }
    void coolLoop(double c0, double T, double hi, double lo) {
        double shrT0 = clk(), shrU0 = shrT; double s = hi; gcMode = gcm;
        u64 tc0 = __rdtsc(); double tEv = 0, tRb = 0, pRb = pRbL > 0 ? pRbL : min(1.0, rbShare);
        const ll nRb0 = nRb; u64 tl = tc0; ll evs = 0;
        for (ll it = 0;; it++) {
            if ((it & 31) == 0) {
                double tn = clk(), fr = (tn - c0) / T; if (fr >= 1) break;
                s = hi * pow(lo / hi, schP == 1 ? fr : pow(fr, schP));
                sNow = s; gcUp = min(0.5, s / max((size_t)50, pt.cand.size()));
                gNow = gHot >= 1 || s <= 0.5 ? 1 : s >= 1 ? gHot : gHot + (1 - gHot) * (1 - s) * 2;
                if (shrShare > 0) {
                    if (s >= shrS) shrT0 = tn;
                    else if (shrT - shrU0 < shrShare * (tn - shrT0)) { shrinkCopy(); tl = __rdtsc(); }
                }
                if (rbShare > 0 && rbShare < 1 && nRb - nRb0 > 20 && tEv > 0) {
                    double ce = tEv / max<ll>(1, evs), cr = tRb / (nRb - nRb0);
                    pRb = min(1.0, rbShare / (1 - rbShare) * ce / cr * (tRb < rbShare / (1 - rbShare) * tEv ? 1.25 : 0.8));
                }
            }
            if (evMode) { ensureR(); double tot = s + nM; if (!nM || rng.u() * tot < s) addOne(); else evRemove(); }
            else { double tot = s + nal; if (rng.u() * tot < s) addOne(); else remOne(); }
            evs++;
            if (rbShare > 0 && rng.u() < pRb) {
                u64 t1 = __rdtsc(); tEv += (double)(t1 - tl);
                rebuildMove(); nRb++; tl = __rdtsc(); tRb += (double)(tl - t1);
            }
        }
        pRbL = pRb;
    }
#include "gc_inc.h"
};

// ============================================================================
// Fast exponent-bucketed Nearest-Value Index over sorted u64 array
// ============================================================================
struct NearIdx {
    static const int MB = 8;
    vector<u64> v;
    vector<u32> bs;
    static inline int key(u64 x) {
        double d = (double)x; u64 b; memcpy(&b, &d, 8);
        return (int)((b >> (52 - MB)) - (1023ull << MB));
    }
    void build(vector<u64> src) {
        sort(src.begin(), src.end());
        src.erase(unique(src.begin(), src.end()), src.end());
        v.swap(src);
        bs.assign((62 << MB) + 2, 0);
        for (u64 x : v) { int k = key(x); if (k >= 0 && k + 1 < (int)bs.size()) bs[k + 1]++; }
        for (size_t i = 1; i < bs.size(); i++) bs[i] += bs[i - 1];
    }
    inline size_t lb(u64 y) const {
        if (y == 0) return 0;
        int k = key(y);
        if (k < 0) return 0;
        if (k + 1 >= (int)bs.size()) return v.size();
        size_t i = bs[k], e = bs[k + 1];
        while (i < e && v[i] < y) i++;
        return i;
    }
};

// ============================================================================
// Structural Hub Extractor: GCDs, Shift-GCDs, Continued-Fraction ACD Bases,
// Target-Pair Differences, and Smooth/Composite Common Factors
// ============================================================================
struct HubGoal {
    u64 val;
    double weight;
    int kind; // 0=ACD base, 1=GCD, 2=shift-GCD, 3=target-diff, 4=quotient/rem
};

static vector<pair<u64, u64>> cfConvergents(u64 a, u64 b, u64 qmax, u64 pmax) {
    u64 p0 = 0, q0 = 1, p1 = 1, q1 = 0;
    u64 x = b, y = a;
    vector<pair<u64, u64>> out;
    while (y) {
        u64 c = x / y;
        u64 nx = y, ny = x - c * y; x = nx; y = ny;
        u128 np = (u128)c * p1 + p0, nq = (u128)c * q1 + q0;
        if (nq > qmax || np > pmax) break;
        p0 = p1; p1 = (u64)np; q0 = q1; q1 = (u64)nq;
        out.push_back({p1, q1});
    }
    return out;
}

static inline int bitLen(u64 x) { return x ? 64 - __builtin_clzll(x) : 0; }
static inline double log2d(u64 x) { return x <= 1 ? 0.0 : log2((double)x); }

struct StructAnalysis {
    vector<HubGoal> hubs;
    unordered_set<u64> hubSet;

    void addHub(u64 v, double w, int kind, u64 L) {
        if (v <= 1 || v > L) return;
        hubs.push_back({v, w, kind});
    }

    void analyze(const Puzzle& P) {
        hubs.clear(); hubSet.clear();
        unordered_set<u64> sset(P.start.begin(), P.start.end());
        vector<u64> T;
        for (u64 t : P.targets) if (!sset.count(t)) T.push_back(t);
        sort(T.begin(), T.end());
        T.erase(unique(T.begin(), T.end()), T.end());
        int n = (int)T.size();
        if (n < 2) return;

        // 1. Pairwise GCDs and small differences / near multiples
        unordered_map<u64, int> gcdCnt;
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                u64 a = T[i], b = T[j];
                u64 g = std::gcd(a, b);
                if (g >= 16 && g < a) gcdCnt[g]++;
                u64 diff = b - a;
                if (diff < (1ULL << 26)) addHub(diff, 18.0 - 0.5 * bitLen(diff), 3, P.L);
                u64 q = (b + a / 2) / a;
                if (q >= 2 && q <= 64) {
                    u64 r = b > q * a ? b - q * a : q * a - b;
                    if (r > 0 && r < (1ULL << 20)) {
                        addHub(q, 10.0, 4, P.L);
                        addHub(r, 12.0 - 0.3 * bitLen(r), 4, P.L);
                    }
                }
            }
        }
        for (auto& kv : gcdCnt) {
            if (kv.second >= 2 || bitLen(kv.first) >= 12) {
                addHub(kv.first, kv.second * bitLen(kv.first) * 0.6, 1, P.L);
            }
        }

        // 2. Shift-GCDs: gcd(T[j]-T[i], T[l]-T[k]) for adjacent diffs
        vector<u64> diffs;
        for (int i = 0; i + 1 < n; i++) diffs.push_back(T[i + 1] - T[i]);
        unordered_map<u64, int> sgCnt;
        for (size_t i = 0; i < diffs.size(); i++) {
            for (size_t j = i + 1; j < diffs.size(); j++) {
                u64 g = std::gcd(diffs[i], diffs[j]);
                if (g >= 256 && g < P.L) sgCnt[g]++;
            }
        }
        for (auto& kv : sgCnt) {
            if (kv.second >= 2 || bitLen(kv.first) >= 13)
                addHub(kv.first, kv.second * bitLen(kv.first) * 0.5, 2, P.L);
        }

        // 3. Continued-Fraction ACD Hidden Bases (extended qmax=96, rmax=2^18)
        const u64 RMAX = 1ULL << 18;
        const u64 QMAX = 96, KMAX = 4096;
        unordered_set<u64> cands;
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                u64 a = T[i], b = T[j];
                auto cv = cfConvergents(a, b, QMAX, KMAX);
                for (auto [p, q] : cv) {
                    if (p == q || q == 0 || p == 0) continue;
                    u64 alo = a > RMAX ? a - RMAX : 1;
                    u64 blo = b > RMAX ? b - RMAX : 1;
                    u64 lo = max((alo + q - 1) / q, (blo + p - 1) / p);
                    u64 hi = min((a + RMAX) / q, (b + RMAX) / p);
                    if (lo > hi || hi < 64) continue;
                    u64 bestB = lo, bestC = ~0ULL;
                    u64 tries[5] = {lo, hi, clamp(a / q, lo, hi), clamp(b / p, lo, hi), clamp((a + b) / (p + q), lo, hi)};
                    for (u64 B : tries) {
                        u128 qa = (u128)q * B, pb = (u128)p * B;
                        u64 c1 = qa > a ? (u64)(qa - a) : (u64)(a - qa);
                        u64 c2 = pb > b ? (u64)(pb - b) : (u64)(b - pb);
                        if (c1 + c2 < bestC) { bestC = c1 + c2; bestB = B; }
                    }
                    if (bestB >= 64) cands.insert(bestB);
                }
            }
        }
        struct BaseInfo { u64 B; double gain; int cov; vector<pair<u64, u64>> kr; };
        vector<BaseInfo> bases;
        for (u64 B : cands) {
            double gsum = 0; int cov = 0;
            unordered_map<u64, double> bestK;
            vector<pair<u64, u64>> kr;
            u64 rcap = min(RMAX, max<u64>(64, B >> 7));
            for (u64 t : T) {
                u64 k = (t + B / 2) / B;
                if (k < 1 || k > KMAX) continue;
                u128 kb = (u128)k * B;
                u64 r = kb > t ? (u64)(kb - t) : (u64)(t - kb);
                if (r > rcap) continue;
                double ig = log2d(t) - log2d(k) - log2d(2 * r + 1) - 1.0;
                if (ig > 2.0) {
                    cov++;
                    if (!bestK.count(k) || ig > bestK[k]) bestK[k] = ig;
                    kr.push_back({k, r});
                }
            }
            if ((int)bestK.size() >= 2) {
                for (auto& kv : bestK) gsum += kv.second;
                double net = gsum - log2d(B);
                if (net > 14.0) bases.push_back({B, net, cov, move(kr)});
            }
        }
        sort(bases.begin(), bases.end(), [](const BaseInfo& x, const BaseInfo& y) { return x.gain > y.gain; });
        int kept = 0;
        for (auto& bi : bases) {
            bool dup = false;
            for (auto& h : hubs) if (h.kind == 0 && (h.val % bi.B == 0 || bi.B % h.val == 0)) { dup = true; break; }
            if (dup) continue;
            addHub(bi.B, bi.gain * 2.5, 0, P.L);
            for (auto [k, r] : bi.kr) {
                if (k > 1 && k <= 4096) addHub(k, 8.0, 4, P.L);
                if (r > 1 && r <= 65536) addHub(r, 6.0, 4, P.L);
            }
            if (++kept >= 8) break;
        }

        // 4. Deduplicate & sort hubs by weight descending
        unordered_map<u64, pair<double, int>> merged;
        for (auto& h : hubs) {
            auto it = merged.find(h.val);
            if (it == merged.end() || h.weight > it->second.first) merged[h.val] = {h.weight, h.kind};
        }
        hubs.clear();
        for (auto& kv : merged) hubs.push_back({kv.first, kv.second.first, kv.second.second});
        sort(hubs.begin(), hubs.end(), [](const HubGoal& a, const HubGoal& b) { return a.weight > b.weight; });
        if (hubs.size() > 80) hubs.resize(80);
        for (auto& h : hubs) hubSet.insert(h.val);
    }
};

// ============================================================================
// HubSynth: Multi-Target Shared High-Value Middle-Layer Constructor
// ============================================================================
struct SynthParams {
    int strategy = 0;          // 0=HubVote, 1=HiddenBaseFirst, 2=CustomRadix, 3=DeepSharedMid, 4=FastBalanced
    int coreMin = 24;          // min |V| before committing 3-op targets
    int coreMin4 = 45;         // min |V| before committing 4-op targets
    int coreMin5 = 75;         // min |V| before committing 5-op targets
    int initSteps = 14;        // initial small-to-mid ladder steps
    double antiFrontier = 0.0; // penalty weight against frontier intermediates (0..1)
    double midBias = 1.0;      // preference for middle-layer 16..42 bit shared hubs
    double sharePow = 1.6;     // superlinear bonus for hubs helping >=2 targets
    double noise = 0.12;       // randomized exploration noise
    u64 seed = 1;
};

struct HubSynth {
    const Puzzle& P;
    u64 L;
    Rng rng;
    SynthParams cfg;
    const StructAnalysis& sa;
    const unordered_set<u64>& frontierVals;

    vector<u64> V;      // sorted current derivable values (incl starts)
    U64Set vset;
    vector<u64> Vord;   // insertion order (non-starts)
    vector<u64> U;      // unsolved targets
    vector<u64> S1;     // sorted V op V \ V
    U64Set s1set;
    NearIdx nearD;      // Near index over D = V U S1
    vector<u64> D;      // sorted V U S1
    int maxTbits = 0;

    HubSynth(const Puzzle& p, const StructAnalysis& s, const unordered_set<u64>& fvals, const SynthParams& sp)
        : P(p), L(p.L), rng(sp.seed * 6364136223846793005ULL + 1442695040888963407ULL), cfg(sp), sa(s), frontierVals(fvals) {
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
        // resize s1set if needed
        int bits = 16;
        while ((1ULL << bits) < tmp.size() * 3 + 1024 && bits < 22) bits++;
        s1set.init(bits);
        for (u64 x : tmp) {
            if (x >= 1 && x <= L && !inV(x)) {
                S1.push_back(x);
                s1set.insert(x);
            }
        }
        // Build D = V U S1 sorted
        D.resize(V.size() + S1.size());
        merge(V.begin(), V.end(), S1.begin(), S1.end(), D.begin());
        nearD.build(D);
    }

    // Check if x can be derived in 1 step from V (exact)
    bool derivableFromV(u64 x) const {
        if (x == 1) return true;
        for (u64 a : V) {
            bool ok = false;
            invOps(x, a, L, [&](u64 b, int) { if (inV(b)) ok = true; });
            if (ok) return true;
        }
        return false;
    }

    // Check if y is in S2(V): y = w op v for some w in S1, v in V. Returns w or 0.
    u64 findS2Parent(u64 y) const {
        if (y == 0 || y > L) return 0;
        u64 bestW = 0;
        for (u64 v : V) {
            invOps(y, v, L, [&](u64 w, int) {
                if (!bestW && w != y && inS1(w)) bestW = w;
            });
            if (bestW) return bestW;
        }
        return 0;
    }

    // Estimate current minimum residual bit-length for target t from current V
    double baseResBits(u64 t) const {
        double best = log2d(t);
        // 1-op additive from V
        auto it = lower_bound(V.begin(), V.end(), t);
        if (it != V.end()) best = min(best, log2d(*it - t));
        if (it != V.begin()) best = min(best, log2d(t - *prev(it)));
        // 2-op product from V x V
        for (size_t i = 0; i < V.size(); i++) {
            u64 a = V[i]; if (a < 2) continue;
            u64 q = t / a;
            if (q < 2) break;
            auto jt = lower_bound(V.begin(), V.end(), q);
            if (jt != V.end() && *jt <= L / a) {
                u64 p = a * (*jt);
                best = min(best, log2d(p > t ? p - t : t - p) + 2.5);
            }
            if (jt != V.begin()) {
                u64 b = *prev(jt);
                if (b >= 2 && b <= L / a) {
                    u64 p = a * b;
                    best = min(best, log2d(p > t ? p - t : t - p) + 2.5);
                }
            }
        }
        return best;
    }

    // Anti-frontier multiplier
    inline double antiMul(u64 w) const {
        if (cfg.antiFrontier <= 0.0) return 1.0;
        return frontierVals.count(w) ? (1.0 - cfg.antiFrontier) : 1.0;
    }

    // Build initial diverse seed core V0 (before main hub-synth loop)
    void buildInitCore() {
        V.clear(); Vord.clear(); vset.clear();
        for (u64 s : P.start) {
            if (!inV(s)) { vset.insert(s); V.push_back(s); }
        }
        sort(V.begin(), V.end());
        U.clear();
        for (u64 t : P.targets) if (!inV(t)) U.push_back(t);
        sort(U.begin(), U.end());
        U.erase(unique(U.begin(), U.end()), U.end());

        // Strategy 2 (CustomRadix): build a diverse non-65536 base B around L^(1/3) or L^(1/4)
        // Strategy 1 (HiddenBaseFirst): bias strongly toward top sa.hubs
        // All strategies: grow an initial compact multi-scale ladder of initSteps values
        int targetInit = min(cfg.initSteps, max(4, maxTbits / 3));
        // If tiny puzzle, don't force init steps
        if (maxTbits <= 15) targetInit = 0;

        // Collect small divisors of targets to reward in initial core
        unordered_map<u64, int> divScore;
        for (u64 t : U) {
            for (u64 d = 2; d <= 2000 && d * d <= t; d++) {
                if (t % d == 0) divScore[d] += 2;
                else if ((t + 1) % d == 0 || (t > 1 && (t - 1) % d == 0)) divScore[d] += 1;
            }
        }

        // Desired bit-profile for initial ladder
        vector<int> wantBits;
        if (cfg.strategy == 2) {
            // Mixed-radix custom base ladder
            int b1 = max(6, maxTbits / 4 + (int)(rng(5)) - 2);
            int b2 = max(10, maxTbits / 3 + (int)(rng(5)) - 2);
            int b3 = max(14, maxTbits / 2 + (int)(rng(5)) - 2);
            wantBits = {1, 2, 4, 6, 8, b1, b1 + 2, b2, b2 + 2, b3, 12, 16, 20, 24};
        } else {
            wantBits = {1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 26, 29, 32};
        }

        for (int step = 0; step < targetInit && !U.empty(); step++) {
            rebuildS1();
            // Always take free 1-op targets!
            bool tookT = false;
            for (u64 t : U) if (inS1(t)) { addVal(t); tookT = true; break; }
            if (tookT) continue;

            // Check if any high-weight structural hub is directly in S1!
            u64 bestW = 0; double bestSc = -1e18;
            int wBit = wantBits[step % wantBits.size()];
            // Count current bit occupancy
            int bitOcc[65] = {};
            for (u64 v : V) bitOcc[bitLen(v)]++;

            // Evaluate S1 candidates (cap scan if huge)
            size_t stride = S1.size() > 6000 ? S1.size() / 6000 : 1;
            for (size_t i = rng(stride); i < S1.size(); i += stride) {
                u64 w = S1[i];
                int bl = bitLen(w);
                double sc = 0.0;
                // Reward hitting desired empty bit band
                int distB = abs(bl - wBit);
                sc += 6.0 / (1.0 + distB) - 1.5 * bitOcc[bl];
                // Reward divisibility of targets
                auto dit = divScore.find(w);
                if (dit != divScore.end()) sc += 1.5 * dit->second;
                // Reward hitting a structural hub directly or approaching it
                if (sa.hubSet.count(w)) sc += (cfg.strategy == 1 ? 35.0 : 18.0);
                if (cfg.strategy == 1 && !sa.hubs.empty()) {
                    // approach top 3 hidden bases
                    for (size_t hi = 0; hi < min<size_t>(3, sa.hubs.size()); hi++) {
                        u64 H = sa.hubs[hi].val;
                        if (H > w && H % w == 0) sc += 10.0;
                        else if (bl >= 4 && H > w) {
                            u64 r = H % w; r = min(r, w - r);
                            if (r < (1ULL << 8)) sc += 6.0;
                        }
                    }
                }
                // Reward w=1 early (super versatile!)
                if (w == 1 && step <= 3) sc += 8.0;
                // Avoid exact frontier values on anti-frontier lineages
                sc *= antiMul(w);
                sc += cfg.noise * 4.0 * rng.u();
                if (sc > bestSc) { bestSc = sc; bestW = w; }
            }
            if (!bestW) break;
            addVal(bestW);
        }
    }

    struct Plan {
        u64 target = 0;
        int cost = 99;
        vector<u64> vals; // new non-V values in valid order (excluding target; target appended at end)
        double bonus = 0.0;
    };

    // Fast exact 2-op check for all targets in U
    vector<Plan> find2OpPlans() {
        vector<Plan> out;
        for (u64 t : U) {
            for (u64 v : V) {
                invOps(t, v, L, [&](u64 w, int) {
                    if (w != t && inS1(w)) {
                        Plan pl; pl.target = t; pl.cost = 2; pl.vals = {w};
                        out.push_back(move(pl));
                    }
                });
                if (out.size() > 400) return out;
            }
        }
        return out;
    }

    // Fast exact 3-op check for all targets in U + vote count per shared S1 bridge
    void find3OpPlans(vector<Plan>& plans, unordered_map<u64, int>& bridgeVotes) {
        plans.clear(); bridgeVotes.clear();
        const size_t ns1 = S1.size();
        const size_t nv = V.size();
        for (u64 t : U) {
            unordered_set<u64> seenW;
            int foundForT = 0;
            // (3a) t = w1 +- w2 (w1, w2 in S1)
            size_t step = ns1 > 12000 ? ns1 / 12000 : 1;
            for (size_t i = 0; i < ns1 && foundForT < 16; i += step) {
                u64 w1 = S1[i];
                if (w1 < t) {
                    u64 w2 = t - w1;
                    if (w2 >= w1 && inS1(w2)) {
                        plans.push_back({t, 3, {w1, w2}, 0.0});
                        seenW.insert(w1); seenW.insert(w2); foundForT++;
                    }
                }
                if (w1 <= L - t) {
                    u64 w2 = t + w1;
                    if (inS1(w2)) {
                        plans.push_back({t, 3, {w1, w2}, 0.0});
                        seenW.insert(w1); seenW.insert(w2); foundForT++;
                    }
                }
                if (w1 > 1 && (u128)w1 * w1 <= t && t % w1 == 0) {
                    u64 w2 = t / w1;
                    if (inS1(w2)) {
                        plans.push_back({t, 3, {w1, w2}, 0.0});
                        seenW.insert(w1); seenW.insert(w2); foundForT++;
                    }
                }
            }
            // (3b) t = (w1 op v1) op v2 -> y = invOp(t, v2), w1 = invOp(y, v1) in S1
            for (size_t i = 0; i < nv && foundForT < 24; i++) {
                invOps(t, V[i], L, [&](u64 y, int) {
                    if (y == t || inV(y) || inS1(y) || foundForT >= 24) return;
                    for (size_t j = 0; j < nv; j++) {
                        bool hit = false;
                        invOps(y, V[j], L, [&](u64 w1, int) {
                            if (!hit && w1 != y && w1 != t && inS1(w1)) {
                                plans.push_back({t, 3, {w1, y}, 0.0});
                                seenW.insert(w1); foundForT++; hit = true;
                            }
                        });
                        if (hit) break;
                    }
                });
            }
            for (u64 w : seenW) bridgeVotes[w]++;
        }
    }

    // Score a candidate S1 value w by how many unsolved targets it helps + bit reduction
    // Also discovers exact 4-op & 5-op near-product plans `t = A * B +- R` and Horner plans!
    struct HubVoteResult {
        vector<Plan> exact4;
        vector<Plan> exact5;
        unordered_map<u64, double> hubScore;
        unordered_map<u64, int> hubTargetCount;
        unordered_map<u64, int> sharedExactBridge; // w in S1 appearing in exact 4/5 plans of >=2 targets
    };

    void runMultiTargetHubScan(HubVoteResult& res, const vector<double>& curBits) {
        res.exact4.clear(); res.exact5.clear();
        res.hubScore.clear(); res.hubTargetCount.clear(); res.sharedExactBridge.clear();
        const size_t nd = D.size();
        const size_t nv = V.size();
        if (nd < 4) return;

        // Track quotient collisions across all targets: hash(round(t / w)) -> list of (target_idx, w)
        struct QEntry { u64 q; int ti; u64 w; };
        vector<QEntry> qlist;
        qlist.reserve(U.size() * 64);

        // Include top unsolved structural hubs as virtual targets with lower weight!
        vector<pair<u64, double>> goals;
        for (size_t ti = 0; ti < U.size(); ti++) goals.push_back({U[ti], 1.0});
        for (size_t hi = 0; hi < min<size_t>(10, sa.hubs.size()); hi++) {
            u64 H = sa.hubs[hi].val;
            if (!inV(H) && bitLen(H) >= 12) {
                if (inS1(H)) {
                    res.hubScore[H] += sa.hubs[hi].weight * (cfg.strategy == 1 ? 3.0 : 1.2);
                    res.hubTargetCount[H] += 3;
                } else {
                    goals.push_back({H, cfg.strategy == 1 ? 0.9 : 0.45});
                }
            }
        }

        // Helper to verify & record a near-product plan t = A*B +- R
        auto tryRecordProdPlan = [&](u64 t, u64 A, u64 B, u64 Pval, u64 R, bool isRealTarget, unordered_set<u64>& bridgeT) {
            if (!isRealTarget) return;
            vector<u64> plan;
            if (!inV(A)) plan.push_back(A);
            if (!inV(B) && B != A) plan.push_back(B);
            if (R == 0) {
                // t = A * B directly!
                int cost = (int)plan.size() + 1;
                if (cost <= 4) res.exact4.push_back({t, cost, plan, 0.0});
                else if (cost == 5) res.exact5.push_back({t, cost, plan, 0.0});
                for (u64 x : plan) if (inS1(x)) bridgeT.insert(x);
                return;
            }
            if (Pval == t) return;
            if (!inV(Pval)) plan.push_back(Pval);
            if (inV(R) || R == A || R == B) {
                int cost = (int)plan.size() + 1;
                if (cost <= 4) res.exact4.push_back({t, cost, plan, 0.0});
                else if (cost == 5) res.exact5.push_back({t, cost, plan, 0.0});
                for (u64 x : plan) if (inS1(x)) bridgeT.insert(x);
                return;
            }
            if (inS1(R)) {
                plan.push_back(R);
                int cost = (int)plan.size() + 1;
                if (cost <= 4) res.exact4.push_back({t, cost, plan, 0.0});
                else if (cost == 5) res.exact5.push_back({t, cost, plan, 0.0});
                for (u64 x : plan) if (inS1(x)) bridgeT.insert(x);
                return;
            }
            // Check 1-op from {A, B} + V -> R
            if ((int)plan.size() + 2 <= 4) {
                u64 w = findS2Parent(R);
                if (w) {
                    if (w != A && w != B) plan.push_back(w);
                    plan.push_back(R);
                    int cost = (int)plan.size() + 1;
                    if (cost <= 4) res.exact4.push_back({t, cost, plan, 0.0});
                    else if (cost == 5) res.exact5.push_back({t, cost, plan, 0.0});
                    for (u64 x : plan) if (inS1(x)) bridgeT.insert(x);
                }
            }
        };

        for (size_t gi = 0; gi < goals.size(); gi++) {
            u64 t = goals[gi].first;
            double gw = goals[gi].second;
            bool isRealT = gi < U.size();
            double baseB = isRealT ? curBits[gi] : log2d(t);
            unordered_set<u64> votedT;
            unordered_set<u64> bridgeT;

            auto vote = [&](u64 w, double gain) {
                if (gain <= 0.1 || !inS1(w)) return;
                // Middle-layer bit preference
                int bl = bitLen(w);
                double bm = 1.0;
                if (bl >= 14 && bl <= maxTbits - 10) bm = 1.0 + 0.35 * cfg.midBias;
                double val = gain * gw * bm * antiMul(w);
                res.hubScore[w] += val;
                if (isRealT && votedT.insert(w).second) res.hubTargetCount[w]++;
            };

            // 1) Nearest additive in D to t and |t +- v|
            {
                size_t pos = nearD.lb(t);
                auto chkAdd = [&](u64 w) {
                    if (w == t || !inS1(w)) return;
                    u64 r = w > t ? w - t : t - w;
                    double gb = baseB - log2d(r);
                    if (gb > 1.0) vote(w, gb * 0.9);
                    // Check exact 3/4-op: r in S1 or S2
                    if (isRealT && inS1(r)) res.exact4.push_back({t, 3, {w, r}, 0.0});
                };
                if (pos < nd) chkAdd(D[pos]);
                if (pos > 0) chkAdd(D[pos - 1]);
            }

            // 2) V * D near-products: for each v in V, w ≈ t / v in D
            for (size_t i = 0; i < nv; i++) {
                u64 v = V[i];
                if (v < 2) continue;
                u64 q = t / v;
                if (q < 2) break;
                size_t j = nearD.lb(q);
                u64 Lv = L / v;
                for (int d = -2; d <= 2; d++) {
                    if ((ll)j + d < 0 || j + d >= nd) continue;
                    u64 w = D[j + d];
                    if (w < 2 || w > Lv) continue;
                    u64 Pval = w * v;
                    u64 R = Pval > t ? Pval - t : t - Pval;
                    tryRecordProdPlan(t, v, w, Pval, R, isRealT, bridgeT);
                    double rb = log2d(R) + 1.5;
                    if (inS1(w) && baseB - rb > 1.0) {
                        vote(w, (baseB - rb) * 1.15);
                    }
                }
                // Also exact divisor check on t +- v!
                if (isRealT && v < (1ULL << 26)) {
                    // Check if any V or small S1 divides t +- v? Done via nearD below.
                }
            }

            // 3) D * D two-pointer near-product scan (fast, adapted from deep_inc.h!)
            //    Finds the closest A * B ≈ t across ALL A, B in D!
            {
                u64 rt = (u64)sqrtl((long double)t) + 2;
                size_t lo = nearD.lb(2);
                size_t hi = min(nearD.lb(rt), nd);
                if (lo < hi) {
                    struct CandProd { u64 R, P, A, B; };
                    vector<CandProd> bestP;
                    bestP.reserve(64);
                    // Sample stride if hi - lo is huge (keeps scan < 0.25 ms per target!)
                    size_t span = hi - lo;
                    size_t stride = span > 2500 ? span / 2500 : 1;
                    size_t j = min(nearD.lb(t / D[lo] + 1), nd - 1);
                    u64 worstKeep = ~0ULL;
                    for (size_t i = lo; i < hi; i += stride) {
                        u64 B = D[i];
                        u64 q = t / B;
                        while (j > 0 && D[j] > q) j--;
                        auto testA = [&](u64 A) {
                            if (A < 2 || A > L / B) return;
                            u64 Pval = A * B;
                            u64 R = Pval > t ? Pval - t : t - Pval;
                            // Instant exact hit check!
                            if (R == 0 || inV(R) || inS1(R)) {
                                tryRecordProdPlan(t, A, B, Pval, R, isRealT, bridgeT);
                            }
                            if (bestP.size() < 24 || R < worstKeep) {
                                bestP.push_back({R, Pval, A, B});
                                if (bestP.size() >= 48) {
                                    nth_element(bestP.begin(), bestP.begin() + 24, bestP.end(),
                                                [](const CandProd& x, const CandProd& y) { return x.R < y.R; });
                                    bestP.resize(24);
                                    worstKeep = 0;
                                    for (auto& c : bestP) worstKeep = max(worstKeep, c.R);
                                }
                            }
                        };
                        if (D[j] <= q && D[j] >= 2) testA(D[j]);
                        if (j + 1 < nd && D[j + 1] <= L / B) testA(D[j + 1]);
                    }
                    if (bestP.size() > 24) {
                        nth_element(bestP.begin(), bestP.begin() + 24, bestP.end(),
                                    [](const CandProd& x, const CandProd& y) { return x.R < y.R; });
                        bestP.resize(24);
                    }
                    for (auto& c : bestP) {
                        tryRecordProdPlan(t, c.A, c.B, c.P, c.R, isRealT, bridgeT);
                        double rb = log2d(c.R) + 3.0;
                        double gb = baseB - rb;
                        if (gb > 1.5) {
                            if (inS1(c.A)) vote(c.A, gb * 0.85);
                            if (inS1(c.B)) vote(c.B, gb * 0.85);
                        }
                    }
                }
            }

            // 4) Collect quotients for cross-target quotient collision bonus!
            if (isRealT && S1.size() >= 10) {
                // Sample 48 mid-scale values from S1 (bits 10..28)
                size_t lo = nearD.lb(1ULL << 10);
                size_t hi = nearD.lb(min(L, 1ULL << 28));
                if (hi > lo) {
                    size_t step = max<size_t>(1, (hi - lo) / 48);
                    for (size_t i = lo; i < hi; i += step) {
                        u64 w = D[i];
                        if (!inS1(w) || w >= t) continue;
                        u64 q = (t + w / 2) / w;
                        if (q >= 4) qlist.push_back({q, (int)gi, w});
                    }
                }
            }

            for (u64 w : bridgeT) res.sharedExactBridge[w]++;
        }

        // 5) Cross-Target Quotient-Collision Detection!
        //    If t1 / w1 ≈ t2 / w2 (same quotient Q within tiny delta!), w1 and w2 unlock a SHARED middle-layer hub Q!
        if (qlist.size() >= 4) {
            sort(qlist.begin(), qlist.end(), [](const QEntry& a, const QEntry& b) { return a.q < b.q; });
            for (size_t i = 0; i + 1 < qlist.size(); i++) {
                if (qlist[i].ti == qlist[i + 1].ti) continue;
                u64 dq = qlist[i + 1].q - qlist[i].q;
                if (dq == 0 || (dq < (1ULL << 14) && qlist[i].q >= (1ULL << 20))) {
                    double bonus = (dq == 0 ? 18.0 : max(2.0, 14.0 - log2d(dq))) * 0.6;
                    res.hubScore[qlist[i].w] += bonus * antiMul(qlist[i].w);
                    res.hubScore[qlist[i + 1].w] += bonus * antiMul(qlist[i + 1].w);
                    if (qlist[i].w == qlist[i + 1].w) res.hubTargetCount[qlist[i].w]++;
                }
            }
        }

        // 6) Target-pair difference bridges: w in S1 near |t_j - t_i|
        for (size_t i = 0; i < U.size(); i++) {
            for (size_t j = i + 1; j < U.size(); j++) {
                u64 diff = U[j] - U[i];
                if (inS1(diff)) {
                    res.hubScore[diff] += 40.0 * antiMul(diff);
                    res.hubTargetCount[diff] += 2;
                } else {
                    size_t pos = nearD.lb(diff);
                    auto chk = [&](u64 w) {
                        if (!inS1(w)) return;
                        u64 rem = w > diff ? w - diff : diff - w;
                        double gb = log2d(diff) - log2d(rem);
                        if (gb > 8.0) {
                            res.hubScore[w] += gb * 0.6 * antiMul(w);
                        }
                    };
                    if (pos < nd) chk(D[pos]);
                    if (pos > 0) chk(D[pos - 1]);
                }
            }
        }
    }

    // Main synthesis loop: returns full valid derivable value set V (non-starts in Vord)
    bool synthesize() {
        buildInitCore();
        int maxSteps = 440; // stay safely below MV=512

        for (int iter = 0; iter < maxSteps && !U.empty() && (int)V.size() < 470; iter++) {
            rebuildS1();

            // TIER 1: Exact 1-op targets — ALWAYS FREE!
            bool any1 = false;
            vector<u64> uCopy = U;
            for (u64 t : uCopy) {
                if (inS1(t)) { addVal(t); any1 = true; }
            }
            if (any1) continue;

            // TIER 2: Exact 2-op targets
            auto p2 = find2OpPlans();
            if (!p2.empty()) {
                // Score 2-op plans: prefer shared w that helps multiple targets or hits a hub!
                unordered_map<u64, int> wCnt;
                for (auto& pl : p2) wCnt[pl.vals[0]]++;
                int bi = 0; double bs = -1e18;
                for (size_t i = 0; i < p2.size(); i++) {
                    u64 w = p2[i].vals[0];
                    double sc = 10.0 * wCnt[w] + (sa.hubSet.count(w) ? 8.0 : 0.0)
                                + 0.2 * bitLen(p2[i].target) + cfg.noise * 2.0 * rng.u();
                    sc *= antiMul(w);
                    if (sc > bs) { bs = sc; bi = (int)i; }
                }
                addVal(p2[bi].vals[0]);
                addVal(p2[bi].target);
                continue;
            }

            // TIER 3: Exact 3-op targets + shared bridge check
            vector<Plan> p3; unordered_map<u64, int> b3;
            find3OpPlans(p3, b3);
            if (!p3.empty()) {
                // First: is there a SHARED bridge w in S1 serving >= 2 targets in 3 ops?
                u64 bestB = 0; int bestBC = 1;
                for (auto& kv : b3) {
                    if (kv.second > bestBC) { bestBC = kv.second; bestB = kv.first; }
                }
                if (bestB && bestBC >= 2) {
                    addVal(bestB);
                    continue;
                }
                // Otherwise commit best 3-op target if core is warm enough (or few targets left)
                if ((int)V.size() >= cfg.coreMin || U.size() <= 4 || maxTbits <= 25) {
                    int bi = 0; double bs = -1e18;
                    for (size_t i = 0; i < p3.size(); i++) {
                        double sc = 0.25 * bitLen(p3[i].target) + cfg.noise * 3.0 * rng.u();
                        for (u64 x : p3[i].vals) {
                            if (sa.hubSet.count(x)) sc += 6.0;
                            sc += 1.0 * antiMul(x);
                        }
                        if (sc > bs) { bs = sc; bi = (int)i; }
                    }
                    for (u64 x : p3[bi].vals) addVal(x);
                    addVal(p3[bi].target);
                    continue;
                }
            }

            // TIER 4: Multi-Target High-Value Middle-Layer Hub Scan + 4/5-op exact plans!
            vector<double> curBits(U.size());
            for (size_t i = 0; i < U.size(); i++) curBits[i] = baseResBits(U[i]);

            HubVoteResult hv;
            runMultiTargetHubScan(hv, curBits);

            // Check for shared exact-plan bridge serving >= 2 targets!
            u64 bestExactBridge = 0; int bestEBC = 1;
            for (auto& kv : hv.sharedExactBridge) {
                if (kv.second > bestEBC && inS1(kv.first)) { bestEBC = kv.second; bestExactBridge = kv.first; }
            }
            if (bestExactBridge && bestEBC >= 2) {
                addVal(bestExactBridge);
                continue;
            }

            // Check if we have a 4-op exact plan and core is warm
            if (!hv.exact4.empty() && ((int)V.size() >= cfg.coreMin4 || U.size() <= 6)) {
                int bi = 0; double bs = -1e18;
                for (size_t i = 0; i < hv.exact4.size(); i++) {
                    auto& pl = hv.exact4[i];
                    double sc = -4.0 * pl.cost + 0.15 * bitLen(pl.target) + cfg.noise * 2.5 * rng.u();
                    for (u64 x : pl.vals) {
                        auto it = hv.hubScore.find(x);
                        if (it != hv.hubScore.end()) sc += 0.25 * it->second;
                        if (hv.hubTargetCount.count(x)) sc += 3.0 * hv.hubTargetCount[x];
                    }
                    if (sc > bs) { bs = sc; bi = (int)i; }
                }
                bool ok = true;
                for (u64 x : hv.exact4[bi].vals) {
                    if (!inV(x)) {
                        if (!derivableFromV(x)) { ok = false; break; }
                        addVal(x);
                    }
                }
                if (ok && derivableFromV(hv.exact4[bi].target)) {
                    addVal(hv.exact4[bi].target);
                    continue;
                }
            }

            // Find the single highest-scoring SHARED HIGH-VALUE MIDDLE-LAYER HUB w* in S1!
            u64 bestHub = 0; double bestHubSc = -1e18; int bestHubCnt = 0;
            for (auto& kv : hv.hubScore) {
                u64 w = kv.first;
                if (!inS1(w)) continue;
                int tc = hv.hubTargetCount.count(w) ? hv.hubTargetCount[w] : 1;
                double sc = kv.second * pow((double)max(1, tc), cfg.sharePow - 1.0);
                sc *= (1.0 + cfg.noise * (rng.u() - 0.5));
                if (sc > bestHubSc) { bestHubSc = sc; bestHub = w; bestHubCnt = tc; }
            }

            // Decide: commit a 5-op exact target plan, OR grow the shared middle layer by adding bestHub!
            bool commit5 = !hv.exact5.empty() &&
                           (((int)V.size() >= cfg.coreMin5 && bestHubCnt < 3) || U.size() <= 4 || (int)V.size() >= 150);
            if (commit5) {
                int bi = 0; double bs = -1e18;
                for (size_t i = 0; i < hv.exact5.size(); i++) {
                    auto& pl = hv.exact5[i];
                    double sc = 0.1 * bitLen(pl.target) + cfg.noise * 2.0 * rng.u();
                    for (u64 x : pl.vals) {
                        auto it = hv.hubScore.find(x);
                        if (it != hv.hubScore.end()) sc += 0.2 * it->second;
                    }
                    if (sc > bs) { bs = sc; bi = (int)i; }
                }
                bool ok = true;
                for (u64 x : hv.exact5[bi].vals) {
                    if (!inV(x)) {
                        if (!derivableFromV(x)) { ok = false; break; }
                        addVal(x);
                    }
                }
                if (ok && derivableFromV(hv.exact5[bi].target)) {
                    addVal(hv.exact5[bi].target);
                    continue;
                }
            }

            if (bestHub) {
                addVal(bestHub);
                continue;
            }

            // Fallback: pick any S1 value that reduces min distance to the smallest unsolved target
            u64 t0 = U[0];
            size_t pos = nearD.lb(t0);
            u64 pick = 0;
            if (pos < D.size() && inS1(D[pos])) pick = D[pos];
            else if (pos > 0 && inS1(D[pos - 1])) pick = D[pos - 1];
            else if (!S1.empty()) pick = S1[rng(S1.size())];
            if (!pick) break;
            addVal(pick);
        }

        // If any target still unsolved (rare fallback), finish via binary/radix decomposition from 1 & 2
        if (!U.empty()) {
            // Ensure 1 and 2 exist
            if (!inV(1)) addVal(1);
            if (!inV(2) && 2 <= L && derivableFromV(2)) addVal(2);
            // Finish each remaining target by greedy binary/base-V reduction
            for (u64 t : vector<u64>(U)) {
                if (inV(t)) continue;
                // Find closest smaller or larger value in V, recursively build diff by doubling
                u64 cur = t;
                vector<u64> chain;
                // build binary chain for cur if needed
                auto buildBinary = [&](u64 x) {
                    vector<u64> seq;
                    u64 y = x;
                    while (y > 0 && !inV(y)) {
                        seq.push_back(y);
                        if (y & 1) y = y - 1;
                        else y = y / 2;
                    }
                    for (int k = (int)seq.size() - 1; k >= 0; k--) {
                        if ((int)V.size() >= 490) break;
                        addVal(seq[k]);
                    }
                };
                // Find closest v in V
                auto it = lower_bound(V.begin(), V.end(), t);
                u64 bestDiff = t;
                if (it != V.end() && *it - t < bestDiff) bestDiff = *it - t;
                if (it != V.begin() && t - *prev(it) < bestDiff) bestDiff = t - *prev(it);
                buildBinary(bestDiff);
                if (derivableFromV(t) && (int)V.size() < 495) addVal(t);
            }
        }
        return U.empty();
    }
};

// ============================================================================
// Driver: Run multi-lineage HubSynth + Prune + Crossover + Schedule + Optional GC Polish
// ============================================================================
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

static map<string, vector<Ins>> loadSubmission(const string& path) {
    ifstream f(path); string line; map<string, vector<Ins>> out; getline(f, line);
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(',');
        string id = line.substr(0, c1);
        vector<Ins> prog;
        size_t p = c1 + 1;
        while ((p = line.find('[', p)) != string::npos) {
            if (p + 1 < line.size() && line[p + 1] == '[') { p++; continue; }
            size_t q = line.find(']', p);
            if (q == string::npos) break;
            string tok = line.substr(p + 1, q - p - 1);
            char op = 0;
            for (char c : tok) if (c == '+' || c == '-' || c == '*' || c == '/') { op = c; break; }
            if (op) {
                vector<int> nums; int cur = 0; bool in = false;
                for (char c : tok) {
                    if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in = true; }
                    else if (in) { nums.push_back(cur); cur = 0; in = false; }
                }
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
    int hit = 0;
    for (u64 v : A) if (B.count(v)) hit++;
    return (double)hit / (double)A.size();
}

int main(int argc, char** argv) {
    string puzPath, subPath, idsPath, outPath;
    int threads = 3, lineages = 6, crossTop = 3;
    double polishSecs = 0.0, schedSecs = 2.0, repairSecs = 8.0, shi = 1.0, slo = 0.01, rb = 0.5;
    u64 seedBase = 100;
    bool hybridFrontier = true;

    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--sub") subPath = nx();
        else if (a == "--ids") idsPath = nx();
        else if (a == "--out") outPath = nx();
        else if (a == "--threads") threads = stoi(nx());
        else if (a == "--lineages") lineages = stoi(nx());
        else if (a == "--polish") polishSecs = stod(nx());
        else if (a == "--sched") schedSecs = stod(nx());
        else if (a == "--repair") repairSecs = stod(nx());
        else if (a == "--shi") shi = stod(nx());
        else if (a == "--slo") slo = stod(nx());
        else if (a == "--rb") rb = stod(nx());
        else if (a == "--seed") seedBase = stoull(nx());
        else if (a == "--no-hybrid") hybridFrontier = false;
    }
    threads = max(1, min(threads, 3)); // HARD CAP <= 3 threads!

    auto P = loadPuzzles(puzPath);
    auto SUB = loadSubmission(subPath);
    vector<string> ids;
    if (!idsPath.empty()) {
        ifstream f(idsPath); string s;
        while (f >> s) if (P.count(s)) ids.push_back(s);
    } else {
        for (auto& kv : P) ids.push_back(kv.first);
    }

    tscHz();
    FILE* fo = outPath.empty() ? nullptr : fopen(outPath.c_str(), "a");
    atomic<int> nextIdx(0);
    mutex mtx;
    int totBeat = 0, totSaved = 0, totNewLinWins = 0;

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
            StructAnalysis sa;
            sa.analyze(p);

            struct Lin {
                int len = 9999;
                double ov = 1.0;
                vector<u64> vals;
                string tag;
            };
            vector<Lin> pool;

            // Generate diverse fresh lineages with varying strategies & core depths
            for (int li = 0; li < lineages; li++) {
                SynthParams sp;
                sp.seed = seedBase * 10007ULL + idx * 131ULL + li * 17ULL + 3;
                sp.strategy = li % 4;
                // Sweep coreMin / antiFrontier across lineages for maximum structural diversity!
                int m = li % 6;
                if (m == 0)      { sp.coreMin = 20; sp.coreMin4 = 40; sp.coreMin5 = 70; sp.initSteps = 12; sp.antiFrontier = 0.70; sp.midBias = 1.2; sp.sharePow = 1.8; }
                else if (m == 1) { sp.coreMin = 35; sp.coreMin4 = 60; sp.coreMin5 = 95; sp.initSteps = 18; sp.antiFrontier = 0.85; sp.midBias = 1.6; sp.sharePow = 2.0; }
                else if (m == 2) { sp.coreMin = 14; sp.coreMin4 = 28; sp.coreMin5 = 55; sp.initSteps = 8;  sp.antiFrontier = 0.60; sp.midBias = 0.8; sp.sharePow = 1.5; }
                else if (m == 3) { sp.coreMin = 45; sp.coreMin4 = 75; sp.coreMin5 = 110;sp.initSteps = 22; sp.antiFrontier = 0.90; sp.midBias = 2.0; sp.sharePow = 2.2; }
                else if (m == 4) { sp.coreMin = 28; sp.coreMin4 = 50; sp.coreMin5 = 80; sp.initSteps = 15; sp.antiFrontier = 0.0;  sp.midBias = 1.4; sp.sharePow = 1.7; }
                else             { sp.coreMin = 55; sp.coreMin4 = 85; sp.coreMin5 = 120;sp.initSteps = 26; sp.antiFrontier = 0.80; sp.midBias = 1.8; sp.sharePow = 1.9; }
                sp.noise = 0.08 + 0.06 * (li % 4);

                HubSynth hs(p, sa, fInter, sp);
                if (!hs.synthesize()) continue;

                // Prune multiple times in Engine to get minimum subset
                unique_ptr<GC> eng(new GC(p, sp.seed + 999));
                if (!eng->loadSet(hs.Vord)) continue;
                int bestP = eng->cost();
                vector<u64> bestS = eng->curSetOrdered();
                for (int r = 0; r < 6; r++) {
                    eng->loadSet(hs.Vord);
                    eng->pruneAll(-1);
                    if (eng->cost() < bestP) { bestP = eng->cost(); bestS = eng->curSetOrdered(); }
                }
                double ov = calcOverlap(bestS, fvals);
                pool.push_back({bestP, ov, move(bestS), "S" + to_string(sp.strategy) + "m" + to_string(m)});
            }

            sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });

            // Multi-lineage UNION-PRUNE CROSSOVER among top fresh lineages (still <50% overlap!)
            vector<Lin> xpool;
            int nTake = min((int)pool.size(), crossTop);
            for (int i = 0; i < nTake; i++) {
                for (int j = i + 1; j < nTake; j++) {
                    vector<u64> uni = pool[i].vals;
                    unordered_set<u64> seen(uni.begin(), uni.end());
                    for (u64 v : pool[j].vals) if (!seen.count(v)) { seen.insert(v); uni.push_back(v); }
                    if ((int)uni.size() >= MV - 16) continue;
                    unique_ptr<GC> eng(new GC(p, seedBase + i * 37 + j * 101 + idx));
                    int bestP = 9999; vector<u64> bestS;
                    for (int r = 0; r < 10; r++) {
                        if (!eng->loadSet(uni)) break;
                        eng->pruneAll(-1);
                        if (eng->cost() < bestP) { bestP = eng->cost(); bestS = eng->curSetOrdered(); }
                    }
                    if (bestP < 9999) {
                        xpool.push_back({bestP, calcOverlap(bestS, fvals), move(bestS), "X(" + pool[i].tag + "+" + pool[j].tag + ")"});
                    }
                }
            }
            for (auto& x : xpool) pool.push_back(move(x));

            // Optional: Hybrid New-Lineage x Frontier Union-Prune (transplants whole shared subgraphs!)
            if (hybridFrontier && !pool.empty()) {
                sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });
                for (int i = 0; i < min(2, (int)pool.size()); i++) {
                    vector<u64> uni = pool[i].vals;
                    unordered_set<u64> seen(uni.begin(), uni.end());
                    for (u64 v : fvalsVec) if (!seen.count(v)) { seen.insert(v); uni.push_back(v); }
                    if ((int)uni.size() >= MV - 16) continue;
                    unique_ptr<GC> eng(new GC(p, seedBase + 55555 + i * 97 + idx));
                    int bestP = 9999; vector<u64> bestS;
                    for (int r = 0; r < 12; r++) {
                        if (!eng->loadSet(uni)) break;
                        eng->pruneAll(-1);
                        if (eng->cost() < bestP) { bestP = eng->cost(); bestS = eng->curSetOrdered(); }
                    }
                    if (bestP < 9999) {
                        pool.push_back({bestP, calcOverlap(bestS, fvals), move(bestS), "HYB(" + pool[i].tag + ")"});
                    }
                }
            }

            sort(pool.begin(), pool.end(), [](const Lin& a, const Lin& b) { return a.len < b.len; });

            // Pick best pure new-lineage (< 0.50 overlap) and overall best
            int bestRawNew = 9999; double bestRawNewOv = 1.0; int bestRawNewIdx = -1;
            for (size_t i = 0; i < pool.size(); i++) {
                if (pool[i].ov < 0.50) { bestRawNew = pool[i].len; bestRawNewOv = pool[i].ov; bestRawNewIdx = (int)i; break; }
            }

            // Polish top candidate(s) with GC slow-cooling if polishSecs > 0
            int bestValidLen = flen;
            double bestValidOv = 1.0;
            vector<Ins> bestValidProg;
            string bestWinTag = "-";

            auto trySchedAndPolish = [&](const Lin& cand, double pSecs) {
                unique_ptr<GC> w(new GC(p, seedBase * 7919ULL + idx * 997ULL + cand.len * 13ULL));
                w->shi = shi; w->slo = slo; w->cycT = max(5.0, pSecs); w->rbShare = rb;
                w->oDeep = 1; w->oH = 1; w->oM = 200; w->shrShare = 0.04; w->oRmCap = 9;
                w->cap = 3; w->rbUpP = 0.1; w->repSecs = repairSecs;
                if (!w->loadSet(cand.vals)) return;
                if (pSecs > 0.0) {
                    w->runGC(pSecs);
                    w->finish(repairSecs);
                    if (w->shrBest < w->best && !w->shrProg.empty()) {
                        w->best = w->shrBest; w->bestProg = w->shrProg; w->bestSet = w->shrSet;
                    }
                }
                // Check if we have a shorter valid program (or schedule current set)
                vector<Ins> out = w->bestProg;
                if (out.empty() || validateProg(p, out) != (int)out.size()) {
                    out.clear();
                    int curC = w->cost();
                    if (curC < bestValidLen) {
                        bool ok = w->place(out, schedSecs, 1 << 30);
                        if (!ok && repairSecs > 0.0) {
                            Repair rep(*w);
                            ok = rep.run(out, repairSecs, 1.0);
                        }
                        if (!ok) out.clear();
                    }
                }
                if (!out.empty()) {
                    int vlen = validateProg(p, out);
                    if (vlen > 0 && vlen < bestValidLen) {
                        auto ov = calcOverlap(progValues(p, out), fvals);
                        bestValidLen = vlen; bestValidProg = move(out); bestValidOv = ov; bestWinTag = cand.tag;
                    }
                }
            };

            // Schedule/polish top candidates: always include best overall + best pure <50% overlap!
            vector<int> toPolish;
            if (!pool.empty()) toPolish.push_back(0);
            if (bestRawNewIdx > 0) toPolish.push_back(bestRawNewIdx);
            // Also try a second distinct <50% overlap lineage if polishSecs > 0
            if (polishSecs > 0.0) {
                for (size_t i = 0; i < pool.size() && toPolish.size() < 3; i++) {
                    if (pool[i].ov < 0.50 && find(toPolish.begin(), toPolish.end(), (int)i) == toPolish.end()) {
                        toPolish.push_back((int)i);
                    }
                }
            }
            double perCandPolish = toPolish.empty() ? 0.0 : polishSecs / (double)toPolish.size();
            for (int ci : toPolish) {
                trySchedAndPolish(pool[ci], perCandPolish);
            }

            double el = nowSec() - t0;
            lock_guard<mutex> g(mtx);
            int topRaw = pool.empty() ? 9999 : pool[0].len;
            double topOv = pool.empty() ? 1.0 : pool[0].ov;
            string topTag = pool.empty() ? "-" : pool[0].tag;
            bool beat = !bestValidProg.empty() && bestValidLen < flen;
            if (beat) {
                totBeat++; totSaved += (flen - bestValidLen);
                if (bestValidOv < 0.50) totNewLinWins++;
                if (fo) {
                    fprintf(fo, "R %s %d %d %.3f %s\n", pid.c_str(), flen, bestValidLen, bestValidOv, bestWinTag.c_str());
                    for (auto& I : bestValidProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                    fflush(fo);
                }
            }
            printf("%s front=%3d | rawBest=%3d(ov=%.2f,%s) rawNew=%3d(ov=%.2f) | final=%3d %s(ov=%.2f) | hubs=%zu %.1fs\n",
                   pid.c_str(), flen, topRaw, topOv, topTag.c_str(), bestRawNew, bestRawNewOv,
                   bestValidLen, beat ? "BEAT!" : "     ", bestValidOv, sa.hubs.size(), el);
            fflush(stdout);
        }
    };

    vector<thread> th;
    for (int i = 0; i < threads; i++) th.emplace_back(worker);
    for (auto& t : th) t.join();
    if (fo) fclose(fo);
    printf("SUMMARY puzzles=%zu beat=%d saved=%d newLineageWins=%d\n", ids.size(), totBeat, totSaved, totNewLinWins);
    return 0;
}
