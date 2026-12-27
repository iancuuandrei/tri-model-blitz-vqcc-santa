// PT-LLL v2: Adaptive Molten Parallel-Tempering Replica-Exchange + Number-Theoretic Macro-Moves +
//            CPU-AVX512 Multi-Target Joint Rebuild + Backward-Intersection Birthday Collisions +
//            Live Basin Union-Crossover + Mini-Polish Quenching + Register-Wall Smashing (C++20 + AVX-512)
// Strictly enforces: 48 registers, positive integers <= value_limit, a > b for '-', exact '/', all targets hit.

#include "walk.h"
#include "sched2.h"
#include "repair.h"

// ==================== 1. NUMBER-THEORETIC PRE-ANALYZER (Pollard-Rho, LCM Hubs, CF/LLL-ACD) ====================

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
    for (int att = 0; att < 8; att++) {
        u64 c = 1 + rng(n - 1), y = 1 + rng(n - 1);
        u64 m = 128, g = 1, r = 1, q = 1, x = 0, ys = 0;
        auto f = [&](u64 v) { return (mulmod64(v, v, n) + c) % n; };
        int steps = 0;
        while (g == 1 && steps < 15000) {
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
    if (isPrime64(n) || depth > 16) { out.push_back(n); return; }
    u64 d = pollardBrent(n, rng);
    if (d == n) { out.push_back(n); return; }
    factorize64(d, out, rng, depth + 1);
    factorize64(n / d, out, rng, depth + 1);
}

static void lllReduce(vector<vector<__int128>>& B, double delta = 0.75) {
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
            double s = 0;
            for (int c = 0; c < m; c++) s += Bo[i][c] * Bo[i][c];
            Bn[i] = s;
        }
    };
    gs();
    int k = 1, it = 0;
    while (k < n && it++ < 600) {
        for (int j = k - 1; j >= 0; j--) {
            if (fabs(mu[k][j]) > 0.5) {
                ll q = llround(mu[k][j]);
                if (q != 0) {
                    for (int c = 0; c < m; c++) B[k][c] -= (__int128)q * B[j][c];
                    gs();
                }
            }
        }
        if (Bn[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * Bn[k - 1]) k++;
        else { swap(B[k], B[k - 1]); gs(); k = max(k - 1, 1); }
    }
}

struct NTBank {
    U64Set hubSet;
    vector<u64> topHubs;
    vector<pair<u64, vector<u64>>> divClusters;
    vector<pair<u64, vector<u64>>> acdClusters;
    vector<pair<u64, u64>> targetPairs;

    void build(const Puzzle& P, u64 seed) {
        Rng rng(seed ^ 0xCAFEBABE1234567ULL);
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

        // (A) Exact-division LCM product hubs P <= L, pairwise GCDs, target differences
        vector<u64> allDiffs;
        for (int i = 0; i < m; i++) {
            u64 ti = T[i];
            for (int j = i + 1; j < m; j++) {
                u64 tj = T[j];
                u64 g = std::gcd(ti, tj);
                if (g >= 16 && g < ti) addHub(g, 8.0 + log2((double)g));
                u64 d = tj - ti;
                if (d >= 2) {
                    if (d <= (1ULL << 22)) { addHub(d, 12.0); targetPairs.push_back({ti, tj}); }
                    else if (m <= 36) allDiffs.push_back(d);
                }
                u128 lcm = (u128)(ti / g) * tj;
                if (lcm <= L && lcm != tj) {
                    u64 P_hub = (u64)lcm;
                    vector<u64> divs;
                    for (u64 t : T) if (P_hub % t == 0) divs.push_back(t);
                    if (divs.size() >= 2) {
                        addHub(P_hub, 15.0 * divs.size());
                        for (u64 t : divs) addHub(P_hub / t, 6.0 * divs.size());
                        if (divs.size() >= 3) divClusters.push_back({P_hub, divs});
                        if (targetPairs.size() < 200) targetPairs.push_back({ti, tj});
                    }
                }
            }
        }
        if (allDiffs.size() > 1) {
            sort(allDiffs.begin(), allDiffs.end());
            size_t lim = min<size_t>(allDiffs.size(), 100);
            for (size_t i = 0; i < lim; i++)
                for (size_t j = i + 1; j < lim && j < i + 20; j++) {
                    u64 g = std::gcd(allDiffs[i], allDiffs[j]);
                    if (g >= 100 && g < allDiffs[i]) addHub(g, 6.0 + 0.5 * log2((double)g));
                }
        }

        // (B) CF + Multi-Target LLL-ACD hidden bases & small linear combinations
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
                    if (q1 >= 1 && p1 > q1) { u64 B = (a + q1 / 2) / q1; if (B >= 500) candB.insert(B); }
                }
            }
        }
        if (m >= 5) {
            for (int st : {0, max(0, m / 2 - 2), max(0, m - 5)}) {
                int k = min(5, m - st); if (k < 4) continue;
                u64 t0 = T[st], R = max<u64>(1, t0 / 10000ULL);
                vector<vector<__int128>> lat(k, vector<__int128>(k, 0));
                lat[0][0] = R;
                for (int i = 1; i < k; i++) { lat[0][i] = T[st + i]; lat[i][i] = -(__int128)t0; }
                lllReduce(lat);
                for (auto& row : lat) {
                    __int128 v0 = row[0] < 0 ? -row[0] : row[0];
                    u64 q0 = (u64)(v0 / R);
                    if (q0 >= 1 && q0 <= 100000ULL) { u64 B = (t0 + q0 / 2) / q0; if (B >= 500) candB.insert(B); }
                }
            }
            int k = min(6, m); u64 mv = T[m - 1], scale = 1000000000ULL;
            vector<vector<__int128>> lin(k, vector<__int128>(k + 1, 0));
            for (int i = 0; i < k; i++) { lin[i][i] = 1; lin[i][k] = ((__int128)T[m - k + i] * scale) / mv; }
            lllReduce(lin);
            for (auto& row : lin) {
                __int128 sum = 0; int l1 = 0;
                for (int i = 0; i < k; i++) { sum += row[i] * (__int128)T[m - k + i]; l1 += (int)llabs((ll)row[i]); }
                if (l1 >= 2 && l1 <= 10) {
                    __int128 ab = sum < 0 ? -sum : sum;
                    if (ab >= 2 && ab <= (__int128)L) addHub((u64)ab, 10.0);
                }
            }
        }
        vector<tuple<double, u64, vector<u64>>> goodB;
        for (u64 B : candB) {
            if (B > L) continue;
            vector<u64> expT; double gain = -log2((double)B);
            for (u64 t : T) {
                u64 q = (t + B / 2) / B;
                if (q >= 1 && q <= 10000ULL) {
                    u64 r = t > q * B ? t - q * B : q * B - t;
                    if (r <= max<u64>(256, B >> 7)) {
                        double g = log2((double)t) - log2((double)q) - log2((double)(2 * r + 1));
                        if (g > 4.0) { expT.push_back(t); gain += g; }
                    }
                }
            }
            if (expT.size() >= 2 && gain > 14.0) goodB.push_back({gain, B, expT});
        }
        sort(goodB.begin(), goodB.end(), [](auto& a, auto& b) { return get<0>(a) > get<0>(b); });
        for (size_t i = 0; i < goodB.size() && acdClusters.size() < 24; i++) {
            u64 B = get<1>(goodB[i]); auto& et = get<2>(goodB[i]);
            bool dup = false;
            for (auto& ac : acdClusters) if (B > ac.first ? B - ac.first <= max<u64>(4, ac.first / 1000) : ac.first - B <= max<u64>(4, ac.first / 1000)) { dup = true; break; }
            if (dup) continue;
            acdClusters.push_back({B, et});
            addHub(B, 20.0 + get<0>(goodB[i]) * 0.2);
            for (u64 t : et) {
                u64 q = (t + B / 2) / B;
                if (q >= 2 && (u128)q * B <= L) addHub(q * B, 14.0);
                if (q >= 2) addHub(q, 8.0);
            }
            for (size_t a = 0; a < et.size() && a < 4; a++)
                for (size_t b = a + 1; b < et.size() && b < 4; b++)
                    if (targetPairs.size() < 250) targetPairs.push_back({et[a], et[b]});
        }

        // (C) Fast Pollard-Rho Factorization of T_i +- r (r in {0, +-1, +-2, +-4})
        static const int shifts[] = {0, -1, 1, -2, 2, -4, 4};
        unordered_map<u64, int> sharedF;
        for (int i = 0; i < m; i++) {
            u64 ti = T[i];
            for (int sh : shifts) {
                if (sh < 0 && ti <= (u64)(-sh)) continue;
                u64 v = (u64)((ll)ti + sh);
                if (v < 64 || v > L) continue;
                vector<u64> pf;
                factorize64(v, pf, rng);
                u64 rt = (u64)sqrtl((long double)v), bestBal = 1;
                sort(pf.rbegin(), pf.rend());
                for (u64 p : pf) {
                    if (p >= 64 && p <= (1ULL << 32)) { sharedF[p]++; if (sh == 0 && p >= 256) addHub(p, 7.0); }
                    if (bestBal <= rt / max<u64>(1, p)) bestBal *= p;
                }
                if (bestBal > 16 && v / bestBal > 16) {
                    double bonus = (sh == 0) ? 11.0 : 8.5;
                    addHub(bestBal, bonus); addHub(v / bestBal, bonus);
                    if (sh != 0) addHub(v, 7.5);
                }
            }
        }
        for (auto& kv : sharedF) if (kv.second >= 2) addHub(kv.first, 15.0 + 3.0 * kv.second);

        vector<pair<double, u64>> ranked; ranked.reserve(score.size());
        for (auto& kv : score) ranked.push_back({kv.second, kv.first});
        sort(ranked.begin(), ranked.end(), [](auto& a, auto& b) { return a.first > b.first; });
        hubSet.init(14);
        size_t capH = min<size_t>(ranked.size(), 4096);
        for (size_t i = 0; i < capH; i++) {
            hubSet.insert(ranked[i].second);
            if (topHubs.size() < 320) topHubs.push_back(ranked[i].second);
        }
        sort(divClusters.begin(), divClusters.end(), [](auto& a, auto& b) { return a.second.size() > b.second.size(); });
        if (divClusters.size() > 32) divClusters.resize(32);
    }
};

// ==================== 2. PT WORKER v2 (Adaptive rdtsc rbShare, Non-Cooling Macros, Molten Dynamics) ====================

struct PTWorker : Walker {
    const NTBank* nt = nullptr;
    double ntBias = 0.18;
    double pRbDyn = 0.04;
    ll nAdd = 0, nRem = 0, nRb = 0, nNtAcc = 0, nMultiAcc = 0, nMultiGain = 0, nCollAcc = 0;

    PTWorker(const Puzzle& p, u64 s, const NTBank* bank) : Walker(p, s), nt(bank) {
        oDeep = 1; oDeepMin = 3; oRmCap = 10; oM = 200; oH = 1; oT3 = 6; oR1 = 1; oPref = 1;
        reuseRm = false;
    }

    void evRemove() {
        int u = pickM();
        if (!tryRemove(u)) { touchR(); return; }
        recZeroed = false; commitRemove(u); recZeroed = true; rRemoved(u); nRem++;
    }

    bool addOne(double sCur) {
        syncPairs();
        if (pt.cand.empty() || !canAdd()) return false;
        size_t nc = pt.cand.size();
        u64 w = pt.cand[rng(nc)];
        if (nt && sCur >= 0.15 && rng.u() < ntBias) {
            double bestSc = -1;
            for (int q = 0; q < 6; q++) {
                u64 w2 = pt.cand[rng(nc)];
                if (w2 > L || look(w2) >= 0) continue;
                double sc = (double)pt.count(w2);
                if (nt->hubSet.has(w2)) sc += 12.0;
                if (sc > bestSc) { bestSc = sc; w = w2; }
            }
        }
        if (w > L || look(w) >= 0) return false;
        enumerate(w);
        bool der = (w == 1);
        for (auto& r : rel) if (relDerives(r)) { der = true; break; }
        if (!der || rel.size() < 2) return false;
        int s = addFull(w);
        double pm = -1, um = 1e18; int t = sup[s];
        if (t >= 0) { int m3[3] = {ta[t], tb[t], tc[t]}; for (int y : m3) if (y != s) pm = max(pm, posv[y]); }
        for (int t2 : inc[s]) { int n3[3] = {ta[t2], tb[t2], tc[t2]}; for (int y : n3) if (y != s && posv[y] > pm) um = min(um, posv[y]); }
        posv[s] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * rng.u()) : pm + 0.5;
        nAdd++; rAdded(s);
        return true;
    }

    bool ntInjectMacro() {
        if (!nt || nt->topHubs.empty() || !canAdd()) return false;
        syncPairs();
        for (int att = 0; att < 5; att++) {
            u64 H = nt->topHubs[rng(nt->topHubs.size())];
            if (H > L || look(H) >= 0) continue;
            enumerate(H);
            bool der = (H == 1);
            for (auto& r : rel) if (relDerives(r)) { der = true; break; }
            if (der) {
                int s = addFull(H); posv[s] = (double)nal * 0.5; rAdded(s); nNtAcc++; nAdd++;
                return true;
            }
            u64 bridge = 0; int off = (int)rng(nal);
            for (int k = 0; k < nal && k < 48 && !bridge; k++) {
                u64 a = av[(off + k) % nal];
                invOps(H, a, L, [&](u64 w, int) {
                    if (!bridge && w >= 1 && w <= L && look(w) < 0 && (w == 1 || pt.count(w) >= 1)) bridge = w;
                });
            }
            if (bridge && nal + 3 < MV) {
                enumerate(bridge);
                bool d1 = (bridge == 1);
                for (auto& r : rel) if (relDerives(r)) { d1 = true; break; }
                if (d1) {
                    int s1 = addFull(bridge); posv[s1] = (double)nal * 0.45; rAdded(s1); nAdd++;
                    enumerate(H);
                    bool d2 = false;
                    for (auto& r : rel) if (relDerives(r)) { d2 = true; break; }
                    if (d2) {
                        int s2 = addFull(H); posv[s2] = (double)nal * 0.5; rAdded(s2); nAdd++;
                        nNtAcc++;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Collect diverse cheap plans for X given K loaded
    struct PlanCand { int cost; vector<u64> vals; };
    void collectSinglePlans(u64 X, int lim, vector<PlanCand>& out, int maxKeep = 8) {
        out.clear();
        auto offer = [&](const u64* pl, int n) {
            if (n > lim) return;
            vector<u64> ord; int c = 0;
            for (int i = 0; i < n; i++) {
                if (inKv(pl[i]) || pl[i] == X) continue;
                if (find(ord.begin(), ord.end(), pl[i]) != ord.end()) continue;
                ord.push_back(pl[i]);
                if (look(pl[i]) < 0 || gone[look(pl[i])]) c++;
            }
            if (c > lim) return;
            for (auto& e : out) if (e.vals == ord) return;
            out.push_back({c, ord});
            if ((int)out.size() > maxKeep * 4) {
                sort(out.begin(), out.end(), [](const PlanCand& a, const PlanCand& b) { return a.cost < b.cost; });
                out.resize(maxKeep * 2);
            }
        };
        for (int i = 0; i < nk; i++) {
            invOps(X, kv[i], L, [&](u64 w, int) {
                if (w == X) return;
                if (inKv(w)) offer(nullptr, 0);
                else if (lim >= 1 && inS1x(w)) offer(&w, 1);
            });
        }
        int bestC = lim + 1, kind = 3;
        int oldM = oM; oM = 100;
        deepNear(X, lim, lim, bestC, kind, offer);
        oM = oldM;
        sort(out.begin(), out.end(), [](const PlanCand& a, const PlanCand& b) { return a.cost < b.cost; });
        if ((int)out.size() > maxKeep) out.resize(maxKeep);
    }

    // Multi-target joint cone rebuild (NEVER calls pruneAll in gcMode so hot replicas stay molten!)
    bool multiTargetRebuildMove(int allow) {
        vector<int> xs;
        int mode = (int)rng(4);
        if (mode == 0 && nt && !nt->targetPairs.empty()) {
            auto pr = nt->targetPairs[rng(nt->targetPairs.size())];
            int s1 = look(pr.first), s2 = look(pr.second);
            if (s1 >= 0 && s2 >= 0 && !fre(s1) && !fre(s2)) xs = {s1, s2};
        }
        if (xs.empty() && mode <= 1) {
            int h = al[rng(nal)];
            if (!fre(h) && removable(h)) {
                vector<int> us;
                for (int t : inc[h]) {
                    int m3[3] = {ta[t], tb[t], tc[t]};
                    for (int y : m3) if (y != h && sup[y] == t && !fre(y) && find(us.begin(), us.end(), y) == us.end()) us.push_back(y);
                }
                if (us.size() >= 2) {
                    int a = (int)rng(us.size()), b = (a + 1 + (int)rng(us.size() - 1)) % (int)us.size();
                    xs = {us[a], us[b]};
                }
            }
        }
        if (xs.empty()) {
            vector<int> tslots;
            for (int i = 0; i < nal; i++) if (isT[al[i]] && !fre(al[i])) tslots.push_back(al[i]);
            if (tslots.size() < 2) return false;
            int i = (int)rng(tslots.size());
            int d = (rng(2) ? 1 : -1) * (1 + (int)rng(min<size_t>(4, tslots.size() - 1)));
            int j = i + d; if (j < 0 || j >= (int)tslots.size()) j = (i + 1) % (int)tslots.size();
            xs = {tslots[i], tslots[j]};
        }
        if (xs.size() != 2 || xs[0] == xs[1]) return false;
        if (rng(2)) swap(xs[0], xs[1]);

        int fj = computeRmMulti(xs, 14);
        if (fj < 4) { releaseRm(); return false; }

        u64 X1 = val[xs[0]], X2 = val[xs[1]];
        vector<u64> RmVals; for (int r : rb.Rm) RmVals.push_back(val[r]);
        syncPairs(); closureK(); loadK(); genS1(X1);
        int budget = fj + allow;
        vector<PlanCand> p1s;
        collectSinglePlans(X1, min(5, budget), p1s, 6);
        releaseRm();
        if (p1s.empty()) return false;

        vector<u64> snap = curSetOrdered();
        int c0 = cost();
        int bestFinalCost = c0 + allow + 1;
        vector<u64> bestNewSet;
        unordered_set<u64> rmSet(RmVals.begin(), RmVals.end());
        vector<u64> baseSet; for (u64 v : snap) if (!rmSet.count(v)) baseSet.push_back(v);

        for (size_t ti = 0; ti < p1s.size() && ti < 5; ti++) {
            auto& p1 = p1s[ti];
            vector<u64> candSet = baseSet;
            unordered_set<u64> inC(candSet.begin(), candSet.end());
            for (u64 v : p1.vals) if (inC.insert(v).second) candSet.push_back(v);
            if (inC.insert(X1).second) candSet.push_back(X1);
            vector<u64> K2 = candSet; sort(K2.begin(), K2.end());
            auto hasK2 = [&](u64 v) { return binary_search(K2.begin(), K2.end(), v); };

            vector<u64> bestP2; int bestP2Cost = 99;
            int remBud = c0 + allow - (int)candSet.size() + (int)nStart;
            if (remBud < 0) continue;

            bool got0 = false;
            for (u64 a : K2) { invOps(X2, a, L, [&](u64 w, int) { if (!got0 && hasK2(w)) got0 = true; }); if (got0) break; }
            if (got0) { bestP2Cost = 0; }
            else if (remBud >= 1) {
                u64 g = std::gcd(X1, X2); u128 lcm = (u128)(X1 / g) * X2;
                if (lcm <= L && lcm != X1 && lcm != X2) {
                    u64 P_h = (u64)lcm, q1 = P_h / X1, q2 = P_h / X2;
                    int needH = (!hasK2(q1)) + (!hasK2(q2)) + (!hasK2(P_h));
                    if (needH <= remBud && needH < bestP2Cost) {
                        auto der1 = [&](u64 z) {
                            if (z == 1 || hasK2(z)) return true;
                            for (u64 a : K2) { bool ok = false; invOps(z, a, L, [&](u64 w, int) { if (!ok && hasK2(w)) ok = true; }); if (ok) return true; }
                            return false;
                        };
                        if (der1(q1) && der1(q2)) {
                            bestP2Cost = needH; bestP2.clear();
                            if (!hasK2(q1)) bestP2.push_back(q1);
                            if (!hasK2(q2)) bestP2.push_back(q2);
                            if (!hasK2(P_h)) bestP2.push_back(P_h);
                        }
                    }
                }
                vector<u64> W1;
                for (u64 a : K2) invOps(X2, a, L, [&](u64 w, int) { if (w >= 1 && w <= L && w != X2) W1.push_back(w); });
                sort(W1.begin(), W1.end()); W1.erase(unique(W1.begin(), W1.end()), W1.end());
                for (u64 w : W1) {
                    if (bestP2Cost <= 1) break;
                    if (w == 1) { bestP2Cost = 1; bestP2 = {1}; break; }
                    bool ok = false;
                    for (u64 a : K2) { invOps(w, a, L, [&](u64 u, int) { if (!ok && hasK2(u)) ok = true; }); if (ok) break; }
                    if (ok) { bestP2Cost = 1; bestP2 = {w}; break; }
                }
                if (bestP2Cost > 2 && remBud >= 2) {
                    size_t nk2 = K2.size();
                    for (size_t i = 0; i < nk2 && bestP2Cost > 1; i++) {
                        u64 a = K2[i]; if (a < 2) continue; u64 q = X2 / a;
                        auto it = lower_bound(K2.begin() + i, K2.end(), q);
                        for (int dd = -1; dd <= 1; dd++) {
                            if ((dd < 0 && it == K2.begin()) || (dd > 0 && it == K2.end())) continue;
                            auto jt = it + dd; if (jt < K2.begin() + i || jt >= K2.end()) continue;
                            u64 b = *jt; if (b < 2 || b > L / a) continue;
                            u64 P_v = a * b, R = P_v > X2 ? P_v - X2 : X2 - P_v;
                            if (R == 0) { bestP2Cost = 0; bestP2.clear(); break; }
                            if (hasK2(R)) { bestP2Cost = 1; bestP2 = {P_v}; break; }
                            if (bestP2Cost > 2 && R <= (1ULL << 28)) {
                                bool okR = (R == 1);
                                for (u64 c : K2) { invOps(R, c, L, [&](u64 u, int) { if (!okR && hasK2(u)) okR = true; }); if (okR) break; }
                                if (okR) { bestP2Cost = 2; bestP2 = {P_v, R}; }
                            }
                        }
                    }
                }
            }
            if (bestP2Cost <= remBud) {
                vector<u64> full = candSet;
                for (u64 v : bestP2) if (inC.insert(v).second) full.push_back(v);
                if (inC.insert(X2).second) full.push_back(X2);
                if (loadSet(full)) {
                    // Only remove leftover RmVals, NEVER prune thermal spares!
                    int cc = cost();
                    if (cc < bestFinalCost) { bestFinalCost = cc; bestNewSet = curSetOrdered(); }
                }
            }
        }
        if (!bestNewSet.empty() && bestFinalCost <= c0 + allow) {
            loadSet(bestNewSet);
            nMultiAcc++;
            if (bestFinalCost < c0) nMultiGain += (c0 - bestFinalCost);
            return true;
        }
        loadSet(snap);
        return false;
    }

    // Global Backward-Intersection Birthday-Collision Move (ONLY called on COLD / QUENCHER states, NEVER melts spares!)
    bool birthdayCollisionMove(int allow) {
        syncPairs();
        struct TNode { int slot; u64 val; int f; vector<u64> rm; };
        vector<TNode> nodes;
        for (int i = 0; i < nal; i++) {
            int s = al[i];
            if (fre(s) || !isT[s] || !anyRm(s)) continue;
            int f = computeRm(s, 8);
            if (f >= 2) {
                vector<u64> rm; for (int r : rb.Rm) rm.push_back(val[r]);
                nodes.push_back({s, val[s], f, rm});
            }
            releaseRm();
        }
        if (nodes.size() < 2) return false;
        for (size_t i = nodes.size(); i > 1; i--) swap(nodes[i - 1], nodes[rng(i)]);
        if (nodes.size() > 20) nodes.resize(20);

        unordered_map<u64, u32> hits;
        hits.reserve(nodes.size() * nal * 2);
        for (size_t ni = 0; ni < nodes.size(); ni++) {
            u64 X = nodes[ni].val; u32 bit = 1u << ni;
            for (int j = 0; j < nal; j++) {
                u64 a = av[j]; if (a == X) continue;
                invOps(X, a, L, [&](u64 w, int) {
                    if (w >= 1 && w <= L && look(w) < 0 && (w == 1 || pt.count(w) >= 1)) hits[w] |= bit;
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

        vector<u64> snap = curSetOrdered();
        int c0 = cost();
        for (size_t ci = 0; ci < colls.size() && ci < 12; ci++) {
            u64 w = colls[ci].second.first; u32 mask = colls[ci].second.second;
            vector<u64> nextS = snap; nextS.push_back(w);
            if (!loadSet(nextS)) { loadSet(snap); continue; }
            for (size_t ni = 0; ni < nodes.size(); ni++) {
                if (!(mask >> ni & 1)) continue;
                for (u64 rv : nodes[ni].rm) {
                    int s = look(rv);
                    if (s >= 0 && removable(s) && s != one && tryRemove(s)) commitRemove(s);
                }
            }
            // Only prune if we are in zero-temp quench mode!
            if (!gcMode) pruneAll(-1);
            int cc = cost();
            if (cc <= c0 + allow && (cc < c0 || curSetOrdered() != snap)) {
                nCollAcc++;
                return true;
            }
            loadSet(snap);
        }
        loadSet(snap);
        return false;
    }

    // Run one PT slice with __rdtsc() time-balanced rbShare (so add/rem gets 10-15x throughput!)
    void runSlice(double sliceSecs, double sFix, double rbShare, bool isHot, bool isCold) {
        double t0 = clk();
        gcMode = true;
        sNow = sFix;
        gcUp = min(0.5, sFix / max<size_t>(50, pt.cand.size()));
        u64 tl = __rdtsc();
        double tEv = 0, tRb = 0;
        ll evs = 0, rbs = 0;
        for (ll it = 0;; it++) {
            if ((it & 63) == 0) {
                if (clk() - t0 >= sliceSecs) break;
                if (rbShare > 0 && rbShare < 1 && rbs > 8 && tEv > 0) {
                    double ce = tEv / max<ll>(1, evs), cr = tRb / rbs;
                    pRbDyn = max(0.002, min(0.5, rbShare / (1.0 - rbShare) * ce / cr * (tRb < rbShare / (1.0 - rbShare) * tEv ? 1.2 : 0.8)));
                }
            }
            ensureR();
            double tot = sFix + nM;
            if (!nM || rng.u() * tot < sFix) addOne(sFix);
            else evRemove();
            evs++;

            if (rbShare > 0 && rng.u() < pRbDyn) {
                u64 t1 = __rdtsc(); tEv += (double)(t1 - tl);
                double u = rng.u();
                if (isHot && u < 0.08) ntInjectMacro();
                else if (u < 0.14) multiTargetRebuildMove(isCold ? 0 : (rng.u() < gcUp ? 1 : 0));
                else rebuildMove();
                nRb++; rbs++;
                tl = __rdtsc(); tRb += (double)(tl - t1);
            }
        }
    }
};

// ==================== 3. ADAPTIVE MOLTEN PT + MINI-POLISH QUENCH + CROSSOVER ====================

struct PTJob { string id; double secs; u64 seed; vector<Ins> prog; };
struct PTResult {
    string id; int startLen = 0, bestLen = 0, rawMin = 1 << 30;
    vector<Ins> bestProg;
    ll totAdd = 0, totRem = 0, totRb = 0, totSw = 0, totSwT = 0;
    ll totNtAcc = 0, totMultiAcc = 0, totCollAcc = 0, totCrossGain = 0;
    int unfitCnt = 0, repWins = 0;
    double minOvl = 1.0;
};

static vector<u64> progToSet(const Puzzle& P, const vector<Ins>& prog) {
    u64 R[48] = {};
    for (size_t i = 0; i < P.start.size() && i < 48; i++) R[i] = P.start[i];
    vector<u64> S;
    for (auto& I : prog) {
        u64 x = R[I.a], y = R[I.b];
        u64 v = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y;
        R[I.d] = v; S.push_back(v);
    }
    return S;
}

static double setOverlap(const vector<u64>& A_sorted, const vector<u64>& B) {
    if (A_sorted.empty() || B.empty()) return 1.0;
    int hit = 0;
    for (u64 v : B) if (binary_search(A_sorted.begin(), A_sorted.end(), v)) hit++;
    return (double)hit / (double)max(A_sorted.size(), B.size());
}

static PTResult solvePuzzlePT(const Puzzle& P, const vector<Ins>& startProg, double secs, u64 seed,
                              int nRep, double sLo, double sHi, double sliceSecs, double rbShare, double repSecs,
                              const vector<vector<Ins>>* altStarts = nullptr) {
    double tStart = clk();
    PTResult res;
    res.id = P.id; res.startLen = (int)startProg.size(); res.bestLen = res.startLen; res.bestProg = startProg;

    NTBank nt;
    nt.build(P, seed);

    vector<u64> S0 = progToSet(P, startProg);
    vector<u64> S0_sorted = S0; sort(S0_sorted.begin(), S0_sorted.end()); S0_sorted.erase(unique(S0_sorted.begin(), S0_sorted.end()), S0_sorted.end());
    Rng rng(seed * 6364136223846793005ULL + 1442695040888963407ULL);

    vector<PTWorker*> reps; reps.reserve(nRep);
    vector<double> sv(nRep); vector<int> at(nRep);
    for (int i = 0; i < nRep; i++) {
        PTWorker* w = new PTWorker(P, seed * 104729ULL + 37ULL * i + 11, &nt);
        sv[i] = sLo * pow(sHi / sLo, (double)i / max(1, nRep - 1));
        at[i] = i;
        bool loaded = false;
        if (altStarts && !altStarts->empty() && i >= nRep - 2 && (int)(i - (nRep - 2)) < (int)altStarts->size()) {
            auto altS = progToSet(P, (*altStarts)[i - (nRep - 2)]);
            if (w->loadSet(altS)) loaded = true;
        }
        if (!loaded && !w->loadSet(S0)) { delete w; return res; }
        w->best = res.bestLen; w->startLen = res.startLen; w->cap = 4; w->rbUpP = 0.12;
        reps.push_back(w);
    }

    PTWorker* quencher = new PTWorker(P, seed * 999983ULL + 7, &nt);
    quencher->loadSet(S0);
    vector<u64> bestSet = quencher->curSetOrdered();

    map<int, vector<vector<u64>>> unfitPool;
    auto noteUnfit = [&](int c, const vector<u64>& S) {
        res.unfitCnt++; res.rawMin = min(res.rawMin, c);
        if (c >= res.bestLen) return;
        auto q = S; sort(q.begin(), q.end());
        auto& v = unfitPool[c];
        for (auto o : v) { sort(o.begin(), o.end()); if (o == q) return; }
        if (v.size() < 6) v.push_back(S); else v[rng(v.size())] = S;
        while (!unfitPool.empty() && unfitPool.rbegin()->first >= res.bestLen) unfitPool.erase(prev(unfitPool.end()));
    };

    auto tryPromote = [&](PTWorker* q, double schedSecs) -> bool {
        int c = q->cost();
        if (c >= res.bestLen) return false;
        vector<u64> candS = q->curSetOrdered();
        vector<Ins> out;
        Sched2 sch(*q);
        if (sch.run(out, schedSecs, 1 << 30) && (int)out.size() < res.bestLen && validateProg(P, out) == (int)out.size()) {
            res.bestLen = (int)out.size(); res.bestProg = out; bestSet = candS;
            while (!unfitPool.empty() && unfitPool.rbegin()->first >= res.bestLen) unfitPool.erase(prev(unfitPool.end()));
            for (auto* w : reps) w->best = res.bestLen;
            return true;
        }
        noteUnfit(c, candS);
        return false;
    };

    // Multi-order randomized greedy quench + zero-temp rebuild & birthday-collision mini-polish!
    auto quenchAndPolish = [&](const vector<u64>& S, int orders, int polishSteps, vector<u64>* outBestS = nullptr) -> int {
        int minC = 1 << 30; vector<u64> minS;
        for (int o = 0; o < orders; o++) {
            if (!quencher->loadSet(S)) continue;
            quencher->gcMode = false;
            quencher->cap = 0; quencher->rbUpP = 0.0;
            quencher->pruneAll(-1);
            int c = quencher->cost();
            if (c <= res.bestLen + 3 && polishSteps > 0) {
                for (int p = 0; p < polishSteps; p++) {
                    if (p == polishSteps / 2) quencher->birthdayCollisionMove(0);
                    else quencher->rebuildMove();
                    quencher->pruneAll(-1);
                    if (quencher->cost() < res.bestLen) break;
                }
                c = quencher->cost();
            }
            if (c < minC) {
                minC = c; minS = quencher->curSetOrdered();
                if (c < res.bestLen) tryPromote(quencher, 0.45);
            }
        }
        if (outBestS && !minS.empty()) *outBestS = minS;
        return minC;
    };

    // Archive of diverse quenched lineages (within best + 5) for live union-crossover!
    vector<vector<u64>> basinArchive;
    basinArchive.push_back(bestSet);

    vector<ll> swTry(max(1, nRep - 1), 0), swAcc(max(1, nRep - 1), 0);
    int round = 0;
    double lastQuench = tStart, lastCross = tStart, lastMidRepair = tStart;

    while (clk() - tStart < secs) {
        round++;
        for (int i = 0; i < nRep; i++) {
            if (clk() - tStart >= secs) break;
            PTWorker* w = reps[at[i]];
            bool isCold = (i < max(2, nRep / 4));
            bool isHot = (i >= nRep / 2);
            double rbs = isCold ? min(0.65, rbShare * 1.3) : (isHot ? rbShare * 0.65 : rbShare);
            w->runSlice(sliceSecs, sv[i], rbs, isHot, isCold);
        }

        // Replica Exchange
        for (int i = (round & 1); i + 1 < nRep; i += 2) {
            PTWorker* wi = reps[at[i]];
            PTWorker* wj = reps[at[i + 1]];
            double d = (log(sv[i + 1]) - log(sv[i])) * (wi->cost() - wj->cost());
            res.totSwT++; swTry[i]++;
            if (d >= 0 || rng.u() < exp(d)) {
                swap(at[i], at[i + 1]);
                res.totSw++; swAcc[i]++;
            }
        }

        // Adaptive ladder every 16 rounds
        if (round % 16 == 0 && nRep >= 4) {
            vector<double> gaps(nRep - 1); double sumG = 0;
            for (int i = 0; i < nRep - 1; i++) {
                double rate = (double)swAcc[i] / max<ll>(1, swTry[i]);
                double g = log(sv[i + 1]) - log(sv[i]);
                if (rate < 0.18) g *= 0.82;
                else if (rate > 0.55) g *= 1.18;
                g = max(0.10, min(2.0, g));
                gaps[i] = g; sumG += g;
                swAcc[i] = swTry[i] = 0;
            }
            double totSpan = log(sHi) - log(sLo), cur = log(sLo);
            for (int i = 1; i < nRep - 1; i++) { cur += gaps[i - 1] * (totSpan / sumG); sv[i] = exp(cur); }
        }

        // Periodic Quench + Mini-Polish across ALL replicas (tracks true lineage overlap!)
        if (clk() - lastQuench >= max(0.6, sliceSecs * nRep * 1.2)) {
            lastQuench = clk();
            for (int i = 0; i < nRep; i++) {
                if (clk() - tStart >= secs) break;
                PTWorker* w = reps[at[i]];
                auto curS = w->curSetOrdered();
                double ovl = setOverlap(S0_sorted, curS);
                if (ovl < res.minOvl) res.minOvl = ovl;
                // Only polish replicas that aren't insanely bloated
                if (w->cost() > res.bestLen + 35) continue;
                vector<u64> qS;
                int qc = quenchAndPolish(curS, i < nRep / 3 ? 3 : 2, i < nRep / 2 ? 25 : 15, &qS);
                if (!qS.empty() && qc <= res.bestLen + 4) {
                    // Add to diverse basin archive if overlap with bestSet < 0.90
                    if (setOverlap(S0_sorted, qS) < 0.92 && basinArchive.size() < 24) basinArchive.push_back(qS);
                    else if (basinArchive.size() >= 24 && setOverlap(S0_sorted, qS) < 0.88) basinArchive[1 + rng(basinArchive.size() - 1)] = qS;
                }
            }
        }

        // Live Basin Union-Crossover between diverged replicas / archive!
        if (round % 4 == 0 && clk() - lastCross >= 1.0) {
            lastCross = clk();
            const vector<u64>& Sa = (basinArchive.size() >= 2 && rng(2)) ? basinArchive[rng(basinArchive.size())] : reps[at[rng(nRep / 2)]]->curSetOrdered();
            const vector<u64>& Sb = reps[at[nRep / 3 + rng(nRep - nRep / 3)]]->curSetOrdered();
            vector<u64> U = Sa; U.insert(U.end(), Sb.begin(), Sb.end());
            sort(U.begin(), U.end()); U.erase(unique(U.begin(), U.end()), U.end());
            if ((int)U.size() < MV - 20 && (int)U.size() > (int)max(Sa.size(), Sb.size()) + 3) {
                int bBefore = res.bestLen;
                vector<u64> hS;
                int hc = quenchAndPolish(U, 4, 30, &hS);
                if (res.bestLen < bBefore) res.totCrossGain += (bBefore - res.bestLen);
                if (!hS.empty() && hc <= res.bestLen + 1 && rng(2)) {
                    reps[at[max(1, nRep / 4)]]->loadSet(hS);
                }
            }
        }

        // Mid-run Register-Wall Repair if unfitPool has a strictly shorter set!
        if (!unfitPool.empty() && unfitPool.begin()->first < res.bestLen && clk() - lastMidRepair > max(8.0, secs * 0.25) && clk() - tStart < secs * 0.85) {
            lastMidRepair = clk();
            auto& topS = unfitPool.begin()->second[0];
            if (quencher->loadSet(topS)) {
                vector<Ins> out; Repair rep(*quencher);
                if (rep.run(out, 2.5, 0.5) && (int)out.size() < res.bestLen && validateProg(P, out) == (int)out.size()) {
                    res.bestLen = (int)out.size(); res.bestProg = out; res.repWins++; bestSet = quencher->curSetOrdered();
                    while (!unfitPool.empty() && unfitPool.rbegin()->first >= res.bestLen) unfitPool.erase(prev(unfitPool.end()));
                    reps[at[0]]->loadSet(bestSet);
                }
            }
        }
    }

    for (int i = 0; i < nRep; i++) {
        PTWorker* w = reps[at[i]];
        quenchAndPolish(w->curSetOrdered(), 4, 40);
        res.totAdd += w->nAdd; res.totRem += w->nRem; res.totRb += w->nRb;
        res.totNtAcc += w->nNtAcc; res.totMultiAcc += w->nMultiAcc; res.totCollAcc += w->nCollAcc;
        delete w;
    }
    res.totCollAcc += quencher->nCollAcc;

    // Final aggressive Register-Wall Repair on shortest unfit sets
    if (!unfitPool.empty() && repSecs > 0.5) {
        double tRep0 = clk();
        int left = 0; for (auto& kv : unfitPool) if (kv.first < res.bestLen) left += (int)kv.second.size();
        for (auto& kv : unfitPool) {
            if (kv.first >= res.bestLen) break;
            for (auto& S : kv.second) {
                double rest = repSecs - (clk() - tRep0); if (rest < 0.5) break;
                if (!quencher->loadSet(S)) { left--; continue; }
                vector<Ins> out; Repair rep(*quencher);
                double bud = rest / max(1, left);
                if (rep.run(out, bud, min(2.0, bud * 0.25)) && (int)out.size() < res.bestLen && validateProg(P, out) == (int)out.size()) {
                    res.bestLen = (int)out.size(); res.bestProg = out; res.repWins++; break;
                }
                left--;
            }
            if (clk() - tRep0 >= repSecs) break;
        }
    }
    delete quencher;
    return res;
}

// ==================== 4. CLI DRIVER ====================

static map<string, Puzzle> loadPuzzlesCSV(const string& path) {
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
        out[id] = p;
    }
    return out;
}

static map<string, vector<vector<Ins>>> loadAltStarts(const string& path) {
    map<string, vector<vector<Ins>>> out;
    if (path.empty()) return out;
    ifstream f(path); string line;
    if (!getline(f, line)) return out;
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(','), c2 = line.find(',', c1 + 1);
        if (c1 == string::npos || c2 == string::npos) continue;
        string id = line.substr(0, c1);
        vector<Ins> prog; size_t p = c2 + 1;
        while ((p = line.find('[', p)) != string::npos) {
            size_t q = line.find(']', p); if (q == string::npos) break;
            string tok = line.substr(p + 1, q - p - 1);
            char op = 0; for (char ch : tok) if (ch == '+' || ch == '-' || ch == '*' || ch == '/') { op = ch; break; }
            if (op) { auto nums = parseList(tok); if (nums.size() == 3) prog.push_back({op, (int)nums[0], (int)nums[1], (int)nums[2]}); }
            p = q + 1;
        }
        if (!prog.empty()) out[id].push_back(prog);
    }
    return out;
}

int main(int argc, char** argv) {
    string jobPath, puzPath, outPath, startsPath;
    double secs = 60.0, sLo = 0.01, sHi = 14.0, sliceSecs = 0.05, rbShare = 0.40, repSecs = 15.0;
    int threads = 3, nRep = 12;
    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--jobs") jobPath = nx();
        else if (a == "--puzzles") puzPath = nx();
        else if (a == "--out") outPath = nx();
        else if (a == "--starts") startsPath = nx();
        else if (a == "--secs") secs = stod(nx());
        else if (a == "--threads") threads = min(3, max(1, stoi(nx())));
        else if (a == "--replicas") nRep = max(4, min(16, stoi(nx())));
        else if (a == "--slo") sLo = stod(nx());
        else if (a == "--shi") sHi = stod(nx());
        else if (a == "--slice") sliceSecs = stod(nx());
        else if (a == "--rb") rbShare = stod(nx());
        else if (a == "--repair") repSecs = stod(nx());
    }
    gCpuClk = false;
    auto P = loadPuzzlesCSV(puzPath);
    auto alts = loadAltStarts(startsPath);
    vector<PTJob> jobs;
    {
        ifstream f(jobPath); string tag;
        while (f >> tag) {
            if (tag != "J") break;
            PTJob j; int n; f >> j.id >> j.secs >> j.seed >> n; j.prog.resize(n);
            for (auto& x : j.prog) { string op; f >> op >> x.a >> x.b >> x.d; x.op = op[0]; }
            jobs.push_back(j);
        }
    }
    printf("PT-LLL v2 Engine: %zu jobs | threads=%d | replicas=%d | s=[%.4f, %.2f] | slice=%.3fs | rb=%.2f | repair=%.1fs\n",
           jobs.size(), threads, nRep, sLo, sHi, sliceSecs, rbShare, repSecs);
    fflush(stdout);

    atomic<size_t> nextIdx(0); mutex ioMtx;
    FILE* fo = outPath.empty() ? nullptr : fopen(outPath.c_str(), "a");
    int totImproved = 0, totSaved = 0;

    auto worker = [&]() {
        for (;;) {
            size_t ji = nextIdx++; if (ji >= jobs.size()) break;
            const PTJob& J = jobs[ji]; auto pit = P.find(J.id); if (pit == P.end()) continue;
            double jSecs = J.secs > 0 ? J.secs : secs;
            const vector<vector<Ins>>* altPtr = alts.count(J.id) ? &alts[J.id] : nullptr;

            PTResult R = solvePuzzlePT(pit->second, J.prog, jSecs, J.seed, nRep, sLo, sHi, sliceSecs, rbShare, repSecs, altPtr);
            if (validateProg(pit->second, R.bestProg) != R.bestLen) { R.bestLen = R.startLen; R.bestProg = J.prog; }
            int saved = R.startLen - R.bestLen;

            lock_guard<mutex> lk(ioMtx);
            if (saved > 0) { totImproved++; totSaved += saved; }
            printf("[%zu/%zu] %s: %d -> %d (%+d) | rawMin=%d unfit=%d rep=%d | sw=%.2f minOvl=%.2f | add=%lld rb=%lld nt=%lld mul=%lld col=%lld xov=%lld\n",
                   ji + 1, jobs.size(), R.id.c_str(), R.startLen, R.bestLen, -saved,
                   R.rawMin < (1 << 30) ? R.rawMin : R.bestLen, R.unfitCnt, R.repWins,
                   (double)R.totSw / max<ll>(1, R.totSwT), R.minOvl,
                   R.totAdd, R.totRb, R.totNtAcc, R.totMultiAcc, R.totCollAcc, R.totCrossGain);
            fflush(stdout);
            if (fo && saved > 0) {
                fprintf(fo, "R %s %d %d\n", R.id.c_str(), R.startLen, R.bestLen);
                for (auto& I : R.bestProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                fflush(fo);
            }
        }
    };

    vector<thread> th; for (int t = 0; t < threads; t++) th.emplace_back(worker);
    for (auto& t : th) t.join();
    if (fo) fclose(fo);
    printf("SUMMARY: improved=%d/%zu | total_saved=%d ops\n", totImproved, jobs.size(), totSaved);
    return 0;
}
