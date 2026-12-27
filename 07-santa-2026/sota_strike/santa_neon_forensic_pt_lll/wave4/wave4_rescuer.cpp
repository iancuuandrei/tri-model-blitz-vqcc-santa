// =================================================================================================
// WAVE 4 48-REGISTER WALL RESCUER:
//   - Reverse-Beam (Width 256) Min-Cut Topological Frontier Ordering
//   - Reuse-Biased Multi-Derivation + Sethi-Ullman Cone-Greedy + Window-Incremental Liveness SA
//   - Smart 1-Op AND 2-Op Rematerialization + Belady Farthest-Next-Use Eviction Emitter
//   - Exact Competition Referee Verification
// =================================================================================================
// Reads raw value-set dumps `V <pid> <cnt> v1 v2 ...` (or `U <pid> <old> <cnt> v1 v2 ...`)
// emitted by gcg.exe / hyperwalk.exe and rescues strictly shorter <=48-register programs `R ...`!

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;
using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using u8 = uint8_t;

static inline double nowSec() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x9E3779B97F4A7C15ULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (next() >> 11) * 0x1.0p-53; }
};

struct Puzzle {
    string id;
    vector<u64> start, targets;
    u64 L = 0;
    int regs = 48;
};

struct Ins { char op; int a, b, d; };

static int validateProg(const Puzzle& P, const vector<Ins>& prog) {
    if (prog.size() > 4096) return -1;
    u64 R[48] = {}; bool def[48] = {};
    for (size_t i = 0; i < P.start.size() && i < 48; i++) { R[i] = P.start[i]; def[i] = true; }
    unordered_set<u64> need(P.targets.begin(), P.targets.end());
    for (u64 s : P.start) need.erase(s);
    for (const Ins& I : prog) {
        if (I.a < 0 || I.a >= P.regs || I.b < 0 || I.b >= P.regs || I.d < 0 || I.d >= P.regs) return -1;
        if (!def[I.a] || !def[I.b]) return -1;
        u64 x = R[I.a], y = R[I.b], v = 0;
        if (I.op == '+') { u128 s = (u128)x + y; if (s > P.L) return -1; v = (u64)s; }
        else if (I.op == '-') { if (x <= y) return -1; v = x - y; }
        else if (I.op == '*') { u128 p = (u128)x * y; if (p > P.L) return -1; v = (u64)p; }
        else if (I.op == '/') { if (y == 0 || x % y != 0) return -1; v = x / y; }
        else return -1;
        if (v == 0 || v > P.L) return -1;
        R[I.d] = v; def[I.d] = true; need.erase(v);
    }
    return need.empty() ? (int)prog.size() : -1;
}

struct Rescuer {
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

    explicit Rescuer(const Puzzle& p) : P(p), R(p.regs) {}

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
    inline double phi(int live) const { int d = live + 1 - (R - 1); return d <= 0 ? 0.0 : (d == 1 ? 0.12 : 1.0 + (d - 2) * 1.4); }

    bool initDer(Rng& rng, int mode) {
        ch.assign(N, -1); vector<u8> done(N, 0);
        for (int i = 0; i < k; i++) done[i] = 1;
        vector<int> useCnt(N, 0), depth(N, 0);
        vector<int> todo; for (int i = k; i < N; i++) todo.push_back(i);
        while (!todo.empty()) {
            bool any = false;
            for (size_t i = todo.size(); i > 1; i--) swap(todo[i - 1], todo[rng(i)]);
            for (size_t q = 0; q < todo.size(); q++) {
                int x = todo[q]; auto& O = opts[x]; int nd = 0, pick = -1; double bestSc = -1e18;
                for (int j = 0; j < (int)O.size(); j++) {
                    if (done[O[j].p] && done[O[j].q]) {
                        if (mode == 0) { if (rng(++nd) == 0) pick = j; }
                        else if (mode == 1) {
                            // High operand reuse bias (minimizes distinct live nodes!)
                            double sc = (O[j].p < k ? 5.0 : min(5, useCnt[O[j].p])) + (O[j].q < k ? 5.0 : min(5, useCnt[O[j].q])) + 1.2 * rng.u();
                            if (sc > bestSc) { bestSc = sc; pick = j; }
                        } else {
                            // Shallow-depth bias (minimizes 1-op/2-op remat cost!)
                            double sc = -max(depth[O[j].p], depth[O[j].q]) - 0.3 * (depth[O[j].p] + depth[O[j].q]) + 0.8 * rng.u();
                            if (sc > bestSc) { bestSc = sc; pick = j; }
                        }
                    }
                }
                if (pick >= 0) {
                    ch[x] = pick; done[x] = 1;
                    useCnt[O[pick].p]++; if (O[pick].q != O[pick].p) useCnt[O[pick].q]++;
                    depth[x] = 1 + max(depth[O[pick].p], depth[O[pick].q]);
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

    // ============================================================================================
    // REVERSE-BEAM (WIDTH 256) MIN-CUT TOPOLOGICAL FRONTIER SCHEDULER
    // Builds the schedule in reverse (from last step n-1 down to 0):
    // A node x >= k is "ready" to be placed next in reverse once ALL of its users have been placed!
    // Un-computing x removes x from the live frontier `F` and adds {d.p, d.q} into `F`!
    // Keeps the top `beamW` (up to 256) states minimizing (peakLive, curLive, sumExcess)!
    // ============================================================================================
    bool reverseBeamSchedule(int beamW, Rng& rng) {
        buildUsers();
        int nW = (N + 63) / 64;
        if (nW > 8) return false; // supports up to 512 nodes

        struct BState {
            u64 placed[8];   // nodes already placed in reverse suffix
            u64 live[8];     // live frontier at current cut
            int curLive = 0, peakLive = 0;
            double sumOver = 0.0;
            int parent = -1;
            int16_t picked = -1;
            u64 hash = 0;
        };

        vector<u64> zHash(N);
        for (int i = 0; i < N; i++) zHash[i] = rng.next() | 1ULL;

        vector<int> userDeg(N, 0);
        for (int i = 0; i < N; i++) userDeg[i] = (int)users[i].size();

        // Maintain all layers for backtracking
        vector<vector<BState>> layers(n + 1);
        BState init{};
        memset(init.placed, 0, sizeof init.placed);
        memset(init.live, 0, sizeof init.live);
        init.curLive = 0; init.peakLive = 0; init.sumOver = 0; init.parent = -1; init.picked = -1; init.hash = 0;
        layers[0].push_back(init);

        auto hasBit = [](const u64* arr, int b) -> bool { return (arr[b >> 6] >> (b & 63)) & 1ULL; };
        auto setBit = [](u64* arr, int b) { arr[b >> 6] |= (1ULL << (b & 63)); };
        auto clrBit = [](u64* arr, int b) { arr[b >> 6] &= ~(1ULL << (b & 63)); };

        vector<BState> nextL;
        for (int step = 0; step < n; step++) {
            const auto& curL = layers[step];
            nextL.clear();
            nextL.reserve(curL.size() * 6);
            unordered_set<u64> seen;
            seen.reserve(beamW * 12);

            for (int si = 0; si < (int)curL.size(); si++) {
                const auto& S = curL[si];
                // Collect ready nodes x >= k (not yet placed, ALL users[x] already placed)
                vector<pair<int, int>> ready;
                for (int x = k; x < N; x++) {
                    if (hasBit(S.placed, x)) continue;
                    bool ok = true;
                    for (int u : users[x]) if (!hasBit(S.placed, u)) { ok = false; break; }
                    if (!ok) continue;
                    const auto& d = der(x);
                    int wasIn = hasBit(S.live, x) ? 1 : 0;
                    int addP = hasBit(S.live, d.p) ? 0 : 1;
                    int addQ = (d.q != d.p && !hasBit(S.live, d.q)) ? 1 : 0;
                    int delta = addP + addQ - wasIn;
                    // Prefer nodes with smallest delta (especially -1 or 0!) and nodes whose operands are already live
                    ready.push_back({delta * 4 - (d.p < k) - (d.q < k), x});
                }
                sort(ready.begin(), ready.end());
                int limCand = min<int>((int)ready.size(), (beamW >= 128 && curL.size() > 64) ? 5 : 8);
                for (int ci = 0; ci < limCand; ci++) {
                    int x = ready[ci].second;
                    const auto& d = der(x);
                    BState ns = S;
                    setBit(ns.placed, x);
                    ns.hash ^= zHash[x];
                    // Peak right AT instruction x: live registers BEFORE x executes = live_after_x \ {x} U {d.p, d.q},
                    // PLUS destination slot for x if x doesn't reuse a dying operand!
                    bool xWasLive = hasBit(ns.live, x);
                    if (xWasLive) { clrBit(ns.live, x); ns.curLive--; }
                    if (!hasBit(ns.live, d.p)) { setBit(ns.live, d.p); ns.curLive++; }
                    if (!hasBit(ns.live, d.q)) { setBit(ns.live, d.q); ns.curLive++; }
                    // Exact live count during instruction x execution:
                    // At step x, all of ns.live are live before x; dying operands are those NOT in S.live (i.e., freshly added now in reverse!)
                    int liveAtX = max(S.curLive, ns.curLive);
                    if (xWasLive) liveAtX = max(liveAtX, S.curLive);
                    ns.peakLive = max(S.peakLive, liveAtX);
                    if (liveAtX > R) ns.sumOver += (double)(liveAtX - R) * (liveAtX - R);
                    else if (liveAtX == R) ns.sumOver += 0.1;
                    ns.parent = si;
                    ns.picked = (int16_t)x;
                    if (seen.insert(ns.hash).second) nextL.push_back(ns);
                }
            }
            if (nextL.empty()) return false;
            if ((int)nextL.size() > beamW) {
                nth_element(nextL.begin(), nextL.begin() + beamW, nextL.end(), [](const BState& a, const BState& b) {
                    if (a.peakLive != b.peakLive) return a.peakLive < b.peakLive;
                    if (fabs(a.sumOver - b.sumOver) > 1e-6) return a.sumOver < b.sumOver;
                    return a.curLive < b.curLive;
                });
                nextL.resize(beamW);
            }
            layers[step + 1].swap(nextL);
        }

        // Backtrack best final state
        auto& fin = layers[n];
        if (fin.empty()) return false;
        int bestIdx = 0;
        for (int i = 1; i < (int)fin.size(); i++) {
            if (fin[i].peakLive < fin[bestIdx].peakLive ||
                (fin[i].peakLive == fin[bestIdx].peakLive && fin[i].sumOver < fin[bestIdx].sumOver)) bestIdx = i;
        }
        seq.resize(n);
        int curIdx = bestIdx;
        for (int step = n; step >= 1; step--) {
            seq[n - step] = layers[step][curIdx].picked; // step=n is first forward op -> seq[0], step=1 is last -> seq[n-1]!
            curIdx = layers[step][curIdx].parent;
        }
        pos.assign(N, -1); for (int i = 0; i < n; i++) pos[seq[i]] = i;
        fullEval();
        return true;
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
            if (rng(7) == 0) {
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
            int j; if (rng(3)) { int w = 1 + (int)rng(14); j = max(lo, min(hi, rng(2) ? i + w : i - w)); } else j = lo + (int)rng(hi - lo + 1);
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

    bool emitProgExact(vector<Ins>& out) const {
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

    // ============================================================================================
    // SMART 1-OP & 2-OP REMATERIALIZATION + BELADY FARTHEST-NEXT-USE MIN-CUT EMITTER!
    // Evicts nodes rematerializable in 1 op (both operands live) or 2 ops (one live + one 1-op live!)
    // ============================================================================================
    bool emitProgRemat2Op(const vector<int>& sSeq, const vector<int>& sCh, vector<Ins>& out, double costWeight = 22.0) const {
        out.clear(); if (n == 0) return true;
        vector<vector<int>> uses(N);
        for (int i = 0; i < n; i++) {
            const auto& d = opts[sSeq[i]][sCh[sSeq[i]]];
            uses[d.p].push_back(i);
            if (d.q != d.p) uses[d.q].push_back(i);
        }
        vector<int> ancCost(N, 0);
        for (int i = 0; i < n; i++) {
            int x = sSeq[i]; const auto& d = opts[x][sCh[x]];
            ancCost[x] = min(30, 1 + ancCost[d.p] + (d.q != d.p ? ancCost[d.q] : 0));
        }

        vector<int> loc(N, -1), regOwner(R, -1), nextPtr(N, 0);
        vector<u8> pinned(N, 0), protect(N, 0);
        u64 freeMask = (R == 64) ? ~0ULL : ((1ULL << R) - 1ULL);
        unordered_map<u64, int> startReg;
        for (size_t r = 0; r < P.start.size(); r++) if (!startReg.count(P.start[r])) startReg[P.start[r]] = (int)r;
        for (int i = 0; i < k; i++) {
            int r = startReg[vals[i]];
            if (!uses[i].empty()) { loc[i] = r; regOwner[r] = i; pinned[i] = 1; freeMask &= ~(1ULL << r); }
        }

        vector<int> lastUse(N, -1);
        for (int i = 0; i < N; i++) if (!uses[i].empty()) lastUse[i] = uses[i].back();

        auto nextUse = [&](int u, int curStep) -> int {
            auto& U = uses[u]; int& p = nextPtr[u];
            while (p < (int)U.size() && U[p] < curStep) p++;
            return p < (int)U.size() ? U[p] : 1000000;
        };
        auto remUses = [&](int u, int curStep) -> int {
            auto& U = uses[u]; int p = nextPtr[u];
            while (p < (int)U.size() && U[p] < curStep) p++;
            return max(0, (int)U.size() - p);
        };
        auto nextUseAfter = [&](int u, int curStep) -> int {
            auto& U = uses[u]; int p = nextPtr[u];
            while (p < (int)U.size() && U[p] <= curStep) p++;
            return p < (int)U.size() ? U[p] : 1000000;
        };

        auto isLive1Op = [&](int u, int forbid) -> const Der* {
            for (const auto& d2 : opts[u]) {
                if (d2.p != forbid && d2.q != forbid && d2.p != u && d2.q != u && loc[d2.p] >= 0 && loc[d2.q] >= 0) return &d2;
            }
            return nullptr;
        };

        // Check if node u is 1-op or 2-op rematerializable AT ITS NEXT USE `nu` (parents still live at `nu` -> ZERO cascade!)
        auto rematCostAtNextUse = [&](int u, int nu) -> int {
            auto aliveAt = [&](int v) -> bool { return loc[v] >= 0 && (pinned[v] || lastUse[v] >= nu); };
            for (const auto& d2 : opts[u]) {
                if (d2.p != u && d2.q != u && aliveAt(d2.p) && aliveAt(d2.q)) return 1;
            }
            for (const auto& d2 : opts[u]) {
                if (d2.p == u || d2.q == u) continue;
                if (aliveAt(d2.p)) {
                    for (const auto& d3 : opts[d2.q])
                        if (d3.p != u && d3.q != u && d3.p != d2.q && d3.q != d2.q && aliveAt(d3.p) && aliveAt(d3.q)) return 2;
                }
                if (aliveAt(d2.q)) {
                    for (const auto& d3 : opts[d2.p])
                        if (d3.p != u && d3.q != u && d3.p != d2.p && d3.q != d2.p && aliveAt(d3.p) && aliveAt(d3.q)) return 2;
                }
            }
            if (isLive1Op(u, u)) return 3;
            return min(25, ancCost[u]);
        };

        auto allocReg = [&](int curStep) -> int {
            if (freeMask == 0) {
                for (int r = 0; r < R; r++) {
                    int u = regOwner[r];
                    if (u >= 0 && !pinned[u] && !protect[u] && nextUse(u, curStep) >= 1000000) {
                        loc[u] = -1; regOwner[r] = -1; freeMask |= (1ULL << r);
                    }
                }
            }
            if (freeMask != 0) return __builtin_ctzll(freeMask);
            int bestR = -1; double bestSc = -1e18;
            for (int r = 0; r < R; r++) {
                int u = regOwner[r];
                if (u < 0 || pinned[u] || protect[u]) continue;
                int nu = nextUse(u, curStep);
                if (nu <= curStep) continue; // NEVER evict needed at curStep!
                int ru = max(1, remUses(u, curStep));
                int rc = rematCostAtNextUse(u, nu);
                double bonus = (rc == 1 && ru == 1) ? 300.0 : (rc == 1 ? 160.0 / ru : (rc == 2 && ru == 1 ? 150.0 : 0.0));
                double sc = (double)(nu - curStep) - costWeight * (double)rc * (double)min(ru, 4) + bonus;
                if (sc > bestSc) { bestSc = sc; bestR = r; }
            }
            if (bestR < 0) {
                for (int r = 0; r < R; r++) {
                    int u = regOwner[r];
                    if (u >= 0 && !pinned[u] && !protect[u]) { bestR = r; break; }
                }
            }
            if (bestR < 0) return -1;
            int ev = regOwner[bestR];
            loc[ev] = -1; regOwner[bestR] = -1; freeMask |= (1ULL << bestR);
            return bestR;
        };

        auto ensureReg = [&](auto&& self, int u, int curStep, int depth) -> bool {
            if (loc[u] >= 0) return true;
            if (u < k || depth > 28 || out.size() > 1600) return false;
            // 1. Prefer 1-op live derivation!
            const Der* dp = isLive1Op(u, u);
            // 2. Else prefer 2-op live derivation (one live operand + one 1-op live operand)!
            if (!dp) {
                for (const auto& d2 : opts[u]) {
                    if (d2.p == u || d2.q == u) continue;
                    if ((loc[d2.p] >= 0 && isLive1Op(d2.q, u)) || (loc[d2.q] >= 0 && isLive1Op(d2.p, u))) { dp = &d2; break; }
                }
            }
            if (!dp) dp = &opts[u][sCh[u]];
            const auto& d = *dp;
            // Materialize missing operands cleanly
            if (loc[d.p] < 0) {
                if (loc[d.q] >= 0) protect[d.q]++;
                bool okp = self(self, d.p, curStep, depth + 1);
                if (loc[d.q] >= 0) protect[d.q]--;
                if (!okp) return false;
            }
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

        auto freeIfDead = [&](int u, int step) {
            if (u >= 0 && loc[u] >= 0 && !pinned[u] && !protect[u] && nextUseAfter(u, step) >= 1000000) {
                int r = loc[u]; loc[u] = -1; regOwner[r] = -1; freeMask |= (1ULL << r);
            }
        };

        for (int i = 0; i < n; i++) {
            int x = sSeq[i];
            const auto& d0 = opts[x][sCh[x]];
            if (loc[x] >= 0) {
                freeIfDead(d0.p, i);
                if (d0.q != d0.p) freeIfDead(d0.q, i);
                continue;
            }
            // Dynamic live-operand derivation choice: if planned operand was evicted, pick a 0-remat (both live) or 1-remat alternative!
            const Der* dp = &d0;
            if (loc[d0.p] < 0 || loc[d0.q] < 0) {
                const Der* bestLive = nullptr;
                int bestDies = -1;
                for (const auto& d2 : opts[x]) {
                    if (d2.p == x || d2.q == x) continue;
                    if (loc[d2.p] >= 0 && loc[d2.q] >= 0) {
                        int dies = (!pinned[d2.p] && nextUseAfter(d2.p, i) >= 1000000)
                                 + (d2.q != d2.p && !pinned[d2.q] && nextUseAfter(d2.q, i) >= 1000000);
                        if (dies > bestDies) { bestDies = dies; bestLive = &d2; }
                    }
                }
                if (bestLive) dp = bestLive;
                else {
                    for (const auto& d2 : opts[x]) {
                        if (d2.p == x || d2.q == x) continue;
                        if ((loc[d2.p] >= 0 && isLive1Op(d2.q, x)) || (loc[d2.q] >= 0 && isLive1Op(d2.p, x))) {
                            dp = &d2; break;
                        }
                    }
                }
            }
            const auto& d = *dp;
            if (loc[d.p] < 0) {
                if (loc[d.q] >= 0) protect[d.q]++;
                bool okp = ensureReg(ensureReg, d.p, i, 0);
                if (loc[d.q] >= 0) protect[d.q]--;
                if (!okp) return false;
            }
            protect[d.p]++;
            bool okq = ensureReg(ensureReg, d.q, i, 0);
            if (!okq) { protect[d.p]--; return false; }
            protect[d.q]++;
            int rp = loc[d.p], rq = loc[d.q];
            bool freeP = (!pinned[d.p] && nextUseAfter(d.p, i) >= 1000000);
            bool freeQ = (d.q != d.p && !pinned[d.q] && nextUseAfter(d.q, i) >= 1000000);
            if (freeP) { loc[d.p] = -1; regOwner[rp] = -1; freeMask |= (1ULL << rp); }
            if (freeQ) { loc[d.q] = -1; regOwner[rq] = -1; freeMask |= (1ULL << rq); }
            if (dp != &d0) {
                if (d0.p != d.p && d0.p != d.q) freeIfDead(d0.p, i);
                if (d0.q != d.p && d0.q != d.q && d0.q != d0.p) freeIfDead(d0.q, i);
            }
            int rd = allocReg(i);
            protect[d.p]--; protect[d.q]--;
            if (rd < 0) return false;
            out.push_back({d.op, rp, rq, rd});
            if (nextUseAfter(x, i) < 1000000) { loc[x] = rd; regOwner[rd] = x; freeMask &= ~(1ULL << rd); }
        }
        return validateProg(P, out) == (int)out.size();
    }

    int bestRematSeen = 1 << 30, bestPeakSeen = 999;

    bool rescue(const vector<u64>& fullSet, int targetBeat, vector<Ins>& bestOut, double secs, Rng& rng) {
        if (!buildGraph(fullSet)) return false;
        if (n >= targetBeat) return false;
        double tEnd = nowSec() + secs;
        int bestLen = targetBeat;
        bestRematSeen = 1 << 30; bestPeakSeen = 999;

        auto notePeak = [&]() {
            int pk = 0; for (int i = 0; i < n; i++) pk = max(pk, c[i] + 1);
            bestPeakSeen = min(bestPeakSeen, pk);
        };
        auto tryRematVariants = [&](const vector<int>& sSeq, const vector<int>& sCh) {
            for (double w : {12.0, 22.0, 38.0}) {
                vector<Ins> ro;
                if (emitProgRemat2Op(sSeq, sCh, ro, w)) {
                    bestRematSeen = min(bestRematSeen, (int)ro.size());
                    if ((int)ro.size() < bestLen) { bestLen = (int)ro.size(); bestOut = move(ro); }
                }
            }
        };

        // 1. Reverse-Beam (width 256!) across 3 derivation modes + short SA polish!
        for (int m = 0; m < 3 && nowSec() < tEnd && bestLen > n; m++) {
            if (!initDer(rng, m)) continue;
            if (reverseBeamSchedule(256, rng)) {
                notePeak();
                if (ov == 0 && emitProgExact(bestOut)) return true;
                tryRematVariants(seq, ch);
                if (anneal(80000, 5.0, 0.2, min(tEnd, nowSec() + secs * 0.25), rng) && emitProgExact(bestOut)) return true;
                notePeak();
                tryRematVariants(seq, ch);
            }
        }

        // 2. Multi-restart Cone-Greedy + Deep SA + 2-op Remat on every local minimum!
        i64 its = 120000;
        for (int t = 0; t < 40 && nowSec() < tEnd && bestLen > n; t++) {
            if (!initDer(rng, t % 3)) continue;
            double bc = 1e18; vector<int> bs, bch;
            for (int g = 0; g < 10; g++) {
                if (g && g % 3 == 0) initDer(rng, (t + g) % 3);
                coneGreedy(g == 0 ? 0.0 : 0.4 + 2.0 * rng.u(), rng); fullEval();
                if (cur < bc) { bc = cur; bs = seq; bch = ch; }
                if (ov == 0) break;
            }
            seq = bs; ch = bch;
            bool ok = (ov == 0) || anneal(its, 10.0, 0.2, tEnd, rng);
            notePeak();
            if (ok && emitProgExact(bestOut)) return true;
            tryRematVariants(seq, ch);
            if (t && t % 3 == 0) its = min<i64>(its * 2, 1000000);
        }
        return !bestOut.empty() && (int)bestOut.size() < targetBeat;
    }
};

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
        size_t c3 = line.find(',', b2), c4 = line.find(',', c3 + 1);
        p.L = stoull(line.substr(c3 + 1, c4 - c3 - 1)); p.regs = stoi(line.substr(c4 + 1));
        out[id] = p;
    }
    return out;
}
static map<string, int> loadLengths(const string& csvPath) {
    map<string, int> out; ifstream f(csvPath); string line; getline(f, line);
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(','); string id = line.substr(0, c1);
        int cnt = 0; size_t p = c1; while ((p = line.find('[', p + 1)) != string::npos) cnt++;
        out[id] = max(0, cnt - 1);
    }
    return out;
}

int main(int argc, char** argv) {
    string puzPath, bestCsv, rawIn, outPath;
    double secs = 8.0; int threads = 3; u64 seed = 20261226ULL;
    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--best") bestCsv = nx();
        else if (a == "--in") rawIn = nx();
        else if (a == "--out") outPath = nx();
        else if (a == "--secs") secs = stod(nx());
        else if (a == "--threads") threads = min(3, max(1, stoi(nx())));
        else if (a == "--seed") seed = stoull(nx());
    }
    auto Pmap = loadPuzzles(puzPath);
    auto curLen = loadLengths(bestCsv);

    // Parse all V/U raw value sets (keep shortest distinct raw sets per puzzle strictly < curLen)
    map<string, vector<vector<u64>>> rawSets;
    {
        ifstream f(rawIn); string line;
        while (getline(f, line)) {
            if (line.empty()) continue;
            if (line[0] != 'V' && line[0] != 'U') continue;
            stringstream ss(line); string tag, pid; ss >> tag >> pid;
            int cnt = 0;
            if (tag == "V") ss >> cnt;
            else { int oldO; ss >> oldO >> cnt; }
            vector<u64> vs; u64 v;
            while (ss >> v) vs.push_back(v);
            if (!Pmap.count(pid)) continue;
            int curB = curLen.count(pid) ? curLen[pid] : 9999;
            // Count distinct non-start values
            unordered_set<u64> stS(Pmap[pid].start.begin(), Pmap[pid].start.end());
            unordered_set<u64> ex; for (u64 x : vs) if (!stS.count(x)) ex.insert(x);
            if ((int)ex.size() < curB) rawSets[pid].push_back(vs);
        }
    }

    vector<pair<string, vector<vector<u64>>>> work(rawSets.begin(), rawSets.end());
    printf("WAVE4 RESCUER (Reverse-Beam-256 + 2-Op Remat + Belady Min-Cut): %zu trapped puzzles | secs=%.1f | threads=%d\n",
           work.size(), secs, threads);
    fflush(stdout);

    atomic<size_t> nextIdx(0); mutex mtx; int rescued = 0, totSaved = 0;
    FILE* fo = outPath.empty() ? nullptr : fopen(outPath.c_str(), "w");

    auto worker = [&]() {
        for (;;) {
            size_t wi = nextIdx++; if (wi >= work.size()) break;
            const string& pid = work[wi].first;
            const Puzzle& P = Pmap[pid];
            int origLen = curLen[pid];
            int bestL = origLen;
            vector<Ins> bestProg;
            auto sets = work[wi].second;
            sort(sets.begin(), sets.end(), [](auto& a, auto& b) { return a.size() < b.size(); });
            if (sets.size() > 3) sets.resize(3);
            Rng rng(seed ^ (wi * 1000003ULL + 17));
            int minRem = 1 << 30, minPk = 999;
            for (const auto& S : sets) {
                Rescuer rsc(P); vector<Ins> out;
                bool ok = rsc.rescue(S, bestL, out, secs / sets.size(), rng);
                minRem = min(minRem, rsc.bestRematSeen);
                minPk = min(minPk, rsc.bestPeakSeen);
                if (ok && (int)out.size() < bestL) {
                    bestL = (int)out.size(); bestProg = move(out);
                }
            }
            lock_guard<mutex> lk(mtx);
            if (bestL < origLen && validateProg(P, bestProg) == bestL) {
                rescued++; totSaved += (origLen - bestL);
                printf("  RESCUED %s: %d -> %d (-%d ops!! raw=%zu pk=%d)\n", pid.c_str(), origLen, bestL, origLen - bestL, sets[0].size(), minPk);
                fflush(stdout);
                if (fo) {
                    fprintf(fo, "R %s %d %d\n", pid.c_str(), origLen, bestL);
                    for (auto& I : bestProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                    fflush(fo);
                }
            } else {
                printf("  unrescued %s: orig=%d (raw=%zu bestRemat=%d bestPeak=%d)\n", pid.c_str(), origLen, sets[0].size(), minRem < (1<<29) ? minRem : -1, minPk);
                fflush(stdout);
            }
        }
    };
    vector<thread> th; for (int t = 0; t < threads; t++) th.emplace_back(worker);
    for (auto& t : th) t.join();
    if (fo) fclose(fo);
    printf("RESCUE DONE: rescued=%d/%zu puzzles | TOTAL RESCUED = -%d OPS!\n", rescued, work.size(), totSaved);
    return 0;
}
