// Straddler-Targeted Relaxed Register Repair (Wave 4 v2):
// 1. Computes `stradScore[slot]` = overflow-step straddle count across all steps with live+1 > 48!
// 2. Biases `neutralSwap()` & `relaxRem()` to evict removable nodes straddling the peak overflow cut!
// 3. Allows spending up to `slack = min(8, maxCost - c0)` extra ops (cost <= bestValidLen - 1!)
//    via relaxed rebuild moves + `relaxAdd` helper insertion to shatter 49..58-reg bottlenecks!
#pragma once
#include "walk.h"
#include "sched2.h"
struct Repair {
    Walker& w; Sched2 s; double tMove = 0, tSch = 0, tLoad = 0; ll steps = 0, acc = 0, prop = 0;
    double eBest = 1e18, e0 = 0; double LAM = 1.6, Thi = 3.5, Tlo = 0.25; int warmIts = 9500; double sT0 = 1.6, sT1 = 0.2;
    vector<pair<int, int>> der;
    int stradScore[MV];
    explicit Repair(Walker& x) : w(x), s(x), der(MV, {-1, -1}) { memset(stradScore, 0, sizeof stradScore); }

    void remember() {
        auto& S = w.sc;
        memset(stradScore, 0, sizeof stradScore);
        vector<int> ovSteps;
        for (int p = 0; p < s.n; p++) if (s.c[p] + 1 > s.R) ovSteps.push_back(p);
        for (int i = 0; i < s.n; i++) {
            int x = s.seq[i]; int sl = S.slotOf[x];
            w.posv[sl] = i;
            auto& d = s.der(x);
            der[sl] = {S.slotOf[d.p], S.slotOf[d.q]};
            int lst = s.last[x];
            int sc = max(0, lst - i);
            if (!ovSteps.empty() && lst > i) {
                auto lo = upper_bound(ovSteps.begin(), ovSteps.end(), i);
                auto hi = lower_bound(ovSteps.begin(), ovSteps.end(), lst);
                if (hi > lo) sc += 12 * (int)(hi - lo);
            }
            stradScore[sl] = sc;
        }
    }

    bool warmInit() {
        w.schedBuild(); auto& S = w.sc; s.N = S.N; s.k = S.k; s.n = S.N - S.k; int N = s.N; s.ch.assign(N, -1); s.pos.assign(N, -1); s.isT.assign(N, 0); for (int i = 0; i < N; i++) s.isT[i] = w.isT[S.slotOf[i]];
        vector<int> o; for (int i = s.k; i < N; i++) o.push_back(i); sort(o.begin(), o.end(), [&](int a, int b) { return w.posv[S.slotOf[a]] < w.posv[S.slotOf[b]]; });
        vector<char> done(N, 0); for (int i = 0; i < s.k; i++) done[i] = 1; s.seq.clear();
        while (!o.empty()) { size_t k = 0; bool any = false;
            for (size_t q = 0; q < o.size(); q++) { int x = o[q]; auto& O = S.opts[x]; int pick = -1, nd = 0; bool keep = false; auto pr = der[S.slotOf[x]];
                for (int j = 0; j < (int)O.size() && !keep; j++) if (done[O[j].p] && done[O[j].q]) { if (S.slotOf[O[j].p] == pr.first && S.slotOf[O[j].q] == pr.second) { pick = j; keep = true; } else if (w.rng(++nd) == 0) pick = j; }
                if (pick >= 0) { s.ch[x] = pick; done[x] = 1; s.seq.push_back(x); any = true; } else o[k++] = x; }
            o.resize(k); if (!any) return false; }
        return true;
    }

    // Pick removable node biased toward straddlers of overflow steps!
    int pickStraddlerM(int forbid) {
        int bestU = -1, bestSc = -1;
        int tries = min(6, (int)w.nM);
        for (int g = 0; g < tries; g++) {
            int cand = w.pickM();
            if (cand == forbid) continue;
            int sc = stradScore[cand];
            if (bestU < 0 || sc > bestSc) { bestU = cand; bestSc = sc; }
        }
        return bestU;
    }

    bool neutralSwap() {
        w.syncPairs(); if (w.pt.cand.empty() || !w.canAdd()) return false;
        // Sample 2 candidates and pick the one with higher pair-count (more derivation shortcuts!)
        u64 v = w.pt.cand[w.rng(w.pt.cand.size())];
        if (w.rng(2) == 0 && w.pt.cand.size() > 4) {
            u64 v2 = w.pt.cand[w.rng(w.pt.cand.size())];
            if (w.pt.count(v2) > w.pt.count(v)) v = v2;
        }
        if (v == 1 || v > w.L || w.look(v) >= 0) return false;
        w.enumerate(v); bool d = false; for (auto& r : w.rel) if (w.relDerives(r)) { d = true; break; } if (!d || w.rel.size() < 2) return false;
        w.ensureR(); int a = w.addFull(v); double pm = -1, um = 1e18; int t = w.sup[a];
        if (t >= 0) for (int y : {w.ta[t], w.tb[t], w.tc[t]}) if (y != a) pm = max(pm, w.posv[y]);
        for (int t2 : w.inc[a]) for (int y : {w.ta[t2], w.tb[t2], w.tc[t2]}) if (y != a && w.posv[y] > pm) um = min(um, w.posv[y]);
        w.posv[a] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * w.rng.u()) : pm + 0.5; w.rAdded(a);
        auto del = [&](int u) { if (!w.tryRemove(u)) { w.touchR(); return false; } w.recZeroed = false; w.commitRemove(u); w.recZeroed = true; w.rRemoved(u); return true; };
        w.ensureR();
        int u = (w.nM > 1) ? pickStraddlerM(a) : -1;
        if (u < 0 || u == a) { if (w.Mset[a >> 6] >> (a & 63) & 1) del(a); return false; }
        bool k = del(u); w.ensureR();
        while (w.nM) {
            int nx = pickStraddlerM(-1);
            if (nx < 0 || !del(nx)) break;
            w.ensureR();
        }
        return k;
    }

    bool relaxAdd(int maxCost) {
        if (w.cost() >= maxCost) return false;
        w.syncPairs(); if (w.pt.cand.empty() || !w.canAdd()) return false;
        u64 v = w.pt.cand[w.rng(w.pt.cand.size())];
        for (int q = 0; q < 3 && w.pt.cand.size() > 8; q++) {
            u64 v2 = w.pt.cand[w.rng(w.pt.cand.size())];
            if (w.pt.count(v2) > w.pt.count(v)) v = v2;
        }
        if (v == 1 || v > w.L || w.look(v) >= 0) return false;
        w.enumerate(v); bool d = false; for (auto& r : w.rel) if (w.relDerives(r)) { d = true; break; }
        if (!d || w.rel.size() < 2) return false;
        w.ensureR(); int a = w.addFull(v);
        double pm = -1, um = 1e18; int t = w.sup[a];
        if (t >= 0) for (int y : {w.ta[t], w.tb[t], w.tc[t]}) if (y != a) pm = max(pm, w.posv[y]);
        for (int t2 : w.inc[a]) for (int y : {w.ta[t2], w.tb[t2], w.tc[t2]}) if (y != a && w.posv[y] > pm) um = min(um, w.posv[y]);
        w.posv[a] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * w.rng.u()) : pm + 0.5;
        w.rAdded(a);
        return true;
    }

    bool relaxRem() {
        w.ensureR(); if (!w.nM) return false;
        int u = pickStraddlerM(-1);
        if (u < 0 || !w.tryRemove(u)) { w.touchR(); return false; }
        w.recZeroed = false; w.commitRemove(u); w.recZeroed = true; w.rRemoved(u);
        return true;
    }

    bool emitIf(vector<Ins>& out) { s.exportOrder(); w.R = 48; return w.schedEmit(out); }

    bool run(vector<Ins>& out, double secs, int maxCost = -1, double coldSecs = 0.8) {
        double t0 = clk();
        if (s.run(out, coldSecs)) return true;
        s.restoreBest();
        int c0 = w.cost();
        if (maxCost < c0) maxCost = c0;
        int slack = min(4, max(0, maxCost - c0));
        w.best = c0; w.gBest = 0;
        w.cap = slack;
        w.rbUpP = slack > 0 ? 0.18 : 0.0;
        w.pUpCur = slack > 0 ? 0.10 : 0.0;
        bool gm = w.gcMode; w.gcMode = false;
        remember(); double e = s.cur; e0 = eBest = e;
        vector<u64> snap = w.curSetOrdered();
        unordered_map<u64, double> pv;
        auto save = [&]() { pv.clear(); for (int i = 0; i < w.nal; i++) pv[w.av[i]] = w.posv[w.al[i]]; }; save();
        unordered_map<u64, pair<u64, u64>> dv;
        auto saveD = [&]() { dv.clear(); for (int i = 0; i < w.nal; i++) { int x = w.al[i]; auto d = der[x]; if (d.first >= 0 && w.alive[d.first] && w.alive[d.second]) dv[w.av[i]] = {w.val[d.first], w.val[d.second]}; } }; saveD();

        double lamEff = slack > 0 ? LAM : 8.0;
        while (clk() - t0 < secs) {
            double T = Thi * pow(Tlo / Thi, (clk() - t0) / secs); steps++;
            int want = 1 + (int)w.rng(3), got = 0;
            double q0 = clk();
            for (int g = 0; g < 4000 && got < want; g++) {
                prop++;
                if (g % 15 == 14) {
                    ll a0 = w.stRbAcc; w.rebuildMove(); got += (w.stRbAcc != a0);
                } else if (slack > 0 && w.cost() < maxCost && (g % 80 == 79)) {
                    got += relaxAdd(maxCost);
                } else if (slack > 0 && w.cost() > c0 && (g % 20 == 17)) {
                    got += relaxRem();
                } else {
                    got += neutralSwap();
                }
            }
            if (w.cost() > maxCost) {
                w.loadSet(snap);
                continue;
            }
            double q1 = clk(); tMove += q1 - q0;
            bool ok = got > 0 && warmInit();
            double e1 = 1e18;
            if (ok) {
                bool f = s.anneal(warmIts, sT0, sT1, 1e18);
                e1 = s.cur + lamEff * max(0, w.cost() - c0);
                if (f && w.cost() <= maxCost && emitIf(out)) { w.gcMode = gm; eBest = 0; return true; }
            }
            double q2 = clk(); tSch += q2 - q1;
            if (ok && (e1 <= e || w.rng.u() < exp((e - e1) / T))) {
                acc++; e = e1; eBest = min(eBest, e); remember(); snap = w.curSetOrdered(); save(); saveD();
            } else {
                w.loadSet(snap);
                for (int i = 0; i < w.nal; i++) {
                    int x = w.al[i]; auto it = pv.find(w.av[i]); if (it != pv.end()) w.posv[x] = it->second;
                    der[x] = {-1, -1}; auto jt = dv.find(w.av[i]); if (jt != dv.end()) der[x] = {w.look(jt->second.first), w.look(jt->second.second)};
                }
            }
            tLoad += clk() - q2;
        }
        w.gcMode = gm; return false;
    }
};
