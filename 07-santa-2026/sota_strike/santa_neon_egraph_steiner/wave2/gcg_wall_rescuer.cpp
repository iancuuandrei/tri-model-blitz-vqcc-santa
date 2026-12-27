#define main gc_upstream_unused
#include "gcg.cpp"
#undef main

struct SpillRepair : Repair {
    using Repair::Repair;

    bool spillAdd(int maxCost) {
        if (w.cost() >= maxCost) return false;
        w.syncPairs();
        if (w.pt.cand.empty() || !w.canAdd()) return false;
        u64 v = w.pt.cand[w.rng(w.pt.cand.size())];
        if (v == 1 || v > w.L || w.look(v) >= 0) return false;
        w.enumerate(v);
        bool d = false;
        for (auto& r : w.rel) if (w.relDerives(r)) { d = true; break; }
        if (!d || w.rel.size() < 2) return false;
        w.ensureR();
        int a = w.addFull(v);
        double pm = -1, um = 1e18;
        int t = w.sup[a];
        if (t >= 0) for (int y : {w.ta[t], w.tb[t], w.tc[t]}) if (y != a) pm = max(pm, w.posv[y]);
        for (int t2 : w.inc[a]) for (int y : {w.ta[t2], w.tb[t2], w.tc[t2]}) if (y != a && w.posv[y] > pm) um = min(um, w.posv[y]);
        w.posv[a] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * w.rng.u()) : pm + 0.5;
        w.rAdded(a);
        return true;
    }

    bool runSpill(vector<Ins>& out, double secs, int allow, double coldSecs = 0.6) {
        double t0 = clk();
        if (coldSecs > 0 && s.run(out, coldSecs)) return true;
        s.restoreBest();
        int c0 = w.cost();
        int maxCost = c0 + max(0, allow);
        w.best = c0;
        w.gBest = 0;
        w.cap = max(0, allow);
        w.rbUpP = (allow > 0) ? 0.14 : 0.0;
        w.pUpCur = 0;
        bool gm = w.gcMode;
        w.gcMode = false;
        LAM = (allow > 0) ? 1.8 : 8.0;
        Thi = 3.5; Tlo = 0.25;
        remember();
        double e = s.cur;
        e0 = eBest = e;
        vector<u64> snap = w.curSetOrdered();
        unordered_map<u64, double> pv;
        auto save = [&]() { pv.clear(); for (int i = 0; i < w.nal; i++) pv[w.av[i]] = w.posv[w.al[i]]; };
        save();
        unordered_map<u64, pair<u64, u64>> dv;
        auto saveD = [&]() {
            dv.clear();
            for (int i = 0; i < w.nal; i++) {
                int x = w.al[i]; auto d = der[x];
                if (d.first >= 0 && w.alive[d.first] && w.alive[d.second]) dv[w.av[i]] = {w.val[d.first], w.val[d.second]};
            }
        };
        saveD();

        while (clk() - t0 < secs) {
            double frac = (clk() - t0) / secs;
            double T = Thi * pow(Tlo / Thi, frac);
            steps++;
            int want = 1 + (int)w.rng(3), got = 0;
            for (int g = 0; g < 3500 && got < want; g++) {
                prop++;
                int r = (int)w.rng(100);
                if (allow > 0 && w.cost() < maxCost && r < 18) {
                    got += spillAdd(maxCost);
                } else if (r < 28) {
                    ll a0 = w.stRbAcc;
                    w.rebuildMove();
                    got += (w.stRbAcc != a0);
                } else {
                    got += neutralSwap();
                }
            }
            if (w.cost() > maxCost) {
                w.loadSet(snap);
                continue;
            }
            bool ok = got > 0 && warmInit();
            double e1 = 1e18;
            if (ok) {
                bool f = s.anneal(warmIts, sT0, sT1, 1e18);
                e1 = s.cur + LAM * (w.cost() - c0);
                if (f && w.cost() <= maxCost && emitIf(out)) {
                    w.gcMode = gm;
                    eBest = 0;
                    return true;
                }
            }
            if (ok && (e1 <= e || w.rng.u() < exp((e - e1) / T))) {
                acc++; e = e1; eBest = min(eBest, e);
                remember(); snap = w.curSetOrdered(); save(); saveD();
            } else {
                w.loadSet(snap);
                for (int i = 0; i < w.nal; i++) {
                    int x = w.al[i];
                    auto it = pv.find(w.av[i]);
                    if (it != pv.end()) w.posv[x] = it->second;
                    der[x] = {-1, -1};
                    auto jt = dv.find(w.av[i]);
                    if (jt != dv.end()) der[x] = {w.look(jt->second.first), w.look(jt->second.second)};
                }
            }
        }
        w.gcMode = gm;
        return false;
    }
};

struct UTask {
    string id;
    int curLen;
    vector<vector<u64>> sets;
};

int main(int argc, char** argv) {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    string puzPath, uPath, curCsv, outPath;
    double secsPerPuz = 12.0;
    int threads = 3, maxAllow = 3;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--ufile") uPath = nx();
        else if (a == "--cur") curCsv = nx();
        else if (a == "--out") outPath = nx();
        else if (a == "--secs") secsPerPuz = stod(nx());
        else if (a == "--allow") maxAllow = stoi(nx());
        else if (a == "--threads") threads = min(3, stoi(nx()));
    }
    auto P = loadPuzzles(puzPath);
    unordered_map<string, int> curLen;
    {
        ifstream f(curCsv);
        string line; getline(f, line);
        while (getline(f, line)) {
            if (line.empty()) continue;
            auto c = line.find(',');
            if (c == string::npos) continue;
            string id = line.substr(0, c);
            // count '[' - 1 in JSON array of arrays
            int cnt = 0;
            for (size_t j = c + 1; j < line.size(); ++j) if (line[j] == '[') cnt++;
            curLen[id] = max(0, cnt - 1);
        }
    }
    unordered_map<string, vector<vector<u64>>> uMap;
    unordered_map<string, unordered_set<u64>> seenH;
    {
        ifstream f(uPath);
        string line;
        while (getline(f, line)) {
            if (line.empty() || line[0] != 'U') continue;
            istringstream iss(line);
            string tag, id; int oldL, uL;
            iss >> tag >> id >> oldL >> uL;
            if (!curLen.count(id) || uL >= curLen[id]) continue;
            vector<u64> vs; u64 x;
            while (iss >> x) vs.push_back(x);
            if ((int)vs.size() != uL) continue;
            u64 h = 1469598103934665603ULL;
            for (u64 v : vs) { h ^= v; h *= 1099511628211ULL; }
            if (seenH[id].insert(h).second) uMap[id].push_back(move(vs));
        }
    }
    vector<UTask> tasks;
    for (auto& [id, vecs] : uMap) {
        sort(vecs.begin(), vecs.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
        if (vecs.size() > 6) vecs.resize(6);
        tasks.push_back({id, curLen[id], move(vecs)});
    }
    sort(tasks.begin(), tasks.end(), [](const UTask& a, const UTask& b) {
        return (a.curLen - (int)a.sets[0].size()) > (b.curLen - (int)b.sets[0].size());
    });
    gCpuClk = false;
    FILE* fo = fopen(outPath.c_str(), "w");
    atomic<size_t> nextIdx{0};
    atomic<int> doneCnt{0}, totSaved{0}, beatCnt{0};
    mutex mtx;
    printf("=== NEON WAVE2 SPILL-BREAKER WALL RESCUER ===\nTasks=%zu secs/puz=%.1f maxAllow=%d threads=%d\n",
           tasks.size(), secsPerPuz, maxAllow, threads);
    fflush(stdout);

    auto worker = [&]() {
        while (true) {
            size_t ti = nextIdx.fetch_add(1);
            if (ti >= tasks.size()) break;
            const UTask& T = tasks[ti];
            const Puzzle& p = P.at(T.id);
            int bestLen = T.curLen;
            vector<Ins> bestProg;
            double pt0 = nowSec();

            auto w = make_unique<GC>(p, (ti + 1) * 99999989ULL + 20261225ULL);
            w->oDeep = 1; w->oH = 1; w->oM = 200; w->oRmCap = 9;

            // Try shortest sets first; for each set run allow=0, then spill-breaker allow=min(maxAllow, bestLen-1-sz)
            for (size_t si = 0; si < T.sets.size(); ++si) {
                double el = nowSec() - pt0;
                if (el >= secsPerPuz) break;
                const auto& vs = T.sets[si];
                int sz = (int)vs.size();
                if (sz >= bestLen) continue;
                if (sz + p.start.size() + 15 >= MV) continue;
                double rem = secsPerPuz - el;
                double bud = rem / (double)(T.sets.size() - si);
                bud = max(bud, min(rem, 3.0));

                // Phase A: allow=0 (zero overhead)
                if (w->loadSet(vs)) {
                    vector<Ins> out;
                    SpillRepair rep(*w);
                    double b0 = (bestLen - 1 > sz) ? bud * 0.45 : bud;
                    if (rep.runSpill(out, b0, 0, min(0.6, b0 * 0.25))) {
                        if ((int)out.size() < bestLen && validateProg(p, out) == (int)out.size()) {
                            bestLen = (int)out.size();
                            bestProg = move(out);
                            continue;
                        }
                    }
                }
                // Phase B: Spill-breaker allow=1..maxAllow
                int allow = min(maxAllow, bestLen - 1 - sz);
                double rem2 = secsPerPuz - (nowSec() - pt0);
                if (allow >= 1 && rem2 > 0.8 && w->loadSet(vs)) {
                    vector<Ins> out;
                    SpillRepair rep(*w);
                    double b1 = min(rem2, bud * 0.55);
                    if (rep.runSpill(out, b1, allow, 0.0)) {
                        if ((int)out.size() < bestLen && validateProg(p, out) == (int)out.size()) {
                            bestLen = (int)out.size();
                            bestProg = move(out);
                        }
                    }
                }
            }

            int saved = T.curLen - bestLen;
            if (saved > 0) {
                totSaved.fetch_add(saved);
                beatCnt.fetch_add(1);
            }
            int dc = doneCnt.fetch_add(1) + 1;
            lock_guard<mutex> lk(mtx);
            if (saved > 0 && fo) {
                fprintf(fo, "R %s %d %d\n", T.id.c_str(), T.curLen, bestLen);
                for (const auto& I : bestProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                fflush(fo);
            }
            printf("[%2d/%2zu] %s: cur=%d minU=%zu -> %d (save=%d, tot_saved=%d, beats=%d) %.1fs\n",
                   dc, tasks.size(), T.id.c_str(), T.curLen, T.sets[0].size(), bestLen, saved,
                   totSaved.load(), beatCnt.load(), nowSec() - pt0);
            fflush(stdout);
        }
    };
    vector<thread> ths;
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
    if (fo) fclose(fo);
    printf("=== WALL RESCUER DONE: beats=%d/%zu | TOTAL VERIFIED SAVED = -%d ops ===\n",
           beatCnt.load(), tasks.size(), totSaved.load());
    return 0;
}
