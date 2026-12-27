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

    bool runSpill(vector<Ins>& out, double secs, int allow, double coldSecs = 0.4) {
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
            if (w.cost() > maxCost) { w.loadSet(snap); continue; }
            bool ok = got > 0 && warmInit();
            double e1 = 1e18;
            if (ok) {
                bool f = s.anneal(warmIts, sT0, sT1, 1e18);
                e1 = s.cur + LAM * (w.cost() - c0);
                if (f && w.cost() <= maxCost && emitIf(out)) {
                    w.gcMode = gm; eBest = 0; return true;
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

int main(int argc, char** argv) {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    string puzPath, jobPath, outPath, rawPath;
    double secs = 30.0, shi = 2.8, slo = 0.002, rb = 0.52, ghot = 0.65, shr = 0.06, repSecs = 2.0, ptSl = 0.05;
    int threads = 3, cycN = 3, oM = 260, rmCap = 10, plan = 0, ptN = 8, maxAllow = 3, oPref = 0, oT3 = 0;
    u64 seedOff = 20261225ULL;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--puzzles") puzPath = nx();
        else if (a == "--jobs") jobPath = nx();
        else if (a == "--out") outPath = nx();
        else if (a == "--rawout") rawPath = nx();
        else if (a == "--secs") secs = stod(nx());
        else if (a == "--shi") shi = stod(nx());
        else if (a == "--slo") slo = stod(nx());
        else if (a == "--rb") rb = stod(nx());
        else if (a == "--ghot") ghot = stod(nx());
        else if (a == "--shr") shr = stod(nx());
        else if (a == "--repair") repSecs = stod(nx());
        else if (a == "--threads") threads = min(3, stoi(nx()));
        else if (a == "--seed") seedOff = stoull(nx());
        else if (a == "--M") oM = stoi(nx());
        else if (a == "--rmcap") rmCap = stoi(nx());
        else if (a == "--cyc") cycN = stoi(nx());
        else if (a == "--plan") plan = stoi(nx());
        else if (a == "--ptn") ptN = stoi(nx());
        else if (a == "--ptsl") ptSl = stod(nx());
        else if (a == "--allow") maxAllow = stoi(nx());
        else if (a == "--pref") oPref = stoi(nx());
        else if (a == "--t3") oT3 = stoi(nx());
    }
    auto P = loadPuzzles(puzPath);
    vector<Job> jobs;
    {
        ifstream f(jobPath); string tag;
        while (f >> tag) {
            if (tag != "J") break;
            Job j; int n; f >> j.id >> j.secs >> j.seed >> n;
            j.prog.resize(n);
            for (auto& x : j.prog) { string op; f >> op >> x.a >> x.b >> x.d; x.op = op[0]; }
            jobs.push_back(move(j));
        }
    }
    Cfg cfg;
    cfg.name = (plan == 3) ? "pt" : (plan == 2 ? "chain" : "mc");
    cfg.kv["shi"] = shi; cfg.kv["slo"] = slo; cfg.kv["rb"] = rb;
    cfg.kv["g"] = ghot; cfg.kv["gpriv"] = 1; cfg.kv["shr"] = shr; cfg.kv["shrs"] = 1.0;
    cfg.kv["plan"] = plan; cfg.kv["n"] = ptN; cfg.kv["sl"] = ptSl;
    cfg.kv["deep"] = 1; cfg.kv["h"] = 1; cfg.kv["M"] = oM; cfg.kv["rmcap"] = rmCap;
    cfg.kv["pref"] = oPref; cfg.kv["t3"] = oT3;

    gCpuClk = false;
    FILE* fo = outPath.empty() ? nullptr : fopen(outPath.c_str(), "w");
    FILE* fr = rawPath.empty() ? nullptr : fopen(rawPath.c_str(), "w");
    atomic<size_t> nextIdx{0};
    atomic<int> doneCnt{0}, totSaved{0}, totRawSaved{0}, beatCnt{0};
    mutex mtx;
    double tAll0 = nowSec();
    printf("=== NEON WAVE3 CLEAN-ROOM GCG/PT/SPILL ENGINE ===\nJobs=%zu plan=%d(ptN=%d,cyc=%d) secs=%.1f shi=%.2f slo=%.4f rb=%.2f M=%d rmcap=%d shr=%.2f rep=%.1f allow=%d threads=%d\n",
           jobs.size(), plan, ptN, cycN, secs, shi, slo, rb, oM, rmCap, shr, repSecs, maxAllow, threads);
    fflush(stdout);

    auto worker = [&]() {
        while (true) {
            size_t ji = nextIdx.fetch_add(1);
            if (ji >= jobs.size()) break;
            const Job& J = jobs[ji];
            const Puzzle& p = P.at(J.id);
            vector<u64> R(48, 0), S;
            for (size_t i = 0; i < p.start.size(); ++i) R[i] = p.start[i];
            for (const auto& I : J.prog) {
                u64 x = R[I.a], y = R[I.b];
                R[I.d] = (I.op == '+') ? x + y : (I.op == '-') ? x - y : (I.op == '*') ? x * y : x / y;
                S.push_back(R[I.d]);
            }
            if (S.size() + p.start.size() + 15 >= MV) continue;

            u64 wseed = J.seed * 1315423911ULL + seedOff;
            auto w = make_unique<GC>(p, wseed);
            w->setCfg(cfg);
            w->reuseRm = false;
            w->cap = 3; w->rbUpP = 0.085; w->repSecs = repSecs;
            if (!w->loadSet(S)) continue;
            w->startLen = (int)J.prog.size();
            w->best = w->startLen;
            w->bestSet = w->curSetOrdered();
            w->jobSeed = J.seed;

            double jobSecs = (secs > 0) ? secs : ((J.secs > 0) ? J.secs : 30.0);
            w->cycT = jobSecs / max(1, cycN);
            if (plan == 3) {
                w->runPT(jobSecs, cfg, wseed);
            } else {
                w->runGC(jobSecs);
            }
            w->endBest = w->best;

            // Smart Top-2 SpillRepair: Phase A allow=0, Phase B allow=1..maxAllow
            if (repSecs > 0.5) {
                int lim = min(w->best, w->shrBest);
                vector<vector<u64>> to_rep;
                for (auto& [sz, vecs] : w->raw) {
                    if (sz >= lim) break;
                    for (auto& vs : vecs) { if (to_rep.size() < 2) to_rep.push_back(vs); }
                }
                double rt0 = clk();
                for (size_t ri = 0; ri < to_rep.size(); ++ri) {
                    double rest = repSecs - (clk() - rt0);
                    if (rest < 0.7) break;
                    double bud = rest / (double)(to_rep.size() - ri);
                    int sz = (int)to_rep[ri].size();
                    if (sz >= lim) continue;
                    const int b0 = w->best; const auto s0 = w->bestSet;
                    bool found = false;
                    // Phase A: allow=0
                    if (w->loadSet(to_rep[ri])) {
                        vector<Ins> out; SpillRepair rep(*w);
                        double bA = (maxAllow > 0 && lim - 1 > sz) ? bud * 0.45 : bud;
                        bool fit = rep.runSpill(out, bA, 0, min(0.35, bA * 0.25));
                        w->best = b0; w->bestSet = s0;
                        if (fit && (int)out.size() < lim && validateProg(p, out) == (int)out.size()) {
                            w->best = (int)out.size(); w->bestProg = out; w->bestSet = w->curSetOrdered();
                            lim = w->best; found = true;
                        }
                    }
                    // Phase B: spill-breaker allow=1..maxAllow
                    int allow = min(maxAllow, lim - 1 - sz);
                    double rest2 = repSecs - (clk() - rt0);
                    if (!found && allow >= 1 && rest2 > 0.6 && w->loadSet(to_rep[ri])) {
                        vector<Ins> out; SpillRepair rep(*w);
                        bool fit = rep.runSpill(out, min(rest2, bud * 0.55), allow, 0.0);
                        w->best = b0; w->bestSet = s0;
                        if (fit && (int)out.size() < lim && validateProg(p, out) == (int)out.size()) {
                            w->best = (int)out.size(); w->bestProg = out; w->bestSet = w->curSetOrdered();
                            lim = w->best; found = true;
                        }
                    }
                    if (found) break;
                }
            }

            int bestLen = w->startLen;
            vector<Ins> bestProg;
            if (!w->bestProg.empty() && validateProg(p, w->bestProg) == (int)w->bestProg.size() && (int)w->bestProg.size() < bestLen) {
                bestLen = (int)w->bestProg.size();
                bestProg = w->bestProg;
            }
            if (!w->shrProg.empty() && validateProg(p, w->shrProg) == (int)w->shrProg.size() && (int)w->shrProg.size() < bestLen) {
                bestLen = (int)w->shrProg.size();
                bestProg = w->shrProg;
            }

            vector<pair<int, vector<u64>>> rawDump;
            for (auto& [sz, vecs] : w->raw) {
                if (sz >= bestLen) break;
                for (auto& vs : vecs) { if (rawDump.size() < 4) rawDump.push_back({sz, vs}); }
            }
            w->gcMode = false; w->pruneAll(-1);
            int curC = w->cost();
            if (curC < bestLen && rawDump.size() < 5) rawDump.push_back({curC, w->curSetOrdered()});

            int saved = w->startLen - bestLen;
            int minRaw = min(bestLen, w->rawMin < (1 << 29) ? w->rawMin : bestLen);
            int rawSaved = w->startLen - minRaw;
            if (saved > 0) { totSaved.fetch_add(saved); beatCnt.fetch_add(1); }
            if (rawSaved > 0) totRawSaved.fetch_add(rawSaved);
            int dc = doneCnt.fetch_add(1) + 1;

            lock_guard<mutex> lk(mtx);
            if (saved > 0 && fo) {
                fprintf(fo, "R %s %d %d\n", J.id.c_str(), w->startLen, bestLen);
                for (const auto& I : bestProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                fflush(fo);
            }
            if (!rawDump.empty() && fr) {
                for (const auto& [sz, vs] : rawDump) {
                    fprintf(fr, "U %s %d %d", J.id.c_str(), w->startLen, sz);
                    for (u64 v : vs) fprintf(fr, " %llu", (unsigned long long)v);
                    fprintf(fr, "\n");
                }
                fflush(fr);
            }
            printf("[%3d/%zu %5.0fs] %s %3d -> %3d (-%2d) | rawMin=%3d (-%2d) | rb=%6lld unfit=%3lld | tot_sched=-%d tot_raw=-%d\n",
                   dc, jobs.size(), nowSec() - tAll0, J.id.c_str(), w->startLen, bestLen, saved,
                   minRaw, rawSaved, w->nRb, w->nUnfit, totSaved.load(), totRawSaved.load());
            fflush(stdout);
        }
    };

    vector<thread> ths;
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
    if (fo) fclose(fo);
    if (fr) fclose(fr);
    printf("=== GCG WAVE3 DONE in %.1fs | beat=%d/%zu | sched_saved=-%d | raw_potential=-%d ===\n",
           nowSec() - tAll0, beatCnt.load(), jobs.size(), totSaved.load(), totRawSaved.load());
    return 0;
}
