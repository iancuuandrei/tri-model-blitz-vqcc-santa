#define main gc_upstream_unused
#include "gcg.cpp"
#undef main

int main(int argc, char** argv) {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    string puzPath, jobPath, outPath, rawPath;
    double secs = 45.0, shi = 2.8, slo = 0.015, rb = 0.42, ghot = 0.65, shr = 0.04, repSecs = 10.0;
    int threads = 3, cycN = 1, oM = 200;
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
        else if (a == "--cyc") cycN = stoi(nx());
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
    gCpuClk = false;
    FILE* fo = outPath.empty() ? nullptr : fopen(outPath.c_str(), "w");
    FILE* fr = rawPath.empty() ? nullptr : fopen(rawPath.c_str(), "w");
    atomic<size_t> nextIdx{0};
    atomic<int> doneCnt{0}, totSaved{0}, totRawSaved{0}, beatCnt{0};
    mutex mtx;
    double tAll0 = nowSec();
    printf("=== NEON WAVE2 CLEAN-ROOM GCG COOLER ===\nJobs=%zu secs=%.1f shi=%.2f slo=%.3f rb=%.2f ghot=%.2f shr=%.2f rep=%.1f threads=%d\n",
           jobs.size(), secs, shi, slo, rb, ghot, shr, repSecs, threads);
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

            auto w = make_unique<GC>(p, J.seed * 1315423911ULL + seedOff);
            w->shi = shi; w->slo = slo; w->rbShare = rb; w->gHot = ghot; w->gPriv = 1;
            w->shrShare = shr; w->shrS = 1.0;
            w->oDeep = 1; w->oH = 1; w->oM = oM; w->oRmCap = 9;
            w->cap = 3; w->rbUpP = 0.085; w->repSecs = repSecs;
            w->cycT = secs / max(1, cycN);
            if (!w->loadSet(S)) continue;
            w->startLen = (int)J.prog.size();
            w->best = w->startLen;
            w->bestSet = w->curSetOrdered();
            w->jobSeed = J.seed;

            double jobSecs = (J.secs > 0) ? J.secs : secs;
            w->cycT = jobSecs / max(1, cycN);
            w->runGC(jobSecs);
            w->endBest = w->best;
            // Smart Top-2 Repair: give real repair budget (>=2.5s each, coldSecs=0.25) to shortest 2 unfit sets!
            {
                int lim = min(w->best, w->shrBest);
                vector<vector<u64>> to_rep;
                for (auto& [sz, vecs] : w->raw) {
                    if (sz >= lim) break;
                    for (auto& vs : vecs) { if (to_rep.size() < 2) to_rep.push_back(vs); }
                }
                double rt0 = clk();
                for (size_t ri = 0; ri < to_rep.size(); ++ri) {
                    double rest = repSecs - (clk() - rt0);
                    if (rest < 0.8) break;
                    double bud = rest / (double)(to_rep.size() - ri);
                    if (!w->loadSet(to_rep[ri])) continue;
                    vector<Ins> out;
                    Repair rep(*w);
                    const int b0 = w->best; const auto s0 = w->bestSet;
                    bool fit = rep.run(out, bud, min(0.35, bud * 0.2));
                    w->best = b0; w->bestSet = s0;
                    if (fit && (int)out.size() < lim && validateProg(p, out) == (int)out.size()) {
                        w->best = (int)out.size(); w->bestProg = out; w->bestSet = w->curSetOrdered();
                        break;
                    }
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

            // Collect top 4 smallest unscheduled raw sets < bestLen (for LLVM Remat + Union E-Graph Rescue!)
            vector<pair<int, vector<u64>>> rawDump;
            for (auto& [sz, vecs] : w->raw) {
                if (sz >= bestLen) break;
                for (auto& vs : vecs) {
                    if (rawDump.size() < 4) rawDump.push_back({sz, vs});
                }
            }
            w->gcMode = false; w->pruneAll(-1);
            int curC = w->cost();
            if (curC < bestLen && rawDump.size() < 5) rawDump.push_back({curC, w->curSetOrdered()});

            int sv = w->startLen - bestLen;
            int rawMinSz = min(bestLen, w->rawMin < (1 << 29) ? w->rawMin : bestLen);
            int rsv = w->startLen - rawMinSz;
            totSaved += sv; totRawSaved += rsv;
            if (sv > 0) beatCnt++;
            int dc = doneCnt.fetch_add(1) + 1;

            lock_guard<mutex> lk(mtx);
            if (fo && !bestProg.empty()) {
                fprintf(fo, "R %s %d %d\n", J.id.c_str(), w->startLen, (int)bestProg.size());
                for (const auto& I : bestProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                fflush(fo);
            }
            if (fr && !rawDump.empty()) {
                for (auto& [sz, vs] : rawDump) {
                    fprintf(fr, "U %s %d %d", J.id.c_str(), w->startLen, (int)vs.size());
                    for (u64 v : vs) fprintf(fr, " %llu", (unsigned long long)v);
                    fprintf(fr, "\n");
                }
                fflush(fr);
            }
            printf("[%3d/%zu %5.0fs] %-11s %3d -> %3d (-%2d) | rawMin=%3d (-%2d) | rb=%6lld unfit=%3lld | tot_sched=-%d tot_raw=-%d\n",
                   dc, jobs.size(), nowSec() - tAll0, J.id.c_str(), w->startLen, bestLen, sv,
                   rawMinSz, rsv, w->nRb, w->nUnfit, totSaved.load(), totRawSaved.load());
            fflush(stdout);
        }
    };

    vector<thread> ths;
    for (int t = 0; t < threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
    if (fo) fclose(fo);
    if (fr) fclose(fr);
    printf("=== GCG WAVE2 DONE in %.1fs | beat=%d/%zu | sched_saved=-%d | raw_potential=-%d ===\n",
           nowSec() - tAll0, beatCnt.load(), jobs.size(), totSaved.load(), totRawSaved.load());
    return 0;
}
