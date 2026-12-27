// cool: short grand-canonical cooling of OUR clean-room programs with a rematerialising fallback scheduler.
// The value-set library is fleongg's slow-cooling gcg.cpp (Apache-2.0, vendored in the zikuanqi repo), included
// unmodified with its own main renamed; it is never given any program except the jobs on stdin.
//
// usage: cool puzzles.csv secs shi slo rb seed tries remat < jobs
//   jobs: "J <id> <secs multiplier> <seed> <n>" then n lines "<op> <a> <b> <d>"
// output (stdout): "R <id> <old> <new>" blocks for strictly shorter valid programs
// stats (stderr): one line per job, including how many improvements needed recomputed values.
#define main gcg_upstream_main
#include "gcg.cpp"
#undef main
#include "remat.h"

static vector<remat::Op4> toOp4(const vector<Ins>& v) { vector<remat::Op4> o; for (auto& x : v) o.push_back({x.op, x.a, x.b, x.d}); return o; }
static vector<Ins> fromOp4(const vector<remat::Op4>& v) { vector<Ins> o; for (auto& x : v) o.push_back({x.op, x.a, x.b, x.d}); return o; }

int main(int argc, char** argv) {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    if (argc < 9) { cerr << "cool puzzles secs shi slo rb seed tries remat < jobs\n"; return 1; }
    auto puzzles = loadPuzzles(argv[1]);
    double secs = stod(argv[2]), shi = stod(argv[3]), slo = stod(argv[4]), rb = stod(argv[5]);
    u64 seed = stoull(argv[6]); int tries = max(1, stoi(argv[7])); int useRemat = stoi(argv[8]);
    double shr = argc > 9 ? stod(argv[9]) : 0.03;
    double repSecs = argc > 10 ? stod(argv[10]) : 0.0;   // register repair walk per cycle on unplaceable smaller sets
    gCpuClk = true; tscHz();
    string tag;
    long long totPlace = 0, totRemat = 0, totRematTry = 0;
    while (cin >> tag && (tag == "J" || tag == "V")) {
        // J <id> <mult> <seed> <n> + n instructions  |  V <id> <mult> <seed> <lim> <n> v1..vn (value-set start, e.g. a
        // union of two cooled half programs; lim = length to beat)
        string id; double mult; u64 jseed; int n, vlim = 0; cin >> id >> mult >> jseed;
        vector<Ins> prog; vector<u64> V;
        if (tag == "V") { cin >> vlim >> n; V.resize(n); for (auto& v : V) cin >> v; }
        else { cin >> n; prog.resize(n); for (auto& x : prog) { string op; cin >> op >> x.a >> x.b >> x.d; x.op = op[0]; } }
        if (!cin) break;
        auto it = puzzles.find(id); if (it == puzzles.end()) { cerr << id << " unknown\n"; continue; }
        const Puzzle& p = it->second;
        if (tag == "J" && validateProg(p, prog) != n) { cerr << id << " invalid input\n"; continue; }
        double t0 = clk();
        if (tag == "J") {   // value list in first-computation order (a program may compute a value twice)
            vector<u64> R(48, 0); unordered_set<u64> seen(p.start.begin(), p.start.end());
            for (size_t i = 0; i < p.start.size(); i++) R[i] = p.start[i];
            for (auto& I : prog) { u64 x = R[I.a], y = R[I.b]; R[I.d] = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y; if (seen.insert(R[I.d]).second) V.push_back(R[I.d]); }
        } else n = vlim;
        if (V.size() + p.start.size() + 15 >= MV) { cerr << id << " too large\n"; continue; }
        auto w = make_unique<GC>(p, jseed * 7919 + seed);
        if (!w->loadSet(V)) { cerr << id << " load failed\n"; continue; }
        w->reuseRm = false; w->rbShare = rb; w->cap = 3; w->rbUpP = 0.1; w->oDeep = 1; w->oH = 1; w->oM = 200; w->oRmCap = 9;
        w->shrShare = shr; w->shrS = 1; w->gHot = 1;
        int lim = n; vector<Ins> best; int nPlace = 0, nRemat = 0, nRematTry = 0, rawMin = INT_MAX;
        w->best = lim; w->startLen = lim; w->shrBest = lim; w->jobSeed = jseed;
        auto tryRemat = [&](const vector<u64>& S, int c) {
            if (!useRemat || c >= lim) return;
            nRematTry++;
            double budget = min(1.5, 0.2 + 0.15 * secs * mult);
            // (1) the strong placement scheduler on this set with a longer budget; keep its best (overflowing) order
            GC tmp(p, jseed * 104729ULL + c * 31ULL + 3);
            if (!tmp.loadSet(S)) return;
            Sched2 z(tmp); vector<Ins> o1;
            if (z.run(o1, budget * 0.5, 1 << 30) && validateProg(p, o1) == (int)o1.size() && (int)o1.size() < lim) { lim = (int)o1.size(); best = o1; nPlace++; return; }
            if (c + 1 >= lim) return;   // one below the best: only a plain placement helps
            if (const char* dp = getenv("COOL_DUMP")) {   // diagnostics: keep unplaced sets that are >= 2 below the best
                static mutex dm; lock_guard<mutex> g(dm); FILE* f = fopen(dp, "a");
                if (f) { fprintf(f, "V %s %d %d", id.c_str(), lim, c); for (u64 v : S) fprintf(f, " %llu", (unsigned long long)v); fprintf(f, "\n"); fclose(f); }
            }
            z.restoreBest();
            remat::Sched rs(p.start, p.targets, p.L, 48, jseed * 1315423911ULL + c);
            if (!rs.build(S)) return;
            if (!z.seq.empty()) {
                vector<array<u64, 3>> ord; vector<char> ops;
                for (int x : z.seq) { auto& d = tmp.sc.opts[x][z.ch[x]]; ord.push_back({tmp.sc.v[x], tmp.sc.v[d.p], tmp.sc.v[d.q]}); ops.push_back(d.op); }
                vector<remat::Op4> o;
                if (rs.setOrder(ord, ops)) {
                    int r = rs.emit(lim - c - 1, o);
                    if (r >= 0 && remat::replayOK(p.start, p.targets, p.L, 48, o)) {
                        vector<Ins> q = fromOp4(o);
                        if (validateProg(p, q) == (int)q.size() && (int)q.size() < lim) { lim = (int)q.size(); best = q; nRemat++; return; }
                    }
                }
            }
            // (2) own orders (list + overflow anneal) with recomputation
            vector<remat::Op4> o;
            if (rs.run(S, lim - c - 1, budget * 0.5, o)) {
                vector<Ins> q = fromOp4(o);
                if (validateProg(p, q) == (int)q.size() && (int)q.size() < lim) { lim = (int)q.size(); best = q; nRemat++; }
            }
        };
        int nRepair = 0, nRepTry = 0;
        auto tryRepair = [&](GC& s, double rs) {   // same-cost register repair walk of the library (overflow energy)
            if (rs <= 0) return;
            nRepTry++;
            const int b0 = s.best; const auto s0 = s.bestSet; const int cp = s.cap; const double ru = s.rbUpP;
            Repair r(s); vector<Ins> out;
            bool fit = r.run(out, rs);
            s.best = b0; s.bestSet = s0; s.cap = cp; s.rbUpP = ru;
            if (fit && validateProg(p, out) == (int)out.size() && (int)out.size() < lim) { lim = (int)out.size(); best = out; nRepair++; }
        };
        auto test = [&](GC& s) {
            s.gcMode = false; s.pruneAll(-1); int c = s.cost(); rawMin = min(rawMin, c);
            if (c >= lim) return;
            vector<Ins> o;
            if (s.place(o, min(0.2, 0.02 + 0.05 * secs * mult), 4) && validateProg(p, o) == (int)o.size() && (int)o.size() < lim) { lim = (int)o.size(); best = o; nPlace++; return; }
            int l0 = lim;
            tryRemat(s.curSetOrdered(), c);
            if (lim == l0 && repSecs > 0 && c < lim) { if (!s.loadSet(s.curSetOrdered())) return; s.pruneAll(-1); tryRepair(s, repSecs); }
        };
        vector<u64> startSet = V;
        for (int q = 0; q < tries; q++) {
            if (q) { if (!w->loadSet(startSet)) break; w->shrBest = min(w->shrBest, lim); }
            w->coolLoop(clk(), secs * mult / tries, shi, slo);
            test(*w);
            if (w->shrBest < lim && !w->shrProg.empty() && validateProg(p, w->shrProg) == (int)w->shrProg.size()) { lim = (int)w->shrProg.size(); best = w->shrProg; nPlace++; }
            // unfit sets kept by the shrink copies: try the rematerialising scheduler on the smallest ones
            for (auto& kv : w->raw) { if (kv.first >= lim) break; for (auto& S : kv.second) { tryRemat(S, kv.first); if (kv.first >= lim) break; } }
            w->raw.clear();
            if (!best.empty()) {   // continue from the improved set
                vector<u64> R2(48, 0), V2; unordered_set<u64> s2(p.start.begin(), p.start.end());
                for (size_t i = 0; i < p.start.size(); i++) R2[i] = p.start[i];
                for (auto& I : best) { u64 x = R2[I.a], y = R2[I.b]; R2[I.d] = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y; if (s2.insert(R2[I.d]).second) V2.push_back(R2[I.d]); }
                startSet = V2;
            }
        }
        totPlace += nPlace; totRemat += nRemat; totRematTry += nRematTry;
        if (!best.empty()) {
            cout << "R " << id << " " << n << " " << best.size() << "\n";
            for (auto& I : best) cout << I.op << " " << I.a << " " << I.b << " " << I.d << "\n";
            cout.flush();
        }
        cerr << id << " " << n << " -> " << lim << " raw " << (rawMin == INT_MAX ? -1 : rawMin) << " place " << nPlace << " remat " << nRemat << "/" << nRematTry << " repair " << nRepair << "/" << nRepTry
             << " adds " << w->nAdd << " rb " << w->nRb << " cpu " << fixed << setprecision(2) << clk() - t0 << endl;
    }
    cerr << "TOTAL place " << totPlace << " remat " << totRemat << "/" << totRematTry << endl;
}
