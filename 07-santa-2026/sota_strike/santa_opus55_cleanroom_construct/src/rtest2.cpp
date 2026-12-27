// rtest2: diagnostics for unplaced value sets dumped by cool (COOL_DUMP). For each "V id lim c values..." line:
// run the strong placement scheduler for a while, take its best overflowing order, and report the smallest number of
// recomputations the rematerialising emitter needs (also with our own orders).
#define main gcg_upstream_main
#include "gcg.cpp"
#undef main
#include "remat.h"
int main(int argc, char** argv) {
    auto puzzles = loadPuzzles(argv[1]); double secs = argc > 2 ? atof(argv[2]) : 2.0;
    gCpuClk = true; tscHz();
    string tag;
    while (cin >> tag && tag == "V") {
        string id; int lim, c; cin >> id >> lim >> c; vector<u64> S(c); for (auto& v : S) cin >> v;
        const Puzzle& p = puzzles.at(id);
        GC tmp(p, 99); if (!tmp.loadSet(S)) { printf("%s load fail\n", id.c_str()); continue; }
        Sched2 z(tmp); vector<Ins> o1; bool ok = z.run(o1, secs, 1 << 30);
        printf("%s lim %d c %d placed %d tries %d bCur %.2f", id.c_str(), lim, c, (int)ok, z.nTry, z.bCur);
        if (!ok) {
            z.restoreBest();
            int over = 0, peak = 0; for (int i = 0; i < z.n; i++) { over += max(0, z.c[i] + 1 - 48); peak = max(peak, z.c[i] + 1); }
            printf(" over %d peak %d", over, peak);
            remat::Sched rs(p.start, p.targets, p.L, 48, 5);
            rs.build(S);
            vector<array<u64, 3>> ord; vector<char> ops;
            for (int x : z.seq) { auto& d = tmp.sc.opts[x][z.ch[x]]; ord.push_back({tmp.sc.v[x], tmp.sc.v[d.p], tmp.sc.v[d.q]}); ops.push_back(d.op); }
            int need = -1;
            for (int r = 0; r <= 30 && need < 0; r++) { vector<remat::Op4> o; if (rs.setOrder(ord, ops) && rs.emit(r, o) >= 0 && remat::replayOK(p.start, p.targets, p.L, 48, o)) need = r; }
            printf(" | sched2-order remats %d", need);
            if (rs.setOrder(ord, ops)) {
                auto t0 = chrono::steady_clock::now();
                int r1 = rs.annealRemat(argc > 3 ? atoi(argv[3]) : 20000, 40);
                double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                vector<remat::Op4> o; int r2 = rs.emit(40, o); bool ok2 = r2 >= 0 && remat::replayOK(p.start, p.targets, p.L, 48, o);
                printf(" | annealRemat %d (emit %d ok %d, %.1fs)", r1, r2, (int)ok2, dt);
            }
            int need2 = -1;
            for (int r : {2, 4, 8, 16, 30}) { remat::Sched r2(p.start, p.targets, p.L, 48, 77 + r); vector<remat::Op4> o; if (r2.run(S, r, secs, o)) { need2 = (int)o.size() - c; break; } }
            printf(" | own-order remats %d", need2);
        }
        printf("\n"); fflush(stdout);
    }
}
