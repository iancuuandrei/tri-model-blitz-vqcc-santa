// measurement only: fraction of candidate adds that enable a real swap, on given programs; size of the M1 plateau
#define main gcg_upstream_main
#include "gcg.cpp"
#undef main
int main(int argc, char** argv) {
    auto P = loadPuzzles(argv[1]); ifstream f(argv[2]); string tag;
    while (f >> tag && tag == "J") { Job j; int n; f >> j.id >> j.secs >> j.seed >> n; j.prog.resize(n); for (auto& x : j.prog) { string op; f >> op >> x.a >> x.b >> x.d; x.op = op[0]; }
        const Puzzle& p = P[j.id]; GC* w = new GC(p, 77); vector<u64> R(48, 0), S; for (size_t i = 0; i < p.start.size(); i++) R[i] = p.start[i];
        for (auto& I : j.prog) { u64 x = R[I.a], y = R[I.b]; R[I.d] = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y; S.push_back(R[I.d]); }
        if (!w->loadSet(S)) { printf("bad\n"); continue; }
        w->pruneAll(-1); int n0 = w->cost();
        auto scan = [&](int& prod, int& nsw, int& gain) { w->syncPairs(); vector<u64> c = w->pt.cand; prod = nsw = gain = 0;
            for (u64 v : c) { if (v > w->L || w->look(v) >= 0) continue; w->enumerate(v); bool der = v == 1; for (auto& r : w->rel) if (w->relDerives(r)) { der = true; break; } if (!der || w->rel.size() < 2) continue;
                int s = w->addFull(v); w->touchR(); w->ensureR(); int o = w->nM - ((w->Mset[s >> 6] >> (s & 63)) & 1); if (o > 0) { prod++; nsw += o; }
                w->tryRemove(s); w->commitRemove(s); w->zeroed.clear(); w->touchR(); }
            return (int)c.size(); };
        int prod, nsw, gain; int nc = scan(prod, nsw, gain);
        // random M1 plateau walk: distinct states reached in 4000 accepted swaps
        set<vector<u64>> seen; set<u64> vals; double t0 = nowSec(); int acc = 0, adds = 0; int best = n0; vector<int> prods; 
        while (acc < 3000 && nowSec() - t0 < 6) { w->syncPairs(); if (w->pt.cand.empty()) break; u64 v = w->pt.cand[w->rng(w->pt.cand.size())]; if (v > w->L || w->look(v) >= 0) continue; adds++;
            w->enumerate(v); bool der = v == 1; for (auto& r : w->rel) if (w->relDerives(r)) { der = true; break; } if (!der || w->rel.size() < 2) continue;
            int s = w->addFull(v); w->ensureR(); w->rAdded(s); w->ensureR(); int o = w->nM - ((w->Mset[s >> 6] >> (s & 63)) & 1);
            if (o == 0) { w->tryRemove(s); w->recZeroed = false; w->commitRemove(s); w->recZeroed = true; w->rRemoved(s); continue; }
            int u; do u = w->pickM(); while (u == s); w->tryRemove(u); w->recZeroed = false; w->commitRemove(u); w->recZeroed = true; w->rRemoved(u); w->ensureR();
            while (w->nM) { int q = w->pickM(); if (!w->tryRemove(q)) break; w->recZeroed = false; w->commitRemove(q); w->recZeroed = true; w->rRemoved(q); w->ensureR(); }
            acc++; best = min(best, w->cost()); auto st = w->curSet(); sort(st.begin(), st.end()); seen.insert(st); for (u64 z : st) vals.insert(z); }
        double dt = nowSec() - t0; set<u64> s0(S.begin(), S.end()); int kept = 0; for (u64 z : w->curSet()) kept += s0.count(z);
        printf("%s n %d (pruned %d) cand %d productive %d (%.1f%%) swaps %d | walk acc %d adds %d (%.2f%%) distinct states %zu distinct values %zu best %d end kept %d of %d  %.0f acc/s\n", j.id.c_str(), (int)j.prog.size(), n0, nc, prod, 100.0 * prod / max(1, nc), nsw, acc, adds, 100.0 * acc / max(1, adds), seen.size(), vals.size(), best, kept, n0, acc / dt); fflush(stdout); delete w; }
}
