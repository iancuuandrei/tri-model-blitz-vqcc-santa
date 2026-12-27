#include "fgc.h"
int main(int argc, char** argv) {
    auto P = loadPuzzles("work/puzzles.csv"); auto J = loadJobs(argv[1]); int k = atoi(argv[2]); auto& j = J[k]; auto& p = P[j.id]; vector<Step> st; replay(p, j.prog, &st); vector<u64> S; for (auto& z : st) S.push_back(z.v); CfgF C; double s = atof(argv[3]); C.shi = C.slo = s;
    void* mem = _mm_malloc(sizeof(FGC), 4096); FGC* E = new (mem) FGC; E->init(p, S, C, j.seed * 7919 + k); E->s = s;
    for (u64 it = 0; it < 400000000ull; it++) { E->event(); if (E->n - E->nM > 170 || (E->n > E->bestN + 40 && E->nM == 0)) { printf("it %llu n %d nM %d\n", (unsigned long long)it, E->n, E->nM);
            // find a value that is removable by brute force but not in M
            set<u64> V; for (int q = 0; q < E->np; q++) V.insert(E->pv[q]); int shown = 0; int big = 0; for (int q = 1; q <= E->n; q++) { int v = E->ord[q]; int c = 0; for (int w = 0; w < 8; w++) c += __builtin_popcountll(E->D[v][w]); if (c > 100 || q < 12 || q > E->n - 6) { printf(" v %d=%llu |D| %d ns %d flg %d:", v, (unsigned long long)E->val[v], c, E->ns[v], E->flg[v]); for (int h = 0; h < min<int>(6, E->ns[v]); h++) printf("(%llu,%llu)", (unsigned long long)E->val[E->sup[v][h].p], (unsigned long long)E->val[E->sup[v][h].q]); printf(" real %d\n", E->relations(E->val[v])); if (++big > 40) break; } }
            for (int q = 1; q <= E->n && shown < 6; q++) { int u = E->ord[q]; if (E->flg[u] & 2) continue; vector<int> dep; for (int r = 1; r <= E->n; r++) if (E->ord[r] != u && E->has(E->D[E->ord[r]], u)) dep.push_back(E->ord[r]); if (dep.size() > 3) continue; printf("u %d=%llu remM %d M %d dep", u, (unsigned long long)E->val[u], (int)E->has(E->remM, u), (int)E->has(E->M, u)); for (int d : dep) { printf(" %d=%llu flg %d ns %d ovs %d:", d, (unsigned long long)E->val[d], E->flg[d], E->ns[d], E->ovs[d]); for (int h = 0; h < E->ns[d]; h++) printf("(%llu,%llu)", (unsigned long long)E->val[E->sup[d][h].p], (unsigned long long)E->val[E->sup[d][h].q]); int m = E->relations(E->val[d]); printf(" real %d", m); } printf("\n"); shown++; }
            return 0; } }
    printf("no runaway n %d best %d\n", E->n, E->bestN);
}
