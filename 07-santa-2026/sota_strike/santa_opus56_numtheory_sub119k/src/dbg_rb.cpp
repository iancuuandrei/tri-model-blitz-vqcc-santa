// completeness test of the rebuild enumeration against brute force
#include "fgc.h"
int main(int argc, char** argv) {
    auto P = loadPuzzles("work/puzzles.csv"); auto J = loadJobs(argv[1]); int k = atoi(argv[2]); auto& j = J[k]; auto& p = P[j.id]; vector<Step> st; replay(p, j.prog, &st); vector<u64> S; for (auto& z : st) S.push_back(z.v); CfgF C; C.shi = C.slo = 0.1; C.chTry = 100000;
    void* mem = _mm_malloc(sizeof(FGC), 4096); FGC* E = new (mem) FGC; E->init(p, S, C, 5); E->run(2.0); printf("n %d nM %d\n", E->n, E->nM); int shown = 0;
    for (int q = 1; q <= E->n && shown < 8; q++) { int x = E->ord[q]; int f = 0; u16 F[512]; u8 cn[512] = {}; { auto usd = [&](int v) { for (int h = 0; h < 2; h++) { int u = E->ess[v][h]; if (u && ++cn[u] == E->nEss[u] && f < 64) F[f++] = u; } }; usd(x); for (int h = 0; h < f; h++) usd(F[h]); } if (f < 2) continue; shown++;
        for (int h = 0; h < f; h++) E->mk[F[h]] = 1; E->mk[x] = 1; E->buildK(x); E->buildFilter(); u64 X = E->val[x]; E->enumHits(X); int nk = E->nk; vector<u64> K(E->kv, E->kv + nk); u64 L = E->L; unordered_set<u64> Ks(K.begin(), K.end()); set<u64> inV; for (int h = 0; h < E->np; h++) inV.insert(E->pv[h]);
        vector<u64> S1; for (int a = 0; a < nk; a++) for (int b = a; b < nk; b++) { u64 u = K[b], v = K[a]; if (u + v <= L) S1.push_back(u + v); if (u > v) S1.push_back(u - v); if ((u128)u * v <= L) S1.push_back(u * v); if (u % v == 0) S1.push_back(u / v); } sort(S1.begin(), S1.end()); S1.erase(unique(S1.begin(), S1.end()), S1.end());
        auto ops = [&](u64 a, u64 b, auto&& g) { if (a + b <= L) g(a + b); if (a > b) g(a - b); if (b > a) g(b - a); if ((u128)a * b <= L) g(a * b); if (a % b == 0) g(a / b); if (b % a == 0) g(b / a); };
        auto inv = [&](u64 r, u64 a, auto&& g) { if (r > a) g(r - a); if (a > r) g(a - r); if (r + a <= L) g(r + a); if (r % a == 0) g(r / a); if (a % r == 0) g(a / r); if ((u128)r * a <= L) g(r * a); };
        set<pair<u64, u64>> bf; set<u64> one; unordered_set<u64> S1s(S1.begin(), S1.end());
        // chain: X = w2 o y, w2 = w1 o e
        vector<u64> W2; for (u64 y : K) inv(X, y, [&](u64 w) { if (w != X && !Ks.count(w)) W2.push_back(w); }); sort(W2.begin(), W2.end()); W2.erase(unique(W2.begin(), W2.end()), W2.end()); for (u64 w2 : W2) { if (inV.count(w2)) continue; if (S1s.count(w2)) one.insert(w2); for (u64 e : K) inv(w2, e, [&](u64 w1) { if (w1 != X && w1 != w2 && !inV.count(w1) && S1s.count(w1)) bf.insert({min(w1, w2), max(w1, w2)}); }); }
        for (u64 w1 : S1) if (!inV.count(w1) && w1 != X) inv(X, w1, [&](u64 w2) { if (w2 != X && w2 != w1 && !inV.count(w2) && S1s.count(w2)) bf.insert({min(w1, w2), max(w1, w2)}); });
        // mine: collect plans through offers = replicate by hits -> count distinct z,w2 pairs that verify
        set<pair<u64, u64>> mine; set<u64> m1; int fdok = 0; for (auto& h : E->hits) { int i, jj, ps, fd = E->find(h.z, i, jj, ps); if (!fd) continue; fdok++; auto add = [&](u64 a, u64 b) { if (a && b && a != b && a <= L && b <= L && a != X && b != X && !inV.count(a) && !inV.count(b)) mine.insert({min(a, b), max(a, b)}); }; int64_t x0 = X;
            if (h.t <= 3 && fd == 2) { int64_t a = E->kv[h.i], b = E->kv[h.j]; int sa = (h.t == 0 || h.t == 2) ? 1 : -1, sb = (h.t == 0 || h.t == 3) ? 1 : -1; add(h.z, E->ab(x0 - sa * a)); add(h.z, E->ab(x0 - sb * b)); add(h.z, E->ab(sa * a + sb * b)); } else if (h.t <= 7 && fd == 2) { u64 a = E->kv[h.i], b = E->kv[h.j]; add(h.z, h.t <= 5 ? a * b : a / b); } else if (h.t == 8 && fd == 2) add(h.z, h.w2); else if (h.t == 9 && fd == 2) add(h.z, h.w2); }
        int miss = 0; vector<pair<u64, u64>> ex; for (auto& z : bf) if (!mine.count(z)) { miss++; if (ex.size() < 4) ex.push_back(z); } int extra = 0; for (auto& z : mine) if (!bf.count(z)) extra++;
        printf("x %llu f %d nk %d of %d | hits %zu ok %d | brute 2-new %zu (1-new %zu) mine %zu missed %d extra %d\n", (unsigned long long)X, f, nk, E->np, E->hits.size(), fdok, bf.size(), one.size(), mine.size(), miss, extra); for (auto& z : ex) printf("    missed %llu %llu\n", (unsigned long long)z.first, (unsigned long long)z.second);
        for (int h = 0; h < E->np; h++) E->mk[E->pid[h]] = 0; }
}
