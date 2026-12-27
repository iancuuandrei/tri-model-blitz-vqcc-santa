// included inside struct FGC: a 48-register schedule is carried along with the value set (register-first walk).
// Current schedule: ord / pos (order of V) and dp / dq (the chosen operands of every value). A value is held from its step to its last
// use; occ[i] = registers needed at step i. Every commit first repairs the schedule virtually (scratch T); X = sum of max(0, occ - 48).
#ifndef RLIM
#define RLIM 48
#endif
static constexpr int RL = RLIM, N1 = 600, N2 = 601; struct Plan { int n = 0; u64 v[2]; u16 a[2], b[2]; };
u16 dp[NS] = {}, dq[NS] = {}, en[NS] = {}, fu[NS] = {}; u8 occ[NS + 8]; float PW[NS + 8]; int curX = 0; float curF = 0; double lam = 1;
struct Scr { u16 o[NS + 8], ps[NS], P[NS], Q[NS]; int m; } T; u16 ten[NS]; u8 tocc[NS + 8]; int tX = 0; float tF = 0; u64 nRep = 0, nRepFail = 0, nRepRej = 0, nOm = 0, nOmOk = 0, nRbRej = 0, nRbNo = 0, tRg[4] = {};
struct PhiTab { float f[NS + 2], w[NS + 2]; PhiTab() { for (int o = 0; o < NS + 2; o++) f[o] = o <= RL ? (float)pow(1.3, o - RL) : 1.f + 1000.f * (o - RL); for (int o = 0; o + 1 < NS + 2; o++) w[o] = f[o + 1] - f[o]; w[NS + 1] = 1000.f; } }; static inline const PhiTab PH;
void evalS(const u16* o, int m, const u16* P, const u16* Q, u16* e, u8* oc, int& X, float& F) const {
    alignas(64) int16_t d[NS + 16]; memset(d, 0, sizeof(int16_t) * (m + 4)); for (int st : starts) e[st] = 0;
    for (int i = 1; i <= m; i++) { const int v = o[i]; e[P[v]] = i; e[Q[v]] = i; e[v] = i; }
    for (int st : starts) if (e[st] > 1) { d[1]++; d[e[st]]--; } for (int i = 1; i <= m; i++) { const int ev = e[o[i]]; d[i]++; d[ev > i ? ev : i + 1]--; }
    int c = 0, x = 0; float f = 0; for (int i = 1; i <= m; i++) { c += d[i]; oc[i] = c; x += c > RL ? c - RL : 0; f += PH.f[c]; } X = x; F = f;
}
void evalT() { evalS(T.o, T.m, T.P, T.Q, ten, tocc, tX, tF); }
void evalCur() { evalS(ord, n, dp, dq, en, occ, curX, curF); PW[0] = 0; for (int i = 1; i <= n; i++) PW[i] = PW[i - 1] + PH.w[occ[i]]; memset(fu, 0xff, sizeof fu); for (int i = n; i >= 1; i--) { const int v = ord[i]; fu[dp[v]] = i; fu[dq[v]] = i; } }
void copyT() { memcpy(T.o, ord, sizeof(u16) * (n + 1)); memcpy(T.ps, pos, sizeof T.ps); memcpy(T.P, dp, sizeof dp); memcpy(T.Q, dq, sizeof dq); T.m = n; }
void install() { n = T.m; memcpy(ord, T.o, sizeof(u16) * (n + 1)); memcpy(pos, T.ps, sizeof pos); memcpy(dp, T.P, sizeof dp); memcpy(dq, T.Q, sizeof dq); evalCur(); }
inline float ext(int x, int i) const {                  // cost of holding x until step i (old coordinates)
    const int fs = en[x] > pos[x] ? en[x] : pos[x] + 1; return i > fs ? PW[i - 1] - PW[fs - 1] : 0.f; }
struct InsT { int key; u16 s; }; InsT ins[64]; int nIns = 0; u8 drp[NS] = {};
inline void insAt(int key, int s) { int k = nIns++; while (k > 0 && ins[k - 1].key > key) { ins[k] = ins[k - 1]; k--; } ins[k] = {key, (u16)s}; }
void buildT() { int m = 0, q = 0; for (int i = 1; i <= n; i++) { while (q < nIns && ins[q].key < 8 * i) T.o[++m] = ins[q++].s; const int v = ord[i]; T.o[m + 1] = v; m += !drp[v]; } while (q < nIns) T.o[++m] = ins[q++].s; T.m = m; for (int i = 1; i <= m; i++) T.ps[T.o[i]] = i; }
bool metX() { return tX <= curX || rng.unif() < exp(-lam * (tX - curX)); }
// ---- a spare as operand: cheapest derivation (without the value ban) and place, needed before step i
struct WPl { float c; int key; u16 a, b; bool ok; };
WPl wplace(const Spare& x, int ban, int i) const {
    WPl r{1e30f, 0, 0, 0, false}; for (int k = 0; k < x.nt; k++) { const int a = x.t[k].i, b = x.t[k].j; if (a == ban || b == ban || drp[a] || drp[b]) continue; const int m = max(pos[a], pos[b]); if (m >= i) continue;
        const float late = ext(a, i) + ext(b, i), early = ext(a, m + 1) + ext(b, m + 1) + (PW[i - 1] - PW[m]); if (late <= early) { if (late < r.c) r = {late, 8 * i - 2, (u16)a, (u16)b, true}; } else if (early < r.c) r = {early, 8 * m + 2, (u16)a, (u16)b, true}; } return r;
}
u16 wsl[2];                                             // slots the spares will get
struct Pick { float c; int i; u16 a, b; int wk; bool ok; };   // new operands of v, step i (old coordinates, may be later), wk: mask of spares used
// alternative derivation of v without ban (and without dropped values); W = usable spares
Pick altOf(int v, int ban, int mask, const int* placed) const {
    Pick r{1e30f, 0, 0, 0, 0, false}; const int i0 = pos[v], lim = fu[v] == 0xffff ? n + 1 : fu[v];
    auto offer = [&](int a, int b, int wk) {            // a, b slots in V or 600 + k for a spare
        int m = 0; for (int z : {a, b}) if (z < NS) m = max<int>(m, pos[z]); if (m >= lim) return; int i = m < i0 ? i0 : m + 1; float c = i > i0 ? -(PW[i - 1] - PW[i0 - 1]) : 0.f; if (i > lim) return;
        for (int z : {a, b}) if (z < NS) { c += ext(z, i); if (a == b) break; } else { const int k = z - 600; if (placed[k]) { if (placed[k] >= 8 * i) return; c += PW[i - 1] - PW[max(0, placed[k] / 8)]; } else { WPl w = wplace(X[k], ban, i); if (!w.ok && i < lim) { i = lim; w = wplace(X[k], ban, i); } if (!w.ok) return; c += w.c; } if (a == b) break; }
        if (c < r.c) r = {c, i, (u16)a, (u16)b, wk, true}; };
    for (int k = 0; k < ns[v]; k++) { const int a = sup[v][k].p, b = sup[v][k].q; if (a == ban || b == ban || drp[a] || drp[b]) continue; offer(a, b, 0); }
    for (int w = 0; w < nX; w++) if (mask >> w & 1) for (int k = 0; k < X[w].nt; k++) { const int a = X[w].t[k].i, b = X[w].t[k].j; if (a == v && b != ban && !drp[b]) offer(600 + w, b, 1 << w); if (b == v && a != ban && a != v && !drp[a]) offer(600 + w, a, 1 << w); }
    if (nX == 2 && mask == 3) { const u64 v1 = X[0].v, v2 = X[1].v, hi = max(v1, v2), lo = min(v1, v2), z = val[v]; if (z == hi + lo || z == hi - lo || (lo > 1 && ((u128)hi * lo == z || (hi % lo == 0 && hi / lo == z)))) offer(600, 601, 3); }
    return r;
}
struct Grp { int n = 0; int x = 0; u16 s[8], a[8], b[8]; u16 xa, xb; };   // plan of the deep / rebuild moves with final slots
u64 nFlow = 0, nFlowOk = 0;
bool flow(int mask, const Grp* g) {                     // values with drp[] set are gone; result in T
    nFlow++; u8 st[NS]; memset(st, 0, sizeof st); for (int q : starts) st[q] = 1; int m = 0, wt[NS], nw = 0, now = 1; auto put = [&](int v, int a, int b) { T.o[++m] = v; T.P[v] = a; T.Q[v] = b; st[v] = 1; };
    auto spareOf = [&](int w, u16& a, u16& b) { float bc = 1e30f; for (int k = 0; k < X[w].nt; k++) { const int i = X[w].t[k].i, j = X[w].t[k].j; if (!(st[i] & st[j])) continue; const float c = ext(i, now) + ext(j, now); if (c < bc) bc = c, a = i, b = j; } return bc; };
    auto tryP = [&](int v) { if (g && v == g->x) { for (int k = 0; k <= g->n; k++) for (int c : {(int)(k < g->n ? g->a[k] : g->xa), (int)(k < g->n ? g->b[k] : g->xb)}) { bool own = false; for (int h = 0; h < g->n; h++) own |= g->s[h] == c; if (!own && !st[c]) return false; } for (int k = 0; k < g->n; k++) put(g->s[k], g->a[k], g->b[k]); put(v, g->xa, g->xb); return true; }
        if (st[dp[v]] & st[dq[v]]) { put(v, dp[v], dq[v]); return true; } float bc = 1e30f; int ba = 0, bb = 0, bw = -1; for (int k = 0; k < ns[v]; k++) { const int a = sup[v][k].p, b = sup[v][k].q; if (!(st[a] & st[b])) continue; const float c = ext(a, now) + ext(b, now); if (c < bc) bc = c, ba = a, bb = b; }
        for (int w = 0; w < nX; w++) if (mask >> w & 1) for (int k = 0; k < X[w].nt; k++) { const int i = X[w].t[k].i, j = X[w].t[k].j, o = i == v ? j : j == v ? i : 0; if (!o || o == v || !st[o]) continue; u16 a = 0, b = 0; const float c = ext(o, now) + (st[wsl[w]] ? 0.f : spareOf(w, a, b)); if (c < bc) bc = c, ba = o, bb = wsl[w], bw = w; }
        if (nX == 2 && mask == 3 && bc > 1e29f) { const u64 v1 = X[0].v, v2 = X[1].v, hi = max(v1, v2), lo = min(v1, v2), z = val[v]; if (z == hi + lo || z == hi - lo || (lo > 1 && ((u128)hi * lo == z || (hi % lo == 0 && hi / lo == z)))) { u16 a, b; bool ok = true; for (int w = 0; w < 2; w++) if (!st[wsl[w]] && spareOf(w, a, b) > 1e29f) ok = false; if (ok) { for (int w = 0; w < 2; w++) if (!st[wsl[w]]) { spareOf(w, a, b); put(wsl[w], a, b); } put(v, wsl[0], wsl[1]); return true; } } }
        if (bc > 1e29f) return false; if (bw >= 0 && !st[wsl[bw]]) { u16 a = 0, b = 0; spareOf(bw, a, b); put(wsl[bw], a, b); } put(v, ba, bb); return true; };
    for (int i = 1; i <= n; i++) { const int v = ord[i]; if (drp[v]) continue; now = i; if (!tryP(v)) { wt[nw++] = v; continue; } bool ag = nw > 0; while (ag) { ag = false; for (int k = 0; k < nw; k++) if (tryP(wt[k])) { for (int h = k; h + 1 < nw; h++) wt[h] = wt[h + 1]; nw--; ag = nw > 0; break; } } }
    if (nw) return false; for (int w = 0; w < nX; w++) if ((mask >> w & 1) && !st[wsl[w]]) { u16 a = 0, b = 0; now = 1; if (spareOf(w, a, b) > 1e29f) return false; put(wsl[w], a, b); }
    T.m = m; for (int i = 1; i <= m; i++) T.ps[T.o[i]] = i; nFlowOk++; return true;
}
// schedule for V + spares(mask) - u in T; false when a user of u finds no place
bool repair(int u, int mask) {
    nRep++; u64 t0 = ts(); int U[64], nu = 0; for (int i = pos[u] + 1; i <= n && nu < 64; i++) { const int v = ord[i]; U[nu] = v; nu += dp[v] == u || dq[v] == u; }
    nIns = 0; int placed[2] = {0, 0}; { int q = 0; for (int k = 0; k < nX; k++) if (mask >> k & 1) wsl[k] = fre[nfre - 1 - q++]; } memcpy(T.P, dp, sizeof dp); memcpy(T.Q, dq, sizeof dq); drp[u] = 1; bool ok = true; int chg[72], nc = 0;
    for (int h = 0; h < nu && ok; h++) { const int v = U[h]; Pick p = altOf(v, u, mask, placed); if (!p.ok) { ok = false; break; } int e[2] = {p.a, p.b}; for (int k = 0; k < 2; k++) if (e[k] >= NS) { const int w = e[k] - 600; if (!placed[w]) { WPl z = wplace(X[w], u, p.i); if (!z.ok) { ok = false; break; } placed[w] = z.key; insAt(z.key, wsl[w]); T.P[wsl[w]] = z.a; T.Q[wsl[w]] = z.b; chg[nc++] = wsl[w]; } e[k] = wsl[w]; } if (!ok) break;
        T.P[v] = e[0]; T.Q[v] = e[1]; chg[nc++] = v; if (p.i != pos[v]) { drp[v] = 1; insAt(8 * p.i - 1, v); } }
    if (ok) { for (int k = 0; k < nX && ok; k++) if ((mask >> k & 1) && !placed[k]) { WPl z = wplace(X[k], u, n + 1); if (!z.ok) { ok = false; break; } int m = max(pos[z.a], pos[z.b]); insAt(8 * m + 2, wsl[k]); T.P[wsl[k]] = z.a; T.Q[wsl[k]] = z.b; chg[nc++] = wsl[k]; placed[k] = 8 * m + 2; } }
    if (ok) { memcpy(T.ps, pos, sizeof pos); buildT(); for (int k = 0; k < nc; k++) { const int v = chg[k]; if (T.ps[T.P[v]] >= T.ps[v] || T.ps[T.Q[v]] >= T.ps[v]) ok = false; } }
    for (int h = 0; h < nu; h++) drp[U[h]] = 0; bool acc = false; if (ok) { evalT(); acc = metX(); } if (!acc) { drp[u] = 1; memcpy(T.P, dp, sizeof dp); memcpy(T.Q, dq, sizeof dq); ok = flow(mask, nullptr); if (ok) { evalT(); acc = metX(); } } drp[u] = 0; tRg[0] += ts() - t0; if (!ok) { nRepFail++; return false; } if (!acc) { nRepRej++; return false; } return true;
}
bool addReal(int mask) {                                // schedule for V + spares(mask)
    nIns = 0; memcpy(T.P, dp, sizeof dp); memcpy(T.Q, dq, sizeof dq); int q = 0; for (int k = 0; k < nX; k++) if (mask >> k & 1) { const int sl = fre[nfre - 1 - q++]; float bc = 1e30f; int bk = -1, bm = 0; for (int h = 0; h < X[k].nt; h++) { const int a = X[k].t[h].i, b = X[k].t[h].j, m = max(pos[a], pos[b]); float c = ext(a, m + 1) + ext(b, m + 1) + (m ? PH.w[occ[m]] : 0.f); if (c < bc) bc = c, bk = h, bm = m; } if (bk < 0) return false; T.P[sl] = X[k].t[bk].i; T.Q[sl] = X[k].t[bk].j; insAt(8 * bm + 2, sl); }
    memcpy(T.ps, pos, sizeof pos); buildT(); evalT(); return metX();
}
void omove() {                                          // one order or operand move of the current schedule, energy F (soft occupancy)
    nOm++; const int i = 1 + rng.below(n), v = ord[i]; if (rng.next() & 1) { const int lo = max(pos[dp[v]], pos[dq[v]]), hi = fu[v] == 0xffff ? n + 1 : fu[v]; if (hi - lo <= 2) return; const int r = rng.below(4); int j = r == 0 ? lo + 1 : r == 1 ? hi - 1 : lo + 1 + rng.below(hi - lo - 1); if (j == i) return;
        copyT(); if (j > i) { for (int q = i; q < j; q++) { T.o[q] = T.o[q + 1]; T.ps[T.o[q]] = q; } } else for (int q = i; q > j; q--) { T.o[q] = T.o[q - 1]; T.ps[T.o[q]] = q; } T.o[j] = v; T.ps[v] = j; }
    else { if (ns[v] < 2) return; const Sup& z = sup[v][rng.below(ns[v])]; if (pos[z.p] >= i || pos[z.q] >= i || (z.p == dp[v] && z.q == dq[v]) || (z.p == dq[v] && z.q == dp[v])) return; float g = ext(z.p, i) + ext(z.q, i); if (g > 5) return; copyT(); T.P[v] = z.p; T.Q[v] = z.q; }
    evalT(); const float dF = tF - curF; if (dF <= 0 || rng.unif() < exp(-dF / 0.3f)) { nOmOk++; install(); }
}
// plan of the rebuild move: new values w (operands known) right before x, cone F dropped. false: V unchanged
bool applyReg(Plan& bp, int x, const u16* F, int f) {
    u16 sl[2]; for (int k = 0; k < bp.n; k++) sl[k] = fre[nfre - 1 - k]; auto slot = [&](int c) { return c == N1 ? (int)sl[0] : c == N2 ? (int)sl[1] : c; }; for (int k = 0; k < f; k++) drp[F[k]] = 1; bool ok = true; int m0 = 0, bX = 1 << 30; float bF = 1e30f; Scr* best = nullptr; static thread_local Scr bs;
    for (int k = 0; k < bp.n; k++) for (int c : {(int)bp.a[k], (int)bp.b[k]}) if (c < NS) { if (drp[c]) ok = false; m0 = max<int>(m0, pos[c]); }
    // other values that use the cone in the chosen derivations
    int cv[64], nc = 0; Pick pk[64]; static const int none[2] = {0, 0}; const int sx = nX; nX = 0; for (int i = 1; i <= n && ok; i++) { const int v = ord[i]; if (v == x || drp[v]) continue; if (drp[dp[v]] || drp[dq[v]]) { if (nc >= 60) { ok = false; break; } pk[nc] = altOf(v, 0, 0, none); if (!pk[nc].ok) ok = false; cv[nc++] = v; } } nX = sx;
    const u64 X0 = val[x]; const int hi = fu[x] == 0xffff ? n + 1 : fu[x]; if (ok) for (int k = 0; k < bp.n; k++) { const u64 w = bp.v[k]; u64 ys[6]; int ny = 0; if (X0 > w) ys[ny++] = X0 - w; if (w > X0) ys[ny++] = w - X0; if (X0 <= L - w) ys[ny++] = X0 + w; if (w > 1 && X0 % w == 0) ys[ny++] = X0 / w; if (w % X0 == 0) ys[ny++] = w / X0; if ((u128)X0 * w <= L) ys[ny++] = X0 * w;
        for (int h = 0; h < ny; h++) { int y = 0; if (ys[h] == w) y = sl[k]; else if (bp.n == 2 && ys[h] == bp.v[1 - k]) y = sl[1 - k]; else { y = look(ys[h]); if (!y || y == x || drp[y]) continue; } bool isNew = y == sl[0] || (bp.n == 2 && y == sl[1]); const int m = isNew ? m0 : max<int>(m0, pos[y]); if (m >= hi) continue; if (!isNew && has(D[y], x) && !(flg[y] & FS)) continue;
            for (int place = 0; place < 2; place++) { int key; if (place == 0) { if (m >= pos[x] && hi - m < 1) continue; key = m < pos[x] ? 8 * pos[x] : 8 * m + 3; } else { if (m >= pos[x]) continue; if (fu[x] != 0xffff) key = 8 * m + 3; else key = 8 * (m + 1 + rng.below(n - m + 1)) - 1; }
                nIns = 0; memcpy(T.P, dp, sizeof dp); memcpy(T.Q, dq, sizeof dq); drp[x] = 1; for (int g = 0; g < nc; g++) { T.P[cv[g]] = pk[g].a; T.Q[cv[g]] = pk[g].b; if (pk[g].i != pos[cv[g]]) { drp[cv[g]] = 1; insAt(8 * pk[g].i - 1, cv[g]); } }
                for (int g = 0; g < bp.n; g++) { T.P[sl[g]] = slot(bp.a[g]); T.Q[sl[g]] = slot(bp.b[g]); insAt(key, sl[g]); } T.P[x] = sl[k]; T.Q[x] = y; insAt(key, x); memcpy(T.ps, pos, sizeof pos); buildT(); drp[x] = 0; for (int g = 0; g < nc; g++) drp[cv[g]] = 0;
                bool good = true; auto chkv = [&](int v) { if (T.ps[T.P[v]] >= T.ps[v] || T.ps[T.Q[v]] >= T.ps[v]) good = false; }; chkv(x); for (int g = 0; g < bp.n; g++) chkv(sl[g]); for (int g = 0; g < nc; g++) chkv(cv[g]); if (!good) continue; evalT(); if (tX < bX || (tX == bX && tF < bF)) { bX = tX; bF = tF; bs = T; best = &bs; } } } }
    for (int k = 0; k < f; k++) drp[F[k]] = 0; if (!best) { nRbNo++; return false; } T = *best; evalT(); if (!metX()) { nRbRej++; return false; }
    static thread_local Scr keep; keep = T; for (int k = 0; k < bp.n; k++) insertReal(bp.v[k]); for (int k = 0; k < f; k++) eraseReal(F[k]); T = keep; install(); if (!recompute()) { printf("FATAL reg rebuild\n"); fflush(stdout); abort(); } return true;
}
bool initSched(const vector<Step>& st) {                // schedule of a given program (first computation of every value)
    memset(dp, 0, sizeof dp); memset(dq, 0, sizeof dq); set<u64> sn(P.S.begin(), P.S.end()); int m = 0; for (auto& z : st) if (sn.insert(z.v).second) { int s = look(z.v), a = look(z.a), b = look(z.b); if (!s || !a || !b) return false; ord[++m] = s; pos[s] = m; dp[s] = a; dq[s] = b; } if (m != n) return false; for (int s : starts) pos[s] = 0; evalCur(); return true;
}
struct S3 { u64 v, a, b; }; vector<S3> bestProg;
void saveReg() { bestN = n; bestSet.clear(); bestProg.clear(); for (int q = 1; q <= n; q++) { int v = ord[q]; bestSet.push_back(val[v]); bestProg.push_back({val[v], val[dp[v]], val[dq[v]]}); } }
bool emitProg(vector<Ins>& out) const {                 // linear scan over the best schedule
    unordered_map<u64, int> reg, last; for (size_t i = 0; i < bestProg.size(); i++) last[bestProg[i].a] = last[bestProg[i].b] = (int)i; vector<int> freeR; for (int r = RL - 1; r >= 0; r--) if (r >= (int)P.S.size()) freeR.push_back(r); for (size_t i = 0; i < P.S.size(); i++) { if (last.count(P.S[i])) reg[P.S[i]] = (int)i; else freeR.push_back((int)i); }
    for (size_t i = 0; i < bestProg.size(); i++) { auto& z = bestProg[i]; if (!reg.count(z.a) || !reg.count(z.b)) return false; int ra = reg[z.a], rb = reg[z.b]; for (u64 y : {z.a, z.b}) if (last[y] == (int)i && reg.count(y)) { freeR.push_back(reg[y]); reg.erase(y); } if (freeR.empty()) return false; int d = freeR.back(); freeR.pop_back(); char op; int x = ra, y = rb; const u64 a = z.a, b = z.b; if (a + b == z.v) op = '+'; else if (a > b && a - b == z.v) op = '-'; else if (b > a && b - a == z.v) { op = '-'; swap(x, y); } else if ((u128)a * b == z.v) op = '*'; else if (a % b == 0 && a / b == z.v) op = '/'; else if (b % a == 0 && b / a == z.v) { op = '/'; swap(x, y); } else return false;
        out.push_back({op, x, y, d}); if (last.count(z.v) && last[z.v] > (int)i) reg[z.v] = d; else freeR.push_back(d); }
    return true;
}
