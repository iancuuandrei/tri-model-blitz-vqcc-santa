// pa2.h - order-free pooled plateau annealer (santa_opus56), second generation.
// State : DAG of values with one chosen derivation each + a topological order (only used for register pressure).
// Differences to pa.h: a value may use ANY non-descendant (ancestor bit sets), order is repaired after every move;
// no ghosts; rebuild move with a K-specific filter that enumerates all re-derivations of a value through <= 2 new values.
#pragma once
#include "pa.h"
struct Cfg2 { double T0 = 0.14, T1 = 0.06, lam = 0.03, reloc = 1, ch = 0.3, load = 8, chUp = 1, zg = 0.5; int wall = 0, chMin = 2, xev = 0, slackR = 0, chTry = 400; };

struct Eng2 {
    static constexpr int NS = 512; static constexpr u64 HK = 0x9E3779B97F4A7C15ull | 1; enum { FS = 1, FT = 2, FA = 4 };
    alignas(64) u64 val[NS]; alignas(64) double vd[NS]; alignas(64) u64 pv[NS + 8]; alignas(64) double pvd[NS + 8]; alignas(64) u64 pid[NS + 8]; alignas(64) u64 buf[4 * NS + 64];
    alignas(64) u64 anc[NS][8]; u16 da[NS], db[NS], pidx[NS], use[NS]; i16 pos[NS]; u8 flg[NS], pr[NS]; u16 ord[NS + 4], ord2[NS + 4]; int n = 0, np = 0, m2 = 0; u16 fre[NS]; int nfre = 0;
    u32 B = 0, BX = 0; u32* tb = nullptr; void* tbRaw = nullptr; size_t tbCap = 0; vector<u32> nxt, frb; u64 nOvf = 0, nDrop = 0;
    Puzzle P; u64 L; int R; Cfg2 C; Rng rng; double T = 0.2; float pup1 = 0; int over = 0, maxLive = 0; vector<int> starts; int bestN = 1 << 30; vector<Step> best;
    u64 nVis = 0, nGrp = 0, nSim = 0, nAcc = 0, nUp = 0, nDir = 0, nCyc = 0, nPrej = 0, nRel = 0, nBig = 0, tc[8] = {}; static inline u64 ts() { return __rdtsc(); }
    ~Eng2() { if (tbRaw) free(tbRaw); }

    // ---------- pair table (64-byte buckets of 32-bit entries fp12|op2|i9|j9, overflow chains) ----------
    static inline u64 hsh(u64 k) { int64_t h = (int64_t)(k * HK); return (u64)(h < 0 ? -h : h) << 1; }
    inline u32 bucketOf(u64 k) const { return (u32)(((hsh(k) >> 32) * (u64)B) >> 32); }
    template <int MODE> void pairs(int s) {            // 1 insert, 0 remove; s must not be in the dense arrays
        const u64 v = val[s]; const __m512i V = _mm512_set1_epi64(v), Lm = _mm512_set1_epi64(L), K = _mm512_set1_epi64(HK), BB = _mm512_set1_epi64(B), FM = _mm512_set1_epi64(0xFFF00000ull), ONE = _mm512_set1_epi64(1), SID = _mm512_set1_epi64(s), SID9 = _mm512_set1_epi64((u64)s << 9);
        const __m512d VD = _mm512_set1_pd(vd[s]), BIG = _mm512_set1_pd(4.0e18); u64* o = buf; const __mmask8 vne1 = v != 1 ? 0xff : 0; const bool big = L >= (1ull << 51);
        auto emit = [&](__m512i key, __mmask8 m, u64 op, __m512i IJ) { __m512i H = _mm512_slli_epi64(_mm512_abs_epi64(_mm512_mullo_epi64(key, K)), 1); __m512i ix = _mm512_and_si512(_mm512_mul_epu32(_mm512_srli_epi64(H, 32), BB), _mm512_set1_epi64(0xFFFFFFFF00000000ull)); __m512i e = _mm512_or_si512(_mm512_or_si512(_mm512_and_si512(H, FM), _mm512_set1_epi64(op << 18)), _mm512_or_si512(IJ, ix)); _mm512_storeu_si512(o, _mm512_maskz_compress_epi64(m, e)); o += __builtin_popcount(m); };
        for (int k = 0; k < np; k += 8) {
            __mmask8 mk = k + 8 <= np ? 0xff : (__mmask8)((1u << (np - k)) - 1); __m512i U = _mm512_load_si512(pv + k), I = _mm512_load_si512(pid + k); __m512d UD = _mm512_load_pd(pvd + k);
            __mmask8 gt = _mm512_cmpgt_epu64_mask(U, V); __m512i IJ = _mm512_mask_blend_epi64(gt, _mm512_or_si512(SID9, I), _mm512_or_si512(_mm512_slli_epi64(I, 9), SID));
            __m512i mx = _mm512_max_epu64(U, V), mn = _mm512_min_epu64(U, V); __m512d mxd = _mm512_max_pd(UD, VD), mnd = _mm512_min_pd(UD, VD);
            __m512i S = _mm512_add_epi64(U, V); emit(S, _mm512_mask_cmple_epu64_mask(mk, S, Lm), 0, IJ);
            __m512i D = _mm512_sub_epi64(mx, mn); emit(D, _mm512_mask_cmpneq_epu64_mask(mk, D, mn), 1, IJ);
            __mmask8 ne1 = mk & vne1 & _mm512_cmpneq_epu64_mask(U, ONE);
            __mmask8 mp = ne1 & _mm512_cmp_pd_mask(_mm512_mul_pd(UD, VD), BIG, _CMP_LT_OQ); if (mp) { __m512i Q = _mm512_mullo_epi64(U, V); mp = _mm512_mask_cmple_epu64_mask(mp, Q, Lm); if (mp) emit(Q, mp, 2, IJ); }
            __m512i Q = _mm512_cvtpd_epi64(_mm512_div_pd(mxd, mnd)); if (big) { __m512i rem = _mm512_sub_epi64(mx, _mm512_mullo_epi64(Q, mn)); Q = _mm512_add_epi64(Q, _mm512_cvtpd_epi64(_mm512_div_pd(_mm512_cvtepi64_pd(rem), mnd))); }
            __mmask8 mq = _mm512_mask_cmpeq_epu64_mask(ne1, _mm512_mullo_epi64(Q, mn), mx); mq = _mm512_mask_cmpneq_epu64_mask(mq, Q, mn); if (mq) emit(Q, mq, 3, IJ);
        }
        auto one = [&](u64 key, u64 op) { u64 h = hsh(key); *o++ = ((((h >> 32) * (u64)B) >> 32) << 32) | (h & 0xFFF00000ull) | op << 18 | (u64)s << 9 | s; };
        one(v, 1); if (2 * v <= L) one(2 * v, 0); if (v != 1 && (u128)v * v <= L) one(v * v, 2);
        int m = o - buf; for (int k = 0; k < 24; k++) buf[m + k] = 0;
        for (int k = 0; k < m; k++) {
            _mm_prefetch((const char*)(tb + 16 * (size_t)(buf[k + 20] >> 32)), _MM_HINT_T0); const u32 bi = (u32)(buf[k] >> 32); u32* b = tb + 16 * (size_t)bi; u32 e = (u32)buf[k]; __m512i x = _mm512_load_si512(b); u32 fr = _mm512_testn_epi32_mask(x, x);
            if (MODE) { if (fr) b[__builtin_ctz(fr)] = e; else insOvf(bi, e); } else { if (fr) { u32 z = _mm512_cmpeq_epi32_mask(x, _mm512_set1_epi32(e)); if (z) b[__builtin_ctz(z)] = 0; } else delOvf(bi, e); }
        }
    }
    __attribute__((noinline)) void insOvf(u32 b, u32 e) { nOvf++; while (true) { u32 c = nxt[b]; if (!c) { if (frb.empty()) { nDrop++; return; } c = frb.back(); frb.pop_back(); nxt[b] = c; nxt[c] = 0; u32* q = tb + 16 * (size_t)c; _mm512_store_si512(q, _mm512_setzero_si512()); q[0] = e; return; } u32* q = tb + 16 * (size_t)c; __m512i x = _mm512_load_si512(q); u32 z = _mm512_testn_epi32_mask(x, x); if (z) { q[__builtin_ctz(z)] = e; return; } b = c; } }
    __attribute__((noinline)) void delOvf(u32 b, u32 e) {
        u32 fb = 0; int fl = -1; u32 prev = 0, c = b; bool first = true;
        while (true) { u32* q = tb + 16 * (size_t)c; if (fl < 0) { u32 z = _mm512_cmpeq_epi32_mask(_mm512_load_si512(q), _mm512_set1_epi32(e)); if (z) { fb = c; fl = __builtin_ctz(z); } } if (!nxt[c]) break; prev = c; c = nxt[c]; first = false; }
        if (fl < 0) return; u32* q = tb + 16 * (size_t)c; __m512i x = _mm512_load_si512(q); u32 nz = _mm512_test_epi32_mask(x, x); int l = 31 - __builtin_clz(nz); if (c == fb) q[fl] = 0; else { tb[16 * (size_t)fb + fl] = q[l]; q[l] = 0; }
        if (!first && !(nz & (nz - 1))) { nxt[prev] = 0; frb.push_back(c); }
    }
    int collect(u32 b, u32* out, int cap) { int m = 0; while (true) { const u32* q = tb + 16 * (size_t)b; for (int l = 0; l < 16; l++) if (q[l] && m < cap) out[m++] = q[l]; b = nxt[b]; if (!b) return m; } }
    int nPair = 0;
    int countPairs() { u64 c = 0; for (int i = 0; i < np; i++) for (int j = 0; j <= i; j++) { u64 a = max(pv[i], pv[j]), b = min(pv[i], pv[j]); c += a + b <= L; c += a > b; c += b > 1 && (u128)a * b <= L; c += b > 1 && a > b && a % b == 0; } return (int)c; }
    void rebuildTable() {
        double c = countPairs(); tbN = np; u32 nb = (u32)max(64.0, c / C.load); BX = nb / 3 + 256; size_t need = (size_t)(nb + BX) * 64;
        if (need > tbCap) { if (tbRaw) free(tbRaw); tbRaw = malloc(need + 4096); tb = (u32*)(((uintptr_t)tbRaw + 4095) & ~(uintptr_t)4095); tbCap = need; }
        B = nb; memset(tb, 0, need); nxt.assign(nb + BX, 0); frb.clear(); for (u32 k = 0; k < BX; k++) frb.push_back(nb + BX - 1 - k);
        int m = np; np = 0; for (int k = 0; k < m; k++) { int s = pid[k]; pairs<1>(s); np++; }
    }
    int tbN = 0;
    void densePush(int s) { pv[np] = val[s]; pvd[np] = vd[s]; pid[np] = s; pidx[s] = np++; }
    void densePop(int s) { int k = pidx[s]; np--; if (k != np) { pv[k] = pv[np]; pvd[k] = pvd[np]; pid[k] = pid[np]; pidx[pid[k]] = k; } }
    void poolAdd(int s) { u64 t = ts(); pairs<1>(s); densePush(s); tc[0] += ts() - t; }
    void poolDel(int s) { u64 t = ts(); densePop(s); pairs<0>(s); flg[s] = 0; fre[nfre++] = s; tc[1] += ts() - t; }

    // ---------- derived data ----------
    static inline bool has(const u64* w, int x) { return w[x >> 6] >> (x & 63) & 1; }
    inline bool p1(int s) const { return use[s] == 1 && !(flg[s] & (FS | FT)); }
    void refresh() {
        for (int p = 1; p <= n; p++) { int c = ord[p], a = da[c], b = db[c]; pos[c] = p; _mm512_store_si512(anc[c], _mm512_or_si512(_mm512_load_si512(anc[a]), _mm512_load_si512(anc[b]))); anc[c][a >> 6] |= 1ull << (a & 63); anc[c][b >> 6] |= 1ull << (b & 63); pr[c] = p1(a) | p1(b); }
    }
    i16 lastU[NS]; i16 dlt[NS + 4];
    int pressure(const u16* o, int m) {                 // sum over time of max(0, live-R)
        for (int s : starts) lastU[s] = 0; for (int p = 1; p <= m; p++) { int c = o[p]; lastU[c] = p + 1; lastU[da[c]] = p; lastU[db[c]] = p; }
        memset(dlt, 0, sizeof(i16) * (m + 3)); int live = 0; for (int s : starts) if (lastU[s] > 0) { live++; dlt[lastU[s]]--; }
        for (int p = 1; p <= m; p++) dlt[lastU[o[p]]]--;
        int ov = 0, mxl = 0, lim = R - C.slackR; for (int p = 1; p <= m; p++) { live += 1 + dlt[p]; if (live > mxl) mxl = live; int e = live - lim; ov += e > 0 ? e : 0; } maxLive = mxl; return ov;
    }

    // ---------- moves ----------
    struct Act { u16 g, a, b; }; struct Sw { u16 x, a, b; };
    static constexpr int GM = 24; Act A[4]; Sw W[2 * GM + 8]; int na = 0, nw = 0; u16 lgS[1024]; int8_t lgD[1024]; int nl = 0; u16 frd[NS]; int nf = 0; u16 oldA[2 * GM + 8], oldB[2 * GM + 8];
    inline void inc(int s) { if (flg[s] & FS) return; use[s]++; lgS[nl] = s; lgD[nl++] = 1; }
    inline void rel(int s) { if (flg[s] & FS) return; use[s]--; lgS[nl] = s; lgD[nl++] = -1; if (!use[s] && !(flg[s] & FT)) frd[nf++] = s; }
    int simulate() {
        nl = nf = 0; nSim++; for (int k = 0; k < na; k++) { int g = A[k].g; da[g] = A[k].a; db[g] = A[k].b; use[g] = 0; inc(A[k].a); if (A[k].a != A[k].b) inc(A[k].b); }
        for (int k = 0; k < nw; k++) { int x = W[k].x; oldA[k] = da[x]; oldB[k] = db[x]; da[x] = W[k].a; db[x] = W[k].b; inc(W[k].a); if (W[k].a != W[k].b) inc(W[k].b); }
        for (int k = 0; k < nw; k++) { rel(oldA[k]); if (oldA[k] != oldB[k]) rel(oldB[k]); }
        for (int q = 0; q < nf; q++) { int c = frd[q]; rel(da[c]); if (da[c] != db[c]) rel(db[c]); if (nl > 1000) break; } return na - nf;
    }
    void undo() { for (int k = nl - 1; k >= 0; k--) use[lgS[k]] -= lgD[k]; for (int k = nw - 1; k >= 0; k--) { da[W[k].x] = oldA[k]; db[W[k].x] = oldB[k]; } }
    u32 dn[NS], ep = 0; u8 fz[NS];
    bool emitDfs(int c, int dep) { if (dep > 200) return false; dn[c] = ep + 1; int a = da[c], b = db[c]; if (dn[a] != ep) { if (dn[a] == ep + 1 || !emitDfs(a, dep + 1)) return false; } if (dn[b] != ep) { if (dn[b] == ep + 1 || !emitDfs(b, dep + 1)) return false; } dn[c] = ep; ord2[++m2] = c; return true; }
    bool reorder(int mode) {                            // ord -> ord2: freed values dropped, new values placed, operands before users
        ep += 2; for (int s : starts) dn[s] = ep; for (int k = 0; k < nf; k++) fz[frd[k]] = 1; m2 = 0; bool ok = true;
        if (!mode) { for (int p = 1; p <= n && ok; p++) { int c = ord[p]; if (fz[c] || dn[c] == ep) continue; if (dn[da[c]] == ep && dn[db[c]] == ep) { dn[c] = ep; ord2[++m2] = c; } else ok = emitDfs(c, 0); } }
        else { u16 pd[NS]; int q = 0; for (int k = 0; k < na; k++) if (!fz[A[k].g]) pd[q++] = A[k].g;
            for (int p = 1; p <= n; p++) { int c = ord[p]; if (fz[c]) continue; if (dn[da[c]] != ep || dn[db[c]] != ep) { pd[q++] = c; continue; } dn[c] = ep; ord2[++m2] = c; bool ag = q > 0; while (ag) { ag = false; for (int k = 0; k < q; k++) { int y = pd[k]; if (dn[da[y]] == ep && dn[db[y]] == ep) { dn[y] = ep; ord2[++m2] = y; for (int h = k; h + 1 < q; h++) pd[h] = pd[h + 1]; q--; ag = q > 0; break; } } } }
            ok = q == 0; }
        for (int k = 0; k < nf; k++) fz[frd[k]] = 0; return ok;
    }
    u16 ord3[NS + 4];
    bool commit(int dE) {                               // after simulate(); length part of the test already passed
        int no = 0; int mode = C.wall ? rng.below(2) : 0; if (!reorder(mode)) { undo(); nCyc++; return false; }
        if (C.wall) { no = pressure(ord2, m2); if (no > over) { int m3 = m2, ml = maxLive; memcpy(ord3, ord2, sizeof(u16) * (m2 + 1)); if (reorder(1 - mode)) { int n2 = pressure(ord2, m2); if (n2 < no) no = n2, ml = maxLive; else { memcpy(ord2, ord3, sizeof(u16) * (m3 + 1)); m2 = m3; } } else { memcpy(ord2, ord3, sizeof(u16) * (m3 + 1)); m2 = m3; } maxLive = ml; }
            double d = min(0, dE) + C.lam * (no - over); if (d > 0 && rng.unif() >= exp(-d / T)) { undo(); nPrej++; return false; } }
        over = no; n = m2; memcpy(ord + 1, ord2 + 1, sizeof(u16) * n); for (int k = 0; k < nf; k++) poolDel(frd[k]); for (int k = 0; k < na; k++) if (flg[A[k].g] == 0) { bool f = false; for (int q = 0; q < nf; q++) f |= frd[q] == A[k].g; if (f) continue; flg[A[k].g] = FA; poolAdd(A[k].g); }
        { u64 t = ts(); refresh(); tc[2] += ts() - t; } nAcc++;
#ifdef PADBG
        { string e = check(); if (!e.empty()) { printf("CHECK %s na %d nw %d nf %d\n", e.c_str(), na, nw, nf); fflush(stdout); abort(); } }
#endif
        if (np > tbN * 5 / 4 + 8 || np < tbN * 3 / 4 - 8) rebuildTable(); if (n < bestN && over == 0) save(); return true;
    }
    void save() { bestN = n; best.clear(); for (int p = 1; p <= n; p++) { int c = ord[p]; best.push_back({val[c], val[da[c]], val[db[c]]}); } }
    inline bool chk(int o, int i, int j, u64 k) const { u64 a = val[i], b = val[j]; switch (o) { case 0: return a + b == k; case 1: return a - b == k; case 2: return a * b == k; default: return k * b == a; } }
    inline u64 keyOf(int o, int i, int j) const { u64 a = val[i], b = val[j]; return o == 0 ? a + b : o == 1 ? a - b : o == 2 ? a * b : a / b; }
    bool evalGroup(const u32* e, int cnt) {
        nGrp++; int self = 0, m = 0; u16 I[GM], J[GM]; u8 O[GM]; u32 any = 0;
        for (int l = 0; l < cnt; l++) { u32 x = e[l]; int i = (x >> 9) & 511, j = x & 511, o = (x >> 18) & 3; if (i == j && o == 1) { self = i; continue; } if (m == GM) { int q = rng.below(l + 1); if (q >= GM) continue; I[q] = i; J[q] = j; O[q] = o; any |= pr[i] | pr[j]; continue; } I[m] = i; J[m] = j; O[m++] = o; any |= pr[i] | pr[j]; }
        if (self) return flg[self] & FS ? false : evalDirect(self, I, J, O, m); if (m < 2) return false; if (!any && rng.unif() >= pup1) return false;
        u64 key; { int r = rng.below(m); key = keyOf(O[r], I[r], J[r]); if (O[r] == 3 && !chk(3, I[r], J[r], key)) return false; int q = 0; for (int k = 0; k < m; k++) if (chk(O[k], I[k], J[k], key)) { I[q] = I[k]; J[q] = J[k]; O[q++] = O[k]; } m = q; if (m < 2) return false; } if (nfre < 8) return false;
        struct U { u16 x, y; u8 r; } u[2 * GM]; int nu = 0; any = 0;
        for (int r = 0; r < m; r++) { int i = I[r], j = J[r]; if (i == j) continue; if (!(flg[i] & FS) && !has(anc[j], i)) { u[nu++] = {(u16)i, (u16)j, (u8)r}; any |= pr[i]; } if (!(flg[j] & FS) && !has(anc[i], j)) { u[nu++] = {(u16)j, (u16)i, (u8)r}; any |= pr[j]; } }
        if (!nu) return false; const int w = fre[nfre - 1]; val[w] = key; vd[w] = (double)key; flg[w] = 0;
        if (!any) { if (m2drawn(any)) { } }
        const int ro = rng.below(m); bool drew = false, up = false;
        for (int q = 0; q < m; q++) { int r0 = q + ro < m ? q + ro : q + ro - m; const int i0 = I[r0], j0 = J[r0]; na = 1; A[0] = {(u16)w, (u16)i0, (u16)j0}; nw = 0; int g = 0;
            for (int k = 0; k < nu; k++) { const U& z = u[k]; if (z.r == r0 || z.x == i0 || z.x == j0 || has(anc[i0], z.x) || has(anc[j0], z.x)) continue; if (!pr[z.x] && any && rng.unif() >= C.zg) continue; int d = 0; while (d < nw && W[d].x != z.x) d++; if (d < nw) { if (rng.next() & 1) W[d].b = z.y; continue; } W[nw++] = {z.x, (u16)w, z.y}; g += pr[z.x]; }
            if (!nw || (any && !g)) continue; if (!any && nw > 1) { W[0] = W[rng.below(nw)]; nw = 1; }
            int dE = simulate(); if (dE > 0) { if (any) { if (!drew) drew = true, up = rng.unif() < pup1; if (!up) { undo(); continue; } } nUp++; }
            nfre--; if (commit(dE)) return true; nfre++; if (dE > 0) return false; }
        return false;
    }
    bool m2drawn(u32) { return false; }
    bool evalDirect(int x, u16* I, u16* J, u8* O, int m) {
        if (m < 2) return false; int r = rng.below(m); int i = I[r], j = J[r]; if ((i == da[x] && j == db[x]) || (i == db[x] && j == da[x])) return false; if (i == x || j == x || has(anc[i], x) || has(anc[j], x) || !chk(O[r], i, j, val[x])) return false;
        na = 0; nw = 1; W[0] = {(u16)x, (u16)i, (u16)j}; int dE = simulate(); nDir++; return commit(dE);
    }
    inline bool visit(u32 b) {
        nVis++; const u32* e = tb + 16 * (size_t)b; __m512i x = _mm512_load_si512(e); __mmask16 nz = _mm512_test_epi32_mask(x, x); if (nz == 0xffff && nxt[b]) return visitBig(b);
        __m512i c = _mm512_conflict_epi32(_mm512_and_si512(x, _mm512_set1_epi32(0xFFF00000))); u32 g = _mm512_mask_test_epi32_mask(nz, c, c); if (!g) return false; alignas(64) u32 cf[16], ls[16]; _mm512_store_si512(cf, c);
        while (g) { int l = 31 - __builtin_clz(g); u32 grp = (cf[l] | 1u << l) & nz; g &= ~grp; _mm512_store_si512(ls, _mm512_maskz_compress_epi32(grp, x)); if (evalGroup(ls, __builtin_popcount(grp))) return true; } return false;
    }
    __attribute__((noinline)) bool visitBig(u32 b) { u32 a[512]; int m = collect(b, a, 512); sort(a, a + m); nBig++; for (int i = 0; i < m;) { int j = i + 1; while (j < m && !((a[i] ^ a[j]) & 0xFFF00000u)) j++; if (j - i >= 2 && evalGroup(a + i, j - i)) return true; i = j; } return false; }
    void relocate() {                                   // move one instruction inside its feasible window
        int p = 1 + rng.below(n), x = ord[p]; int lo = max(flg[da[x]] & FS ? 0 : pos[da[x]], flg[db[x]] & FS ? 0 : pos[db[x]]), hi = p + 1; while (hi <= n && da[ord[hi]] != x && db[ord[hi]] != x) hi++;
        int w = hi - lo - 1; if (w < 2) return; int q = lo + 1 + rng.below(w); if (q == p) return; nRel++;
        memcpy(ord2, ord, sizeof(u16) * (n + 1)); if (q < p) memmove(ord2 + q + 1, ord2 + q, sizeof(u16) * (p - q)); else memmove(ord2 + p, ord2 + p + 1, sizeof(u16) * (q - p)); ord2[q] = x; int no = pressure(ord2, n); if (no > over) { double d = C.lam * (no - over); if (rng.unif() >= exp(-d / T)) return; } over = no;
        int a = min(p, q), b = max(p, q); for (int k = a; k <= b; k++) { ord[k] = ord2[k]; pos[ord[k]] = k; } if (n < bestN && over == 0) save();
    }
    void setT(double t) { T = t; pup1 = (float)exp(-1 / t); }
#include "rebuild2.h"
#include "exact2.h"
    // ---------- load / run ----------
    bool init(const Puzzle& p, const vector<Step>& prog, const Cfg2& c, u64 seed) {
        P = p; L = p.L; R = p.R; C = c; rng = Rng(seed); memset(flg, 0, sizeof flg); memset(use, 0, sizeof use); memset(dn, 0, sizeof dn); memset(fz, 0, sizeof fz); memset(pr, 0, sizeof pr); memset(anc, 0, sizeof anc); memset(pos, 0, sizeof pos); ep = 2; np = n = 0; nfre = 0; starts.clear(); for (int s = NS - 1; s >= 1; s--) fre[nfre++] = s;
        val[0] = 0; vd[0] = 0; da[0] = db[0] = 0; unordered_map<u64, int> mp; set<u64> tg(p.T.begin(), p.T.end()); auto mk = [&](u64 v) { int s = fre[--nfre]; val[s] = v; vd[s] = (double)v; mp[v] = s; flg[s] = FA; return s; };
        for (u64 v : p.S) if (!mp.count(v)) { int s = mk(v); flg[s] |= FS; da[s] = db[s] = 0; starts.push_back(s); }
        for (auto& st : prog) { if (mp.count(st.v)) continue; if (!mp.count(st.a) || !mp.count(st.b)) return false; if (nfre < 16) return false; int a = mp[st.a], b = mp[st.b]; int s = mk(st.v); da[s] = a; db[s] = b; if (tg.count(st.v)) flg[s] |= FT; ord[++n] = s; }
        for (u64 v : p.T) if (!mp.count(v)) return false;
        for (int q = 1; q <= n; q++) { int x = ord[q]; use[da[x]]++; if (da[x] != db[x]) use[db[x]]++; }
        for (int q = n; q >= 1; q--) { int x = ord[q]; if (!use[x] && !(flg[x] & FT)) { use[da[x]]--; if (da[x] != db[x]) use[db[x]]--; for (int k = q; k < n; k++) ord[k] = ord[k + 1]; n--; flg[x] = 0; fre[nfre++] = x; } }
        for (int s : starts) densePush(s); for (int q = 1; q <= n; q++) densePush(ord[q]); rebuildTable(); refresh(); over = C.wall ? pressure(ord, n) : 0; if (over == 0) save(); return true;
    }
    vector<pair<double, int>> trace;
    void run(double secs, double tEnd = 1e300) {
        const u64 tq = ts(); double t0 = cpuNow(); u32 q[16]; for (auto& x : q) x = rng.below(B); u64 it = 0; setT(C.T0); double cred = 0; u64 lastX = 0;
        while (true) {
            if (C.ch > 0 && (double)tcCh < C.ch * (double)(ts() - tq)) { int x = ord[1 + rng.below(n)]; chainMove(x); }
            for (int k = 0; k < 128; k++, it++) { u32& r = q[it & 15]; u32 b = r; r = rng.below(B); _mm_prefetch((const char*)(tb + 16 * (size_t)r), _MM_HINT_T0); if (b < B && visit(b) && C.wall) { cred += C.reloc; u64 t = ts(); while (cred >= 1) { cred -= 1; relocate(); } tc[3] += ts() - t; } }
            if (C.xev > 0 && nAcc - lastX >= (u64)C.xev) { lastX = nAcc; exactPrune(); }
            if ((it & 0xfff) == 0) { double f = (cpuNow() - t0) / secs; if (f >= 1 || wallNow() > tEnd) break; setT(C.T0 * pow(C.T1 / C.T0, f)); }
        }
        tc[7] += ts() - tq;
    }
    string check() {
        vector<int> u(NS, 0); for (int p = 1; p <= n; p++) { int c = ord[p]; if (pos[c] != p) return "pos"; int a = da[c], b = db[c]; if ((!(flg[a] & FS) && pos[a] >= p) || (!(flg[b] & FS) && pos[b] >= p)) return "order"; if (!(flg[a] & FA) || !(flg[b] & FA)) return "inactive"; u[a]++; if (a != b) u[b]++; u64 x = val[a], y = val[b], v = val[c]; if (!(x + y == v || (x > y && x - y == v) || (y > x && y - x == v) || (u128)x * y == v || (y && x % y == 0 && x / y == v) || (x && y % x == 0 && y / x == v))) return "deriv"; if (v < 1 || v > L) return "range"; }
        for (int p = 1; p <= n; p++) { int c = ord[p]; if (use[c] != u[c]) return "use"; if (!u[c] && !(flg[c] & FT)) return "dead"; } if (np != n + (int)starts.size()) return "np"; set<u64> d; for (int k = 0; k < np; k++) if (!d.insert(pv[k]).second) return "dup"; return "";
    }
};
