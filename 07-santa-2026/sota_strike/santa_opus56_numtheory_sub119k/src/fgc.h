// fgc.h - fast grand-canonical annealer over value sets (santa_opus56).
// Same ensemble as the public "slow cooling" engine (adds with total rate s, every closure-redundant value removed with rate 1), but
// a freshly added spare stays VIRTUAL: it is priced from its table bucket and the dominator matrix in ~60 ns and only inserted when it
// becomes needed. D[v] = set of values without which v cannot be derived (greatest fixpoint over all relations inside V).
#pragma once
#include "pa.h"
struct CfgF { double shi = 4, slo = 0.02, rb = 0.3, load = 8, eps = 0.02; int shrink = 1, chTry = 600, deep = 0; double pw = 1; int tabu = 0, fresh = 0, reg = 0, om = 1, outcur = 0, late = 1, sla = 16, dM = 200; double dp = 0, up = 1, lam0 = 0.1, lam1 = 2; int grow = 0, gs = 6, gm = 20, gb2 = 200, gb3 = 6; double gsec = 0; double ly = 0, lc = 0.3, pu = 0.02, sc = 0, fh = 0, f0 = 0.6, f1 = 0.9; double band[8] = {0, 11, 0.42, 0.55, 0.88, 1.1, 0, 0}; int nb = 3; };

struct FGC {
    static constexpr int NS = 512, MS = 24; static constexpr u64 HK = 0x9E3779B97F4A7C15ull | 1; enum { FS = 1, FT = 2, FA = 4 };
    alignas(64) u64 val[NS]; alignas(64) double vd[NS]; alignas(64) u64 pv[NS + 8]; alignas(64) double pvd[NS + 8]; alignas(64) u64 pid[NS + 8]; alignas(64) u64 buf[4 * NS + 64]; alignas(64) u64 D[NS][8];
    struct Sup { u16 p, q; }; Sup sup[NS][MS]; u8 ns[NS]; u16 ess[NS][2]; u16 nEss[NS]; u16 pidx[NS]; u8 flg[NS]; u16 ord[NS + 4]; int n = 0, np = 0; u16 fre[NS]; int nfre = 0; vector<int> starts;
    u32 B = 0, BX = 0; u32* tb = nullptr; void* tbRaw = nullptr; size_t tbCap = 0; vector<u32> nxt, frb; u64 nOvf = 0, nDrop = 0;
    Puzzle P; u64 L; CfgF C; Rng rng; double s = 1; int bestN = 1 << 30; vector<u64> bestSet;
    alignas(64) u64 M[8]; int nM = 0; alignas(64) u64 remM[8];
    struct Cd { u32 b, fp; }; vector<Cd> cand; vector<u64> inl; u32 inlMask = 0; int sinceList = 0;     // candidate list (lazy)
    u64 nEv = 0, nAdd = 0, nNull = 0, nCommit = 0, nFail = 0, nReal = 0, nStale = 0, nRemX = 0, nPriced = 0, nProd = 0, tc[8] = {}; static inline u64 ts() { return __rdtsc(); }
    ~FGC() { if (tbRaw) free(tbRaw); }
    static inline u64 hsh(u64 k) { int64_t h = (int64_t)(k * HK); return (u64)(h < 0 ? -h : h) << 1; }
    inline u32 bucketOf(u64 k) const { return (u32)(((hsh(k) >> 32) * (u64)B) >> 32); }
    static inline bool has(const u64* w, int x) { return w[x >> 6] >> (x & 63) & 1; }
    // size field: a value outside the wanted size bands has weight exp(-hs * h), h = distance to the bands (0..1); drives the walk into a layered structure
    vector<float> hT; double hs = 0; static inline int sk0(u64 x) { const double d = (double)x; u64 b; memcpy(&b, &d, 8); return (int)((b >> 44) - (1023ull << 8)); }
    inline float hOf(u64 v) const { return hT[sk0(v)]; }
    double fieldB = 0; void initField() { vector<double> t; for (u64 v : P.T) t.push_back(log2((double)v)); sort(t.begin(), t.end()); fieldB = t[t.size() * 3 / 4]; hT.assign((64 << 8) + 2, 0.f); for (size_t i = 0; i < hT.size(); i++) { const double l = i / 256.0; double d = 1e9; for (int k = 0; k < C.nb; k++) { double lo = C.band[2 * k], hi = C.band[2 * k + 1]; if (lo > 0 && lo < 2) lo *= fieldB; if (hi > 0 && hi < 2) hi *= fieldB; d = min(d, l < lo ? lo - l : l > hi ? l - hi : 0.0); } hT[i] = (float)min(1.0, d / 2); } }
    // value -> slot
    static constexpr int HB = 11; u64 hk[1 << HB]; u16 hv[1 << HB];
    inline int look(u64 v) const { u32 i = (v * HK) >> (64 - HB); while (hk[i]) { if (hk[i] == v) return hv[i]; i = (i + 1) & ((1 << HB) - 1); } return 0; }
    void hput(u64 v, int sl) { u32 i = (v * HK) >> (64 - HB); while (hk[i]) i = (i + 1) & ((1 << HB) - 1); hk[i] = v; hv[i] = sl; }
    void hdel(u64 v) { const u32 mk = (1 << HB) - 1; u32 i = (v * HK) >> (64 - HB); while (hk[i] != v) i = (i + 1) & mk; u32 j = i; for (;;) { j = (j + 1) & mk; if (!hk[j]) break; u32 k = (hk[j] * HK) >> (64 - HB); if (((j - k) & mk) >= ((j - i) & mk)) { hk[i] = hk[j]; hv[i] = hv[j]; i = j; } } hk[i] = 0; }

    // ---------- pair table ----------
    inline bool inList(u32 b, u32 fp) { u32 h = (b * 64u + (fp >> 26)) & inlMask; u64& w = inl[h >> 6]; if (w >> (h & 63) & 1) return true; w |= 1ull << (h & 63); return false; }
    inline void offList(u32 b, u32 fp) { u32 h = (b * 64u + (fp >> 26)) & inlMask; inl[h >> 6] &= ~(1ull << (h & 63)); }
    template <int MODE> void pairs(int sl) {           // 1 insert, 0 remove; sl must not be in the dense arrays
        const u64 v = val[sl]; const __m512i V = _mm512_set1_epi64(v), Lm = _mm512_set1_epi64(L), K = _mm512_set1_epi64(HK), BB = _mm512_set1_epi64(B), FM = _mm512_set1_epi64(0xFFF00000ull), ONE = _mm512_set1_epi64(1), SID = _mm512_set1_epi64(sl), SID9 = _mm512_set1_epi64((u64)sl << 9);
        const __m512d VD = _mm512_set1_pd(vd[sl]), BIG = _mm512_set1_pd(4.0e18); u64* o = buf; const __mmask8 vne1 = v != 1 ? 0xff : 0; const bool big = L >= (1ull << 51);
        auto emit = [&](__m512i key, __mmask8 m, u64 op, __m512i IJ) { __m512i H = _mm512_slli_epi64(_mm512_abs_epi64(_mm512_mullo_epi64(key, K)), 1); __m512i ix = _mm512_and_si512(_mm512_mul_epu32(_mm512_srli_epi64(H, 32), BB), _mm512_set1_epi64(0xFFFFFFFF00000000ull)); __m512i e = _mm512_or_si512(_mm512_or_si512(_mm512_and_si512(H, FM), _mm512_set1_epi64(op << 18)), _mm512_or_si512(IJ, ix)); _mm512_storeu_si512(o, _mm512_maskz_compress_epi64(m, e)); o += __builtin_popcount(m); };
        for (int k = 0; k < np; k += 8) {
            __mmask8 mk = k + 8 <= np ? 0xff : (__mmask8)((1u << (np - k)) - 1); __m512i U = _mm512_load_si512(pv + k), I = _mm512_load_si512(pid + k); __m512d UD = _mm512_load_pd(pvd + k);
            __mmask8 gt = _mm512_cmpgt_epu64_mask(U, V); __m512i IJ = _mm512_mask_blend_epi64(gt, _mm512_or_si512(SID9, I), _mm512_or_si512(_mm512_slli_epi64(I, 9), SID));
            __m512i mx = _mm512_max_epu64(U, V), mn = _mm512_min_epu64(U, V); __m512d mxd = _mm512_max_pd(UD, VD), mnd = _mm512_min_pd(UD, VD);
            __m512i S = _mm512_add_epi64(U, V); emit(S, _mm512_mask_cmple_epu64_mask(mk, S, Lm), 0, IJ);
            __m512i Df = _mm512_sub_epi64(mx, mn); emit(Df, _mm512_mask_cmpneq_epu64_mask(mk, Df, mn), 1, IJ);
            __mmask8 ne1 = mk & vne1 & _mm512_cmpneq_epu64_mask(U, ONE);
            __mmask8 mp = ne1 & _mm512_cmp_pd_mask(_mm512_mul_pd(UD, VD), BIG, _CMP_LT_OQ); if (mp) { __m512i Q = _mm512_mullo_epi64(U, V); mp = _mm512_mask_cmple_epu64_mask(mp, Q, Lm); if (mp) emit(Q, mp, 2, IJ); }
            __m512i Q = _mm512_cvtpd_epi64(_mm512_div_pd(mxd, mnd)); if (big) { __m512i rem = _mm512_sub_epi64(mx, _mm512_mullo_epi64(Q, mn)); Q = _mm512_add_epi64(Q, _mm512_cvtpd_epi64(_mm512_div_pd(_mm512_cvtepi64_pd(rem), mnd))); }
            __mmask8 mq = _mm512_mask_cmpeq_epu64_mask(ne1, _mm512_mullo_epi64(Q, mn), mx); mq = _mm512_mask_cmpneq_epu64_mask(mq, Q, mn); if (mq) emit(Q, mq, 3, IJ);
        }
        auto one = [&](u64 key, u64 op) { u64 h = hsh(key); *o++ = ((((h >> 32) * (u64)B) >> 32) << 32) | (h & 0xFFF00000ull) | op << 18 | (u64)sl << 9 | sl; };
        one(v, 1); if (2 * v <= L) one(2 * v, 0); if (v != 1 && (u128)v * v <= L) one(v * v, 2);
        int m = o - buf; for (int k = 0; k < 24; k++) buf[m + k] = 0; const __m512i FPM = _mm512_set1_epi32(0xFFF00000);
        for (int k = 0; k < m; k++) {
            _mm_prefetch((const char*)(tb + 16 * (size_t)(buf[k + 20] >> 32)), _MM_HINT_T0); const u32 bi = (u32)(buf[k] >> 32); u32* b = tb + 16 * (size_t)bi; u32 e = (u32)buf[k]; __m512i x = _mm512_load_si512(b); u32 fr = _mm512_testn_epi32_mask(x, x);
            if (MODE) { flSet(bi, e); u32 eq = _mm512_mask_cmpeq_epi32_mask((__mmask16)~fr, _mm512_and_si512(x, FPM), _mm512_set1_epi32(e & 0xFFF00000u)); if (fr) b[__builtin_ctz(fr)] = e; else { insOvf(bi, e); eq |= 1; } if (eq && !inList(bi, e)) cand.push_back({bi, e & 0xFFF00000u}); }
            else { if (fr) { u32 z = _mm512_cmpeq_epi32_mask(x, _mm512_set1_epi32(e)); if (z) b[__builtin_ctz(z)] = 0; } else delOvf(bi, e); }
        }
    }
    __attribute__((noinline)) void insOvf(u32 b, u32 e) { nOvf++; while (true) { u32 c = nxt[b]; if (!c) { if (frb.empty()) { nDrop++; return; } c = frb.back(); frb.pop_back(); nxt[b] = c; nxt[c] = 0; u32* q = tb + 16 * (size_t)c; _mm512_store_si512(q, _mm512_setzero_si512()); q[0] = e; return; } u32* q = tb + 16 * (size_t)c; __m512i x = _mm512_load_si512(q); u32 z = _mm512_testn_epi32_mask(x, x); if (z) { q[__builtin_ctz(z)] = e; return; } b = c; } }
    __attribute__((noinline)) void delOvf(u32 b, u32 e) {
        u32 fb = 0; int fl = -1; u32 prev = 0, c = b; bool first = true;
        while (true) { u32* q = tb + 16 * (size_t)c; if (fl < 0) { u32 z = _mm512_cmpeq_epi32_mask(_mm512_load_si512(q), _mm512_set1_epi32(e)); if (z) { fb = c; fl = __builtin_ctz(z); } } if (!nxt[c]) break; prev = c; c = nxt[c]; first = false; }
        if (fl < 0) return; u32* q = tb + 16 * (size_t)c; __m512i x = _mm512_load_si512(q); u32 nz = _mm512_test_epi32_mask(x, x); int l = 31 - __builtin_clz(nz); if (c == fb) q[fl] = 0; else { tb[16 * (size_t)fb + fl] = q[l]; q[l] = 0; }
        if (!first && !(nz & (nz - 1))) { nxt[prev] = 0; frb.push_back(c); }
    }
    int countPairs() { u64 c = 0; for (int i = 0; i < np; i++) for (int j = 0; j <= i; j++) { u64 a = max(pv[i], pv[j]), b = min(pv[i], pv[j]); c += a + b <= L; c += a > b; c += b > 1 && (u128)a * b <= L; c += b > 1 && a > b && a % b == 0; } return (int)c; }
    int tbN = 0;
    void rebuildTable() {
        double c = countPairs(); tbN = np; u32 nb = (u32)max(64.0, c / C.load); BX = nb / 3 + 256; size_t need = (size_t)(nb + BX) * 64;
        if (need > tbCap) { if (tbRaw) free(tbRaw); tbRaw = malloc(need + 4096); tb = (u32*)(((uintptr_t)tbRaw + 4095) & ~(uintptr_t)4095); tbCap = need; }
        B = nb; memset(tb, 0, need); nxt.assign(nb + BX, 0); frb.clear(); for (u32 k = 0; k < BX; k++) frb.push_back(nb + BX - 1 - k);
        u32 q = 1; while (q < B * 64u) q <<= 1; fl.assign((size_t)B * 4 + 8, 0); inl.assign(q >> 6, 0); inlMask = q - 1; cand.clear(); int m = np; np = 0; for (int k = 0; k < m; k++) { int sl = pid[k]; pairs<1>(sl); np++; } for (int st : starts) { const u64 h = hsh(val[st]); flSet((u32)(((h >> 32) * (u64)B) >> 32), (u32)h); } listCand();
    }
    void listCand() {                                   // exact rebuild of the candidate list
        cand.clear(); fill(inl.begin(), inl.end(), 0); sinceList = 0; const __m512i FPM = _mm512_set1_epi32(0xFFF00000);
        for (u32 b = 0; b < B; b++) { __m512i x = _mm512_load_si512(tb + 16 * (size_t)b); __mmask16 nz = _mm512_test_epi32_mask(x, x); if (nz == 0xffff && nxt[b]) { u32 a[512]; int m = collect(b, a, 512); sort(a, a + m); for (int i = 0; i < m;) { int j = i + 1; while (j < m && !((a[i] ^ a[j]) & 0xFFF00000u)) j++; if (j - i >= 2 && !inList(b, a[i])) cand.push_back({b, a[i] & 0xFFF00000u}); i = j; } continue; }
            __m512i c = _mm512_conflict_epi32(_mm512_and_si512(x, FPM)); u32 g = _mm512_mask_test_epi32_mask(nz, c, c); if (!g) continue; alignas(64) u32 cf[16]; _mm512_store_si512(cf, c);
            while (g) { int l = 31 - __builtin_clz(g); u32 grp = (cf[l] | 1u << l) & nz; g &= ~grp; u32 e = tb[16 * (size_t)b + l]; if (__builtin_popcount(grp) >= 2 && !inList(b, e)) cand.push_back({b, e & 0xFFF00000u}); } }
    }
    int collect(u32 b, u32* out, int cap) { int m = 0; while (true) { const u32* q = tb + 16 * (size_t)b; for (int l = 0; l < 16; l++) if (q[l] && m < cap) out[m++] = q[l]; b = nxt[b]; if (!b) return m; } }
    inline int group(u32 b, u32 fp, u32* out, int cap) const { // entries of bucket chain b with fingerprint fp
        int m = 0; const __m512i F = _mm512_set1_epi32(fp), FPM = _mm512_set1_epi32(0xFFF00000); while (true) { const u32* q = tb + 16 * (size_t)b; __m512i x = _mm512_load_si512(q); __mmask16 nz = _mm512_test_epi32_mask(x, x); __mmask16 z = _mm512_mask_cmpeq_epi32_mask(nz, _mm512_and_si512(x, FPM), F); if (m + 16 <= cap) { _mm512_storeu_si512(out + m, _mm512_maskz_compress_epi32(z, x)); m += __builtin_popcount(z); } if (nz != 0xffff) return m; b = nxt[b]; if (!b) return m; }
    }
    inline bool chk(int o, int i, int j, u64 k) const { u64 a = val[i], b = val[j]; switch (o) { case 0: return a + b == k; case 1: return a - b == k; case 2: return a * b == k; default: return k * b == a; } }
    inline u64 keyOf(int o, int i, int j) const { u64 a = val[i], b = val[j]; return o == 0 ? a + b : o == 1 ? a - b : o == 2 ? a * b : a / b; }

    // ---------- relations / supports ----------
    struct Tri { u16 i, j; }; Tri tr[128]; int nt = 0; int dbl = 0, sq = 0;   // relations of a value with V: x = i o j ; dbl / sq: slot of 2x / x*x
    int relations(u64 v) {                              // fills tr[], returns their number
        u64 h = hsh(v); u32 e[192]; int m = group((u32)(((h >> 32) * (u64)B) >> 32), (u32)h & 0xFFF00000u, e, 192); nt = 0; for (int k = 0; k < m; k++) { int i = (e[k] >> 9) & 511, j = e[k] & 511, o = (e[k] >> 18) & 3; if (i == j && o == 1) continue; if (chk(o, i, j, v) && nt < 128) tr[nt++] = {(u16)i, (u16)j}; }
        dbl = v <= L / 2 ? look(2 * v) : 0; sq = v > 1 && v <= 3000000000ull && v * v <= L ? look(v * v) : 0; return nt;
    }
    u8 ovs[NS]; u16 rfl[NS]; int nrfl = 0;   // ovs: some supports were not recorded
    inline void addSup(int v, int p, int q) { if (flg[v] & FS) return; dirtyE(v); int k = ns[v]; if (k < MS) { sup[v][k] = {(u16)p, (u16)q}; ns[v] = k + 1; } else ovs[v] = 1; }
    void refill(int x) { ns[x] = 0; ovs[x] = 0; if (val[x] == 1) addSup(x, starts[0], starts[0]); relations(val[x]); for (int k = 0; k < nt; k++) addSup(x, tr[k].i, tr[k].j); }   // 1 = k / k is always derivable
    void link(int x) { ns[x] = 0; ovs[x] = 0; if (val[x] == 1) addSup(x, starts[0], starts[0]); relations(val[x]); for (int k = 0; k < nt; k++) { int i = tr[k].i, j = tr[k].j; addSup(x, i, j); if (i != j) { addSup(i, x, j); addSup(j, x, i); } } if (dbl) addSup(dbl, x, x); if (sq) addSup(sq, x, x); }
    void unlink(int x) { relations(val[x]); auto drop = [&](int v) { if (!(flg[v] & FS)) dirtyE(v); int m = 0; for (int k = 0; k < ns[v]; k++) if (sup[v][k].p != x && sup[v][k].q != x) sup[v][m++] = sup[v][k]; ns[v] = m; if (ovs[v] && m < 8 && nrfl < NS) rfl[nrfl++] = v; }; nrfl = 0; for (int k = 0; k < nt; k++) { drop(tr[k].i); drop(tr[k].j); } if (dbl) drop(dbl); if (sq) drop(sq); for (int k = 0; k < nrfl; k++) if (rfl[k] != x) refill(rfl[k]); }
    void resupport() { for (int q = 0; q < np; q++) { int x = pid[q]; if (!(flg[x] & FS)) refill(x); } }

    // ---------- dominators, removable set, essential operands ----------
    u32 ep = 0; vector<int> lastPd; u8 stt[NS]; u16 pos[NS]; alignas(64) u64 Do[NS][8]; u8 dE[NS]; u16 dEl[NS]; int ndE = 0; u64 tR[4] = {}, nDE = 0, nSupSum = 0, nLateSum = 0, nWl = 0, nPend = 0;
    struct Late { u16 v, p, q; }; Late lt[NS * MS]; u16 wq[4096];
    static inline __m512i bitv(int x) { return _mm512_maskz_set1_epi64((__mmask8)(1u << (x >> 6)), (long long)(1ull << (x & 63))); }
    inline void dirtyE(int v) { if (!dE[v]) { dE[v] = 1; dEl[ndE++] = v; } }
    bool recompute() {                                  // false when some value cannot be derived any more
        u64 t0 = ts(); const __m512i all = _mm512_set1_epi64(-1); memset(stt, 0, sizeof stt); for (int st : starts) stt[st] = 1; u16 no[NS + 4], pd[NS]; int m = 0, npd = 0, nl = 0;
        auto tryV = [&](int v) { __m512i A = all; u32 c = 0; const int nv = ns[v]; const Sup* sp = sup[v]; const int nl0 = nl; for (int k = 0; k < nv; k++) { const u32 p = sp[k].p, q = sp[k].q, e = stt[p] & stt[q]; A = _mm512_mask_and_epi64(A, (__mmask8)-(int)e, A, _mm512_or_si512(_mm512_load_si512(D[p]), _mm512_load_si512(D[q]))); c += e; lt[nl] = {(u16)v, (u16)p, (u16)q}; nl += 1 - e; }
            if (!c && C.reg && ovs[v] && (stt[dp[v]] & stt[dq[v]])) { c = 1; A = _mm512_or_si512(_mm512_load_si512(D[dp[v]]), _mm512_load_si512(D[dq[v]])); } if (!c) { nl = nl0; return false; } _mm512_store_si512(Do[v], _mm512_load_si512(D[v])); _mm512_store_si512(D[v], _mm512_or_si512(A, bitv(v))); stt[v] = 1; no[++m] = v; return true; };
        for (int q = 1; q <= n; q++) { int v = ord[q]; if (__builtin_expect(!tryV(v), 0)) { pd[npd++] = v; nPend++; continue; } bool ag = npd > 0; while (__builtin_expect(ag, 0)) { ag = false; for (int k = 0; k < npd; k++) if (tryV(pd[k])) { for (int h = k; h + 1 < npd; h++) pd[h] = pd[h + 1]; npd--; ag = npd > 0; break; } } }
        if (npd) { lastPd.assign(pd, pd + npd); for (int k = 1; k <= m; k++) _mm512_store_si512(D[no[k]], _mm512_load_si512(Do[no[k]])); tc[2] += ts() - t0; return false; } for (int q = 1; q <= n; q++) { ord[q] = no[q]; pos[no[q]] = q; nSupSum += ns[no[q]]; } nLateSum += nl; const u64 tA = ts(); tR[0] += tA - t0;
        auto relax = [&](int v, int p, int q) { __m512i o = _mm512_load_si512(D[v]), A = _mm512_or_si512(_mm512_and_si512(o, _mm512_or_si512(_mm512_load_si512(D[p]), _mm512_load_si512(D[q]))), bitv(v)); if (!_mm512_cmpneq_epi64_mask(A, o)) return false; _mm512_store_si512(D[v], A); return true; };
        int qh = 0, qt = 0; if (!C.late) nl = 0; for (int k = 0; k < nl; k++) { const Late& z = lt[k]; const __m512i X = _mm512_or_si512(_mm512_load_si512(D[z.p]), _mm512_load_si512(D[z.q])); if (__builtin_expect(_mm512_test_epi64_mask(_mm512_andnot_si512(X, _mm512_load_si512(D[z.v])), all) != 0, 0)) { if (relax(z.v, z.p, z.q) && qt < 4000) wq[qt++] = z.v; } }
        while (qh < qt) { int v = wq[qh++]; nWl++; const int nv = ns[v]; const Sup* sp = sup[v]; for (int k = 0; k < nv; k++) { const int p = sp[k].p, q = sp[k].q; if (!(flg[p] & FS) && relax(p, v, q) && qt < 4000) wq[qt++] = p; if (q != p && !(flg[q] & FS) && relax(q, v, p) && qt < 4000) wq[qt++] = q; } if (nv && val[v] <= L / 2) { int d2 = look(2 * val[v]); if (d2 && !(flg[d2] & FS) && relax(d2, v, v) && qt < 4000) wq[qt++] = d2; } }
        const u64 tB = ts(); tR[1] += tB - tA;
        // removable = in no other row; rows that changed tell which operand lists changed their circular supports
        __m512i z1 = _mm512_setzero_si512(), z2 = z1, df = z1; for (int q = 1; q <= n; q++) { const int v = ord[q]; __m512i r = _mm512_load_si512(D[v]); z2 = _mm512_or_si512(z2, _mm512_and_si512(z1, r)); z1 = _mm512_or_si512(z1, r); df = _mm512_or_si512(df, _mm512_xor_si512(r, _mm512_load_si512(Do[v]))); }
        __m512i mm = _mm512_andnot_si512(z2, _mm512_load_si512(remM)); _mm512_store_si512(M, mm); nM = 0; for (u64 w : M) nM += __builtin_popcountll(w);
        alignas(64) u64 dfa[8]; _mm512_store_si512(dfa, df); for (int w = 0; w < 8; w++) for (u64 y = dfa[w]; y; y &= y - 1) { int t = w * 64 + __builtin_ctzll(y); if ((flg[t] & FA) && !(flg[t] & FS)) dirtyE(t); }
        const u64 tCC = ts(); tR[2] += tCC - tB; nDE += ndE;
        for (int k = 0; k < ndE; k++) { const int v = dEl[k]; dE[v] = 0; if (!(flg[v] & FA) || (flg[v] & FS)) continue; int a = 0, b = 0; bool first = true; const int w = v >> 6, sh = v & 63; const Sup* sp = sup[v]; for (int h = 0; h < ns[v]; h++) { const int p = sp[h].p, q = sp[h].q; if ((D[p][w] | D[q][w]) >> sh & 1) continue; if (first) { a = p; b = q == p ? 0 : q; first = false; } else { if (a != p && a != q) a = 0; if (b != p && b != q) b = 0; if (!(a | b)) break; } }
            if (a && !has(remM, a)) a = 0; if (b && !has(remM, b)) b = 0; if (!a) { a = b; b = 0; } setEss(v, a, b); } ndE = 0; tR[3] += ts() - tCC;
        tc[2] += ts() - t0; nRec++; return true;
    }
    inline void setEss(int v, int a, int b) { int o = ess[v][0], p = ess[v][1]; if (o) nEss[o]--; if (p) nEss[p]--; if (a) nEss[a]++; if (b) nEss[b]++; ess[v][0] = a; ess[v][1] = b; }
    u64 nRec = 0;
    void insertReal(u64 v, int before = 0) {            // V += v (order position fixed by recompute)
        if (look(v)) { printf("BAD insert %llu\n", (unsigned long long)v); fflush(stdout); abort(); }
        int sl = fre[--nfre]; val[sl] = v; vd[sl] = (double)v; flg[sl] = FA; ns[sl] = 0; remM[sl >> 6] |= 1ull << (sl & 63); link(sl); hput(v, sl); u64 t = ts(); pairs<1>(sl); tc[0] += ts() - t; pv[np] = v; pvd[np] = vd[sl]; ph[np] = v * HK; pvi[np] = 1.0 / vd[sl]; pid[np] = sl; pidx[sl] = np++; (void)before; int at = n; for (int k = 0; k < ns[sl]; k++) at = min<int>(at, max(pos[sup[sl][k].p], pos[sup[sl][k].q])); n++; for (int q = n; q > at + 1; q--) { ord[q] = ord[q - 1]; pos[ord[q]] = q; } ord[at + 1] = sl; pos[sl] = at + 1; setEss(sl, 0, 0); nReal++; sinceList++; if (lyOn) bmAdd(sl);
    }
    void eraseReal(int u) {                             // V -= u (supports and table; order compacted)
        if (!u || (flg[u] & (FS | FT)) || !(flg[u] & FA)) { printf("BAD erase u %d val %llu flg %d nM %d nX %d nNew %d inM %d inrem %d\n", u, (unsigned long long)val[u], flg[u], nM, nX, nNew, (int)has(M, u), (int)has(remM, u)); fflush(stdout); abort(); }
        u64 v = val[u]; int k = pidx[u]; np--; if (k != np) { pv[k] = pv[np]; pvd[k] = pvd[np]; ph[k] = ph[np]; pvi[k] = pvi[np]; pid[k] = pid[np]; pidx[pid[k]] = k; } hdel(v); bmDel++; u64 t = ts(); pairs<0>(u); tc[1] += ts() - t; unlink(u); flg[u] = 0; remM[u >> 6] &= ~(1ull << (u & 63)); fre[nfre++] = u; setEss(u, 0, 0); for (int q = pos[u]; q < n; q++) { ord[q] = ord[q + 1]; pos[ord[q]] = q; } n--;
        if (relations(v) >= 2) { u64 h = hsh(v); u32 b = (u32)(((h >> 32) * (u64)B) >> 32), fp = (u32)h & 0xFFF00000u; if (!inList(b, fp)) cand.push_back({b, fp}); } sinceList++;
    }

    // ---------- virtual spares ----------
    struct Spare { u64 v; int nt; Tri t[12]; alignas(64) u64 DX[8]; int nr; struct { u16 u, w; } r[16]; };
    Spare X[2]; int nX = 0; struct NewU { u16 u; u8 mask; }; NewU nw[24]; int nNew = 0; struct { u16 u, w; } jr[8]; int njr = 0;
    inline void rescue(Spare& x, int w, int p) { for (int k = 0; k < 2; k++) { int u = ess[w][k]; if (!u) return; if (has(x.DX, u) || has(D[p], u)) continue; bool d = false; for (int q = 0; q < x.nr; q++) d |= x.r[q].u == u && x.r[q].w == w; if (!d && x.nr < 16) { x.r[x.nr].u = u; x.r[x.nr++].w = w; } } }
    bool price(Spare& x, u32 b, u32 fp) {               // candidate from the list -> spare; false when stale
        u32 e[64]; int m = group(b, fp, e, 64); nPriced++; if (m < 2) return false; u64 key = 0; { int st = m > 2 ? rng.below(m) : 0; for (int q = 0; q < m && !key; q++) { u32 z = e[q + st < m ? q + st : q + st - m]; int i = (z >> 9) & 511, j = z & 511, o = (z >> 18) & 3; if (i == j && o == 1) { return false; } if (!key) { u64 kk = keyOf(o, i, j); if (o == 3 && kk * val[j] != val[i]) continue; if (((u32)hsh(kk) & 0xFFF00000u) == fp) key = kk; } } }
        if (!key || look(key)) return false; x.v = key; x.nt = 0; __m512i A = _mm512_set1_epi64(-1); int cnt = 0;
        for (int q = 0; q < m; q++) { int i = (e[q] >> 9) & 511, j = e[q] & 511, o = (e[q] >> 18) & 3; if (i == j && o == 1) { if (val[i] == key) return false; continue; } if (!chk(o, i, j, key)) continue; cnt++; A = _mm512_and_si512(A, _mm512_or_si512(_mm512_load_si512(D[i]), _mm512_load_si512(D[j]))); if (x.nt < 12) x.t[x.nt++] = {(u16)i, (u16)j}; }
        if (cnt < 2) return false; _mm512_store_si512(x.DX, A); x.nr = 0; for (int q = 0; q < x.nt; q++) { int i = x.t[q].i, j = x.t[q].j; if (i == j) continue; rescue(x, i, j); rescue(x, j, i); }
        return true;
    }
    void calcNew() {                                    // values that become removable thanks to the virtual spares
        nNew = 0; njr = 0; if (!nX) return; struct { u16 u, w; u8 m; } a[48]; int na = 0; for (int k = 0; k < nX; k++) for (int q = 0; q < X[k].nr; q++) a[na++] = {X[k].r[q].u, X[k].r[q].w, (u8)(1 << k)};
        if (nX == 2) { u64 v1 = X[0].v, v2 = X[1].v, hi = max(v1, v2), lo = min(v1, v2); auto tri = [&](u64 z) { if (!z || z > L) return; int w = look(z); if (!w) return; for (int k = 0; k < 2; k++) { int u = ess[w][k]; if (u && !has(X[0].DX, u) && !has(X[1].DX, u) && na < 44) a[na++] = {(u16)u, (u16)w, 3}; } }; tri(hi + lo); tri(hi - lo); if (lo > 1) { if ((u128)hi * lo <= L) tri(hi * lo); if (hi % lo == 0) tri(hi / lo); } }
        for (int i = 0; i < na; i++) { int u = a[i].u; bool dup = has(M, u); for (int k = 0; k < nNew; k++) dup |= nw[k].u == u; if (dup) continue; int c = 0, ms = 0; for (int j = i; j < na; j++) if (a[j].u == u) { bool d = false; for (int h = i; h < j; h++) d |= a[h].u == u && a[h].w == a[j].w; if (!d) c++, ms |= a[j].m; } if (c >= nEss[u] && nNew < 24) nw[nNew++] = {(u16)u, (u8)ms}; }
    }
    u64 tab[256] = {}; int tp = 0; u64 nTabu = 0, nFresh = 0, nFreshGain = 0, nFreshProd = 0;
    inline bool isTabu(u64 v) const { for (int k = 0; k < C.tabu; k++) if (tab[k] == v) return true; return false; }
    void dropCand(size_t k) { offList(cand[k].b, cand[k].fp); cand[k] = cand.back(); cand.pop_back(); }
    bool draw(Spare& x) {                               // uniform candidate of the real V
        for (int g = 0; g < 200; g++) { if (cand.empty()) return false; size_t k = rng.below(cand.size()); Cd c = cand[k]; if (!price(x, c.b, c.fp)) { dropCand(k); nStale++; continue; } if (C.tabu && isTabu(x.v)) { nTabu++; continue; } if (hs > 0) { const float h = hOf(x.v); if (h > 0 && rng.unif() > exp(-hs * h)) return false; } return true; } return false;
    }
    void realize(int mask) { for (int k = 0; k < nX; k++) if (mask >> k & 1) insertReal(X[k].v); int m = 0; for (int k = 0; k < nX; k++) if (!(mask >> k & 1)) { if (m != k) X[m] = X[k]; m++; } nX = m; }
    void reprice() { int m = 0; for (int k = 0; k < nX; k++) { u64 h = hsh(X[k].v); Spare t; if (price(t, (u32)(((h >> 32) * (u64)B) >> 32), (u32)h & 0xFFF00000u) && t.v == X[k].v) X[m++] = t; } nX = m; }
#include "regs.h"
#include "rebuildf.h"
#include "deep.h"
#include "scan.h"
#include "grow.h"
#include "layer.h"
    void after() {                                      // bookkeeping after V changed
        nCommit++; if (np > tbN * 5 / 4 + 8 || np < tbN * 3 / 4 - 8) { rebuildTable(); resupport(); recompute(); } else if (sinceList > 250) { listCand(); flRebuild(); resupport(); recompute(); }
        if (nX) reprice(); calcNew(); if (C.reg) { for (int k = 0; k < C.om; k++) omove(); if (curX == 0 && n < bestN) saveReg(); } else if (nM == 0 && n < bestN) save();
#ifdef FDBG
        check();
#endif
    }
    void removeU(int u, int mask) {                     // V := V + needed spares - u
        if (C.reg && !repair(u, mask)) return;
        size_t c0 = cand.size(); realize(mask); u64 v = val[u]; if (C.tabu) { tab[tp] = v; tp = (tp + 1) % C.tabu; } eraseReal(u); if (C.reg) install(); if (!recompute()) { if (C.reg) { printf("FATAL reg recompute\n"); fflush(stdout); abort(); } nFail++; insertReal(v); if (!recompute()) { printf("FATAL recompute after re-adding %llu mask %d\n", (unsigned long long)v, mask); for (int y : lastPd) { printf(" pending %llu flg %d ns %d ovs %d:", (unsigned long long)val[y], flg[y], ns[y], ovs[y]); for (int h = 0; h < ns[y]; h++) printf("(%llu,%llu)", (unsigned long long)val[sup[y][h].p], (unsigned long long)val[sup[y][h].q]); printf(" real %d", relations(val[y])); for (int h = 0; h < nt; h++) printf("[%llu,%llu]", (unsigned long long)val[tr[h].i], (unsigned long long)val[tr[h].j]); printf("\n"); } fflush(stdout); abort(); } } after(); if (C.fresh && nX == 0 && nM == 0) freshScan(c0);
    }
    void freshScan(size_t c0) {                         // price every candidate created by the last commit; keep one that frees two or more values
        for (size_t k = c0; k < cand.size() && k < c0 + 200; k++) { Spare& x = X[0]; if (!price(x, cand[k].b, cand[k].fp)) continue; nFresh++; if (!x.nr) continue; nX = 1; calcNew(); if (nNew) nFreshProd++; if (nNew >= 2) { nFreshGain++; return; } nX = 0; nNew = 0; } nX = 0; nNew = 0;
    }
    void event() {
        nEv++; const double tot = s + nX + nM + nNew; double r = rng.unif() * tot;
        if (r < s) { nAdd++; if (nfre < 16) return; if (nX == 2) { if (C.reg && !addReal(3)) { nX = nNew = 0; return; } realize(3); if (C.reg) install(); recompute(); after(); }
            if (nX && rng.unif() < C.eps * nX) { if (C.reg && !addReal(3)) return; size_t c0 = cand.size(); realize(3); if (C.reg) install(); if (!recompute()) abort(); after(); if (cand.size() > c0) { size_t k = c0 + rng.below(cand.size() - c0); Spare x; if (price(x, cand[k].b, cand[k].fp)) { X[nX++] = x; calcNew(); } } return; }
            if (!draw(X[nX])) return; for (int k = 0; k < nX; k++) if (X[k].v == X[nX].v) return; nX++; if (nX > 1 || X[0].nr) calcNew(); else nNew = 0; if (nNew) nProd++; return; }
        int k = (int)(r - s); if (k < nX) { nRemX++; if (k == 0 && nX == 2) X[0] = X[1]; nX--; if (nX) calcNew(); else nNew = 0; return; } k -= nX;
        if (k < nM) { int u = pickM(k); removeU(u, 0); return; } k -= nM; if (k < nNew) removeU(nw[k].u, nw[k].mask);
    }
    int pickM(int r) const { for (int w = 0; w < 8; w++) { int c = __builtin_popcountll(M[w]); if (r < c) return w * 64 + (int)__builtin_ctzll(_pdep_u64(1ull << r, M[w])); r -= c; } return 0; }
    void save() { bestN = n; bestSet.clear(); for (int q = 1; q <= n; q++) bestSet.push_back(val[ord[q]]); }
    void prune() { nX = nNew = 0; if (C.reg) { lam = 1e6; for (int fail = 0; nM && fail < 40;) { int n0 = n; removeU(pickM(rng.below(nM)), 0); nX = nNew = 0; fail = n < n0 ? 0 : fail + 1; } if (curX == 0 && n < bestN) saveReg(); return; } while (nM) { int u = pickM(rng.below(nM)); u64 v = val[u]; eraseReal(u); if (!recompute()) { insertReal(v); recompute(); break; } } if (n < bestN) save(); }
    void run(double secs) {
        const u64 tq = ts(); double t0 = cpuNow(); s = C.shi; for (u64 it = 0;; it++) { if ((it & 15) == 0 && C.ly > 0 && (double)tcLy < C.ly * (double)(ts() - tq)) { const u64 t = ts(); for (int g = 0; g < 400 && !lyVisit(); g++) if (ts() - t > 100000) break; tcLy += ts() - t; } if ((it & 15) == 0 && C.sc > 0 && (double)tcSc < C.sc * (double)(ts() - tq)) { u64 t = ts(); for (int g = 0; g < 400 && !scanMove(); g++) if (ts() - t > 100000) break; tcSc += ts() - t; } if ((it & 15) == 0 && C.dp > 0 && (double)tcDp < C.dp * (double)(ts() - tq)) { u64 t = ts(); for (int g = 0; g < 20 && !deepMove(); g++) if (ts() - t > 100000) break; tcDp += ts() - t; } if ((it & 15) == 0 && C.rb > 0 && (double)tcCh < C.rb * (double)(ts() - tq)) { u64 t = ts(); rebuildMove(); tcCh += ts() - t; } if ((it & 255) == 0) { double f = (cpuNow() - t0) / secs; if (f >= 1) break; s = C.shi * pow(C.slo / C.shi, C.pw == 1 ? f : pow(f, C.pw)); hs = C.fh * (f < C.f0 ? 1 : f < C.f1 ? (C.f1 - f) / (C.f1 - C.f0) : 0); lam = f > 0.93 ? 100 : C.lam0 * pow(C.lam1 / C.lam0, f); } event(); } tc[7] += ts() - tq; if (C.outcur) { nX = nNew = 0; if (C.reg && curX == 0) saveReg(); else if (!C.reg) save(); return; } prune();
    }
    bool init(const Puzzle& p, const vector<u64>& S, const CfgF& c, u64 seed, const vector<Step>* st = nullptr) {
        P = p; L = p.L; C = c; rng = Rng(seed); hs = 0; initField(); memset(flg, 0, sizeof flg); memset(hk, 0, sizeof hk); memset(pos, 0, sizeof pos); memset(dE, 0, sizeof dE); ndE = 0; memset(Do, 0, sizeof Do); memset(D, 0, sizeof D); memset(remM, 0, sizeof remM); memset(ns, 0, sizeof ns); memset(ess, 0, sizeof ess); memset(nEss, 0, sizeof nEss); val[0] = 0; vd[0] = 0; ep = 0; n = np = nfre = 0; nX = nNew = 0; starts.clear(); for (int q = NS - 1; q >= 1; q--) fre[nfre++] = q; set<u64> tg(p.T.begin(), p.T.end());
        auto mk = [&](u64 v, int f) { int sl = fre[--nfre]; val[sl] = v; vd[sl] = (double)v; flg[sl] = FA | f; hput(v, sl); pv[np] = v; pvd[np] = vd[sl]; ph[np] = v * HK; pvi[np] = 1.0 / vd[sl]; pid[np] = sl; pidx[sl] = np++; return sl; };
        for (u64 v : p.S) if (!look(v)) starts.push_back(mk(v, FS)); for (u64 v : S) if (!look(v)) { if (nfre < 24) return false; bool t = tg.count(v); int sl = mk(v, t ? FT : 0); if (!t) remM[sl >> 6] |= 1ull << (sl & 63); ord[++n] = sl; pos[sl] = n; }
        if (!c.grow) for (u64 v : p.T) if (!look(v)) return false; if (C.reg && (!st || !initSched(*st))) return false; rebuildTable(); resupport(); if (!recompute()) return false; if (C.reg) { evalCur(); if (curX == 0) saveReg(); } else if (!nM) save(); return true;
    }
    void check() {                                      // debug: supports, order, removable set by brute force
        static u64 cc = 0; if (++cc % 1000) return; set<u64> V; for (int k = 0; k < np; k++) V.insert(pv[k]); if ((int)V.size() != np) { printf("CHECK dup\n"); abort(); } if (np != n + (int)starts.size()) { printf("CHECK np\n"); abort(); }
        auto clo = [&](u64 without, vector<u64> extra) { set<u64> W(V); W.erase(without); for (u64 e : extra) W.insert(e); set<u64> h(P.S.begin(), P.S.end()); vector<u64> hv(h.begin(), h.end()); bool ch = true; while (ch) { ch = false; for (u64 v : W) if (!h.count(v)) { bool ok = false; for (u64 a : hv) { if (h.count(v - a) && v > a) ok = true; if (h.count(v + a)) ok = true; if (a > 1 && v % a == 0 && h.count(v / a)) ok = true; if (a <= L / v && h.count(a * v) && v > 0) ok = true; if (a > v && h.count(a - v)) ok = true; if (a > v && a % v == 0 && h.count(a / v)) ok = true; if (v == 1) ok = true; if (ok) break; } if (ok) { h.insert(v); hv.push_back(v); ch = true; } } } return h.size() >= set<u64>([&] { set<u64> q(W); for (u64 z : P.S) q.insert(z); return q; }()).size(); };
        if (!clo(0, {})) { printf("CHECK closure\n"); abort(); } int bad = 0; for (int q = 1; q <= n; q++) { int u = ord[q]; if (flg[u] & FT) continue; bool r = clo(val[u], {}); if (r != has(M, u)) bad++; } if (bad) printf("CHECK removable set differs for %d values\n", bad);
        // virtual pricing against brute force
        static u64 tot = 0, miss = 0, fals = 0, prod = 0; Spare x; for (int g = 0; g < 10; g++) if (draw(x)) { Spare sv0 = X[0]; int on = nX; X[0] = x; nX = 1; calcNew(); set<u64> nwv; for (int k = 0; k < nNew; k++) nwv.insert(val[nw[k].u]); X[0] = sv0; nX = on; for (int q = 1; q <= n; q++) { int u = ord[q]; if ((flg[u] & FT) || has(M, u)) continue; bool r = clo(val[u], {x.v}); prod += r; bool f = nwv.count(val[u]); miss += r && !f; fals += f && !r; tot++; } calcNew(); }
        static u64 lp = 0; if (cc - lp >= 20000) { lp = cc; printf("  price check: productive pairs %llu missed %llu false %llu\n", (unsigned long long)prod, (unsigned long long)miss, (unsigned long long)fals); fflush(stdout); }
    }
};
