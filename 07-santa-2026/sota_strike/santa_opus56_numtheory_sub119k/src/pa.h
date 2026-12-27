// pa.h - pooled plateau annealer over ordered SSA programs (santa_opus56).
// State  : an ordered straight-line program (every value has one chosen derivation and a position), always valid.
// Pool   : active values + recently used "ghost" values. All pair results of the pool live in a cache-line bucket
//          table of 32-bit entries (fingerprint | op | i | j). A value w that is produced by >=2 pairs shows up as equal
//          fingerprints inside ONE bucket, so a candidate is found and priced (~30 ns) without touching the table.
// Energy : #instructions + lambda * (register overflow summed over time).
#pragma once
#include <bits/stdc++.h>
#include <immintrin.h>
#ifdef _WIN32
#include <windows.h>
#endif
using namespace std;
typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8; typedef int16_t i16; typedef unsigned __int128 u128;

struct Puzzle { string id; vector<u64> S, T; u64 L; int R; };
struct Ins { char op; int a, b, d; };
struct Step { u64 v, a, b; };                         // value, operands (values)

static vector<string> splitCsv(const string& s) { vector<string> f; string c; bool q = false; for (char ch : s) { if (ch == '"') q = !q; else if (ch == ',' && !q) { f.push_back(c); c.clear(); } else if (ch != '\r') c += ch; } f.push_back(c); return f; }
static vector<u64> nums(const string& s) { vector<u64> v; u64 x = 0; bool in = false; for (char c : s) { if (c >= '0' && c <= '9') { x = x * 10 + (c - '0'); in = true; } else if (in) { v.push_back(x); x = 0; in = false; } } if (in) v.push_back(x); return v; }
static map<string, Puzzle> loadPuzzles(const char* fn) { map<string, Puzzle> P; ifstream f(fn); string l; getline(f, l); auto h = splitCsv(l); while (getline(f, l)) { if (l.empty()) continue; auto c = splitCsv(l); Puzzle p; for (size_t i = 0; i < h.size() && i < c.size(); i++) { if (h[i] == "id") p.id = c[i]; else if (h[i] == "starting_values") p.S = nums(c[i]); else if (h[i] == "targets") p.T = nums(c[i]); else if (h[i] == "value_limit") p.L = strtoull(c[i].c_str(), 0, 10); else if (h[i] == "registers") p.R = atoi(c[i].c_str()); } P[p.id] = p; } return P; }

static double cpuNow() {
#ifdef _WIN32
    FILETIME a, b, c, d; GetThreadTimes(GetCurrentThread(), &a, &b, &c, &d); auto f = [](FILETIME x) { return ((u64)x.dwHighDateTime << 32 | x.dwLowDateTime) * 1e-7; }; return f(c) + f(d);
#else
    timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9;
#endif
}
static double wallNow() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
struct Rng { u64 s; Rng(u64 x = 1) : s(x * 0x9E3779B97F4A7C15ull + 0x1234567) {} inline u64 next() { s += 0xA0761D6478BD642Full; u128 t = (u128)s * (s ^ 0xE7037ED1A0B428DBull); return (u64)(t >> 64) ^ (u64)t; } inline u32 below(u32 n) { return (u32)(((next() >> 32) * (u64)n) >> 32); } inline float unif() { return (next() >> 40) * (1.0f / (1 << 24)); } };

struct Cfg {
    double T0 = 0.35, T1 = 0.10; int ghosts = 60; double lam = 0.03; int wall = 1; double reloc = 1.0; double spec = 0.0; int slackR = 0; double chain = 0; double hub = 0; double chShare = 0; int chMin = 2, chTry = 200; double chUp = 1; int xev = 0; };

struct Eng {
    static constexpr int NS = 512, INF = 0x3FFF; static constexpr u64 HK = 0x9E3779B97F4A7C15ull | 1;
    enum { FS = 1, FT = 2, FA = 4, FP = 8 };
    alignas(64) u64 val[NS]; alignas(64) double vd[NS]; alignas(64) u64 pv[NS + 8]; alignas(64) double pvd[NS + 8]; alignas(64) u64 pid[NS + 8];
    alignas(64) u64 buf[4 * NS + 64];
    u16 da[NS], db[NS], pidx[NS], dom[NS], dep[NS]; i16 pos[NS], tt[NS]; u8 cs[NS], use[NS], flg[NS], cone[NS]; u16 ord[NS + 4], ord2[NS + 4], gl[NS]; int n = 0, np = 0, ng = 0; vector<u16> fre;
    u32 B = 0, BX = 0; u32* tb = nullptr; void* tbRaw = nullptr; size_t tbCap = 0; vector<u32> nxt, frb; u64 nOvf = 0; u64* fw = nullptr; vector<u64> fwRaw;
    Puzzle P; u64 L; int R; Cfg C; Rng rng; float pup[8]; double T = 0.2; int over = 0, maxLive = 0;
    int bestN = 1 << 30; vector<Step> best;
    // stats
    u64 nVis = 0, nGrp = 0, nSim = 0, nAcc = 0, nNew = 0, nDrop = 0, nUp = 0, nPrej = 0, nRel = 0, nEv = 0, nDir = 0;
    u64 tc[8] = {}; static inline u64 ts() { return __rdtsc(); }
    Eng() {}
    ~Eng() { if (tbRaw) free(tbRaw); }

    // ---------- pair table ----------
    static inline u64 hsh(u64 k) { int64_t h = (int64_t)(k * HK); return (u64)(h < 0 ? -h : h) << 1; }
    inline u32 bucketOf(u64 k) const { return (u32)(((hsh(k) >> 32) * (u64)B) >> 32); }
    template <int MODE> void pairs(int s) {            // MODE 1 insert, 0 remove; s must not be in the dense arrays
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
            _mm_prefetch((const char*)(tb + 16 * (size_t)(buf[k + 20] >> 32)), _MM_HINT_T0); u32* b = tb + 16 * (size_t)(buf[k] >> 32); u32 e = (u32)buf[k]; __m512i x = _mm512_load_si512(b);
            u32 fr = _mm512_testn_epi32_mask(x, x);
            const u32 bi = (u32)(buf[k] >> 32);
            if (MODE) { fw[bi] |= 1ull << (e >> 26); if (fr) b[__builtin_ctz(fr)] = e; else insOvf(bi, e); }
            else { u32 z = _mm512_cmpeq_epi32_mask(x, _mm512_set1_epi32(e)); if (fr) { if (z) { b[__builtin_ctz(z)] = 0; fw[bi] = wordOf(_mm512_mask_mov_epi32(x, (__mmask16)(z & -z), _mm512_setzero_si512())); } } else { delOvf(bi, e); u64 w = 0; for (u32 c = bi;;) { w |= wordOf(_mm512_load_si512(tb + 16 * (size_t)c)); c = nxt[c]; if (!c) break; } fw[bi] = w; } }
        }
    }
    static inline u64 wordOf(__m512i x) { __mmask16 nz = _mm512_test_epi32_mask(x, x); __m512i f = _mm512_srli_epi32(x, 26); const __m512i one = _mm512_set1_epi64(1); __m512i a = _mm512_maskz_sllv_epi64((__mmask8)nz, one, _mm512_cvtepu32_epi64(_mm512_castsi512_si256(f))), b = _mm512_maskz_sllv_epi64((__mmask8)(nz >> 8), one, _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(f, 1))); return _mm512_reduce_or_epi64(_mm512_or_si512(a, b)); }
    // chains: every bucket of a chain except the last one is full
    __attribute__((noinline)) void insOvf(u32 b, u32 e) { nOvf++; while (true) { u32 c = nxt[b]; if (!c) { if (frb.empty()) { nDrop++; return; } c = frb.back(); frb.pop_back(); nxt[b] = c; nxt[c] = 0; u32* q = tb + 16 * (size_t)c; _mm512_store_si512(q, _mm512_setzero_si512()); q[0] = e; return; } u32* q = tb + 16 * (size_t)c; __m512i x = _mm512_load_si512(q); u32 z = _mm512_testn_epi32_mask(x, x); if (z) { q[__builtin_ctz(z)] = e; return; } b = c; } }
    __attribute__((noinline)) void delOvf(u32 b, u32 e) {
        u32 fb = 0; int fl = -1; u32 prev = 0, c = b; bool first = true;
        while (true) { u32* q = tb + 16 * (size_t)c; if (fl < 0) { u32 z = _mm512_cmpeq_epi32_mask(_mm512_load_si512(q), _mm512_set1_epi32(e)); if (z) { fb = c; fl = __builtin_ctz(z); } } if (!nxt[c]) break; prev = c; c = nxt[c]; first = false; }
        if (fl < 0) return; u32* q = tb + 16 * (size_t)c; __m512i x = _mm512_load_si512(q); u32 nz = _mm512_test_epi32_mask(x, x); int l = 31 - __builtin_clz(nz); if (c == fb) q[fl] = 0; else { tb[16 * (size_t)fb + fl] = q[l]; q[l] = 0; }
        if (!first && !(nz & (nz - 1))) { nxt[prev] = 0; frb.push_back(c); }
    }
    int collect(u32 b, u32* out, int cap) { int m = 0; while (true) { const u32* q = tb + 16 * (size_t)b; for (int l = 0; l < 16; l++) if (q[l] && m < cap) out[m++] = q[l]; b = nxt[b]; if (!b) return m; } }
    int countPairs() { u64 c = 0; for (int i = 0; i < np; i++) for (int j = 0; j <= i; j++) { u64 a = max(pv[i], pv[j]), b = min(pv[i], pv[j]); c += a + b <= L; c += a > b; c += b > 1 && (u128)a * b <= L; c += b > 1 && a > b && a % b == 0; } return (int)c; }
    void allocTable(int cap) {                          // cap = expected pool size
        double c = countPairs(); double f = (double)cap / max(1, np); u32 nb = (u32)max(64.0, c * f * f / 6.0); BX = nb / 4 + 256; size_t need = (size_t)(nb + BX) * 64;
        if (need > tbCap) { if (tbRaw) free(tbRaw); tbRaw = malloc(need + 4096); tb = (u32*)(((uintptr_t)tbRaw + 4095) & ~(uintptr_t)4095); tbCap = need; }
        B = nb; memset(tb, 0, need); nxt.assign(nb + BX, 0); fwRaw.assign(nb + 16, 0); fw = (u64*)(((uintptr_t)fwRaw.data() + 63) & ~(uintptr_t)63); frb.clear(); for (u32 k = 0; k < BX; k++) frb.push_back(nb + BX - 1 - k);
    }
    void rebuildTable(int cap) { allocTable(cap); int m = np; np = 0; for (int k = 0; k < m; k++) { int s = pid[k]; pairs<1>(s); np++; } }
    void densePush(int s) { pv[np] = val[s]; pvd[np] = vd[s]; pid[np] = s; pidx[s] = np++; flg[s] |= FP; }
    void densePop(int s) { int k = pidx[s]; np--; if (k != np) { pv[k] = pv[np]; pvd[k] = pvd[np]; pid[k] = pid[np]; pidx[pid[k]] = k; } flg[s] &= ~FP; }
    void poolAdd(int s) { u64 t = ts(); pairs<1>(s); densePush(s); nNew++; tc[0] += ts() - t; }
    void poolDel(int s) { u64 t = ts(); densePop(s); pairs<0>(s); flg[s] = 0; fre.push_back(s); tc[1] += ts() - t; }

    // ---------- derived data ----------
    inline int nca(int u, int v) { while (u != v) { if (dep[u] >= dep[v]) u = dom[u]; else v = dom[v]; } return u; }
    void refresh() {
        for (int p = 1; p <= n; p++) { dom[ord[p]] = NS - 1; }
        dep[0] = 0;
        for (int p = n; p >= 1; p--) { int c = ord[p]; if (flg[c] & FT) dom[c] = 0; dep[c] = dep[dom[c]] + 1; int a = da[c], b = db[c]; if (!(flg[a] & (FS | FT))) dom[a] = dom[a] == NS - 1 ? c : nca(dom[a], c); if (b != a && !(flg[b] & (FS | FT))) dom[b] = dom[b] == NS - 1 ? c : nca(dom[b], c); cone[c] = 0; }
        for (int p = 1; p <= n; p++) { int c = ord[p]; int d = dom[c]; if (d) cone[d] += 1 + cone[c]; tt[c] = p; cs[c] = 0; }
        if (C.hub > 0) listHubs(); if (C.chShare > 0) listChains();
        for (int k = 0; k < ng; k++) { int g = gl[k]; int a = da[g], b = db[g]; if (a && (flg[a] & FA) && (flg[b] & FA)) { tt[g] = max(pos[a], pos[b]); cs[g] = 1; } else { tt[g] = INF; cs[g] = 9; } }
    }
    i16 lastU[NS]; i16 dlt[NS + 4];
    int pressure(const u16* o, int m) {                 // sum over time of max(0, live-R)
        for (int k = 0; k < (int)starts.size(); k++) lastU[starts[k]] = 0;
        for (int p = 1; p <= m; p++) { int c = o[p]; lastU[c] = p + 1; lastU[da[c]] = p; lastU[db[c]] = p; }
        memset(dlt, 0, sizeof(i16) * (m + 3)); int live = 0; for (int s : starts) if (lastU[s] > 0) { live++; dlt[lastU[s]]--; }
        for (int p = 1; p <= m; p++) dlt[lastU[o[p]]]--;
        int ov = 0, mxl = 0, lim = R - C.slackR; for (int p = 1; p <= m; p++) { live += 1 + dlt[p]; if (live > mxl) mxl = live; int e = live - lim; ov += e > 0 ? e : 0; } maxLive = mxl; return ov;
    }
    vector<int> starts;

    // ---------- moves ----------
    struct Act { int g, a, b, ip; }; struct Sw { int x, a, b; };
    static constexpr int GM = 40; Act A[8]; Sw W[GM + 4]; int na, nw; u16 lgS[512]; i16 lgD[512]; int nl; u16 frd[NS]; int nf; u16 oldA[GM + 4], oldB[GM + 4], gA[8], gB[8];
    inline void inc(int s) { use[s]++; lgS[nl] = s; lgD[nl++] = 1; }
    inline void rel(int s) { if (flg[s] & FS) return; use[s]--; lgS[nl] = s; lgD[nl++] = -1; if (!use[s] && !(flg[s] & FT)) frd[nf++] = s; }
    int simulate() {
        nl = nf = 0; for (int k = 0; k < na; k++) { gA[k] = da[A[k].g]; gB[k] = db[A[k].g]; da[A[k].g] = A[k].a; db[A[k].g] = A[k].b; use[A[k].g] = 0; inc(A[k].a); if (A[k].a != A[k].b) inc(A[k].b); }
        for (int k = 0; k < nw; k++) { int x = W[k].x; oldA[k] = da[x]; oldB[k] = db[x]; da[x] = W[k].a; db[x] = W[k].b; inc(W[k].a); if (W[k].a != W[k].b) inc(W[k].b); }
        for (int k = 0; k < nw; k++) { rel(oldA[k]); if (oldA[k] != oldB[k]) rel(oldB[k]); }
        for (int q = 0; q < nf; q++) { int c = frd[q]; rel(da[c]); if (da[c] != db[c]) rel(db[c]); if (nl > 440) break; }
        nSim++; return na - nf;
    }
    void undo() { for (int k = nl - 1; k >= 0; k--) use[lgS[k]] -= lgD[k]; for (int k = nw - 1; k >= 0; k--) { da[W[k].x] = oldA[k]; db[W[k].x] = oldB[k]; } for (int k = na - 1; k >= 0; k--) { da[A[k].g] = gA[k]; db[A[k].g] = gB[k]; } }
    bool nlFull() { return nl > 440; }
    void buildOrder() {                                 // ord -> ord2 with frees removed and activations inserted before ip
        u8 fm[NS]; for (int k = 0; k < nf; k++) flg[frd[k]] |= 128; int m = 0; int nip = INF; for (int k = 0; k < na; k++) nip = min(nip, A[k].ip); bool dn[8] = {};
        for (int p = 1; p <= n; p++) { while (p == nip) { for (int k = 0; k < na; k++) if (!dn[k] && A[k].ip == p) { if (!(flg[A[k].g] & 128)) ord2[++m] = A[k].g; dn[k] = true; } nip = INF; for (int k = 0; k < na; k++) if (!dn[k]) nip = min(nip, A[k].ip); } int c = ord[p]; ord2[m + 1] = c; m += !(flg[c] & 128); }
        for (int k = 0; k < nf; k++) flg[frd[k]] &= ~128; m2 = m; (void)fm;
    }
    int m2 = 0; int newSlot = 0;                        // newSlot: slot of a brand new value inside A (0 = none)
    // after simulate() passed the length test; dE = change of length. returns true when committed
    bool finish(int dE) {
        buildOrder(); int no = over;
        if (C.wall) { no = pressure(ord2, m2); double d = dE + C.lam * (no - over); if (d > 0) { if (dE > 0) d = C.lam * (no - over); /* length part already drawn */ if (d > 0 && rng.unif() >= exp(-d / T)) { undo(); nPrej++; return false; } } }
        over = no; for (int k = 0; k < na; k++) { int g = A[k].g; if (flg[g] & FP) ghostDel(g); flg[g] |= FA; }
        for (int k = 0; k < nf; k++) { int c = frd[k]; flg[c] &= ~FA; pos[c] = INF; gl[ng++] = c; }
        n = m2; for (int p = 1; p <= n; p++) { int c = ord2[p]; ord[p] = c; pos[c] = p; }
        for (int k = 0; k < na; k++) if (!(flg[A[k].g] & FP)) poolAdd(A[k].g); trimGhosts();
#ifdef PADBG
        { for (int p = 1; p <= n; p++) ; string e = check(); if (!e.empty()) { printf("CHECK %s after acc %llu na %d nw %d nf %d dE %d\n", e.c_str(), (unsigned long long)nAcc, na, nw, nf, dE); for (int k = 0; k < na; k++) printf(" act g %d (%llu) a %d b %d ip %d fl %d pos %d\n", A[k].g, (unsigned long long)val[A[k].g], A[k].a, A[k].b, A[k].ip, flg[A[k].g], pos[A[k].g]); for (int k = 0; k < nw; k++) printf(" sw x %d a %d b %d old %d %d pos %d use %d\n", W[k].x, W[k].a, W[k].b, oldA[k], oldB[k], pos[W[k].x], use[W[k].x]); for (int k = 0; k < nf; k++) printf(" freed %d use %d\n", frd[k], use[frd[k]]); fflush(stdout); abort(); } }
#endif
        { u64 t = ts(); refresh(); tc[2] += ts() - t; } nAcc++; if (n < bestN && over == 0 && (!C.wall || maxLive <= R)) save(); return true;
    }
    void ghostDel(int g) { for (int k = 0; k < ng; k++) if (gl[k] == g) { memmove(gl + k, gl + k + 1, sizeof(u16) * (ng - k - 1)); ng--; return; } }
    void save() { bestN = n; best.clear(); for (int p = 1; p <= n; p++) { int c = ord[p]; best.push_back({val[c], val[da[c]], val[db[c]]}); } }

    inline bool chk(int o, int i, int j, u64 k) { u64 a = val[i], b = val[j]; switch (o) { case 0: return a + b == k; case 1: return a - b == k; case 2: return a * b == k; default: return k * b == a; } }
    bool evalGroup(const u32* e, int cnt) {
        int self = 0, m = 0; u16 I[GM], J[GM]; u8 O[GM]; nGrp++;
        for (int l = 0; l < cnt; l++) { u32 x = e[l]; int i = (x >> 9) & 511, j = x & 511, o = (x >> 18) & 3; if (i == j && o == 1) { self = i; continue; } if (m == GM) { if (rng.below(cnt) < GM) { int q = rng.below(GM); I[q] = i; J[q] = j; O[q] = o; } continue; } I[m] = i; J[m] = j; O[m++] = o; }
        if (self && (flg[self] & FA)) return evalDirect(self, I, J, O, m);
        if (m < 2) return false;
        // cheapest derivation of w
        int bc = 1 << 30, r0 = -1; for (int r = 0; r < m; r++) { int c = (cs[I[r]] + cs[J[r]]) * 0x10000 + max(tt[I[r]], tt[J[r]]); if (c < bc) bc = c, r0 = r; }
        if (bc >= 9 * 0x10000) return false; if (specDue && !self && bc < 0x10000) { specGhost(I, J, O, m, r0); return true; } int tw = bc & 0xffff, cw = 1 + (bc >> 16); if (cw > 2) return false;
        na = nw = 0; int gain = 0; int ux[GM], uy[GM], us[GM], nu = 0;
        for (int r = 0; r < m; r++) { if (r == r0) continue; int x = I[r], y = J[r]; if (x == y) continue; if (tt[x] < tt[y]) swap(x, y); if (cs[x] || tt[x] <= tw || tt[y] >= tt[x]) continue; int s = (int)cone[x] - cs[y]; if (s < 0) continue; int q = 0; while (q < nu && ux[q] != x) q++; if (q < nu) { if (s > us[q]) { gain += s - us[q]; us[q] = s; uy[q] = y; } continue; } ux[nu] = x; uy[nu] = y; us[nu++] = s; gain += s; }
        if (!nu) return false; int est = cw - gain; bool drawn = false;
        if (est > 0) { if (nu < 2) { if (rng.unif() >= pup[min(est, 7)]) return false; drawn = true; } }
        u64 key; if (self) key = val[self]; else { int r = 0; while (r < m - 1 && O[r] == 3) r++; u64 a = val[I[r]], b = val[J[r]]; key = O[r] == 0 ? a + b : O[r] == 1 ? a - b : O[r] == 2 ? a * b : a / b; } for (int q = 0; q < m; q++) if (!chk(O[q], I[q], J[q], key)) return false;
        // build the move
        int w = self; if (!w) { if (fre.size() < 4) return false; w = fre.back(); val[w] = key; vd[w] = (double)key; flg[w] = 0; da[w] = db[w] = 0; }
        int xm = INF; for (int k = 0; k < nu; k++) xm = min<int>(xm, pos[ux[k]]);
        auto ghostAct = [&](int g, int ip) { for (int k = 0; k < na; k++) if (A[k].g == g) { A[k].ip = min(A[k].ip, ip); return; } A[na++] = {g, da[g], db[g], ip}; };
        if (cs[I[r0]]) ghostAct(I[r0], xm); if (cs[J[r0]]) ghostAct(J[r0], xm); A[na++] = {w, I[r0], J[r0], xm};
        for (int k = 0; k < nu; k++) { if (cs[uy[k]]) { if (na >= 6) continue; ghostAct(uy[k], pos[ux[k]]); } W[nw++] = {ux[k], w, uy[k]}; }
        // a ghost activated for a later x must also precede an earlier use
        int dE = simulate(); if (nlFull()) { undo(); return false; }
        if (dE > 0 && !drawn && rng.unif() >= pup[min(dE, 7)]) { undo(); return false; }
        if (dE > 0) nUp++; newSlot = self ? 0 : w; if (newSlot) fre.pop_back(); bool ok = finish(dE); if (!ok && newSlot) { fre.push_back(newSlot); newSlot = 0; } newSlot = 0; return ok;
    }
    bool specDue = false; u64 nSpec = 0;
    void specGhost(u16* I, u16* J, u8* O, int m, int r0) {   // put a derivable candidate into the pool as a ghost
        int r = r0; u64 a = val[I[r]], b = val[J[r]], key = O[r] == 0 ? a + b : O[r] == 1 ? a - b : O[r] == 2 ? a * b : a / b; int ok = 0; for (int q = 0; q < m; q++) ok += chk(O[q], I[q], J[q], key); if (ok < 2 || fre.size() < 12) return;
        specDue = false; nSpec++; int w = fre.back(); fre.pop_back(); val[w] = key; vd[w] = (double)key; flg[w] = 0; da[w] = I[r0]; db[w] = J[r0]; pos[w] = INF; use[w] = 0; gl[ng++] = w; tt[w] = max(tt[I[r0]], tt[J[r0]]); cs[w] = 1; poolAdd(w); trimGhosts();
    }
    void trimGhosts() { while (ng > C.ghosts || (fre.size() < 12 && ng > 0)) { int q0 = 0; while (q0 < ng && (flg[gl[q0]] & 64)) q0++; if (q0 == ng) return; int g = gl[q0]; memmove(gl + q0, gl + q0 + 1, sizeof(u16) * (ng - q0 - 1)); ng--; for (int k = 0; k < ng; k++) { int h = gl[k]; if (da[h] == g || db[h] == g) { da[h] = db[h] = 0; tt[h] = INF; cs[h] = 9; } } poolDel(g); nEv++; } }
    bool evalDirect(int x, u16* I, u16* J, u8* O, int m) {
        if ((flg[x] & FS) || m < 2) return false; int r = rng.below(m); int i = I[r], j = J[r]; if ((i == da[x] && j == db[x]) || (i == db[x] && j == da[x])) return false;
        if (max(tt[i], tt[j]) >= pos[x]) return false; int c = cs[i] + cs[j]; if (c > 1) return false; if (c > cone[x] && rng.unif() >= pup[1]) return false; if (!chk(O[r], i, j, val[x])) return false;
        na = nw = 0; if (cs[i]) A[na++] = {i, da[i], db[i], pos[x]}; if (cs[j] && j != i) A[na++] = {j, da[j], db[j], pos[x]}; W[nw++] = {x, i, j}; int dE = simulate(); if (dE > 0 && c <= cone[x]) { undo(); return false; } newSlot = 0; nDir++; return finish(dE);
    }
    // ---- hub removal: drop p, re-derive every user through one new helper each (or an existing alternative)
    struct Opt { u16 w, a, b, y; u64 v; };              // w: slot of a ghost (or 0 = brand new value v); derivation a,b ; x = w o y ; v == 0: direct alternative x = a o b
    u64 nHub = 0, nHubOk = 0, nHubGain = 0; u16 hubL[NS]; int nHubL = 0; u8 mk[NS];
    template <class F> void rederive(int x, F&& f) {      // f(Opt) for every one-helper re-derivation of x from unmarked active values before x
        const u64 v = val[x]; const int px = pos[x]; const __m512i V = _mm512_set1_epi64(v), Lm = _mm512_set1_epi64(L), K = _mm512_set1_epi64(HK), BB = _mm512_set1_epi64(B), FM = _mm512_set1_epi64(0xFFF00000ull), ONE = _mm512_set1_epi64(1); const __m512d VD = _mm512_set1_pd(vd[x]), BIG = _mm512_set1_pd(4.0e18); u64* o = buf; const __mmask8 vne1 = v != 1 ? 0xff : 0; const bool big = L >= (1ull << 51);
        auto emit = [&](__m512i key, __mmask8 m, u64 op, __m512i I) { __m512i H = _mm512_slli_epi64(_mm512_abs_epi64(_mm512_mullo_epi64(key, K)), 1); __m512i ix = _mm512_and_si512(_mm512_mul_epu32(_mm512_srli_epi64(H, 32), BB), _mm512_set1_epi64(0xFFFFFFFF00000000ull)); __m512i e = _mm512_or_si512(_mm512_or_si512(_mm512_and_si512(H, FM), _mm512_set1_epi64(op << 18)), _mm512_or_si512(I, ix)); _mm512_storeu_si512(o, _mm512_maskz_compress_epi64(m, e)); o += __builtin_popcount(m); };
        for (int k = 0; k < np; k += 8) {
            __mmask8 mk8 = k + 8 <= np ? 0xff : (__mmask8)((1u << (np - k)) - 1); __m512i U = _mm512_load_si512(pv + k), I = _mm512_load_si512(pid + k); __m512d UD = _mm512_load_pd(pvd + k); mk8 = _mm512_mask_cmpneq_epu64_mask(mk8, U, V);
            __m512i mx = _mm512_max_epu64(U, V), mn = _mm512_min_epu64(U, V); __m512d mxd = _mm512_max_pd(UD, VD), mnd = _mm512_min_pd(UD, VD);
            __m512i S = _mm512_add_epi64(U, V); emit(S, _mm512_mask_cmple_epu64_mask(mk8, S, Lm), 0, I); __m512i D = _mm512_sub_epi64(mx, mn); emit(D, _mm512_mask_cmpneq_epu64_mask(mk8, D, mn), 1, I);
            __mmask8 ne1 = mk8 & vne1 & _mm512_cmpneq_epu64_mask(U, ONE); __mmask8 mp = ne1 & _mm512_cmp_pd_mask(_mm512_mul_pd(UD, VD), BIG, _CMP_LT_OQ); if (mp) { __m512i Q = _mm512_mullo_epi64(U, V); mp = _mm512_mask_cmple_epu64_mask(mp, Q, Lm); if (mp) emit(Q, mp, 2, I); }
            __m512i Q = _mm512_cvtpd_epi64(_mm512_div_pd(mxd, mnd)); if (big) { __m512i rem = _mm512_sub_epi64(mx, _mm512_mullo_epi64(Q, mn)); Q = _mm512_add_epi64(Q, _mm512_cvtpd_epi64(_mm512_div_pd(_mm512_cvtepi64_pd(rem), mnd))); }
            __mmask8 mq = _mm512_mask_cmpeq_epu64_mask(ne1, _mm512_mullo_epi64(Q, mn), mx); mq = _mm512_mask_cmpneq_epu64_mask(mq, Q, mn); if (mq) emit(Q, mq, 3, I);
        }
        int m = o - buf; for (int k = 0; k < 24; k++) buf[m + k] = 0;
        for (int k = 0; k < m; k++) {
            _mm_prefetch((const char*)(tb + 16 * (size_t)(buf[k + 20] >> 32)), _MM_HINT_T0); u32 bi = (u32)(buf[k] >> 32), e = (u32)buf[k]; int y = e & 511; if (!(flg[y] & FA) || mk[y] || pos[y] >= px) continue; const u32* bk = tb + 16 * (size_t)bi;
            while (true) { __m512i X = _mm512_load_si512(bk); u32 z = _mm512_mask_cmpeq_epi32_mask(_mm512_test_epi32_mask(X, X), _mm512_and_si512(X, _mm512_set1_epi32(0xFFF00000)), _mm512_set1_epi32(e & 0xFFF00000u));
                while (z) { int l = __builtin_ctz(z); z &= z - 1; u32 q = bk[l]; int i = (q >> 9) & 511, j = q & 511, op = (q >> 18) & 3; if (i == x || j == x || (i == j && op == 1)) continue; if (!(flg[i] & FA) || !(flg[j] & FA) || mk[i] || mk[j] || pos[i] >= px || pos[j] >= px) continue;
                    int o1 = (e >> 18) & 3; u64 a = val[x], b = val[y], key = o1 == 0 ? a + b : o1 == 1 ? (a > b ? a - b : b - a) : o1 == 2 ? a * b : (a > b ? a / b : b / a); if (!chk(op, i, j, key)) continue; f(Opt{0, (u16)i, (u16)j, (u16)y, key}); }
                if (_mm512_testn_epi32_mask(X, X) || !nxt[bi]) break; bi = nxt[bi]; bk = tb + 16 * (size_t)bi; }
        }
    }
    int slotOf(u64 v) { u32 e[256]; int m = collect(bucketOf(v), e, 256); u32 fp = (u32)hsh(v) & 0xFFF00000u; for (int l = 0; l < m; l++) if (!((e[l] ^ fp) & 0xFFF00000u)) { int i = (e[l] >> 9) & 511, j = e[l] & 511; if (i == j && ((e[l] >> 18) & 3) == 1 && val[i] == v) return i; } return 0; }
    void listHubs() { nHubL = 0; for (int q = 1; q <= n; q++) { int p = ord[q]; if (!(flg[p] & FT) && use[p] >= 2 && use[p] <= cone[p] + 1 + hubUp && use[p] <= 6) hubL[nHubL++] = p; } }
    int hubUp = 0;
    bool hubMove() {
        if (!nHubL) return false; int p = hubL[rng.below(nHubL)]; if (!(flg[p] & FA) || (flg[p] & (FS | FT)) || use[p] < 2 || use[p] > cone[p] + 1 + hubUp || use[p] > 6) return false; nHub++;
        // mark p and its dominated cone
        int ml[NS], nm = 0; mk[p] = 1; ml[nm++] = p; for (int q = pos[p] - 1; q >= 1 && nm <= cone[p]; q--) { int z = ord[q]; if (dom[z] && mk[dom[z]] && !(flg[z] & FT)) { mk[z] = 1; ml[nm++] = z; } }
        int us[8], nu = 0; for (int q = pos[p] + 1; q <= n && nu < use[p]; q++) { int x = ord[q]; if (da[x] == p || db[x] == p) { if (nu == 8) break; us[nu++] = x; } }
        Opt best1[8]; bool ok = nu == use[p]; int budget = cone[p] + 1 + hubUp, cost = 0;
        for (int k = 0; k < nu && ok; k++) { int x = us[k];
            // free alternative?
            { u32 e[128]; int m = collect(bucketOf(val[x]), e, 128); u32 fp = (u32)hsh(val[x]) & 0xFFF00000u; int c = 0; for (int l = 0; l < m; l++) if (!((e[l] ^ fp) & 0xFFF00000u)) { int i = (e[l] >> 9) & 511, j = e[l] & 511, op = (e[l] >> 18) & 3; if (i == j && op == 1) continue; if (!(flg[i] & FA) || !(flg[j] & FA) || mk[i] || mk[j] || pos[i] >= pos[x] || pos[j] >= pos[x] || !chk(op, i, j, val[x])) continue; if (rng.below(++c) == 0) best1[k] = Opt{0, (u16)i, (u16)j, 0, 0}; } if (c) continue; }
            if (cost == budget) { ok = false; break; } int c = 0; bool sh = false; Opt r{}; rederive(x, [&](const Opt& o) { bool s2 = false; for (int h = 0; h < k; h++) if (best1[h].v == o.v && best1[h].v) s2 = true; if (s2 && !sh) { sh = true; c = 0; } else if (sh && !s2) return; if (rng.below(++c) == 0) r = o; });
            if (!c) { ok = false; break; } best1[k] = r; cost += !sh; }
        for (int k = 0; k < nm; k++) mk[ml[k]] = 0; if (!ok || fre.size() < 12) return false;
        na = nw = 0; int nsl = 0, sl[8]; for (int k = 0; k < nu; k++) { Opt& o = best1[k]; int x = us[k]; if (!o.v) { W[nw++] = {x, o.a, o.b}; continue; } int w = 0; for (int h = 0; h < na; h++) if (val[A[h].g] == o.v) { w = A[h].g; } if (!w) { w = slotOf(o.v); if (w && (flg[w] & FA)) w = 0; else { if (!w) { w = fre.back(); fre.pop_back(); sl[nsl++] = w; val[w] = o.v; vd[w] = (double)o.v; flg[w] = 0; da[w] = db[w] = 0; pos[w] = INF; } A[na++] = {w, o.a, o.b, pos[x]}; } } if (!w) { ok = false; break; } W[nw++] = {x, w, o.y}; }
        if (ok) { int dE = simulate(); if (nlFull() || dE > 0 && rng.unif() >= pup[min(dE, 7)]) { undo(); ok = false; } else { ok = finish(dE); if (ok) { nHubOk++; if (dE < 0) nHubGain++; } } }
        if (!ok) for (int k = nsl - 1; k >= 0; k--) { flg[sl[k]] = 0; fre.push_back(sl[k]); } return ok;
    }
#include "chain.h"
#include "exact.h"
    bool visit(u32 b) {
        nVis++; const u32* e = tb + 16 * (size_t)b; __m512i x = _mm512_load_si512(e); __mmask16 nz = _mm512_test_epi32_mask(x, x); if (nz == 0xffff && nxt[b]) return visitBig(b);
        __m512i c = _mm512_conflict_epi32(_mm512_and_si512(x, _mm512_set1_epi32(0xFFF00000)));
        u32 g = _mm512_mask_test_epi32_mask(nz, c, c); if (!g) return false; alignas(64) u32 cf[16], ls[16]; _mm512_store_si512(cf, c);
        while (g) { int l = 31 - __builtin_clz(g); u32 grp = cf[l] | 1u << l; g &= ~grp; _mm512_store_si512(ls, _mm512_maskz_compress_epi32(grp, x)); if (evalGroup(ls, __builtin_popcount(grp))) return true; } return false;
    }
    __attribute__((noinline)) bool visitBig(u32 b) {
        u32 a[512], g[512]; int m = collect(b, a, 512); sort(a, a + m); nBig++;
        for (int i = 0; i < m;) { int j = i + 1; while (j < m && !((a[i] ^ a[j]) & 0xFFF00000u)) j++; if (j - i >= 2 && evalGroup(a + i, j - i)) return true; i = j; } (void)g; return false;
    }
    u64 nBig = 0;
    // refresh the stored derivation of a ghost from the table
    void ghostTouch() {
        if (!ng) return; int g = gl[rng.below(ng)]; u32 e[128]; int me = collect(bucketOf(val[g]), e, 128); int bt = INF; u32 fp = (u32)hsh(val[g]) & 0xFFF00000u;
        for (int l = 0; l < me; l++) { u32 x = e[l]; if ((x ^ fp) & 0xFFF00000u) continue; int i = (x >> 9) & 511, j = x & 511, o = (x >> 18) & 3; if (i == j && o == 1) continue; if (!(flg[i] & FA) || !(flg[j] & FA)) continue; int t = max(pos[i], pos[j]); if (t < bt && chk(o, i, j, val[g])) { bt = t; da[g] = i; db[g] = j; } }
        if (bt < INF) { tt[g] = bt; cs[g] = 1; }
    }
    void relocate() {                                   // move one instruction inside its feasible window
        int p = 1 + rng.below(n), x = ord[p]; int lo = max(pos[da[x]], pos[db[x]]), hi = p + 1; while (hi <= n && da[ord[hi]] != x && db[ord[hi]] != x) hi++;
        int w = hi - lo - 1; if (w < 2) return; int q = lo + 1 + rng.below(w); if (q == p) return; nRel++;
        if (C.wall) { memcpy(ord2, ord, sizeof(u16) * (n + 1)); if (q < p) memmove(ord2 + q + 1, ord2 + q, sizeof(u16) * (p - q)); else memmove(ord2 + p, ord2 + p + 1, sizeof(u16) * (q - p)); ord2[q] = x; int no = pressure(ord2, n); if (no > over) { double d = C.lam * (no - over); if (rng.unif() >= exp(-d / T)) return; } over = no; }
        if (q < p) { memmove(ord + q + 1, ord + q, sizeof(u16) * (p - q)); ord[q] = x; for (int k = q; k <= p; k++) pos[ord[k]] = tt[ord[k]] = k; } else { memmove(ord + p, ord + p + 1, sizeof(u16) * (q - p)); ord[q] = x; for (int k = p; k <= q; k++) pos[ord[k]] = tt[ord[k]] = k; }
        for (int k = 0; k < ng; k++) { int g = gl[k]; if (cs[g] == 1) tt[g] = max(pos[da[g]], pos[db[g]]); }
        if (n < bestN && over == 0 && (!C.wall || maxLive <= R)) save();
    }
    void setT(double t) { T = t; for (int k = 0; k < 8; k++) pup[k] = (float)exp(-k / t); }

    // ---------- load ----------
    bool init(const Puzzle& p, const vector<Step>& prog, const Cfg& c, u64 seed) {
        P = p; L = p.L; R = p.R; C = c; rng = Rng(seed); memset(flg, 0, sizeof flg); memset(mk, 0, sizeof mk); memset(use, 0, sizeof use); np = ng = n = 0; starts.clear(); fre.clear(); for (int s = NS - 2; s >= 1; s--) fre.push_back(s);
        pos[0] = INF; tt[0] = INF; cs[0] = 9; da[0] = db[0] = 0; unordered_map<u64, int> mp; set<u64> tg(p.T.begin(), p.T.end());
        auto mk = [&](u64 v) { int s = fre.back(); fre.pop_back(); val[s] = v; vd[s] = (double)v; mp[v] = s; flg[s] = FA; return s; };
        for (u64 v : p.S) if (!mp.count(v)) { int s = mk(v); flg[s] |= FS; pos[s] = 0; tt[s] = 0; cs[s] = 0; cone[s] = 0; da[s] = db[s] = 0; starts.push_back(s); }
        for (auto& st : prog) { if (mp.count(st.v)) continue; if (!mp.count(st.a) || !mp.count(st.b)) return false; if (fre.size() < 8) return false; int a = mp[st.a], b = mp[st.b]; int s = mk(st.v); da[s] = a; db[s] = b; if (tg.count(st.v)) flg[s] |= FT; ord[++n] = s; pos[s] = n; }
        for (u64 v : p.T) if (!mp.count(v)) return false;
        for (int q = 1; q <= n; q++) { int x = ord[q]; use[da[x]]++; if (da[x] != db[x]) use[db[x]]++; }
        for (int q = n; q >= 1; q--) { int x = ord[q]; if (!use[x] && !(flg[x] & FT)) { use[da[x]]--; if (da[x] != db[x]) use[db[x]]--; for (int k = q; k < n; k++) ord[k] = ord[k + 1]; n--; flg[x] = 0; fre.push_back(x); } }
        for (int q = 1; q <= n; q++) pos[ord[q]] = q; for (int s : starts) densePush(s); for (int q = 1; q <= n; q++) densePush(ord[q]);
        C.ghosts = min(C.ghosts, NS - 24 - n - (int)starts.size()); rebuildTable(np + C.ghosts); refresh(); over = C.wall ? pressure(ord, n) : 0; if (over == 0) save(); return true;
    }
    void run(double secs, double tEnd = 1e300) {
        u64 tq = ts(); struct G { u64& a; u64 b; ~G() { a += ts() - b; } } gq{tc[7], tq}; double t0 = cpuNow(), spc = 0, hbc = 0; const u64 tq0 = ts(); u32 q[16]; for (auto& x : q) x = rng.below(B); u64 it = 0; setT(C.T0); double cred = 0;
        while (true) {
            if (C.chShare > 0 && nChL && (double)tcCh < C.chShare * (double)(ts() - tq0)) { if (chainMove(chL[rng.below(nChL)])) { ghostTouch(); relocate(); } } if (C.spec > 0) { spc += 0.256 * C.spec; } if (C.hub > 0) { hbc += 0.256 * C.hub; while (hbc >= 1) { hbc -= 1; if (hubMove()) { ghostTouch(); relocate(); } } }
            for (int k = 0; k < 256; k++, it++) { if (spc >= 1 && !specDue) { spc -= 1; specDue = true; } u32& r = q[it & 15]; u32 b = r; r = rng.below(B); _mm_prefetch((const char*)(tb + 16 * (size_t)r), _MM_HINT_T0); u64 ns0 = nSpec; if (visit(b) && nSpec == ns0) { if (C.xev > 0 && nAcc % C.xev == 0) { exactPrune();
#ifdef PADBG
 string e = check(); if (!e.empty()) { printf("XP CHECK %s\n", e.c_str()); fflush(stdout); abort(); }
#endif
 } ghostTouch(); ghostTouch(); cred += C.reloc; u64 t = ts(); while (cred >= 1) { cred -= 1; relocate(); } tc[3] += ts() - t; } }
            if ((it & 0x1fff) == 0) { double f = (cpuNow() - t0) / secs; if (f >= 1 || wallNow() > tEnd) break; setT(C.T0 * pow(C.T1 / C.T0, f)); }
        }
    }
    // ---------- excursions (iterated local search with ghosts as undo buffer) ----------
    struct Snap { int n = 0, over = 0; u16 ord[NS], da[NS], db[NS]; u8 use[NS]; } bs; u64 nEx = 0, nExRet = 0, nExNew = 0, nExUp = 0, nExGain = 0; vector<pair<double, int>> trace;
    void snap() { for (int q = 1; q <= bs.n; q++) flg[bs.ord[q]] &= ~64; bs.n = n; bs.over = over; for (int q = 1; q <= n; q++) { int c = ord[q]; bs.ord[q] = c; bs.da[q] = da[c]; bs.db[q] = db[c]; bs.use[q] = use[c]; flg[c] |= 64; } }
    void revert() {
        u16 old[NS]; int on = n; memcpy(old, ord, sizeof(u16) * (n + 1)); for (int q = 1; q <= n; q++) { flg[ord[q]] &= ~FA; pos[ord[q]] = INF; }
        n = bs.n; over = bs.over; for (int q = 1; q <= n; q++) { int c = bs.ord[q]; ord[q] = c; da[c] = bs.da[q]; db[c] = bs.db[q]; use[c] = bs.use[q]; flg[c] |= FA; pos[c] = q; }
        int m = 0; for (int k = 0; k < ng; k++) if (!(flg[gl[k]] & FA)) gl[m++] = gl[k]; for (int q = 1; q <= on; q++) if (!(flg[old[q]] & FA)) gl[m++] = old[q]; ng = m; trimGhosts(); refresh();
    }
    bool sameAsBase() { if (n != bs.n) return false; for (int q = 1; q <= n; q++) if (!(flg[ord[q]] & 64)) return false; return true; }
    inline bool step(u32* q, u64& it) { u32& r = q[it++ & 15]; u32 b = r; r = rng.below(B); _mm_prefetch((const char*)(tb + 16 * (size_t)r), _MM_HINT_T0); if (visit(b)) { ghostTouch(); if (C.reloc >= 1 || rng.unif() < C.reloc) relocate(); return true; } return false; }
    void runILS(double secs, double pre, double Tl, double upA, double upB, int M, int nb) {
        double w0 = cpuNow(); if (pre > 0) run(secs * pre); u32 q[16]; for (auto& x : q) x = rng.below(B); u64 it = 0; setT(Tl); snap(); double t1 = cpuNow(), left = secs - (t1 - w0); if (left <= 0) return; double pu = upA; const float pk = pup[1];
        for (u64 e = 0;; e++) {
            if ((e & 63) == 0) { double f = (cpuNow() - t1) / left; if (f >= 1) break; pu = upA * pow(upB / upA, f); }
            for (int k = 0, a = 0; a < nb && k < 40 * nb; k++) a += step(q, it); if (n <= bs.n && over <= bs.over) snap();   // neutral moves at base level
            int n0 = n; pup[1] = 1; for (int k = 0; k < 4000 && n <= n0; k++) step(q, it); pup[1] = pk; nEx++;               // kick: first +1 move
            int k = 0; for (; k < M && n > bs.n; k++) step(q, it);
            if (n <= bs.n && over <= bs.over) { nExRet++; if (n < bs.n) nExGain++; if (!sameAsBase()) nExNew++; snap(); } else if (rng.unif() < pu) { nExUp++; snap(); } else revert();
        }
    }
    string check() {                                    // full consistency check
        vector<int> u(NS, 0); for (int p = 1; p <= n; p++) { int c = ord[p]; if (pos[c] != p) { char q[200]; snprintf(q, 200, "pos c %d p %d pos %d n %d flg %d", c, p, pos[c], n, flg[c]); return q; } int a = da[c], b = db[c]; if (pos[a] >= p || pos[b] >= p) { char q[200]; snprintf(q, 200, "order c %d a %d b %d pos %d %d %d flg %d %d %d use %d %d", c, a, b, p, pos[a], pos[b], flg[c], flg[a], flg[b], use[a], use[b]); return q; } u[a]++; if (a != b) u[b]++; u64 x = val[a], y = val[b], v = val[c]; if (!(x + y == v || (x > y && x - y == v) || (y > x && y - x == v) || (u128)x * y == v || (y && x % y == 0 && x / y == v) || (x && y % x == 0 && y / x == v))) return "deriv"; if (v < 1 || v > L) return "range"; }
        for (int p = 1; p <= n; p++) { int c = ord[p]; if (use[c] != u[c]) return "use"; if (!u[c] && !(flg[c] & FT)) return "dead"; } return "";
    }
};

// ---------- program emit / replay ----------
static bool emit(const Puzzle& p, const vector<Step>& st, vector<Ins>& out) {
    unordered_map<u64, int> last, reg; int m = st.size(); for (int k = 0; k < m; k++) { last[st[k].a] = k; last[st[k].b] = k; } vector<int> fr; for (int r = p.R - 1; r >= (int)p.S.size(); r--) fr.push_back(r);
    for (int r = 0; r < (int)p.S.size(); r++) { u64 v = p.S[r]; if (reg.count(v) || !last.count(v)) fr.push_back(r); else reg[v] = r; } out.clear();
    for (int k = 0; k < m; k++) { u64 a = st[k].a, b = st[k].b, v = st[k].v; if (!reg.count(a) || !reg.count(b)) return false; int ra = reg[a], rb = reg[b]; Ins I; if (a + b == v) I = {'+', ra, rb, 0}; else if (a > b && a - b == v) I = {'-', ra, rb, 0}; else if (b > a && b - a == v) I = {'-', rb, ra, 0}; else if ((u128)a * b == v) I = {'*', ra, rb, 0}; else if (a % b == 0 && a / b == v) I = {'/', ra, rb, 0}; else if (b % a == 0 && b / a == v) I = {'/', rb, ra, 0}; else return false;
        if (last[a] == k) { reg.erase(a); fr.push_back(ra); } if (a != b && last[b] == k) { reg.erase(b); fr.push_back(rb); } if (fr.empty()) return false; I.d = fr.back(); if (last.count(v) && last[v] > k) { fr.pop_back(); reg[v] = I.d; } out.push_back(I); }
    return true;
}
static bool replay(const Puzzle& p, const vector<Ins>& pr, vector<Step>* st = nullptr) {
    vector<u64> R(p.R, 0); set<u64> need(p.T.begin(), p.T.end()); for (size_t i = 0; i < p.S.size(); i++) R[i] = p.S[i], need.erase(p.S[i]);
    for (auto& I : pr) { u64 x = R[I.a], y = R[I.b], v; if (!x || !y) return false; if (I.op == '+') v = x + y; else if (I.op == '-') { if (x <= y) return false; v = x - y; } else if (I.op == '*') { if ((u128)x * y > p.L) return false; v = x * y; } else { if (x % y) return false; v = x / y; } if (v < 1 || v > p.L) return false; R[I.d] = v; need.erase(v); if (st) st->push_back({v, x, y}); } return need.empty();
}
struct Job { string id; double secs; u64 seed; vector<Ins> prog; };
static vector<Job> loadJobs(const char* fn) { vector<Job> J; ifstream f(fn); string t; while (f >> t && t == "J") { Job j; int n; f >> j.id >> j.secs >> j.seed >> n; j.prog.resize(n); for (auto& x : j.prog) { string op; f >> op >> x.a >> x.b >> x.d; x.op = op[0]; } J.push_back(j); } return J; }
