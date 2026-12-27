// included inside struct FGC: near-miss re-derivation of a large value x with 2..6 new values (own implementation; the idea of taking the products
// nearest to x and looking for the small remainder is the one of the public deepNear move, credited in the dossier).
//   x = P +- R,  P in S1, w o k, A * B or (w +- k2) * k with w, A, B in S1(V);  x = y * d +- k with y = P +- R.   R in V, S1 or S2.
// Works on global tables (filter over all pairs of V, sorted list of S1 refreshed every few calls); the ban on x, its private cone and its
// descendants is checked per operand. Plans go through the register schedule before anything is changed.
static constexpr int MXN = 7; struct DP { int n = 0; u64 v[MXN]; u16 a[MXN], b[MXN]; u16 xa = 0, xb = 0; int kind = 0; };
vector<u64> fl; alignas(64) u64 ph[NS + 8]; alignas(64) double pvi[NS + 8]; vector<u64> sl, slT; vector<u16> slk; vector<u32> slb, slp; int slAge = 1 << 30; double mulP = 1;
u64 nDp = 0, nDv = 0, nDskip = 0, dHit[8] = {}, dAcc[8] = {}, dGain = 0, dUp = 0, nDnone = 0, nDrej = 0, nDfld = 0, tcDp = 0, tD[8] = {}, nS2 = 0;
inline void flSet(u32 bi, u32 e) { fl[(size_t)bi * 4 + (e >> 30)] |= 1ull << ((e >> 24) & 63) | 1ull << ((e >> 20) & 63); }
inline void flWord(const u32* q, u64* w) {              // the 4 filter words of one 16-entry block
    const __m512i x = _mm512_load_si512(q); const __mmask16 nz = _mm512_test_epi32_mask(x, x); const __m512i ONE = _mm512_set1_epi64(1), S63 = _mm512_set1_epi64(63); for (int h = 0; h < 2; h++) { const __mmask8 m = h ? nz >> 8 : nz & 0xff; if (!m) continue; const __m512i e = _mm512_cvtepu32_epi64(h ? _mm512_extracti64x4_epi64(x, 1) : _mm512_castsi512_si256(x)); const __m512i b = _mm512_or_si512(_mm512_sllv_epi64(ONE, _mm512_and_si512(_mm512_srli_epi64(e, 24), S63)), _mm512_sllv_epi64(ONE, _mm512_and_si512(_mm512_srli_epi64(e, 20), S63))); const __m512i ix = _mm512_srli_epi64(e, 30); for (int k = 0; k < 4; k++) { const __mmask8 g = _mm512_mask_cmpeq_epi64_mask(m, ix, _mm512_set1_epi64(k)); if (g) w[k] |= _mm512_mask_reduce_or_epi64(g, b); } } }
void flRebuild() { fill(fl.begin(), fl.end(), 0); for (u32 b = 0; b < B; b++) { u32 c = b; do { flWord(tb + 16 * (size_t)c, fl.data() + 4 * (size_t)b); c = nxt[c]; } while (c); } for (int st : starts) { const u64 h = hsh(val[st]); flSet((u32)(((h >> 32) * (u64)B) >> 32), (u32)h); } }
void flRebuildOld() { fill(fl.begin(), fl.end(), 0); for (u32 b = 0; b < B; b++) { u32 c = b; do { const u32* q = tb + 16 * (size_t)c; for (int l = 0; l < 16; l++) if (q[l]) flSet(b, q[l]); c = nxt[c]; } while (c); } for (int st : starts) { const u64 h = hsh(val[st]); flSet((u32)(((h >> 32) * (u64)B) >> 32), (u32)h); } }
inline bool fl1(u64 z) const { const u64 h = hsh(z); const u32 e = (u32)h; const u64 w = fl[(((h >> 32) * (u64)B) >> 32) * 4 + (e >> 30)]; return (w >> ((e >> 24) & 63)) & (w >> ((e >> 20) & 63)) & 1; }
inline __mmask8 fl8(__m512i H) const { H = _mm512_slli_epi64(_mm512_abs_epi64(H), 1); __m512i ix = _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srli_epi64(H, 32), _mm512_set1_epi64(B)), 32); ix = _mm512_or_si512(_mm512_slli_epi64(ix, 2), _mm512_and_si512(_mm512_srli_epi64(H, 30), _mm512_set1_epi64(3))); const __m512i w = _mm512_i64gather_epi64(ix, fl.data(), 8);
    return _mm512_test_epi64_mask(_mm512_and_si512(_mm512_rorv_epi64(w, _mm512_srli_epi64(H, 24)), _mm512_rorv_epi64(w, _mm512_srli_epi64(H, 20))), _mm512_set1_epi64(1)); }
u64 sV[8] = {}, sT[8] = {}, sH[4][8][8] = {}, sA[4][8][8] = {}; int dX = 0;                                             // the root; bans: mk (x and its cone) and descendants of x
inline bool okS(int s) const { return !mk[s] && ((flg[s] & FS) || !has(D[s], dX)); }
bool pairOf(u64 z, u16& a, u16& b) { const u64 h = hsh(z); u32 e[96]; const int m = group((u32)(((h >> 32) * (u64)B) >> 32), (u32)h & 0xFFF00000u, e, 96); u32 c = 0; for (int k = 0; k < m; k++) { const int i = (e[k] >> 9) & 511, j = e[k] & 511; if (!chk((e[k] >> 18) & 3, i, j, z) || !okS(i) || !okS(j) || (i == j && ((e[k] >> 18) & 3) == 1)) continue; if (rng.below(++c) == 0) { a = i; b = j; } } return c > 0; }
static inline int skey(u64 x) { const double d = (double)x; u64 b; memcpy(&b, &d, 8); return (int)((b >> 44) - (1023ull << 8)); }
void genList() {
    slAge = 0; slT.resize((size_t)np * np * 2 + 8 * np + 64); u64* o = slT.data(); const __m512i Lm = _mm512_set1_epi64(L), ONE = _mm512_set1_epi64(1); const __m512d BIG = _mm512_set1_pd(4.0e18);
    auto put = [&](__m512i v, __mmask8 m) { _mm512_storeu_si512(o, _mm512_maskz_compress_epi64(m, v)); o += __builtin_popcount(m); };
    for (int i = 0; i < np; i++) { const u64 a = pv[i]; const __m512i A = _mm512_set1_epi64(a); const __m512d AD = _mm512_set1_pd(pvd[i]); *o++ = a; for (int j = i & ~7; j < np; j += 8) { __mmask8 t = j + 8 <= np ? 0xff : (__mmask8)((1u << (np - j)) - 1); if (j < i) t &= (__mmask8)(0xff << (i - j)); const __m512i U = _mm512_load_si512(pv + j); const __m512d UD = _mm512_load_pd(pvd + j); const __m512i S = _mm512_add_epi64(U, A); put(S, _mm512_mask_cmple_epu64_mask(t, S, Lm));
            const __m512i mx = _mm512_max_epu64(U, A), mn = _mm512_min_epu64(U, A); put(_mm512_sub_epi64(mx, mn), _mm512_mask_cmpneq_epu64_mask(t, U, A)); if (a < 2) continue; const __mmask8 g1 = _mm512_mask_cmpgt_epu64_mask(t, U, ONE);
            __mmask8 mp = g1 & _mm512_cmp_pd_mask(_mm512_mul_pd(UD, AD), BIG, _CMP_LT_OQ); if (mp) { const __m512i Q = _mm512_mullo_epi64(U, A); mp = _mm512_mask_cmple_epu64_mask(mp, Q, Lm); put(Q, mp); }
            const __m512d mxd = _mm512_max_pd(UD, AD), mnd = _mm512_min_pd(UD, AD); __m512i Q = _mm512_cvtpd_epi64(_mm512_div_pd(mxd, mnd)); const __m512i rem = _mm512_sub_epi64(mx, _mm512_mullo_epi64(Q, mn)); Q = _mm512_add_epi64(Q, _mm512_cvtpd_epi64(_mm512_div_pd(_mm512_cvtepi64_pd(rem), mnd))); const __mmask8 mq = _mm512_mask_cmpeq_epu64_mask(g1, _mm512_mullo_epi64(Q, mn), mx); if (mq) put(Q, _mm512_mask_cmpgt_epu64_mask(mq, Q, ONE)); } }
    const size_t m = o - slT.data(); slb.assign((62 << 8) + 2, 0); slk.resize(m); sl.resize(m + 1); for (size_t i = 0; i < m; i++) { const int k = skey(slT[i]); slk[i] = k; slb[k + 1]++; } for (size_t i = 1; i < slb.size(); i++) slb[i] += slb[i - 1]; slp.assign(slb.begin(), slb.end()); for (size_t i = 0; i < m; i++) sl[slp[slk[i]]++] = slT[i];
    for (size_t b = 0; b + 1 < slb.size(); b++) { const size_t lo = slb[b], hi = slb[b + 1]; if (hi - lo < 2) continue; if (hi - lo > 24) { sort(sl.begin() + lo, sl.begin() + hi); continue; } for (size_t i = lo + 1; i < hi; i++) { const u64 x = sl[i]; size_t j = i; while (j > lo && sl[j - 1] > x) { sl[j] = sl[j - 1]; j--; } sl[j] = x; } }
    sl.resize(m);
}
inline size_t slLb(u64 y) const { const int k = skey(y); size_t i = slb[k], e = slb[k + 1]; while (i < e && sl[i] < y) i++; return i; }
// ---- plan building
inline int code(DP& p, u64 z) { for (int k = 0; k < p.n; k++) if (p.v[k] == z) return N1 + k; const int s = look(z); return s && okS(s) ? s : -1; }
inline int push(DP& p, u64 z, int a, int b) { if (p.n >= MXN || look(z)) return -1; p.v[p.n] = z; p.a[p.n] = a; p.b[p.n] = b; return N1 + p.n++; }
int der1(DP& p, u64 z) { int c = code(p, z); if (c >= 0) return c; if (z < 1 || z > L || !fl1(z)) return -1; u16 a, b; return pairOf(z, a, b) ? push(p, z, a, b) : -1; }
int derNew(DP& p, u64 z) {                              // z = q o k with q a new value of the plan and k known
    for (int k = 0; k < p.n; k++) { const u64 q = p.v[k]; u64 c[5]; int m = 0; if (z > q) c[m++] = z - q; else if (q > z) c[m++] = q - z; if (z <= L - q) c[m++] = z + q; if (q > 1 && z % q == 0) c[m++] = z / q; if (z > 1 && q % z == 0) c[m++] = q / z; for (int h = 0; h < m; h++) { const int y = code(p, c[h]); if (y >= 0) return push(p, z, N1 + k, y); } } return -1; }
int s2der(DP& p, u64 v) {                               // v = w o k, w in S1: two new values
    nS2++; const __m512i HV = _mm512_set1_epi64(v * HK), V = _mm512_set1_epi64(v); const __m512d Vd = _mm512_set1_pd((double)v); const u64 Lv = L / v; const int blk = (np + 7) / 8, o = rng.below(blk); int res = -1;
    auto tst = [&](u64 w, int k) { if (res >= 0 || !w || w > L || w == v) return; const int s = pid[k]; if (!okS(s)) return; u16 a, b; if (!pairOf(w, a, b)) return; const int c = push(p, w, a, b); if (c < 0) return; res = push(p, v, c, s); if (res < 0) p.n--; };
    for (int q = 0; q < blk && res < 0; q++) { const int i = (q + o < blk ? q + o : q + o - blk) * 8; const __mmask8 t = i + 8 <= np ? 0xff : (__mmask8)((1u << (np - i)) - 1); const __m512i hk8 = _mm512_load_si512(ph + i); __mmask8 a = fl8(_mm512_sub_epi64(HV, hk8)) & t, b = fl8(_mm512_add_epi64(HV, hk8)) & t; if (a) bits(a, [&](int l) { tst(ab((int64_t)v - (int64_t)pv[i + l]), i + l); }); if (b) bits(b, [&](int l) { tst(v + pv[i + l], i + l); });
        const __m512i K8 = _mm512_load_si512(pv + i); __mmask8 c = _mm512_mask_cmple_epu64_mask(t, K8, _mm512_set1_epi64(Lv)); if (c) { c &= fl8(_mm512_mullo_epi64(hk8, V)); if (c) bits(c, [&](int l) { if (pv[i + l] > 1) tst(v * pv[i + l], i + l); }); }
        __mmask8 d = _mm512_mask_cmplt_epu64_mask(t, K8, V); if (d) { d &= maybeInt(_mm512_mul_pd(Vd, _mm512_load_pd(pvi + i))); if (d) bits(d, [&](int l) { const u64 k = pv[i + l]; if (k > 1 && v % k == 0) tst(v / k, i + l); }); } }
    return res;
}
int derR(DP& p, u64 z, int lim) { int c = der1(p, z); if (c >= 0) return c; c = derNew(p, z); if (c >= 0) return c; return p.n + 2 <= lim ? s2der(p, z) : -1; }
struct NCd { u64 R, P, A; u32 k; u8 kind; }; vector<NCd> nc; vector<DP> found; DP bestDP;
// x = P +- R from a candidate; true when a plan with at most lim new values exists
bool finishC(const NCd& z, int lim, DP& p) {
    p.n = 0; const u64 X0 = val[dX]; int cP;
    if (z.kind == 1) { cP = der1(p, z.P); if (cP < 0) return false; }
    else if (z.kind == 2) { if (!okS(z.k)) return false; int w = der1(p, z.A); if (w < 0) return false; if (z.P == X0) { p.xa = w; p.xb = z.k; p.kind = 2; return p.n <= lim; } cP = code(p, z.P); if (cP < 0) cP = push(p, z.P, w, z.k); }
    else if (z.kind == 3) { int a = der1(p, z.A); if (a < 0) return false; int b = der1(p, z.P / z.A); if (b < 0) return false; if (z.P == X0) { p.xa = a; p.xb = b; p.kind = 3; return p.n <= lim; } cP = code(p, z.P); if (cP < 0) cP = push(p, z.P, a, b); }
    else return false;
    if (cP < 0 || p.n > lim) return false; int r = derR(p, z.R, lim); if (r < 0 || p.n > lim) return false; p.xa = cP; p.xb = r; p.kind = z.kind; return true;
}
static inline double estN(int c, double bits) { static const double a[8] = {8, 16, 25.5, 34, 42, 50.5, 59, 67}; return a[min(c, 7)] - bits; }   // log2 of the expected number of plans with c new values
bool deepMove() {
    nDp++; if (n < 4 || nfre < 40) return false; const int x = ord[1 + rng.below(n)]; if (has(M, x)) return false; const u64 X0 = val[x]; u16 F[NS]; int f = 0; u8 cn[NS] = {}; { auto usd = [&](int v) { for (int k = 0; k < 2; k++) { int u = ess[v][k]; if (u && ++cn[u] == nEss[u] && f < 64) F[f++] = u; } }; usd(x); for (int h = 0; h < f; h++) usd(F[h]); }
    if (f < 2) return false; const double z = min(0.5, C.up * s / max<double>(50, cand.size())); int emax = 0; while (emax < 2 && rng.unif() < z) emax++; const int lim = min(f + emax, MXN - 1); const double lb = log2((double)X0); if (estN(lim, lb) < -7 || X0 < 64) { nDskip++; return false; }
    const u64 t0s = ts(); u64 t0 = t0s; nDv++; for (int k = 0; k < f; k++) mk[F[k]] = 1; mk[x] = 1; dX = x; if (slAge++ >= C.sla) genList(); u64 t1 = ts(); tD[0] += t1 - t0; const size_t ns = sl.size(); found.clear(); DP p; int bE = lim + 1, cntB = 0;
    auto offer = [&](DP& q) { dHit[q.kind]++; if (q.n < bE) { bE = q.n; cntB = 0; } if (q.n == bE && rng.below(++cntB) == 0) bestDP = q; };
    auto run = [&](size_t Mx) { if (nc.size() > Mx) { nth_element(nc.begin(), nc.begin() + Mx, nc.end(), [](const NCd& a, const NCd& b) { return a.R < b.R; }); nc.resize(Mx); } for (auto& q : nc) if (finishC(q, min(lim, bE), p)) offer(p); nc.clear(); };
    auto add = [&](u64 P, u64 A, u32 k, u8 kind) { if (!P || P > L) return; nc.push_back({P > X0 ? P - X0 : X0 - P, P, A, k, kind}); };
    nc.clear(); if (ns > 64) {
        { const size_t i = slLb(X0); for (size_t j = i > 12 ? i - 12 : 0; j < min(ns, i + 12); j++) if (sl[j] != X0) add(sl[j], 0, 0, 1); run(24); }
        for (int q = 0; q < np; q++) { const u64 k = pv[q]; const u32 s = pid[q]; if (mk[s]) continue; if (X0 > k) { const size_t j = slLb(X0 - k); for (size_t e = j > 1 ? j - 2 : 0; e < min(ns, j + 2); e++) add(sl[e] + k, sl[e], s, 2); } if (X0 <= L - k) { const size_t j = slLb(X0 + k); for (size_t e = j > 1 ? j - 2 : 0; e < min(ns, j + 2); e++) if (sl[e] > k) add(sl[e] - k, sl[e], s, 2); } if (k > 1 && X0 / k >= 2) { const size_t j = slLb(X0 / k); const u64 Lk = L / k; for (size_t e = j > 2 ? j - 3 : 0; e < min(ns, j + 3); e++) if (sl[e] <= Lk) add(sl[e] * k, sl[e], s, 2); } }
        run(C.dM); t0 = ts(); tD[1] += t0 - t1;
        if (lim >= 3 && bE > f - 1 && estN(lim, lb) < 12) { const size_t lo = slLb(2), e = min(slLb((u64)sqrtl((long double)X0) + 2), ns); if (lo + 8 < e) { const double thr = mulP * (1 << rng.below(4)) * C.dM * (double)X0 / (max<double>(1, (double)(e - lo)) * 2 * ns / 30.0); const u64 Th = thr >= 4e18 ? (u64)4e18 : (u64)thr; size_t j = min(slLb(X0 / sl[lo] + 1), ns - 1); u32 cnt0 = 0;
                for (size_t i = lo; i < e; i++) { const u64 Bv = sl[i], q = X0 / Bv; while (j > 0 && sl[j] > q) j--; u64 A = sl[j]; if (A <= q && A > 1) { const u64 P = A * Bv, R = X0 - P; if (R < Th) { nc.push_back({R, P, Bv, 0, 3}); cnt0++; } } if (j + 1 < ns) { A = sl[j + 1]; if (A <= L / Bv) { const u64 P = A * Bv, R = P - X0; if (R < Th) { nc.push_back({R, P, Bv, 0, 3}); cnt0++; } } } }
                if (cnt0 < (u32)C.dM) mulP = min(1e6, mulP * 1.1); else if (cnt0 > (u32)C.dM * 8) mulP *= 0.9; run(C.dM); } }
        t1 = ts(); tD[2] += t1 - t0; }
    sV[min(f, 7)]++; if (bE <= lim) sH[bestDP.kind][min(f, 7)][min(bestDP.n, 7)]++; bool ok = false; if (bE <= lim && hs > 0) { double dh = 0; for (int k = 0; k < bestDP.n; k++) dh += hOf(bestDP.v[k]); for (int k = 0; k < f; k++) dh -= hOf(val[F[k]]); dh = hs * dh - (f > bestDP.n ? (f - bestDP.n) * log(1 / z) : 0); if (dh > 0 && rng.unif() > exp(-dh)) { bE = 1 << 20; nDfld++; } } if (bE <= lim) { const int n0 = n; const int kd = bestDP.kind; nX = nNew = 0; if (applyDP(bestDP, x, F, f)) { ok = true; sA[kd][min(f, 7)][min(bestDP.n, 7)]++; dAcc[kd]++; dGain += max(0, n0 - n); dUp += n > n0; } }
    for (int k = 0; k < f; k++) mk[F[k]] = 0; mk[x] = 0; if (ok) after(); tD[3] += ts() - t1; sT[min(f, 7)] += ts() - t0s; return ok;
}
// apply: new values placed as a burst right before x (or right after their last operand); the cone goes away
bool applyDP(DP& p, int x, const u16* F, int f) {
    u16 nsl[MXN]; for (int k = 0; k < p.n; k++) nsl[k] = fre[nfre - 1 - k]; auto slot = [&](int c) { return c >= N1 ? (int)nsl[c - N1] : c; }; for (int k = 0; k < f; k++) drp[F[k]] = 1; bool ok = true; int m0 = 0; for (int k = 0; k <= p.n; k++) for (int c : {(int)(k < p.n ? p.a[k] : p.xa), (int)(k < p.n ? p.b[k] : p.xb)}) if (c < N1) { if (drp[c]) ok = false; m0 = max<int>(m0, pos[c]); }
    int cv[64], nc2 = 0; Pick pk[64]; static const int none[2] = {0, 0}; for (int i = 1; i <= n && ok; i++) { const int v = ord[i]; if (v == x || drp[v]) continue; if (drp[dp[v]] || drp[dq[v]]) { if (nc2 >= 60) { ok = false; break; } pk[nc2] = altOf(v, 0, 0, none); if (!pk[nc2].ok) ok = false; cv[nc2++] = v; } }
    const int hi = fu[x] == 0xffff ? n + 1 : fu[x]; const bool okL = ok && m0 < hi; int bX = 1 << 30; float bF = 1e30f; bool any = false; static thread_local Scr bs;
    if (okL) for (int place = 0; place < 3; place++) { int key; if (place == 0) key = m0 < pos[x] ? 8 * pos[x] : 8 * m0 + 3; else if (place == 1) { if (m0 >= pos[x]) continue; key = 8 * m0 + 3; } else { if (hi - m0 < 3) continue; key = 8 * (m0 + 1 + rng.below(hi - m0 - 1)) - 1; }
        nIns = 0; memcpy(T.P, dp, sizeof dp); memcpy(T.Q, dq, sizeof dq); drp[x] = 1; for (int g = 0; g < nc2; g++) { T.P[cv[g]] = pk[g].a; T.Q[cv[g]] = pk[g].b; if (pk[g].i != pos[cv[g]]) { drp[cv[g]] = 1; insAt(8 * pk[g].i - 1, cv[g]); } }
        for (int g = 0; g < p.n; g++) { T.P[nsl[g]] = slot(p.a[g]); T.Q[nsl[g]] = slot(p.b[g]); insAt(key, nsl[g]); } T.P[x] = slot(p.xa); T.Q[x] = slot(p.xb); insAt(key, x); memcpy(T.ps, pos, sizeof pos); buildT(); drp[x] = 0; for (int g = 0; g < nc2; g++) drp[cv[g]] = 0;
        bool good = true; auto chkv = [&](int v) { if (T.ps[T.P[v]] >= T.ps[v] || T.ps[T.Q[v]] >= T.ps[v]) good = false; }; chkv(x); for (int g = 0; g < p.n; g++) chkv(nsl[g]); for (int g = 0; g < nc2; g++) chkv(cv[g]); if (!good) continue; evalT(); if (tX < bX || (tX == bX && tF < bF)) { bX = tX; bF = tF; bs = T; any = true; } }
    if (any) { T = bs; evalT(); if (!metX()) any = false; }
    if (!any) { bool bad = false; for (int k = 0; k <= p.n; k++) for (int c : {(int)(k < p.n ? p.a[k] : p.xa), (int)(k < p.n ? p.b[k] : p.xb)}) if (c < N1 && drp[c]) bad = true; if (!bad) { Grp g; g.n = p.n; g.x = x; for (int k = 0; k < p.n; k++) g.s[k] = nsl[k], g.a[k] = slot(p.a[k]), g.b[k] = slot(p.b[k]); g.xa = slot(p.xa); g.xb = slot(p.xb); memcpy(T.P, dp, sizeof dp); memcpy(T.Q, dq, sizeof dq); any = flow(0, &g); if (any) { evalT(); if (!metX()) { for (int k = 0; k < f; k++) drp[F[k]] = 0; nDrej++; return false; } } } }
    for (int k = 0; k < f; k++) drp[F[k]] = 0; if (!any) { nDnone++; return false; }
    for (int k = 0; k < p.n; k++) insertReal(p.v[k]); for (int k = 0; k < f; k++) eraseReal(F[k]); install(); if (!recompute()) { printf("FATAL deep\n"); fflush(stdout); abort(); } return true;
}
