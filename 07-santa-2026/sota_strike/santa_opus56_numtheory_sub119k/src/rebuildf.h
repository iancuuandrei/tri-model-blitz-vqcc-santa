// included inside struct FGC: rebuild move. Pick x with f >= 2 exclusive ancestors F; K = values derivable without x and F.
// Enumerate every derivation of x over K with at most two new values (vectorised, Bloom word per bucket restricted to K o K) and
// take a plan with the best net  (#new - |F| - side gains); neutral plans are accepted.
static constexpr int HCAP = 4000;
struct Hit { u8 t; u16 i, j; u64 z, w2; };             // t: kind; i j: indices into K; z: value to be found in K u S1; w2: second new value
alignas(64) u64 kv[NS + 16], kh[NS + 16], cv[3][NS + 16]; alignas(64) double kd[NS + 16], ki[NS + 16]; u16 ks[NS + 16], ci[3][NS + 16]; int nk = 0, nc3[3]; vector<Hit> hits; u64 nCh = 0, nHv = 0, nHit = 0, nPlan = 0, nChOk = 0, nChGain = 0, nFnd = 0, tcCh = 0, tcs[8] = {}; u8 mk[NS] = {};   // mk: not in K
vector<u64> fwRaw; u64* fw = nullptr; u32 fwN = 0; alignas(64) u32 Kb[16];
void buildFilter() {
    if (fwN < B) { fwN = B + B / 2; fwRaw.assign(fwN + 16, 0); fw = (u64*)(((uintptr_t)fwRaw.data() + 63) & ~(uintptr_t)63); }
    const __m512i KM = _mm512_load_si512(Kb), one = _mm512_set1_epi64(1), m31 = _mm512_set1_epi32(31), m15 = _mm512_set1_epi32(15), m63 = _mm512_set1_epi32(63);
    for (u32 b = 0; b < B; b++) { u32 c = b; __m512i w = _mm512_setzero_si512(); while (true) { const __m512i x = _mm512_load_si512(tb + 16 * (size_t)c); const u32 nx = nxt[c];
            __m512i i = _mm512_srli_epi32(x, 9), j = x; __m512i ti = _mm512_srlv_epi32(_mm512_permutexvar_epi32(_mm512_and_si512(_mm512_srli_epi32(i, 5), m15), KM), _mm512_and_si512(i, m31)), tj = _mm512_srlv_epi32(_mm512_permutexvar_epi32(_mm512_and_si512(_mm512_srli_epi32(j, 5), m15), KM), _mm512_and_si512(j, m31));
            __mmask16 ok = _mm512_test_epi32_mask(_mm512_and_si512(ti, tj), _mm512_set1_epi32(1)); __m512i p = _mm512_srli_epi32(x, 26), q = _mm512_and_si512(_mm512_srli_epi32(x, 20), m63);
            __m512i a = _mm512_maskz_sllv_epi64((__mmask8)ok, one, _mm512_cvtepu32_epi64(_mm512_castsi512_si256(p))), a2 = _mm512_maskz_sllv_epi64((__mmask8)ok, one, _mm512_cvtepu32_epi64(_mm512_castsi512_si256(q)));
            __m512i d = _mm512_maskz_sllv_epi64((__mmask8)(ok >> 8), one, _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(p, 1))), d2 = _mm512_maskz_sllv_epi64((__mmask8)(ok >> 8), one, _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(q, 1)));
            w = _mm512_or_si512(w, _mm512_or_si512(_mm512_or_si512(a, a2), _mm512_or_si512(d, d2))); if (!nx) break; c = nx; }
        fw[b] = _mm512_reduce_or_epi64(w); }
}
inline __mmask8 flt(__m512i H) const {                  // 8 raw hashes z*HK (sign of z irrelevant)
    H = _mm512_slli_epi64(_mm512_abs_epi64(H), 1); __m512i ix = _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srli_epi64(H, 32), _mm512_set1_epi64(B)), 32); __m512i w = _mm512_i64gather_epi64(ix, fw, 8);
    return _mm512_test_epi64_mask(_mm512_and_si512(_mm512_rorv_epi64(w, _mm512_srli_epi64(H, 26)), _mm512_rorv_epi64(w, _mm512_srli_epi64(H, 20))), _mm512_set1_epi64(1));
}
inline bool flt1(u64 z) const { u64 h = hsh(z), w = fw[((h >> 32) * (u64)B) >> 32]; return (w >> ((h >> 26) & 63)) & (w >> ((h >> 20) & 63)) & 1; }
int find(u64 z, int& i0, int& j0, int& ps) {            // 1: z in K (slot ps); 2: z = i0 o j0 over K (random pair); 0 otherwise. ps = slot when z in V
    nFnd++; ps = look(z); if (ps) return mk[ps] ? 0 : 1; u64 h = hsh(z); u32 e[96]; int m = group((u32)(((h >> 32) * (u64)B) >> 32), (u32)h & 0xFFF00000u, e, 96), c = 0; for (int k = 0; k < m; k++) { int i = (e[k] >> 9) & 511, j = e[k] & 511; if ((mk[i] | mk[j]) || !chk((e[k] >> 18) & 3, i, j, z)) continue; if (rng.below(++c) == 0) { i0 = i; j0 = j; } } return c ? 2 : 0;
}
void buildK(int x) {                                    // kept values, ascending; mk[] and Kb[] set
    nk = 0; static thread_local pair<u64, u16> t[NS]; memset(Kb, 0, sizeof Kb); for (int k = 0; k < np; k++) { int s = pid[k]; if (mk[s]) continue; if (!(flg[s] & FS) && has(D[s], x)) { mk[s] = 2; continue; } t[nk++] = {pv[k], (u16)s}; Kb[s >> 5] |= 1u << (s & 31); } sort(t, t + nk);
    nc3[0] = nc3[1] = nc3[2] = 0; for (int k = 0; k < nk; k++) { kv[k] = t[k].first; ks[k] = t[k].second; kh[k] = kv[k] * HK; kd[k] = (double)kv[k]; ki[k] = 1.0 / kd[k]; int c = k % 3; cv[c][nc3[c]] = kh[k]; ci[c][nc3[c]++] = k; }
    for (int k = nk; k < nk + 8; k++) { kv[k] = 0; kh[k] = 0; kd[k] = 1; ki[k] = 0; } for (int c = 0; c < 3; c++) for (int k = 0; k < 8; k++) cv[c][nc3[c] + k] = 0;
}
template <class F> static inline void bits(u32 m, F&& f) { while (m) { f(__builtin_ctz(m)); m &= m - 1; } }
inline void hit(int t, int i, int j, u64 z, u64 w2 = 0) { if (z && z <= L && hits.size() < HCAP) hits.push_back({(u8)t, (u16)i, (u16)j, z, w2}); }
static inline u64 ab(int64_t v) { return (u64)(v < 0 ? -v : v); }
static inline __mmask8 maybeInt(__m512d q) { return _mm512_cmp_pd_mask(_mm512_abs_pd(_mm512_sub_pd(q, _mm512_roundscale_pd(q, 0))), _mm512_set1_pd(2e-7), _CMP_LT_OQ) | _mm512_cmp_pd_mask(q, _mm512_set1_pd(1e9), _CMP_GE_OQ); }
static inline __mmask8 tail8(int left) { return left >= 8 ? 0xff : (__mmask8)((1u << left) - 1); }
void innerAdd(u64 w2, int k) { const __m512i H2 = _mm512_set1_epi64(w2 * HK); for (int j = 0; j < nk; j += 8) { __m512i hj = _mm512_load_si512(kh + j); __mmask8 t = tail8(nk - j), a = flt(_mm512_sub_epi64(H2, hj)) & t, b = flt(_mm512_add_epi64(H2, hj)) & t; if (a) bits(a, [&](int l) { hit(8, k, j + l, ab((int64_t)w2 - (int64_t)kv[j + l]), w2); }); if (b) bits(b, [&](int l) { hit(8, k, j + l, w2 + kv[j + l], w2); }); } }
void innerMul(u64 w2, int k) {                          // z = w2/e, w2*e, e/w2
    if (w2 < 2 || w2 > L) return; const __m512d Wd = _mm512_set1_pd((double)w2);
    for (int j = 0; j < nk && 2 * kv[j] <= w2; j += 8) { __mmask8 m = maybeInt(_mm512_mul_pd(Wd, _mm512_load_pd(ki + j))) & tail8(nk - j); if (m) bits(m, [&](int l) { u64 e = kv[j + l]; if (e > 1 && w2 % e == 0 && w2 / e > 1 && flt1(w2 / e)) hit(8, k, j + l, w2 / e, w2); }); }
    const u64 Lw = L / w2; for (int j = 0; j < nk && kv[j] <= Lw; j += 8) { __mmask8 m = flt(_mm512_mullo_epi64(_mm512_load_si512(kh + j), _mm512_set1_epi64(w2))) & tail8(nk - j); if (m) bits(m, [&](int l) { u64 e = kv[j + l]; if (e > 1 && e <= Lw) hit(8, k, j + l, w2 * e, w2); }); }
    if (kv[nk - 1] >= 2 * w2) { const __m512d iW = _mm512_set1_pd(1.0 / (double)w2); for (int j = nk - 1; j >= 0 && kv[j] >= 2 * w2; j -= 8) { int j0 = max(0, j - 7); __mmask8 m = maybeInt(_mm512_mul_pd(_mm512_loadu_pd(kd + j0), iW)) & tail8(j - j0 + 1); if (m) bits(m, [&](int l) { u64 e = kv[j0 + l]; if (e >= 2 * w2 && e % w2 == 0 && flt1(e / w2)) hit(8, k, j0 + l, e / w2, w2); }); } }
}
// kinds: 0..3 X = z +-a +-b ; 4..7 X = z +- p, p = a*b or a/b ; 8 X = w2 o y, w2 = z o e ; 9 X = z o z2 (multiplicative, z2 in w2) ; 12 X = z o y (one new value)
void enumHits(u64 X) {
    hits.clear(); const u64 HX0 = X * HK; const __m512i HX = _mm512_set1_epi64(HX0); u64 t0 = ts(), t1;
    int c0 = rng.below(3); for (int cc = 0; cc < 3; cc++) { int cl = (c0 + cc) % 3, m = nc3[cl]; if (!m) continue; const u64* h = cv[cl]; const u16* id = ci[cl]; int i0 = rng.below(m);
        for (int ii = 0; ii < m && hits.size() < HCAP; ii++) { int i = ii + i0 < m ? ii + i0 : ii + i0 - m; const __m512i hm = _mm512_sub_epi64(HX, _mm512_set1_epi64(h[i])), hp = _mm512_add_epi64(HX, _mm512_set1_epi64(h[i])); int64_t xi = kv[id[i]];
            for (int j = i; j < m; j += 8) { __mmask8 t = tail8(m - j), t1 = j == i ? t & 0xfe : t; __m512i hj = _mm512_loadu_si512(h + j);
                __mmask8 a = flt(_mm512_sub_epi64(hm, hj)) & t, b = flt(_mm512_add_epi64(hp, hj)) & t, c = flt(_mm512_add_epi64(hm, hj)) & t1, d = flt(_mm512_sub_epi64(hp, hj)) & t1; if (!(a | b | c | d)) continue;
                if (a) bits(a, [&](int l) { hit(0, id[i], id[j + l], ab((int64_t)X - xi - (int64_t)kv[id[j + l]])); }); if (b) bits(b, [&](int l) { hit(1, id[i], id[j + l], X + xi + kv[id[j + l]]); });
                if (c) bits(c, [&](int l) { hit(2, id[i], id[j + l], ab((int64_t)X - xi + (int64_t)kv[id[j + l]])); }); if (d) bits(d, [&](int l) { hit(3, id[i], id[j + l], ab((int64_t)X + xi - (int64_t)kv[id[j + l]])); }); } } }
    t1 = ts(); tcs[1] += t1 - t0; t0 = t1;
    { int jp = nk; for (int i = 0; i < nk && hits.size() < HCAP; i++) { u64 a = kv[i]; if (a < 2) continue; u64 La = L / a; while (jp > 0 && kv[jp - 1] > La) jp--; if (jp <= i) break; const __m512i A = _mm512_set1_epi64(a);
        for (int j = i; j < jp; j += 8) { __mmask8 t = tail8(jp - j); __m512i hp = _mm512_mullo_epi64(_mm512_loadu_si512(kh + j), A); __mmask8 p = flt(_mm512_add_epi64(HX, hp)) & t, q = flt(_mm512_sub_epi64(HX, hp)) & t; if (p) bits(p, [&](int l) { hit(4, i, j + l, X + a * kv[j + l]); }); if (q) bits(q, [&](int l) { hit(5, i, j + l, ab((int64_t)X - (int64_t)(a * kv[j + l]))); }); } } }
    for (int i = 0; i < nk && hits.size() < HCAP; i++) { u64 b = kv[i]; if (b < 2) continue; const __m512d I = _mm512_set1_pd(ki[i]); for (int j = i + 1; j < nk; j += 8) { __mmask8 m = maybeInt(_mm512_mul_pd(_mm512_loadu_pd(kd + j), I)) & tail8(nk - j); if (m) bits(m, [&](int l) { u64 a = kv[j + l]; if (a % b) return; u64 q = a / b; if (q < 2) return; if (flt1(X + q)) hit(6, j + l, i, X + q); u64 z = ab((int64_t)X - (int64_t)q); if (z && flt1(z)) hit(7, j + l, i, z); }); } }
    t1 = ts(); tcs[2] += t1 - t0; t0 = t1;
    // multiplicative outer step, any inner step (y index 1000: X = w2 + w2, 1001: X = w2 * w2)
    auto outer = [&](u64 w2, int k) { if (w2 < 2 || w2 > L || w2 == X) return; if (flt1(w2)) hit(12, k, 0, w2); innerAdd(w2, k); innerMul(w2, k); if (!(w2 & 1) && flt1(w2 / 2)) hit(8, k, 1000, w2 / 2, w2); };
    { const __m512d Xd = _mm512_set1_pd((double)X), iX = _mm512_set1_pd(1.0 / (double)X); for (int j = 0; j < nk && kv[j] < X; j += 8) { __mmask8 m = maybeInt(_mm512_mul_pd(Xd, _mm512_load_pd(ki + j))) & tail8(nk - j); if (m) bits(m, [&](int l) { u64 y = kv[j + l]; if (y > 1 && y < X && X % y == 0) outer(X / y, j + l); }); }
      if (X > 1) { for (int k = 0; k < nk && kv[k] <= L / X; k++) if (kv[k] > 1) outer(X * kv[k], k); if (kv[nk - 1] >= 2 * X) for (int j = nk - 1; j >= 0 && kv[j] >= 2 * X; j -= 8) { int j0 = max(0, j - 7); __mmask8 m = maybeInt(_mm512_mul_pd(_mm512_loadu_pd(kd + j0), iX)) & tail8(j - j0 + 1); if (m) bits(m, [&](int l) { u64 y = kv[j0 + l]; if (y >= 2 * X && y % X == 0) outer(y / X, j0 + l); }); } }
      if (!(X & 1)) outer(X / 2, 1000); { u64 r = (u64)sqrtl((long double)X); while (r * r > X) r--; while ((r + 1) * (r + 1) <= X) r++; if (r > 1 && r * r == X) outer(r, 1001); } }
    t1 = ts(); tcs[3] += t1 - t0; t0 = t1;
    // additive outer step, multiplicative inner step
    for (int k = 0; k < nk && hits.size() < HCAP; k++) { u64 y = kv[k]; for (int s = 0; s < 2; s++) { u64 w2 = s ? ab((int64_t)X - (int64_t)y) : X + y; if (w2 < 2 || w2 > L) continue; innerMul(w2, k); if (!(w2 & 1) && flt1(w2 / 2)) hit(8, k, 1000, w2 / 2, w2); } }
    t1 = ts(); tcs[4] += t1 - t0; t0 = t1;
    // X = w1 * w2, X = w1 / w2 with both in S1; the smaller one below 2048
    { alignas(64) static double inv[2056]; static atomic<bool> in0{false}; if (!in0) { for (int d = 0; d < 2056; d++) inv[d] = d ? 1.0 / d : 0; in0 = true; } const __m512d Xd = _mm512_set1_pd((double)X); int top = (int)min<u64>(2047, X / 2);
      for (int d = 0; d <= top; d += 8) { __mmask8 m = maybeInt(_mm512_mul_pd(Xd, _mm512_load_pd(inv + d))); if (m) bits(m, [&](int l) { u64 e = d + l; if (e > 1 && X % e == 0 && X / e > 1 && flt1(e) && flt1(X / e)) hit(9, 0, 0, X / e, e); }); }
      const u64 LX = X > 1 ? L / X : 0; int t2 = (int)min<u64>(2047, LX); const __m512i HX1 = _mm512_set1_epi64(HX0); __m512i dd = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7); for (int d = 0; d <= t2; d += 8, dd = _mm512_add_epi64(dd, _mm512_set1_epi64(8))) { __mmask8 m = flt(_mm512_mullo_epi64(HX1, dd)); if (m) bits(m, [&](int l) { u64 e = d + l; if (e > 1 && e <= LX && flt1(e)) hit(9, 0, 0, X * e, e); }); } }
    t1 = ts(); tcs[5] += t1 - t0;
}
// relations of a planned new value with V: DX and rescue list (like price, but one relation is enough)
void priceV(Spare& x, u64 v, bool own) {
    x.v = v; x.nt = 0; x.nr = 0; __m512i A = own ? _mm512_load_si512(x.DX) : _mm512_set1_epi64(-1); u64 h = hsh(v); u32 e[64]; int m = group((u32)(((h >> 32) * (u64)B) >> 32), (u32)h & 0xFFF00000u, e, 64);
    for (int q = 0; q < m; q++) { int i = (e[q] >> 9) & 511, j = e[q] & 511, o = (e[q] >> 18) & 3; if ((i == j && o == 1) || !chk(o, i, j, v)) continue; A = _mm512_and_si512(A, _mm512_or_si512(_mm512_load_si512(D[i]), _mm512_load_si512(D[j]))); if (x.nt < 12) x.t[x.nt++] = {(u16)i, (u16)j}; }
    _mm512_store_si512(x.DX, A); for (int q = 0; q < x.nt; q++) { int i = x.t[q].i, j = x.t[q].j; if (i == j) continue; rescue(x, i, j); rescue(x, j, i); }
}
bool rebuildMove() {
    u64 t0 = ts(); nCh++; if (n < 4 || nfre < 24) return false; const int x = ord[1 + rng.below(n)]; if (has(M, x)) return false; const u64 X0 = val[x]; u16 F[NS]; int f = 0; u8 cn[NS] = {};
    { auto usd = [&](int v) { for (int k = 0; k < 2; k++) { int u = ess[v][k]; if (u && ++cn[u] == nEss[u] && f < 64) F[f++] = u; } }; usd(x); for (int h = 0; h < f; h++) usd(F[h]); }
    const bool up = f >= 1 && rng.unif() < min(0.5, s / max<double>(50, cand.size())); if (f < 1 || (f < 2 && !up)) return false; nHv++; const int lim = up ? 1 : 0; nX = nNew = 0;
    for (int k = 0; k < f; k++) mk[F[k]] = 1; mk[x] = 1; buildK(x); buildFilter(); u64 t1 = ts(); tcs[0] += t1 - t0; enumHits(X0); t1 = ts(); int nh = hits.size(); nHit += nh; Plan bp; int bE = 99, ties = 0;
    auto offer = [&](Plan& p) { nPlan++; int g = 0; nX = 0; if (p.n - f - 3 <= bE) { priceV(X[0], p.v[0], false); nX = 1; if (p.n == 2) { bool own = p.a[1] == N1 || p.b[1] == N1; if (own) { int e = p.a[1] == N1 ? p.b[1] : p.a[1]; __m512i d = _mm512_load_si512(X[0].DX); if (e < NS) d = _mm512_or_si512(d, _mm512_load_si512(D[e])); _mm512_store_si512(X[1].DX, d); } priceV(X[1], p.v[1], own); nX = 2; } calcNew(); for (int k = 0; k < nNew; k++) g += !mk[nw[k].u]; nX = nNew = 0; } int E = p.n - f - g; if (E < bE) bE = E, ties = 0; if (E > bE || rng.below(++ties)) return; bp = p; };
    auto two = [&](u64 w1, int a1, int b1, u64 w2, int a2, int b2) { if (!w1 || !w2 || w1 > L || w2 > L || w1 == w2 || w1 == X0 || w2 == X0 || look(w2) || look(w1)) return; Plan p; p.n = 2; p.v[0] = w1; p.v[1] = w2; p.a[0] = a1; p.b[0] = b1; p.a[1] = a2; p.b[1] = b2; offer(p); };
    auto oneP = [&](u64 w, int a, int b) { if (!w || w > L || w == X0 || look(w)) return; Plan p; p.n = 1; p.v[0] = w; p.a[0] = a; p.b[0] = b; offer(p); };
    int tries = nh; if (nh > C.chTry) { for (int k = 0; k < C.chTry; k++) swap(hits[k], hits[k + rng.below(nh - k)]); tries = C.chTry; }
    for (int st = 0; st < tries; st++) { Hit h = hits[st]; int i, j, ps, fd = find(h.z, i, j, ps); if (!fd) continue; const int64_t x0 = X0;
        if (h.t <= 3) { int s1 = ks[h.i], s2 = ks[h.j]; int64_t a = kv[h.i], b = kv[h.j]; int sa = (h.t == 0 || h.t == 2) ? 1 : -1, sb = (h.t == 0 || h.t == 3) ? 1 : -1; u64 wa = ab(x0 - sa * a), wb = ab(x0 - sb * b);   // X = wa +- a, wa = z +- b
            if (fd == 1) { oneP(wa, ps, s2); oneP(wb, ps, s1); oneP(ab(sa * a + sb * b), s1, s2); continue; }
            two(h.z, i, j, wa, N1, s2); two(h.z, i, j, wb, N1, s1); two(h.z, i, j, ab(sa * a + sb * b), s1, s2);
            if (val[i] + val[j] == h.z || val[i] - val[j] == h.z) { int64_t sz = (x0 - sa * a - sb * b) >= 0 ? 1 : -1, ti = sz * (int64_t)val[i], tj = sz * (val[i] + val[j] == h.z ? (int64_t)val[j] : -(int64_t)val[j]); struct Tt { int64_t v; int s; } t[4] = {{sa * a, s1}, {sb * b, s2}, {ti, i}, {tj, j}}; for (int rep = 0; rep < 3; rep++) { for (int k = 3; k > 0; k--) swap(t[k], t[rng.below(k + 1)]);
                u64 w1 = ab(t[0].v + t[1].v); int i2, j2, p2; if (w1 && w1 <= L) { int f1 = find(w1, i2, j2, p2); if (rng.next() & 1) { u64 w2 = ab(t[0].v + t[1].v + t[2].v); if (f1 == 1) oneP(w2, p2, t[2].s); else if (!p2) two(w1, t[0].s, t[1].s, w2, N1, t[2].s); } else { u64 w2 = ab(t[2].v + t[3].v); if (f1 == 1) oneP(w2, t[2].s, t[3].s); else if (!p2) two(w1, t[0].s, t[1].s, w2, t[2].s, t[3].s); } } } }
        } else if (h.t <= 7) { int s1 = ks[h.i], s2 = ks[h.j]; u64 a = kv[h.i], b = kv[h.j], p = h.t <= 5 ? a * b : a / b; int i2, j2, p2, f1 = find(p, i2, j2, p2); if (f1 == 1) { if (fd == 2) oneP(h.z, i, j); continue; } if (p2) continue; if (fd == 1) { oneP(p, s1, s2); continue; }
            two(p, s1, s2, h.z, i, j); if (val[i] + val[j] == h.z || val[i] - val[j] == h.z) for (int r = 0; r < 2; r++) { int o = r ? i : j, e = r ? j : i; u64 v1 = val[o]; u64 c2[2] = {X0 + v1, ab(x0 - (int64_t)v1)}; for (u64 w2 : c2) if (w2 && w2 <= L && (w2 == p + val[e] || w2 == ab((int64_t)p - (int64_t)val[e]))) { two(p, s1, s2, w2, N1, e); break; } }
        } else if (h.t == 9) { int i2, j2, p2, f2 = find(h.w2, i2, j2, p2); if (!f2) continue; if (fd == 1 && f2 == 2) oneP(h.w2, i2, j2); else if (fd == 2 && f2 == 1) oneP(h.z, i, j); else if (fd == 2 && f2 == 2) two(h.z, i, j, h.w2, i2, j2);
        } else { if (h.t == 12) { if (fd == 2) oneP(h.z, i, j); continue; } const int e = h.j == 1000 ? N1 : ks[h.j]; if (fd == 1) oneP(h.w2, ps, e == N1 ? ps : e); else two(h.z, i, j, h.w2, N1, e); } }
    for (int k = 0; k < np; k++) mk[pid[k]] = 0; u64 t2 = ts(); tcs[6] += t2 - t1; bool ok = false;
    if (bE <= lim && C.reg) { int n0 = n; if (applyReg(bp, x, F, f)) { ok = true; nChOk++; nChGain += max(0, n0 - n); after(); } }
    else if (bE <= lim) { int n0 = n; for (int q = 0; q < bp.n; q++) insertReal(bp.v[q]); if (!recompute()) { printf("FATAL rebuild\n"); fflush(stdout); abort(); } u8 inF[NS] = {}; for (int k = 0; k < f; k++) inF[F[k]] = 1;
        while (true) { int c = 0, u = 0; for (int k = 0; k < f; k++) if (inF[F[k]] && has(M, F[k]) && rng.below(++c) == 0) u = F[k]; if (!u) break; inF[u] = 0; u64 v = val[u]; eraseReal(u); if (!recompute()) { insertReal(v); recompute(); } }
        if (n - n0 > lim) { for (int q = bp.n - 1; q >= 0; q--) { int w = look(bp.v[q]); if (w && has(M, w)) { eraseReal(w); recompute(); } } } else { ok = true; nChOk++; nChGain += max(0, n0 - n); } after(); }
    tcs[7] += ts() - t2; return ok;
}
