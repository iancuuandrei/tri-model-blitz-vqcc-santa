// included inside struct Eng2: re-derive x (private cone of f values) through at most two new values, operands from the closed kept set K
// (all active values that are neither in the cone of x nor descendants of x). S1 = pair results of K, represented by a per-bucket Bloom word.
static constexpr int N1 = 600, N2 = 601, HCAP = 4000;
struct Plan { int n = 0; u64 v[2]; u16 a[2], b[2]; u16 xa, xb; };
struct Hit { u8 t; u16 i, j; u64 z, w2; };             // t: kind; i j: indices into K; z: value to be found in K u S1; w2: second new value
alignas(64) u64 kv[NS + 16], kh[NS + 16], cv[3][NS + 16]; alignas(64) double kd[NS + 16], ki[NS + 16]; u16 ks[NS + 16], ci[3][NS + 16]; int nk = 0, nc3[3]; vector<Hit> hits; u64 nCh = 0, nHv = 0, nHit = 0, nPlan = 0, nChOk = 0, nChGain = 0, nFnd = 0, tcCh = 0, tcF = 0, tcE = 0; u8 mk[NS] = {};   // mk: not in K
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
// z in K: 1 (slot in ps); z = i0 o j0 over K: 2 (random pair); else 0. ps = slot of z when z is in the pool at all
int find(u64 z, int& i0, int& j0, int& ps) {
    nFnd++; u32 bi = bucketOf(z); u32 fp = (u32)hsh(z) & 0xFFF00000u; const __m512i F = _mm512_set1_epi32(fp), M = _mm512_set1_epi32(0xFFF00000); int c = 0; ps = 0;
    while (true) { const u32* bk = tb + 16 * (size_t)bi; __m512i X = _mm512_load_si512(bk); u32 m = _mm512_mask_cmpeq_epi32_mask(_mm512_test_epi32_mask(X, X), _mm512_and_si512(X, M), F);
        while (m) { int l = __builtin_ctz(m); m &= m - 1; u32 q = bk[l]; int i = (q >> 9) & 511, j = q & 511, op = (q >> 18) & 3; if (i == j && op == 1) { if (val[i] == z) ps = i; continue; } if (mk[i] | mk[j]) continue; if (!chk(op, i, j, z)) continue; if (rng.below(++c) == 0) { i0 = i; j0 = j; } }
        if (_mm512_testn_epi32_mask(X, X) || !nxt[bi]) break; bi = nxt[bi]; }
    if (ps) return mk[ps] ? 0 : 1; return c ? 2 : 0;    // values that exist but are not in K are not offered as new
}
int slotOf(u64 v) { u32 e[256]; int m = collect(bucketOf(v), e, 256); u32 fp = (u32)hsh(v) & 0xFFF00000u; for (int l = 0; l < m; l++) if (!((e[l] ^ fp) & 0xFFF00000u)) { int i = (e[l] >> 9) & 511, j = e[l] & 511; if (i == j && ((e[l] >> 18) & 3) == 1 && val[i] == v) return i; } return 0; }
int privOf(int u) { int g = 0; int a = da[u], b = db[u]; if (!mk[a] && p1(a)) g++; if (b != a && !mk[b] && p1(b)) g++; return g; }
int sideOf(u64 z, const u64* aw, int i0, int j0, int x, u16* sx, u16* sy, int& ns) {   // values freed elsewhere when z becomes available
    u32 bi = bucketOf(z); u32 fp = (u32)hsh(z) & 0xFFF00000u; const __m512i F = _mm512_set1_epi32(fp), M = _mm512_set1_epi32(0xFFF00000); int g = 0;
    while (true) { const u32* bk = tb + 16 * (size_t)bi; __m512i X = _mm512_load_si512(bk); u32 m = _mm512_mask_cmpeq_epi32_mask(_mm512_test_epi32_mask(X, X), _mm512_and_si512(X, M), F);
        while (m) { int l = __builtin_ctz(m); m &= m - 1; u32 q = bk[l]; int i = (q >> 9) & 511, j = q & 511, op = (q >> 18) & 3; if (i == j || (i == i0 && j == j0) || !(pr[i] | pr[j])) continue; if (mk[i] | mk[j]) continue; if (!chk(op, i, j, z)) continue;
            for (int s = 0; s < 2; s++) { int u = s ? j : i, y = s ? i : j; if (u == x || (flg[u] & FS) || !pr[u] || has(anc[y], u) || has(aw, u)) continue; int pg = privOf(u); if (!pg) continue; bool dup = false; for (int k = 0; k < ns; k++) dup |= sx[k] == u; if (dup || ns >= 6) continue; sx[ns] = u; sy[ns++] = y; g += pg; break; } }
        if (_mm512_testn_epi32_mask(X, X) || !nxt[bi]) break; bi = nxt[bi]; } return g;
}
void buildK(int x) {                                    // kept values, ascending; mk[] and Kb[] set
    nk = 0; static thread_local pair<u64, u16> t[NS]; memset(Kb, 0, sizeof Kb); for (int k = 0; k < np; k++) { int s = pid[k]; if (mk[s]) continue; if (has(anc[s], x)) { mk[s] = 2; continue; } t[nk++] = {pv[k], (u16)s}; Kb[s >> 5] |= 1u << (s & 31); } sort(t, t + nk);
    nc3[0] = nc3[1] = nc3[2] = 0; for (int k = 0; k < nk; k++) { kv[k] = t[k].first; ks[k] = t[k].second; kh[k] = kv[k] * HK; kd[k] = (double)kv[k]; ki[k] = 1.0 / kd[k]; int c = k % 3; cv[c][nc3[c]] = kh[k]; ci[c][nc3[c]++] = k; }
    for (int k = nk; k < nk + 8; k++) { kv[k] = 0; kh[k] = 0; kd[k] = 1; ki[k] = 0; } for (int c = 0; c < 3; c++) for (int k = 0; k < 8; k++) cv[c][nc3[c] + k] = 0;
}
template <class F> static inline void bits(u32 m, F&& f) { while (m) { f(__builtin_ctz(m)); m &= m - 1; } }
inline void hit(int t, int i, int j, u64 z, u64 w2 = 0) { if (z && z <= L && hits.size() < HCAP) hits.push_back({(u8)t, (u16)i, (u16)j, z, w2}); }
static inline u64 ab(int64_t v) { return (u64)(v < 0 ? -v : v); }
static inline __mmask8 maybeInt(__m512d q) { return _mm512_cmp_pd_mask(_mm512_abs_pd(_mm512_sub_pd(q, _mm512_roundscale_pd(q, 0))), _mm512_set1_pd(2e-7), _CMP_LT_OQ) | _mm512_cmp_pd_mask(q, _mm512_set1_pd(1e9), _CMP_GE_OQ); }
// kinds: 0..3 X = z +-a +-b ; 4..7 X = z +- p, p = a*b or a/b ; 8 X = w2 o y, w2 = z o e ; 9 X = z o z2 (multiplicative, z2 in w2) ; 12 X = z o y (one new value)
void enumHits(u64 X) {
    hits.clear(); const u64 HX0 = X * HK; const __m512i HX = _mm512_set1_epi64(HX0); auto tail = [](int left) -> __mmask8 { return left >= 8 ? 0xff : (__mmask8)((1u << left) - 1); };
    int c0 = rng.below(3); for (int cc = 0; cc < 3; cc++) { int cl = (c0 + cc) % 3, m = nc3[cl]; if (!m) continue; const u64* h = cv[cl]; const u16* id = ci[cl]; int i0 = rng.below(m);
        for (int ii = 0; ii < m && hits.size() < HCAP; ii++) { int i = ii + i0 < m ? ii + i0 : ii + i0 - m; const __m512i hm = _mm512_sub_epi64(HX, _mm512_set1_epi64(h[i])), hp = _mm512_add_epi64(HX, _mm512_set1_epi64(h[i])); int64_t xi = kv[id[i]];
            for (int j = i; j < m; j += 8) { __mmask8 t = tail(m - j), t1 = j == i ? t & 0xfe : t; __m512i hj = _mm512_loadu_si512(h + j);
                __mmask8 a = flt(_mm512_sub_epi64(hm, hj)) & t, b = flt(_mm512_add_epi64(hp, hj)) & t, c = flt(_mm512_add_epi64(hm, hj)) & t1, d = flt(_mm512_sub_epi64(hp, hj)) & t1; if (!(a | b | c | d)) continue;
                if (a) bits(a, [&](int l) { hit(0, id[i], id[j + l], ab((int64_t)X - xi - (int64_t)kv[id[j + l]])); }); if (b) bits(b, [&](int l) { hit(1, id[i], id[j + l], X + xi + kv[id[j + l]]); });
                if (c) bits(c, [&](int l) { hit(2, id[i], id[j + l], ab((int64_t)X - xi + (int64_t)kv[id[j + l]])); }); if (d) bits(d, [&](int l) { hit(3, id[i], id[j + l], ab((int64_t)X + xi - (int64_t)kv[id[j + l]])); }); } } }
    { int jp = nk; for (int i = 0; i < nk && hits.size() < HCAP; i++) { u64 a = kv[i]; if (a < 2) continue; u64 La = L / a; while (jp > 0 && kv[jp - 1] > La) jp--; if (jp <= i) break; const __m512i A = _mm512_set1_epi64(a);
        for (int j = i; j < jp; j += 8) { __mmask8 t = tail(jp - j); __m512i hp = _mm512_mullo_epi64(_mm512_loadu_si512(kh + j), A); __mmask8 p = flt(_mm512_add_epi64(HX, hp)) & t, q = flt(_mm512_sub_epi64(HX, hp)) & t; if (p) bits(p, [&](int l) { hit(4, i, j + l, X + a * kv[j + l]); }); if (q) bits(q, [&](int l) { hit(5, i, j + l, ab((int64_t)X - (int64_t)(a * kv[j + l]))); }); } } }
    for (int i = 0; i < nk && hits.size() < HCAP; i++) { u64 b = kv[i]; if (b < 2) continue; const __m512d I = _mm512_set1_pd(ki[i]); for (int j = i + 1; j < nk; j += 8) { __mmask8 m = maybeInt(_mm512_mul_pd(_mm512_loadu_pd(kd + j), I)) & tail(nk - j); if (m) bits(m, [&](int l) { u64 a = kv[j + l]; if (a % b) return; u64 q = a / b; if (q < 2) return; if (flt1(X + q)) hit(6, j + l, i, X + q); u64 z = ab((int64_t)X - (int64_t)q); if (z && flt1(z)) hit(7, j + l, i, z); }); } }
    auto innerAdd = [&](u64 w2, int k) { const __m512i H2 = _mm512_set1_epi64(w2 * HK); for (int j = 0; j < nk; j += 8) { __m512i hj = _mm512_load_si512(kh + j); __mmask8 t = tail(nk - j), a = flt(_mm512_sub_epi64(H2, hj)) & t, b = flt(_mm512_add_epi64(H2, hj)) & t; if (a) bits(a, [&](int l) { hit(8, k, j + l, ab((int64_t)w2 - (int64_t)kv[j + l]), w2); }); if (b) bits(b, [&](int l) { hit(8, k, j + l, w2 + kv[j + l], w2); }); } };
    auto innerMul = [&](u64 w2, int k) {               // z = w2/e, w2*e, e/w2
        if (w2 < 2 || w2 > L) return; const __m512d Wd = _mm512_set1_pd((double)w2); const __m512i HW = _mm512_set1_epi64(w2 * HK);
        for (int j = 0; j < nk && 2 * kv[j] <= w2; j += 8) { __mmask8 m = maybeInt(_mm512_mul_pd(Wd, _mm512_load_pd(ki + j))) & tail(nk - j); if (m) bits(m, [&](int l) { u64 e = kv[j + l]; if (e > 1 && w2 % e == 0 && w2 / e > 1 && flt1(w2 / e)) hit(8, k, j + l, w2 / e, w2); }); }
        const u64 Lw = L / w2; for (int j = 0; j < nk && kv[j] <= Lw; j += 8) { __mmask8 m = flt(_mm512_mullo_epi64(_mm512_load_si512(kh + j), _mm512_set1_epi64(w2))) & tail(nk - j); if (m) bits(m, [&](int l) { u64 e = kv[j + l]; if (e > 1 && e <= Lw) hit(8, k, j + l, w2 * e, w2); }); } (void)HW;
        if (kv[nk - 1] >= 2 * w2) { const __m512d iW = _mm512_set1_pd(1.0 / (double)w2); for (int j = nk - 1; j >= 0 && kv[j] >= 2 * w2; j -= 8) { int j0 = max(0, j - 7); __mmask8 m = maybeInt(_mm512_mul_pd(_mm512_loadu_pd(kd + j0), iW)) & tail(j - j0 + 1); if (m) bits(m, [&](int l) { u64 e = kv[j0 + l]; if (e >= 2 * w2 && e % w2 == 0 && flt1(e / w2)) hit(8, k, j0 + l, e / w2, w2); }); } } };
    // multiplicative outer step, any inner step (y index 1000: X = w2 + w2, 1001: X = w2 * w2)
    auto outer = [&](u64 w2, int k) { if (w2 < 2 || w2 > L || w2 == X) return; if (flt1(w2)) hit(12, k, 0, w2); innerAdd(w2, k); innerMul(w2, k); if (!(w2 & 1) && flt1(w2 / 2)) hit(8, k, 1000, w2 / 2, w2); };
    { const __m512d Xd = _mm512_set1_pd((double)X), iX = _mm512_set1_pd(1.0 / (double)X); for (int j = 0; j < nk && kv[j] < X; j += 8) { __mmask8 m = maybeInt(_mm512_mul_pd(Xd, _mm512_load_pd(ki + j))) & tail(nk - j); if (m) bits(m, [&](int l) { u64 y = kv[j + l]; if (y > 1 && y < X && X % y == 0) outer(X / y, j + l); }); }
      if (X > 1) { for (int k = 0; k < nk && kv[k] <= L / X; k++) if (kv[k] > 1) outer(X * kv[k], k); if (kv[nk - 1] >= 2 * X) for (int j = nk - 1; j >= 0 && kv[j] >= 2 * X; j -= 8) { int j0 = max(0, j - 7); __mmask8 m = maybeInt(_mm512_mul_pd(_mm512_loadu_pd(kd + j0), iX)) & tail(j - j0 + 1); if (m) bits(m, [&](int l) { u64 y = kv[j0 + l]; if (y >= 2 * X && y % X == 0) outer(y / X, j0 + l); }); } }
      if (!(X & 1)) outer(X / 2, 1000); { u64 r = (u64)sqrtl((long double)X); while (r * r > X) r--; while ((r + 1) * (r + 1) <= X) r++; if (r > 1 && r * r == X) outer(r, 1001); } }
    // additive outer step, multiplicative inner step
    for (int k = 0; k < nk && hits.size() < HCAP; k++) { u64 y = kv[k]; for (int s = 0; s < 2; s++) { u64 w2 = s ? ab((int64_t)X - (int64_t)y) : X + y; if (w2 < 2 || w2 > L) continue; innerMul(w2, k); if (!(w2 & 1) && flt1(w2 / 2)) hit(8, k, 1000, w2 / 2, w2); } }
    // X = w1 * w2, X = w1 / w2 with both in S1; the smaller one below 2048
    { alignas(64) static double inv[2056]; static bool in0 = false; if (!in0) { for (int d = 0; d < 2056; d++) inv[d] = d ? 1.0 / d : 0; in0 = true; } const __m512d Xd = _mm512_set1_pd((double)X); int top = (int)min<u64>(2047, X / 2);
      for (int d = 0; d <= top; d += 8) { __mmask8 m = maybeInt(_mm512_mul_pd(Xd, _mm512_load_pd(inv + d))); if (m) bits(m, [&](int l) { u64 e = d + l; if (e > 1 && X % e == 0 && X / e > 1 && flt1(e) && flt1(X / e)) hit(9, 0, 0, X / e, e); }); }
      const u64 LX = X > 1 ? L / X : 0; int t2 = (int)min<u64>(2047, LX); const __m512i HX1 = _mm512_set1_epi64(HX0); __m512i dd = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7); for (int d = 0; d <= t2; d += 8, dd = _mm512_add_epi64(dd, _mm512_set1_epi64(8))) { __mmask8 m = flt(_mm512_mullo_epi64(HX1, dd)); if (m) bits(m, [&](int l) { u64 e = d + l; if (e > 1 && e <= LX && flt1(e)) hit(9, 0, 0, X * e, e); }); } }
}
bool chainMove(int x) {
    u64 t0 = ts(); struct Tm { u64& a; u64 b; ~Tm() { a += ts() - b; } } tm{tcCh, t0}; nCh++; const u64 X = val[x]; u16 cl[NS], lg[NS * 2]; int f = 0, ng = 0;
    { auto dec = [&](int s) { if (flg[s] & FS) return; lg[ng++] = s; if (--use[s] == 0 && !(flg[s] & FT)) cl[f++] = s; }; dec(da[x]); if (db[x] != da[x]) dec(db[x]); for (int h = 0; h < f; h++) { int c = cl[h]; dec(da[c]); if (db[c] != da[c]) dec(db[c]); } for (int k = 0; k < ng; k++) use[lg[k]]++; }
    const bool up = rng.unif() < pup1 * C.chUp; if (f < 1 || (f < C.chMin && !up) || nfre < 12) return false; nHv++; const int lim = up ? 1 : 0;
    for (int k = 0; k < f; k++) mk[cl[k]] = 1; mk[x] = 1; buildK(x); buildFilter(); u64 t1 = ts(); tcF += t1 - t0; enumHits(X); tcE += ts() - t1; int nh = hits.size(); nHit += nh;
    Plan bp; int bE = 99, ties = 0; u16 bsx[6], bsy[6], bsw[6]; int bns = 0;
    auto offer = [&](Plan& p) { nPlan++; u16 sx[6], sy[6], sw[6]; int ns = 0, g = 0; alignas(64) u64 aw[8]; __m512i w = _mm512_setzero_si512(); for (int q = 0; q < p.n; q++) for (int s : {(int)p.a[q], (int)p.b[q]}) if (s < NS) w = _mm512_or_si512(w, _mm512_load_si512(anc[s])); _mm512_store_si512(aw, w); for (int q = 0; q < p.n; q++) for (int s : {(int)p.a[q], (int)p.b[q]}) if (s < NS) aw[s >> 6] |= 1ull << (s & 63);
        for (int q = 0; q < p.n; q++) { int k0 = ns; g += sideOf(p.v[q], aw, p.a[q], p.b[q], x, sx, sy, ns); for (int k = k0; k < ns; k++) sw[k] = q; } int E = p.n - f - g; if (E < bE) bE = E, ties = 0; if (E > bE || rng.below(++ties)) return; bp = p; bns = ns; for (int k = 0; k < ns; k++) bsx[k] = sx[k], bsy[k] = sy[k], bsw[k] = sw[k]; };
    auto two = [&](u64 w1, int a1, int b1, u64 w2, int a2, int b2, int xa, int xb) { if (!w1 || !w2 || w1 > L || w2 > L || w1 == w2 || w1 == X || w2 == X) return; int i, j, p2; find(w2, i, j, p2); if (p2) return; Plan p; p.n = 2; p.v[0] = w1; p.v[1] = w2; p.a[0] = a1; p.b[0] = b1; p.a[1] = a2; p.b[1] = b2; p.xa = xa; p.xb = xb; offer(p); };
    auto oneP = [&](u64 w, int a, int b, int xb) { if (!w || w > L || w == X) return; int i, j, ps; find(w, i, j, ps); if (ps) return; Plan p; p.n = 1; p.v[0] = w; p.a[0] = a; p.b[0] = b; p.xa = N1; p.xb = xb; offer(p); };
    int tries = nh; if (nh > C.chTry) { for (int k = 0; k < C.chTry; k++) swap(hits[k], hits[k + rng.below(nh - k)]); tries = C.chTry; }
    for (int st = 0; st < tries; st++) { Hit h = hits[st]; int i, j, ps, fd = find(h.z, i, j, ps); if (!fd) continue; const int64_t x0 = X;
        if (h.t <= 3) { int s1 = ks[h.i], s2 = ks[h.j]; int64_t a = kv[h.i], b = kv[h.j]; int sa = (h.t == 0 || h.t == 2) ? 1 : -1, sb = (h.t == 0 || h.t == 3) ? 1 : -1; u64 wa = ab(x0 - sa * a), wb = ab(x0 - sb * b);   // X = wa +- a, wa = z +- b
            if (fd == 1) { u32 r = rng.below(3); if (r == 0) oneP(wa, ps, s2, s1); else if (r == 1) oneP(wb, ps, s1, s2); else oneP(ab(sa * a + sb * b), s1, s2, ps); continue; }
            u32 r = rng.below(3); if (r == 0) two(h.z, i, j, wa, N1, s2, N2, s1); else if (r == 1) two(h.z, i, j, wb, N1, s1, N2, s2); else two(h.z, i, j, ab(sa * a + sb * b), s1, s2, N1, N2);
            if (val[i] + val[j] == h.z || val[i] - val[j] == h.z) { int64_t sz = (x0 - sa * a - sb * b) >= 0 ? 1 : -1, ti = sz * (int64_t)val[i], tj = sz * (val[i] + val[j] == h.z ? (int64_t)val[j] : -(int64_t)val[j]); struct Tt { int64_t v; int s; } t[4] = {{sa * a, s1}, {sb * b, s2}, {ti, i}, {tj, j}}; for (int k = 3; k > 0; k--) swap(t[k], t[rng.below(k + 1)]);
                u64 w1 = ab(t[0].v + t[1].v); int i2, j2, p2; if (w1 && w1 <= L) { int f1 = find(w1, i2, j2, p2); if (rng.next() & 1) { u64 w2 = ab(t[0].v + t[1].v + t[2].v); if (f1 == 1) oneP(w2, p2, t[2].s, t[3].s); else if (!p2) two(w1, t[0].s, t[1].s, w2, N1, t[2].s, N2, t[3].s); } else { u64 w2 = ab(t[2].v + t[3].v); if (f1 == 1) oneP(w2, t[2].s, t[3].s, p2); else if (!p2) two(w1, t[0].s, t[1].s, w2, t[2].s, t[3].s, N1, N2); } } }
        } else if (h.t <= 7) { int s1 = ks[h.i], s2 = ks[h.j]; u64 a = kv[h.i], b = kv[h.j], p = h.t <= 5 ? a * b : a / b; int i2, j2, p2, f1 = find(p, i2, j2, p2); if (f1 == 1) { if (fd == 2) oneP(h.z, i, j, p2); continue; } if (p2) continue; if (fd == 1) { oneP(p, s1, s2, ps); continue; }
            bool add = val[i] + val[j] == h.z || val[i] - val[j] == h.z; u32 r = add ? rng.below(3) : 0; if (r == 0) two(p, s1, s2, h.z, i, j, N1, N2); else { int o = r == 1 ? i : j, e = r == 1 ? j : i; u64 v1 = val[o]; u64 c2[2] = {X + v1, ab(x0 - (int64_t)v1)}; for (u64 w2 : c2) if (w2 && w2 <= L && (w2 == p + val[e] || w2 == ab((int64_t)p - (int64_t)val[e]))) { two(p, s1, s2, w2, N1, e, N2, o); break; } }
        } else if (h.t == 9) { int i2, j2, p2, f2 = find(h.w2, i2, j2, p2); if (!f2) continue; if (fd == 1 && f2 == 2) oneP(h.w2, i2, j2, ps); else if (fd == 2 && f2 == 1) oneP(h.z, i, j, p2); else if (fd == 2 && f2 == 2) two(h.z, i, j, h.w2, i2, j2, N1, N2);
        } else { const bool dbl = h.i >= 1000; const int y = dbl ? 0 : ks[h.i]; if (h.t == 12) { if (fd == 2) oneP(h.z, i, j, dbl ? N1 : y); continue; } const int e = h.j == 1000 ? N1 : ks[h.j]; if (fd == 1) oneP(h.w2, ps, e == N1 ? ps : e, dbl ? N1 : y); else two(h.z, i, j, h.w2, N1, e, N2, dbl ? N2 : y); } }
    for (int k = 0; k < np; k++) mk[pid[k]] = 0; bool ok = false;
    if (bE <= lim) { na = nw = 0; int ws[2]; bool bad = false; for (int q = 0; q < bp.n; q++) { int w = fre[--nfre]; val[w] = bp.v[q]; vd[w] = (double)bp.v[q]; flg[w] = 0; ws[q] = w; auto cv2 = [&](int s) { return s == N1 ? ws[0] : s; }; A[na++] = {(u16)w, (u16)cv2(bp.a[q]), (u16)cv2(bp.b[q])}; }
        auto cx = [&](int s) { return s == N1 ? ws[0] : s == N2 ? ws[1] : s; }; W[nw++] = {(u16)x, (u16)cx(bp.xa), (u16)cx(bp.xb)}; for (int k = 0; k < bns; k++) W[nw++] = {bsx[k], (u16)ws[bsw[k]], bsy[k]}; (void)bad;
        int dE = simulate(); if (dE > lim) undo(); else { ok = commit(dE); if (ok) { nChOk++; if (dE < 0) nChGain -= dE; } } if (!ok) for (int q = bp.n - 1; q >= 0; q--) fre[nfre++] = ws[q]; }
    return ok;
}
