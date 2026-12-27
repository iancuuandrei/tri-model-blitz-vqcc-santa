// included inside struct Eng: re-derive a value x whose private cone has c members through at most two new values.
// All plans  x = (w1 o e) o y  and  x = w1 o w2  with w1 (w2) produced by one pair of the kept values K are enumerated through the
// exact 64-bit-per-bucket filter; every plan is priced together with what its new values free elsewhere ("side gain").
static constexpr int N1 = 600, N2 = 601;
struct Plan { int n = 0; u64 v[2]; u16 a[2], b[2]; u16 xa, xb; };
struct Hit { u8 t; u16 i, j; u64 z; };                   // t: kind, i j: indices into K, z: value to be found
alignas(64) u64 kv[NS + 16], kh[NS + 16], cv[3][NS + 16]; alignas(64) double kd[NS + 16], ki[NS + 16]; u16 ks[NS + 16], ci[3][NS + 16]; int nk = 0, nc3[3]; vector<Hit> hits; u64 nCh = 0, nChHit = 0, nChPlan = 0, nChOk = 0, nChGain = 0, tcCh = 0; int cPx = 0;
static constexpr int HCAP = 3000;
inline __mmask8 flt(__m512i H) const {                   // filter test for 8 raw hashes z*HK (sign of z irrelevant)
    H = _mm512_slli_epi64(_mm512_abs_epi64(H), 1); __m512i ix = _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srli_epi64(H, 32), _mm512_set1_epi64(B)), 32); __m512i w = _mm512_i64gather_epi64(ix, fw, 8);
    return _mm512_test_epi64_mask(_mm512_rorv_epi64(w, _mm512_srli_epi64(H, 26)), _mm512_set1_epi64(1));
}
inline bool flt1(u64 z) const { u64 h = hsh(z); return fw[((h >> 32) * (u64)B) >> 32] >> ((h >> 26) & 63) & 1; }
// look z up: slot of an active kept value (returns 1), derivable from a kept pair (returns 2, random pair), else 0; ps = pool slot of z if any
int find(u64 z, int& i0, int& j0, int& ps) {
    u32 bi = bucketOf(z); u32 fp = (u32)hsh(z) & 0xFFF00000u; const __m512i F = _mm512_set1_epi32(fp), M = _mm512_set1_epi32(0xFFF00000); int c = 0; ps = 0; bool act = false;
    while (true) { const u32* bk = tb + 16 * (size_t)bi; __m512i X = _mm512_load_si512(bk); u32 m = _mm512_mask_cmpeq_epi32_mask(_mm512_test_epi32_mask(X, X), _mm512_and_si512(X, M), F);
        while (m) { int l = __builtin_ctz(m); m &= m - 1; u32 q = bk[l]; int i = (q >> 9) & 511, j = q & 511, op = (q >> 18) & 3; if (i == j && op == 1) { if (val[i] == z) { ps = i; act = flg[i] & FA; } continue; }
            if (!(flg[i] & flg[j] & FA) || mk[i] || mk[j] || pos[i] >= cPx || pos[j] >= cPx || !chk(op, i, j, z)) continue; if (rng.below(++c) == 0) { i0 = i; j0 = j; } }
        if (_mm512_testn_epi32_mask(X, X) || !nxt[bi]) break; bi = nxt[bi]; }
    if (act) return (!mk[ps] && pos[ps] < cPx) ? 1 : 0; return c ? 2 : 0;
}
int sideOf(u64 z, int tw, int i0, int j0, int x, u16* sx, u16* sy, int& ns) {   // values freed elsewhere when z becomes available after time tw
    u32 bi = bucketOf(z); u32 fp = (u32)hsh(z) & 0xFFF00000u; const __m512i F = _mm512_set1_epi32(fp), M = _mm512_set1_epi32(0xFFF00000); int g = 0;
    while (true) { const u32* bk = tb + 16 * (size_t)bi; __m512i X = _mm512_load_si512(bk); u32 m = _mm512_mask_cmpeq_epi32_mask(_mm512_test_epi32_mask(X, X), _mm512_and_si512(X, M), F);
        while (m) { int l = __builtin_ctz(m); m &= m - 1; u32 q = bk[l]; int i = (q >> 9) & 511, j = q & 511, op = (q >> 18) & 3; if (i == j || (i == i0 && j == j0)) continue; if (!(flg[i] & flg[j] & FA) || mk[i] || mk[j]) continue; int u = i, y = j; if (pos[u] < pos[y]) swap(u, y);
            if (u == x || !cone[u] || pos[u] <= tw || !pos[u] || !chk(op, i, j, z)) continue; bool dup = false; for (int k = 0; k < ns; k++) dup |= sx[k] == u; if (dup || ns >= 6) continue; sx[ns] = u; sy[ns++] = y; g += cone[u]; }
        if (_mm512_testn_epi32_mask(X, X) || !nxt[bi]) break; bi = nxt[bi]; } return g;
}
void buildK(int x) {                                     // kept values available before x, ascending
    cPx = pos[x]; nk = 0; static thread_local pair<u64, u16> t[NS]; for (int s : starts) t[nk++] = {val[s], (u16)s}; for (int q = 1; q < cPx; q++) { int c = ord[q]; if (!mk[c]) t[nk++] = {val[c], (u16)c}; } sort(t, t + nk);
    nc3[0] = nc3[1] = nc3[2] = 0; for (int k = 0; k < nk; k++) { kv[k] = t[k].first; ks[k] = t[k].second; kh[k] = kv[k] * HK; kd[k] = (double)kv[k]; ki[k] = 1.0 / kd[k]; int c = kv[k] % 3; cv[c][nc3[c]] = kh[k]; ci[c][nc3[c]++] = k; }
    for (int k = nk; k < nk + 8; k++) { kv[k] = 0; kh[k] = 0; kd[k] = 1; ki[k] = 0; } for (int c = 0; c < 3; c++) for (int k = 0; k < 8; k++) cv[c][nc3[c] + k] = 0;
}
template <class F> static inline void bits(u32 m, F&& f) { while (m) { f(__builtin_ctz(m)); m &= m - 1; } }
inline void hit(int t, int i, int j, u64 z) { if (z && z <= L && hits.size() < HCAP) hits.push_back({(u8)t, (u16)i, (u16)j, z}); }
void enumHits(u64 X) {
    hits.clear(); const u64 HX0 = X * HK; const __m512i HX = _mm512_set1_epi64(HX0); auto ab = [](int64_t v) { return (u64)(v < 0 ? -v : v); };
    int c0 = rng.below(3); for (int cc = 0; cc < 3; cc++) { int cl = (c0 + cc) % 3, m = nc3[cl]; if (!m) continue; const u64* h = cv[cl]; const u16* id = ci[cl]; int i0 = rng.below(m);
        for (int ii = 0; ii < m && hits.size() < HCAP; ii++) { int i = ii + i0 < m ? ii + i0 : ii + i0 - m; const __m512i hm = _mm512_sub_epi64(HX, _mm512_set1_epi64(h[i])), hp = _mm512_add_epi64(HX, _mm512_set1_epi64(h[i])); int64_t xi = kv[id[i]];
            for (int j = i; j < m; j += 8) { __mmask8 t = j + 8 <= m ? 0xff : (1u << (m - j)) - 1, t1 = j == i ? t & 0xfe : t; __m512i hj = _mm512_loadu_si512(h + j);
                __mmask8 a = flt(_mm512_sub_epi64(hm, hj)) & t, b = flt(_mm512_add_epi64(hp, hj)) & t, c = flt(_mm512_add_epi64(hm, hj)) & t1, d = flt(_mm512_sub_epi64(hp, hj)) & t1; if (!(a | b | c | d)) continue;
                bits(a, [&](int l) { hit(0, id[i], id[j + l], ab((int64_t)X - xi - (int64_t)kv[id[j + l]])); }); bits(b, [&](int l) { hit(1, id[i], id[j + l], X + xi + kv[id[j + l]]); });
                bits(c, [&](int l) { hit(2, id[i], id[j + l], ab((int64_t)X - xi + (int64_t)kv[id[j + l]])); }); bits(d, [&](int l) { hit(3, id[i], id[j + l], ab((int64_t)X + xi - (int64_t)kv[id[j + l]])); }); } } }
    // products: X = +-p + z with z in S1
    { int jp = nk; for (int i = 0; i < nk && hits.size() < HCAP; i++) { u64 a = kv[i]; if (a < 2) continue; u64 La = L / a; while (jp > 0 && kv[jp - 1] > La) jp--; if (jp <= i) break; const __m512i A = _mm512_set1_epi64(a);
        for (int j = i; j < jp; j += 8) { __mmask8 t = j + 8 <= jp ? 0xff : (1u << (jp - j)) - 1; __m512i hp = _mm512_mullo_epi64(_mm512_loadu_si512(kh + j), A); __mmask8 p = flt(_mm512_add_epi64(HX, hp)) & t, q = flt(_mm512_sub_epi64(HX, hp)) & t; if (p) bits(p, [&](int l) { hit(4, i, j + l, X + a * kv[j + l]); }); if (q) bits(q, [&](int l) { hit(5, i, j + l, ab((int64_t)X - (int64_t)(a * kv[j + l]))); }); } } }
    auto maybeInt = [](__m512d q) { return _mm512_cmp_pd_mask(_mm512_abs_pd(_mm512_sub_pd(q, _mm512_roundscale_pd(q, 0))), _mm512_set1_pd(2e-7), _CMP_LT_OQ); };
    // quotients of kept values
    for (int i = 0; i < nk && hits.size() < HCAP; i++) { u64 b = kv[i]; if (b < 2) continue; const __m512d I = _mm512_set1_pd(ki[i]); for (int j = i + 1; j < nk; j += 8) { __mmask8 t = j + 8 <= nk ? 0xff : (1u << (nk - j)) - 1; __mmask8 m = maybeInt(_mm512_mul_pd(_mm512_loadu_pd(kd + j), I)) & t; if (m) bits(m, [&](int l) { u64 a = kv[j + l]; if (a % b) return; u64 q = a / b; if (q < 2) return; if (flt1(X + q)) hit(6, j + l, i, X + q); u64 z = ab((int64_t)X - (int64_t)q); if (z && flt1(z)) hit(7, j + l, i, z); }); } }
    // multiplicative outer step, any inner step
    for (int k = 0; k < nk && hits.size() < HCAP; k++) { u64 y = kv[k]; if (y < 2) continue; u64 w2s[2]; int nw2 = 0; if (X % y == 0 && X / y > 1) w2s[nw2++] = X / y; if (y > X && X > 1 && y % X == 0) w2s[nw2++] = y / X; if ((u128)X * y <= L && X > 1) w2s[nw2++ ? 1 : 0] = X * y; if (nw2 > 2) nw2 = 2;
        for (int r = 0; r < nw2; r++) { u64 w2 = w2s[r]; if (w2 < 2) continue; const __m512i H2 = _mm512_set1_epi64(w2 * HK); if (flt1(w2)) hit(12, k, 0, w2);
            for (int j = 0; j < nk; j += 8) { __mmask8 t = j + 8 <= nk ? 0xff : (1u << (nk - j)) - 1; __m512i hj = _mm512_load_si512(kh + j); __mmask8 a = flt(_mm512_sub_epi64(H2, hj)) & t, b = flt(_mm512_add_epi64(H2, hj)) & t; if (a) bits(a, [&](int l) { hit2(8, k, j + l, ab((int64_t)w2 - (int64_t)kv[j + l]), w2); }); if (b) bits(b, [&](int l) { hit2(8, k, j + l, w2 + kv[j + l], w2); }); }
            innerMul(w2, k, maybeInt); } }
    // additive outer step, multiplicative inner step
    for (int k = 0; k < nk && hits.size() < HCAP; k++) { u64 y = kv[k]; if (X + y <= L) innerMul(X + y, k, maybeInt); if (X != y) innerMul(X > y ? X - y : y - X, k, maybeInt); }
}
vector<u64> hw2;
inline void hit2(int t, int k, int j, u64 z, u64 w2) { if (z && z <= L && hits.size() < HCAP) { hits.push_back({(u8)t, (u16)k, (u16)j, z}); if (hw2.size() < hits.size()) hw2.resize(HCAP + 8); hw2[hits.size() - 1] = w2; } }
template <class MI> inline void innerMul(u64 w2, int k, MI& maybeInt) {   // w1 = w2/e, w2*e, e/w2
    if (w2 < 2) return; const __m512d W = _mm512_set1_pd((double)w2); for (int j = 0; j < nk && kv[j] <= w2; j += 8) { __mmask8 t = j + 8 <= nk ? 0xff : (1u << (nk - j)) - 1; __mmask8 m = maybeInt(_mm512_mul_pd(W, _mm512_load_pd(ki + j))) & t; if (m) bits(m, [&](int l) { u64 e = kv[j + l]; if (e > 1 && w2 % e == 0 && w2 / e > 1 && flt1(w2 / e)) hit2(8, k, j + l, w2 / e, w2); }); }
    if (kv[nk - 1] >= 2 * w2) { u64 Lw = L / w2; for (int j = 0; j < nk; j++) { u64 e = kv[j]; if (e < 2) continue; if (e <= Lw && flt1(w2 * e)) hit2(8, k, j, w2 * e, w2); if (e >= 2 * w2 && e % w2 == 0 && flt1(e / w2)) hit2(8, k, j, e / w2, w2); if (e > Lw && e < 2 * w2) continue; } }
    else { u64 Lw = L / w2; for (int j = 0; j < nk && kv[j] <= Lw; j++) if (kv[j] > 1 && flt1(w2 * kv[j])) hit2(8, k, j, w2 * kv[j], w2); }
}
bool chainMove(int x) {
    u64 t0 = ts(); nCh++; const int c = cone[x]; const u64 X = val[x]; int ml[NS], nm = 0; mk[x] = 1; ml[nm++] = x; for (int q = pos[x] - 1; q >= 1 && nm <= c; q--) { int z = ord[q]; if (dom[z] && mk[dom[z]] && !(flg[z] & FT)) { mk[z] = 1; ml[nm++] = z; } }
    buildK(x); enumHits(X); int nh = hits.size(); nChHit += nh; Plan bp; int bE = 99, ties = 0; u16 bsx[6], bsy[6], bsw[6]; int bns = 0; const bool up = C.chUp > 0 && rng.unif() < pup[1] * C.chUp; const int lim = up ? 1 : 0; int tries = min(nh, C.chTry), st = nh ? rng.below(nh) : 0, stp = 1; if (nh > tries) { do stp = 1 + rng.below(nh - 1); while (gcd(stp, nh) != 1); }
    auto offer = [&](Plan& p, int* tw) { nChPlan++; u16 sx[6], sy[6], sw[6]; int ns = 0, g = 0; for (int q = 0; q < p.n; q++) { int k0 = ns; g += sideOf(p.v[q], tw[q], p.a[q], p.b[q], x, sx, sy, ns); for (int k = k0; k < ns; k++) sw[k] = q; } int E = p.n - c - g; if (E < bE) bE = E, ties = 0; if (E > bE || rng.below(++ties)) return; bp = p; bns = ns; for (int k = 0; k < ns; k++) bsx[k] = sx[k], bsy[k] = sy[k], bsw[k] = sw[k]; };
    auto two = [&](u64 w1, int a1, int b1, u64 w2, int a2, int b2, int xa, int xb) {   // both new
        if (!w1 || !w2 || w1 > L || w2 > L || w1 == w2 || w1 == X || w2 == X) return; int i, j, p1, p2; int f2 = find(w2, i, j, p2); if (f2 == 1) { return; } if (p2 && (flg[p2] & FA)) return; (void)p1; Plan p; p.n = 2; p.v[0] = w1; p.v[1] = w2; p.a[0] = a1; p.b[0] = b1; p.a[1] = a2; p.b[1] = b2; p.xa = xa; p.xb = xb; int tw[2] = {max(pos[a1], pos[b1]), 0}; tw[1] = max(a2 == N1 ? tw[0] : pos[a2], b2 == N1 ? tw[0] : pos[b2]); offer(p, tw); };
    auto oneP = [&](u64 w, int a, int b, int y) { if (!w || w > L || w == X) return; Plan p; p.n = 1; p.v[0] = w; p.a[0] = a; p.b[0] = b; p.xa = N1; p.xb = y; int tw[1] = {max(pos[a], pos[b])}; int i, j, ps; int f = find(w, i, j, ps); if (f == 1 || (ps && (flg[ps] & FA))) return; offer(p, tw); };
    auto A = [](int64_t v) { return (u64)(v < 0 ? -v : v); };
    for (int q = 0; q < tries; q++, st = (st + stp) % max(1, nh)) { Hit h = hits[st]; u64 w2h = h.t == 8 ? hw2[st] : 0; int i, j, ps, f = find(h.z, i, j, ps); if (!f) continue; if (f == 2 && ps && (flg[ps] & FA)) continue; int s1 = ks[h.i], s2 = ks[h.j]; int64_t a = kv[h.i], b = kv[h.j], x0 = X;
        if (h.t <= 3) { // X = z +- a +- b (signs up to a global sign of z)
            int sa = (h.t == 0 || h.t == 2) ? 1 : -1, sb = (h.t == 0 || h.t == 3) ? 1 : -1; u64 wa = A(x0 - sa * a), wb = A(x0 - sb * b);   // x = wa +- a, wa = z +- b
            if (f == 1) { if (rng.below(2)) oneP(wa, ps, s2, s1); else oneP(wb, ps, s1, s2); continue; }
            if (pos[i] < 0) continue; u32 r = rng.below(3); if (r == 0) two(h.z, i, j, wa, N1, s2, N2, s1); else if (r == 1) two(h.z, i, j, wb, N1, s1, N2, s2); else { u64 w = A(sa * a + sb * b); two(h.z, i, j, w, s1, s2, N1, N2); }
            // regrouping of an additive z = i +- j
            if (val[i] + val[j] == h.z || val[i] - val[j] == h.z) { int64_t sz = (x0 - sa * a - sb * b) >= 0 ? 1 : -1, ti = sz * (int64_t)val[i], tj = sz * (val[i] + val[j] == h.z ? (int64_t)val[j] : -(int64_t)val[j]); struct T { int64_t v; int s; } t[4] = {{sa * a, s1}, {sb * b, s2}, {ti, i}, {tj, j}}; for (int k = 3; k > 0; k--) swap(t[k], t[rng.below(k + 1)]); u64 w1 = A(t[0].v + t[1].v), w2 = A(t[0].v + t[1].v + t[2].v); int i2, j2, p2; if (w1 && w1 <= L) { int f1 = find(w1, i2, j2, p2); if (f1 == 1) oneP(w2, p2, t[2].s, t[3].s); else if (!(p2 && (flg[p2] & FA))) two(w1, t[0].s, t[1].s, w2, N1, t[2].s, N2, t[3].s); } }
        } else if (h.t <= 7) { u64 p = h.t <= 5 ? (u64)a * b : (u64)a / b; int i2, j2, p2; int f1 = find(p, i2, j2, p2); if (f1 == 1) { if (f == 1) continue; oneP(h.z, i, j, p2); continue; } if (p2 && (flg[p2] & FA)) continue; if (f == 1) { oneP(p, s1, s2, ps); continue; }
            bool add = val[i] + val[j] == h.z || val[i] - val[j] == h.z; u32 r = add ? rng.below(3) : 0; if (r == 0) two(p, s1, s2, h.z, i, j, N1, N2); else { int o = r == 1 ? i : j, e = r == 1 ? j : i; u64 v1 = val[o]; u64 c2[2] = {X + v1, A(x0 - (int64_t)v1)}; for (u64 w2 : c2) if (w2 && w2 <= L && (w2 == p + val[e] || w2 == A((int64_t)p - (int64_t)val[e]))) { two(p, s1, s2, w2, N1, e, N2, o); break; } }
        } else if (h.t == 12) { if (f == 2) oneP(h.z, i, j, s1); }
        else { if (f == 1) oneP(w2h, ps, s2, s1); else two(h.z, i, j, w2h, N1, s2, N2, s1); } }
    for (int k = 0; k < nm; k++) mk[ml[k]] = 0; bool ok = false;
    if (bE <= lim && fre.size() >= 12) { na = nw = 0; int nsl = 0, sl[2], ws[2]; int ips[2] = {pos[x], pos[x]}; for (int k = 0; k < bns; k++) ips[bsw[k]] = min<int>(ips[bsw[k]], pos[bsx[k]]); if (bp.n == 2 && (bp.a[1] == N1 || bp.b[1] == N1)) ips[0] = min(ips[0], ips[1]);
        for (int q = 0; q < bp.n; q++) { int w = slotOf(bp.v[q]); if (!w) { w = fre.back(); fre.pop_back(); sl[nsl++] = w; val[w] = bp.v[q]; vd[w] = (double)bp.v[q]; flg[w] = 0; da[w] = db[w] = 0; pos[w] = INF; } ws[q] = w; auto cv2 = [&](int s) { return s == N1 ? ws[0] : s; }; A_push(w, cv2(bp.a[q]), cv2(bp.b[q]), ips[q]); }
        auto cx = [&](int s) { return s == N1 ? ws[0] : s == N2 ? ws[1] : s; }; W[nw++] = {x, cx(bp.xa), cx(bp.xb)}; for (int k = 0; k < bns; k++) { W[nw++] = {bsx[k], ws[bsw[k]], bsy[k]}; }
        int dE = simulate(); if (nlFull() || dE > lim) { undo(); } else { ok = finish(dE); if (ok) { nChOk++; if (dE < 0) nChGain++; } } if (!ok) for (int k = nsl - 1; k >= 0; k--) { flg[sl[k]] = 0; fre.push_back(sl[k]); } }
    tcCh += ts() - t0; return ok;
}
void A_push(int g, int a, int b, int ip) { A[na++] = {g, a, b, ip}; }
u16 chL[NS]; int nChL = 0;
void listChains() { nChL = 0; for (int q = 1; q <= n; q++) { int x = ord[q]; if (cone[x] >= C.chMin) chL[nChL++] = x; } }
