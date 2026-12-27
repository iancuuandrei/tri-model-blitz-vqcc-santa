// included inside struct Eng: exact redundancy test over ALL derivations (closure semantics) with 512-bit dominator sets.
// Dom[x] = {x} u  AND over derivations (a,b) of (Dom[a] | Dom[b]);  a value outside every target's Dom is redundant.
alignas(64) __m512i Dm[NS]; u16 spA[NS * 24], spB[NS * 24]; int spS[NS], spE[NS]; u64 nXp = 0, nXr = 0, tcX = 0, nXfail = 0;
void supports() {                                        // all active derivations of every active value
    int m = 0; for (int q = 1; q <= n; q++) { int x = ord[q]; const u64 X = val[x]; u32 bi = bucketOf(X); const u32 fp = (u32)hsh(X) & 0xFFF00000u; const __m512i F = _mm512_set1_epi32(fp), M = _mm512_set1_epi32(0xFFF00000); spS[x] = m; if (q + 8 <= n) _mm_prefetch((const char*)(tb + 16 * (size_t)bucketOf(val[ord[q + 8]])), _MM_HINT_T0);
        while (true) { const u32* bk = tb + 16 * (size_t)bi; __m512i Z = _mm512_load_si512(bk); u32 z = _mm512_mask_cmpeq_epi32_mask(_mm512_test_epi32_mask(Z, Z), _mm512_and_si512(Z, M), F);
            while (z) { int l = __builtin_ctz(z); z &= z - 1; u32 e = bk[l]; int i = (e >> 9) & 511, j = e & 511, op = (e >> 18) & 3; if (i == j && op == 1) continue; if (!(flg[i] & flg[j] & FA) || !chk(op, i, j, X)) continue; if (m - spS[x] < 24) { spA[m] = i; spB[m++] = j; } }
            if (_mm512_testn_epi32_mask(Z, Z) || !nxt[bi]) break; bi = nxt[bi]; }
        spE[x] = m; }
}
// returns number of removed values
int exactPrune() {
    u64 t0 = ts(); nXp++; int removed = 0; supports(); static thread_local __m512i bit[NS]; static thread_local bool init = false; if (!init) { for (int s = 0; s < NS; s++) { alignas(64) u64 w[8] = {}; w[s >> 6] = 1ull << (s & 63); bit[s] = _mm512_load_si512(w); } init = true; }
    const __m512i all = _mm512_set1_epi64(-1);
    while (true) {
        for (int s : starts) Dm[s] = _mm512_setzero_si512(); for (int q = 1; q <= n; q++) Dm[ord[q]] = all;
        for (int pass = 0; pass < 12; pass++) { __mmask8 ch = 0; for (int q = 1; q <= n; q++) { int x = ord[q]; __m512i D = Dm[x]; const __m512i old = D; for (int k = spS[x]; k < spE[x]; k++) D = _mm512_and_si512(D, _mm512_or_si512(Dm[spA[k]], Dm[spB[k]])); D = _mm512_or_si512(D, bit[x]); ch |= _mm512_cmpneq_epi64_mask(D, old); Dm[x] = D; } if (!ch) break; }
        __m512i need = _mm512_setzero_si512(); for (int q = 1; q <= n; q++) { int x = ord[q]; if (flg[x] & FT) need = _mm512_or_si512(need, Dm[x]); }
        alignas(64) u64 nd[8]; _mm512_store_si512(nd, need); int c = 0, u = 0; for (int q = 1; q <= n; q++) { int x = ord[q]; if (!(nd[x >> 6] >> (x & 63) & 1) && rng.below(++c) == 0) u = x; }
        if (!c) break; if (!dropValue(u)) { nXfail++; break; } removed++; nXr++;
        for (int q = 1; q <= n; q++) { int x = ord[q], m = spS[x]; for (int k = spS[x]; k < spE[x]; k++) if ((flg[spA[k]] & FA) && (flg[spB[k]] & FA)) { spA[m] = spA[k]; spB[m++] = spB[k]; } spE[x] = m; }
    }
    tcX += ts() - t0; return removed;
}
// remove a redundant value: keep the old order as far as possible, switch derivations where needed
bool dropValue(int u) {
    u16 no[NS + 4], na_[NS], nb_[NS], pend[NS]; int m = 0, np_ = 0; bool in[NS] = {}; for (int s : starts) in[s] = true;
    auto tryIt = [&](int x) { if (in[da[x]] && in[db[x]] && da[x] != u && db[x] != u) { na_[x] = da[x]; nb_[x] = db[x]; return true; } for (int k = spS[x]; k < spE[x]; k++) if (in[spA[k]] && in[spB[k]]) { na_[x] = spA[k]; nb_[x] = spB[k]; return true; } return false; };
    for (int q = 1; q <= n; q++) { int x = ord[q]; if (x == u) continue; if (!tryIt(x)) { pend[np_++] = x; continue; } in[x] = true; no[++m] = x; bool again = np_ > 0; while (again) { again = false; for (int k = 0; k < np_; k++) if (tryIt(pend[k])) { int y = pend[k]; in[y] = true; no[++m] = y; for (int h = k; h + 1 < np_; h++) pend[h] = pend[h + 1]; np_--; again = np_ > 0; break; } } }
    if (np_) return false; u16 sa[NS], sb[NS]; for (int q = 1; q <= m; q++) { int x = no[q]; sa[q] = da[x]; sb[q] = db[x]; da[x] = na_[x]; db[x] = nb_[x]; }
    int ov = over; if (C.wall) { ov = pressure(no, m); double d = -1 + C.lam * (ov - over); if (d > 0 && rng.unif() >= exp(-d / T)) { for (int q = 1; q <= m; q++) { int x = no[q]; da[x] = sa[q]; db[x] = sb[q]; } return false; } }
    over = ov; flg[u] &= ~FA; pos[u] = INF; gl[ng++] = u; n = m; for (int q = 1; q <= n; q++) { ord[q] = no[q]; pos[no[q]] = q; use[no[q]] = 0; } for (int q = 1; q <= n; q++) { int x = ord[q]; if (!(flg[da[x]] & FS)) use[da[x]]++; if (db[x] != da[x] && !(flg[db[x]] & FS)) use[db[x]]++; }
    // values that lost their last chosen use are still wanted (closure needs them); re-link happens in later moves
    for (int q = n; q >= 1; q--) { int x = ord[q]; if (use[x] || (flg[x] & FT)) continue; { int a = da[x], b = db[x]; if (!(flg[a] & FS)) use[a]--; if (b != a && !(flg[b] & FS)) use[b]--; } flg[x] &= ~FA; pos[x] = INF; gl[ng++] = x; for (int h = q; h < n; h++) { ord[h] = ord[h + 1]; } n--; }
    for (int q = 1; q <= n; q++) pos[ord[q]] = q; if (C.wall) over = pressure(ord, n); trimGhosts(); refresh(); if (n < bestN && over == 0 && (!C.wall || maxLive <= R)) save(); return true;
}
