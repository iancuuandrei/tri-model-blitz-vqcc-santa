// included inside struct Eng2: exact redundancy over ALL derivations (closure semantics) with 512-bit dominator sets.
alignas(64) u64 Dm[NS][8]; u16 spA[NS * 24], spB[NS * 24]; int spS[NS], spE[NS]; u64 nXp = 0, nXr = 0, tcX = 0, nXfail = 0;
void supports() {
    int m = 0; for (int q = 1; q <= n; q++) { int x = ord[q]; const u64 X = val[x]; u32 bi = bucketOf(X); const u32 fp = (u32)hsh(X) & 0xFFF00000u; const __m512i F = _mm512_set1_epi32(fp), M = _mm512_set1_epi32(0xFFF00000); spS[x] = m; if (q + 8 <= n) _mm_prefetch((const char*)(tb + 16 * (size_t)bucketOf(val[ord[q + 8]])), _MM_HINT_T0);
        while (true) { const u32* bk = tb + 16 * (size_t)bi; __m512i Z = _mm512_load_si512(bk); u32 z = _mm512_mask_cmpeq_epi32_mask(_mm512_test_epi32_mask(Z, Z), _mm512_and_si512(Z, M), F);
            while (z) { int l = __builtin_ctz(z); z &= z - 1; u32 e = bk[l]; int i = (e >> 9) & 511, j = e & 511, op = (e >> 18) & 3; if (i == j && op == 1) continue; if (!chk(op, i, j, X)) continue; if (m - spS[x] < 24) { spA[m] = i; spB[m++] = j; } }
            if (_mm512_testn_epi32_mask(Z, Z) || !nxt[bi]) break; bi = nxt[bi]; }
        spE[x] = m; }
}
int exactPrune() {                                      // removes closure-redundant values; returns their number
    u64 t0 = ts(); nXp++; int removed = 0; const __m512i all = _mm512_set1_epi64(-1); supports();
    while (true) {
        for (int s : starts) _mm512_store_si512(Dm[s], _mm512_setzero_si512()); for (int q = 1; q <= n; q++) _mm512_store_si512(Dm[ord[q]], all);
        for (int pass = 0; pass < 12; pass++) { __mmask8 ch = 0; for (int q = 1; q <= n; q++) { int x = ord[q]; __m512i D = _mm512_load_si512(Dm[x]); const __m512i old = D; for (int k = spS[x]; k < spE[x]; k++) D = _mm512_and_si512(D, _mm512_or_si512(_mm512_load_si512(Dm[spA[k]]), _mm512_load_si512(Dm[spB[k]]))); D = _mm512_or_si512(D, _mm512_maskz_set1_epi64((__mmask8)(1u << (x >> 6)), 1ull << (x & 63))); ch |= _mm512_cmpneq_epi64_mask(D, old); _mm512_store_si512(Dm[x], D); } if (!ch) break; }
        __m512i need = _mm512_setzero_si512(); for (int q = 1; q <= n; q++) { int x = ord[q]; if (flg[x] & FT) need = _mm512_or_si512(need, _mm512_load_si512(Dm[x])); }
        alignas(64) u64 nd[8]; _mm512_store_si512(nd, need); int c = 0, u = 0; for (int q = 1; q <= n; q++) { int x = ord[q]; if (!has(nd, x) && rng.below(++c) == 0) u = x; }
        if (!c) break; if (!dropValue(u)) { nXfail++; break; } removed++; nXr++; supports();
    }
    tcX += ts() - t0; return removed;
}
bool dropValue(int u) {                                 // remove a redundant value: keep derivations and order where possible
    u16 no[NS + 4], na_[NS], nb_[NS], pend[NS]; int m = 0, np_ = 0; bool in[NS] = {}; for (int s : starts) in[s] = true;
    auto tryIt = [&](int x) { if (in[da[x]] && in[db[x]] && da[x] != u && db[x] != u) { na_[x] = da[x]; nb_[x] = db[x]; return true; } for (int k = spS[x]; k < spE[x]; k++) if (in[spA[k]] && in[spB[k]]) { na_[x] = spA[k]; nb_[x] = spB[k]; return true; } return false; };
    for (int q = 1; q <= n; q++) { int x = ord[q]; if (x == u) continue; if (!tryIt(x)) { pend[np_++] = x; continue; } in[x] = true; no[++m] = x; bool again = np_ > 0; while (again) { again = false; for (int k = 0; k < np_; k++) if (tryIt(pend[k])) { int y = pend[k]; in[y] = true; no[++m] = y; for (int h = k; h + 1 < np_; h++) pend[h] = pend[h + 1]; np_--; again = np_ > 0; break; } } }
    bool dead[NS] = {}; dead[u] = true; for (int k = 0; k < np_; k++) { if (flg[pend[k]] & FT) return false; dead[pend[k]] = true; }   // non-target values that only u could derive die with it
    u16 us[NS]; memset(us, 0, sizeof us); for (int q = 1; q <= m; q++) { int x = no[q]; us[na_[x]]++; if (nb_[x] != na_[x]) us[nb_[x]]++; }
    for (int q = m; q >= 1; q--) { int x = no[q]; if (!us[x] && !(flg[x] & FT)) { dead[x] = true; us[na_[x]]--; if (nb_[x] != na_[x]) us[nb_[x]]--; } } int m3 = 0; for (int q = 1; q <= m; q++) if (!dead[no[q]]) no[++m3] = no[q]; m = m3;
    u16 sa[NS], sb[NS]; for (int q = 1; q <= m; q++) { int x = no[q]; sa[q] = da[x]; sb[q] = db[x]; da[x] = na_[x]; db[x] = nb_[x]; } int ov = 0;
    if (C.wall) { ov = pressure(no, m); double d = min(0, m - n) + C.lam * (ov - over); if (d > 0 && rng.unif() >= exp(-d / T)) { for (int q = 1; q <= m; q++) { int x = no[q]; da[x] = sa[q]; db[x] = sb[q]; } return false; } }
    u16 old[NS + 4]; int on = n; memcpy(old, ord, sizeof(u16) * (n + 1)); over = ov; n = m; for (int q = 1; q <= n; q++) { ord[q] = no[q]; use[no[q]] = us[no[q]]; } for (int q = 1; q <= on; q++) if (dead[old[q]]) poolDel(old[q]); refresh(); nAcc++;
#ifdef PADBG
    { string e = check(); if (!e.empty()) { printf("DROP CHECK %s\n", e.c_str()); fflush(stdout); abort(); } }
#endif
    if (n < bestN && over == 0) save(); return true;
}
