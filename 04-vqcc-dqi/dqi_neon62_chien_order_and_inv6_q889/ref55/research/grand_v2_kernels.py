# SPDX-License-Identifier: Apache-2.0
# Original independent Blitz SAT orientation for use by verify_lifts.py.
from functools import cache
def _bits(m):
    while m:
        lsb = m & -m
        yield (lsb.bit_length() - 1)
        m ^= lsb

def _mul16(a, b):
    r = 0
    for i in range(4):
        if b >> i & 1:
            r ^= a << i
    for i in range(6, 3, -1):
        if r >> i & 1:
            r ^= 19 << i - 4
    return r

def _invert_gf2_cols(cols, n):
    rows = [sum(((cols[j] >> i & 1) << j for j in range(n))) | 1 << n + i for i in range(n)]
    for i in range(n):
        piv = next((r for r in range(i, n) if rows[r] >> i & 1), None)
        if piv is None:
            raise ValueError('singular matrix')
        rows[i], rows[piv] = (rows[piv], rows[i])
        for r in range(n):
            if r != i and rows[r] >> i & 1:
                rows[r] ^= rows[i]
    return [r >> n for r in rows]

def _solve_gf2_system(row_masks, rhs_vals, ncols):
    pivs = {}
    for rv, rh in zip(row_masks, rhs_vals):
        while rv:
            b = rv.bit_length() - 1
            if b in pivs:
                rv ^= pivs[b][0]
                rh ^= pivs[b][1]
            else:
                pivs[b] = (rv, rh)
                break
        else:
            assert rh == 0, 'inconsistent GF(2) linear system'
    assert len(pivs) == ncols, f'underdetermined: {len(pivs)} < {ncols}'
    sol = [0] * ncols
    for b in range(ncols):
        rv, rh = pivs[b]
        for b2 in range(b):
            if rv >> b2 & 1:
                rv ^= pivs[b2][0]
                rh ^= pivs[b2][1]
        pivs[b] = (rv, rh)
        sol[b] = rh
    return sol
CROSS_GF16_5 = ((15, 5, 11, 7, 15), (7, 9, 5, 10, 1), (8, 11, 14, 15, 10), (9, 13, 10, 12, 8), (1, 14, 13, 8, 12))

@cache
def gf16_subfield_embedding():
    g = next((x for x in range(2, 4096) if F12.mul(F12.mul(x, x), F12.mul(x, x)) ^ x ^ 1 == 0))
    gp = [1, g, F12.mul(g, g), F12.mul(F12.mul(g, g), g)]
    phi = tuple((sum((gp[b] for b in range(4) if p >> b & 1)) if False else (lambda p=p: (gp[0] if p & 1 else 0) ^ (gp[1] if p & 2 else 0) ^ (gp[2] if p & 4 else 0) ^ (gp[3] if p & 8 else 0))() for p in range(16)))
    for a in range(16):
        for b in range(16):
            assert F12.mul(phi[a], phi[b]) == phi[_mul16(a, b)]
    pts = list(phi[1:]) + [0]
    used = set(pts)
    x = 32
    while len(pts) < 36:
        if x not in used:
            pts.append(x)
            used.add(x)
        x += 1
    p_labels = tuple(list(range(1, 16)) + [0])
    return (g, phi, tuple(pts), p_labels)

@cache
def _gf16_leaf_tables():
    Qu = [0] * 16
    Qg = [0] * 16
    for u in range(16):
        v = 0
        for av, bv, cv, dv, wv in CROSS_GF16_5:
            if (av & u).bit_count() & 1 and (cv & u).bit_count() & 1:
                v ^= wv
        Qu[u] = v
    for g in range(16):
        v = 0
        for av, bv, cv, dv, wv in CROSS_GF16_5:
            if (bv & g).bit_count() & 1 and (dv & g).bit_count() & 1:
                v ^= wv
        Qg[g] = v
    for u in range(16):
        for g in range(16):
            got = Qu[u] ^ Qg[g]
            for av, bv, cv, dv, wv in CROSS_GF16_5:
                if ((av & u).bit_count() ^ (bv & g).bit_count()) & 1 and ((cv & u).bit_count() ^ (dv & g).bit_count()) & 1:
                    got ^= wv
            assert got == _mul16(u, g)
    pairs4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    lg = [Qg[1 << i] for i in range(4)]
    qg_vecs = [0] * 4
    for idx, (i, j) in enumerate(pairs4):
        diff = Qg[0] ^ Qg[1 << i] ^ Qg[1 << j] ^ Qg[1 << i | 1 << j]
        for k in range(4):
            if diff >> k & 1:
                qg_vecs[k] |= 1 << idx

    def _rref(vecs):
        bas = []
        for v in vecs:
            x = v
            for b in bas:
                if x.bit_length() == b.bit_length():
                    x ^= b
            if x:
                bas.append(x)
                bas.sort(reverse=True)
        pivs = [b.bit_length() - 1 for b in bas]
        for i in range(len(bas)):
            for j in range(i):
                if bas[j] >> pivs[i] & 1:
                    bas[j] ^= bas[i]
        return (pivs, bas)

    def _in_span(x, pivs, rref):
        for p, b in zip(pivs, rref):
            if x >> p & 1:
                x ^= b
        return x == 0

    def _quad_pair_vec(u, v, pairs):
        q = 0
        for idx, (i, j) in enumerate(pairs):
            if u >> i & 1 & (v >> j & 1) ^ u >> j & 1 & (v >> i & 1):
                q |= 1 << idx
        return q
    gpivs, grref = _rref(qg_vecs)
    assert len(grref) == 4
    qg_chosen, b2 = ([], [])
    for u in range(1, 16):
        for v in range(u + 1, 16):
            q = _quad_pair_vec(u, v, pairs4)
            if q and _in_span(q, gpivs, grref):
                x = q
                for b in b2:
                    if x.bit_length() == b.bit_length():
                        x ^= b
                if x:
                    b2.append(x)
                    b2.sort(reverse=True)
                    qg_chosen.append((u, v, q))
                    if len(b2) == 4:
                        break
        if len(b2) == 4:
            break
    row_m = [sum(((qg_chosen[s][2] >> p & 1) << s for s in range(4))) for p in range(6)]
    rhs_v = [sum(((qg_vecs[k] >> p & 1) << k for k in range(4))) for p in range(6)]
    gw = _solve_gf2_system(row_m, rhs_v, 4)
    lg_adj = list(lg)
    for (u, v, _), w in zip(qg_chosen, gw):
        for i in range(4):
            if u >> i & 1 and v >> i & 1:
                lg_adj[i] ^= w
    qg_terms = tuple(((u, v, w) for (u, v, _), w in zip(qg_chosen, gw)))
    pairs8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    q8_by_p, lu_raw = ([], [])
    for p in range(16):
        fn = lambda x, p=p: Qu[x & 15 ^ _mul16(p, x >> 4)]
        f0 = fn(0)
        assert f0 == 0
        f1 = [fn(1 << i) for i in range(8)]
        lu_raw.append(f1)
        qvecs = [0] * 4
        for idx, (i, j) in enumerate(pairs8):
            diff = f0 ^ f1[i] ^ f1[j] ^ fn(1 << i | 1 << j)
            for k in range(4):
                if diff >> k & 1:
                    qvecs[k] |= 1 << idx
        q8_by_p.append(qvecs)
    upivs, urref = _rref([v for qv in q8_by_p for v in qv])
    assert len(urref) == 16
    qu_chosen, b2 = ([], [])
    for u in range(1, 256):
        for v in range(u + 1, 256):
            q = _quad_pair_vec(u, v, pairs8)
            if q and _in_span(q, upivs, urref):
                x = q
                for b in b2:
                    if x.bit_length() == b.bit_length():
                        x ^= b
                if x:
                    b2.append(x)
                    b2.sort(reverse=True)
                    qu_chosen.append((u, v, q))
                    if len(b2) == 16:
                        break
        if len(b2) == 16:
            break
    row_m8 = [sum(((qu_chosen[s][2] >> idx & 1) << s for s in range(16))) for idx in range(28)]
    qu_weights_by_p, lu_adj_by_p = ([], [])
    for p in range(16):
        rhs8 = [sum(((q8_by_p[p][k] >> idx & 1) << k for k in range(4))) for idx in range(28)]
        uw = _solve_gf2_system(row_m8, rhs8, 16)
        la = list(lu_raw[p])
        for (u, v, _), w in zip(qu_chosen, uw):
            for i in range(8):
                if u >> i & 1 and v >> i & 1:
                    la[i] ^= w
        qu_weights_by_p.append(tuple(uw))
        lu_adj_by_p.append(tuple(la))
        for x in range(256):
            got = 0
            for (u, v, _), w in zip(qu_chosen, uw):
                if (u & x).bit_count() & 1 and (v & x).bit_count() & 1:
                    got ^= w
            for i in range(8):
                if x >> i & 1:
                    got ^= la[i]
            assert got == Qu[x & 15 ^ _mul16(p, x >> 4)]
    return (CROSS_GF16_5, qg_terms, tuple(lg_adj), tuple(((u, v) for u, v, _ in qu_chosen)), tuple(qu_weights_by_p), tuple(lu_adj_by_p))

@cache
def gf16_polarized_lift_data():
    g, phi, pts, p_labels = gf16_subfield_embedding()
    cross5, qg4, lg4, qu16_pairs, qu_w_p, lu_p = _gf16_leaf_tables()
    for cand in range(2, 4096):
        bcols, tp = ([], 1)
        for _ in range(3):
            for b in range(4):
                bcols.append(F12.mul(phi[1 << b], tp))
            tp = F12.mul(tp, cand)
        try:
            to_poly = _invert_gf2_cols(bcols, 12)
            break
        except ValueError:
            continue

    def to_gf16_poly(x):
        coord = sum((((to_poly[k] & x).bit_count() & 1) << k for k in range(12)))
        return (coord & 15, coord >> 4 & 15, coord >> 8 & 15)
    ev_forms = []
    for r in (0, 1, 2, 3, None):
        fs = [0, 0, 0, 0]
        for bit in range(12):
            c0, c1, c2 = to_gf16_poly(1 << bit)
            val = c2 if r is None else c0 ^ _mul16(c1, r) ^ _mul16(c2, _mul16(r, r))
            for k in range(4):
                if val >> k & 1:
                    fs[k] |= 1 << bit
        ev_forms.append(tuple(fs))
    rows, rhs = ([], [])
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, fs in enumerate(ev_forms):
                ap = sum(((fs[k] >> i & 1) << k for k in range(4)))
                bp = sum(((fs[k] >> j & 1) << k for k in range(4)))
                ab = _mul16(ap, bp)
                for k in range(4):
                    if ab >> k & 1:
                        rv |= 1 << 4 * pidx + k
            rows.append(rv)
            rhs.append(F12.mul(1 << i, 1 << j))
    W = _solve_gf2_system(rows, rhs, 20)

    def _lift_form(mask4, fs):
        out = 0
        for k in range(4):
            if mask4 >> k & 1:
                out ^= fs[k]
        return out

    def _lift_out(w4, pidx):
        out = 0
        for k in range(4):
            if w4 >> k & 1:
                out ^= W[4 * pidx + k]
        return out
    cross_terms = []
    for pidx, fs in enumerate(ev_forms):
        for av, bv, cv, dv, wv in cross5:
            U = _lift_form(av, fs) | _lift_form(bv, fs) << 12
            V = _lift_form(cv, fs) | _lift_form(dv, fs) << 12
            O = _lift_out(wv, pidx)
            if O:
                cross_terms.append((U, V, O))
    g_cancel, g_lin_cols = ([], [0] * 12)
    for pidx, fs in enumerate(ev_forms):
        for u4, v4, w4 in qg4:
            O = _lift_out(w4, pidx)
            if O:
                g_cancel.append((_lift_form(u4, fs), _lift_form(v4, fs), O))
        for k in range(4):
            O = _lift_out(lg4[k], pidx)
            if O:
                for b in _bits(fs[k]):
                    g_lin_cols[b] ^= O
    u_cancel, u_lin_cols_by_p = ([], [[0] * 24 for _ in range(16)])
    for pidx, fs in enumerate(ev_forms):
        fs8 = (*fs, *(f << 12 for f in fs))
        for s_idx, (u8, v8) in enumerate(qu16_pairs):
            U = V = 0
            for k in range(8):
                if u8 >> k & 1:
                    U ^= fs8[k]
                if v8 >> k & 1:
                    V ^= fs8[k]
            outs_p = tuple((_lift_out(qu_w_p[p][s_idx], pidx) for p in range(16)))
            if any(outs_p):
                u_cancel.append((U, V, outs_p))
        for p in range(16):
            for k in range(8):
                O = _lift_out(lu_p[p][k], pidx)
                if O:
                    for b in _bits(fs8[k]):
                        u_lin_cols_by_p[p][b] ^= O
    return dict(cross_terms=tuple(cross_terms), g_cancel=tuple(g_cancel), g_lin_cols=tuple(g_lin_cols), u_cancel=tuple(u_cancel), u_lin_cols_by_p=tuple((tuple(c) for c in u_lin_cols_by_p)), pts=pts, p_labels=p_labels)
