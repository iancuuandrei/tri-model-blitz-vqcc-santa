# SPDX-License-Identifier: Apache-2.0
"""Grand-Unified v2 Zero-Extra-Qubit (Q = 889) Algebraic Kernel Suite for DQI.

100% clean-from-source Apache-2.0, self-contained inside dqi_neon_conversion_bugfix_sub300b/.
Attribution:
  - Original v12 DQI decoder: Syed Asad Ali (Apache-2.0).
  - QV2 m4 compiler & pro_q2_897: Matt Liston / Acceleratorer & contributors (Apache-2.0).
  - GF(64) 19-AND Boolean certificate (gf64_layout.json): Agniv Banerjee (SomeJoint).
  - Polarized GF(16) R=5 witness, hoist_block4_opt, pair24_conj_and_chart154, endnode_fused_sg_ui:
    Arena Neon #8 (Apache-2.0).
  - Wide a=0 zone (gf24_inverse_deferred_171, gf24_inverse_closed_a0_233), endnode R0/R1 cleanup,
    ALIGNED cutoff insight: Arena Neon #5 & #14 (Apache-2.0).
  - Fused level-0 converter (fwalk_fused0), hoist_pa (PA x=0 k=0,1,2 -> hoist_block4),
    clean-room algebraic early_jb186 (3 x minor62 = 186 T), ALIGNED=(7..16) + early_jb186 synergy,
    and wide a=1 inv2[1] schedule commutation (carry_erase hoisted 3 lines before inv2[1]):
    THIS WORK (Arena Neon #12, Apache-2.0).
"""
from functools import cache
from collections import Counter
import inspect
import textwrap
import kickmix as km

import converter as conv_mod
import inverse19
from tower_inverse import (
    apply_inplace_linear, rows_from_columns, norm_columns,
    erase_norm, phase_product, kernel, quadratic_basis,
)
from quantum_reciprocal import xor_linear
from neon_kernels import gf64_lift_data, gf4096_lift_data, emit_mixed_terms
from outer2x2_kernel import outer2x2_gf12_154
from fused_converter import restore_divide_fused0, reverse_pair_fused0
import hoist_pa

F12 = km.GF2Field(12)
DELTA = 2048


# ==============================================================================
# GF(2) / GF(16) LINEAR ALGEBRA & ZERO-ANCILLA CNOT-FANOUT HELPERS
# ==============================================================================

def _bits(m):
    while m:
        lsb = m & -m
        yield lsb.bit_length() - 1
        m ^= lsb


def _mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1:
            r ^= 0x13 << (i - 4)
    return r


def _invert_gf2_cols(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        piv = next((r for r in range(i, n) if (rows[r] >> i) & 1), None)
        if piv is None:
            raise ValueError("singular matrix")
        rows[i], rows[piv] = rows[piv], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1):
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
            assert rh == 0, "inconsistent GF(2) linear system"
    assert len(pivs) == ncols, f"underdetermined: {len(pivs)} < {ncols}"
    sol = [0] * ncols
    for b in range(ncols):
        rv, rh = pivs[b]
        for b2 in range(b):
            if (rv >> b2) & 1:
                rv ^= pivs[b2][0]
                rh ^= pivs[b2][1]
        pivs[b] = (rv, rh)
        sol[b] = rh
    return sol


def _pivots_same_reg(builder, reg, u_mask, v_mask):
    assert u_mask and v_mask and u_mask != v_mask
    a = (u_mask & -u_mask).bit_length() - 1
    toggle = bool((v_mask >> a) & 1)
    if toggle:
        v_mask ^= u_mask
    c = (v_mask & -v_mask).bit_length() - 1
    moves = [(i, a) for i in _bits(u_mask ^ (1 << a))] + [(i, c) for i in _bits(v_mask ^ (1 << c))]
    if toggle:
        moves.append((a, c))
    for src, dst in moves:
        builder.cx(reg[src], reg[dst])
    return reg[a], reg[c], moves


def _emit_same_reg_fanout(builder, src_reg, u_mask, v_mask, target_regs, out_masks):
    tlist = [(target_regs[k], bit) for k, om in enumerate(out_masks) if om for bit in _bits(om)]
    if not tlist:
        return
    p, q, moves = _pivots_same_reg(builder, src_reg, u_mask, v_mask)
    piv_reg, piv_bit = tlist[0]
    piv_q = piv_reg[piv_bit]
    out_cxs = [(piv_q, r[bi]) for r, bi in tlist[1:]]
    for c_q, t_q in out_cxs:
        builder.cx(c_q, t_q)
    builder.ccx(p, q, piv_q)
    for c_q, t_q in reversed(out_cxs):
        builder.cx(c_q, t_q)
    for s_i, d_i in reversed(moves):
        builder.cx(src_reg[s_i], src_reg[d_i])


def _emit_bipartite_ccx(builder, left_reg, right_reg, out_reg, terms):
    for U, V, O in terms:
        if not (U and V and O):
            continue
        p1 = (U & -U).bit_length() - 1
        p2 = (V & -V).bit_length() - 1
        pv = (O & -O).bit_length() - 1
        cxs_l = [(i, p1) for i in _bits(U ^ (1 << p1))]
        cxs_r = [(i, p2) for i in _bits(V ^ (1 << p2))]
        cxs_o = [(pv, i) for i in _bits(O ^ (1 << pv))]
        for c, t in cxs_l:
            builder.cx(left_reg[c], left_reg[t])
        for c, t in cxs_r:
            builder.cx(right_reg[c], right_reg[t])
        for c, t in cxs_o:
            builder.cx(out_reg[c], out_reg[t])
        builder.ccx(left_reg[p1], right_reg[p2], out_reg[pv])
        for c, t in reversed(cxs_o):
            builder.cx(out_reg[c], out_reg[t])
        for c, t in reversed(cxs_r):
            builder.cx(right_reg[c], right_reg[t])
        for c, t in reversed(cxs_l):
            builder.cx(left_reg[c], left_reg[t])


# ==============================================================================
# C1 + C2 + C3: POLARIZED GF(16) R=5 XFORM3 (-1,056 T) + FUSED LEVEL-0 (-405 T)
#               + OUTER2X2_154 IN CENTRE_FUSED (-224 T) = -1,685 T CONVERTER!
# ==============================================================================

CROSS_GF16_5 = (
    (15, 11, 11, 15, 13),
    (3, 3, 9, 10, 3),
    (1, 13, 12, 12, 11),
    (5, 5, 2, 7, 2),
    (8, 6, 14, 14, 7),
)


@cache
def gf16_subfield_embedding():
    g = next(
        x for x in range(2, 4096)
        if (F12.mul(F12.mul(x, x), F12.mul(x, x)) ^ x ^ 1) == 0
    )
    gp = [1, g, F12.mul(g, g), F12.mul(F12.mul(g, g), g)]
    phi = tuple(
        sum(gp[b] for b in range(4) if (p >> b) & 1) if False else
        (lambda p=p: (gp[0] if p & 1 else 0) ^ (gp[1] if p & 2 else 0) ^ (gp[2] if p & 4 else 0) ^ (gp[3] if p & 8 else 0))()
        for p in range(16)
    )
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
    return g, phi, tuple(pts), p_labels


@cache
def _gf16_leaf_tables():
    Qu = [0] * 16
    Qg = [0] * 16
    for u in range(16):
        v = 0
        for av, bv, cv, dv, wv in CROSS_GF16_5:
            if ((av & u).bit_count() & 1) and ((cv & u).bit_count() & 1):
                v ^= wv
        Qu[u] = v
    for g in range(16):
        v = 0
        for av, bv, cv, dv, wv in CROSS_GF16_5:
            if ((bv & g).bit_count() & 1) and ((dv & g).bit_count() & 1):
                v ^= wv
        Qg[g] = v
    for u in range(16):
        for g in range(16):
            got = Qu[u] ^ Qg[g]
            for av, bv, cv, dv, wv in CROSS_GF16_5:
                if ((((av & u).bit_count() ^ (bv & g).bit_count()) & 1)
                        and (((cv & u).bit_count() ^ (dv & g).bit_count()) & 1)):
                    got ^= wv
            assert got == _mul16(u, g)

    pairs4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    lg = [Qg[1 << i] for i in range(4)]
    qg_vecs = [0] * 4
    for idx, (i, j) in enumerate(pairs4):
        diff = Qg[0] ^ Qg[1 << i] ^ Qg[1 << j] ^ Qg[(1 << i) | (1 << j)]
        for k in range(4):
            if (diff >> k) & 1:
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
                if (bas[j] >> pivs[i]) & 1:
                    bas[j] ^= bas[i]
        return pivs, bas

    def _in_span(x, pivs, rref):
        for p, b in zip(pivs, rref):
            if (x >> p) & 1:
                x ^= b
        return x == 0

    def _quad_pair_vec(u, v, pairs):
        q = 0
        for idx, (i, j) in enumerate(pairs):
            if (((u >> i) & 1) & ((v >> j) & 1)) ^ (((u >> j) & 1) & ((v >> i) & 1)):
                q |= 1 << idx
        return q

    gpivs, grref = _rref(qg_vecs)
    assert len(grref) == 4
    qg_chosen, b2 = [], []
    for u in range(1, 16):
        for v in range(u + 1, 16):
            q = _quad_pair_vec(u, v, pairs4)
            if q and _in_span(q, gpivs, grref):
                x = q
                for b in b2:
                    if x.bit_length() == b.bit_length():
                        x ^= b
                if x:
                    b2.append(x); b2.sort(reverse=True)
                    qg_chosen.append((u, v, q))
                    if len(b2) == 4:
                        break
        if len(b2) == 4:
            break
    row_m = [sum((((qg_chosen[s][2] >> p) & 1) << s) for s in range(4)) for p in range(6)]
    rhs_v = [sum((((qg_vecs[k] >> p) & 1) << k) for k in range(4)) for p in range(6)]
    gw = _solve_gf2_system(row_m, rhs_v, 4)
    lg_adj = list(lg)
    for (u, v, _), w in zip(qg_chosen, gw):
        for i in range(4):
            if ((u >> i) & 1) and ((v >> i) & 1):
                lg_adj[i] ^= w
    qg_terms = tuple((u, v, w) for (u, v, _), w in zip(qg_chosen, gw))

    pairs8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    q8_by_p, lu_raw = [], []
    for p in range(16):
        fn = lambda x, p=p: Qu[(x & 15) ^ _mul16(p, x >> 4)]
        f0 = fn(0); assert f0 == 0
        f1 = [fn(1 << i) for i in range(8)]
        lu_raw.append(f1)
        qvecs = [0] * 4
        for idx, (i, j) in enumerate(pairs8):
            diff = f0 ^ f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))
            for k in range(4):
                if (diff >> k) & 1:
                    qvecs[k] |= 1 << idx
        q8_by_p.append(qvecs)
    upivs, urref = _rref([v for qv in q8_by_p for v in qv])
    assert len(urref) == 16
    qu_chosen, b2 = [], []
    for u in range(1, 256):
        for v in range(u + 1, 256):
            q = _quad_pair_vec(u, v, pairs8)
            if q and _in_span(q, upivs, urref):
                x = q
                for b in b2:
                    if x.bit_length() == b.bit_length():
                        x ^= b
                if x:
                    b2.append(x); b2.sort(reverse=True)
                    qu_chosen.append((u, v, q))
                    if len(b2) == 16:
                        break
        if len(b2) == 16:
            break
    row_m8 = [sum((((qu_chosen[s][2] >> idx) & 1) << s) for s in range(16)) for idx in range(28)]
    qu_weights_by_p, lu_adj_by_p = [], []
    for p in range(16):
        rhs8 = [sum((((q8_by_p[p][k] >> idx) & 1) << k) for k in range(4)) for idx in range(28)]
        uw = _solve_gf2_system(row_m8, rhs8, 16)
        la = list(lu_raw[p])
        for (u, v, _), w in zip(qu_chosen, uw):
            for i in range(8):
                if ((u >> i) & 1) and ((v >> i) & 1):
                    la[i] ^= w
        qu_weights_by_p.append(tuple(uw))
        lu_adj_by_p.append(tuple(la))
        for x in range(256):
            got = 0
            for (u, v, _), w in zip(qu_chosen, uw):
                if ((u & x).bit_count() & 1) and ((v & x).bit_count() & 1):
                    got ^= w
            for i in range(8):
                if (x >> i) & 1:
                    got ^= la[i]
            assert got == Qu[(x & 15) ^ _mul16(p, x >> 4)]
    return CROSS_GF16_5, qg_terms, tuple(lg_adj), tuple((u, v) for u, v, _ in qu_chosen), tuple(qu_weights_by_p), tuple(lu_adj_by_p)


@cache
def gf16_polarized_lift_data():
    g, phi, pts, p_labels = gf16_subfield_embedding()
    cross5, qg4, lg4, qu16_pairs, qu_w_p, lu_p = _gf16_leaf_tables()
    for cand in range(2, 4096):
        bcols, tp = [], 1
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
        coord = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return (coord & 15, (coord >> 4) & 15, (coord >> 8) & 15)

    ev_forms = []
    for r in (0, 1, 2, 3, None):
        fs = [0, 0, 0, 0]
        for bit in range(12):
            c0, c1, c2 = to_gf16_poly(1 << bit)
            val = c2 if r is None else (c0 ^ _mul16(c1, r) ^ _mul16(c2, _mul16(r, r)))
            for k in range(4):
                if (val >> k) & 1:
                    fs[k] |= 1 << bit
        ev_forms.append(tuple(fs))

    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, fs in enumerate(ev_forms):
                ap = sum((((fs[k] >> i) & 1) << k) for k in range(4))
                bp = sum((((fs[k] >> j) & 1) << k) for k in range(4))
                ab = _mul16(ap, bp)
                for k in range(4):
                    if (ab >> k) & 1:
                        rv |= 1 << (4 * pidx + k)
            rows.append(rv)
            rhs.append(F12.mul(1 << i, 1 << j))
    W = _solve_gf2_system(rows, rhs, 20)

    def _lift_form(mask4, fs):
        out = 0
        for k in range(4):
            if (mask4 >> k) & 1:
                out ^= fs[k]
        return out

    def _lift_out(w4, pidx):
        out = 0
        for k in range(4):
            if (w4 >> k) & 1:
                out ^= W[4 * pidx + k]
        return out

    cross_terms = []
    for pidx, fs in enumerate(ev_forms):
        for av, bv, cv, dv, wv in cross5:
            U = _lift_form(av, fs) | (_lift_form(bv, fs) << 12)
            V = _lift_form(cv, fs) | (_lift_form(dv, fs) << 12)
            O = _lift_out(wv, pidx)
            if O:
                cross_terms.append((U, V, O))

    g_cancel, g_lin_cols = [], [0] * 12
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

    u_cancel, u_lin_cols_by_p = [], [[0] * 24 for _ in range(16)]
    for pidx, fs in enumerate(ev_forms):
        fs8 = (*fs, *(f << 12 for f in fs))
        for s_idx, (u8, v8) in enumerate(qu16_pairs):
            U = V = 0
            for k in range(8):
                if (u8 >> k) & 1: U ^= fs8[k]
                if (v8 >> k) & 1: V ^= fs8[k]
            outs_p = tuple(_lift_out(qu_w_p[p][s_idx], pidx) for p in range(16))
            if any(outs_p):
                u_cancel.append((U, V, outs_p))
        for p in range(16):
            for k in range(8):
                O = _lift_out(lu_p[p][k], pidx)
                if O:
                    for b in _bits(fs8[k]):
                        u_lin_cols_by_p[p][b] ^= O

    return dict(
        cross_terms=tuple(cross_terms),
        g_cancel=tuple(g_cancel),
        g_lin_cols=tuple(g_lin_cols),
        u_cancel=tuple(u_cancel),
        u_lin_cols_by_p=tuple(tuple(c) for c in u_lin_cols_by_p),
        pts=pts,
        p_labels=p_labels,
    )


def xform3_polarized(b, dests, units, other, delta, reverse, f_scope, counts=None):
    """3-way polarized GF(16) R=5 xform (m in {9, 11, 13, 15}): 95*m + 240 vs 126*m CCX, 0 ancillas."""
    assert len(dests) == len(units) == 3
    m = len(dests[0])
    assert 9 <= m <= 16 and all(len(d) == m for d in dests)
    ld = gf16_polarized_lift_data()
    pts = ld['pts'][:m]
    plabs = ld['p_labels'][:m]
    M = f_scope['M']
    axpy = f_scope['axpy']
    scaleview = f_scope['scaleview']
    ext_evaluate = f_scope['ext_evaluate']

    dens = [M.mul(pt, pt) ^ pt ^ delta for pt in pts]
    if reverse:
        for dest in dests:
            for i, t in enumerate(dest):
                scaleview(b, t, dens[i])

    for k in range(3):
        u01 = km.array([*units[k][0], *units[k][1]])
        dest = dests[k]
        for i in range(m):
            xor_linear(b, u01, dest[i], ld['u_lin_cols_by_p'][plabs[i]])
        for U, V, outs_p in ld['u_cancel']:
            out_masks = [outs_p[plabs[i]] for i in range(m)]
            _emit_same_reg_fanout(b, u01, U, V, dest, out_masks)

    for i in range(m):
        pt = pts[i]
        co = ext_evaluate(len(other), delta, i)
        j = next(jj for jj, v in enumerate(co) if v)
        x = other[j]
        for kk, c_val in enumerate(co):
            if kk != j:
                axpy(b, other[kk], x, M.div(c_val, co[j]))
        scaleview(b, x, co[j])

        t_i = [dests[0][i], dests[1][i], dests[2][i]]
        for tgt in t_i:
            xor_linear(b, x, tgt, ld['g_lin_cols'])
        for U, V, O in ld['g_cancel']:
            _emit_same_reg_fanout(b, x, U, V, t_i, (O, O, O))

        for k in range(3):
            axpy(b, units[k][1], units[k][0], pt)
            ug = km.array([*units[k][0], *x])
            for U, V, O in ld['cross_terms']:
                _emit_same_reg_fanout(b, ug, U, V, (t_i[k],), (O,))
            axpy(b, units[k][1], units[k][0], pt)

        scaleview(b, x, M.inv(co[j]))
        for kk, c_val in enumerate(co):
            if kk != j:
                axpy(b, other[kk], x, M.div(c_val, co[j]))

    if not reverse:
        for dest in dests:
            for i, t in enumerate(dest):
                scaleview(b, t, M.inv(dens[i]))
    if counts is not None:
        counts[f'xform3_m{m}'] += 1
        counts['xform3_saved'] += 31 * m - 240


def install_unified_converter(f, v, ce, counts):
    """Install ALL THREE orthogonal converter breakthroughs simultaneously (-1,685 T, 0 extra Q!):
      - C1: xform3_polarized on m = 15 (at i=0!), 13, 11, 9 fwd + rev (-1,056 T)
      - C2: fused level-0 final_cell[0] UP inside fwalk i = 0 (-405 T post-Karatsuba)
      - C3: outer2x2_gf12_154 in centre_fused across all 16 frames (-224 T)
    """
    M = f['M']
    _, _, pts, _ = gf16_subfield_embedding()

    def _mpow(x, j):
        if j == 0:
            return 1
        return 0 if x == 0 else M.EXP[(M.LOG[x] * j) % 4095]

    @cache
    def ev_gf16(n):
        return tuple(tuple(_mpow(pts[i], j) for j in range(n)) for i in range(n))

    f['ev'] = ev_gf16
    f['chart'].cache_clear()
    f['ext_evaluate'].cache_clear()

    def xform_gf16(b, dest, unit, other, delta, reverse):
        for i, t in enumerate(dest):
            point = pts[i]
            den = M.mul(point, point) ^ point ^ delta
            f['scaleview'](b, t, den if reverse else M.inv(den))
            co = f['ext_evaluate'](len(other), delta, i)
            j = next(jj for jj, v_ in enumerate(co) if v_)
            x = other[j]
            for k, c_val in enumerate(co):
                if k != j:
                    f['axpy'](b, other[k], x, M.div(c_val, co[j]))
            f['axpy'](b, unit[1], unit[0], point)
            fac = co[j] if reverse else M.div(co[j], den)
            f['scaleview'](b, x, fac)
            f['xor_product'](b, unit[0], x, t)
            f['scaleview'](b, x, M.inv(fac))
            f['axpy'](b, unit[1], unit[0], point)
            for k, c_val in enumerate(co):
                if k != j:
                    f['axpy'](b, other[k], x, M.div(c_val, co[j]))

    f['xform'] = xform_gf16

    # C3: outer2x2_gf12_154 in centre_fused
    def centre_outer2x2(b, B, Y, frames, reverse, prior):
        ds = [row[0] for row in Y]
        assert len(ds) == 2
        if reverse:
            sig = [b.alloc_qubits(12) for _ in ds]
            for j, (r, q, hs, d) in enumerate(frames):
                for p, s in zip(hs, sig):
                    b.cx(p[1], s)
            for j, (r, q, hs, d) in enumerate(frames):
                for p, s, t in zip(hs, sig, ds):
                    f['xor_product'](b, r[1], s, t)
                    b.cx(p[1], s)
                outer2x2_gf12_154(b, q[0], q[1], ds[0], ds[1], hs[0][0], hs[1][0], hs[0][1], hs[1][1])
                counts['centre_outer2x2_154'] += 1
            for s in sig:
                b.free(s)
            f['scalar_div'](b, B[0], ds, True, prior)
            return None
        debt = f['scalar_div'](b, B[0], ds)
        sig = [b.alloc_qubits(12) for _ in ds]
        for j in reversed(range(len(frames))):
            r, q, hs, d = frames[j]
            outer2x2_gf12_154(b, q[0], q[1], ds[0], ds[1], hs[0][0], hs[1][0], hs[0][1], hs[1][1])
            counts['centre_outer2x2_154'] += 1
            for p, s, t in zip(hs, sig, ds):
                b.cx(p[1], s)
                f['xor_product'](b, r[1], s, t)
        masks = [b.alloc_bits(12) for _ in ds]
        for s, m in zip(sig, masks):
            b.hmr(s, m)
            b.free(s)
        for j, (r, q, hs, d) in enumerate(frames):
            for p, m in zip(hs, masks):
                b.cz(p[1], m)
        for m in masks:
            b.free(m)
        return debt

    f['centre_fused'] = centre_outer2x2

    # C1 + C2: Unified fwalk with BOTH xform3_polarized (i=0,1,2,3 -> m=15,13,11,9) AND fused_level0 (i=0)!
    ctx = {'q_top': None, 'H_top': None, 'fused0_masks': None}
    orig_border = f['_border']

    def border_capture(b, A, H, Q, U, S):
        ctx['q_top'] = Q
        ctx['H_top'] = H
        return orig_border(b, A, H, Q, U, S)

    f['_border'] = border_capture

    def fwalk_unified(b, A, B, Y, n0, reverse, prior, frames=()):
        n = len(A) - 1
        if n == 1:
            return {'leaf': f['centre_fused'](b, B, Y, frames, reverse, prior['leaf'] if reverse else None)}
        i = (n0 - n) // 2
        size = (n0 - 1) // 2
        fused0 = (i == 0) and (reverse or ctx['q_top'] is not None)
        d = f['places'][i].d
        ca = f['chart'](n + 1, d)
        cb = f['chart'](n, d)
        cc = f['chart'](n - 1, d)
        f['transform'](b, A, ca)
        f['transform'](b, B, cb)
        if not reverse:
            for row in Y:
                f['transform'](b, row, cb)
        r, c = A[:2], A[2:]
        q, e = B[:2], B[2:]
        h = [row[:2] for row in Y]
        low = [row[2:] for row in Y]
        rw, qw = f['flat'](r), f['flat'](q)
        hw = [f['flat'](p) for p in h]

        f['native_place'](b, [q, r, *h], d)
        if reverse:
            if fused0:
                previous, old_inverse = prior['post_r']
                R = restore_divide_fused0(f, b, qw, hw, rw, previous, old_inverse)
                counts['fwalk_level0_return_fused'] += 1
            else:
                R, = f['restore_divide'](b, qw, list(zip(hw, prior['up'])), [rw])
                f['O'].A.repay_product_input(b, rw, prior['post_r'])
        else:
            R = f['O'].divide_deferred(b, qw, rw)
        f['native_place'](b, [q, r, *h], d)

        f['xform'](b, c, r, B, d, False)
        f['transform'](b, c, f['ev'](n - 1), True)
        f['transform'](b, c, cc)
        cw = f['flat'](c[:2])

        f['native_place'](b, [c[:2], q, *h], d)
        if reverse:
            Q = f['source_reentry'](b, cw, qw, prior['post_q'])
        else:
            Q, *lower = f['multi_div'](b, cw, [qw, *hw])
        f['native_place'](b, [c[:2], q, *h], d)

        if reverse:
            f['direct_cross'](b, c, q, Y, i, size, True)
            f['xform'](b, e, q, c, d, False)
            f['transform'](b, e, f['ev'](n - 2), True)
        else:
            if n - 2 >= 9:
                xform3_polarized(b, [*low, e], [*h, q], c, d, False, f, counts)
                for tail in (*low, e):
                    f['transform'](b, tail, f['ev'](n - 2), True)
            else:
                for tail, head in zip(low, h):
                    f['xform'](b, tail, head, c, d, False)
                    f['transform'](b, tail, f['ev'](n - 2), True)
                f['xform'](b, e, q, c, d, False)
                f['transform'](b, e, f['ev'](n - 2), True)

        f['transform'](b, c, cc, True)
        child = fwalk_unified(b, c, e, low, n0, reverse, prior['child'] if reverse else None, (*frames, (r, q, h, d)))
        f['transform'](b, c, cc)

        if reverse:
            if n - 2 >= 9:
                for tail in (*low, e):
                    f['transform'](b, tail, f['ev'](n - 2))
                xform3_polarized(b, [*low, e], [*h, q], c, d, True, f, counts)
            else:
                f['transform'](b, e, f['ev'](n - 2))
                f['xform'](b, e, q, c, d, True)
                for tail, head in zip(low, h):
                    f['transform'](b, tail, f['ev'](n - 2))
                    f['xform'](b, tail, head, c, d, True)
        else:
            f['transform'](b, e, f['ev'](n - 2))
            f['xform'](b, e, q, c, d, True)
            f['direct_cross'](b, c, q, Y, i, size, False)

        f['native_place'](b, [c[:2], q, *h], d)
        if reverse:
            f['CE'].restore_multi(f['O'], b, cw, [(qw, Q), *zip(hw, prior['lower'])], [], [])
        else:
            post_q = f['source_return'](b, cw, qw, Q)
        f['native_place'](b, [c[:2], q, *h], d)

        f['transform'](b, c, cc, True)
        f['transform'](b, c, f['ev'](n - 1))
        f['xform'](b, c, r, B, d, True)

        if reverse:
            f['native_place'](b, [q, r, *h], d)
            f['O'].restore_with_shared_norm(b, qw, rw, R)
            f['native_place'](b, [q, r, *h], d)
            for row in Y:
                f['transform'](b, row, cb, True)
        elif fused0:
            q_top, H_top = ctx['q_top'], ctx['H_top']
            theta = f['hroot'](0)
            c0, c1 = f['trace_row'](0, size)[0]
            c1_adj = c1 ^ f['M'].mul(c0, f['shift_to_native'](d))
            f['add_pair'](b, h[1], h[0], theta)
            f['native_place'](b, [q, r, *h], d)

            t = b.alloc_qubits(24)
            tp = [t[:12], t[12:]]
            f['O'].A.product(b, rw, hw[1], t, 2048)
            f['axpy'](b, t[:12], H_top, c0)
            f['axpy'](b, t[12:], H_top, c1_adj)
            f['xor_product'](b, q_top, t[:12], hw[1][:12])
            f['xor_product'](b, q_top, t[12:], hw[1][12:])
            f['native_place'](b, [tp, h[1]], d)
            f['add_pair'](b, tp, h[1], theta)
            f['native_place'](b, [tp, h[1]], d)
            m_t1 = b.alloc_bits(24)
            b.hmr(t, m_t1)
            b.free(t)

            t = b.alloc_qubits(24)
            tp = [t[:12], t[12:]]
            f['O'].A.product(b, rw, hw[0], t, 2048)
            b.cx(t, hw[1])
            f['xor_product'](b, q_top, t[:12], hw[0][:12])
            f['xor_product'](b, q_top, t[12:], hw[0][12:])
            f['native_place'](b, [tp, h[0]], d)
            f['add_pair'](b, tp, h[0], theta)
            f['native_place'](b, [tp, h[0]], d)
            m_t2 = b.alloc_bits(24)
            b.hmr(t, m_t2)
            b.free(t)

            post_r = f['source_return'](b, qw, rw, R)
            f['native_place'](b, [q, r, *h], d)
            f['add_pair'](b, h[1], h[0], theta)
            ctx['q_top'] = None
            ctx['H_top'] = None
            ctx['fused0_masks'] = (m_t1, m_t2)
            up = None
            counts['fwalk_level0_fwd_fused'] += 1
        else:
            f['native_place'](b, [q, r, *h], d)
            post_r, up = f['source_to_payloads'](b, qw, rw, R, hw)
            f['native_place'](b, [q, r, *h], d)

        f['transform'](b, B, cb, True)
        f['transform'](b, A, ca, True)
        return {} if reverse else dict(child=child, up=up, post_q=post_q, post_r=post_r, lower=lower)

    f['fwalk'] = fwalk_unified

    def final_cells_fused0(b, A, Be, U, W, H, reverse, recs=None):
        size = (len(U) - 1) // 2
        if not reverse:
            assert ctx['fused0_masks'] is not None
            created = {0: ctx['fused0_masks']}
            ctx['fused0_masks'] = None
            for i in range(1, size):
                m = f['places'][i]
                J = f['chart'](len(A), m.d)
                f['transform'](b, A, J)
                f['transform'](b, Be, J)
                a, be = A[:2], Be[:2]
                u = U[2 * i:2 * i + 2]
                v = W[2 * i:2 * i + 2]
                theta = f['hroot'](i)
                f['top_trace'](b, a, v, H, i, size)
                f['add_pair'](b, a, be, theta)
                f['add_pair'](b, v, u, theta)
                f['native_place'](b, [a, be, u, v], m.d)
                aw, sw, uw, vw = f['flat'](a), f['flat'](be), f['flat'](u), f['flat'](v)
                if 'jet_prefix' in f:
                    created[i] = f['jet_prefix'](b, sw, aw, uw, vw)
                else:
                    recV = f['O'].A.emit_prefix(b, sw, vw, 2048)
                    f['O'].A.product(b, aw, uw, vw, 2048)
                    recU = f['O'].A.emit_prefix(b, sw, uw, 2048)
                    created[i] = (recV, recU)
                f['native_place'](b, [a, be, u, v], m.d)
                f['add_pair'](b, v, u, theta)
                f['add_pair'](b, a, be, theta)
                f['transform'](b, Be, J, True)
                f['transform'](b, A, J, True)
            return created
        for i in reversed(range(size)):
            m = f['places'][i]
            J = f['chart'](len(A), m.d)
            f['transform'](b, A, J)
            f['transform'](b, Be, J)
            a, be = A[:2], Be[:2]
            u = U[2 * i:2 * i + 2]
            w = W[2 * i:2 * i + 2]
            theta = f['hroot'](i)
            f['add_pair'](b, a, be, theta)
            f['add_pair'](b, w, u, theta)
            f['native_place'](b, [a, be, u, w], m.d)
            flat = f['flat']
            if i == 0:
                reverse_pair_fused0(b, f['O'], flat(be), flat(a), flat(u), flat(w), recs[0], counts)
            else:
                conv_mod.reverse_pair(b, f['O'], flat(be), flat(a), flat(u), flat(w), recs[i], counts)
            f['native_place'](b, [a, be, u, w], m.d)
            f['add_pair'](b, w, u, theta)
            f['add_pair'](b, a, be, theta)
            f['top_trace'](b, a, w, H, i, size)
            f['transform'](b, Be, J, True)
            f['transform'](b, A, J, True)
        return {}

    f['final_cells'] = final_cells_fused0


# ==============================================================================
# E1: HOIST_BLOCK4_OPT (-168 T) + HOIST_PA (-168 T) FUSED (-336 T, PEAK 888 Q!)
# ==============================================================================

def install_hoist_block4_opt_and_pa(V7, CE, inst, counts):
    """Fuse hoist_block4_opt (live-T + deg-2 HMR m'_inf, -168 T) with hoist_pa (PA x=0 k=0,1,2, -168 T)."""
    import endnode as EN
    c_pa = hoist_pa.compute_c_pa(CE.SLOT_NODE)
    R_pa_c = rows_from_columns([F12.mul(c_pa, 1 << j) for j in range(12)])
    R_pa_ci = rows_from_columns([F12.mul(F12.invert(c_pa), 1 << j) for j in range(12)])

    # 1. Patch SeqEnd.PA to skip k = 0, 1, 2 e-terms
    def pa_forward(self, b, heads, n, d, e):
        skip = 3 if self.at_zero else 0
        for k, head in enumerate(heads):
            hh, mh = self.halves(head)
            if k >= skip:
                fwd, inv = self.rows[k]
                EN.lin(b, head, fwd)
                EN.xor_product(b, mh, n, e)
                EN.lin(b, head, inv)
            EN.xor_product(b, hh, n, d)
            if self.kap[k] != 1:
                EN.lin(b, d, self.kr[k][0])
            n, d = d, n
        return n, d, e

    def pa_reverse(self, b, heads, n, d, e):
        skip = 3 if self.at_zero else 0
        for k in reversed(range(len(heads))):
            head = heads[k]
            n, d = d, n
            if self.kap[k] != 1:
                EN.lin(b, d, self.kr[k][1])
            hh, mh = self.halves(head)
            EN.xor_product(b, hh, n, d)
            if k >= skip:
                fwd, inv = self.rows[k]
                EN.lin(b, head, fwd)
                EN.xor_product(b, mh, n, e)
                EN.lin(b, head, inv)
        return n, d, e

    EN.Pass.forward = pa_forward
    EN.Pass.reverse = pa_reverse

    ext = inst['ext']
    ext._pa_raw = None

    orig_prefix = V7.emit_key_prefix
    orig_closing = V7.emit_key_closing

    def wrapped_prefix(builder, syndromes, *args, **kwargs):
        ext._pa_raw = (syndromes[66], syndromes[67])
        try:
            return orig_prefix(builder, syndromes, *args, **kwargs)
        finally:
            ext._pa_raw = None

    def wrapped_closing(builder, record, *args, **kwargs):
        syn = record['syndromes']
        ext._pa_raw = (syn[66], syn[67])
        try:
            return orig_closing(builder, record, *args, **kwargs)
        finally:
            ext._pa_raw = None

    V7.emit_key_prefix = wrapped_prefix
    V7.emit_key_closing = wrapped_closing

    # 2. Unified hoist_block4_opt + hoist_pa
    def hoist_block4_unified(self, words, carry, reverse):
        F = CE.F
        _kappa, _sqrt = CE._kappa, CE._sqrt
        HOIST_NODES = CE.HOIST_NODES
        b = self.b
        p0w, p1w = words[0][:12], words[0][12:]
        a0w, a1w = words[1][:12], words[1][12:]
        b0w, b1w = words[2][:12], words[2][12:]
        k0, k1 = _kappa(0), _kappa(1)
        sk0, sk1 = _sqrt(k0), _sqrt(k1)
        q = lambda i, p: F.mul(p, p) ^ p ^ _kappa(i)
        cf = {a: self._hb4_coeffs(a) for a in HOIST_NODES}

        def viewB(p, on):
            if on:
                self.sqrt12(b0w); self.sqrt12(b1w); self.add_scaled(b, b1w, b0w, sk1 ^ p)
            else:
                self.add_scaled(b, b1w, b0w, sk1 ^ p); self.sq12(b1w); self.sq12(b0w)

        def viewA(p):
            self.add_scaled(b, a1w, a0w, p)

        def viewP(p):
            self.add_scaled(b, p1w, p0w, p)

        def s1_into(target, c):
            self.sqrt12(a1w); self.add_scaled(b, a1w, target, c); self.sq12(a1w)

        def make_T(p):
            self.xp(b, b0w, a0w, T); s1_into(T, q(1, p))

        def drop_T(p):
            s1_into(T, q(1, p)); self.erase_product(b, b0w, a0w, T)

        def lin_V(p, target):
            self.add_scaled(b, b0w, target, q(0, p))
            self.sqrt12(p0w); self.sqrt12(p1w); self.add_scaled(b, p1w, p0w, sk0 ^ p)
            self.add_scaled(b, p0w, target, q(1, p))
            self.add_scaled(b, p1w, p0w, sk0 ^ p); self.sq12(p1w); self.sq12(p0w)

        def shareB(p):
            for a in HOIST_NODES:
                e = words[2 * a]; c = cf[a][p]
                self.add_scaled(b, T, e[:12], c & 4095); self.add_scaled(b, T, e[12:], c >> 12)

        def make_Tinf():
            self.sqrt12(b1w); self.xp(b, b1w, a1w, T); self.sq12(b1w); s1_into(T, 1)

        def drop_Tinf():
            s1_into(T, 1); self.sqrt12(b1w); self.erase_product(b, b1w, a1w, T); self.sq12(b1w)

        def lin_Vinf(target):
            self.sqrt12(p1w); b.cx(p1w, target); self.sq12(p1w)
            self.sqrt12(b1w); b.cx(b1w, target); self.sq12(b1w)

        cs = F.mul(k1, sk0)
        R_cs = rows_from_columns([F.mul(cs, 1 << j) for j in range(12)])
        R_csi = rows_from_columns([F.mul(F.invert(cs), 1 << j) for j in range(12)])

        def inplace0(forward):
            if forward:
                self.sqrt12(p1w); self.lin(b, p1w, R_cs)
                self.sqrt12(p0w); self.add_scaled(b, p0w, p1w, k1); self.sq12(p0w)
                self.add_scaled(b, b0w, p1w, k0)
                self.xp(b, T, p0w, p1w)
            else:
                self.xp(b, T, p0w, p1w)
                self.add_scaled(b, b0w, p1w, k0)
                self.sqrt12(p0w); self.add_scaled(b, p0w, p1w, k1); self.sq12(p0w)
                self.lin(b, p1w, R_csi); self.sq12(p1w)

        def mix_rows(c1, c2, inverse):
            m00, m01, m10, m11 = c1 & 4095, c2 & 4095, c1 >> 12, c2 >> 12
            if inverse:
                di = F.invert(F.mul(m00, m11) ^ F.mul(m01, m10))
                m00, m01, m10, m11 = F.mul(m11, di), F.mul(m01, di), F.mul(m10, di), F.mul(m00, di)
            return rows_from_columns([F.mul(m00, 1 << j) | (F.mul(m10, 1 << j) << 12) for j in range(12)] +
                                     [F.mul(m01, 1 << j) | (F.mul(m11, 1 << j) << 12) for j in range(12)])

        def scale_rows(s):
            return rows_from_columns([F.mul(s, 1 << j) for j in range(12)])

        inv6 = F.invert(6)
        c_m0, c_m1, c_m2 = F.mul(3, inv6), F.mul(2, inv6), inv6
        k12 = kernel(12)

        def pay_m3(coeff):
            self.lin(b, T, scale_rows(coeff))
            phase_product(b, T, p1w, m3, k12)
            self.lin(b, T, scale_rows(F.invert(coeff)))

        b.x(carry[0])
        V = {1: carry[:12], 2: carry[12:]}
        Wk = b.alloc_qubits(24); V3, T = Wk[:12], Wk[12:]
        for p in (1, 2):
            viewB(p, True); viewA(p)
            make_T(p); shareB(p)
            lin_V(p, V[p])
            viewP(p); self.xp(b, T, p0w, V[p]); viewP(p)
            drop_T(p)
            viewA(p); viewB(p, False)
        make_Tinf(); lin_Vinf(V3); self.xp(b, T, p1w, V3); drop_Tinf()
        # Step 3: p = 0 in place, KEEP T = m'_0 and viewB(0) live, AND apply hoist_pa!
        viewB(0, True); make_T(0); shareB(0); inplace0(True)
        if getattr(self, '_pa_raw', None) is not None:
            _s66, _s67 = self._pa_raw
            self.add_scaled(b, T, _s67, c_pa)
            self.lin(b, _s66, R_pa_c)
            self.xp(b, p1w, _s66, _s67)
            self.lin(b, _s66, R_pa_ci)
            counts['hoist_pa_x0'] += 1
        # Step 4: 15 K products (T and words[1..2] untouched!)
        for a in HOIST_NODES:
            Y, e = words[2 * a - 1], words[2 * a]; c = cf[a]
            self.lin(b, carry, mix_rows(c[1], c[2], False))
            for src, cc in ((p1w, c[0]), (V3, c['inf'])):
                self.add_scaled(b, src, carry[:12], cc & 4095); self.add_scaled(b, src, carry[12:], cc >> 12)
            self.A.product(b, carry, Y, e)
            for src, cc in ((p1w, c[0]), (V3, c['inf'])):
                self.add_scaled(b, src, carry[:12], cc & 4095); self.add_scaled(b, src, carry[12:], cc >> 12)
            self.lin(b, carry, mix_rows(c[1], c[2], True))
        # Step 5: undo p = 0 using STILL-LIVE T = m'_0 (-42 T!)
        inplace0(False)
        # Step 6: erase V3 via HMR + deg-2 identity (-42 T!)
        b.cx(b1w, V3)
        self.sqrt12(p1w); b.cx(p1w, V3); self.sq12(p1w)
        m3 = b.alloc_bits(12); b.hmr(V3, m3)
        pay_m3(c_m0)
        drop_T(0); viewB(0, False)
        for p, cp in ((2, c_m2), (1, c_m1)):
            viewB(p, True); viewA(p)
            make_T(p); lin_V(p, V[p])
            viewP(p); self.erase_product(b, T, p0w, V[p]); viewP(p)
            pay_m3(cp)
            drop_T(p)
            viewA(p); viewB(p, False)
        b.free(m3)
        b.free(Wk)
        b.x(carry[0])
        counts['hoist_block4_opt'] += 1

    CE.Ext.hoist_block4 = hoist_block4_unified


# ==============================================================================
# E3 + E4: WIDE ZONE (live <= 840 -> peak 888 <= 889) GF(2^24) INVERSES
#          FOR BOTH a = 0 (-59 T) AND a = 1 inv2[1] (-59 T) = -118 T MEAN!
# ==============================================================================

def inverse_twelve_deferred_59(builder, source):
    """In-place GF(2^12) deferred inverse in 59 T (15 + 19 + 25) and 24 peak helpers."""
    ld = gf64_lift_data()
    r = ld['raw_rank']
    info = quadratic_basis(12)
    apply_inplace_linear(builder, source, info['to_tower'])
    left, right = source[:6], source[6:]

    nr = builder.alloc_qubits(6 + r)
    child, t_lo = nr[:6], nr[6:]
    a_cols, b_cols = norm_columns(6, info['delta'])
    xor_linear(builder, left, child, a_cols)
    xor_linear(builder, right, child, b_cols)
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 15 T

    child_inv = inverse19.fresh19(builder, child)              # 19 T (+13 -> peak 6+5+13 = 24!)
    erase_norm(builder, left, right, child, info['delta'])
    builder.free(child)
    child = child_inv

    t_hi = builder.alloc_qubits(12 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *child]), target, ld['pair_terms'])  # 25 T

    builder.swap(source, target)
    m0 = builder.alloc_bits(6)
    m1 = builder.alloc_bits(6)
    builder.hmr(target[:6], m0)
    builder.hmr(target[6:], m1)
    builder.free(target)
    builder.cx(right, left)
    erase_norm(builder, left, right, child, info['delta'])
    builder.free(child)
    apply_inplace_linear(builder, source, info['from_tower'])
    return [m0, m1]


def gf24_inverse_deferred_171(A, builder, source, delta=2048):
    """Wide-zone in-place GF(2^24) deferred inverse in 42 + 59 + 70 = 171 T (-21 T), 48 helpers (840->888)."""
    assert len(source) == 24
    ld = gf4096_lift_data()
    r = ld['raw_rank']
    left, right = source[:12], source[12:]

    nr = builder.alloc_qubits(12 + r)
    norm, t_lo = nr[:12], nr[12:]
    a_cols, b_cols = norm_columns(12, delta)
    xor_linear(builder, left, norm, a_cols)
    xor_linear(builder, right, norm, b_cols)
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 42 T

    norm_masks = inverse_twelve_deferred_59(builder, norm)     # 59 T (peak 840+24+24=888!)
    A._repay_norm_source_masks(builder, source, norm_masks, delta)

    t_hi = builder.alloc_qubits(24 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *norm]), target, ld['pair_terms'])  # 70 T

    builder.swap(source, target)
    m0 = builder.alloc_bits(12)
    m1 = builder.alloc_bits(12)
    builder.hmr(target[:12], m0)
    builder.hmr(target[12:], m1)
    builder.free(target)
    builder.cx(source[12:], source[:12])
    erase_norm(builder, source[:12], source[12:], norm, delta)
    builder.free(norm)
    return A.InverseRecord(id(builder), tuple(source), (m0, m1))


def gf24_inverse_closed_233(A, builder, source, delta=2048):
    """Wide-zone closed GF(2^24) inverse in 42 + 59 + 70 + 62 = 233 mean T (-38 T vs phase6), 48 helpers."""
    import multi_qphase
    assert len(source) == 24
    ld = gf4096_lift_data()
    r = ld['raw_rank']
    left, right = source[:12], source[12:]

    nr = builder.alloc_qubits(12 + r)
    norm, t_lo = nr[:12], nr[12:]
    a_cols, b_cols = norm_columns(12, delta)
    xor_linear(builder, left, norm, a_cols)
    xor_linear(builder, right, norm, b_cols)
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 42 T

    norm_masks = inverse_twelve_deferred_59(builder, norm)     # 59 T
    A._repay_norm_source_masks(builder, source, norm_masks, delta)

    t_hi = builder.alloc_qubits(24 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *norm]), target, ld['pair_terms'])  # 70 T

    builder.swap(source, target)
    m0 = builder.alloc_bits(12)
    m1 = builder.alloc_bits(12)
    builder.hmr(target[:12], m0)
    builder.hmr(target[12:], m1)
    builder.free(target)
    multi_qphase.emit(builder, norm, [(source[:12], m0), (source[12:], m1)])
    builder.free(m0)
    builder.free(m1)
    builder.cx(source[12:], source[:12])
    erase_norm(builder, source[:12], source[12:], norm, delta)
    builder.free(norm)


# ==============================================================================
# E5: WAVE-2 154-T (X*Y, conj(X)*Y) GF(2^24) KERNEL AT a = 16 FORWARD (-44 T)
# ==============================================================================

_GF24_CONJ_154_RAW = (
    (0x19b000, 0x19b19b, 0x395000395000), (0x11e0d2, 0xd20d2, 0x116000116),
    (0xbb0bb, 0xbb, 0x33aafe7c8d36), (0x1e416, 0x1e, 0xde14ae7a8306),
    (0xfff, 0x43ffff, 0x813aa4000aa4), (0xcb2cb2, 0xcb2, 0xe05830e05830),
    (0xce3aba, 0x659000, 0x43f50022113f), (0xf63000, 0xf63000, 0x64ad5e000dca),
    (0x800000, 0x800800, 0xa745cb212dad), (0xf9e, 0xf9ef9e, 0xc0f000c0f),
    (0x177177, 0x177e14, 0x94bf364ad2d), (0x1cc11e, 0x11e11e, 0xa5d1169f3),
    (0xc40c40, 0xc40c40, 0x109109109000), (0xf63f63, 0xf63177, 0x64abf3094b67),
    (0x811000, 0x811811, 0xc040bf6ee0bf), (0x177000, 0x177000, 0x946ad000073),
    (0x80fc24, 0x42b000, 0x1e5f57ca7eb2), (0xd21cc, 0x1cc1cc, 0xa353ae88d),
    (0xc41001, 0xc41, 0x433433433433), (0x9c7, 0x9c7000, 0xe0572a83092f),
    (0xf0af0a, 0xf0a, 0x7c8d8e4f297c), (0x9c7000, 0xcb2575, 0xe051d16351d1),
    (0x82c82c, 0x3d82c, 0x6ee6ee6ee000), (0x3d811, 0x82c000, 0x6eecbbc040bf),
    (0x9ad35b, 0xaf6, 0xef1579b8157), (0x608, 0x608608, 0x414e1b000214),
    (0x3d, 0x3d, 0xce4c040e0), (0xf9e000, 0x996f9e, 0xc0f000c0f000),
    (0x659, 0x659659, 0x22161e22143f), (0xaf6000, 0xaf6af6, 0x9b88000ef800),
    (0x11e1cc, 0x1cc000, 0x3ae99b00088d), (0x416, 0x41601e, 0xde194f7a8ee7),
    (0x177f63, 0xe14, 0xbf36ded2d), (0x1e01e, 0x1e000, 0xa49b467a8cee),
    (0x3d03d, 0x81103d, 0xe0c04ce4), (0x996996, 0x996, 0x81b3fb0007ef),
    (0xf76, 0xeedf76, 0x395965f4c629), (0xce3, 0xce3ce3, 0x43fe10000a2f),
    (0x1000, 0x1000, 0x109bc553aeff), (0x19b, 0xf7619b, 0x395000395),
    (0xfff000, 0xffffff, 0x2b78132b7), (0x82c03d, 0x811000, 0xaeaa0a6eece4),
    (0x996, 0x996996, 0x81b7ef0003fb), (0x42b000, 0x42b, 0x1e5514d42514),
    (0x811, 0x811, 0xaea651000651), (0xeedeed, 0xeed, 0xf4c601cd9ad8),
    (0x408, 0x408416, 0xde1de1de1000), (0x80f000, 0x80f, 0xd42000d421e5),
    (0x35b000, 0x35b35b, 0xefa95957a95), (0xe14, 0xe14e14, 0x6ded2d000bf3),
    (0x659000, 0x659, 0x43f00043f221), (0xf63, 0xf63f63, 0x6deb67000b67),
    (0x608f9e, 0xf9e000, 0xc0f000c0fc0f), (0x620, 0x620800, 0x866fbf0007d9),
    (0xffffff, 0xfff, 0x8132b70002b7), (0x800, 0x800e20, 0x86670d212d79),
    (0x659ce3, 0xaba000, 0x221a2f61e80e), (0xbc0, 0xfffbc0, 0xe3fe3fe3f000),
    (0x811811, 0x82c811, 0xaea0bf0000bf), (0x19beed, 0x19b000, 0x395594000594),
    (0xf9e996, 0x996000, 0xc0f3fb4143fb), (0xc41000, 0xc41000, 0x109f9c433f9c),
    (0xaba000, 0xaba, 0x22150043f500), (0x416000, 0x416416, 0x7a8a497a87a8),
    (0x800620, 0x800, 0x8665cb000dad), (0xe14e14, 0xe14f63, 0xbf36debf3),
    (0x35baf6, 0x9ad, 0x9b89b89b89b8), (0x5759c7, 0x9c79c7, 0x92f63592f),
    (0xc40c41, 0xc40, 0x109000000), (0xc41, 0xc41001, 0x433109433433),
    (0x9ad, 0x9ad000, 0x9b8a9500032d), (0x1cc000, 0x1cc0d2, 0x2b83ae2b83ae),
    (0x416408, 0x416, 0xde1a49de17a8), (0xe20000, 0xe20e20, 0x212f6b86651f),
    (0x9c7cb2, 0xcb2cb2, 0xe05e05e05e05), (0x1cc1cc, 0x1cc, 0x99b3aeb23),
    (0x11e11e, 0x11e, 0x8e5116b4b), (0x42b, 0x42b42b, 0x4f1ca74f1),
    (0xeed, 0x19beed, 0xf4c94dcd9594), (0xbc0bc0, 0xbc0, 0xe3f813e3f62c),
    (0xf63e14, 0x177, 0x94bf364ab67), (0x177, 0x177177, 0x6dedb9000d2d),
    (0xfb1fb1, 0xfb1, 0x33a00033a), (0x80f80f, 0x42b80f, 0x1e50001e51e5),
    (0xaf6af6, 0xaf69ad, 0x9b89579b8957), (0x35b, 0x35b000, 0x8009578ef),
    (0x1e, 0x1e408, 0xde1cee000cee), (0xc24, 0xc24c24, 0xd42215000f57),
    (0xcb2, 0xcb2000, 0x830830830e05), (0x575, 0x575000, 0xfd48307e4),
    (0x996608, 0x608000, 0xc0f60081b214), (0x1001, 0x1001, 0x10900010953a),
    (0x9c79c7, 0x9c7, 0x72a63572a), (0xe14177, 0xf63, 0x64abf3094bf3),
    (0x416416, 0x416000, 0x7a8306de1ee7), (0x82c000, 0x82c82c, 0xc046eec04000),
    (0x43f, 0xbc043f, 0x2fb62c4d7), (0x43f43f, 0x43f, 0xcc462cae8),
    (0x80f, 0x80f80f, 0x1e5ca71e5d42), (0xce3ce3, 0x659ce3, 0x43fa2f000e10),
    (0x11e000, 0x11e1cc, 0x116b232b899b), (0x40801e, 0x408, 0xde16a70006a7),
    (0xf76000, 0xf76f76, 0xf4c5bc395af0), (0xc40000, 0xc40000, 0x10916300006a),
    (0xe20800, 0xe20, 0x866f6b21251f), (0xf0a0bb, 0xf0a000, 0xd364f29c4),
    (0x1c40, 0x1, 0x53a00053a53a), (0x620620, 0x620000, 0x7d98667d9),
    (0xc24c24, 0x80fc24, 0xd42f57000215), (0xbbfb1, 0xbb000, 0x7c87c87c8000),
    (0xe20e20, 0xe20000, 0x212866212212), (0xd211e, 0x11e000, 0x2b88e53ae9f3),
    (0xce3000, 0xce3, 0xa2f43fe10), (0x43ffff, 0x43f000, 0xe3fc8862caa4),
    (0x1, 0x1c40, 0x53a43353a53a), (0xaf69ad, 0x35b, 0xa7a9b8a7a),
    (0xc41c41, 0xc41c41, 0x109433109433), (0x408000, 0x408408, 0x6a7de16a7),
    (0x9ad9ad, 0x9ad35b, 0x32d9b832d), (0x82c, 0x82c, 0x6eec046eeaea),
    (0xd2000, 0xd211e, 0x3ae9f32b8a5d), (0x35b35b, 0x35baf6, 0xef8ef9b88ef),
    (0xbc043f, 0xbc0000, 0x813ae8e3f4d7), (0xcb2575, 0x575575, 0x8307e40007e4),
    (0x608608, 0x608, 0x414600000a0f), (0x42b42b, 0xc2442b, 0x514ca7514),
    (0x1e000, 0x1e01e, 0xa494ae000306), (0xfb1f0a, 0xfb1000, 0x33aeb4000eb4),
    (0xe20, 0xe20620, 0x866212866212), (0x659659, 0xaba659, 0x221000221221),
    (0xaf6, 0xaf6000, 0xef0000ef957), (0x3d000, 0x3d03d, 0xc040e0000ce4),
    (0x800800, 0x800000, 0xa7451f000d79), (0xc24000, 0xc24, 0xf57d42215),
    (0x575575, 0x575, 0x830fd4000fd4), (0xbb000, 0xbb0bb, 0x7c8afe33ad36),
    (0xf0a000, 0xf0af0a, 0xd8e33a97c), (0xaba, 0xabaaba, 0x72161e721),
    (0xf76f76, 0xf76, 0x3955bcf4caf0), (0x620e20, 0x620, 0x866000866000),
    (0xeed000, 0xeedeed, 0x601395ad8), (0x996000, 0x608996, 0xc0f3fb4147ef),
    (0xf0a, 0xfb1f0a, 0x7c8a464f2eb4), (0xbb, 0xf0a0bb, 0x33ae0c7c89c4),
    (0x1cc0d2, 0xd2000, 0x116000116116), (0x43f000, 0x43f43f, 0xe3fcc4813ae8),
    (0xeedf76, 0xeed000, 0xaf0cd9629), (0xf7619b, 0xf76000, 0xf4ccd9f4c395),
    (0x608000, 0xf9e608, 0xc0f60081ba0f), (0xc2442b, 0x80f000, 0xd425141e5856),
    (0xabaaba, 0xce3aba, 0x50061e500), (0xfb1000, 0xfb1fb1, 0x33a33a33a33a),
    (0xbc0000, 0xbc0bc0, 0x81381381362c), (0xcb2000, 0x5759c7, 0x83011fe0511f),
)


@cache
def pair24_conj_and_chart_terms(a_node=16):
    import aligned_native as al
    from aligned_wronskian import F, plus, cj

    def un(v): return v & 4095, v >> 12
    def pk(t): return t[0] | (t[1] << 12)
    swapped = [(v, u, w) for u, v, w in _GF24_CONJ_154_RAW]
    c = al.make(a_node)

    def res(v):
        t = F.ksqrt(un(v))
        return pk(plus(F.kmul(c['c'], t), F.kmul(c['d'], cj(t))))

    terms = []
    for u, v, w in swapped:
        w_lo = res(w & ((1 << 24) - 1))
        w_hi = w >> 24
        w_new = w_lo | (w_hi << 24)
        if w_new:
            terms.append((u, v, w_new))
    assert len(terms) <= 154
    for i in range(24):
        for j in range(24):
            got = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1):
                    got ^= w
            p1 = res(pk(F.kmul(un(1 << i), un(1 << j))))
            p2 = pk(F.kmul(cj(un(1 << i)), un(1 << j)))
            assert got == (p1 | (p2 << 24))
    return tuple(terms)


def divide_two_fused_chart16(Original, builder, source, t1, t2, delta=2048, counts=None):
    assert delta == 2048
    temporary = builder.alloc_qubits(24)
    out48 = km.array([*t2, *temporary])
    _emit_bipartite_ccx(builder, source, t1, out48, pair24_conj_and_chart_terms(16))
    builder.swap(t1, temporary)
    o1 = builder.alloc_bits(24)
    builder.hmr(temporary, o1)
    builder.free(temporary)
    o2 = Original._adjoint_consume(builder, source, t2, delta)
    norm = Original._inverse_norm(builder, source, delta)
    a1 = Original._consume_halves(builder, norm, t1)
    a2 = Original._consume_halves(builder, norm, t2)
    m = builder.alloc_bits(12)
    builder.hmr(norm, m)
    builder.free(norm)
    if counts is not None:
        counts['fused_chart16_conj154'] += 1
    R = Original.DivisionRecord
    return (
        R(id(builder), tuple(source), tuple(t1), o1, a1, m, delta),
        R(id(builder), tuple(source), tuple(t2), o2, a2, None, delta),
    )


# ==============================================================================
# E2 + E3 + E4 + E5: EXTRACTOR WIDE-ZONE (a=0 AND a=1!) + ALIGNED=(7..16) + a=16
# ==============================================================================

def install_extractor_v2(CE, counts):
    """Patch Ext.prefix, Ext.closing, and CE.ALIGNED for Grand-Unified v2:
      - E2: ALIGNED = (7..16) (drops over-charting at a=6 -> -40 T with early_jb186!)
      - E3: Wide a=0 zone (carry freed across a=0 -> live=840 -> 171 + 233 = -59 T mean!)
      - E4: Wide a=1 inv2[1] zone (carry_erase hoisted before inv2[1] fwd, carry_rebuild deferred
            after inv2[1] ret, carry freed across inv2[1] -> live=840 -> 171 + 233 = -59 T mean!)
      - E5: pair24_conj_and_chart154 at a=16 forward (-44 T, peak 889 Q!)
    Note: `carry` passed into prefix/closing is freed and re-allocated via a mutable 1-element box
    or by mutating carry's qubits cleanly? WAIT: emit_key_prefix passes `carry` to Tail.gauge_prefix
    and SE.forward AFTER ext.prefix! So we mutate `carry` in-place via `rec['carry_box']` OR even
    simpler: let `prefix` / `closing` free and re-alloc `carry` only inside `emit_key_prefix` /
    `emit_key_closing`? NO! `km.array` is immutable — if we re-alloc `carry`, we must return the
    new `carry` reference to `emit_key_prefix`! Even cleaner: store `self._carry` or allocate
    `carry` INSIDE `ext.prefix` right after a=0 and return it via `rec['carry']`, AND in
    `ext.closing` pass `carry` and free it before a=0! Wait: `emit_key_prefix` ALREADY calls
    `carry = builder.alloc_qubits(24); builder.x(carry[0]); extraction = ext.prefix(builder, heads, carry)`!
    Let's check: if `prefix` frees `carry` (which is `|1,0..0>`) before `a=0` and re-allocates a
    fresh 24-qubit `carry` after `a=0`, AND frees it before `a=1 inv2[1]` and re-allocates after,
    the final `carry` returned from `ext.prefix` MUST be the exact `carry` array that `emit_key_prefix`
    passes to `Tail.gauge_prefix` and `SE.forward`!
    We can guarantee that with ZERO risk by patching `emit_key_prefix` / `emit_key_closing` to read
    `carry = extraction['live_carry']` AND using `rec['live_carry']` symmetrically in `closing`!
    """
    CE.ALIGNED = (7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
    CE._divide_two_fused16 = lambda O, b, s, t1, t2, d=2048: divide_two_fused_chart16(O, b, s, t1, t2, d, counts)
    CE._gf24_inv_def_171 = gf24_inverse_deferred_171
    CE._gf24_inv_cls_233 = gf24_inverse_closed_233
    CE._v2_counts = counts

    # Extract Ext.joint_half, Ext.prefix, Ext.closing cleanly from CE.__file__ (works even after source_fusion_native exec()!)
    import ast
    from pathlib import Path as _Path
    ce_file_src = _Path(CE.__file__).read_text()
    ce_lines = ce_file_src.splitlines(True)
    tree = ast.parse(ce_file_src)
    ext_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Ext')
    meths = {n.name: ''.join(ce_lines[n.lineno - 1:n.end_lineno]) for n in ext_cls.body if isinstance(n, ast.FunctionDef)}
    orig_jh_src = textwrap.dedent(meths['joint_half'])
    raw_prefix_src = meths['prefix']
    if getattr(CE.Ext.prefix, '__code__', None) and CE.Ext.prefix.__code__.co_filename == '<complete original fused raw syndrome>':
        import source_fusion_native as _sfn
        orig_prefix_src = textwrap.dedent(_sfn.patch(raw_prefix_src, False))
    else:
        orig_prefix_src = textwrap.dedent(raw_prefix_src)
    orig_closing_src = textwrap.dedent(meths['closing'])

    # 1. Normalize ALIGNED tuple literal to (7, 8, ..., 16) in joint_half, prefix, closing
    old_tup = "(6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)"
    new_tup = "(7, 8, 9, 10, 11, 12, 13, 14, 15, 16)"
    jh_src = orig_jh_src.replace(old_tup, new_tup)
    assert new_tup in jh_src, "missing ALIGNED tuple in joint_half"

    # 2. Patch prefix:
    p_src = orig_prefix_src.replace(old_tup, new_tup)
    assert f"if a in {new_tup}:aligned.update(self,W1,W2,carry,a,False)" in p_src, "missing exit aligned.update in prefix"
    p_src = p_src.replace(
        f"if a in {new_tup}:aligned.update(self,W1,W2,carry,a,False)",
        "if a in (7, 8, 9, 10, 11, 12, 13, 14, 15):aligned.update(self,W1,W2,carry,a,False)",
    )
    assert "(flip_payment.forward if a<=15 else divide_two)(self.Original, b, W1, carry, W2)" in p_src
    p_src = p_src.replace(
        "(flip_payment.forward if a<=15 else divide_two)(self.Original, b, W1, carry, W2)",
        "(flip_payment.forward if a<=15 else _divide_two_fused16)(self.Original, b, W1, carry, W2)",
    )
    # Wide a=0 (carry starts as |1,0..0>):
    a0_old = "    rec['d1'][0] = A.inverse_deferred(b, words[0]); nv(b, words[0], 0)"
    a0_new = (
        "    b.x(carry[0]); b.free(carry)\n"
        "    rec['d1'][0] = _gf24_inv_def_171(A, b, words[0]); nv(b, words[0], 0)\n"
        "    _v2_counts['wide_a0_def171'] += 1\n"
        "    carry = b.alloc_qubits(24); b.x(carry[0])"
    )
    assert p_src.count(a0_old) == 1
    p_src = p_src.replace(a0_old, a0_new)
    # Commute carry_erase before a=1 inv2[1]:
    ce_a2_old = "        if a == 2 and CARRY_ERASE: self.carry_erase(words, carry)"
    assert p_src.count(ce_a2_old) == 1
    p_src = p_src.replace(ce_a2_old, "        if a == 2 and CARRY_ERASE: pass  # commuted before a=1 inv2[1]")
    inv2_old = "        rec['inv2'][a] = A.inverse_deferred(b, W2)"
    inv2_new = (
        "        if a == 1 and CARRY_ERASE:\n"
        "            self.carry_erase(words, carry)\n"
        "            b.x(carry[0]); b.free(carry)\n"
        "            rec['inv2'][a] = _gf24_inv_def_171(A, b, W2)\n"
        "            _v2_counts['wide_a1_def171'] += 1\n"
        "            carry = b.alloc_qubits(24); b.x(carry[0])\n"
        "        else:\n"
        "            rec['inv2'][a] = A.inverse_deferred(b, W2)"
    )
    assert p_src.count(inv2_old) == 1
    p_src = p_src.replace(inv2_old, inv2_new)
    ret_old = "    return rec\n"
    ret_new = "    rec['live_carry'] = carry\n    return rec\n"
    assert p_src.count(ret_old) == 1
    p_src = p_src.replace(ret_old, ret_new)

    # 3. Patch closing:
    c_src = orig_closing_src.replace(old_tup, new_tup)
    assert c_src.count(new_tup) == 2, c_src.count(new_tup)

    cr_a1_old = "        if a == 1 and CARRY_ERASE: self.carry_rebuild(words, carry)"
    assert c_src.count(cr_a1_old) == 1
    c_src = c_src.replace(cr_a1_old, "        if a == 1 and CARRY_ERASE: pass  # deferred after a=1 inv2[1]")

    ic_old = (
        "        from norm_zero_payment import at_inverse\n"
        "        with at_inverse(debts, False and a==10,True):A.inverse_closed(b,W2)\n"
        "        A.repay_source_masks(b, W2, rec['inv2'][a])     # W2 = x\n"
        "        self.sqrt12(W1[12:]); b.cx(W1[12:], W2[:12]); self.sq12(W1[12:])         # W2 = e/n"
    )
    ic_new = (
        "        if a == 1 and CARRY_ERASE:\n"
        "            assert debts == (None, None), debts\n"
        "            b.x(carry[0]); b.free(carry)\n"
        "            _gf24_inv_cls_233(A, b, W2)\n"
        "            _v2_counts['wide_a1_cls233'] += 1\n"
        "            carry = b.alloc_qubits(24); b.x(carry[0])\n"
        "            A.repay_source_masks(b, W2, rec['inv2'][a])\n"
        "            self.sqrt12(W1[12:]); b.cx(W1[12:], W2[:12]); self.sq12(W1[12:])\n"
        "            self.carry_rebuild(words, carry)\n"
        "        else:\n"
        "            from norm_zero_payment import at_inverse\n"
        "            with at_inverse(debts, False and a==10,True):A.inverse_closed(b,W2)\n"
        "            A.repay_source_masks(b, W2, rec['inv2'][a])     # W2 = x\n"
        "            self.sqrt12(W1[12:]); b.cx(W1[12:], W2[:12]); self.sq12(W1[12:])         # W2 = e/n"
    )
    assert c_src.count(ic_old) == 1, "missing inverse_closed anchor in closing"
    c_src = c_src.replace(ic_old, ic_new)

    a0c_old = "    nv(b, words[0], 0); A.inverse_closed(b, words[0]); A.repay_source_masks(b, words[0], rec['d1'][0])"
    a0c_new = (
        "    b.x(carry[0]); b.free(carry)\n"
        "    nv(b, words[0], 0); _gf24_inv_cls_233(A, b, words[0]); A.repay_source_masks(b, words[0], rec['d1'][0])\n"
        "    _v2_counts['wide_a0_cls233'] += 1\n"
        "    carry = b.alloc_qubits(24); b.x(carry[0])\n"
        "    rec['live_carry'] = carry"
    )
    assert c_src.count(a0c_old) == 1, "missing a=0 closing anchor"
    c_src = c_src.replace(a0c_old, a0c_new)

    # Compile in CE's globals!
    env = dict(CE.__dict__)
    exec(compile(jh_src + "\n\n" + p_src + "\n\n" + c_src, "<extractor_v2>", "exec"), env)
    CE.Ext.joint_half = env['joint_half']
    CE.Ext.prefix = env['prefix']
    CE.Ext.closing = env['closing']


def wrap_key_carry_handoff(V7):
    """Ensure emit_key_prefix and emit_key_closing use extraction['live_carry'] (since carry is freed/re-alloc'd at a=0,1)."""
    import confluent_ext as CE
    orig_pref = V7.emit_key_prefix
    orig_clos = V7.emit_key_closing
    # Inspect: emit_key_prefix allocates carry, calls ext.prefix(b, heads, carry), then uses `carry`!
    # Wait: if ext.prefix replaces `carry` with a freshly allocated 24-qubit register, the local variable `carry`
    # inside emit_key_prefix would STILL point to the OLD freed qubit IDs!
    # So we replace `carry` cleanly inside emit_key_prefix / emit_key_closing via source wrap OR
    # BETTER: allocate carry ONLY ONCE inside emit_key_prefix? NO — freeing carry returns its exact 24 qubit IDs
    # to Kickmix's free list, and re-allocating 24 qubits IMMEDIATELY might get DIFFERENT qubit IDs if the order changed!
    # Therefore we MUST update emit_key_prefix and emit_key_closing to read `carry = extraction['live_carry']`!
    # Let's check: emit_key_prefix was defined as a closure inside CE.install(V7)!
    # We cleanly re-create emit_key_prefix / emit_key_closing using the closure variables of orig_pref!
    import fused_crt_synthesis as Syn
    nl = inspect.getclosurevars(orig_pref).nonlocals
    Public = nl['Public']
    ext = nl['ext']
    Tail = nl['Tail']
    SE = nl['SE']
    Synthesis = nl['Synthesis']

    def emit_key_prefix_v2(builder, syndromes, *, j_min=15, stage=lambda _: None):
        assert len(syndromes) == 70
        Public.emit(builder, syndromes)
        heads = [km.array([*syndromes[2 * i], *syndromes[2 * i + 1]]) for i in range(33)]
        carry = builder.alloc_qubits(24)
        builder.x(carry[0])
        extraction = ext.prefix(builder, heads, carry, stage=stage)
        carry = extraction.pop('live_carry')
        mE31 = ext.hmr_flag(extraction.pop('E'))
        gauge = Tail.gauge_prefix(builder, carry)
        N, D, endrec = SE.forward(builder, heads, *syndromes[66:70], carry[:12])
        end_out = (list(N), list(D))
        stage('end_node_prefix')
        synthesis = []
        for i in range(32, -1, -1):
            Pw = [heads[i][:12], heads[i][12:]]
            rec = Synthesis.emit_prefix(builder, N, D, Pw, i, guarded=False)
            synthesis.append((N, D, Pw, rec))
            N, D = D, N + Pw
            stage(dict(stage='synthesis_prefix', node=i, degree=len(D) - 1))
        assert len(N) == 35 and len(D) == 36
        return dict(builder_id=id(builder), syndromes=syndromes, heads=heads, carry=carry, extraction=extraction,
                    gauge=gauge, mE31=mE31, endrec=endrec, end_out=end_out, synthesis=synthesis, N=N, D=D,
                    closed=False)

    def emit_key_closing_v2(builder, record, *, stage=lambda _: None):
        assert record['builder_id'] == id(builder) and not record['closed']
        heads, carry, extraction, gauge = record['heads'], record['carry'], record['extraction'], record['gauge']
        deferred = {}
        for old_N, old_D, old_P, rec in reversed(record['synthesis']):
            if CE.RIPPLE and rec.node_index in CE.RIPPLE_SLOTS:
                deferred[rec.node_index] = rec.pair_record.old_target_mask
                dummy = builder.alloc_bits(24); builder.bit_store(dummy, False)
                rec.pair_record.old_target_mask = dummy
            Synthesis.emit_closing(builder, old_N, old_D, old_P, rec)
        N0, D0 = record['end_out']

        def ripple(carrier):
            CE.head_ripple(builder, Tail, list(heads) + [carrier], extraction.setdefault('rz', {}))
            from monic_forney import add_scaled
            for sl, mask in deferred.items():
                t_, _ = Syn.node(sl); h = heads[sl]
                add_scaled(builder, h[12:], h[:12], t_); builder.cz(mask, h); add_scaled(builder, h[12:], h[:12], t_)
                builder.free(mask)

        (_, lam, _), (Ep, mz) = SE.reverse(builder, heads, N0, D0, record['endrec'], ext=ext, mE31=record['mE31'],
                                           ripple=ripple if CE.RIPPLE else None)
        assert tuple(lam) == tuple(carry[:12])
        stage('end_node_return')
        Tail.gauge_return(builder, carry, gauge)
        extraction['E'] = Ep; extraction['mz'] = mz
        ext.closing(builder, heads, carry, extraction, stage=stage)
        carry = extraction.pop('live_carry')
        builder.x(carry[0])
        builder.free(carry)
        Public.emit(builder, record['syndromes'], True)
        record['closed'] = True

    V7.emit_key_prefix = emit_key_prefix_v2
    V7.emit_key_closing = emit_key_closing_v2
